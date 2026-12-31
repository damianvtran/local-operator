"""The guard on the SURFACES, not on the vocabulary: a reason may not reach a person raw.

WHY THIS FILE EXISTS, AND WHY IT IS NOT ANOTHER VOCABULARY TEST. Four consecutive
review rounds (9, 10, 11) and two QA rounds each found ONE MORE human surface still
printing a peer's raw ``reason``: `/network peers`, then `lop sessions --peer`
stderr, then `lop network doctor`, then the agent tool's own ``peers`` digest — and
Step 1 of round 11 turned up a fifth and sixth (the membership table's marker and the
sentence `lop network show` prints). Every fix was correct and the next surface was
always one nobody had looked at yet. The vocabulary guards that existed are the reason
each fix was correct; they are not the reason the next leak was found. What was
missing is a guard over the RENDERERS.

WHAT IT ASSERTS. Every place in the mesh's own modules where a ``reason``/``detail``
value is turned into TEXT — an f-string, a ``%``/``+`` concatenation, a ``str()``
coercion, a ``.format()``/``.join()`` — must either hand that value to one of the
shared glosses (``resume.peer_reason_words``, ``resume.doctor_detail_words``,
``resume.table_reason_words``) or be DECLARED below with the reason it is not a human
surface. A new un-glossed renderer fails this test the moment it is written; a
declaration that no longer describes a real read fails too (the comparison is a
multiset, both directions), so the table cannot rot into a list of dead entries.

WHAT THE SCAN CANNOT DO. It reads the source; it does not run the surfaces.
"Reaches a person" is not decidable statically, so the proxy is "turns the value into
text", and the boundary is drawn by the declarations below rather than by the
analysis — which is exactly why each declaration says WHY. A renderer that builds its
text somewhere else and passes the raw value along (a dataclass field, a payload key)
is invisible here by construction; those are covered by the behavioural tests in
``test_slash_network.py``/``test_tool.py`` and by the QA rounds that drive the real
binary. And the module set is derived from the source (every module that names
``local_operator.network``) rather than listed by hand, so a new mesh surface joins the
guard by importing the mesh.

WHY THE FIELD SET IS THREE NAMES. ``reason`` and ``detail`` are the two keys the mesh
writes; ``unreachable_reason`` is the attribute the sidebar's row carries. A read of an
EXCEPTION's ``.reason`` (``json.JSONDecodeError``) is not a mesh field and is excluded
by name.
"""

from __future__ import annotations

import ast
import functools
from collections import Counter
from pathlib import Path

import pytest

import local_operator

#: The fields the mesh writes a machine token into, on their way to a surface.
_REASON_FIELDS = frozenset({"reason", "detail", "unreachable_reason"})

#: The one spellings of "say it in words" this project has. A read that is an argument
#: of one of these is glossed; every other read of the fields above must be declared.
_GLOSSES = frozenset({"peer_reason_words", "doctor_detail_words", "table_reason_words"})

#: ``(path, qualified function, field) -> (how many raw reads, why that is not a
#: person's problem)``. The count is part of the key on purpose: a second raw read
#: inside an already-declared function is a new site and must be looked at.
_DECLARED_RAW_READS: dict[tuple[str, str, str], tuple[int, str]] = {
    # The owner's answer to a stored-history read. One read is ``refuses_view``'s input:
    # a comparison, never shown. The other is ``PeerViewDenied``'s message, which its only
    # catcher (``DesktopSessionBridge._peer_stored_history``) discards: the 403 carries
    # this project's own sentence.
    ("local_operator/network/projection.py", "peer_stored_history_page", "detail"): (
        2,
        "compared to recognise a view refusal, and an exception message nobody renders",
    ),
    # The working-set receipt block (PR B): ``str()`` normalises a restore/left-behind
    # REASON CODE as it is copied from the restore report into the block's row. It
    # stays a machine code there; the human sentence is ``workset_text.reason_text``.
    ("local_operator/network/workset_move.py", "arrival_receipt", "reason"): (
        2,
        "a reason CODE copied into the receipt block, rendered later by workset_text",
    ),
    # The offload's return path (#4245 round 3, B2). Each ``str()`` normalises a reason
    # CODE in transit and never renders it: ``destination_transfer`` journals the coarse
    # code the owner was already sent into ``pending.json``'s ``source_left``;
    # ``destination_outcome`` copies it into the ``done`` frame's row; ``source_receipt``
    # keeps a peer code only if ``workset_text.known_reason`` admits it (else
    # ``not_transferred``). The sentence is ``workset_text.reason_text``, at render time.
    ("local_operator/network/workset_move.py", "destination_transfer", "reason"): (
        1,
        "a decline reason CODE journaled for the source's receipt, never rendered raw",
    ),
    ("local_operator/network/workset_move.py", "destination_outcome", "reason"): (
        1,
        "a reason CODE copied into the done frame's row, rendered later by workset_text",
    ),
    ("local_operator/network/workset_move.py", "source_receipt", "reason"): (
        1,
        "a peer reason CODE kept only if workset_text's closed table knows it",
    ),
    # The stopped-transfer notice (review round 1 of #5714). ``_path_reasons`` copies a
    # folder's reason CODE into the ``cannot_send`` notice's rows; the sentence is
    # ``workset_text.summary_lines`` (``worktree_left`` with ``reason_text``) at render
    # time. ``_broken_promise_message`` is the relay's English fallback refusal sentence
    # for the same stop; the notice beside it is what every keyed surface renders.
    ("local_operator/network/workset_move.py", "_path_reasons", "reason"): (
        1,
        "a reason CODE copied into the cannot_send notice's rows, rendered by workset_text",
    ),
    ("local_operator/network/workset_move.py", "_broken_promise_message", "reason"): (
        1,
        "the relay's English fallback for the broken-promise refusal; the notice is glossed",
    ),
    # These f-strings use this device's HeavyClass.reason command label
    # (long-lived-command and acquired notices) and memory_budget.reason
    # (why the local cap is off). Neither value comes from a mesh peer.
    ("local_operator/network/credentials/types.py", "BrokerError.from_detail", "reason"): (
        3,
        "allowlist check on the wire token while parsing; compared, never put in a sentence",
    ),
    ("local_operator/tools/eval.py", "execute_eval", "reason"): (
        2,
        "local abort-signal reason in an abort notice, never a mesh peer code",
    ),
    ("local_operator/network/credentials/forge/agent_cli.py", "locate", "reason"): (
        1,
        "node_env.lend_ignored's English sentence for a local ignored lend, never a peer code",
    ),
    ("local_operator/tools/eval.py", "_execute_readonly_eval", "reason"): (
        2,
        "local abort-signal reason in an abort notice, never a mesh peer code",
    ),
    ("local_operator/tools/builtin.py", "_acquire_heavy_lease", "reason"): (
        3,
        "local heavy-command labels and memory-cap explanation, not mesh peer codes",
    ),
    # The S4 cloud definitions profile (local-operator client half): none of these is a
    # mesh peer's raw network reason token. ``definitions_status`` reads the local MCP
    # credential-status word/sentence from ``mcp.credential_status.server_states`` (the
    # ``reason`` column of ``lop cloud definitions status``) — a local credential-status
    # sentence, not the network membership vocabulary this guard protects.
    # ``cloud_definitions_command`` prints the local skip codes of
    # ``build_definitions_profile`` (``invalid_name``, ``too_many``,
    # ``too_many_servers``, ``stdio``, ``invalid_url``).
    ("local_operator/remote_compute/definitions_profile.py", "definitions_status", "reason"): (
        1,
        "the local MCP credential-status reason column (server_states), not a peer token",
    ),
    (
        "local_operator/remote_compute/definitions_profile.py",
        "cloud_definitions_command",
        "reason",
    ): (
        2,
        "local build skip codes (invalid_name/too_many/stdio/...), never a peer code",
    ),
    # Backfill parses this device's stored invite receipt to recover the minted
    # id; the coerced detail is regex input, never a rendered peer refusal.
    ("local_operator/network/operator_binding.py", "_invite_ids", "detail"): (
        1,
        "local approval receipt parsed for an invite id, not displayed",
    ),
    # This coercion builds the per-approval log-deduplication key. The other
    # reason read feeds LOGGER directly; neither constructs a human mesh surface.
    ("local_operator/network/operator_binding.py", "_log_backfill", "reason"): (
        1,
        "backfill outcome cache key used only to deduplicate developer log lines",
    ),
    # A failed credential card's "Why it stopped" line (UX review #3002 r1, U1). The value
    # is ``approval_copy.reason_for(code)`` -- this project's own sentence for a refusal code,
    # never a peer's raw token; ``approval_copy.last_failure`` maps the stored code first.
    ("local_operator/network/credentials/finite_share.py", "next_lines", "reason"): (
        1,
        "approval_copy's own sentence for the stored refusal code, not a raw token",
    ),
    ("local_operator/network/credentials/finite_share.py", "list_lines", "reason"): (
        1,
        "approval_copy's own sentence for the stored refusal code, not a raw token",
    ),
    # Reads the stored refusal CODE off a failed receipt to look up this project's sentence
    # (``outcome(code)``); the raw value is never rendered.
    ("local_operator/network/credentials/approval_copy.py", "last_failure", "detail"): (
        1,
        "the stored refusal code, mapped to approval_copy's sentence before any surface",
    ),
    # node_take preserves the owner's refusal token in its machine result; it
    # does not print it. B1 calls this helper only from the custody contract tests.
    ("local_operator/network/credentials/renewal.py", "node_take", "reason"): (
        1,
        "owner refusal token forwarded in the machine result, not rendered",
    ),
    # Parsing a broker refusal, not rendering one. ``reason`` is kept only when it is one
    # of this project's own tokens (``BROKER_ERROR_REASONS``, or the GitHub tag bound to
    # the code) and is ``""`` otherwise, so no peer text passes. Consumers compare it to
    # choose a sentence; the sentences never contain it. It is written out only as a
    # code in the ``credential.*`` audit rows, which ``lop network log`` shows as JSON.
    ("local_operator/network/credentials/types.py", "BrokerError.from_detail", "reason"): (
        3,
        "allowlist check on the wire token while parsing; compared, never put in a sentence",
    ),
    # Exact executed-step discriminator for retaining signed intent; compared
    # internally, never rendered as a reason or substituted for signature proof.
    ("local_operator/network/approvals.py", "_sweep_namespace", "detail"): (
        1,
        "internal executed-permission retention discriminator, never rendered",
    ),
    ("local_operator/network/credentials/consent.py", "verified_permission", "detail"): (
        1,
        "internal executed-receipt verification discriminator, never rendered",
    ),
    # This local operator-entered audit explanation is persisted with the
    # notification grant. It is not a peer refusal token or mesh-rendered reason.
    ("local_operator/cli.py", "sessions_notifications_command", "reason"): (
        1,
        "operator-entered local notification-authority audit explanation, not a mesh code",
    ),
    # ``lop prune``'s sweep vocabulary: these ARE the sentences that line prints
    # (``superseded, unreferenced``), authored in ``update.py`` for a reader.
    ("local_operator/cli.py", "_cleanup_row", "reason"): (1, "the prune vocabulary's own prose"),
    # `lop browser pair` printing why it could not reach THIS machine's browser
    # bridge daemon on 127.0.0.1 (PR #3339). ``detail`` is built by
    # ``browser_install.request_pairing_codes`` from a local urllib error
    # (``HTTP <code>`` / the URLError text / "unexpected response") and is shown
    # in brackets after a human sentence; no mesh peer or relay is involved.
    ("local_operator/cli.py", "_browser_pair", "detail"): (
        1,
        "the local browser daemon's own transport error, in brackets after a sentence",
    ),
    # `lop browser setup/uninstall --node` (browser_bridge/node_host.py). The module
    # imports the mesh only to ask "is this device a member?"; none of these values
    # comes from a peer or relay. ``_wait_for_code`` reads the SAME local pairing
    # answer as ``_browser_pair`` above (``browser_install.request_pairing_codes``
    # on 127.0.0.1) into a step's evidence; the refusal ``reason`` is this
    # machine's own user-machine detection prose; a step ``detail`` is
    # node_host's own technical evidence (package versions, paths), shown
    # verbatim by design inside a keyed row sentence.
    ("local_operator/browser_bridge/node_host.py", "_Plan._wait_for_code", "reason"): (
        1,
        "the local browser daemon's pairing answer, inside a step's evidence",
    ),
    ("local_operator/cli.py", "_node_refusal_line", "reason"): (
        1,
        "this machine's own user-machine detection prose, in a keyed refusal sentence",
    ),
    ("local_operator/cli.py", "_node_step_line", "detail"): (
        1,
        "node_host's own step evidence for this machine, in a keyed row sentence",
    ),
    # The delegated content layer's per-pad row — the same class of prose as
    # ``_cleanup_row`` above: ``merged-clean clone past the window`` /
    # ``stale output past the window``, composed by
    # ``session/delegated_retention.py`` from this project's own class phrases
    # (``CONTENT_CLASS_*``) and printed as the dry-run parenthetical. The
    # content pass has no peers and no wire; nothing here is a mesh value.
    ("local_operator/cli.py", "_content_row_text", "reason"): (
        1,
        "the content layer's own class prose (merged-clean clone / stale output past the window)",
    ),
    # The operator's own hold/release reasons, typed on THIS device and stored
    # in ``sessions/.session-holds.json`` (the release also lands in the
    # cleanup log). Nothing here arrives over a relay, and nothing is rendered
    # for a peer: these are the human's words about their own store, declared
    # by field name for the same reason as the prune vocabulary above.
    ("local_operator/cli.py", "sessions_hold_command", "reason"): (
        3,
        "the operator's own hold reason: blank check, hold record, and echo",
    ),
    ("local_operator/cli.py", "sessions_unhold_command", "reason"): (
        2,
        "the operator's own release reason: blank check and the logged hold-release row",
    ),
    ("local_operator/cli.py", "sessions_holds_command", "reason"): (
        1,
        "the operator's own stored hold reason, printed in this device's listing",
    ),
    # The ``ask_dismiss`` ``reason`` (design ``ask-nonblocking.md`` §15): a closed
    # operator token, ``answered_in_chat`` | ``moot``, validated against that set in
    # ``mobile/types.py`` and forwarded to the engine, where it picks the agent-facing
    # copy. It is never rendered to a person as a reason and carries no peer prose.
    # Two reads now live under the outermost ``build_app`` qualname: the dial
    # ``ask_dismiss`` token below, plus warm ``location_cancel``'s validated
    # ``CANCEL_REASON_MAP`` token (closed map -> "cancelled"/"declined"/"os_denied",
    # forwarded to the session handle, never rendered). The cold ``ask_dismiss``
    # read moved into module-level ``_local_command_cold_paths`` (declared next),
    # so ``build_app`` net count stayed 2 while its mix changed.
    ("local_operator/mobile/daemon.py", "build_app", "reason"): (
        2,
        "dial ask_dismiss closed token, and warm location_cancel CANCEL_REASON_MAP token, "
        "both forwarded to handlers and never rendered",
    ),
    # Moved verbatim out of ``build_app`` when cold paths were extracted into a
    # module-level helper: the cold ``ask_dismiss`` closed-set reason token into
    # ``dismiss_cold`` (picks agent-facing copy, never rendered to a person).
    ("local_operator/mobile/daemon.py", "_local_command_cold_paths", "reason"): (
        1,
        "cold ask_dismiss closed-set token moved from build_app into dismiss_cold, never rendered",
    ),
    # ``location_cancel`` HTTP route forwarded to a live session: ``str()`` of
    # ``validate_cancel_body``'s output (closed ``CANCEL_REASON_MAP`` values),
    # passed as the ``reason=`` kwarg of ``location_cancel``, never rendered here.
    ("local_operator/mobile/daemon.py", "_forward_location_command", "reason"): (
        1,
        "validate_cancel_body closed CANCEL_REASON_MAP token forwarded as kwarg, never rendered",
    ),
    # Error branch only: selects the machine error ``code`` token from broker
    # ``reason``/``code``/``status`` (closed codes like ``not_target_device``,
    # ``unverified_caller``) into JSON ``status``/``error``/``code`` fields with
    # an HTTP status from ``_location_http_status_for`` — never a sentence.
    ("local_operator/mobile/daemon.py", "_location_cancel_response_dict", "reason"): (
        1,
        "machine cancel error code mapped to JSON code fields and HTTP status, not a sentence",
    ),
    # ``str()`` normalisation of the cancel reason token into the canonical
    # HMAC-signed courier frame dict BEFORE signing so daemon and runtime sign
    # byte-identical fields; a wire frame key, never rendered text.
    (
        "local_operator/mobile/daemon.py",
        "MobileDaemon._attach_location_courier_proof",
        "reason",
    ): (
        1,
        "str-normalised cancel token written into HMAC-signed wire frame dict, never rendered",
    ),
    # The Guard relay twin's consent card (L2d, ``mobile/guard_relay.consent_card``): the
    # ``str()`` normalises the queued prompt's reason TOKEN (``new_org`` | ``widened`` | ...,
    # the closed set ``guard.consent`` writes on THIS device) into the ``GuardConsentCard``
    # wire field. It is NOT a mesh peer's relay reason, so ``peer_reason_words`` would be the
    # wrong vocabulary and would corrupt the very token the phone keys its copy on ("widened"
    # picks the "Keep current" / "Share the new items" buttons). The phone says it in words
    # (as the desktop's ``guard_view._REASON`` does); the host sends only the token.
    ("local_operator/mobile/guard_relay.py", "consent_card", "reason"): (
        1,
        "the local guard prompt's closed reason token on the card's wire field, never rendered raw",
    ),
    # Two reads. (1) ``ask_dismiss``'s closed-set operator token. (2) ``child_pause``'s
    # ``reason`` (docs/SUBAGENT_COMPOSER.md §3.3): the OPERATOR's own free-text note
    # for pausing a subagent, coerced in transit and handed to
    # ``SubagentComms.operator_pause`` → ``begin_stop``, which caps it into the job
    # record's ``ended_reason`` exactly as a routed ``/jobs cancel`` reason is. It is
    # this device's operator prose about this device's child, never a peer's token;
    # the ack the surface renders is the handle's own ``detail`` ("paused").
    # Four reads: the two above, plus ``location_cancel``'s two arms — (3) the
    # closed reason token forwarded to ``cancel_location_request`` (``"cancelled"``
    # or ``CANCEL_REASON_MAP`` values) and (4) ``str(out_d.get("reason") or st ...)``
    # selecting the broker's machine refusal code (``not_target_device``,
    # ``unverified_caller``, ``unknown_or_closed_request``) mapped to a closed
    # ``code``/``status`` + HTTP status ``AckDetail`` fields. ``peer_reason_words``
    # is mesh-link refusal vocabulary and would corrupt these domain tokens.
    ("local_operator/session/runtime/server.py", "RuntimeServer._dispatch", "reason"): (
        4,
        "ask_dismiss closed token, child_pause operator stop note, and location_cancel's "
        "closed reason token plus broker machine refusal code mapped to status/code fields; "
        "none is a peer code rendered raw",
    ),
    # The composer family's ack fold (``child_input``/``child_set_model``/``child_pause``):
    # ``detail`` is the sentence ``SubagentComms`` itself wrote for the outcome ("queued
    # behind the current step", "model switched", "paused") — this project's own prose,
    # of the same kind the other ack arms pass as ``AckDetail.detail``; the machine
    # fields (``job_id``/``outcome``/``resumed_from``) ride beside it, untouched.
    ("local_operator/session/runtime/server.py", "_child_ack", "detail"): (
        1,
        "the handle's own outcome sentence folded into the ack frame, not a peer code",
    ),
    # The same ``ask_dismiss`` token, read once more with the SAME ``str(... or "")``
    # coercion the ``_dispatch`` arm forwards with, so the app-signature attestation
    # (``asks.app_attest``) binds exactly what the session will receive. It is a
    # comparison key for ``AttestTable.consume``, never rendered and never peer prose.
    ("local_operator/session/runtime/server.py", "_ask_answer_stamp", "reason"): (
        1,
        "ask_dismiss closed-set token bound into the app attestation key, never rendered",
    ),
    # ``asks/answer_proof``'s verdict token, copied out as ``answer_proof.reason`` on
    # the reply to the phone relay. It is a closed machine code (``ok``, ``unsigned``,
    # ``signature_mismatch``, ...), never rendered to a person: the phone maps it to
    # its own copy, and the surfaced sentence for a refused proof is the phone's.
    ("local_operator/session/runtime/server.py", "RuntimeServer._judge_phone_answer", "reason"): (
        1,
        "ask answer-proof machine verdict token on the reply, never rendered to a person",
    ),
    # Not a mesh surface: the module joined the scan when its warm-import list named
    # ``local_operator.network.credentials.store`` (#5676). Both reads are older.
    ("local_operator/session/runtime/standby.py", "try_adopt", "reason"): (
        2,
        "the token this device's own spare runtime sends when it declines or retires "
        "(``_refusal``: ``other-venv``, ``tree-moved``); it goes to this process's log "
        "and the refill schedule, never to a person's screen and never from a peer",
    ),
    # ``lop wake``'s booking reason — likewise prose, and not a mesh value at all.
    ("local_operator/cli.py", "wake_command", "reason"): (2, "the wake booking's own prose"),
    # The hub-links CLI is a HUB surface, not a mesh one, and these tokens come
    # from the LOCAL hub_sync service's own vocabulary (``unsafe-publication``,
    # ``baseline-unknown``, ``mixed-lineage``, ...). They are authored on this
    # device by ``hub_sync.service._eligibility`` -- the same vocabulary the
    # `/hub` card and the desktop PATCH render for the identical field -- so
    # this is this device's own status token, never a peer's prose in need of
    # the mesh glosses. ``hub_links_command`` prints it in its table as the
    # machine token (the sibling of the policy state it sits beside), and
    # ``hub_link_set_command`` threads it into ``update_policy``'s
    # public-consent carve-out, which COMPARES it (the refusal that reaches a
    # person is ``LinkError``'s prose, humanized by the CLI's own error line).
    ("local_operator/cli.py", "hub_links_command", "reason"): (
        2,
        "the local hub_sync eligibility token, this device's own status vocabulary",
    ),
    ("local_operator/cli.py", "hub_link_set_command", "reason"): (
        1,
        "the local hub_sync eligibility token, compared by update_policy's consent carve-out",
    ),
    # The skills CLI's named refusal codes. Both surfaces route the value
    # through ``_reason_error`` + ``_skills_refusal``, which maps it to a human
    # sentence with a next action; the raw code is only ever a JSON machine
    # field, never the reason text a person reads. Declared per read because the
    # truthiness checks are not inside a glossing call.
    ("local_operator/cli.py", "_skills_publish", "reason"): (
        2,
        "the preview's named refusal code; glossed by _skills_refusal, raw only as a JSON code",
    ),
    ("local_operator/cli.py", "_skills_push", "reason"): (
        1,
        "the outbound outcome's named refusal code; glossed by _skills_refusal in the printed line",
    ),
    # The inspect page's own disposition prose. ``memory_inspect._disposition``
    # composes every sentence this read prints ("Already in the global bank; ...",
    # "No work/lane/progress marker; ..."), on this device, for a reader — the
    # ``reason`` key is the PREVIEW payload's, not a mesh wire field. This module
    # is in the scan only because it names ``local_operator.network`` for the
    # trusted-peer sync line. The guard is a proxy for "turns a value into text"
    # and it matches by field NAME, so the read is declared rather than renamed:
    # the key keeps its plain meaning for a future reader of the payload.
    ("local_operator/memory_cli.py", "_inspect_text", "reason"): (
        1,
        "the inspect page's own disposition prose, authored in memory_inspect._disposition",
    ),
    # ``lop update``'s prune notices read the plan's OWN reasons — the same sweep
    # vocabulary ``_cleanup_row`` above declares (``superseded, unreferenced`` /
    # ``the pointer's target`` / the removal-failed sentence), authored in
    # ``update.py`` for a reader and printed as the per-row parenthetical: one row
    # per decision from the snapshot path's ``prune_lines``, one line per removal
    # from the upgrade path's ``prune_notice_lines``. ``update.py`` entered this
    # scan when the relay roll's import (F6, #1972) spelled ``local_operator.network``;
    # both reads and their sentences predate that and nothing here is a wire value.
    ("local_operator/update.py", "prune_lines", "reason"): (
        1,
        "the prune vocabulary's own prose (one row per decision)",
    ),
    ("local_operator/update.py", "prune_notice_lines", "reason"): (
        1,
        "the prune vocabulary's own prose (the upgrade path's one line per removal)",
    ),
    # The team-signed runtime publish step of an install (``lop update``, the TUI's
    # ``/update``, a mesh update all reach it through ``install_into_generation``). Its
    # three string coercions -- the ``startswith("refused:")`` level test and the
    # warning's ``_TEAM_SKIP_REASONS`` lookup key plus fallback -- select a log level
    # or feed the module LOGGER only: the function returns ``None``, and the mesh update's
    # reply carries the installer subprocess's captured output, never logger records.
    # The codes are ``procname.publish_team_runtime_result``'s own local tokens, never a
    # peer's wire value, and the warning already says them in words via that table.
    ("local_operator/update.py", "_publish_team_runtime", "reason"): (
        3,
        "log-only (debug/warning); local procname codes, glossed by _TEAM_SKIP_REASONS",
    ),
    # The background-daemon parity reasons (PR #4175, "update: bring background
    # daemons onto the new build"). Every value is THIS device's own sentence about
    # its own processes, authored in two places and nowhere else: the recovery
    # prose in ``services._DAEMON_MODULES`` (``run `lop browser restart```, ...) or
    # ``services._wakes_left_reason`` / ``update.wake_children_deferral`` (the
    # live wake-children census), plus the refresh steps' own ``DaemonStatus.reason``
    # ("move pending, retrying in the background"). No peer writes any of them and
    # none arrives over a relay; they are declared, not glossed, because the
    # transport glosses would cut the recovery command at its colon or replace the
    # command the operator has to run with a generic "it did not answer". Same
    # class as the prune vocabulary above. ``services.py`` and ``update.py`` are in
    # this scan only because they name ``local_operator.network`` (services: the
    # relay import and its module in the daemon inventory; update: the relay roll).
    #   * ``stale_daemon_lines`` — the ``STALE daemon:`` row ``lop services status``
    #     and the update report print, ending in the daemon's recovery sentence.
    #   * ``_reconcile_with_processes`` — that same sentence folded into the
    #     supervised row's reason when ``ps`` proves the process still runs an old
    #     generation, so the report's row and the status row say one thing.
    #   * ``_rolling_receipt`` — the pending daemon's reason inside
    #     ``central_services_incomplete_reason``, the receipt's own account of why
    #     the run is not complete.
    ("local_operator/services.py", "stale_daemon_lines", "reason"): (
        1,
        "this device's own daemon recovery sentence (services._DAEMON_MODULES / wakes census)",
    ),
    ("local_operator/update.py", "_reconcile_with_processes", "reason"): (
        1,
        "the same local recovery sentence, folded into the supervised daemon's row",
    ),
    ("local_operator/update.py", "_rolling_receipt", "reason"): (
        1,
        "a local DaemonStatus.reason, quoted in central_services_incomplete_reason",
    ),
    #   * ``_broker_roll_refresh`` — this device's own secret-broker roll outcome
    #     (``secrets.roll.RollResult.reason``, a sentence authored for the reader,
    #     never a peer token), folded into the failed step's detail.
    ("local_operator/update.py", "_broker_roll_refresh", "reason"): (
        1,
        "this device's own broker-roll sentence (secrets.roll), never a mesh token",
    ),
    # Assigned to the payload's ``code`` key, not to a line: the human half of that
    # refusal is ``message``.
    ("local_operator/network/cli.py", "_cmd_service", "reason"): (1, "a payload key, not a line"),
    # ``lop network install`` carries the same shape: the install receipt's machine
    # reason is the payload's ``code``, never a rendered line; ``message`` is the
    # human half.
    ("local_operator/network/cli.py", "_cmd_install", "reason"): (1, "a payload key, not a line"),
    # ``lop network start`` on Linux when a missing unit had to be installed first:
    # the value read is the INSTALL receipt's own machine reason (``no_supervisor``
    # / ``isolated_home`` / ``enable_failed`` / ``not_serving``) and it rides the
    # payload's ``reason`` key — the same shape as ``_cmd_service`` above, again a
    # key rather than a line; the human half is ``error``.
    ("local_operator/network/relay.py", "_service_action_systemd", "reason"): (
        1,
        "the install receipt's machine reason, assigned to the payload's key",
    ),
    # The supervision honesty wrapper's one raw read (drill finding, 2026-10-04):
    # the guarded arm's machine reason, compared — never printed — to decide
    # whether a failed action may be enriched with live probe readings at all.
    # ``isolated_home`` must stay exactly as the arm wrote it (a sandboxed run is
    # not told about the real home's processes), so the comparison precedes the
    # enrichment; the sentence a reader sees is always ``error``.
    ("local_operator/network/relay.py", "_service_failure", "reason"): (
        1,
        "the arm's machine reason, compared to gate enrichment — never printed",
    ),
    # The Linux refresh arm's one raw read (2026-10-11, stale-relay memo): the
    # same wrapper's machine reason, compared — never printed — to pick which
    # clause the failure sentence carries (``not_restarted`` means the restart
    # was accepted and replaced nothing, the shape that must not read as a bare
    # refusal). The read gates the SENTENCE; every sentence rendered from it is
    # composed by ``launchd.build_move_failure``'s approved family, which never
    # quotes the token.
    ("local_operator/network/relay.py", "refresh_unit_if_stale", "reason"): (
        1,
        "the wrapper's machine reason, compared to pick the failure clause — never printed",
    ),
    # The install's supervision-conflict warning (2026-10-21, cloud-node-1): the
    # ``detail`` read is ``foreign_supervision``'s own composed SENTENCE ("a system
    # unit (<path>) also runs the relay; …"), never a wire token, joined with its
    # remedy into one ``steps`` line.
    ("local_operator/network/relay.py", "_install_systemd", "detail"): (
        1,
        "foreign_supervision's composed sentence, not a machine token",
    ),
    # The onboarding adapter COPIES the runner's own receipt row into the store's
    # six fields: ``detail`` here was composed by the runner a moment earlier
    # (never a peer's wire value), and this read is the field re-shape itself —
    # no sentence of it is printed from this site.
    ("local_operator/network/onboard_approvals.py", "append_receipt", "detail"): (
        1,
        "the runner's own receipt field, copied into the store row — not a wire read",
    ),
    # The provisioning transaction's capability half (S1): the borrow capability's
    # pair write is refused by THIS device's own store — ``set_member_capabilities``'s
    # literals (``not_admin``, ``unknown_member``, ``self_capabilities``,
    # ``unknown_capability``, ``not_grantable``, ``conflicting_change``), plus this
    # arm's own ``write_failed`` for the ``OSError`` half. THIS device's own
    # vocabulary (the shared glosses read the wire's), so the code is shown, as the
    # caveat's parenthetical (``borrow capability not applied (<code>)``): the receipt
    # records why the capability half did not land, and the same code rides
    # ``data["capability"]["reason"]`` for machines.
    ("local_operator/network/onboard.py", "OnboardRun.step_provision", "reason"): (
        1,
        "this device's own store-write refusal code, shown as the caveat's parenthetical",
    ),
    # The update verb's origin tail reads the MEMBER'S OWN reply sentence and puts it
    # on the human line as ``message`` — and that is the design's whole contract
    # ("report the member's own words", RU §3). The member's updater authors the
    # field as prose (``UpdateError``'s texts, the state sentences), so the read is a
    # PASS-THROUGH rather than a gloss: round 3 (M2/Q-R3-2) measured the gloss
    # RE-WORDING receipts into false states — `uv tool install failed: disk full` lost
    # its leading clause, and `…: E2BIG` / `[Errno 13] Permission denied: '…'` read as
    # "it did not answer" when the member had answered. The relay's DIAL seam in the
    # same function IS glossed (``resume.peer_reason_words``), because that one
    # carries the relay's wire tokens; the two registers must not swap verdicts.
    ("local_operator/network/meshupdate.py", "update_peer", "reason"): (
        1,
        "the member's own receipt sentence, authored-for-a-reader prose passed "
        "through verbatim (the design's 'the member's own words'); glossing it "
        "re-worded receipts into false states (round 3, M2/Q-R3-2)",
    ),
    ("local_operator/network/meshrestart.py", "restart_after_reply", "reason"): (
        2,
        "the member's busy receipt and its own supervisor's failure text, passed "
        "verbatim into the member outcome; these are answered prose, not dial tokens, "
        "and the peer-reason gloss would rewrite the actual refusal",
    ),
    ("local_operator/network/meshrestart.py", "_confirm_restart", "reason"): (
        1,
        "the member's post-acceptance busy/failure prose returned in its evidence "
        "outcome; this is the member's answered sentence, not a dial token",
    ),
    ("local_operator/network/meshrestart.py", "restart_peer", "reason"): (
        2,
        "the member's own busy or bad-response prose, passed through verbatim like "
        "meshupdate's receipts rather than rewritten by the transport-reason gloss",
    ),
    # The relay's OWN sentence for a session op (``runtime joining``), printed verbatim
    # on purpose: the wire facts (``outcome``/``engaged``/``admitted``) are the booleans
    # beside it, and UX round 3 removed the second copy of those from these lines.
    ("local_operator/network/cli.py", "_cmd_sessions", "detail"): (
        6,
        "the relay's own sentence — the 4th read is the model receipt's detail, which "
        "says why a requested model was not applied; the 5th is the first turn's CAUSE, "
        "the owner runtime's own error sentence (the provider's reason, e.g. a rate "
        "limit or an expired login), carried verbatim on purpose: it is the one fact "
        "that tells the reader whether to retry, re-auth or pick another model; the "
        "6th is the create-idempotency sentence (``create_unconfirmed``/``replayed``) "
        "the relay composes in ``_settle_lost_create``/``_create_replay_reply``",
    ),
    # The create-idempotency sentence (PR #3827) on the agent tool's mesh spawn: the
    # relay's OWN prose — ``RelayServer._create_replay_reply`` on the owner, or the
    # requesting relay's ``_settle_lost_create`` — saying the first prompt's
    # admission was not observed by this call. NOT GLOSSED because the gloss would
    # break it: ``peer_reason_words`` reads the ``(CLI: `lop …`)`` colon as a stage
    # prefix and keeps only the tail. Same class as ``_cmd_sessions`` above.
    ("local_operator/tools/builtin.py", "_sessions_spawn_mesh", "detail"): (
        1,
        "the relay's own create-idempotency sentence (replayed / reply lost), shown "
        "verbatim because the gloss would cut it at its `CLI:` colon",
    ),
    # The owner runtime's own reply sentence for a ``--send --mailbox`` delivery,
    # stored as the receipt's ``receipt`` and printed as ``<peer>: <sentence>``. Kept
    # raw because an EMPTY reply must stay empty (``mailbox_receipt_lines`` prints
    # nothing then) and ``peer_reason_words`` never returns empty — it would print
    # "it did not answer" under a message that was delivered. Read in
    # ``_deliver_mailbox``, the one delivery helper both the viewer and the
    # view-free mailbox paths share.
    ("local_operator/network/cli.py", "_deliver_mailbox", "detail"): (
        1,
        "the owner's own mailbox-delivery sentence, attributed to the peer; empty "
        "stays empty, which the never-empty gloss cannot express",
    ),
    # ``_op_session_create`` hands the owner's first-turn cause to the requesting
    # device (``_prompt_on``'s ``detail``). DELIBERATELY RAW, and the counter-example
    # to this file's rule rather than an exception to its spirit: the value is the
    # OWNER's own sentence — its runtime's ``FirstTurnFailed`` message, which is the
    # provider's error text (agent review round 1, MAJOR-3) — and paraphrasing it
    # here would replace the model's actual reason with this side's guess about it.
    # The other ``detail`` values on this op stay the relay's own composed prose.
    ("local_operator/network/relay.py", "RelayServer._op_session_create", "detail"): (
        1,
        "the owner's own sentence for a failed first turn — the provider's error text, "
        "carried verbatim to the requester rather than paraphrased",
    ),
    # The move's arrival engage, when the caller asked for one (``engage_on_arrival``).
    # ``detail`` is the ENGAGE PATH'S OWN SENTENCE — ``RelayServer.engage_session``
    # answers in ``net_session_engage``'s vocabulary and ``_engage_failure_detail``
    # composes it as prose for a person (it curates the device name IN and the spawned
    # child's traceback OUT) — so the CLI prints it as the reason a runtime did not
    # start, which is what the caller needs to tell an engagement failure from a move.
    # Same class as ``_cmd_sessions`` above, and declared for the same reason.
    (
        "local_operator/cli.py",
        "_sessions_move_words",
        "detail",
    ): (1, "the engage path's own sentence, printed as why the runtime did not start"),
    # The hub publish preview's per-unresolved explanation: SERVER-AUTHORED prose for
    # the publisher who submitted the document — it explains the publisher's OWN value
    # ("may be a project code name"), design p2p3 §7.3 renders the sentence on screen
    # by intent, and nothing about it is a peer's mesh token (the reference VALUES are
    # the publisher's own, and the ids beside it are preview-local).
    ("local_operator/cli.py", "_render_preview", "reason"): (
        1,
        "the preview's explanation of the publisher's own submitted value, "
        "rendered by design (§7.3)",
    ),
    # The push's per-peer report: ``reason`` here is the CONFLICT's own sentence (the
    # peer composed it), printed verbatim so a person learns why a row was refused.
    # The refusal/conflict SENTENCES this module composes around the peer's own
    # reports (``_describe_rows`` builds ``kind 'name' (reason)`` for a person), and
    # ``_apply_agent``/``_apply_team`` read the recorded row's origin to name it.
    ("local_operator/network/definitions.py", "_describe_rows", "reason"): (
        1,
        "the peer's own reason word, rendered for a person",
    ),
    # The MCP definition bundle's own describe: same shape, same sentence rules —
    # a peer's or a rig's row rendered as ``kind 'name' (reason)`` for a person.
    ("local_operator/network/mcpdefs.py", "_describe_rows", "reason"): (
        1,
        "the sender's or rig's reason word for a withheld/refused row, rendered for a person",
    ),
    # The MCP push's per-peer report: the peer's own conflict and refusal
    # sentences, printed verbatim — the same two classes `_cmd_definitions` prints.
    ("local_operator/network/cli.py", "_cmd_mcp", "reason"): (
        2,
        "the peer's own conflict and refusal sentences, printed verbatim",
    ),
    # The skill bundle (network/skillsync.py) mirrors the MCP bundle: every ``reason``
    # it carries is a composed sentence, never a machine token -- the receiver's
    # ``_refused``/``_decide``/``_ownership_reason`` prose, the sender's own "kept"
    # sentences, a scan's ``LocalSkill.reason``, or an exception's message.
    # ``_push_locked`` copies the peer's sentence into the per-peer outcome row;
    # ``_describe`` and ``_cmd_skills`` (push report + local listing) print it.
    ("local_operator/network/skillsync.py", "_push_locked", "reason"): (
        1,
        "carries the peer's own refusal/conflict sentence into the outcome row verbatim",
    ),
    ("local_operator/network/skillsync.py", "_describe", "reason"): (
        1,
        "the peer's or this device's refusal sentence, rendered as ``name (reason)``",
    ),
    ("local_operator/network/cli.py", "_cmd_skills", "reason"): (
        2,
        "the push report's per-skill sentence and the local listing's composed "
        "will-not-travel sentence, printed verbatim",
    ),
    # The MCP credential repair verb reads its OWN skip vocabulary. The rows come
    # from ``placement.grant_key_set`` and this handler's ``local-only`` check in
    # process (``no_local_credential``, ``local_only``, ...); ``--json`` carries
    # them as machine tokens and the human line only counts them. No peer prose
    # can reach this read.
    ("local_operator/network/cli.py", "_cmd_mcp_credentials", "reason"): (
        2,
        "this device's own grant-skip code (a --json machine token) plus the "
        "credential-status pass's locally composed, value-free sentence",
    ),
    # The three readers of that credential-status sentence. It is authored HERE,
    # by ``mcp.credential_status`` — "sign in again on <owner>", "not yet synced —
    # run ..." — bounded at composition and carrying names only. None of these is
    # a peer's prose and no value can reach them.
    ("local_operator/mcp/manager.py", "McpManager.credential_reason", "reason"): (
        1,
        "the local credential-status sentence, composed on this device",
    ),
    ("local_operator/mcp/manager.py", "McpManager._credential_hint", "reason"): (
        1,
        "the local credential-status sentence, composed on this device",
    ),
    ("local_operator/network/cli.py", "_render_mcp_credential_row", "reason"): (
        1,
        "the local credential-status sentence, composed on this device",
    ),
    # ``_dedupe_skip_rows`` reads the same local code only to form the dedupe
    # identity: compared, never rendered.
    ("local_operator/network/cli.py", "_dedupe_skip_rows", "reason"): (
        1,
        "the same local skip code, compared for deduplication — never rendered",
    ),
    # Three reads: the push's per-row conflict line, the push's custom-instructions
    # outcome line, and ``state``'s recorded custom-instructions conflict — every one
    # the peer's (or, for ``state``, this device's own apply's) conflict sentence,
    # printed verbatim so a person learns why the head's copy was not installed.
    # Two more (the subagent-tiers singleton): the push's tiers outcome line and
    # ``state``'s recorded tiers conflict, the same two classes as the instructions.
    ("local_operator/network/cli.py", "_cmd_definitions", "reason"): (
        5,
        "the peer's own conflict sentence, printed verbatim",
    ),
    # The custom-instructions singleton's report: the push copies the peer's apply
    # sentence (``push_to_peer``) or the conflict the peer recorded for this exact
    # revision (``_instructions_to_send``) into its per-peer result, which the CLI
    # line above renders. Relayed, never composed from a token.
    # Kept in the sender's own index to tell "still the same refusal" from a new one.
    # What a person reads is ``row_conflict_notice``, which quotes a peer's sentence
    # only through ``_describe_rows`` above.
    ("local_operator/network/definitions.py", "note_refusals", "reason"): (
        1,
        "the peer's row-refusal sentence, stored to dedupe the one-time notice",
    ),
    # The hub subscription runner joined this scan only because it asks the mesh which
    # rows a paired device keeps up to date. Both reads are the HUB's skip codes for an
    # unattended push, saved on the item; no peer or relay writes them.
    ("local_operator/hub_sync/runner.py", "HubSyncRunner._push_due", "reason"): (
        2,
        "hub push skip codes persisted on the item, not mesh reasons",
    ),
    ("local_operator/network/definitions.py", "push_to_peer", "reason"): (
        2,
        "the peer's custom-instructions and subagent-tiers apply sentences, relayed "
        "into the push report",
    ),
    ("local_operator/network/definitions.py", "_tiers_to_send", "reason"): (
        1,
        "the peer's recorded subagent-tiers conflict sentence, relayed into the report",
    ),
    ("local_operator/network/definitions.py", "_instructions_to_send", "reason"): (
        1,
        "the peer's recorded custom-instructions conflict sentence, relayed into the report",
    ),
    # The peer-voiced kept-own-copy sentence falls back to the peer's own reason only
    # for an older node whose report carries no ``code`` (PR #3829 round 1, Q-2).
    ("local_operator/network/definitions.py", "instructions_conflict_notice", "reason"): (
        1,
        "an older node's custom-instructions conflict sentence, quoted when it sent no code",
    ),
    # The mobility slice's wire transport reads the ACK'S ``detail`` key - the
    # envelope field itself, never rendered to anyone: what a surface renders is the
    # ``message`` INSIDE it, and the codes beside it are what a front end branches on.
    (
        "local_operator/network/mobility.py",
        "LinkTransport.ask",
        "detail",
    ): (1, "the ack's own payload key, not a rendered reason"),
    # ``hand_off_session_dir``'s ``HandOffOutcome.reason``: a cause THIS device
    # composed (``session/cleanup.py``'s guard sentence, the receipt failure, the
    # rename's ``OSError``), put in the refusal sentence so the person who asked for
    # the move can act on it (QA round 1, Q-4). No peer writes it and nothing
    # crosses the wire.
    (
        "local_operator/network/mobility.py",
        "_source_commit_claimed",
        "reason",
    ): (1, "this device's own handoff cause, printed in its own refusal"),
    # The refusing device's code and sentence, handed to ``refusal_from_pairing``, whose
    # code-to-sentence map is what a person reads (Q-R3-3).
    ("local_operator/network/cli.py", "_finish_pairing", "detail"): (
        1,
        "input to the sentence map (the read moved here when the joining half was "
        "split from the parking half)",
    ),
    ("local_operator/network/cli.py", "_finish_pairing", "reason"): (
        1,
        "input to the sentence map (moved with the abort frame it reads)",
    ),
    # The same two reads on the DRAIN path: the share list is the first sealed
    # record after ``welcome``, and the frame that can stand there instead of it is
    # the pair abort — its ``reason``/``detail`` go through ``refusal_from_pairing``
    # (the same sentence map as ``_finish_pairing`` above), never to a line raw.
    ("local_operator/network/cli.py", "_drain_pair_offer", "detail"): (
        1,
        "input to the sentence map, with the abort it was read from",
    ),
    ("local_operator/network/cli.py", "_drain_pair_offer", "reason"): (
        1,
        "input to the sentence map, with the abort it was read from",
    ),
    # The tool's digest of a session VERB: the owner's own sentence for the op
    # ("runtime joining", "nothing to stop"), carried verbatim exactly as the CLI's
    # receipt carries it, because a flag and its English translation on two lines is
    # the duplication UX round 3 removed.
    (
        "local_operator/network/tool.py",
        "_render",
        "detail",
    ): (
        1,
        "the peer's own sentence for a session op, rendered verbatim (doctor's "
        "rows gloss through doctor_detail_words; the readiness rows moved to "
        "readiness.render_check_lines)",
    ),
    # The sessions TOOL's remote receipts (PR-B, ``sessions-remote-tools.md``
    # §3C): ``detail`` is the RELAY's own sentence for the act — the engage
    # sentence, and the stop ladder's outcome line — rendered verbatim as the
    # tool receipt, exactly the vocabulary the ``network/tool.py`` ``_render``
    # entry above declares; the machine facts (``engaged``/``outcome``) are
    # the structured keys beside it.
    ("local_operator/tools/builtin.py", "_sessions_resume_mesh", "detail"): (
        1,
        "the relay's own sentence for the engage, rendered verbatim as the receipt",
    ),
    ("local_operator/tools/builtin.py", "_sessions_pull_result", "reason"): (
        1,
        "_sessions_pull_landing takes the caller's local _PadRefused message, never the "
        "peer receipt's reason, to explain why the verified file stayed in the store only",
    ),
    # The idle-only remote stop: ``detail`` is the OWNER's ``StopOutcome.line``,
    # the English fallback ``_sessions_receipt`` uses only when no keyed receipt
    # matches the owner's ``method``/``reason``; ``reason`` is the owner's closed
    # token (busy/wake/old_owner/unanswered) that picks that keyed receipt. The
    # CLI's ``--stop-if-idle`` human line picks the same keyed sentence from
    # ``reason`` (UX round 1 U5) and prints the owner's sentence otherwise.
    ("local_operator/tools/builtin.py", "_sessions_stop_peer_idle", "detail"): (
        1,
        "the owner's own idle-only stop sentence, the fallback when no keyed receipt matches",
    ),
    ("local_operator/tools/builtin.py", "_sessions_stop_peer_idle", "reason"): (
        1,
        "the owner's closed refusal token, which only selects a keyed wire.sessions receipt",
    ),
    ("local_operator/network/cli.py", "_stop_if_idle_line", "detail"): (
        1,
        "the owner's own idle-only stop sentence, the fallback when no keyed receipt matches",
    ),
    ("local_operator/network/cli.py", "_stop_if_idle_line", "reason"): (
        1,
        "the owner's closed refusal token, which only selects a keyed wire.sessions receipt",
    ),
    # The readiness report's own sentences. Capability rows are COMPOSED as prose in
    # ``readiness.py`` (the machine token rides ``code``, which no surface here
    # prints); the CLI renders those sentences and the summary fragments reuse them.
    # The reading for reachability rows READS the stage code only to classify it —
    # every sentence it returns is authored in one place — and the one verbatim arm
    # is the no-relay fallback's own prose row.
    # The ``uplink`` rows (``network.uplink``) carry a detail this device composed
    # from its own catalogue (``cli.network_uplink``) — localized prose, never a
    # peer code — so both renderers print it as written.
    ("local_operator/network/cli.py", "_cmd_doctor", "detail"): (
        1,
        "uplink row detail is this device's own localized sentence, not a peer code",
    ),
    ("local_operator/network/readiness.py", "uplink_lines", "detail"): (
        1,
        "uplink row detail is this device's own localized sentence, not a peer code",
    ),
    ("local_operator/network/readiness.py", "reachability_reading", "detail"): (
        1,
        "classifier input; the returned sentences are authored here, never echoed",
    ),
    # The doctor-dialect classifier (drill finding, 2026-10-03): the value read is
    # the PROBE'S OWN machine code — compared against the producer's constants so
    # a rename cannot drift it, and never printed from this site (the renderers
    # gloss through ``doctor_detail_words``).
    # The failover sentence (remote routing sync): reads the row's OWN detail,
    # just built by ``model_credential_row``'s glossing renderers, and appends a
    # sentence authored in ``routing_sync.failover_sentence``. Nothing from a
    # peer's raw reason is echoed.
    ("local_operator/network/readiness.py", "_attach_failover", "detail"): (
        1,
        "appends to this device's own rendered row detail; no peer reason is echoed",
    ),
    ("local_operator/network/readiness.py", "_did_not_lead", "detail"): (
        1,
        "classifier input (the probe's own code, compared against the producer's "
        "constants); the row's sentence is rendered by the glossing renderers",
    ),
    # The scope rule's classifier (F9; design round 1, D3): the same dialect read
    # as ``_did_not_lead`` — the probe's own code, compared against the producer's
    # constants (plus ``observed.outcome`` when present) — and never printed from
    # this site; the reading is rendered by the glossing renderers.
    ("local_operator/network/readiness.py", "_no_answer_row", "detail"): (
        1,
        "classifier input (both dialects' codes, compared against the producers' "
        "constants); the row's sentence is rendered by the glossing renderers",
    ),
    # The live-link silence classifier (#4110): the same dialect read as
    # ``_no_answer_row`` — the probe's own code, compared against relay's
    # ``DETAIL_NO_ANSWER`` / ``CONNECT_FAILED_PREFIX`` — returning only a bool that
    # decides whether a live link covers the row. Nothing from it is printed.
    ("local_operator/network/readiness.py", "_silent_row", "detail"): (
        1,
        "classifier input (the probe's own code, compared against the producer's "
        "constants); returns a bool, never rendered",
    ),
    # The default-model frame (PR #2923): ``model_credential_row`` wraps the verdict
    # chain's OWN sentence for the NOT_SHARED / NO_CREDENTIAL arms in the clause that
    # names the peer's default and the create refusal. That ``detail`` is composed in
    # ``_model_credential_verdict`` in this module (never a peer's token -- the token
    # rides ``code``, which the frame checks and leaves alone), so a gloss would map a
    # sentence, not a token; it is nested verbatim and rendered by
    # ``render_check_lines`` like every other row.
    ("local_operator/network/readiness.py", "model_credential_row", "detail"): (
        1,
        "nests the verdict chain's own composed sentence in the default-model frame; "
        "the machine token stays in `code`",
    ),
    (
        "local_operator/network/readiness.py",
        "render_check_lines",
        "detail",
    ): (
        1,
        "the ONE render loop both surfaces use (round 1, NIT-2); the row's own "
        "composed sentence, the machine token stays in `code`",
    ),
    ("local_operator/network/cli.py", "_ready_failure", "detail"): (
        2,
        "the summary reuses the same composed sentence (readiness arm + fallback arm)",
    ),
    # The credential listing's `skipped` rows (review round 5, NIT 2). THIS VOCABULARY
    # IS THIS DEVICE'S OWN, which is why the token is shown rather than glossed or
    # mapped to prose: `pull_placement` BUILDS the list in-process (`busy`,
    # `malformed_document` — two literals in `credentials/client.py`), so no peer's
    # prose can ever reach it, unlike the mesh reasons the glosses exist for. The
    # remedy in that sentence is authored here, and the same token rides the `--json`
    # payload for a script.
    # ...plus (review round 5) the four reads `credentials --repair` added: the
    # ``skipped:``/``still refused:``/``repair:`` lines. Every value they print is
    # authored on THIS device -- ``_skip``'s literals and the no-askable branch's
    # prose in this file, and ``HealOutcome.sentence``, which ``healing.repair_for``
    # composes from the cause and the owner's NAME (the bearer never leaves the
    # client's cache). The one token that can appear is an owner code this build
    # cannot classify, quoted inside the sentence that sends the operator at
    # ``lop network doctor`` -- deliberate, and not a peer's prose.
    ("local_operator/network/cli.py", "_cmd_credentials", "reason"): (
        5,
        "the credential client's own two-token skip vocabulary plus the repair "
        "receipt's locally composed sentences (skips, no-askable prose, "
        "healing.repair_for), none of them peer prose",
    ),
    # The incident receipt's per-peer rows: ``reason`` here is either the PEER'S OWN
    # refusal sentence (the authoriser's prose, carried verbatim — the panicking device
    # has no other window onto the peer) or this device's own note about the wait
    # ("no answer inside 2s", "no live link to that device right now"). Neither is a
    # machine token from the mesh's ``reason`` vocabulary, so there is nothing for a
    # gloss to map: `Q-R1-2` is precisely the case where withholding the peer's own
    # sentence left the operator unable to tell a refusal from a delivery.
    ("local_operator/network/cli.py", "_peer_report_lines", "reason"): (
        1,
        "the peer's own refusal sentence, or this device's own words for a wait",
    ),
    # Carried into the catalog row (a ``str()`` coercion, not a render). The row is
    # painted by ``network_cli._peer_line`` and the TUI panel, both through the gloss.
    ("local_operator/network/projection.py", "RelayPeerCatalog._parse_peers", "reason"): (
        1,
        "carried into the row; its renderers are glossed",
    ),
    # The peer's own sentence for an engage op, surfaced as a ProjectionRefusal message.
    ("local_operator/network/projection.py", "RemoteOwner.engage", "detail"): (
        1,
        "the peer's own refusal sentence",
    ),
    # Frame fields copied into audit records and ``set_trust(reason=…)``: the audit
    # trail is the machine register (`lop network log` prints the record verbatim on
    # purpose, and its ``remedy`` field is the human one).
    ("local_operator/network/relay.py", "RelayServer._pair_confirm_legacy", "reason"): (
        1,
        "an audit-record field",
    ),
    ("local_operator/network/relay.py", "RelayServer._ctl_panic", "reason"): (
        1,
        "an audit-record field",
    ),
    ("local_operator/network/relay.py", "RelayServer._ctl_trust", "reason"): (
        1,
        "an audit-record field",
    ),
    ("local_operator/network/relay.py", "RelayServer._op_panic", "reason"): (
        1,
        "an audit-record field",
    ),
    # THIS device's OWN runtime's sentence, when a create's model choice was not taken
    # (``_set_model_on``), recorded as the ``detail`` of the local audit event
    # ``session.create.warm_failed``. It is not a peer's reason token — the mesh's
    # glosses have nothing to say about it — and it goes into an audit record rather
    # than onto a screen, so a fixed sentence here would lose the runtime's own words
    # from the one line an operator reads.
    ("local_operator/network/relay.py", "RelayServer._warm_after_create", "detail"): (
        1,
        "this device's own runtime sentence, recorded in the local audit log",
    ),
    # THE PEER'S OWN SENTENCES ABOUT THE CREATE IT JUST DID, carried as the reply's
    # declared ``detail`` and ``model.detail`` fields (review round 1, MAJOR 2 — the two
    # reads this declaration counts are the two fields that used to be DROPPED at this
    # boundary). Prose rather than a token from the mesh's glossed vocabulary: only the
    # hosting device knows why its runtime has not joined or why its model choice was
    # not taken. The fields BESIDE them are what a renderer branches on
    # (``warming``/``admitted``/``model.applied``), never these sentences, which is the
    # same rule the relay's own audit record follows.
    ("local_operator/server/routes/desktop_sessions.py", "_create_session_impl", "detail"): (
        2,
        "the peer's own sentences, carried as declared reply fields",
    ),
    # The desktop composer's ``POST …/children/{id}/messages`` reply (``ChildMessageReceipt``)
    # carries the owner runtime's own ``detail`` sentence for the admitted message
    # beside the typed fields the client branches on (``outcome``/``job_id``), the
    # same shape ``create_session`` declares two rows up. Prose written by this
    # project's ``SubagentComms`` on the owner, not a glossable token.
    ("local_operator/server/routes/desktop_sessions.py", "child_message", "detail"): (
        1,
        "the owner runtime's own admission sentence, carried as a declared reply field",
    ),
    # Carried into ``SessionRow.unreachable_reason`` / ``UnansweredPeer.reason``.
    # The sidebar tooltip and remote-open refusal use ``peer_reason_words``;
    # the park detector reads ``UnansweredPeer`` without publishing it.
    ("local_operator/session/peer_rows.py", "_read", "reason"): (
        2,
        "carried; both readers gloss or hide it",
    ),
    # The exact-id lookup gets the relay's peer block, not the remote row's:
    # ``_peer_catalog_rows_for`` stamps it before ``_ctl_peer_facts`` returns it.
    # Even a nonempty reason is data here, not the refusal shown to a person.
    ("local_operator/session/peer_rows.py", "owner_session_row", "reason"): (
        1,
        "carried via PeerFacts into _read; unreachable_peer_sentence uses peer_reason_words",
    ),
    # The credential/attention/tunnel/loop vocabularies. Adjacent surfaces, none of them
    # the mesh's: these reasons are authored for their own line and are not read here.
    ("local_operator/tui/app.py", "OperatorApp._credential_remote_flow", "reason"): (
        2,
        "not a mesh reason",
    ),
    ("local_operator/tui/app.py", "OperatorApp._poll_completion_attention", "reason"): (
        1,
        "not a mesh reason",
    ),
    ("local_operator/tui/app.py", "OperatorApp._poll_tunnel_park", "reason"): (
        1,
        "not a mesh reason",
    ),
    ("local_operator/tui/app.py", "OperatorApp._store_inline_credentials", "reason"): (
        1,
        "not a mesh reason",
    ),
    ("local_operator/tui/app.py", "_loop_status_line", "reason"): (1, "not a mesh reason"),
    # Hub links, again this device's own vocabulary: the toggle handler reads
    # the service's eligibility token to thread it into ``update_policy``'s
    # carve-out (COMPARED, never painted -- the notice that reaches the user is
    # ``LinkError``'s prose, per round-3 D19).
    (
        "local_operator/tui/app.py",
        "OperatorApp.on_hub_links_panel_policy_toggle_requested",
        "reason",
    ): (
        1,
        "the local hub_sync eligibility token, compared by update_policy's consent carve-out",
    ),
    # Idle compaction's decline journal: ``planned.reason`` is the session's OWN
    # compaction refusal token (a ``CompactionOutcome`` from ``_plan_compaction``),
    # prefixed ``refused:`` into the ``why`` of a COMPACTION_IDLE_DECLINED_TYPE
    # transcript record. That record is anti-thrash bookkeeping no surface reads
    # back or renders, and the token never came from a peer.
    # Lost-owner recovery's "was this a build refresh?" test: ``record.reason`` is
    # this device's OWN ``runtime-exit.json`` reason (``journal.write_exit_record``,
    # written by the refresh exits in ``process.py``), read only for local
    # placements. The ``str()`` coercion feeds ``.startswith("retiring")`` and the
    # function returns a bool; the raw value never reaches text or a peer.
    (
        "local_operator/session/attached.py",
        "AttachedSession._lost_owner_retired_for_refresh",
        "reason",
    ): (
        1,
        "the local exit record's own reason, prefix-tested into a bool, never rendered",
    ),
    ("local_operator/session/session.py", "Session._run_idle_compaction", "reason"): (
        1,
        "the session's own compaction refusal token, journalled as bookkeeping, never rendered",
    ),
    # Economic compaction's two decline paths mirror the idle journal above:
    # the planner's refusal and the economic gate's recheck verdict are LOCAL
    # machine tokens, prefixed into ``why`` by _journal_economic_decline. It
    # appends COMPACTION_ECONOMIC_DECLINED_TYPE as a custom bookkeeping record,
    # not a message; _economic_declined_at reads only marker_id/context_tokens
    # for growth gating. Neither token is rendered as a human explanation.
    ("local_operator/session/session.py", "Session._maybe_economic_compact", "reason"): (
        2,
        "local planner/gate refusal tokens journalled for economic growth gating, never rendered",
    ),
    # A node site card's signed decision the browser bridge refused: ``reason`` is
    # the bridge's machine refusal code (``unsigned_decision``/``no_approver``/
    # ``wrong_key``/``bad_signature``/...). The ``str()`` coercion only keys a
    # lookup into this project's own refusal copy (``browser_site_approval``),
    # and the raw token travels on as the answer's machine ``code`` field —
    # the person reads the mapped sentence, never the token.
    ("local_operator/session/session.py", "Session.site_decide", "reason"): (
        1,
        "the bridge's refusal code, mapped to this project's own refusal copy and "
        "returned as a machine code field, never rendered",
    ),
    # The same refusal on a SUBAGENT's site card (PR #4283): ``site_decide`` hands
    # the card to ``_site_decide_bound`` with its own ``_refuse``, and the bound path
    # reads the bridge's ``applied: false`` code exactly as above -- ``str()`` keys
    # ``_site_not_applied_copy`` (one mapping shared with the host's own cards), and
    # the raw token rides only in the answer's machine ``code`` field.
    ("local_operator/session/session.py", "Session._site_decide_bound", "reason"): (
        1,
        "the bridge's refusal code on a subagent's card, mapped to the same refusal "
        "copy and returned as a machine code field, never rendered",
    ),
    # Completion verification context synthesis (PR #5261): checks whether a local
    # ``ask_withdraw`` tool call's own ``reason`` argument equals ``answered_in_chat``
    # before appending the scrubbed Q&A to Critic's request context. Never reads a
    # peer mesh reason token and never renders ``reason``.
    (
        "local_operator/session/session.py",
        "Session._verification_request_context",
        "reason",
    ): (
        1,
        "local ask_withdraw tool-argument predicate (answered_in_chat), never rendered",
    ),
    # The move queue's record projection: ``detail`` is the RECORD'S OWN phase
    # sentence, copied into the receipt payload a front end reads — the same
    # class as the ack's payload key above. Nothing renders it into a line in
    # this function, and the record being projected is this device's own queue
    # row, not a peer's reason token in need of a gloss.
    ("local_operator/network/move_queue.py", "payload", "detail"): (
        1,
        "the record's own detail, projected into the receipt payload, not rendered",
    ),
    # ``local_operator/tools/builtin.py`` became a mesh surface when the github
    # adapter's import joined the file (the scanner's marker is the
    # ``local_operator.network`` reference, and the base file held none). The reads
    # below predate that and none is a mesh value: the browser file transfer's own
    # intake/refusal rows carry locally composed reasons (``too_large``,
    # ``max_depth``, per-file verdicts), and ``_execute_bash`` prints the ABORT
    # SIGNAL's own ``reason`` — authored in this process by the canceller for the
    # tool result's abort line, never a peer's prose.
    ("local_operator/tools/builtin.py", "_browser_download", "reason"): (
        5,
        "the browser transfer's own refusal reasons (locally composed rows), never a "
        "mesh value; the module joined the scan with the github adapter's import",
    ),
    ("local_operator/tools/builtin.py", "_browser_upload", "reason"): (
        1,
        "the browser upload intake's own reason field — same family as "
        "_browser_download, locally composed",
    ),
    ("local_operator/tools/builtin.py", "_host_holds_no_recording", "reason"): (
        1,
        "the browser host's own record_* refusal token, compared against a fixed set "
        "to decide whether a capture can still be running; never rendered, and a "
        "browser host's value, not a mesh peer's",
    ),
    # A tab a finished child handed to this session (``browser_bridge.handoff``)
    # is listed with the child's retain reason. That reason is the child's own
    # resource record's ``retention``, written only in this process: the browser
    # tool's ``retain`` action (the agent's own ``text``), "pending site
    # approval", or the subagent runner's "paused scope" — never a peer's prose.
    # ``harness/subagent.py`` entered this scan when the tier-refusal remedy began
    # reading this device's tier state (``keeps_own_tier_map`` imports
    # ``local_operator.network.definitions``, PR #3951). Its two reads predate that
    # and are the child's own provider-failover edge, not a peer value.
    ("local_operator/harness/subagent.py", "_make_relay", "reason"): (
        2,
        "``ModelSwitchEvent.reason``: this process's own provider-failover reason "
        "for a pinned child's model hop, recorded on the job row and rendered in "
        "the fallback notice; authored by the local failover chain, never a mesh "
        "or peer token",
    ),
    ("local_operator/tools/builtin.py", "_format_bridge_tab", "reason"): (
        1,
        "the handed tab's retain reason — the child's own resource record "
        "retention, written by this process's browser tool or subagent runner, "
        "never a mesh value",
    ),
    ("local_operator/tools/builtin.py", "_execute_bash", "reason"): (
        3,
        "``AbortSignal.reason``: the abort's own reason, authored in this process by "
        "the canceller for the abort line of the tool result, never a peer's prose; "
        "the third read is _scoped_start_abort_line, the local canceller's own reason "
        "for a call aborted during a failed scoped start, not a mesh- or peer-supplied code",
    ),
    ("local_operator/tools/builtin.py", "_queue_as_job", "reason"): (
        1,
        "``HeavyClass.reason``: the label ``heavy_lease.is_heavy`` composes in this "
        "process from the command's own text or its ``memory_mb``, printed so the QUEUED "
        "line says why the command counts as heavy; never a mesh- or peer-supplied code",
    ),
    # The todo store's own blocked-item reason, read by ``todo_fingerprint`` to
    # build the guardrail's latch fingerprint: authored on this device by the
    # ``todo`` tool's ``block`` op — this device's own list, never a mesh or peer
    # token. THIS read compares it and renders nothing; the surfaces that do
    # display it (``_todo_rows``' view/receipt rows, the TUI panel's item row,
    # and the turn-boundary reminder to the model) all show the operator's own
    # blocked reason as the condition to re-check.
    ("local_operator/tools/builtin.py", "todo_fingerprint", "reason"): (
        1,
        "the todo store's own blocked reason (authored by the todo tool's block "
        "op), compared in the latch fingerprint — this read renders nothing; the "
        "surfaces that display it show this device's own list, not a mesh token",
    ),
    # ``mobile/daemon.py`` joined this scan with the mesh half's own import
    # (``MeshRefusal``) — the base file named ``local_operator.network`` nowhere.
    # The read below predates that and is not a mesh value: it is the session's
    # OWN attention record's reason, authored on this device by the runtime's
    # cut-off classifier (``session/attention.py`` stores ``render_cut_off_reason``'s
    # sentence plus the machine token), the same field the TUI poller reads
    # (``_poll_completion_attention`` above, declared "not a mesh reason"). It
    # feeds ``harness/rows.py``'s ``completion_notice``, the row builder both
    # surfaces share, so the phone's notice sentence and the TUI's cannot
    # disagree; no peer's wire token reaches this site.
    ("local_operator/mobile/daemon.py", "_projection_frame", "reason"): (
        1,
        "the session's own attention record's reason, fed to the shared "
        "completion_notice row builder — never a peer's wire value; the module "
        "joined the scan with the mesh half's MeshRefusal import",
    ),
    # S3a's own reads of the MEMBER's receipt sentence: ``detail`` is where the
    # classified answer's prose (RU §6.1's "2 sessions busy since 10:02" class)
    # lands in the record's per-member entry, and these two sites PASS it there
    # — ``step_record`` writes it into the receipt and the member's state line,
    # ``_audit_member_state`` into the origin's member row's ``reason``. Same
    # contract as ``update_peer`` above (the member's own words, never
    # re-worded; the gloss's vocabulary does not cover a member's receipt).
    ("local_operator/network/rollouts.py", "step_record", "detail"): (
        2,
        "the member's own receipt prose, passed onto the record's receipts "
        "verbatim (RU §6.1's detail field is FOR a reader)",
    ),
    ("local_operator/network/rollouts.py", "_audit_member_state", "detail"): (
        1,
        "the member's own receipt prose, passed into the origin's member row",
    ),
    # The browser tool's bridge layer. A refused browser command carries the PAGE
    # PROGRAM's own token in ``data.reason`` -- ``option_not_found``,
    # ``option_ambiguous``, ``value_rejected``, ``not_a_value_control`` -- and this
    # function reads it only to CHOOSE A HINT. Both counted reads make the same
    # decision, whether to attach the host's available-options list: one appends it
    # to the rendered message, the other to the error's ``details``. The token
    # itself is never printed; the reader gets
    # the host's own sentence plus that list. Not a mesh surface at all: this
    # function imports nothing from ``local_operator.network``'s vocabulary, it is
    # collected here because every module naming the mesh joins this guard.
    ("local_operator/tools/builtin.py", "_bridge_call", "reason"): (
        2,
        "the browser host's page-program refusal token, read only to decide "
        "whether to attach the options list; never rendered to a person",
    ),
    # The working-set probe (docs/design/move-working-set.md §3.4). ``apply_probe``
    # reads the DESTINATION's ``detail`` only to test it against ``DETAIL_CODES``:
    # a code outside that closed set becomes ``"error"`` (security S3), and the kept
    # code lands in the block's ``clone_detail`` field, which no text surface
    # renders. ``audit_summary`` reads the answer THIS device's ``run_probe`` just
    # produced, to COUNT codes for the ``session.workset.probe`` audit row.
    ("local_operator/network/workset_probe.py", "apply_probe", "detail"): (
        1,
        "the destination's detail CODE, allowlisted against DETAIL_CODES and kept as "
        "a block field; never rendered to a person",
    ),
    ("local_operator/network/workset_probe.py", "audit_summary", "detail"): (
        1,
        "this device's own probe codes, counted into the probe audit row; not rendered",
    ),
    # The team digest import brought all of hub_sync/service.py into the scan.
    # _eligibility computes these codes locally; update_policy uses the code to
    # decide eligibility and gives LinkError a separate human-readable message.
    ("local_operator/hub_sync/service.py", "_materialize_published_skill", "reason"): (
        2,
        "local publication eligibility code passed to update_policy on materialize and replay",
    ),
    ("local_operator/hub_sync/service.py", "install_skill", "reason"): (
        1,
        "local publication eligibility code passed to update_policy during install",
    ),
    ("local_operator/hub_sync/service.py", "record_push_outcome", "reason"): (
        1,
        "PushOutcome code from local publication logic or the Hub HTTP API, "
        "persisted by mark_push_skipped as push_blocked_reason rather than rendered",
    ),
    ("local_operator/hub_sync/service.py", "confirm_link_push", "reason"): (
        1,
        "locally computed preview_link_push receipt code used as LinkError.code; "
        "the desktop push response carries the exception message separately",
    ),
    # ``overview.py`` (#5527) joined this scan through the function-local
    # ``from local_operator.network.types import row_needs_claim`` in ``_scan_runtimes``,
    # the same way ``mobile/daemon.py`` did above — it names the mesh package, it
    # renders no mesh value. It is the read-only ``overview`` agent tool's aggregator and
    # is LOCAL STORES ONLY by contract (the tool's own scope line sends a caller who
    # wants peers to ``sessions(op='list', scope='remote')``). Both reads are the one
    # field, the session's OWN attention record's ``reason`` out of THIS device's
    # ``attention.db``: the runtime writes it in ``Session._publish_attention_outcome``
    # (the cut-off classifier's ``render_cut_off_reason`` sentence, the deliberate-stop
    # sentence, or the turn's own provider/harness error text) — the same record the
    # ``_projection_frame`` entry above declares. The mesh never writes it: its only
    # touch of that store is ``net_session_receipt``, which acknowledges a completion
    # token. ``_load_attention_states`` ``str()``-copies the stored value into the
    # per-session row; ``collect_overview`` folds that row's reason into the payload's
    # ``failure_reason`` (after the checkpoint's own failure summary). The consumer is
    # the calling agent's tool result (``overview_tool`` clips it into the markdown
    # ``Attention:`` line), never a peer or a mesh surface. The todo store's blocked
    # reason, which the same module also reads, is not here: ``_consume`` passes it to
    # ``_collapse`` rather than building text from it, so the scan never sees it.
    ("local_operator/overview.py", "_load_attention_states", "reason"): (
        1,
        "this device's own attention record's reason (session runtime prose), copied "
        "into the agent-facing overview row — never a peer's wire value",
    ),
    ("local_operator/overview.py", "collect_overview", "reason"): (
        1,
        "that same local attention row's reason, folded into the overview payload's "
        "failure_reason for the calling agent — never a mesh token a person reads raw",
    ),
    # ``remote_compute/runner.py`` joined this scan through the credential-lease
    # import of ``local_operator.network.credentials.github``. The read is the
    # pre-existing operator-facing isolation-probe failure text for the ECS
    # task-role check: ``reason`` is this device's own machine token from
    # ``_probe_task_role_zero_permissions`` (``aws_sdk_unavailable``,
    # ``client_init_error:<Exc>``, ...), never a mesh peer's reason, and the
    # sentence is raised as ``IsolationProbeError`` to the operator only.
    ("local_operator/remote_compute/runner.py", "run_isolation_probes", "reason"): (
        1,
        "local task-role probe token in the operator isolation failure text, never a peer reason",
    ),
}

_ROOT = Path(local_operator.__file__).parent

#: A module is on the mesh's surface path when its source NAMES the mesh package. That
#: is an import edge for most of them and a string reference for the rest, and it is
#: derived rather than listed so a new surface joins by reaching for the mesh.
_MESH_REFERENCE = "local_operator.network"


def _field_read(node: ast.AST) -> str | None:
    """The field name if this node reads one of :data:`_REASON_FIELDS`, else ``None``."""
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        if node.func.attr == "get" and node.args:
            first = node.args[0]
            if isinstance(first, ast.Constant) and first.value in _REASON_FIELDS:
                return str(first.value)
    if isinstance(node, ast.Subscript):
        sl = node.slice
        if isinstance(sl, ast.Constant) and sl.value in _REASON_FIELDS:
            return str(sl.value)
    if isinstance(node, ast.Attribute) and node.attr in ("reason", "unreachable_reason"):
        return node.attr
    return None


def _text_ids(tree: ast.AST) -> set[int]:
    """Every node that sits inside an expression producing TEXT.

    THE PROXY FOR "A RENDERER". A ``reason`` read that is assigned to a field or a
    payload key is not here; one interpolated into an f-string, concatenated, coerced
    with ``str()`` or merged with ``.join()`` is. That is the shape all six leaks took,
    and it is the shape a new one would take.
    """
    inside: set[int] = set()
    for node in ast.walk(tree):
        text = (
            isinstance(node, ast.JoinedStr)
            or (isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mod, ast.Add)))
            or (
                isinstance(node, ast.Call)
                and (
                    (isinstance(node.func, ast.Attribute) and node.func.attr in ("format", "join"))
                    or (isinstance(node.func, ast.Name) and node.func.id in ("str", "join"))
                )
            )
        )
        if text:
            for sub in ast.walk(node):
                inside.add(id(sub))
    return inside


def _gloss_ids(tree: ast.AST) -> set[int]:
    """Every node passed to a gloss call, at any depth (``f"({gloss(x)})"`` counts)."""
    out: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = (
                node.func.attr
                if isinstance(node.func, ast.Attribute)
                else (node.func.id if isinstance(node.func, ast.Name) else "")
            )
            if name in _GLOSSES:
                for arg in list(node.args) + [kw.value for kw in node.keywords]:
                    for sub in ast.walk(arg):
                        out.add(id(sub))
    return out


def _enclosing(tree: ast.AST) -> dict[int, str]:
    """``id(node) -> qualified name of the outermost function containing it``."""
    out: dict[int, str] = {}
    stack: list[str] = []

    class Visitor(ast.NodeVisitor):
        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            stack.append(node.name)
            for sub in ast.walk(node):
                out.setdefault(id(sub), ".".join(stack))
            stack.pop()

        visit_AsyncFunctionDef = visit_FunctionDef  # type: ignore[assignment]

        def visit_ClassDef(self, node: ast.ClassDef) -> None:
            stack.append(node.name)
            self.generic_visit(node)
            stack.pop()

    Visitor().visit(tree)
    return out


def _exception_names(tree: ast.AST) -> set[str]:
    return {
        node.name for node in ast.walk(tree) if isinstance(node, ast.ExceptHandler) and node.name
    }


@functools.lru_cache(maxsize=1)
def _raw_reads_cached() -> tuple[tuple[tuple[tuple[str, str, str], int], ...], int, int]:
    """Run the immutable mesh-tree AST walk once per module across both tests."""
    found: Counter[tuple[str, str, str]] = Counter()
    glossed = 0
    modules = 0
    for path in sorted(_ROOT.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        source = path.read_text(encoding="utf-8")
        if _MESH_REFERENCE not in source:
            continue
        modules += 1
        tree = ast.parse(source)
        text = _text_ids(tree)
        gloss = _gloss_ids(tree)
        enclosing = _enclosing(tree)
        exceptions = _exception_names(tree)
        relative = str(path.relative_to(_ROOT.parent))
        for node in ast.walk(tree):
            field = _field_read(node)
            if not field or id(node) not in text:
                continue
            if id(node) in gloss:
                glossed += 1
                continue
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id in exceptions
            ):
                # ``json.JSONDecodeError.reason`` — an exception attribute, not a
                # reason field this project writes.
                continue
            found[(relative, enclosing.get(id(node), "<module>"), field)] += 1
    return tuple(found.items()), modules, glossed


def _raw_reads() -> tuple[Counter[tuple[str, str, str]], int, int]:
    """``(undeclared-or-declared raw reads, mesh modules seen, reads glossed)``."""
    items, modules, glossed = _raw_reads_cached()
    return Counter(dict(items)), modules, glossed


def test_every_reason_read_on_a_mesh_surface_is_glossed_or_declared() -> None:
    """The guard round 11 asked for: enumerate the RENDERERS, not the vocabulary.

    Fails on a new un-glossed read (a new leak in the making) and on a declaration
    that no longer matches a real site (a table that has rotted into fiction). The
    count in each declaration is compared too, so a second raw read inside an
    already-declared function is a change and not a free pass.
    """
    found, _modules, _glossed = _raw_reads()
    declared = Counter({key: count for key, (count, _why) in _DECLARED_RAW_READS.items()})
    assert found == declared, {
        "new_or_moved_raw_reads": sorted((found - declared).items()),
        "declarations_with_no_read": sorted((declared - found).items()),
        "counts_changed": sorted(
            (key, declared[key], found[key])
            for key in set(declared) & set(found)
            if declared[key] != found[key]
        ),
    }
    for key, (_count, why) in _DECLARED_RAW_READS.items():
        assert why.strip(), key


def test_exact_owner_reason_is_carried_but_not_printed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.network import projection, store
    from local_operator.resume import peer_reason_words
    from local_operator.session.peer_rows import owner_session_row
    from local_operator.session.remote_open import unreachable_peer_sentence

    # Today's targeted relay returns no row on a failed link. Supply a control
    # reply with a token this client doesn't know so an empty reason (or no
    # row at all) can't make the rendering check pass by accident.
    session_id, owner = "0123456789ab", "device-a"
    reason = "future_peer_refusal"
    record = {
        "session_id": session_id,
        "state": "stored",
        "peer": {"device_id": owner, "reachable": False, "reason": reason},
    }
    monkeypatch.setattr(store, "find_own_relay", lambda _root=None: object())
    monkeypatch.setattr(
        projection, "_relay_call", lambda *args, **kwargs: {"owned": True, "record": record}
    )

    row = owner_session_row(session_id, owner, tmp_path)
    assert row is not None and not row.reachable and row.unreachable_reason == reason
    sentence = unreachable_peer_sentence(session_id, row)
    gloss = peer_reason_words(reason)
    assert reason not in sentence
    assert gloss and gloss in sentence


def test_the_scan_reaches_the_tree_it_claims_to() -> None:
    """A fresh-eyes guard on the guard: a scan that found nothing would agree with a
    clean tree and with a broken walker alike."""
    found, modules, glossed = _raw_reads()
    # The mesh's own surfaces, all of which must be in scope.
    assert modules >= 20, modules
    # The glossed reads are the ones the four fixes put there (plus their siblings);
    # if the walker stops finding them it has stopped finding anything.
    assert glossed >= 5, glossed
    assert len(found) >= 15, sorted(found)
    # And the surfaces each fix belongs to are represented, so a module silently
    # dropping out of the scan cannot pass.
    paths = {key[0] for key in found}
    assert "local_operator/network/cli.py" in paths
    assert "local_operator/network/relay.py" in paths
    assert "local_operator/session/peer_rows.py" in paths
