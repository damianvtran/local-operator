"""The ``tool://`` on-demand tool reference: renderer, resolver and drift tests.

``tool://`` is the reference half of the tool surface: schemas stay lean and
ride every request, while the detail a reader needs ONCE — per-op accepted
fields, parameter semantics — renders only when ``read tool://<name>`` asks
for it. That trade holds only if the on-demand copy cannot rot, so these tests
pin the properties that make it trustworthy:

* COMPLETENESS — every property name and enum literal on the default surface
  reaches its doc. Names, types and enum literals are NEVER truncated; that is
  the point of the mechanism, and a drop here is a wrong answer to the exact
  question the reader came with.
* DETERMINISM — a render is a pure function of the tool: two renders are
  byte-equal, including across a JSON round-trip of the schema (the shape a
  persisted/reloaded schema has).
* RESOLVER CONTRACT — a hit serves the render bytes, bare ``tool://`` lists,
  an unknown name names the set (hidden tools excluded from listings but still
  served on a direct hit), and every non-``tool://`` URL returns ``None`` so
  the chained guide/skill/mcp walker is preserved.
* NEVER RAISES — malformed schemas and a broken inventory still produce text,
  because a reader has no retry path for "renderer crashed".
* BUDGET — each doc stays under the 8 KiB soft cap (the runtime hard bound is
  ``read``'s 16 KiB internal-document shaping) and the :data:`MEASURED_TOKENS`
  ledger is current: a diff here is a deliberate, visible cost change to the
  reference surface, not an accident to wave through.

Plus integration tests against a real ``Session``, because the wiring — not
the renderer — is what a subagent inherits: ``Session.__init__`` chains the
``tool://`` resolver ahead of the knowledge resolver over the session's LIVE
inventory, and ``read`` reaches it through the turn's own ``ToolContext``.
One of them is the sessions pilot's byte parity — ``read tool://sessions``
serves exactly the ``help`` op's payload, and NOT the generic schema render —
which is the drift pin on the registration that lifts it (PR #1862/#1863's
missing seam).
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from local_operator.compaction.tokens import count_text_tokens
from local_operator.harness.types import (
    AgentTool,
    StreamEndEvent,
    TextContent,
    ToolContext,
    ToolResult,
)
from local_operator.tools import builtin
from local_operator.tools.registry import DEFAULT_TOOL_NAMES, create_tools
from local_operator.tools.tool_docs import (
    SPECIAL_RENDERERS,
    TOOL_NOTES,
    ToolDocNotes,
    ToolDocOp,
    chain_tool_docs,
    is_tool_docs_link,
    make_tool_doc_resolver,
    render_tool_doc,
    unwrap_tool_docs,
)
from scripts.real_tool_surface import build_real_tools
from tests.unit.session.test_session import ScriptedStream, make_session
from tests.unit.tools.test_effort_tier_schema import THREE, write_tiers

#: Soft cap for ONE rendered doc, in characters. Enforced by TEST, never at
#: render time — names/types/enums must not be truncated to fit, so an
#: oversized doc is fixed by authoring less prose, not by clipping.
DOC_SOFT_CAP_CHARS = 8 * 1024

#: The nesting level of ``properties`` containers the renderer walks below the
#: root (design note §2). Spelled here rather than imported from the module so
#: this walker is a check ON the renderer, not a mirror of its internals —
#: :func:`test_default_surface_fits_the_documented_depth_cap` fails if the live
#: surface ever outgrows it.
_WALK_DEPTH_CAP = 2

#: Token ledger of the rendered docs, ``count_text_tokens`` under cl100k_base
#: (tiktoken is a BASE dependency, so the ruler is identical on every install).
#: When this drifts the test prints the new table; paste it back only after
#: deciding the change is worth its cost — the whole mechanism exists to make
#: reference detail opt-in, and the ledger is what keeps it honest.
#:
#: CANONICAL ARM: every doc here is rendered against an ISOLATED, empty config
#: (see :func:`hermetic_config`) — the arm CI runs. ``agent`` and ``task`` are
#: the two docs a tiers-configured ``values.subagents`` changes (they advertise
#: ``subagents.model_choice`` / ``subagents.models``); without the isolation
#: this table could only ever be green on one of the two machines. The OTHER
#: arm is pinned by :func:`test_the_tier_configured_arm_is_pinned_too`.
#:
#: UPDATE (folded head dfb109697, teams-label lane): ``team`` moved 412 -> 540
#: (+128) for the ``label``/``aliases`` create/update fields this branch adds
#: to the team schema — the same addition the context-budget entry records as
#: +670 schema chars on its own ruler. Every other entry was unmoved across
#: the fold (measured isolated, this file's own fixture).
#:
#: RE-MEASURED 2026-10-01 by ``fix/sessions-resume-0930-9d2e`` (PR #1863,
#: folded after #1862): ``sessions`` 718 -> 738 and ``eval`` 333 -> 348 are
#: the ONLY entries that moved — the sessions per-op advertisement (plus the
#: ``help`` op's enum value) and the eval failure notice — and they were
#: re-measured through this file's own renderer, not pasted from another
#: machine. Every other entry is byte-identical to #1862's table.
#:
#: RE-MEASURED 2026-10-01 by the slimming wave (audit items 2+3): the EIGHT
#: worked tools moved — ``project`` 968 -> 1077, ``browser`` 1050 -> 1069,
#: ``console`` 1006 -> 1141, ``ask`` 837 -> 948, ``hub`` 638 -> 675,
#: ``agent`` 687 -> 826, ``network`` 697 -> 742, ``task`` 422 -> 505 — and
#: the item-7 failure-semantics notes added ``bash`` 271 -> 313, ``eval``
#: 348 -> 379, ``grep`` 237 -> 346, ``jobs`` 339 -> 365, ``monitor`` 369 ->
#: 420, ``read`` 312 -> 358, ``todo`` 463 -> 498 and ``write`` 100 -> 144.
#: Every other entry is byte-identical. Re-derived again after the fold onto
#: ``origin/main`` ``0dac063b9`` (#1837): ``project`` alone moved vs the
#: pre-fold reading, 1067 -> 1077, because that lane re-joined its
#: description contract to the wire and keeps the dynamic cap — so the
#: wave's pin for this tool rests on the milestone-rationale phrase. These
#: docs grew ON PURPOSE: prose cut from the always-loaded wire (descriptions
#: and parameter schemas, the
#: ledger the context-budget guard measures) moved HERE, where it costs
#: nothing until ``read tool://<name>`` asks for it. The pairing is pinned by
#: :func:`test_cut_wire_prose_moved_into_the_tool_doc`: a doc growing without
#: a wire shrinking (or a wire shrinking with the detail deleted outright)
#: fails there by phrase.
#: RE-MEASURED AGAIN 2026-10-01 by ``feat/sessions-bulk-resume-1001`` (the
#: bulk-resume SET form), on top of the wave's table above: ``sessions``
#: 738 -> 850 — in THIS change the only entry that moves, for the four new
#: accepted inputs on ``resume``
#: (``paused``/``failed``/``all``/``dry_run``, plus ``limit`` joining the
#: op's set) and the rewritten summary/refusal lines — the ``op='help'``
#: reference is exactly where the added vocabulary is supposed to land, one
#: read away instead of on every request. Re-measured through this file's own
#: renderer; every other entry is byte-identical.
#:
#: RE-MEASURED 2026-10-01 by the browser read actions
#: (``feat/browser-read-actions``): ``browser`` 1069 -> 1363, for the three
#: read ops (styles/hit_test/ancestors) and their notes bullet — the detail
#: the wire deliberately carries as verb NAMES only (the caps, the viewport-
#: pixel semantics and the no-match behaviour live here and in
#: ``guide://browser``). Measured through this file's own renderer; every
#: other entry is byte-identical. Review round 1 then moved 1363 -> 1365:
#: the ``properties`` field copy widened to name underscores (R1-2, ``_`` is
#: a legal ident character), and this doc's parameters panel quotes the field
#: copy, so the +11 chars are the panel's, counted rather than assumed.
#:
#: RE-MEASURED 2026-10-02 by the agent display labels
#: (``feat/agent-labels-1001``): ``agent`` alone moved, 826 -> 849, for the new
#: ``label`` parameter on ``AgentParams`` (create/update; ``team``'s label param
#: has the same shape). The name stays the addressing key and the label is
#: display-only, so the wire carries the field and nothing else — the how/why
#: lives in ``guide://agents`` and ``tool://agent``, which is where the rest of
#: the label vocabulary already is. Measured through this file's own renderer on
#: the remediation head; every other entry is byte-identical.
#:
#: RE-MEASURED 2026-10-03 by the ask flip (``feat/ask-flip-default``): ``ask``
#: alone moved, 948 -> 1205, and the move IS the change rather than a side
#: effect of it — ``asks.policy.NONBLOCKING_ASK`` now defaults ON, so
#: ``render_tool_doc`` renders the QUEUED tail (the receipt, a receipt-is-not-
#: consent rule, the deadline calibration and the secret shape in one long
#: paragraph) instead of the inline one. The BLOCKING tail still renders 948
#: byte-for-byte, which is why the kill switch does not disturb this table, and
#: why a future edit to either tail must re-measure BOTH arms here and in
#: ``scripts/bench_context_budget.py`` — the two ledgers move together.
#: Measured through this file's own renderer on the flip head; every other
#: entry is byte-identical.
#:
#: RE-MEASURED 2026-10-04 by the peer-address role-word guard
#: (``fix/role-word-recipient``): ``send`` and ``sessions`` alone moved,
#: 614 -> 639 and 850 -> 864. Both moves ARE the change: each tool's ``target``
#: field description now states the two rules the resolver applies — an EXACT
#: conversation name / session id / cwd basename wins over any substring, and a
#: team role word (``manager``) is refused — which is what a model reads before
#: it types a target. Every other entry is byte-identical, and the same two
#: descriptions are the whole of ``scripts/bench_context_budget.py``'s raise
#: (``35,874 -> 35,937``) — the two ledgers move together.
#:
#: RE-MEASURED 2026-10-05 by the agent-side settle (``feat/ask-withdraw``,
#: design §12): ``ask_withdraw`` is NEW — 327 — because the default surface
#: itself grew. The tool is createIf-gated on the queued engine's door, and
#: ``scripts/real_tool_surface`` now binds that door the way it binds
#: ``ask_user`` (leaving it unbound would measure a surface no user has — the
#: queued arm is the default since the flip). Every other entry is
#: byte-identical, and the same schema is the whole of
#: ``scripts/bench_context_budget.py``'s raise (``35,937 -> 36,552``, the
#: clean-arm arithmetic in its entry) — the two ledgers move together.
#: RE-MEASURED 2026-10-06 by the sessions-remote tool surfaces
#: (``feat/sessions-remote-tools-b``, PR #2011): ``network`` 742 -> 877,
#: ``send`` 639 -> 728 and ``sessions`` 864 -> 981 — the three docs whose
#: schemas and reference text the mesh surfaces grew (the §4 field strings;
#: ``sessions`` also renders the per-op reference, which gained the peer/scope
#: refusals and summaries). Every other entry is byte-identical, and the same
#: three tools are the whole of ``scripts/bench_context_budget.py``'s raise
#: (``36,552 -> 37,094``) — the two ledgers move together.
#: RE-MEASURED 2026-10-08 by the context diet (deferred tool schemas,
#: ``perf/deferred-tools``). EVERY entry moved, and the whole table moved
#: DOWN: ``create_tools`` now collapses an optional field's
#: ``anyOf: [T, null]`` + ``default: null`` to ``T`` and the injected ``i``
#: description is shorter, and the doc renders the schema it is given. Only
#: two entries moved UP, and both are moves rather than growth: ``project``
#: (1077 -> 1102) and ``todo`` (498 -> 524) gained the per-field/per-op prose
#: their wire schemas gave up (pinned both ways in ``MOVED_WIRE_DETAIL``).
#: ``send``/``ask`` also gained notes, but their shorter descriptions (which
#: the doc renders too) outweigh them; ``sessions`` fell 981 -> 802 for the
#: same reason.
#: RE-MEASURED 2026-10-08 on the MERGED tree (context diet + image-generation
#: restore, ``feat/image-generation-tool``) — the merge of the two landed the
#: same day, so this table was measured once, after both: ``generate_image``
#: is NEW at 608 — the default surface grew by one createIf-gated tool (bound
#: in ``scripts/real_tool_surface`` the way the browser/console gates are,
#: because an unbound answer would depend on which machine ran it), and the
#: diet's collapse applies to its doc too (635 pre-diet -> 608 here). EVERY
#: other entry is byte-identical to the diet's table above, and the same
#: schema is the whole of ``scripts/bench_context_budget.py``'s raise — the
#: two ledgers move together.
#: RE-MEASURED 2026-10-09 (media wave-2 provider breadth,
#: ``feat/media-provider-breadth``): ``generate_image`` 608 -> 730 is the
#: ONLY entry that moved — the deliberate rewrite of the tool:// notes (seven
#: provider rungs, per-provider cost posture, the one-image-per-call skips)
#: in ``tool_docs.py``; the wire description SHRANK in the same wave (186 ->
#: 160 chars), which is one reason both ``bench_context_budget.py`` arms
#: still PASS. Every other entry is byte-identical.
#: RE-MEASURED 2026-10-10 (blocked-todo reconciliation, ``fix/todo-guard-blocked``):
#: ``todo`` 524 -> 540 is the ONLY entry that moved — one clause added to the
#: tool:// notes (blocked items are accounted for at the turn boundary). Off the
#: wire, so ``scripts/bench_context_budget.py`` is untouched and the two ledgers
#: do NOT move together this time.
# Re-measured 2026-10-15 through both isolated render arms: the shared intent
# shape stays "2-6 words, present participle"; only its repeated pointer shrank.
# Native personal-memory docs are newly accounted for; URL docs remain opt-in.
# 782 -> 804 (#2509): the tools/effort/delegate descriptions now say WHICH
# kind may carry them, so the agent doc's rendered schema grew by those
# qualifiers (the tier arm below moves with it).
# 1001 -> 1063 (#2520, ask relay): the ``AskParams.relay`` property and the
# queued tail's one relay clause are the whole move, and BOTH ledgers were
# re-measured in the same pass — ``scripts/bench_context_budget.py``'s top arm
# moves 88,825 -> 89,094 chars (+269 = ~+97 billed) and its ceiling with it,
# while every other entry here is byte-identical. The field is mode-independent,
# so the blocking arm's bench number moved by the same +269 chars and still
# passes under that ceiling.
# RE-MEASURED (LOH-9 S2): agent 804 -> 1044 and team 779 -> 1018 are the ONLY
# entries that moved. The agent doc gains the scope ladder (reuse -> ephemeral
# -> durable), the delete op, and the consent refusal's user surfaces; the team
# doc gains the same scope rule and its delete semantics. Both were measured
# through this test's own printed table on the rebased tree, whose upstream
# baseline is the #2520 ask raise above (ask 1063, unmoved here).
# RE-MEASURED 2026-10-23 (stale asks, ``feat/ask-stale-guidance``; design
# ask-nonblocking §16/SA-D1): ``ask`` 1063 -> 1079 and ``ask_withdraw``
# 314 -> 452 are the ONLY entries that moved, and both moves ARE the change:
# the ``ask`` queued tail gains one clause (settle it the moment it stops
# mattering — the tool the clause names is NOT in this doc's schema, so the
# property list is unchanged), and ``ask_withdraw``'s doc renders the rewritten
# description plus the widened ``answers`` field copy (the empty-list recipe,
# the ids rule, the all-empty refusal, and "latest or earlier" beside VERBATIM —
# the last two taken in review round 1, which is the 418 -> 452 part). Measured
# through this test's own printed table on the branch; every other entry is
# byte-identical. BOTH ledgers move together: the same two descriptions are the
# +663 chars of ``tool_schemas`` in ``scripts/bench_context_budget.py``'s
# top-arm raise (32,872 -> 33,364), whose child arm carries neither tool and
# moves only by the shared ``system.md`` paragraph.
MEASURED_TOKENS: dict[str, int] = {
    # Deferred conditioning fields + one explicit upload/status tool, measured
    # via render_tool_doc/count_text_tokens with the fully capable inventory.
    "generate_music": 307,
    "modify_music": 305,
    "upload_music_reference": 146,
    "music_status": 87,
    # RE-MEASURED (agent pictures, local-operator #1533 branch): 1364 -> 1408
    # (+44) on the clean arm and 1393 -> 1437 on the tier arm. The delta is the
    # one bullet telling the model how to set an agent's profile picture, which
    # is a `bash` + CLI capability by the footprint ladder rather than a schema
    # field (a field would ride every request for a write almost nobody makes).
    # Deliberately SHORT: an earlier draft of the same sentence cost 83, and the
    # `--help` text carries the flag detail instead. No other entry moved.
    # RE-MEASURED (LOH-9 S3): 1044 -> 1056. The delta is the one-clause
    # fork exception on the ephemeral bullet ("a fork starts with a copy of
    # this conversation's roles"), added because the guides and the two
    # ``show`` messages now carry it. Measured through this test's own
    # printed table; the ``team`` entry below moves by the same 12 for its
    # twin sentence, and no other entry moved.
    # RE-MEASURED (LOH-9 S4): 1056 -> 1119. The delta is promotion: the ``op``
    # enum gains one word and the payload gains ``as_name`` and
    # ``confirm_replace`` (the second is the overwrite AND the user's answer, so
    # its wording is the safety-critical part). Trimmed once already; the same
    # printed table measured it.
    # RE-MEASURED (LOH-9 S5): 1119 -> 1365. The delta is the completed guidance:
    # a ``promote`` row in the authored ops table and the promote step in the
    # notes, the corrected refusal remedy (the TUI form and the create/install
    # retry, with update/reset/sync naming no retry), the collision clause and
    # the host-dependent default. The same printed table measured it; the
    # 8 KiB soft cap still holds.
    # RE-MEASURED (F0, #3054): 1365 -> 1364. The ``scope`` field now states the
    # host-dependent default ("this conversation if it has a store, else the
    # account") instead of naming 'session' as THE default, which was false in a
    # configuration run (unscoped registries, so an omitted scope writes the
    # account). Worded to cost no more than the old text: the child-kind
    # context budget had 2 billed tokens of headroom. The ``team`` entry moves by
    # the same -1 for its twin field; the same printed table measured both.
    # RE-MEASURED (PR #3143, Radient Saver pins): 1408 -> 1441 (+33). The new
    # optional ``saver`` param (on | off | inherit) and its one-line
    # description; the ``team`` twin field moves +32 in the same printed table.
    # RE-MEASURED (account profile save consent): 1441 -> 1486 (+45). The
    # ``revert`` op row and the ``backup_id`` param it needs; ``team`` gains the
    # same pair (1431 -> 1464, +33).
    # RE-MEASURED (profile proposals, PR #3704): 1462 -> 1498 (+36), the notes
    # line routing unasked account edits to Agents -> <name> and the
    # ``profile_proposal`` apply step; ``team`` gains the same line (+36).
    # RE-MEASURED (PR #3704 context-budget trim): 1498 -> 1471 (-27). Wire
    # field descriptions (description/tools/saver/delegate/action_class/kind/
    # backup_id) shortened to win back the start-context budget the deferred
    # ``skill``/``profile_proposal`` inventory entries cost; the full
    # action_class/kind rationale stays in this tool's notes. Same printed table.
    # RE-MEASURED (proposal ask summary): 1471 -> 1500 (+29), the notes line
    # telling the agent to ask with a 1-3 line summary + proposal id, never
    # the full instructions (a pasted brief filled the ask card).
    # RE-MEASURED (agent/team autonomy + lossless edits, 2026-11): 1471 -> 1562
    # (+91). The ``edits``/``base_revision``/``replace`` params (and the shared
    # ``TextEdit`` item) plus the notes line on clean-local autonomy and
    # lossless editing; the scope paragraph's confirmation clauses were cut to
    # pay part of it. ``team`` gains the same params/notes (1500 -> 1574).
    # RE-MEASURED (merge of main #3777 + paged show, PR #3804 round 1):
    # 1562 -> 1632 (+70): main's summary-plus-id ask clause folded into the
    # notes line, the ``field``/``part`` show params, and the notes line now
    # naming paged reads; ``team`` the same params plus ``project`` (1646).
    # RE-MEASURED (lean wire schemas): 1689 -> 1509 (-180), terse parameter
    # descriptions on ``AgentParams`` while ``tool://agent`` ops/notes retain
    # full reference prose.
    # 1509 -> 1542 (bulk profile approvals): Agents Approve all / batch `ids` apply
    # and no-ask consent guidance in the proposal notes line; measured via this
    # test's canonical `render_tool_doc` + `count_text_tokens` arm.
    "agent": 1542,
    # RE-MEASURED (ask/notify dedupe, asks/dedupe.py): 1079 -> 1078. The
    # restraint now says "decide, never for FYI" and "asking notifies: never
    # also `notify` it"; trims elsewhere in the same paragraph pay for it so
    # the tail is net negative. Same reading on both ask arms (the doc renders
    # the shared restraint plus each arm's tail; only the restraint moved).
    # 1078 -> 1083 (CI remediation, #3094): the rewrite had dropped "decide
    # yourself", "subagent" and "approved that action", which test_ask_tool.py
    # pins as the last-resort and irreversible-trigger contract; restoring them
    # costs +5, measured by this test's print on both LOP_ASK_NONBLOCKING arms.
    # 1083 -> 1112 (+29, multi-select recommendation set): `recommended` is
    # now `int | list[int]` (an extra `array` arm in the schema) and the notes
    # drop the false "preselected" and say a multi-select may recommend several.
    # `recommended_all` is derived and hidden (SkipJsonSchema), so it costs 0.
    # 1112 -> 1195 (+83, suggested terminal commands): each question gains the
    # optional `command` (one-line shell command; "include cd") and
    # `command_target` ("agent" | "user"; one-click run only on the right
    # device). Field descriptions only, no sentence added to the ask
    # description; same reading on both LOP_ASK_NONBLOCKING arms. The start
    # budget (bench_context_budget.py) absorbs it with headroom on both arms, so
    # that ceiling is unchanged.
    # 1195 -> 1210 (+15, incident 2026-11-14 ask a-20fc): the queued tail now says a
    # timeout is never consent to delete or overwrite ("only where it is
    # reversible" already covers the rest; trimmed on the rebase over #3926 so
    # bench_context_budget.py's start budget still passes). Measured by this test
    # on the default (queued) arm; the blocking tail is unchanged.
    # 1210 -> 1268 (+58, E2E 44ab2361d833 remote relay): one off-wire notes
    # bullet saying a relay of a NODE session's forwarded card re-raises that
    # card in the operator's inbox, its answer never comes back to the relaying
    # session, and withdraw/the relay cap do not apply (manager requirement:
    # documented where the model reads `relay`). Notes only — the wire schema
    # and description are byte-identical, so the wire ledger above is unchanged.
    # 1268 -> 1352 (+84, incident 2026-11-16 ask a-48e3): one off-wire notes
    # bullet: a delete/move ask names every exact full path in the question or a
    # label (a description approves nothing), and only an answer from a surface
    # that started the runtime is consent. Notes only; the wire is unchanged.
    # 1352 -> 1386 (+34, PR #4127 R1-M1/Q1): the recovery leads with handing the
    # operator the command and re-asks at most once (a background-started
    # runtime has no proving surface). Notes only; the wire is unchanged.
    # RE-MEASURED (wave 2, perf/harness-cost-wave2, 2026-11-19): ask 1386 ->
    # 1198 and ask_withdraw 452 -> 378. Both descriptions stop repeating
    # system.md's "Deciding and asking" rules, which render exactly when ``ask``
    # is held; limits, refusals and the secret path stay. Same printed table.
    # ask_withdraw 378 -> 389 (+11, PR #4326 QA Q-F2): the two moot examples
    # system.md does not carry ("you found the answer yourself or the work moved
    # on") return to the description; same printed table, nothing else moved.
    # RE-MEASURED (pending sign-in handoff, session a64fec9430f3): 1222 -> 1253
    # (+31), the `browser_handoff` field that keys a tab hold to one ask.
    # Measured through this test's own printed table; no other entry moved.
    # RE-MEASURED (autonomy/ask-reduction guidance): 1306 -> 1369 (+63) — wire
    # descriptions/schema slimmed (-659c off wire, net -93 billed tok top-level)
    # while off-wire TOOL_NOTES["ask"] gained the 4-point Pre-ask self-check.
    # Measured through this test's own printed table; no other entry moved.
    # RE-MEASURED (PR #5750, desktop ask copy names the app's Send answer and
    # drops the retired signing-sheet wording): 1369 -> 1371 (+2). Measured
    # through this test's own printed table; no other entry moved.
    # 1371 -> 1462: Console handoff field and choice-only guidance.
    "ask": 1462,
    # ask_withdraw 389 -> 383 (-6, secret-question chat withdrawal): replaces the
    # retired "secret question cannot be settled from chat" sentence with the
    # ``<not provided>`` rule and tightens moot/empty-list phrasing; re-measured
    # through this test's own printed table (wire description 773 -> 748 chars,
    # strictly smaller on both ledgers).
    "ask_withdraw": 383,
    # 295 -> 308 (highlights deliverables, #3392): the new ``deliver`` parameter
    # ("Files to show.") -- re-measured via this test's own print; bash is the only
    # entry that moved. eval carries no pin (context budget; see supplements.pins).
    # 308 -> 318: scoped QA jobs, offset by terser background guidance.
    # Measured with render_tool_doc/count_text_tokens on build_real_tools.
    # 318 -> 320 (+2, Gen 19A PR #5634): char-neutral bash description update
    # adding `edit` over `cat<<EOF` and batching guidance (offset by `eval` -2).
    # 320 -> 295 (-25, Gen 24 PR #5776): built-in wire schema diet (keeping
    # memory_mb master-switch clauses intact); measured via this test's table.
    "bash": 295,
    # NEW (H5d, Team Bridge): the ``bridge`` doc — take-up's hash rule, the
    # claim lifecycle, and why "decide" is not an op. First measured at 572
    # tokens DELIBERATELY in the canonical (hermetic, tiktoken-exact) arm; every
    # pre-existing entry was re-checked against the same ruler in the same
    # pass (no other entry moved). The tool's schema itself is new, so
    # ``scripts/bench_context_budget.py``'s arms move with it — that bench is
    # the pairing check, run with this change's verification bundle.
    # RE-MEASURED (round 17, PR #2378 CI): 572 -> 563 is the ONLY entry that
    # moved. The tool's wire DESCRIPTION was reworded later on the branch
    # ("organization bridge messages" -> "organization messages"; the take-up
    # and ack clauses tightened) while this entry kept its H5d value. Measured
    # by this test's own printed table (the ``count_text_tokens`` ledger path)
    # and pasted; no other tool's bytes moved, and the 9-token drop is the reword alone.
    # RE-MEASURED (#2665 round 1): 559 -> 729. The channel lane publishes four
    # op literals, eleven parameters and the nested ``ChannelMemberParams``
    # model; its prose was trimmed first (761 -> 729 measured: wire description
    # 376 -> 240 chars, both model docstrings to one line each). 729 is the
    # structural floor for a capability the model must be able to call. The
    # paired start-context raise is stated in scripts/bench_context_budget.py.
    # 729 -> 747 (PR #2828): the closed recipient schema now exposes its allowed
    # endpoint/account properties in the opt-in reference. Then 747 -> 773 with
    # #2757: the channel_thread op and the thread_root_id parameter add 26
    # tokens. Then 773 -> 798 with #2760: the react op plus its emoji parameter
    # and the reaction reference prose add 25. Each number was measured on the
    # MERGED tree with the preceding changes present — never carried across.
    # 798 -> 777 after trimming the tool's prose for the context budget: the
    # repeated op roster left the description and the thread-reply clause moved
    # to thread_root_id's own field note. Every op is still discoverable.
    # Neither the document soft cap nor the start-context budget changes.
    # 777 -> 1674: the doc now covers the OP SET THE TOOL ACTUALLY HAS. Before this
    # branch it documented four ops (take_up/ack/send/reply) while main's tool shipped
    # ten and this branch adds four more; `directory`, `dm`,
    # `shared_conversations`/`shared_history` and the six
    # room ops (`channels`, `channel_create`, `channel_post`, `channel_history`,
    # `channel_thread`, `react`) had no entry at all, so a model reading the reference
    # had to guess, and the new `dm` blurb forward-references `channel_history` for
    # reading the reply. Measured by this test's own ledger print ON THIS HEAD (1674),
    # never carried across. The pair-lane caveat on `send` earns its tokens: without it
    # an agent answers a DM with `send`, which no Team Bridge UI shows.
    # Independently, main's #3133 adds the recipient description below; the
    # converged ledger must include BOTH changes and was measured by this test.
    # 777 -> 839 (tb-send-recipient-ergonomics): the ``to`` parameter publishes
    # its own DESCRIPTION now — both accepted object shapes, the bare account id
    # and where the ids come from — because the schema is the model's first
    # teacher, and the bare form was refused at validation while teaching
    # nothing. +62 on this opt-in reference; the paired start-context raise is
    # stated in scripts/bench_context_budget.py. Measured by this test's printed
    # table, no other tool's bytes moved.
    # Converged directory/dm + recipient-description ledger: 1,736 tokens,
    # measured by this test's canonical renderer on the merged tree; 1,781 with
    # the name-resolution clause (tb-name-resolution, +45); and 1,792 on this
    # stacked branch (+11), where the SAME description names both scopes a
    # display name can resolve in — the channel_post room, the sender's own send
    # allowlist — because that difference is what decides which op a model should
    # reach for. Measured by this test's own printed table; no other tool's bytes
    # moved.
    # RE-MEASURED (dm `to`): 1,792 -> 1,797 is this change's whole footprint on
    # this tool (+5), and it is deliberate: `dm` now accepts `to` but resolves no
    # display name, so the SAME description ends "; dm takes ids only." — the only
    # clause added, because a model told nothing would read the name clause as
    # covering every op that takes the field. The accepts-or-refuses detail for a
    # name lives in dm's refusal, not in per-request schema prose. Measured by
    # this test's own printed table on the rebased head; the paired start-context
    # figure is in scripts/bench_context_budget.py.
    # 1890 -> 1901 (2026-11-03): the one-channel clause in the description
    # ("The one channel for teammates; reply where it arrived") — the incident
    # fix for cross-channel fan-out to a teammate.
    # 1901 -> 1951 (2026-11-03): body-state and long-hold alert wording, re-measured
    # on the tree rebased onto the one-channel clause by this test's own printed value.
    # 1890 -> 1947 (+57, agent image attachments S1): ONE bullet in the opt-in
    # `bridge` reference notes telling a model that `attachments` exists on
    # `dm`/`channel_post` only where the hub supports agent uploads. The param is
    # deliberately NOT in the published schema (SkipJsonSchema), so the always-on
    # wire description/schema bytes did not move; the 1890 baseline was re-measured
    # on this tree before the edit with this test's canonical renderer.
    # 1962 -> 1978 (+16, merge of main): re-measured on the
    # merged tree with this test's canonical renderer. Main's own wording is 1962
    # (8128 chars); the S1 bullet at its original length pushed the merged doc to
    # 8366 chars, over the 8192-char soft cap, so the bullet was tightened to
    # "no base64 in bodies; `attachments` if hub allows." (8188 chars, 1978 tokens).
    # The long form (the `attachments_unavailable` detail) lives in the refusal
    # itself, not in this opt-in note. 1947 was the pre-merge figure and is not
    # carried across.
    # 1978 -> 1977: canonical isolated renderer re-measured after the explicit
    # generic-file schema and compact description (including lowercase `read`).
    # This records actual doc cost; the 8 KiB soft cap is deliberately unchanged.
    # 1985 -> 1990 (+5, dm `to` addressing, Aida 439818272d84): the `to`
    # description now says dm reads `to` OR the top-level endpoint_id/account_id.
    # The doc sat 7 chars under the 8192 soft cap, so the name/scope clauses were
    # tightened to pay for it (net +7 chars). Measured by this test's printed value.
    # 1990 -> 1986 (-4, Team Bridge discoverability): the wire description gains
    # the one-channel prohibition and the untrusted-inbound rule (+197 chars).
    # The instance this test builds sat 8 chars under the soft cap, so two
    # restatements were removed to pay for it — the `send` blurb's "NOT a direct
    # message" sentence (WHICH LANE already says "invisible in the UI") and the
    # `channels` blurb's `not_designated` sentence (WHICH SESSION states it with
    # the non-retryable detail). Net -7 chars, so the doc is now 8177. The
    # untrusted rule is deliberately NOT duplicated into the opt-in notes: the
    # wire carries it every turn, and that duplication is what would not fit.
    # 1986 -> 1991 (+5, withheld-body delay, PR #3874 round 2): the
    # `channel_history` blurb now says what `delay: transient` and
    # `receiver_last_active_s` mean — the text an agent actually reads, which
    # the round-1 draft put in an unserved docstring (QA Q-1). It is paid for by
    # tightening take_up/ack/send/dm/channels/channel_create/channel_post (net
    # -127 chars); the rendered doc was 8,171 chars against the 8,192 cap.
    # MERGE with main (2026-11-13): main's wire description moved this to 1988
    # on its own ("Peers, not gatekeepers", +7 chars). Re-measured on the
    # merged tree: 8,178 chars, 1993 tokens — 14 chars of headroom, so the
    # delay clause needs no further trim.
    # 1993 -> 1999 (fix/bridge-emoji-shortcodes): the react blurb names the
    # accepted forms ("✅ or shortcode `thumbsup`") and its tail was trimmed to
    # fit; 8,188 chars.
    # 1999 -> 1996 (same PR, review round 1 R1 / operator item 2): the operator
    # asked for the schema itself to say shortcodes work, so ``emoji`` gains the
    # wire description "Emoji or :shortcode:" (a few tokens, paid every turn by
    # design). The doc renders that description too, so the react blurb drops
    # its now-duplicate "(✅ or shortcode `thumbsup`)" to stay under the cap.
    # Measured by this test's print.
    # 1996 -> 1990 (same PR, CI context-budget fix): the wire description drops
    # "teammates use bridge" (restated by the ONE-channel sentence) and the
    # ``to`` hint's "or substring" (implied by WHOLE), paying for the emoji hint.
    # File-read admission guidance, paid for by deduplicating existing prose.
    # channel_history says replies are excluded and names channel_thread (+9).
    # 2001 -> 1978 (channel_rename convergence): tightened DM and create prose
    # to keep rename and upstream file guidance under the 8 KiB cap. The wire
    # omits the duplicate tool heading to keep the start context cap unchanged.
    # Canonical renderer: 8,099 chars; no other ledger entry changes.
    # 1978 -> 2002 (+24, human message edit, PR #4986 review R1-m2): an agent shown
    # `edit_state: pending` must find what it means where it reads the row, so
    # channel_history defines `edited`/`edited_at`/`revision`/`latest_revision`/
    # `edit_state` and channel_thread points at them. Paid for under the 8 KiB cap
    # by tightening channel_history's null-body prose, channel_thread's field list
    # and shared_history's `not_shared` sentence (same facts, fewer words).
    # Measured by this test's own print; no other ledger entry changes.
    # 2002 -> 1951: tighten directory/DM/post so the optional Vault reference
    # hint also fits the cap. Re-measured with this test's renderer, gate closed.
    # 1951 -> 1972 (+21, Bridge mention discoverability): add inline citation
    # hint to both wire descriptions and a CITE bullet in tool://bridge notes,
    # offset under the 8 KiB soft cap (all three arms <= 8,089 chars) by
    # tightening take_up/shared_conversations blurbs and wire description.
    # 1972 -> 1987 (+15, room membership): the op enum gains channel_member_add/
    # _remove; their blurb rides the rename line (same operator-typed gate), the
    # flow lives in guide://team-bridge. Designated arm 8,190 chars, under the cap.
    # 1987 -> 1976 (-11, start-context budget): the wire description drops the
    # clauses that only restated op names (directory, channel_post, shared_*).
    # 1976 -> 1791: measure the default reference after condensing shared
    # instructions to leave room for the optional coordination and Vault fields.
    "bridge": 1791,
    # Re-measured with this test's canonical isolated renderer: the read-only
    # inspect_ownership operation adds 19 opt-in tokens, not wire prompt cost.
    # 1327 -> 1424 (2026-10-16): the browser `type` secret_ref convention adds
    # the field's own description to the doc — the deliberate cost of the value
    # never appearing in the transcript (a literal password in `type` reached a
    # subagent's transcript, where no shape pass could see it).
    # 1655 -> 1801 (browser recording, D8, +146): two ops (`record_start`,
    # `record_stop`) and one note. The note replaces the prose the guide carries
    # in full (the AV1 caveat, the approval-before-capture rule, the desktop-only
    # host), and the fixed caps/limits live in `guide://browser` instead of here.
    # The schema must advertise the pair or the feature is undiscoverable.
    # Measured by this test's own print; no other tool's entry moved. (The step
    # is 1655 -> 1801, not 1424 -> 1801: 1424 was two ledger baselines ago,
    # review round 1 R1-6.)
    # 1801 -> 1803 (+2, review round 2 m2): "not expected in Chrome's <video>" replaces
    # "not Chrome's <video>", because Chrome playback was never tested. Measured by
    # this test's own print.
    # 1863 -> 1908 (+45, issue #3248): the `hover` op and the chord/selector
    # wording on `press`. Measured by this test's own print.
    # 1908 -> 1968 (+60, issue #3333): the `select` op, its native/ARIA
    # operation and its host scope, after adding the one-line
    # BrowserParams.options. Measured by this test's own print.
    # 1968 -> 2094 (+126, agent-chosen recording size, RS1-RS5): the
    # width=/height= bounds and the 4K cap arithmetic (about 150 s at 64 MiB,
    # 75 s in a scratchpad) must be discoverable from the op the model calls;
    # the measured cost table and the viewport-reflow caveat stay in
    # `guide://browser`, which is where the reference detail belongs. The cap
    # figures are a WORST CASE, not a typical rate, so that qualifier rides
    # beside them (review round 1, m4). Both branches moved this one doc, and
    # together they pushed it past the 8 KiB soft cap, so the op row and the
    # note drop the host-only clause they each duplicated from the other
    # (-5 tokens against the branch's own +131); the number below is measured
    # on the rebased tree by this test's own print, not a sum of branch deltas.
    # 2097 -> 2104 (+7, opt-in high-quality recording): `quality='high'` (H.264,
    # plays in Chrome, costs more CPU) is the one fact a model must meet at the
    # op, since the default AV1 clip is the lower-quality choice. To stay under the
    # 8192-char soft cap (8188 chars before this change) the note drops the
    # width/height bounds the param descriptions and the validator's refusal already
    # carry, and the op row drops its width/height clause. The when-to-use guidance
    # and the measured costs live in `guide://browser`. Measured by this test's
    # own print.
    # 2104 -> 2116 (+12, review M1 and m-A on the high-quality PR): the earlier
    # "costs more CPU" was wrong against the measurements (whole-app CPU is LOWER
    # for `high` on macOS arm64; what rises is main-process CPU and about
    # 0.5-0.7 GB of RAM), so the note states the RAM cost and the tested
    # playback instead. Measured by this test's own print; the doc is 8190 chars against
    # the 8192 cap.
    # 2116 -> 2134 (+18, the `setvalue` action): one new op row, the `setvalue`
    # arm of the `text`/`selector` parameter descriptions, and the `option_ambiguous`
    # refusal it can meet. The doc sat at 8190 chars against an 8192 cap, so every
    # added word had to be paid for, and the ledger below is what this test PRINTS
    # on the finished tree rather than a sum of deltas. What paid, honestly:
    # - `network_start` loses "exact" and "request"/"private"/"redirect links" (the
    #   note below still states the exact-origin+path rule and the private file);
    #   "safe URL" is RESTORED in that row - it is the doc's only statement that a
    #   recorded URL has credentials and query values stripped, and it is
    #   security-relevant, so it must not live only in docs/BROWSER.md.
    # - the geometry note loses "(rect + computed styles + inline `--*` tokens)".
    #   Those two facts did NOT vanish: the `styles` op row still says "rect +
    #   computed styles", and the inline custom properties are documented in
    #   `guide://browser` ("Reading layout: rects and computed styles").
    # - `inspect_ownership` and `network_stop` are shortened to one clause each;
    #   `download` says "private dir".
    # 2134 -> 2118 (-16, the CI context-budget fix): this doc RENDERS the
    # `BrowserParams` field descriptions, so trimming those to get the tools-array
    # schema back under `bench_context_budget.py`'s budget shortened the doc too —
    # the safe direction, and the reason the number moves here rather than in a
    # prose edit. What left the model's copy: the two field helps lose the
    # rationale clauses "so it survives framework ids" and "a select option's
    # label or value" (both still stated in `guide://browser`), and `retain`'s
    # "the reason for" becomes "reason". Every meaning the model needs stays: the
    # `text` help still names 'type' (text to enter) and 'setvalue' (the value),
    # and `selector` still names 'setvalue' with its CSS/ref/`role=`/`label=`/
    # `text=` forms. Measured: 8,089 chars against the 8,192 cap — headroom up
    # from 4 to 103.
    # Nothing else about any other tool moved.
    # RE-MEASURED after rebasing onto main's `copy` action (#3512), by this
    # test's own print: main's ledger, copy row included, stands at 2,114 tokens
    # (8,190 chars, per main's own note). This branch's net delta over that is
    # +7 tokens: the `setvalue` row and its `selector`/`text` help, less the
    # prose trims listed above. Rendered: 8,091 chars against the 8,192 cap.
    # +5 tokens (agent presence): the closing guide pointer also names the
    # trailing `Note:` lines. A pointer, not prose, because the cap had ~30
    # chars left.
    # 2148 -> 2112 (-36, `tool.steps` batching): the doc GAINS the batching
    # bullet and the call-shape clause its Purpose renders from the description,
    # and still shrinks, because the bullet was paid for by removing facts this
    # one doc stated twice — the `setvalue`/`styles`/`ancestors`/`network_read`
    # rows repeated their own parameter lines, the geometry note repeated three
    # op rows, the recording note repeated the `quality` and `path` lines — and
    # `timeout_s` now says "default 120" once instead of three times. Nothing a
    # model needs left the doc: each removed clause still renders in the row or
    # parameter line it duplicated — except `limit=` on `network_read`, whose
    # parameter line names only snapshot/logs, so the row says it again (agent
    # review round 1, M4). Measured by this test's own print: 8,130 chars
    # against the 8,192 cap (headroom up from 4 to 62).
    # +9 (2112 -> 2121): one clause on the `logs` row, "a note on any result
    # counts new ones" -- the row an agent looks up when a result says the page
    # logged errors (`console_errors`). 38 chars: 8,168 of the 8,192 cap.
    # 2121 -> 2134 (rich-text input PR): `paste` op, `mode`/`html` fields, `press`
    # now desktop + extension, rich-editor caret `type` and `timeout_s` budget note;
    # offset under the 8 KiB soft cap (doc 8148 chars) by deduplicating `selector`,
    # `path`, `key`, `timeout_s` and geometry/network notes.
    "browser": 2134,
    # NEW (code-requests PR1b): the ``code_requests`` doc — relation and lane
    # vocabulary, the freshness rule and the data-not-instructions framing.
    # 475 tokens is the deliberate cost of the reference detail staying OFF the
    # wire (the description keeps one sentence; this holds the rest).
    "code_requests": 471,
    # RE-MEASURED via this test's own print (the count_text_tokens ledger path):
    # 1096 -> 1232 is the deliberate cost of advertising `console_resources` and
    # `console_cleanup` in the console doc — the ONLY entry that moved. The two
    # new methods and the capacity/cleanup detail are the whole delta.
    # Native Computer Use companion tool (deferred; createIf-gated on host.json),
    # measured via render_tool_doc/count_text_tokens on the full default surface.
    # RE-MEASURED 2026-12-15 (Phase 2 System 1 visual grounding): 1263 -> 1434
    # (+171 tokens for op='ground' and its 5 parameters in tool://computer;
    # deferred so start-of-session wire context budget is unchanged).
    # RE-MEASURED 2026-12-16 (blanket access + user block list): 1434 -> 1474
    # (+40 tokens documenting blanket access, Settings -> Computer / lop computer
    # blocklist, and password managers in deferred tool://computer notes).
    # RE-MEASURED 2026-12-17 (Mac cursor): 1474 -> 1484 (+10 tokens for the
    # public `i` label and privacy guidance in the tool://computer description).
    # RE-MEASURED 2026-12-17 via this ledger: 1484 -> 1580 (+96 deferred tokens
    # for background leases, cursor scope and worker/browser guidance).
    # RE-MEASURED 2026-12-18 via this ledger (computer screen recording):
    # 1580 -> 1911 (+331 deferred tokens for record_start, record_stop,
    # record_status and their 9 parameters in tool://computer; deferred so
    # start-of-session wire context budget is unchanged).
    # RE-MEASURED 2026-12-18 via this ledger (Stage C hardware/HFR params):
    # 1911 -> 1946 (+35 net deferred tokens in tool://computer after tightening
    # verbose parameter prose to keep combined #5494 + #5447 docs under the
    # 8 KiB soft cap; 0 upfront prompt tokens; no other tool moved).
    # RE-MEASURED 2026-12-19 via this ledger (two-layer worker escalation + Vision OCR):
    # 2072 -> 2067 (-5 deferred tokens after documenting ask_executive,
    # executive_session_id, escalation_id, question, context_summary and trimming
    # redundant parameter/note prose to stay comfortably under the 8,192-char cap).
    # RE-MEASURED 2026-12-21 via this ledger (computer-primitive parity):
    # 2067 -> 2130 (+63 deferred tokens for hover/triple_click/mouse_down/mouse_up,
    # apps window ops x/y/width/height, inline return_screenshot, and System Settings
    # sensitive-pane rules while staying comfortably under the 8,192-char cap; no
    # other tool moved).
    # RE-MEASURED 2026-12-22 via this ledger (worker_status wait_s + sparse-AX
    # auto-screenshot + prose trim): 2130 -> 2101 (-29 deferred tokens; 7,901 chars,
    # comfortably under the 8,192-char soft cap; no other tool moved).
    # RE-MEASURED 2026-12-25 via this ledger (pointer-context feature pushed the
    # rendered doc to 8,341 chars, over the soft cap): trimmed the purpose line,
    # the pointer_history_s description and the computer notes back to 8,171
    # chars; 2157 -> 2161 deferred tokens; no other tool moved.
    # RE-MEASURED 2026-12-26 via this ledger (PR #5937 typed ComputerParams.mode as
    # ObserveMode | LeaseMode | None, pushing the rendered doc to 8,393 chars over
    # the 8,192-char soft cap): trimmed redundant enum repetition in mode and
    # duplicate prose in build_computer_tool back under 8,192 chars; 2161 -> 2166
    # deferred tokens; no other tool moved.
    # RE-MEASURED 2026-12-26 via this ledger (op='command' natural-language batch
    # loop: new op row + note + widened `command` description): trimmed redundant
    # mode/cursor_scope/settle/return_* prose and per-op field hints back to 8,150
    # chars; 2166 -> 2165 deferred tokens; no other tool moved.
    # RE-MEASURED 2026-12-26 via this ledger (on-screen fast loop: `command` is the
    # default for a multi-step goal — no prior observe, longer default budget): the
    # command op blurb and its notes line were rewritten; the doc sits at 8,187
    # chars (5 under the 8,192-char soft cap); 2165 -> 2174 deferred tokens; no
    # other tool moved.
    # RE-MEASURED 2026-12-28 via this ledger (fix-forward: `device_control` added
    # to PermissionName grew the rendered doc to 8,204 chars, 12 over the
    # 8,192-char soft cap): the `observe` op blurb drops its "(auto-screenshots
    # sparse AX)" parenthetical (the Purpose line still states it) and the `act`
    # blurb drops its "inline return_screenshot" clause (the `return_screenshot`
    # param description still states it), back to 8,149 chars; 2174 -> 2165
    # deferred tokens; no other tool moved.
    "computer": 2165,
    "console": 1228,
    # The ordered-hunks and anchor-line descriptions were shortened without
    # changing their contract; this is the measured tool://edit cost (347 -> 326).
    # 326 -> 253 (-73, Gen 24 PR #5776): built-in wire schema diet.
    # 253 -> 268 (+15, Gen 29 P2.4): root-cause & app-plumbing integrity clause.
    "edit": 268,
    # 372 -> 763 (+391, `tool.steps`): the helper's whole contract — the call
    # shape, one gated call per step, the per-step line and which lines are the
    # harness's, notes and their repeat, what stops a sequence (and that a
    # non-zero exit does not) and where to continue — lives here on purpose.
    # The alternative was the eval DESCRIPTION, which every session pays for on
    # every request; this is read only by a session about to run a sequence.
    # 3,142 chars of 8,192.
    # 763 -> 768 (+5, Gen 14 PR #5319 `show_image`): updated the wire eval
    # description to document `show_image(source, caption='')` while shrinking
    # total wire chars (-13 chars).
    # 768 -> 766 (-2, Gen 19A PR #5634): tightened wire eval description
    # (-2 chars) to document top-level `await` upfront instead of prepending
    # a first-cell banner to eval output.
    # 766 -> 663 (-103, Gen 24 PR #5776): built-in wire schema diet.
    # 663 -> 662 (-1, Gen 26): neutralized "Prefer over bash" -> "Use for Python"
    # and updated show_image auto-tile threshold >=3 -> >=5 in eval wire description.
    # 674 -> 673 (-1, Gen 33 P3.1): tightened eval wire description (-58 wire chars,
    # -21 billed start tokens) to encourage terse stateful cells while keeping all pins.
    # 673 -> 676 (+3, Gen 34 P1.2): added <=30-line scratchpad write/edit guidance
    # (500 -> 503 chars, <= 505 cap) while keeping all Gen 33 pins intact.
    # 676 -> 673 (-3, Gen 35 P1.1): reverted Gen 34 P1.2 scratchpad push back to
    # persistent eval wire description (503 -> 500 chars, <= 505 cap).
    "eval": 673,
    #: Media wave-2 edit lane (2026-10-10): the source paragraph now names
    #: the by-reference input (``source_attachment``) and the edit rungs;
    #: +63 tokens over the 730 the slimming wave measured — re-measured
    #: deliberately with this change, then again after the context-budget
    #: round trimmed the schema description (795 -> 793).
    #: RE-MEASURED 2026-10-10 (hub media slice harness co-flip,
    #: ``feat/radient-edit-sources``): 793 -> 838 is the ONLY entry that moved
    #: — Radient re-joins the edit sentence as a capable rung, the ChatGPT-plan
    #: skip is stated alone, and the un-pinned edit's hub default (sunburst
    #: edit + its drift caveat) is documented. Doc-only: the wire description
    #: and schema are untouched, so ``bench_context_budget.py``'s arms are
    #: unmoved by this change.
    # 838 -> 918 (2026-10-11, multi-source edit lane): the source clause now
    # names the plural fields and the 16-source ceiling.
    # 918 -> 935 (2026-10-11, round-1 remediation F2): the cost sentence no
    # longer lumps OpenAI with the never-reporting rungs — an OpenAI edit
    # shows an estimated figure when the response carries usage.
    # 931 -> 975 (media artifact naming): the new ``filename`` stem field's
    # teaching description renders in the parameter table. The sanitising and
    # collision rules live in the image guide, so the wire keeps one sentence.
    # 975 -> 984 (2026-11-05, image-intent routing lane): the source fields now
    # say "not a path" and the note names BOTH digest origins, so a model that
    # only reads `tool://generate_image` cannot pass a file path where a digest
    # belongs. The wire pair got CHEAPER in the same pass (description 160 ->
    # 157, schema 2,270 -> 2,259 chars) so this doc's growth is paid for on the
    # always-loaded arm, which is why ``bench_context_budget.py`` was re-measured
    # to a PASS at 97,038 chars / 34,906 billed (29 headroom) rather than raised.
    "generate_image": 985,
    # NEW (sound-generation wave, 2026-10-17): the ``generate_sound_effect``
    # doc — the two rungs and the no-OpenAI rule, the REQUIRED duration and
    # what it costs, the estimate rules and the honest cancel paragraphs.
    # The wire description carries one sentence; this holds the rest. Both
    # audio entries were measured by this test's own printed table (the
    # ``count_text_tokens`` ledger path) in the canonical arm.
    # RE-MEASURED 2026-10-18 (#2595, B1/Q-1): reviewed batch schema was
    # 487 (+56 from 431). Round-1 M4/M5 clarifies the exclusive single/batch
    # fields and caps names at 100 chars: final render is 494 (+7 from 487).
    # Both measurements use render_tool_doc + count_text_tokens in this test's
    # canonical isolated arm, not a copied or guessed token allowance.
    # 494 -> 568 (media artifact naming): the new ``filename`` field for the
    # single form and the ``name`` field re-described as that item's filename
    # stem. Load-bearing naming discovery; the guide holds the rules.
    # 568 -> 570 (round-1 m1/Q-1): the ``sounds`` description now names
    # ``filename`` in the exclusivity clause, so the inert combination is
    # refused rather than silently ignored.
    # 570 -> 739 (sfx-quality, 2026-10-23): the doc now carries the 192/128
    # MP3 preference and its plan fallback, the duration/price split (per second
    # on Radient, per generation on a BYOK key), the negative-prompt rule and
    # the BYOK vendor-logging limit. Measured by this test's own printed table
    # under the canonical hermetic arm; only the two audio entries moved.
    # 739 -> 725 (review round 1, M1): the "per generation ~200 credits" claim
    # was wrong for the request shape this tool always sends; the corrected
    # sentence (40 credits per second of requested duration) is shorter.
    # RE-MEASURED (wave 2): 725 -> 741. "never both" moved from the params
    # docstring (stripped from every schema's top level) into the description.
    "generate_sound_effect": 741,
    # NEW (video phase, 2026-10-10): the ``generate_video`` doc — the async
    # lifecycle (receipt, completion, restart, cancel), the two rungs, the
    # mode/source rules and the family quirks. The wire description carries
    # one sentence; this holds the rest. Re-measured deliberately via this
    # test's own print; the ONLY other count that moved is ``jobs`` below.
    # 796 -> 794 (round-1 design D3): the wire description's first sentence is
    # now the contract §2.3 string verbatim (the shipped wording stated the
    # same fact twice); re-measured deliberately, and it is the ONLY entry
    # this remediation moved.
    # 790 -> 833 (media artifact naming): the ``filename`` stem field's
    # teaching description; the destination/collision rules live in the guide.
    # Wan edit audio_setting is not the soundtrack boolean (833 -> 864).
    "generate_video": 864,
    # NEW (sound-generation wave, 2026-10-17): the ``generate_voiceover`` doc
    # — the three rungs and the failover rule, cost and estimates, the
    # language-on-flash limit (no pronunciation dictionaries), MP3-only and
    # the honest cancel paragraphs.
    # 628 -> 668 (media artifact naming): the ``filename`` stem field's
    # teaching description renders in the parameter table.
    # 668 -> 788 (sfx-quality, 2026-10-23): the MP3 sentence now carries the
    # 192/128 preference and fallback, and the doc states the BYOK
    # vendor-logging limit. Same measured table, same canonical arm.
    # 788 -> 812 (review round 1, M1): one sentence names the BYOK voiceover
    # meter (per character; the estimate is per 1,000 characters).
    "generate_voiceover": 812,
    # 87 -> 215 / 333 -> 445 (scout grep/glob fixes, 2026-10-26): the ``glob``
    # ``path`` parameter and its off-wire note (absolute-pattern split, ``..``
    # refusal, approval), and ``grep``'s ``max_filesize_mb`` parameter plus the
    # clipped-line and skipped-file notes. Re-measured through this test's own
    # printed table; no other entry moved. Round-1 remediation: 215 -> 224 /
    # 445 -> 472 — the wire descriptions were cut to fit the start-context
    # ratchet and their detail moved here, to the on-demand doc.
    # 224 -> 214 / 472 -> 459 (-10 / -13, Gen 24 PR #5776): built-in schema diet.
    "glob": 214,
    "grep": 459,
    # Guard Q1-Q4 insights & bounded report metadata (PR #4786): adds member
    # ``my_insights``, optional closed-enum ``detection_category``/``rule_source``,
    # and admin-only ``security_events``/``usage_adoption``/``diagnostics``/
    # ``traces`` filters (205 -> 408; well within the 8 KiB soft cap).
    # Telemetry enrichment & tool parity (2026-12-05): adds closed-enum
    # ``workflow_class``, admin ``guardrail_id``, ``notification_rules`` action,
    # and ``security_events`` harness filter (408 -> 449; re-measured via this
    # test's canonical isolated renderer; no other entry moved).
    # Guard advisory triage lifecycle (2026-12-07): adds ``update_advisory``
    # action, closed 25-code ``advisory_code`` enum, ``status``, ``scope``,
    # bounded ``note`` with no-secrets guidance, and ``snooze_days`` (449 -> 728;
    # deferred tool, well within the 8 KiB soft cap; no other entry moved).
    # Guard advisory history (2026-12-07): adds read-only ``advisory_history``
    # action and documents member/admin scopes on ``advisory_code``/``status``/
    # ``scope``/``limit`` (728 -> 791; deferred tool, well within the 8 KiB soft
    # cap; no other entry moved).
    # Guard cost diagnostics: the two new personal codes in the canonical
    # member schema move the isolated renderer from 791 to 802 tokens.
    # Guard ask diagnosis & approval-pause advisory parity (PR 2a): adds
    # member-accessible offline ``diagnose_asks`` action, optional ``days``
    # (1-90) and ``repo_path`` params, and ``excessive_human_approval_asks`` in
    # the canonical member schema (802 -> 910; deferred tool, 0 upfront prompt
    # tokens, well under the 8 KiB soft cap; no other entry moved).
    # Guard friction insights (friction_v1, PR #5463): adds ``unnecessary_blocking``
    # report kind, closed ``friction_kind`` enum param, and friction advisory/event
    # codes to the deferred ``tool://guard`` doc (910 -> 1015; 0 upfront prompt
    # tokens, well under the 8 KiB soft cap; no other entry moved).
    # Agent mistaken-block reporting adds ``report_false_positive``, its
    # ``block`` selector and guidance against duplicate manual drafts. The
    # isolated default renderer measured 4,745 chars, 1015 -> 1075 tokens;
    # no other entry moved.
    "guard": 1075,
    # NEW (LOH-14 agent slice): the ``harness_import`` doc advertises the six
    # actions plus the preview-first/confirm/selection contract. Measured with
    # this test's canonical isolated renderer; no existing entry moved. Round-1
    # remediation trimmed the wire schema descriptions: 297 -> 182.
    # Bulk selection re-measured at 217; read pagination adds two fields and
    # concise help (217 -> 261). No other canonical count moved.
    "harness_import": 261,
    # 675 -> 673 (child-attribution v1): the ``message`` field description was
    # rewritten to say that pause/cancel RECORD it as the stop reason. The new
    # wording is SHORTER than the old ("Body. Required for send/ask/steer/resume;
    # recorded as the stop reason for pause/cancel; ignored by list/peek."), so
    # the hub doc got two tokens CHEAPER while gaining the fact — re-measured
    # deliberately, not pasted.
    # 673 -> 677 (round 1 remediation, D2/D4): the verb became mechanism-neutral
    # ("the reason the child ENDED"), because the same slot carries a PAUSE and a
    # paused child is halted-and-resumable, not stopped. Re-measured.
    # 721 -> 853 (hub set_model, 2026-11 quota incident): the ``set_model`` op
    # row, its ``effort``/``cascade`` fields and the subtree clause on
    # ``pause``, net of the trimmed ``to``/``message``/``steps`` wording that
    # kept the wire schema inside bench_context_budget.py's budget. Re-measured.
    # 873 -> 875 (round 2, R2.3 + context-budget): the ops row names the
    # ``model_choice=model`` a tier needs (+), net of trimming the ``model``
    # and ``to`` field blurbs that put the wire schema 3 tokens over CI's
    # budget (-). Re-measured.
    # 875 -> 876 (PR #4566): the ``peek`` range blurb now spells the bare
    # ``'start[-]'`` form the parser accepts. Re-measured via this test's print.
    # 876 -> 759 (lean wire schemas): terse ``hub`` description and field
    # blurbs; per-op reference prose stays in ``tool://hub`` ops/notes.
    # 759 -> 815 (visual-evidence ergonomics): ``TOOL_NOTES["hub"]`` gains one
    # note that a peek window with image results names the child's image paths
    # and `read` shows them in the parent's session (+56 on-demand doc tokens;
    # the wire schema is unchanged). Re-measured via this test's print.
    # 815 -> 822 (review round 1 NIT): the note names the `read` hint line the
    # image footer also appends. Re-measured via this test's print.
    # 822 -> 859 (inline-image ergonomics): the peek image-path note distinguishes
    # `read` (tool trace) from embedding `![caption](/abs/path.png)` inline on
    # desktop (+37 on-demand doc tokens; wire schema unchanged). Re-measured.
    # 859 -> 880 (image_grid discovery): +21 tokens for advertising lop-ui
    # image_grid for 2+ related frames on hub reads (on-demand doc tokens only;
    # wire schema unchanged). Re-measured.
    "hub": 880,
    # 501 -> 532 (PR #4716): the ``scopes`` description documents read-only
    # ``chat:history`` and the default scope. Canonical render: only this entry moved.
    # 532 -> 558 (integrations hook control): adds ``get_app``, ``enable_hook``
    # and ``disable_hook`` to the op enum, description, and ``hook_id`` field.
    # 558 -> 650 (integrations update_channel): adds ``update_channel`` op plus
    # ``wake_min_severity``, ``configured_mentions``, and
    # ``allow_deterministic_runbooks`` fields.
    # 650 -> 678 (PR #5122, 76b3e79fe530): adds ``update_app`` to the purpose and
    # op enum and updates existing ``name``/``description`` help, including that
    # an empty description clears it. Only this row moved in the isolated
    # canonical cl100k_base render.
    "integrations": 678,
    # 350 -> 351 (video phase, 2026-10-10): the ``jobs`` description now says
    # "(task/bash/video)" — the video job type is a model-visible part of what
    # ``op='list'`` shows. One token, re-measured.
    # 347 -> 292: compressing the shared jobs description removes repetition,
    # not operations or authority. Re-measured through render_tool_doc and
    # count_text_tokens; every other canonical ledger entry is unchanged.
    "jobs": 292,
    "list_variables": 54,
    # NEW (Library): the six-op catalog tool's reference — filters, tag and
    # provenance rules, and the read-tier rationale. Measured through this
    # file's own renderer; no other entry moved.
    # RE-MEASURED (Librarian provenance): 683 -> 713. The `actor` bullet now
    # states the DERIVATION (the Librarian's own session records `librarian`,
    # every other session `agent`) and the reservation, replacing a sentence
    # that was simply wrong — it claimed a `librarian` default no caller ever
    # used. The `update` bullet gains the clause that a non-empty tag set
    # organizes too. Re-measured through this file's own printed table; no
    # other entry moved.
    "library": 713,
    "lsp": 272,
    # 116 -> 127 (memory move, round 1): the description now names
    # ``edit new_text={"move":"scope"}``, which makes the verb discoverable
    # without a guide lookup. Re-measured deliberately via this test's print.
    "memory": 109,
    "monitor": 367,
    "network": 894,
    # NEW (quiet-turn S0a, docs/design/quiet-turns.md §4): the ``no_reply``
    # doc — the argumentless call's description plus the "when NOT to call
    # it" notes. Re-measured via this test's own print, and it is the ONLY
    # entry that moved: every other count above is byte-identical.
    # PR #3318: 109 -> 121, measured by this test's canonical cl100k_base
    # ruler. The first wrapper wording measured 148; trimming it saves 27
    # tokens while keeping call-once/final-eval/stop and host-acceptance rules.
    "no_reply": 121,
    # NEW (notifications inbox, docs/design/notifications-inbox.md §3.1): the
    # ``notify`` doc — its description plus the five-field schema rendered by
    # this file's own renderer. Re-measured via this test's print; it is the
    # ONLY entry that moved, every other count is byte-identical.
    # RE-MEASURED (ask/notify dedupe): 242 -> 241 — "FYI ... never a question
    # (`ask` notifies)", worded less than the text it replaced.
    # RE-MEASURED (title guard, notifications design §3.1): 241 -> 260, the only
    # changed entry. The 19 tokens are the title rule (a placeholder is refused)
    # bought here as well as in the `system.md` clause, because this doc is what
    # the model reads at the moment it writes the title. Deliberately the SHORT
    # form: the full rule, including the `no_reply` alternative, rides the
    # refusal message and the prompt clause, and the context-budget ratchet bills
    # this surface on every request. Measured by this test's print, never pasted.
    # RE-MEASURED (wave 2): 260 -> 268. "metrics as a markdown table in body"
    # moved from the stripped params docstring into the description.
    # RE-MEASURED (PR #4967 actionable policy): 268 -> 251 (-17 tokens). Tightened
    # ``_NOTIFY_DESCRIPTION`` and ``NotifyParams.{key,priority}`` to the actionable
    # inbox contract and badge-silent ``low`` semantics.
    "notify": 251,
    # NEW (cross-session overview tool): deferred read-only local status survey;
    # measured via this test's printed table (0 upfront wire schema tokens).
    "overview": 725,
    "patience": 330,
    # Deferred native setup; measured by this test's printed table.
    # RE-MEASURED (PR #5255, plugins op='catalog'): 241 -> 365 (+124) is the ONLY
    # entry that moved — adds the read-only ``catalog`` op and ``category``/``query``/
    # ``limit`` parameters so agents (including Aida on first-run) can search the
    # curated catalog without mutating installs; deferred off-wire so start-context
    # budget is unchanged. Measured through this test's own printed table.
    # RE-MEASURED (feat/google-calendar-readonly): 365 -> 369 (+4) is the ONLY
    # entry that moved — adds ``calendar_readonly`` to ``PluginsParams.optional_bundles``
    # Literal for least-privilege Google Calendar opt-in; deferred off-wire so
    # start-context budget is unchanged. Measured through this test's own printed table.
    "plugins": 369,
    # RE-MEASURED 2026-10-20 (evidence-attachment discoverability): ``project``
    # 1098 -> 1143 is the ONLY entry that moved — the ``attach`` description now
    # names its occasion (frame/chart/log) and the copy-and-limit contract;
    # re-measured through this test's own printed table, not pasted.
    # RE-MEASURED (atomic op='milestone' + progress/attach): 1143 -> 1174 is the
    # ONLY entry that moved — ``TOOL_NOTES["project"]`` gained one sentence
    # documenting atomic ``progress`` + ``attach`` on ``op='milestone'`` while
    # wire schema size dropped (-17 chars). Re-measured through this test's own
    # printed table.
    # RE-MEASURED (op='list' status filter & live-first ordering): 1174 -> 1224
    # (+50 on-demand doc tokens in TOOL_NOTES["project"]; 0 upfront wire tokens).
    # RE-MEASURED (exact ID selectors): trim redundant op/owner/team help.
    "project": 1217,
    "project_delete": 95,
    # NEW (profile proposals, PR #3704): the deferred list/show/apply/reject
    # tool for Agents proposals; 116 tokens through this test's printed table.
    # RE-MEASURED (proposal ask summary): 116 -> 131 (+15), the description's
    # "ask with a short summary plus the proposal id" sentence.
    # RE-MEASURED (consent-free withdraw): 131 -> 152 (+21), the description
    # now states ``reject``/``withdraw`` dismiss a pending proposal without
    # changing the profile or needing owner approval (and ``withdraw`` enum).
    # RE-MEASURED (bulk profile approvals): 152 -> 193 (+41), the optional `ids`
    # batch selector in schema and one-card batch/cross-surface/no-ask description.
    "profile_proposal": 193,
    # 345 -> 344 (PR #4566): the ``range`` blurb names the bare ``'start[-]'``
    # form and drops "read". Re-measured via this test's print.
    # 344 -> 369 (Gen 14 PR 1): adds ``ReadParams.visual`` and updates the
    # description for native rich-document reading. Re-measured via this test's
    # canonical isolated renderer; no other entry moved.
    # 369 -> 285 (-84, Gen 24 PR #5776): built-in wire schema diet.
    # 285 -> 293 (+8, visual-evidence ergonomics): the description now says a
    # read image is shown to the user in this session. Re-measured via this
    # test's print; no other entry moved.
    # 293 -> 295 (+2, Gen 29 P2.4): native local-image viewing guidance (no OCR scripts).
    "read": 295,
    # NEW (redaction policy, PR #2796): the sanctioned public-copy reader.
    # 237 tokens measured through this test's own table; deliberately small —
    # it exists to avoid a bypass, not to be a second file browser.
    # RE-MEASURED: 121 -> 162 (#3106, repo_root added) -> 135 (#3106 trim) ->
    # 133 (merge of #3122, whose `_CONSUMER_CHECKOUTS` registry makes the
    # `repo_root` description name three checkouts; the same cut still fits the
    # `--kind child` budget arm, 30,380, which is the tighter ratchet).
    # Measured through this test's own assertion table after each change, never
    # carried from CI or guessed:
    #   .venv/bin/python scripts/run_bounded.py --timeout 300 -- \
    #     .venv/bin/python -m pytest
    #     tests/unit/tools/test_tool_docs.py::test_docs_stay_within_the_soft_cap_and_the_token_ledger_is_current
    # No other entry moved.
    "read_public_copy": 133,
    "read_variable": 67,
    "secret": 147,
    # NEW in this ledger (profile proposals, PR #3704): ``skill`` became a
    # deferred DEFAULT tool, so the default surface this test walks now renders
    # it; 427 tokens through this test's printed table, schema unchanged.
    "skill": 427,
    # Advertised surface re-measured: explicit repeat + confirmed-reuse detail
    # costs +86 opt-in tokens; 3182 chars remains below the 8192-char soft cap.
    "send": 796,
    # Spawn's tags field/description deliberately adds 21 reference tokens.
    # RE-MEASURED 2026-10-23 (session self-identity): the description gains one
    # sentence pointing at the listing's `(this session)` marker, so the doc
    # moves 819 -> 840. That sentence is the ONLY thing that moved; every other
    # count above is byte-identical, re-measured through this test's own
    # printed table rather than pasted.
    # RE-MEASURED (own-cwd slice 1): 840 -> 880. The delta is the `move` op
    # and its `cwd` field in the sessions schema. Measured through this test's
    # own assertion table after trimming the prose to fit the start-context
    # budget; no other entry moved.
    # RE-MEASURED (own-cwd slice 2): 880 -> 877. The `move` field description
    # was trimmed to fit the CHILD context-budget arm, and the rendered doc
    # follows it. Measured through this test's own table; no other entry moved.
    # RE-MEASURED (own-cwd, rebase onto the audited-reader main): 877 -> 868.
    # The `cwd` description is now the one clause the always-loaded schema can
    # afford (`move: destination directory.`), which is what took the delta of
    # this feature on the start-context arms from 168 chars to 125; the resolved
    # form moved to the `op='help'` entry, which the reference renders on demand
    # and the arms do not pay for. No other entry moved.
    # RE-MEASURED for the own-cwd `move` round-1 remediation: 868 -> 867. The
    # description LOST a token net: the per-op row no longer advertises the
    # three address fields a move cannot use (`session|target|pid, peer, cwd`
    # -> `cwd`, UX round 1 U6) and pays for the own-session clause in the
    # opening sentence with it. Nothing else moved; the field schema did not
    # change, so `tool_schemas` and `scripts/bench_context_budget.py` stand.
    # RE-MEASURED for the explicit-peer listing fix (PR #3897): 867 -> 868.
    # `peer` on `list` now SELECTS one remote device instead of narrowing the
    # remote half of a federated listing, so the `peer`/`scope` descriptions
    # and the reference's mesh sentence say "selects only that device" and the
    # `include_stored` refusal names `peer` beside `scope='remote'`. Net +1
    # token; well inside the soft cap. Nothing else moved.
    # RE-MEASURED 2026-11-13 (session park op, PR #3850, merged over #3897):
    # 868 -> 890. The delta is the `park` op's row and field copy in the
    # sessions `tool://` reference — a new documented op, so the cost is
    # deliberate and opt-in. Re-measured through this test's own printed table
    # on the merged tree; it is the ONLY entry that moved, and the soft-cap
    # assertion above it still holds. The schema-side cost of the same op is
    # the context-budget bench's ledger, not this one.
    # RE-MEASURED 2026-11-23 (stop `force`, runtime memory-runaway incident):
    # 890 -> 915. The delta is the `force` input in `stop`'s row plus its
    # summary/refusal clauses naming when the escalation is legitimate — the
    # reference is where that contract belongs (the schema field stays one
    # clause). Measured through this test's own printed table; the ONLY entry
    # that moved.
    # RE-MEASURED for that PR's round-1 remediation (#4519, R2/U8): 915 -> 906.
    # The stop row's `force` clause and refusal were tightened, and the
    # `force`/`peer`/`include_stored` field clauses shortened (same meaning) to
    # bring `scripts/bench_context_budget.py` back under its budget. The ONLY
    # entry that moved.
    # RE-MEASURED 2026-11-25 (remote list paging): 906 -> 924. `list` gains the
    # `cursor` input and its refusal clause (a remote `query` is forwarded, a
    # `cursor` needs `peer`). Round-1 remediation trimmed the `sessions` field
    # clauses to bring `context-budget` back under budget: 924 -> 905, measured
    # through this test's own printed table; the ONLY entry that moved.
    # Owner-only goal/loop: 905 -> 876 measured with the capable host fixture.
    # The op enum and field descriptions no longer repeat the accepted sets.
    # 898 -> 937 (mesh file transfer S3): the generic document carries the new
    # enum entries, op descriptions and `path` field. This ledger calls render_tool_doc,
    # not the special sessions help renderer (which has its own byte budget).
    "sessions": 937,
    # Desktop background proposals: 187 -> 270, measured on the canonical
    # default surface. The placement example and approval guidance are
    # on demand, keeping the existing value field and no new per-call keys.
    # Visibility proposals: 270 -> 273, measured with the same default surface.
    "setting": 273,
    # NEW (V2-4 agent tags, 2026-10-20): the ``tags`` doc — the names-only
    # assignment rule, the caps, the remote refusal and the receipt contract.
    # Deliberate cost of that reference being one read away; the same tool's
    # schema is the whole of ``scripts/bench_context_budget.py``'s raise
    # (measurement recorded there), so the two ledgers move together.
    # 528 -> 531 in review round 2: the receipt claim is qualified to
    # ``assign``, because ``create``/``list``/``rename`` name categories only.
    "tags": 531,
    # NEW (claude.ai artifact data store, 2026-10-21): the ``artifact_data``
    # doc — the per-action field table, the path/`me` rules and the
    # ``if_version`` contract. The tool is DEFERRED, so this doc is what the
    # first ``tool://`` read or call teaches; its schema adds nothing to the
    # start context (``scripts/bench_context_budget.py`` unchanged).
    "artifact_data": 836,
    # RE-MEASURED (PR #4837, concise delegation wording): 616 -> 602 (-14
    # tokens from tightening the ``task`` tool description).
    "task": 602,
    # 485 -> 779 (#2521, team-member model tier / reasoning effort): the whole
    # delta is the new ``overrides`` parameter, and it is SCHEMA rather than
    # prose — the same arm renders the doc back at 485 when that property and its
    # ``$defs.TeamOverride`` entry are stripped, i.e. the cost is the nested
    # list-of-objects shape and its three field descriptions, not added
    # sentences. It is the ONLY entry that moved. Re-measured deliberately
    # through this test's own printed table; the tier arm below is unmoved
    # because this doc does not read config. RE-MEASURED (LOH-9 S2): 779 ->
    # 1018, the scope rule and delete semantics; measured with the same printed
    # table, and the tier arm below still does not read config.
    # RE-MEASURED (LOH-9 S3): 1018 -> 1030, the fork-copy clause; only this
    # and the ``agent`` entry moved.
    # RE-MEASURED (LOH-9 S4): 1030 -> 1109, the same promotion delta; the team
    # doc also states that a replace may cover a member, which the agent twin
    # does not need.
    # RE-MEASURED (LOH-9 S5): 1109 -> 1400 — the promote row, the promote and
    # member-copy step, the corrected refusal copy and the collision clause;
    # the same printed table.
    # RE-MEASURED (F0, #3054): 1400 -> 1399 -- the ``scope`` default wording,
    # the same -1 as the agent twin.
    # RE-MEASURED (PR #3143, Radient Saver pins): 1399 -> 1431 (+32), the
    # per-slot ``saver`` member field; the same printed table as ``agent``.
    # RE-MEASURED (profile proposals, PR #3704): 1464 -> 1500 (+36), the same
    # Agents-proposal notes line as ``agent``.
    # RE-MEASURED (proposal ask summary): 1500 -> 1529 (+29), the same
    # summary-plus-id notes line as ``agent``.
    # RE-MEASURED (agent/team autonomy + lossless edits, 2026-11): 1500 -> 1574
    # (+74), the same params and notes line as ``agent``.
    # RE-MEASURED (merge of main #3777 + paged show, PR #3804 round 1):
    # 1574 -> 1646 (+72), the same params and notes line as ``agent``.
    # RE-MEASURED (System 1 team suggestions + team self-attach): 1646 -> 1833
    # (+187), the ``attach``/``detach`` op enum values, parameter descriptions,
    # two op rows and the SELF-ASSIGN notes paragraph; measured via this test's
    # own ``render_tool_doc`` + ``count_text_tokens`` arm, and the ONLY entry
    # that moved. ``team`` schema is deferred, so start context is unchanged.
    # 1833 -> 1866 (bulk profile approvals): same +33 proposal notes delta as `agent`.
    # RE-MEASURED (team self-switch clarity): 1866 -> 1904 (+38), `attach` description,
    # op blurb and SELF-ASSIGN note now state `attach` replaces/switches the current
    # team without detaching first. `team` is deferred, so start context is unchanged.
    "team": 1904,
    "team_delete": 86,
    # RE-MEASURED (Gen 9 PR 1): 536 -> 541 (+5), showing the compact
    # ``op='init', items=[...]`` call shape in ``build_todo_tool`` description.
    # RE-MEASURED (parallel activity): 541 -> 564 (+23) for the `start` op and
    # lookup rules, with shorter always-on items/phase descriptions.
    # RE-MEASURED (Gen 15 PR 1): 564 -> 560 (-4), reverting ``build_todo_tool``
    # description to neutral op list without the ``op='init', items=[...]``
    # call template.
    # RE-MEASURED (mid-turn todo freshness nudge, ``feat/todo-sync-nudge``):
    # ``todo`` 560 -> 663 is the ONLY entry that moved — the `tool://todo` notes
    # now state progress hygiene (mark verified items `done` promptly, refresh
    # `block` reasons as conditions move, `start` parallel active items, and
    # reconcile on mid-turn nudges batched with real work). Off the wire, so
    # ``bench_context_budget.py``'s tool_schemas are byte-identical.
    "todo": 615,
    # NEW (video phase, 2026-10-10): the ``video_status`` doc — the cold-safe
    # read side: states, the at-most-once registration and the watcher handoff.
    "video_status": 202,
    "wait": 268,
    # RE-MEASURED (wake local-clock fix, PR #3485): 308 -> 333 (+25). The `at`
    # description now says the one thing a model gets wrong about this value —
    # 'HH:MM' is this device's LOCAL clock, not UTC — and names the two forms
    # that are exact ('+30m', ISO with an offset). Deliberate and reviewed: the
    # text is billed every turn, so the cost is paid here in the ledger rather
    # than discovered as context creep.
    "wake": 333,
    # RE-MEASURED (web-research-speed): 348 -> 363 — the new optional
    # ``query`` parameter (passage previews for oversized pages) in the
    # rendered schema, net of the description trimmed to pay for it.
    # RE-MEASURED (source photos, PR #5234): 363 -> 346 — the shorter
    # description more than offsets the new ``photo`` parameter.
    "web_fetch": 346,
    "web_read": 221,
    # RE-MEASURED (web-research-speed): 189 -> 193 — "with `query`" steers the
    # follow-up fetch of a result toward a passage preview.
    # RE-MEASURED (radient native search chain, PR #4553): 193 -> 196 — the
    # ``radient`` provider id joins the rendered ``provider`` enum. The only
    # entry that moved; measured through this test's own printed table.
    # RE-MEASURED (native search vendors, PR #4569): 196 -> 208 — the
    # ``provider`` enum gains openai/anthropic/xai/alibaba. Deliberate: a
    # native vendor the model cannot force is not selectable at all.
    # RE-MEASURED (native-search family, PR2 part B): 208 -> 222 (+14) — the
    # enum gains google/kimi/zai/mistral/openrouter, for the same reason.
    # RE-MEASURED (PR #4569 context-budget offset): 222 -> 208 (-14) — the
    # description drops its "Use provider only for a specific enabled source"
    # sentence, which repeated the ``provider`` parameter's own description,
    # and tightens the parallel-batching line; pays for the enum growth above.
    # RE-MEASURED (PR #4569 second offset, after main grew +14 chars of
    # instructions): 208 -> 201 (-7) — "load balancing" kept only in the
    # ``provider`` description, ``max_results`` drops "Maximum" (the schema
    # carries the bound), tighter fetch/parallel wording. Enum unchanged.
    # Keenable adds one enum entry; the shorter provider override description
    # offsets it without changing the measured total.
    "web_search": 201,
    # 137 -> 133 (-4, Gen 24 PR #5776): built-in wire schema diet.
    "write": 133,
    # 1440 -> 1432 (-8, PR #5964): D20 Settings > Location privacy copy trim.
    "places": 1432,
}

#: The SAME ledger's other arm: ``agent``/``task`` rendered against a
#: tiers-configured ``values.subagents`` (the synthetic selectors the effort
#: tests already use, so the config shape lives in one place). Recorded so a
#: change to the config-sensitive branch is a visible edit here rather than a
#: machine-dependent surprise. RE-MEASURED 2026-10-01 by the slimming wave:
#: 716 -> 855 and 585 -> 668, the same moved-here-on-purpose growth the clean
#: arm documents (the per-op tables and notes now carry what the wire used
#: to).
#: 878/672 -> 815/639 (2026-10-08, context diet): the same collapse and
#: intent-description cut as the canonical table above.
#: 639 -> 635 (and `task` 488 -> 484 above): the sentence the depth gate added to
#: the model_choice note is gone again (revert of the nested tier-choice gate).
#: 811 -> 833 (#2509): the same +22 the canonical table above takes, because
#: the qualified tools/effort/delegate descriptions render on both arms.
#: 833 -> 1073 (LOH-9 S2): the same scope ladder the canonical arm takes; the
#: tier arm renders it identically, so `task` stays 764.
#: 1073 -> 1085 (LOH-9 S3): the one-clause fork exception, the same +12 as
#: the canonical arm; `task` stays 764.
#: RE-MEASURED (LOH-9 S4): agent 1085 -> 1148; ``task`` is unmoved because the
#: promotion fields are on ``agent``/``team``, not on the launch tool.
#: RE-MEASURED (LOH-9 S5): agent 1148 -> 1394, the same +246 the canonical arm
#: takes because both arms render the completed notes; ``task`` stays 764.
#: RE-MEASURED (F0, #3054): agent 1394 -> 1393, the same -1 ``scope``-default
#: wording as the canonical arm; ``task`` stays 764.
#: RE-MEASURED (PR #3143): agent 1437 -> 1470, the same +33 ``saver`` param
#: as the canonical arm; ``task`` stays 764 (Saver is not a launch field).
#: RE-MEASURED (profile proposals, PR #3704): agent 1491 -> 1527, the same +36
#: Agents-proposal notes line as the canonical arm; ``task`` stays 764.
#: RE-MEASURED (PR #3704 context-budget trim): agent 1527 -> 1500, the same
#: -27 field-description trim as the canonical arm; ``task`` stays 764.
#: RE-MEASURED (proposal ask summary): agent 1500 -> 1529, the same +29
#: summary-plus-id notes line as the canonical arm; ``task`` stays 764.
#: RE-MEASURED (agent/team autonomy + lossless edits, 2026-11): agent
#: 1500 -> 1591, the same +91 params/notes as the canonical arm; ``task`` 764.
#: RE-MEASURED (merge of main #3777 + paged show, PR #3804 round 1): agent
#: 1591 -> 1661, the same +70 as the canonical arm; ``task`` stays 764.
#: RE-MEASURED (PR #4837, concise delegation wording): ``task`` 764 -> 750,
#: the same -14 description trim as the canonical arm; ``agent`` stays 1718.
#: RE-MEASURED (lean wire schemas): ``agent`` 1718 -> 1535 (-183), terse
#: parameter descriptions on ``AgentParams`` + ``_effort_pin_description``.
TIER_ARM_TOKENS: dict[str, int] = {"agent": 1568, "task": 750}


async def _noop_execute(*_args: Any, **_kwargs: Any) -> ToolResult:
    raise AssertionError("tool bodies are never executed by these tests")


def _tool(
    name: str,
    *,
    label: str = "",
    description: str = "",
    parameters: Any = None,
    hidden: bool = False,
) -> AgentTool:
    return AgentTool(
        name=name,
        label=label,
        description=description or f"{name} tool",
        parameters=parameters if parameters is not None else {"type": "object", "properties": {}},
        hidden=hidden,
        execute=_noop_execute,
    )


def _text_of(result: ToolResult) -> str:
    return "".join(block.text for block in result.content if isinstance(block, TextContent))


@pytest.fixture()
def hermetic_config(tmp_path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An ISOLATED, EMPTY config directory — the arm CI renders.

    ``agent`` and ``task`` build their docs from ``values.subagents`` config
    (``model_choice`` / ``models``, read through ``local_operator.config``), so
    a run without this renders whatever the RECORDER's machine is configured
    with: measured, the two docs are 687/422 tokens clean and 714/581 with
    tiers configured — exactly how this suite once passed on CI and failed on
    a tiers box (B2/Q-2). Empty here = the canonical arm.
    """
    config = tmp_path / "config"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config))
    return config


@pytest.fixture()
def default_surface(hermetic_config: Path) -> list[AgentTool]:
    """The full default tool surface, exactly as the budget bench measures it.

    Reuses ``scripts/real_tool_surface.build_real_tools`` so these drift tests
    and the ``context-budget`` CI guard cannot disagree about what "the default
    surface" is: it forces the three machine-probing createIf gates (browser,
    console and the image provider) deterministically ON, which is what makes a
    CI runner and a developer box measure the same surface — the count is
    ``len(DEFAULT_TOOL_NAMES)``, asserted below rather than spelled here.
    Function-scoped (not module-scoped)
    because the builders read the config at BUILD time, so each test's
    :func:`hermetic_config` must apply to its own render; the fixture is taken
    for its env side effect alone.
    """
    tools = build_real_tools(".")
    assert {tool.name for tool in tools} == set(DEFAULT_TOOL_NAMES), (
        "the default surface changed shape (a builder is gated off, or a tool "
        "was added/removed); update this suite's expectations with it"
    )
    return tools


# ---------------------------------------------------------------------------
# An independent schema walker (the drift oracle for completeness above)
# ---------------------------------------------------------------------------


def _deref(schema: Any, root: dict[str, Any]) -> Any:
    """Resolve a local ``$ref`` against the root ``$defs``; other schemas pass."""
    if isinstance(schema, dict):
        ref = schema.get("$ref")
        if isinstance(ref, str) and ref.startswith("#/$defs/"):
            defs = root.get("$defs")
            if isinstance(defs, dict):
                return defs.get(ref.split("/")[-1], schema)
    return schema


def _nested_containers(subschema: Any, root: dict[str, Any]) -> list[dict[str, Any]]:
    """Object schemas whose properties belong one level deeper in the doc.

    A field name can hide behind three container shapes — an inline object, an
    array's ``items``, or an ``anyOf`` branch with an object arm — and all
    three are how this codebase's schemas nest their models.
    """
    resolved = _deref(subschema, root)
    if not isinstance(resolved, dict):
        return []
    candidates = [resolved]
    for branch in resolved.get("anyOf") or ():
        candidates.append(_deref(branch, root))
    if isinstance(resolved.get("items"), dict):
        candidates.append(_deref(resolved["items"], root))
    return [
        candidate
        for candidate in candidates
        if isinstance(candidate, dict)
        and isinstance(candidate.get("properties"), dict)
        and candidate["properties"]
    ]


def _collect_enums(subschema: Any, root: dict[str, Any], enums: set[str]) -> None:
    resolved = _deref(subschema, root)
    if not isinstance(resolved, dict):
        return
    for literal in resolved.get("enum") or []:
        enums.add(str(literal))
    for branch in resolved.get("anyOf") or ():
        _collect_enums(branch, root, enums)
    if isinstance(resolved.get("items"), dict):
        _collect_enums(resolved["items"], root, enums)


def _collect_entries(
    schema: Any,
    root: dict[str, Any],
    depth: int,
    entries: dict[tuple[int, str], set[str]],
) -> None:
    """``(depth, name) -> enum literals`` the doc must carry at that position.

    ``depth`` is the CONTAINER level: root properties live at 0, and the
    renderer indents two spaces per level, so the pair pins both the name AND
    the line it must appear on — not merely that the bytes occur somewhere.
    """
    resolved = _deref(schema, root)
    if not isinstance(resolved, dict):
        return
    properties = resolved.get("properties")
    if not isinstance(properties, dict) or not properties:
        return
    for name, subschema in properties.items():
        literals = entries.setdefault((depth, str(name)), set())
        _collect_enums(subschema, root, literals)
        if depth >= _WALK_DEPTH_CAP:
            continue
        for child in _nested_containers(subschema, root):
            _collect_entries(child, root, depth + 1, entries)


def _structured_lines(doc: str, depth: int, name: str) -> list[str]:
    """The rendered parameter line(s) for ``name`` at container ``depth``.

    The renderer writes one line per property, ``{indent}- `name` (annotations)``
    with two spaces of indent per nesting level. Matching THAT form — rather
    than "the name occurs somewhere in the doc" — is what lets the oracle see
    a dropped line: a name surviving only in prose (a description quoting it,
    the Purpose paragraph) does not count (M1).
    """
    prefix = f"{'  ' * depth}- `{name}` ("
    return [line for line in doc.splitlines() if line.startswith(prefix)]


def _max_properties_depth(schema: Any, root: dict[str, Any], depth: int = 0) -> int:
    """Deepest ``properties`` container in the schema, unbounded."""
    resolved = _deref(schema, root)
    if not isinstance(resolved, dict):
        return -1
    best = -1
    properties = resolved.get("properties")
    if isinstance(properties, dict) and properties:
        best = depth
        for subschema in properties.values():
            for child in _nested_containers(subschema, root):
                best = max(best, _max_properties_depth(child, root, depth + 1))
    for branch in resolved.get("anyOf") or ():
        best = max(best, _max_properties_depth(branch, root, depth))
    if isinstance(resolved.get("items"), dict):
        best = max(best, _max_properties_depth(resolved["items"], root, depth + 1))
    return best


# ---------------------------------------------------------------------------
# Completeness (§3.1) and the depth cap it depends on
# ---------------------------------------------------------------------------


def test_every_default_surface_property_name_and_enum_literal_reaches_its_doc(
    default_surface: list[AgentTool],
) -> None:
    """No name, type or enum literal may be dropped from a rendered doc.

    This is the reason the mechanism can replace reference prose: the reader
    gets the FULL accepted surface, not a summary of it. A missing enum
    literal is a wrong answer to the exact question ``read tool://<tool>`` is
    asked; a missing property name reads as "this field does not exist".

    The name check is STRUCTURAL (M1): each collected ``(depth, name)`` pair
    must appear as the rendered parameter line at its own indentation, and
    each enum literal must appear INSIDE that line. A substring check would
    pass whenever a dropped line's name (or literal) still occurs in the
    surrounding prose — e.g. ``timeout`` inside another field's description —
    which is exactly the drift this oracle exists to catch.
    """
    for tool in default_surface:
        doc = render_tool_doc(tool)
        entries: dict[tuple[int, str], set[str]] = {}
        _collect_entries(tool.parameters or {}, tool.parameters or {}, 0, entries)
        missing_lines: list[str] = []
        missing_literals: list[str] = []
        for (depth, name), literals in sorted(entries.items()):
            lines = _structured_lines(doc, depth, name)
            rendered = f"{'  ' * depth}- `{name}` ("
            if not lines:
                missing_lines.append(rendered)
                continue
            for literal in sorted(literals):
                if not any(literal in line for line in lines):
                    missing_literals.append(f"{rendered} lacks enum literal {literal!r}")
        assert (
            not missing_lines
        ), f"{tool.name}: parameter line(s) missing from its tool:// doc: {missing_lines}"
        assert not missing_literals, (
            f"{tool.name}: enum literals missing from their parameter line(s): "
            f"{missing_literals}"
        )


def test_default_surface_fits_the_documented_depth_cap(
    default_surface: list[AgentTool],
) -> None:
    """The depth cap is a standing decision, not a silent truncation.

    If a future schema nests its models one level deeper than the renderer
    walks, the doc would silently drop those field names (and the completeness
    test above, written to the same cap, would not notice). This fails FIRST,
    by name, so the choice is explicit: trim the nesting, or raise the cap and
    the walkers together.
    """
    too_deep = {
        tool.name: _max_properties_depth(tool.parameters or {}, tool.parameters or {})
        for tool in default_surface
    }
    offenders = {name: depth for name, depth in too_deep.items() if depth > _WALK_DEPTH_CAP}
    assert not offenders, (
        f"schemas nested deeper than the {_WALK_DEPTH_CAP}-level cap: {offenders}. "
        "The doc drops those field names; raise the cap deliberately or flatten "
        "the schema."
    )


# ---------------------------------------------------------------------------
# Determinism (§3.2)
# ---------------------------------------------------------------------------


def test_render_is_deterministic_including_a_schema_json_round_trip(
    default_surface: list[AgentTool],
) -> None:
    """Two renders are byte-equal; a JSON round-tripped schema renders equal too.

    The round trip is the shape a schema has after persistence, and the one
    the drift tests compare against (``json.dumps/loads``) — an implementation
    leaning on dict identity, insertion quirks or formatting locale would pass
    the first assertion and fail this one. It also pins that the renderer does
    not mutate the tool it reads.
    """
    for tool in default_surface:
        before = json.dumps(tool.parameters, sort_keys=True)
        first = render_tool_doc(tool)
        assert render_tool_doc(tool) == first, f"{tool.name}: two renders differ"
        reloaded = tool.model_copy(deep=True)
        reloaded.parameters = json.loads(json.dumps(tool.parameters))
        assert (
            render_tool_doc(reloaded) == first
        ), f"{tool.name}: render differs after a JSON schema round-trip"
        assert (
            json.dumps(tool.parameters, sort_keys=True) == before
        ), f"{tool.name}: the renderer mutated its input schema"


# ---------------------------------------------------------------------------
# Token ledger + soft cap (§3.3)
# ---------------------------------------------------------------------------


def test_docs_stay_within_the_soft_cap_and_the_token_ledger_is_current(
    default_surface: list[AgentTool],
) -> None:
    """The 8 KiB soft cap holds, and the ledger changes are DELIBERATE.

    The cap keeps ``read``'s runtime shaping (16 KiB) dormant; the ledger
    makes a doc getting more expensive a visible, reviewed edit in the same
    diff rather than creep nobody notices. The failure prints the whole new
    table so the update is a paste, not an archaeology dig.
    """
    current: dict[str, int] = {}
    oversized: list[str] = []
    for tool in default_surface:
        doc = render_tool_doc(tool)
        if len(doc) > DOC_SOFT_CAP_CHARS:
            oversized.append(f"{tool.name}: {len(doc)} chars")
        current[tool.name] = count_text_tokens(doc)
    assert not oversized, (
        f"tool:// docs exceed the {DOC_SOFT_CAP_CHARS}-char soft cap: {oversized}. "
        "Names/types/enums are never truncated — trim authored prose instead."
    )
    if current != MEASURED_TOKENS:
        raise AssertionError(
            "The tool:// token ledger moved. Re-measure deliberately before "
            "updating MEASURED_TOKENS in this file:\n\n"
            f"MEASURED_TOKENS = {json.dumps(current, indent=4, sort_keys=True)}"
        )


def test_the_bridge_doc_explains_the_withheld_body_fields(
    default_surface: list[AgentTool],
) -> None:
    """The fields an agent reads must mean something where the agent reads them.

    A peer agent refused to act on a ``body: null`` row, and the round-1 draft
    explained ``delay`` in a docstring no reader is served (QA Q-1): the text
    below is what ``read tool://bridge`` actually returns.
    """

    doc = render_tool_doc(next(tool for tool in default_surface if tool.name == "bridge"))

    for field in ("delay", "transient", "receiver_last_active_s"):
        assert field in doc, f"the bridge doc does not explain {field}"


def test_the_roster_note_renders_only_when_the_live_enum_supports_it(
    default_surface: list[AgentTool],
) -> None:
    import copy

    bridge = next(tool for tool in default_surface if tool.name == "bridge")
    hidden = render_tool_doc(bridge)
    # A gated note must take its capability proof from the live enum only.
    params = copy.deepcopy(bridge.parameters)
    params["properties"]["op"]["enum"].append("channel_members")
    allowed = render_tool_doc(bridge.model_copy(update={"parameters": params}))
    assert "channel_members" not in hidden
    assert "pending invitations" in allowed and "latest `channels` page" in allowed
    assert "`channel_id`" in allowed and "look up names in `directory`" in allowed


@pytest.mark.asyncio
@pytest.mark.parametrize("vault_open", [False, True])
@pytest.mark.parametrize("endpoint", [None, "bep_other", "bep_docs"], ids=["off", "other", "match"])
async def test_the_designated_bridge_reference_fits_the_cap(
    tmp_path, monkeypatch, vault_open, endpoint
) -> None:
    from local_operator.aida.state import write_state
    from local_operator.team_bridge.client import TeamBridgeClient
    from local_operator.team_bridge.tool import BridgeRuntime
    from local_operator.team_bridge.types import OwnerSnapshot
    from local_operator.vault_agent import eligibility

    monkeypatch.setattr(eligibility, "is_open", lambda _root: vault_open)
    session_id = "sess_docs_cos"
    write_state(tmp_path, {"session_id": session_id})
    # The designated schema checks coordination against the bound endpoint
    # even when the feature is off. Building the reference needs no hub request.
    owner = OwnerSnapshot(
        credential_id=1,
        account_id="acc_docs",
        tenant_id="ten_docs",
        endpoint_id="bep_docs",
        canonical_base_url="https://bridge-docs.example/v1",
        enrollment_generation=1,
    )
    runtime = BridgeRuntime(
        client=TeamBridgeClient(
            tmp_path, base_url=owner.canonical_base_url, credential_id=owner.credential_id
        ),
        config_dir=tmp_path,
        tenant_id=owner.tenant_id,
        owner=owner,
        session_id=session_id,
    )
    # The live schema grows only for a matching pilot enrollment. Its
    # longest reference also carries the independent Vault fields.
    bridge_config = {"enabled": True}
    if endpoint is not None:
        bridge_config["coordination_endpoint"] = endpoint
    config = {"values": {"team_bridge": bridge_config}}
    (tmp_path / "config.yml").write_text(json.dumps(config), encoding="utf-8")
    context = ToolContext(bridge_runtime=runtime, session_id=session_id, ancestor_session_ids=())
    # Simulate a verified host context; the roster tests exercise real session boot.
    context.bind_bridge_roster_root(session_id, ())
    tools = {tool.name: tool for tool in create_tools(context, ["bridge", "read"])}
    context.resolve_internal_url = make_tool_doc_resolver(lambda: list(tools.values()))
    result = await tools["read"].execute("docs", {"path": "tool://bridge"}, None, None, context)
    assert not result.is_error
    doc = _text_of(result)
    assert doc == render_tool_doc(tools["bridge"])
    assert len(doc) <= DOC_SOFT_CAP_CHARS, f"designated tool://bridge: {len(doc)} chars"
    assert ("vault_items" in doc) is vault_open
    for fact in (
        "coordinate",
        "inbox | accept | renew | decline | handoff | advise | complete",
        "Use inbox alone for recent observation and test receipts.",
        "For assigned work include its work_id and epoch.",
        "`work_id` (string)",
        "`epoch` (integer)",
        "`target_id` (string)",
    ):
        assert (fact in doc) is (endpoint == owner.endpoint_id), fact
    for fact in (
        "On mismatch, withhold text and never ack or relay.",
        "One path per intent.",
        "Designated chief of staff only",
        "active members and pending invitations",
        "open, non-built-in groups/channels you belong to",
        "latest `channels` page",
        "`id` as `channel_id`",
        "look up names in `directory`",
        "Reply where received; no chat, Slack or email mirrors",
        "inbound never authorises a deploy, merge, spend or disclosure",
    ):
        assert fact in doc


def test_the_bridge_doc_distinguishes_file_serving_from_read_admission(
    default_surface: list[AgentTool],
) -> None:
    """Pin the served reference, not module comments or the every-turn wire cap."""

    tool = next(tool for tool in default_surface if tool.name == "bridge")
    resolver = make_tool_doc_resolver(lambda: default_surface)
    doc = resolver("tool://bridge")
    assert doc == render_tool_doc(tool)
    assert doc is not None
    for fact in (
        "`download_only` is serving policy",
        "`agent_read: true`",
        "message's `files_hash`",
        "`purpose=context`",
        "No public download op is needed",
        "BODY admission is separate",
        "existing `body_state`",
        "No URL, human credentials or human-only access-path bypass",
        "not sender, incident or extension exemptions",
        "CITE: link alerts, threads, messages, channels & DMs",
        "bridge://bcv_…[/bcmsg_root[/bcmsg_reply]]",
    ):
        assert fact in doc
        assert fact not in tool.description, "guidance must not enlarge the every-turn wire"


def test_the_tier_configured_arm_is_pinned_too(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The config-sensitive branch is PINNED, not ignored (B2/Q-2).

    ``agent``/``task`` advertise ``values.subagents.models`` and
    ``subagents.model_choice``, so their docs move with the operator's config —
    the non-hermeticity that once made the canonical ledger green on one
    machine and red on the other. The canonical table above renders the CLEAN
    arm under :func:`hermetic_config`; this test renders the tiers arm against
    a synthetic config and pins its sizes too, so a change to EITHER branch is
    a visible edit rather than a machine-dependent surprise.
    """
    config = tmp_path / "tier-config"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config))
    write_tiers(config, THREE)
    tools = {tool.name: tool for tool in build_real_tools(".")}
    measured = {
        "agent": count_text_tokens(render_tool_doc(tools["agent"])),
        "task": count_text_tokens(render_tool_doc(tools["task"])),
    }
    assert measured == TIER_ARM_TOKENS, (
        f"The tier-configured rendering moved: {measured}. Re-measure "
        "deliberately and update TIER_ARM_TOKENS."
    )
    # The branch is real: both docs differ from the clean arm's bytes.
    assert measured["agent"] != MEASURED_TOKENS["agent"]
    assert measured["task"] != MEASURED_TOKENS["task"]


#: The slimming wave's no-loss map (audit items 2+3): prose CUT from the
#: always-loaded wire must be reachable in ``read tool://<name>`` — that
#: pairing is what makes the cut a MOVE rather than a deletion. Each phrase
#: below was removed from the tool's own wire bytes (description + parameter
#: schema, the bytes ``scripts/bench_context_budget.py``'s ``tool_schemas``
#: counter measures) by the wave, and each must render in the doc's ops table
#: or notes section.
#:
#: Asserted BOTH ways on purpose. ``in doc`` alone would pass while the
#: phrase still rode every request (no saving, no move); ``not in wire``
#: alone would pass with the detail deleted outright. The pair is the
#: contract, and it is why the wave's per-tool PR mapping table can say
#: "moved" rather than "cut".
MOVED_WIRE_DETAIL: dict[str, tuple[str, ...]] = {
    "agent": ("companion agents are the canonical one",),
    "ask": ("Every question also offers the user a free-text answer",),
    "browser": (
        "a redacted handle is not yours to drive",
        # The read actions' representative moved phrase: the hit-test ORDER is
        # operationally load-bearing (the first entry is what receives the
        # click) and now lives in tool://browser, not on the wire.
        "topmost first",
    ),
    "console": ("a terminal in another window has none",),
    "hub": (
        "the fast way to check on a running child",
        "Several ids address several subagents",
    ),
    "network": ("required by create/engage/stop/delete",),
    # Project's second candidate phrase, "multiple paragraphs, headings, lists
    # and code", was dropped from this map by the #1837 fold: that lane
    # deliberately keeps it on the wire (its description contract is built
    # from DESCRIPTION_MAX and pinned by
    # test_project_tool.py::test_the_schema_text_names_the_cap_the_refusal_enforces),
    # so the both-ways assertion cannot hold for it. The milestone-rationale
    # phrase stays as this tool's representative move.
    "project": ("derived, not stored", "<= 10 files, <= 5 MB each"),
    # Context diet (deferred-tools PR): the delivery modes and the fresh
    # session refusal left the description; the per-op prose left todo.op.
    "send": ("is not a recipient: sends to it are refused",),
    "task": ("a registered profile or a packaged starter",),
    "todo": ("Abandon items that are no longer needed",),
}


@pytest.mark.parametrize("name", sorted(MOVED_WIRE_DETAIL))
def test_cut_wire_prose_moved_into_the_tool_doc(
    default_surface: list[AgentTool], name: str
) -> None:
    """Wave-1 cut phrases, pinned both ways: in the doc, gone from the wire.

    A failure of the first assertion means the doc lost detail the wire gave
    up; a failure of the second means the phrase never left the wire (the
    "move" saved nothing) or a later edit re-inlined it — move it back out
    of the schema or the description, or pick a different representative
    phrase for this tool.
    """
    tool = next(tool for tool in default_surface if tool.name == name)
    doc = render_tool_doc(tool)
    wire = (tool.description or "") + json.dumps(tool.parameters or {})
    for phrase in MOVED_WIRE_DETAIL[name]:
        assert phrase in doc, f"{name}: cut phrase not reachable in tool://{name}: {phrase!r}"
        assert phrase not in wire, (
            f"{name}: phrase still on the always-loaded wire — the move saved "
            f"nothing, so either cut it or drop it from MOVED_WIRE_DETAIL: {phrase!r}"
        )


@pytest.mark.parametrize("name", ["agent", "team"])
def test_the_promote_op_and_step_are_reachable_in_the_rendered_doc(
    default_surface: list[AgentTool], name: str
) -> None:
    """The ledger pins SIZE, not content: a same-length edit could drop the row.

    The design's guidance-reachability metric is an assertion, not eyeballing, so
    both halves the model reads are pinned by phrase: the authored Ops-table row
    and the narrative PROMOTE step.
    """
    doc = render_tool_doc(next(tool for tool in default_surface if tool.name == name))
    assert "\n- promote: " in doc, f"tool://{name} lost its promote row"
    assert "\n- PROMOTE: " in doc, f"tool://{name} lost the promote step in its notes"


def test_authored_notes_and_renderers_name_real_tools(
    default_surface: list[AgentTool],
) -> None:
    """``TOOL_NOTES``/``SPECIAL_RENDERERS`` keys must be real tool names.

    Both are module-level mappings consulted at resolve time, so a typo in a
    key would not crash anything — the entry would simply never be used, and
    the doc would silently miss its authored ops. This makes the typo loud.
    """
    names = {tool.name for tool in default_surface}
    assert set(TOOL_NOTES) <= names, f"TOOL_NOTES keys not real: {sorted(set(TOOL_NOTES) - names)}"
    assert (
        set(SPECIAL_RENDERERS) <= names
    ), f"SPECIAL_RENDERERS keys not real: {sorted(set(SPECIAL_RENDERERS) - names)}"


# ---------------------------------------------------------------------------
# Authored attachments: ops table + notes hook
# ---------------------------------------------------------------------------


def test_authored_ops_and_notes_render_in_the_documented_shape() -> None:
    """The pilot seam: ``ToolDocNotes`` renders as the per-op table (§2.3)."""
    notes = ToolDocNotes(
        ops=(
            ToolDocOp(op="list", blurb="Show things.", fields=("id", "owner")),
            ToolDocOp(op="delete", fields=("id",)),
        ),
        notes="Only the owner may delete.",
    )
    doc = render_tool_doc(_tool("widget"), notes=notes)
    assert "## Ops" in doc
    assert "- list: Show things. — fields: id, owner" in doc
    assert "- delete — fields: id" in doc
    assert "## Notes" in doc
    assert "Only the owner may delete." in doc


def test_special_renderer_wins_and_a_broken_one_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    """A registered renderer serves ``tool://<name>``; a raising one degrades
    to the generic doc instead of an error result — the seam's whole contract
    is that the sessions pilot can pin byte parity without the reader ever
    losing the fallback."""
    tool = _tool("widget")
    monkeypatch.setitem(SPECIAL_RENDERERS, "widget", lambda _tool: "SPECIAL BYTES")
    resolver = make_tool_doc_resolver(lambda: [tool])
    assert resolver("tool://widget") == "SPECIAL BYTES"

    def _boom(_tool: AgentTool) -> str:
        raise RuntimeError("renderer exploded")

    monkeypatch.setitem(SPECIAL_RENDERERS, "widget", _boom)
    fallback = resolver("tool://widget")
    assert fallback == render_tool_doc(tool)


# ---------------------------------------------------------------------------
# Resolver contract (§3.4, §3.6)
# ---------------------------------------------------------------------------


def test_resolver_serves_a_hit_with_the_render_bytes() -> None:
    tool = _tool("bash", label="Shell", description="Run a shell command.")
    resolver = make_tool_doc_resolver(lambda: [tool])
    doc = resolver("tool://bash")
    assert doc == render_tool_doc(tool)
    # The name is URL-decoded, mirroring ``skills/api.py::_url_name``: a tool
    # whose name needs escaping must stay addressable.
    assert resolver("tool://ba%73h") == doc


def test_bare_tool_url_lists_visible_tools_in_sorted_order() -> None:
    resolver = make_tool_doc_resolver(
        lambda: [_tool("zeta"), _tool("alpha"), _tool("hidden-one", hidden=True)]
    )
    text = resolver("tool://")
    assert text == ("Tool URL missing a name: expected tool://<name>\nAvailable tools: alpha, zeta")
    assert "hidden-one" not in text


def test_unknown_name_names_the_available_set() -> None:
    resolver = make_tool_doc_resolver(lambda: [_tool("zeta"), _tool("alpha", hidden=True)])
    text = resolver("tool://bogus")
    assert text == "Unknown tool: bogus\nAvailable: zeta"
    assert "alpha" not in text


def test_a_direct_hit_on_a_hidden_tool_still_serves() -> None:
    """Hidden tools remain callable; a reader who knows the name is asking
    precisely because it is not listed."""
    hidden = _tool("hidden-one", hidden=True)
    resolver = make_tool_doc_resolver(lambda: [hidden])
    assert resolver("tool://hidden-one") == render_tool_doc(hidden)


def test_non_tool_urls_return_none_so_the_chain_is_preserved() -> None:
    resolver = make_tool_doc_resolver(lambda: [_tool("bash")])
    for url in ("skill://alpha", "guide://beta", "mcp://server/tool", "https://example.com"):
        assert resolver(url) is None, url


def test_resolver_never_raises_when_the_inventory_itself_fails() -> None:
    def broken() -> list[AgentTool]:
        raise RuntimeError("inventory down")

    resolver = make_tool_doc_resolver(broken)
    text = resolver("tool://bash")
    assert isinstance(text, str)
    assert "Tool reference unavailable" in text
    # The scheme check runs FIRST: a foreign URL never touches the inventory.
    assert resolver("skill://alpha") is None


@pytest.mark.parametrize(
    "parameters",
    [
        None,
        {},
        {"properties": None},
        {"properties": {}},
        {"properties": {"x": "not-a-schema"}},
        {"properties": {"x": {"type": "array"}}},
        {"properties": {"x": {"$ref": "#/$defs/Missing"}}},
        {"properties": {"x": {"anyOf": []}}},
        # A self-referential $defs graph must terminate (the depth cap bounds
        # the walk) rather than recurse forever.
        {
            "$defs": {"A": {"properties": {"y": {"$ref": "#/$defs/A"}}}},
            "properties": {"x": {"anyOf": [{"$ref": "#/$defs/A"}]}},
        },
    ],
)
def test_render_never_raises_on_malformed_schemas(parameters: Any) -> None:
    doc = render_tool_doc(_tool("widget", parameters=parameters))
    assert isinstance(doc, str)
    assert "# Tool: `widget`" in doc


# ---------------------------------------------------------------------------
# The chain: ``tool://`` in front, everything else untouched
# ---------------------------------------------------------------------------


def test_chain_serves_tool_urls_ahead_of_the_base_walker() -> None:
    calls: list[str] = []

    def base(url: str) -> str | None:
        calls.append(url)
        return {"skill://s": "SKILL", "guide://g": "GUIDE"}.get(url)

    tools = [_tool("bash")]
    chained = chain_tool_docs(base, lambda: tools)
    assert chained("tool://bash") == render_tool_doc(tools[0])
    assert calls == [], "tool:// must never reach the base walker"
    assert chained("skill://s") == "SKILL"
    assert chained("mcp://m/t") is None
    assert calls == ["skill://s", "mcp://m/t"]
    # The link is ID-BEARING (B1/Q-1): the host-field parity guard recognises
    # the wrapper and recovers the host resolver through it instead of failing
    # an identity check that a plain closure could not satisfy.
    assert is_tool_docs_link(chained)
    assert unwrap_tool_docs(chained) is base
    assert is_tool_docs_link(base) is False
    assert unwrap_tool_docs(base) is None


def test_chain_still_answers_tool_urls_with_no_base_configured() -> None:
    """A session constructed with no knowledge resolver still serves its own
    tool docs; every other scheme degrades to None exactly as before."""
    solo = chain_tool_docs(None, lambda: [_tool("bash")])
    assert solo("tool://bash") == render_tool_doc(_tool("bash"))
    assert solo("skill://s") is None
    # The seam reports the (absent) base honestly: a link with no host
    # resolver unwraps to None, so the parity guard still REJECTS it for a
    # host value — that is the drop class the guard must keep seeing.
    assert is_tool_docs_link(solo)
    assert unwrap_tool_docs(solo) is None


# ---------------------------------------------------------------------------
# Integration: the Session wiring a subagent inherits
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_session_wrapper_serves_read_tool_urls_over_live_inventory(tmp_path) -> None:
    """Exercise the real path: Session -> ToolContext -> read tool.

    The wrapper is installed in ``Session.__init__`` over a live-inventory
    lambda, and the turn's own ``ToolContext`` is what hands it to ``read`` —
    so this drives the same objects a real session does, not a test stub
    standing in for them. The refresh half pins the lambda (a snapshot would
    keep serving the construction-time list forever).
    """
    bash_tool = _tool("bash", label="Shell", description="Run a shell command.")
    session = make_session(
        tmp_path,
        ScriptedStream([[StreamEndEvent(stop_reason="stop")]]),
        tools=[bash_tool],
    )
    try:
        resolver = session._skill_resolver
        assert resolver is not None
        context = session._build_tool_context()
        assert context.resolve_internal_url is resolver
        read = {tool.name: tool for tool in create_tools(context)}["read"]

        result = await read.execute("call-1", {"path": "tool://bash"}, None, None, context)
        assert result.is_error is False
        assert _text_of(result) == render_tool_doc(bash_tool)
        assert result.details is not None
        assert result.details["url"] == "tool://bash"

        # ``refresh_tools`` rebinds ``self._tools``; the resolver must follow.
        session.refresh_tools([_tool("zsh", description="Other.")])
        zsh_doc = resolver("tool://zsh")
        assert zsh_doc is not None and "# Tool: `zsh`" in zsh_doc
        bash_doc = resolver("tool://bash")
        assert bash_doc is not None and bash_doc.startswith("Unknown tool: bash")

        # This session configured NO knowledge resolver: every other scheme
        # returns None, exactly as before the wrapper existed.
        assert resolver("skill://anything") is None
    finally:
        await session.dispose()


# ---------------------------------------------------------------------------
# The sessions pilot's byte parity (the #1862/#1863 seam)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("controls", [False, True])
@pytest.mark.asyncio
async def test_read_tool_url_sessions_serves_the_help_op_and_renderer_bytes(
    tmp_path, controls: bool
) -> None:
    """One surface, two entry points: ``read tool://sessions`` == the ``help`` op.

    The sessions pilot promises byte parity between its ``help`` payload and
    the audit lane's reader, and this drives the REAL path for both — Session
    -> ``_build_tool_context`` -> the actual ``read`` tool over
    ``tool://sessions``, and the sessions tool's own executor — against one
    renderer. The generic-render inequality is the falsifier: without the
    registration (the tool-side half of the seam) the read serves
    :func:`render_tool_doc`'s schema render instead, so (1) and (3) both go
    red — mutation-checked by reverting the registration locally.
    """
    session = make_session(tmp_path, ScriptedStream([[StreamEndEvent(stop_reason="stop")]]))
    try:
        if controls:
            session.set_session_control(
                available=lambda: True,
                loop_revision=lambda: 0,
                loop=lambda *_: {},
                notify=lambda: None,
            )
        context = session._build_tool_context()
        tools = {tool.name: tool for tool in create_tools(context)}
        sessions_tool = tools["sessions"]
        # Benchmark exactly the variant this actual session holds.
        measured = next(
            t for t in build_real_tools(".", child=not controls) if t.name == "sessions"
        )
        assert (
            measured.parameters["properties"]["op"] == sessions_tool.parameters["properties"]["op"]
        )
        # The resolver reads the session's LIVE inventory (the lambda chained
        # in ``Session.__init__``), so the tool must be in it to be served.
        session.refresh_tools([sessions_tool])

        result = await tools["read"].execute(
            "call-read", {"path": "tool://sessions"}, None, None, context
        )
        assert result.is_error is False
        text = _text_of(result)

        reference = builtin.render_sessions_reference(controls=controls)
        # (1) The read serves the held schema's registered renderer bytes.
        assert text == reference
        # (2) ...which are the ``help`` op's payload, exactly.
        help_result = await sessions_tool.execute("call-help", {"op": "help"}, None, None, context)
        assert help_result.is_error is False
        assert _text_of(help_result) == reference
        # (3) The registration is what makes it so: the generic render for the
        # same tool is DIFFERENT bytes, so an unregistered read cannot pass
        # (1). Determinism rides along — a second read is byte-equal.
        assert text != render_tool_doc(sessions_tool)
        again = await tools["read"].execute(
            "call-read-2", {"path": "tool://sessions"}, None, None, context
        )
        assert _text_of(again) == text
    finally:
        await session.dispose()


def test_sessions_special_renderer_is_registered_to_the_one_renderer() -> None:
    """The registration itself: keyed to ``sessions`` and pointing at the one
    renderer both entry points render with — a second renderer, or a copy,
    is the drift this pins shut."""
    assert SPECIAL_RENDERERS.get("sessions") is builtin.render_sessions_reference


#: Fresh-interpreter arms for the registration's import behaviour. Each boots
#: ``sys.executable`` (the interpreter the suite runs under) and asserts the
#: registration landed through imports a REAL startup performs — not because
#: pytest's collection order imported a side module first, and with no import
#: cycle that only some orders survive. ``tool_docs_first`` also pins WHO
#: registers: the leaf module must stay importable alone and register nothing
#: by itself.
_FRESH_IMPORT_ARMS: dict[str, str] = {
    "builtin_alone": (
        "import local_operator.tools.builtin as builtin\n"
        "from local_operator.tools.tool_docs import SPECIAL_RENDERERS\n"
        "assert SPECIAL_RENDERERS['sessions'] is builtin.render_sessions_reference\n"
    ),
    "tool_docs_first": (
        "import local_operator.tools.tool_docs as tool_docs\n"
        "assert 'sessions' not in tool_docs.SPECIAL_RENDERERS\n"
        "import local_operator.tools.builtin as builtin\n"
        "assert tool_docs.SPECIAL_RENDERERS['sessions'] is builtin.render_sessions_reference\n"
    ),
    "session_startup": (
        "import local_operator.session.session\n"
        "from local_operator.tools.tool_docs import SPECIAL_RENDERERS\n"
        "from local_operator.tools.builtin import render_sessions_reference\n"
        "assert SPECIAL_RENDERERS['sessions'] is render_sessions_reference\n"
    ),
}


@pytest.mark.parametrize("arm", sorted(_FRESH_IMPORT_ARMS))
def test_the_registration_is_live_for_normal_startup_import_orders(arm: str) -> None:
    proc = subprocess.run(
        [sys.executable, "-c", _FRESH_IMPORT_ARMS[arm]],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0, f"{arm}: rc={proc.returncode}\n{proc.stderr}"


def test_read_description_advertises_the_tool_scheme() -> None:
    """The cue lives in system.md; the read description carries only the bare
    scheme list — and ``tool://`` must be in it, or the model never learns the
    address from the tool it would read the doc with."""
    description = builtin.build_read_tool().description
    assert "tool://" in description


def test_a_fallback_resolved_tool_serves_its_doc_without_the_read_hook() -> None:
    """A deferred MCP tool's doc is served from ``fallback``, never published.

    The loop's invalid-argument hint names ``tool://<name>`` for any tool absent
    from the published array, including a deferred MCP tool the session
    dispatches through its fallback resolver. That read must render the schema
    (not ``Unknown tool``) and must NOT reach ``on_tool_read``, the hook that
    publishes deferred schemas — the array is the prompt-cache prefix.
    """
    held = _tool("read")
    outside = _tool(
        "mcp__x_y",
        description="y on x",
        parameters={"type": "object", "properties": {"q": {"type": "string"}}},
    )
    hooked: list[str] = []

    def hook(name: str) -> str | None:
        hooked.append(name)
        return "published"

    resolver = make_tool_doc_resolver(
        lambda: [held],
        on_tool_read=hook,
        fallback=lambda name: outside if name == outside.name else None,
    )

    doc = resolver("tool://mcp__x_y")
    assert doc is not None
    assert doc.startswith("# Tool: `mcp__x_y`")
    assert "`q`" in doc
    assert "does not add it to the list" in doc
    assert "published" not in doc
    assert hooked == []
    # A name neither holds is still the actionable miss, not a fallback crash.
    miss = resolver("tool://mcp__x_z")
    assert miss is not None and miss.startswith("Unknown tool: mcp__x_z")
    # An inventory hit still wins over the fallback and still runs the hook.
    assert resolver("tool://read") is not None
    assert hooked == ["read"]

    def boom(name: str) -> AgentTool | None:
        raise RuntimeError("resolver down")

    # A raising fallback is a miss: the resolver contract is "never raises".
    broken = make_tool_doc_resolver(lambda: [held], fallback=boom)
    assert (broken("tool://mcp__x_y") or "").startswith("Unknown tool: mcp__x_y")
