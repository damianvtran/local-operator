"""The open frame: the page every surface paints, in the unit it paints.

WHY THIS MODULE EXISTS. A conversation's open is one read performed by four
surfaces (desktop, terminal, relay web, native app) and each of them re-derives
the same three things from whatever rows happen to be loaded: which rows a
transcript SHOWS, where a turn begins and ends, and what a collapsed turn's bar
says. The wire unit is the journal ENTRY, so the answers arrive late and change
after paint — the operator's own case was a bar reading "30 actions" at open and
"Took 2h23m · 423 actions" thirteen pages later — and the payload carried bytes
no renderer paints (on this machine's 40 largest journals: 39.1% checkpoint
rows, 10.0% compaction summaries, 11.3% of assistant-row bytes in provider
replay material).

This module is the ONE derivation, shared by the desktop plane and available to
the relay's fold: a pure function of (rows, index facts, limits) with no HTTP
route, no bridge and no session object in it. ``strip_entry`` says what a
surface can paint; ``read_frame_page`` walks the journal backward and stops on
PAINTABLE rows rather than journal entries; ``publish_runs`` joins the run facts
the transcript index derived from the whole journal.

THE HONESTY RULES, which are the reason this is not just a size optimisation:

- a page that could not reach its oldest run's head says so (``head_cut``),
  rather than looking identical to a page that did;
- run facts are stated for SETTLED runs only. A live tail's counts would be
  corrected by the next row, and a corrected number is exactly the after-paint
  change this contract exists to remove;
- a run whose row body the index could not read is ``complete: false``: its
  counts are a lower bound and the client is told so. (Measured on this machine:
  0 of 65,755 tool rows across the twelve largest journals exceed the index's
  keep limit, so in practice this flag never fires — it exists so that a
  pathological row cannot be reported as an exact count.)
"""

from __future__ import annotations

import json
import logging
from bisect import bisect_right
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Final, Literal

from local_operator.harness.rows import (
    is_binding_notice_row,
    is_harness_chrome,
    is_harness_injection,
    is_internal_transcript_notice_row,
)
from local_operator.session.condensed_projection import is_video_receipt
from local_operator.session.row_clip import clip_row, wire_size
from local_operator.session.transcript_index import RunRecord, TranscriptIndex

if TYPE_CHECKING:
    from local_operator.session.index_read_model import FrameSelection, FrameSummary

logger = logging.getLogger(__name__)

#: The hard cap on the run-extension, in PAINTABLE rows. Chosen against the
#: measured shape of the operator's sessions: the reported case is a settled run
#: of about 600 rows, and a page that grew to hold it whole would carry roughly
#: 1.2-2 MB through main -> renderer IPC — a payload diet that pays for itself
#: is not one that triples the payload to save a round trip. 400 rows keeps the
#: extension useful for the ordinary tool-heavy run while the cap, not the run,
#: decides the worst case.
OPEN_FRAME_MAX_ROWS = 400
#: Paintable ROWS a snapshot's embedded open-frame page serves: the
#: conversation-switch mount window. The snapshot is the first frame a click
#: paints, so its page is cut to what that paint shows (~60-80 rows) with an
#: honest ``has_more``/``head_cut``; the client's existing ``/history`` backfill
#: pages the older rows in on scroll. Explicit ``/history`` pages keep their
#: caller-chosen ``limit`` (up to #:data:`OPEN_FRAME_MAX_ROWS`).
OPEN_FRAME_SNAPSHOT_MAX_ROWS = 80

#: The hard cap on the run-extension, in served bytes. The page is measured
#: AFTER the strip (that is what crosses the IPC hop), so this is the number a
#: renderer actually pays: 1.5 MiB is about the p90 of today's UNSTRIPPED page
#: on this machine's real journals, and a stripped page of the same row count is
#: an order of magnitude below it.
OPEN_FRAME_MAX_BYTES = 1_572_864

#: The core's budget for ONE open-frame read, measured from the moment the request
#: reaches the bridge. A DEADLINE, NOT A FIXED WAIT: the facts wait gets whatever
#: is left of it, and a read that has already spent the budget answers
#: ``runs_state: "building"`` rather than spending more of the client's time.
#:
#: 120 ms BECAUSE THE RENDERER STILL HAS TO PAINT. On this host the desktop's own
#: first contentful paint costs 88-133 ms AFTER the bytes arrive, against a
#: snapshot read of 3-27 ms warm, so a core that spends 200 ms waiting on an index
#: takes the whole 300 ms wall for itself and misses the target for every client.
#: The read is the part that must fit; the facts are worth only what is left.
#: Measured: a page read is about 20-50 ms warm, and a refresh with a usable cache
#: file costs 3/19/62 ms at 5.9/35/118 MB, so a re-open normally gets its facts
#: inside what remains. A genuinely COLD scan costs 28/169/559 ms at those sizes,
#: which fits for the fixtures and not for the largest journals — those answer
#: ``building``, the refresh is already running, and the next frame carries the
#: facts while the client falls back to exactly today's behaviour.
OPEN_FRAME_SNAPSHOT_BUDGET_S = 0.12

#: How many rows the head hunt may ADD to the page beyond ``limit``.
#:
#: A ROW BUDGET, NOT A PAGE COUNT, and the first draft's page count was measured
#: wrong on this machine's own fixtures: with "one more page" the walk reached a
#: run's opening user row for almost nothing (runs of about five rows need a few
#: rows of slack, not a hundred) while every OTHER page paid 1.6-2.9x today's
#: bytes and still reported ``head_cut``. Stated in rows, the ordinary shape
#: reaches its head and the payload grows by the few rows it took; the cap is
#: what keeps a pathologically long run from pulling the whole journal.
OPEN_FRAME_MAX_EXTRA_ROWS = 100

#: A hard ceiling on the walk, whatever the budget: the page cannot cost more
#: reads than this for ONE frame. It cannot bind while the caps hold — the row
#: and byte caps below stop the walk far sooner — and it exists so no combination
#: of a large ``limit`` and a long run can turn one open into an unbounded walk.
OPEN_FRAME_MAX_RAW_PAGES = 6

#: ``provider_payload`` keys that no surface paints, and the byte share each one
#: holds on the real tail pages. The desktop reducer reads ``details``,
#: ``duration_s``, ``useless`` and ``harness_injected`` from this envelope and
#: nothing else; the three dropped keys have no reader in any of the three
#: client repositories (checked by grep, and named in the PR).
_DROPPED_PROVIDER_KEYS = ("native_replay", "system_fingerprint", "id")

#: Rows no surface paints, in the desktop reducer's own terms.
#:
#: HOW THIS LIST WAS BUILT, because it is a READER survey and not a byte-share
#: one. The reducer projects a durable row in ONE function
#: (``transcript-reducer.ts::durableRecord``), and that function ends every
#: non-message row it does not recognise: only ``completion_attention`` survives
#: among ``type: "custom"`` rows (``if (entry.type !== "message") return null``).
#: So a ``type: "custom"`` row whose type is not ``completion_attention`` cannot
#: paint, whatever it holds — and these are the ones that exist in real journals:
#: the frontend checkpoint (39.1% of the tail bytes on this machine's 40 largest
#: journals, in rows of about 349 KB), the spend receipts, ``session_state``,
#: ``system_prefix`` (3.2%) and ``selected_model``, and ``attention_started``.
#:
#: ``system_prefix`` IS ON THIS LIST DESPITE A COMMENT THAT SAYS OTHERWISE. A
#: module comment in ``transcript-rows.ts`` claims the prefix rows "paint" — the
#: audit's own strip list repeated it — but the gate above refuses them, and the
#: claim is about a shape this build does not write (a message-row custom). The
#: reducer is the authority; the check that caught it is the reason the
#: enumeration is done from each client's code rather than from a byte table.
#:
#: MESSAGE-row customs are a different shape with different rules (``kind:
#: "custom"``): receipts, job results and todo snapshots are PAINTED, and
#: the reducer's ``SILENT_CUSTOM_TYPES`` names the ones that are not. Both spellings are here
#: because both appear in real journals for the same logical row.
#: ``type: "custom"`` rows are handled by the allow-list (``_KEPT_CUSTOM_TYPE``);
#: the message-row customs the reducer's ``SILENT_CUSTOM_TYPES`` names are the
#: only custom types it can paint on the other envelope, and they are read from
#: that set rather than re-listed here.

#: ``type: "custom"`` rows that PAINT, as an ALLOW-LIST.
#:
#: The desktop projects a durable row in ONE function
#: (``transcript-reducer.ts::durableRecord``), and that function ends every
#: non-message row it does not recognise: among ``type: "custom"`` rows only
#: ``completion_attention`` survives (the notice branch at ``:2543``, ahead of the
#: ``if (entry.type !== "message") return null`` gate at ``:2592``). The constant
#: below IS that gate, stated the way the gate works rather than as a list of
#: types someone remembered to drop.
#:
#: A DENY-LIST WAS THE WRONG SHAPE HERE, and this module shipped one first. It
#: missed ``wake_schedules`` (plural — the reducer's silent set has the
#: singular), ``monitor_schedules``, ``subagent_roster``, ``todo_snapshot``
#: (written by ``append_custom`` at ``session.py:20564``, so ``type: "custom"``
#: and therefore unpaintable, contrary to what this module claimed),
#: ``active_model_route``, ``conversation_name``, ``aida_*``,
#: ``stt_transcript_v1`` and ``mesh_credential_binding.v1`` — every one of them
#: served AND counted toward ``limit`` while nothing could paint them.
#:
#: A NEW type is therefore DROPPED until it is named here, which is the fail-safe
#: direction for this contract: a row a client cannot paint must not spend the
#: client's row budget, and adding a painted type is a one-line change with a
#: test. Unknown TOP-LEVEL entry types are still served verbatim — the gate is
#: about the ``custom`` envelope, and a type this build has never seen is not
#: this module's to judge.
_KEPT_CUSTOM_TYPE = "completion_attention"

#: A compaction's one-line preview cap. The marker's summary is a full model
#: output (about 700 KB on this machine) and the desktop renders a constant line
#: for the row; the preview exists for a surface that wants a caption.
_COMPACTION_PREVIEW_CHARS = 200

#: Message-row custom types that paint as invocation trigger receipts.
_INVOCATION_RECEIPT_CUSTOM_TYPES: Final[frozenset[str]] = frozenset(
    {
        "wake_prompt",
        "peer_message",
        "hub_message",
        "job_result",
        "monitor_prompt",
        "team_bridge_message",
    }
)


def attention_started_info(entry: Mapping[str, Any]) -> tuple[str, int] | None:
    """Return ``(opener, input_count)`` iff ``entry`` is an ``attention_started`` row.

    Used by every desktop history reader (open-frame, bare history, condensed
    reader, history spans) so execution-invocation boundaries derive from ONE
    rule over the already-persisted journal marker.
    """
    if str(entry.get("type") or "") != "custom":
        return None
    payload = entry.get("payload")
    if (
        not (type(payload) is dict or isinstance(payload, Mapping))
        or payload.get("custom_type") != "attention_started"
    ):
        return None
    details = payload.get("details")
    if not (type(details) is dict or isinstance(details, Mapping)):
        return ("", 1)
    opener = str(details.get("opener") or "")
    raw_count = details.get("input_count")
    count = (
        raw_count
        if isinstance(raw_count, int) and not isinstance(raw_count, bool) and raw_count >= 1
        else 1
    )
    return (opener, count)


def is_job_result_wire_row(entry: Mapping[str, Any]) -> bool:
    """Whether a desktop wire row is a ``job_result`` custom message."""
    if str(entry.get("type") or "") != "message":
        return False
    payload = entry.get("payload")
    return (
        (type(payload) is dict or isinstance(payload, Mapping))
        and str(payload.get("kind") or "") == "custom"
        and str(payload.get("custom_type") or "") == "job_result"
    )


def _assistant_has_visible_text(payload: Mapping[str, Any]) -> bool:
    """Whether a durable assistant payload paints visible prose (not tool-call-only shell)."""
    content = payload.get("content")
    if isinstance(content, str):
        return bool(content.strip())
    if isinstance(content, list):
        for block in content:
            if type(block) is dict or isinstance(block, Mapping):
                btype = block.get("type")
                if btype in (None, "text"):
                    text = block.get("text")
                    if isinstance(text, str) and text.strip():
                        return True
    return False


def invocation_boundary_action(entry: Mapping[str, Any]) -> Literal["stamp", "clear", "skip"]:
    """How a paintable desktop wire row interacts with a pending ``attention_started``.

    Mirrors Desktop ``transcript-reducer.ts::isInvocationStartCandidate`` plus
    user-turn clear:
    - ``"stamp"``: attach sparse ``"invocation_start": True`` and disarm pending.
    - ``"clear"``: disarm pending without stamping (ordinary user prompt / operator
      instruction already opens a new TurnRun or splits quiet groups).
    - ``"skip"``: leave pending armed for the next paintable row (empty tool-call-only
      assistant shells dropped by Desktop ``buildRows``, hidden wakes, silent customs,
      and bookkeeping/compaction rows never consume the invocation boundary).
    """
    if str(entry.get("type") or "") != "message":
        return "skip"
    payload = entry.get("payload")
    if not (type(payload) is dict or isinstance(payload, Mapping)):
        return "skip"
    if str(payload.get("kind") or "") == "custom":
        ctype = str(payload.get("custom_type") or "")
        if ctype not in _INVOCATION_RECEIPT_CUSTOM_TYPES:
            return "skip"
        details = payload.get("details")
        details_map = details if (type(details) is dict or isinstance(details, Mapping)) else {}
        if ctype == "wake_prompt":
            if details_map.get("hidden") is True or details_map.get("wake_catchup"):
                return "skip"
            return "stamp" if str(details_map.get("text") or "").strip() else "skip"
        if ctype == "hub_message":
            if str(details_map.get("actor") or "").strip() == "operator":
                return "clear"
            body = str(details_map.get("body") or details_map.get("text") or "").strip()
            return "stamp" if body else "skip"
        if ctype == "peer_message":
            return "stamp"
        if ctype == "job_result" and (
            details_map.get("material") == "music"
            or details_map.get("tracks")
            or is_video_receipt(details_map)
        ):
            return "stamp"
        raw_t = (
            details_map.get("text")
            if details_map.get("text") is not None
            else details_map.get("detail")
        )
        return "stamp" if (raw_t is not None and str(raw_t).strip()) else "skip"

    role = str(payload.get("role") or "")
    if role == "user":
        from local_operator.harness.hub_receipts import hub_receipt_marker

        hub = hub_receipt_marker(payload)
        if hub is not None:
            return "clear" if str(hub.get("actor") or "").strip() == "operator" else "stamp"
        if is_harness_injection(payload) or _is_chrome_text(payload):
            return "skip"
        return "clear"
    if role == "tool":
        provider = payload.get("provider_payload")
        details = (
            provider.get("details")
            if (type(provider) is dict or isinstance(provider, Mapping))
            else None
        )
        if type(details) is dict or isinstance(details, Mapping):
            gate = details.get("ask_gate")
            if (type(gate) is dict or isinstance(gate, Mapping)) and gate.get("hidden"):
                return "skip"
        return "stamp"
    if role == "assistant":
        return (
            "stamp"
            if (_assistant_has_visible_text(payload) or bool(payload.get("inline_ui")))
            else "skip"
        )
    return "skip"


def _is_bookkeeping_custom_row(entry: Mapping[str, Any]) -> bool:
    """Whether an unstripped wire row is a silent bookkeeping ``type=="custom"`` row."""
    if str(entry.get("type") or "") != "custom":
        return False
    payload = entry.get("payload")
    if not (type(payload) is dict or isinstance(payload, Mapping)):
        return True
    ctype = str(payload.get("custom_type") or "")
    return ctype not in (_KEPT_CUSTOM_TYPE, "supplement_v1", _DIFF_BINDING_TYPE)


def find_preceding_job_result_match(
    emitted: Sequence[Mapping[str, Any]],
    *,
    max_back: int = 1,
) -> tuple[int | None, int, bool]:
    """Match contiguous preceding ``job_result`` rows bounded by ``max_back``.

    Returns ``(earliest_idx, matched_count, reached_start)`` where
    ``reached_start`` is ``True`` iff the backward walk reached the beginning of
    ``emitted`` without hitting any non-bookkeeping non-``job_result`` row —
    allowing incremental splicers to detect when a batched ``job_result``
    (``input_count > matched_count``) straddles into an earlier cached page.
    """
    limit = max(1, max_back)
    idx = len(emitted) - 1
    found: int | None = None
    steps = 0
    while idx >= 0 and steps < limit:
        row = emitted[idx]
        if _is_bookkeeping_custom_row(row):
            idx -= 1
            continue
        if not is_job_result_wire_row(row) or row.get("invocation_start") is True:
            return found, steps, False
        found = idx
        idx -= 1
        steps += 1
    while idx >= 0 and _is_bookkeeping_custom_row(emitted[idx]):
        idx -= 1
    return found, steps, idx < 0


def find_preceding_job_result_index(
    emitted: Sequence[Mapping[str, Any]],
    *,
    max_back: int = 1,
) -> int | None:
    """Return the earliest contiguous preceding ``job_result`` row index (bounded by ``max_back``).

    ``session.py`` writes ``attention_started(opener="job_result")`` immediately
    AFTER the already-durable ``job_result`` entry(ies). Stamping that preceding
    ``job_result`` keeps it attached to its own invocation's tools instead of
    stranding it inside the prior invocation's collapsed bar.
    """
    found, _matched, _reached_start = find_preceding_job_result_match(emitted, max_back=max_back)
    return found


def stamp_invocation_starts(entries: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Return shallow-copied desktop wire rows with sparse ``invocation_start: True`` stamps.

    Tracks ``attention_started`` markers in chronological order (including the
    ``opener == "job_result"`` preceding-entry rule) without mutating caller dicts.
    """
    out: list[dict[str, Any]] = []
    pending = False
    for raw in entries:
        att = attention_started_info(raw)
        if att is not None:
            opener, input_count = att
            if opener == "job_result":
                target = find_preceding_job_result_index(out, max_back=input_count)
                if target is not None:
                    out[target] = {**out[target], "invocation_start": True}
                    pending = False
                    out.append(dict(raw))
                    continue
            pending = True
            out.append(dict(raw))
            continue
        row = dict(raw)
        if pending:
            action = invocation_boundary_action(row)
            if action == "stamp":
                row["invocation_start"] = True
                pending = False
            elif action == "clear":
                pending = False
        out.append(row)
    return out


@dataclass(frozen=True)
class FrameResult:
    """One open frame's page, and what the backend had to do to produce it."""

    entries: list[dict[str, Any]]
    has_more: bool
    cursor_missing: bool
    has_newer: bool | None
    #: Per-run facts for the runs intersecting the page (see ``publish_runs``).
    runs: list[dict[str, Any]]
    #: ``ready`` / ``building`` / ``unavailable`` / ``unsupported``.
    runs_state: str
    #: True when the run extension was refused by a cap: the page's oldest run
    #: has no opening user row on it, and ``runs`` is where its true size lives.
    head_cut: bool
    #: True when a cap ended the page at its OLDEST end: rows that were read
    #: (and are still on disk) are not in ``entries``. The caller MUST fold this
    #: into ``has_more`` — otherwise a reader is told the conversation begins
    #: where the cap cut and never pages back to rows it was not given.
    #: Either end (see ``capped_older``/``capped_newer`` for which). The anchored
    #: arm uses it as ``head_cut``; ``has_more`` folds ``capped_older`` alone, so a
    #: cut on the newer side cannot inflate it (review round 3, F15).
    capped: bool = False
    #: WHICH SIDE THE CAP CUT (review round 2, F10). An anchored window grows
    #: outward from its anchor, so a cap can refuse rows on either side — and the
    #: newer side is the one a client cannot infer from ``has_newer`` alone: the
    #: reader's own ``has_newer`` describes what the request window held BEFORE the
    #: caps ran, so folding the cut into the flag is the only way the field stays
    #: honest about rows that exist beyond the page.
    capped_newer: bool = False
    #: The OLDER side, the mirror of ``capped_newer`` — the anchored window can be
    #: refused rows on either end, and ``has_more`` must fold only this one (F15).
    capped_older: bool = False
    #: Diagnostics for the evidence table and for tests: how many journal rows
    #: were decoded to produce this page, and how many were dropped by the strip.
    raw_rows: int = 0
    dropped_rows: int = 0


#: The stripped supplement payload's wire budget, in bytes. A row over it is refused
#: unless its SOUNDS are what put it over -- see :func:`_fit_sounds_to_payload`.
MAX_SUPPLEMENT_PAYLOAD: Final = 32768


def _payload_size(details: Mapping[str, Any]) -> int:
    return len(json.dumps(details, separators=(",", ":")))


def _fit_sounds_to_payload(clean: dict[str, Any]) -> dict[str, Any] | None:
    """The payload under the wire budget, trimming SOUNDS rather than the row.

    THE RULE: a row carrying sounds is never dropped for being over budget. At
    ``SOUNDS_MAX`` a row whose titles are near the producer's cap is already over
    :data:`MAX_SUPPLEMENT_PAYLOAD` on its own (measured: 200 sounds at 64-character
    names plus four file rows is 33 KB), and returning ``None`` there would delete
    exactly the artifacts this field exists to show -- no block, no disclosure,
    nothing on the stripped attach/history frame. Instead the TAIL is trimmed (the
    row is in generation order, so the earliest sounds survive) and the removed count
    is ADDED to ``sounds_more``, which is the surface's disclosure. A row still over
    budget with its sounds gone is refused as before: that excess is not the sound
    array's, and the old rule still applies to it.
    """
    if _payload_size(clean) <= MAX_SUPPLEMENT_PAYLOAD:
        return clean
    sounds = clean.get("sounds")
    if not isinstance(sounds, list) or not sounds:
        return None
    held = clean.get("sounds_more")
    folded = held if isinstance(held, int) and not isinstance(held, bool) else 0
    while sounds and _payload_size(clean) > MAX_SUPPLEMENT_PAYLOAD:
        sounds.pop()  # the tail: generation order keeps the earliest sounds
        folded += 1
        clean["sounds"] = sounds
        clean["sounds_more"] = folded
    if _payload_size(clean) > MAX_SUPPLEMENT_PAYLOAD:
        return None
    return clean


def _supplement_payload(payload: Mapping[str, Any]) -> dict[str, Any] | None:
    """Paint only bounded contract metadata, never component markup or arbitrary custom data."""
    import math

    from local_operator.redaction_shapes import scrub_shapes
    from local_operator.supplements.contract import (
        SOUNDS_MAX,
        WITHHELD_MAX,
        SupplementComponent,
        SupplementDetails,
        SupplementFile,
        SupplementImage,
        SupplementSound,
        SupplementWithheld,
    )

    details = payload.get("details")
    if not isinstance(details, Mapping) or not isinstance(details.get("anchor"), str):
        return None
    if not details["anchor"] or len(details["anchor"]) > 128:
        return None

    def scalar(value: Any) -> Any:
        if isinstance(value, str):
            return scrub_shapes(value[:2048])
        if value is None or isinstance(value, bool):
            return value
        if isinstance(value, int):
            return value if -(1 << 63) <= value < (1 << 63) else None
        if isinstance(value, float) and math.isfinite(value):
            return value
        return None

    clean: dict[str, Any] = {}
    arrays = {
        "files": (SupplementFile, 16),
        "components": (SupplementComponent, 3),
        "images": (SupplementImage, 3),
        # The row writer's own bound, reused rather than re-chosen: a strip that cut
        # lower would take sounds off a page the durable row already carries in full,
        # which is exactly the "the collage shows three" defect one layer down.
        "sounds": (SupplementSound, SOUNDS_MAX),
        # A list of {name, reason}: through ``scalar()`` it became ``None`` and the
        # cold-opened desktop lost the "N files not shown" line (UI review R2).
        "withheld": (SupplementWithheld, WITHHELD_MAX),
    }
    for key in SupplementDetails.__annotations__:
        value = details.get(key)
        if key not in details or key in {"instruction", "decision"}:
            continue  # Unpainted errand prompt/analytics never need cross renderer IPC.
        if key in arrays:
            schema, cap = arrays[key]
            clean[key] = [
                {field: scalar(item[field]) for field in schema.__annotations__ if field in item}
                for item in (value[:cap] if isinstance(value, list) else [])
                if isinstance(item, Mapping)
            ]
        elif key in {"more", "detail", "attempts"}:
            cap = {"more": 20, "detail": 16, "attempts": 4}[key]
            clean[key] = [
                scalar(item)
                for item in (value[:cap] if isinstance(value, list) else [])
                if isinstance(item, str)
            ]
        else:
            clean[key] = scalar(value)
    fitted = _fit_sounds_to_payload(clean)
    if fitted is None:
        return None
    return {"custom_type": "supplement_v1", "details": fitted}


#: The host-written nested write/edit binding (``diff_archive``'s
#: ``NESTED_DIFF_BINDING_TYPE``; literal here so this module stays import-light,
#: pinned equal by a test). Painted ONLY for a viewer that declared
#: ``diff_bindings`` -- an older client cannot paint it, so by default it stays
#: outside the allow-list and spends no row budget (QA F5 on #3762).
_DIFF_BINDING_TYPE = "tool_call_diff_binding_v1"
_DIFF_FULL_FIELDS = ("v", "state", "rows", "digest")


def _diff_binding_payload(payload: Mapping[str, Any], session_id: str) -> dict[str, Any] | None:
    """A binding rebuilt from its validated, whitelisted fields, or ``None``.

    The authority is :func:`diff_archive._binding_details` bound to the VIEWED
    session (never the row's own claim): exact ids, ``v``, ``outer:`` prefix
    consistency. The row is then REBUILT, not copied, so host extras, content,
    paths or any other field never reach the wire. ``diff_full`` keeps only the
    canonical descriptor fields with their exact scalar types; anything else
    drops the whole row (fail closed).
    """
    from local_operator.tools.diff_archive import _binding_details

    details = payload.get("details")
    if not isinstance(details, Mapping) or not isinstance(details.get("call_id"), str):
        return None
    call_id = details["call_id"]
    match = _binding_details(dict(payload), call_id, session_id)
    if match is None or match[0] not in ("write", "edit"):
        return None
    descriptor = match[1]["diff_full"]
    if set(descriptor) - set(_DIFF_FULL_FIELDS):
        return None
    version, state = descriptor.get("v"), descriptor.get("state")
    rows, digest = descriptor.get("rows"), descriptor.get("digest")
    if type(version) is not int or not isinstance(state, str) or not state:
        return None
    if "rows" in descriptor and type(rows) is not int:
        return None
    if "digest" in descriptor and not isinstance(digest, str):
        return None
    kept = {key: descriptor[key] for key in _DIFF_FULL_FIELDS if key in descriptor}
    return {
        "custom_type": _DIFF_BINDING_TYPE,
        "details": {
            "v": details["v"],
            "session_id": session_id,
            "outer_call_id": details["outer_call_id"],
            "call_id": call_id,
            "tool": match[0],
            "diff_full": kept,
        },
    }


def strip_entry(
    entry: Mapping[str, Any],
    *,
    supplements: bool = False,
    diff_bindings: str | None = None,
    _already_visible: bool = False,
) -> dict[str, Any] | None:
    """One wire row reduced to what a surface paints, or ``None`` to drop it.

    The input is the desktop envelope (``{id, ts, ts_source, type, payload}``)
    and the output keeps that shape — a stripped row is the same kind of thing as
    an unstripped one, so a client's row reader is unchanged. Only FIELDS are
    removed, never renamed: every key the three clients read survives (the table
    in the PR names each read and the file it was found in).
    """
    if not _already_visible and (
        is_binding_notice_row(entry) or is_internal_transcript_notice_row(entry)
    ):
        # Apply the same display-only rule on direct open-frame reads as on
        # ordinary desktop/peer history. Never rewrite the stored transcript.
        return None
    etype = str(entry.get("type") or "")
    raw_payload = entry.get("payload")
    raw_map: Mapping[str, Any] | None = (
        raw_payload
        if (
            raw_payload is not None
            and (type(raw_payload) is dict or isinstance(raw_payload, Mapping))
        )
        else None
    )
    if etype == "custom":
        # Defer copying ``payload`` until after the allow-list check so silent
        # custom rows (``file_provenance_native_*``, ``session_spend*``, etc.)
        # are dropped with zero dict copy.
        if raw_map is None:
            return None
        custom_type = raw_map.get("custom_type")
        if custom_type == "supplement_v1" and supplements is True:
            kept = _supplement_payload(raw_map)
            envelope = {
                key: entry[key] for key in ("id", "ts", "ts_source", "type") if key in entry
            }
            return {**envelope, "payload": kept} if kept is not None else None
        if diff_bindings is not None and custom_type == _DIFF_BINDING_TYPE:
            kept = _diff_binding_payload(raw_map, diff_bindings)
            envelope = {
                key: entry[key] for key in ("id", "ts", "ts_source", "type") if key in entry
            }
            return {**envelope, "payload": kept} if kept is not None else None
        # THE ALLOW-LIST (see ``_KEPT_CUSTOM_TYPE``): one type paints, and every
        # other custom envelope is a row no surface can draw — so it may not be
        # served and may not spend the client's row budget either.
        if str(custom_type or "") != _KEPT_CUSTOM_TYPE:
            return None
        return {**entry, "payload": dict(raw_map)}
    if etype == "compaction":
        # The reducer pairs a live pass with this row by ``tokens_before`` (its
        # fingerprint: ``append_compaction`` writes no after-figure), renders a
        # constant line for it, and reads nothing else. The summary, the kept
        # window and the preserved user turns are replay material for the model,
        # not for a reader.
        preview = raw_map.get("summary") if raw_map is not None else None
        tokens_before = raw_map.get("tokens_before") if raw_map is not None else None
        stripped: dict[str, Any] = {}
        if isinstance(tokens_before, (int, float)) and not isinstance(tokens_before, bool):
            stripped["tokens_before"] = tokens_before
        if isinstance(preview, str) and preview:
            stripped["preview_text"] = " ".join(preview.split())[:_COMPACTION_PREVIEW_CHARS]
        return {**entry, "payload": stripped}
    if etype != "message":
        # Every other entry type (a `prune` marker, an unknown future type) is
        # served verbatim: an unknown row is not this module's to judge, and a
        # client already ignores what it does not recognise.
        return {**entry, "payload": dict(raw_map) if raw_map is not None else {}}
    if raw_map is not None and str(raw_map.get("role") or "") == "user":
        # A HARNESS-CHROME USER ROW IS NOT A USER ROW: the desktop drops it at
        # ``isHarnessInjected`` and the chrome recognisers, and the index skips it
        # entirely. A page that began at one would have its oldest run head-cut on
        # screen while ``head_cut`` said otherwise, and it would take a slot from
        # the ``limit`` the client asked for. The predicates are the harness's own
        # (``harness.rows``), reused rather than restated, so the callers of
        # "is this row chrome?" cannot drift apart.
        if is_harness_injection(raw_map) or _is_chrome_text(raw_map):
            return None
    payload: dict[str, Any] = dict(raw_map) if raw_map is not None else {}
    provider = payload.get("provider_payload")
    if provider is not None and (type(provider) is dict or isinstance(provider, Mapping)):
        trimmed = {k: v for k, v in provider.items() if k not in _DROPPED_PROVIDER_KEYS}
        if trimmed:
            payload["provider_payload"] = trimmed
        else:
            # A row whose envelope held ONLY replay material carries no envelope
            # at all: ``{}`` is not a value any client reads, and leaving it would
            # make "the producer sent nothing" and "the producer sent only
            # material no surface paints" indistinguishable on the wire.
            payload.pop("provider_payload", None)
    # ``usage`` is the provider's accounting envelope: no surface reads it from
    # a history row (the spend panel reads the projection's own usage and the
    # `session_spend.v1` rows the daemon keeps), and it is 1.1% of real tail
    # bytes.
    payload.pop("usage", None)
    return {**entry, "payload": payload}


_DEFAULT_STRIP_ENTRY = strip_entry


class StripMemo:
    """One request's :func:`strip_entry` results, keyed by the row object itself.

    WHY THIS EXISTS (conversation-first-paint, openframe-cpu, 2026-10-31). One
    open strips the SAME rows again and again: every head-hunt attempt calls
    :func:`align_page` and :func:`paintable` over the whole of ``collected``
    (twice for ``paintable``), and the final cut runs :func:`align_page` then
    :func:`build_frame`, which strips each row twice more. On a cProfile of 210
    warm ``limit=100`` opens over 42 real journals that was ~1,310
    ``strip_entry`` calls per open for 150-250 rows, and 40% of the open-frame
    build's CPU. The strip is a pure function of (row, ``supplements``), so the
    repeats are pure waste.

    THE CONSTRAINTS that make memoising it safe, and that a change here must keep:

    - SCOPED TO ONE REQUEST. The memo dies with the request, so a later
      journal state can never be answered from it.
    - WHAT IS PER-REQUEST AND WHAT IS SHARED. On the desktop frame
      (``DesktopSessionBridge._wire_rows(copy=False)``) only the OUTER row dict
      is built per request: its ``payload`` IS the page cache's object, and
      :func:`strip_entry` takes a one-level ``dict(payload)``, so every NESTED
      value of a raw row or of a stripped result — content blocks,
      ``details``, tool arguments, ``provider_payload`` members — is shared
      with ``page_cache``. (The relay twin's rows are a fresh ``json.loads``
      and share nothing.) THE CONSTRAINT: neither the rows passed in nor the
      dicts this memo returns may be modified in place anywhere between
      ``_wire_rows`` and ``DesktopSessionBridge._frame_answer``, which
      deep-copies the served rows and is the first point a mutation is safe.
      An in-place edit before that writes into the cache and is served to the
      next open of the conversation. Guarded by
      ``test_an_open_frame_leaves_the_page_cache_untouched``.
    - KEYED BY IDENTITY, HOLDING THE ROW. ``id()`` alone could be reused by a
      new object once the old one is freed, so each entry keeps its row alive
      and a hit also checks ``is``; an equal-but-distinct row is stripped anew.
    - THE SAME ``supplements`` FOR EVERY CALL. It is fixed at construction,
      because the strip's answer depends on it and a memo shared across two
      values would serve one value's answer for the other.
    - A HIT RETURNS THE SAME DICT a miss returned. Every caller in this module
      only reads a stripped row (counts, sizes, the user-row test) or serves it
      as is, which is why sharing it cannot change a byte of the page; a caller
      that MUTATES a stripped row must not take a memo (and, per the rule above,
      must not mutate it at all before ``_frame_answer``).
    """

    __slots__ = (
        "supplements",
        "diff_bindings",
        "_seen",
        "_wire_sizes",
        "_entry_sizes",
        "_id_wire_sizes",
        "_wire_entries",
    )

    def __init__(self, *, supplements: bool = False, diff_bindings: str | None = None) -> None:
        self.supplements = supplements
        # The viewed session id when the viewer declared ``diff_bindings``;
        # fixed per memo for the same reason as ``supplements``.
        self.diff_bindings = diff_bindings
        self._seen: dict[int, tuple[Mapping[str, Any], dict[str, Any] | None]] = {}
        # Memoized UTF-8 wire sizes keyed by stripped row ``id(entry)`` (with
        # identity guard), eliminating repeated ``json.dumps`` serialization
        # between ``served_bytes`` and ``build_frame`` on the same request.
        self._wire_sizes: dict[int, tuple[Mapping[str, Any], int]] = {}
        # Envelope-guarded cache of full entry wire sizes across
        # ``_strip_and_clip_entries`` -> ``_process_batch`` -> ``_bound_condensed_page``.
        self._entry_sizes: dict[
            int,
            tuple[Mapping[str, Any], int, Any, Any, Any, Any, Any, Any, Any, Any, int],
        ] = {}
        # Memoized wire lengths for entry/segment id strings within one request.
        self._id_wire_sizes: dict[str, int] = {}
        # Request-scoped ``TranscriptEntry`` -> read-only desktop wire dict
        # cache so reusing a pread entry between ``_settled_run_tail_cost`` and
        # Step 3 hits ``_seen`` without re-stripping.
        self._wire_entries: dict[int, tuple[Any, dict[str, Any]]] = {}

    def __call__(
        self, row: Mapping[str, Any], *, already_visible: bool = False
    ) -> dict[str, Any] | None:
        hit = self._seen.get(id(row))
        if hit is not None and hit[0] is row:
            return hit[1]
        if already_visible and strip_entry is _DEFAULT_STRIP_ENTRY:
            stripped = _DEFAULT_STRIP_ENTRY(
                row,
                supplements=self.supplements,
                diff_bindings=self.diff_bindings,
                _already_visible=True,
            )
        else:
            stripped = strip_entry(
                row,
                supplements=self.supplements,
                diff_bindings=self.diff_bindings,
            )
        self._seen[id(row)] = (row, stripped)
        return stripped

    def wire_size(self, entry: Mapping[str, Any]) -> int:
        """Memoized :func:`row_clip.wire_size` for an unmutated stripped row."""
        hit = self._wire_sizes.get(id(entry))
        if hit is not None and hit[0] is entry:
            return hit[1]
        size = wire_size(entry)
        self._wire_sizes[id(entry)] = (entry, size)
        return size

    def id_wire_size(self, item_id: str) -> int:
        """Memoized :func:`row_clip.wire_size` for entry/segment ids on this request."""
        hit = self._id_wire_sizes.get(item_id)
        if hit is not None:
            return hit
        size = wire_size(item_id)
        self._id_wire_sizes[item_id] = size
        return size


def _stripper(
    supplements: bool, memo: StripMemo | None, diff_bindings: str | None = None
) -> Callable[[Mapping[str, Any]], dict[str, Any] | None]:
    """The strip a pure helper uses: the request's memo, or the plain function.

    A memo built for the other ``supplements`` value is a caller bug that would
    serve the wrong rows, so it is refused rather than silently used.
    """
    if memo is None:
        return lambda row: strip_entry(row, supplements=supplements, diff_bindings=diff_bindings)
    if memo.supplements is not supplements:
        raise ValueError("StripMemo built for a different supplements value")
    if memo.diff_bindings != diff_bindings:
        raise ValueError("StripMemo built for a different diff_bindings view")
    return memo


def paintable(
    rows: Iterable[Mapping[str, Any]],
    *,
    supplements: bool = False,
    memo: StripMemo | None = None,
    diff_bindings: str | None = None,
) -> list[dict[str, Any]]:
    """The rows of ``rows`` a transcript paints, in order, stripped.

    The ONE definition of a paintable row on this plane, so the count a page is
    cut by and the rows the page serves cannot disagree: a row is paintable when
    it survives :func:`strip_entry`. The server-side visibility rule
    (``harness.rows.visible_transcript_rows``) has already been applied by the
    caller, which is why this is a pure filter over the strip and not a second
    predicate beside it.
    """
    strip = _stripper(supplements, memo, diff_bindings)
    out: list[dict[str, Any]] = []
    for row in rows:
        stripped = strip(row)
        if stripped is not None:
            out.append(stripped)
    return out


def tail_head_reachable(
    index: TranscriptIndex | FrameSummary,
    *,
    limit: int,
    extra_rows: int = OPEN_FRAME_MAX_EXTRA_ROWS,
) -> bool:
    """Whether the TAIL run's opening user row can be reached by the head hunt.

    THE CHEAPEST GUARD IN THE FRAME, and the one that keeps a long run from
    taxing every page. Without it the walk is blind and pays its whole budget
    discovering that a run of 600 rows has no head within reach — measured on the
    S3 fixture as 231 paintable rows and 264 KB against today's 100 rows and
    110 KB, for a ``head_cut: true`` answer either way. With it, the index (which
    already counts every row) answers the question in one subtraction BEFORE the
    extra reads: if the tail run's head is further above the journal's end than
    the walk could go, the frame serves today's row count and lets ``runs`` carry
    the run's true size — which is exact, and free.

    ``False`` for a tail run with no opening user row (a wake or hub run): there
    is no head to reach, so extending is pure cost. ``scan.rows`` is the
    journal's own row count in the same ordinal space as a run's ``first_seq``.
    """
    if not index.runs:
        return False
    tail = index.runs[-1]
    if not tail.opening_user_id:
        return False
    rows_above_head = max(0, index.scan.rows - tail.first_seq)
    # One row of slack for the ordinals themselves: ``scan.rows`` is a COUNT, so
    # the last row's ordinal is one less, and a run whose head sits exactly at the
    # budget's edge should be reached rather than refused.
    return rows_above_head <= limit + extra_rows + 1


def late_index_stop(
    page_rows: Sequence[int],
    collected: Sequence[Mapping[str, Any]],
    *,
    index: TranscriptIndex | FrameSummary | None,
    limit: int,
    supplements: bool = False,
    memo: StripMemo | None = None,
    diff_bindings: str | None = None,
) -> int | None:
    """How many of the hunt's pages a read WITH the index would have kept, or ``None``.

    WHY THIS EXISTS (#3037 QA, O1). The open frame asks for the index after its
    first page, and a cold index answers ``None`` there: the refresh is only
    started (the relay never waits; the desktop waits only what is left of its
    120 ms budget). The hunt then runs blind to its row budget — and the read's
    FINAL index fetch, by which time the refresh has often landed, labels the
    result ``ready``. Measured on the real fixture at limit 20 after 50 appends:
    102 rows with ``head_cut: false`` on that first read, 20 rows with
    ``head_cut: true`` on every read after it. A ``ready`` frame is final by
    contract, so the client painted the long page and then replaced it — the
    shift on reopen this function removes.

    THE SAME FRAME, NOT A RELABELLED ONE. Labelling the late frame ``building``
    would be honest, but it still paints rows the next frame takes away. The
    rows the index-backed read would serve are already in hand — it reads the
    same fixed-size pages and stops at the first one where
    :func:`tail_head_reachable` says no and ``limit`` paintable rows are held —
    so replaying that stop over the pages this read took costs one
    :func:`paintable` pass per page and no I/O, and the caller trims to it.

    ``page_rows`` is the row count each attempt PREPENDED, in attempt order
    (``collected`` is those pages, oldest first). ``None`` means keep everything:
    no index, a head the index calls reachable (the hunt was owed), or no page
    that held ``limit`` paintable rows (the read was short either way). Only a
    TAIL read may ask: the shortcut is about the journal's end.
    """
    if index is None or tail_head_reachable(index, limit=limit):
        return None
    taken = 0
    for pages, rows in enumerate(page_rows, start=1):
        taken += rows
        if (
            taken
            and len(
                paintable(
                    collected[-taken:],
                    supplements=supplements,
                    memo=memo,
                    diff_bindings=diff_bindings,
                )
            )
            >= limit
        ):
            return pages
    return None


def _is_chrome_text(payload: Mapping[str, Any]) -> bool:
    """Whether a user row's TEXT is harness chrome the client never shows.

    The reducer's recognisers are the authority (``transcript-reducer.ts:2725``,
    ``:2735``) and ``harness.rows`` restates them for this side of the wire; this
    helper is only the ``content`` walk, so a row's stamp and its text are checked
    by one caller instead of two spellings. The stamp is read through
    ``is_harness_injection`` for the same reason — and it takes the PAYLOAD, not
    the envelope (its duck-typing accepts "a message-like object or a raw payload
    mapping", and an envelope is neither).
    """
    content = payload.get("content")
    if not isinstance(content, list):
        return False
    for block in content:
        if (type(block) is dict or isinstance(block, Mapping)) and isinstance(
            block.get("text"), str
        ):
            if is_harness_chrome(block["text"]):
                return True
    return False


def is_user_row(entry: Mapping[str, Any]) -> bool:
    """Whether a SERVED row is a user message row — the client's own run opener.

    A harness-chrome user row answers ``False``: the client drops it at its own
    projection, so a page that began at one would look aligned to this module and
    head-cut on screen. ``strip_entry`` removes them before they reach a page for
    the same reason, and this second check is what keeps the predicate true if a
    caller hands it rows the strip did not see.
    """
    payload = entry.get("payload")
    if str(entry.get("type") or "") != "message" or not (
        type(payload) is dict or isinstance(payload, Mapping)
    ):
        return False
    if str(payload.get("role") or "") != "user":
        return False
    return not is_harness_injection(payload) and not _is_chrome_text(payload)


def align_page(
    rows: Sequence[Mapping[str, Any]],
    limit: int,
    *,
    extra_rows: int = OPEN_FRAME_MAX_EXTRA_ROWS,
    supplements: bool = False,
    memo: StripMemo | None = None,
    diff_bindings: str | None = None,
) -> tuple[list[Mapping[str, Any]], bool]:
    """Cut ``rows`` to the page the contract promises: (kept rows, head reached).

    THE CUT HAS TWO JOBS AND THEY PULL IN OPPOSITE DIRECTIONS, which is what the
    first two revisions of this function got wrong in opposite ways.

    It must serve at least ``limit`` PAINTABLE rows — that is what the client
    asked for — and it must not leave a PARTIAL run at the page's top, because a
    partial run is what makes a client condense a turn, then re-condense it as
    more pages arrive. So the cut goes back from the newest end until it has
    counted ``limit`` paintable rows, and then CONTINUES to the next user row
    above that — a user row is the client's own run opener (``walkTurns``), so a
    page starting there begins a run rather than cutting one. The rows it took to
    get there are the head hunt, and they are bounded by ``extra_rows``.

    When no user row is within reach — the operator's 600-row run, whose head is
    hundreds of rows above anything a sane budget covers — the cut falls back to
    exactly ``limit`` rows and reports ``head_reached=False``: the page's oldest
    run is a fragment EITHER WAY, so the rows the hunt added would cost bytes and
    buy nothing. ``runs`` is where that run's true size lives. Measured on the S3
    fixture: serving the overshoot was 231 rows and 264 KB against 100 rows and
    114 KB, both with a partial run at the top.

    Stated as a pure function of the rows so the desktop and the relay can cut
    their pages identically, and so the rule is testable without a journal.
    """
    if limit < 1:
        return list(rows), True
    order = list(rows)
    strip = _stripper(supplements, memo, diff_bindings)
    painted = [(index, strip(row)) for index, row in enumerate(order)]
    paintable = [(index, entry) for index, entry in painted if entry is not None]
    if not paintable:
        return order, True
    # ``paintable`` is OLDEST FIRST, so "older" is a smaller position: the page
    # the client asked for ends at this one, and the hunt walks down from it.
    base = max(0, len(paintable) - limit)
    if is_user_row(paintable[base][1]):
        return order[paintable[base][0] :], True
    for position in range(base - 1, max(-1, base - extra_rows - 1), -1):
        if is_user_row(paintable[position][1]):
            return order[paintable[position][0] :], True
    # No user row in reach: exactly the rows asked for, and say the head is cut.
    # If an ``attention_started`` sits immediately before this non-user cut —
    # possibly separated by contiguous ``"skip"`` rows such as an empty
    # tool-call-only assistant shell on a hidden wake — walk back across those
    # skip rows and include the marker (and paired shell) in the raw slice so
    # ``build_frame`` preserves ``invocation_start: True`` on the opening tool
    # result when older pages are later prepended above it.
    cut_raw = paintable[base][0]
    probe_pos = base
    while True:
        prev_paint_raw = paintable[probe_pos - 1][0] if probe_pos > 0 else -1
        for probe in range(paintable[probe_pos][0] - 1, prev_paint_raw, -1):
            if attention_started_info(order[probe]) is not None:
                cut_raw = probe
                break
        else:
            if probe_pos > 0 and invocation_boundary_action(paintable[probe_pos - 1][1]) == "skip":
                probe_pos -= 1
                continue
        break
    return order[cut_raw:], False


def served_bytes(entries: Sequence[Mapping[str, Any]], *, memo: StripMemo | None = None) -> int:
    """The bytes a page costs on the wire, measured the way the wire measures.

    Compact separators and no ``sort_keys`` — the same ``json.dumps`` shape the
    route serialises with — so a cap stated in bytes cannot be defeated by the
    encoder's whitespace. One row at a time so a pathological row cannot make
    the accounting itself the cost. When ``memo`` is supplied, per-row sizes
    are cached so ``build_frame`` reuses the exact measurement without calling
    ``json.dumps`` a second time on the same rows.
    """
    if memo is not None:
        return sum(memo.wire_size(entry) for entry in entries)
    return sum(wire_size(entry) for entry in entries)


def _run_start_ordinal(runs: Sequence[RunRecord], seq: int) -> int:
    """The index of the last run whose first row is at or before ``seq``."""
    firsts = [run.first_seq for run in runs]
    return bisect_right(firsts, seq) - 1


def publish_runs(
    index: TranscriptIndex | FrameSelection,
    *,
    first_seq: int | None,
    last_seq: int | None,
    limit: int = OPEN_FRAME_MAX_ROWS,
) -> list[dict[str, Any]]:
    """The facts of every run that intersects the page, oldest first.

    ``first_seq``/``last_seq`` are the page's own row ordinals, and either may be
    ``None`` when the caller cannot name one — a page read through the shared
    page cache does not hand out ordinals, so the desktop passes the ordinals it
    can derive from the index (the oldest checkpoint row it holds and the newest
    run it reaches). The window is then a SUPERSET of the page's runs rather than
    an exact intersection, which is deliberate: a client looks a run up by an id
    it is holding, so an extra run in the list costs bytes and never a wrong
    answer, while a missing one costs the feature. The list is capped at
    ``limit`` runs, and the cap cannot bind in practice — a page is bounded to
    ``OPEN_FRAME_MAX_ROWS`` paintable rows, so it cannot span more runs than
    that unless its runs are one row each.
    """
    if not index.runs:
        return []
    runs = index.runs
    if first_seq is None:
        start = 0
    else:
        start = max(0, _run_start_ordinal(runs, first_seq) - 1)
    out: list[dict[str, Any]] = []
    for run in runs[start:]:
        if last_seq is not None and run.first_seq > last_seq:
            break
        out.append(run_payload(run))
        if len(out) >= limit:
            break
    return out


def run_payload(run: RunRecord) -> dict[str, Any]:
    """One run record as the wire states it, field by field.

    BUILT FIELD BY FIELD rather than by dumping the dataclass, which is the same
    rule the checkpoints manifest follows: the record carries internal
    bookkeeping the incremental scan resumes from (``last_painter``,
    ``saw_work``), and a ``model_dump`` here would publish it as a client
    contract the day someone adds one more.
    """
    payload: dict[str, Any] = {
        # The client's own run identity: the closing answer's id when the run has
        # one, else its last row's id (``transcript-rows.ts::runsOf``). It is the
        # key a bar is remembered by and the first thing a client matches on.
        # THE CLIENT'S OWN KEY (see ``RunRecord.key_id``): a client matches a
        # fact to the run it already holds by this string, so an entry id here is
        # a mismatch on every marker- and tool-terminated run.
        "run_key": run.key_id or run.closing_answer_id or run.last_id,
        "opening_user_id": run.opening_user_id or None,
        "closing_answer_id": run.closing_answer_id or None,
        "settled": run.settled,
        "outcome": run.outcome,
        "complete": run.complete,
        "started_ts": run.start_ts,
        "ended_ts": run.end_ts,
    }
    if run.settled:
        # A live tail states NO counts: its rows are still arriving, and a
        # number taken now is one the client would have to correct — the
        # after-paint change this whole contract removes.
        payload.update(
            {
                "action_count": run.action_count,
                "failed_count": run.failed_count,
                # NULL, NOT 0.0, when no row of the run reported a duration: the
                # client's own ``workedSeconds`` states ``null`` for that case
                # (``trace-fold-model.ts``), and a bar that prints "0s" where the
                # fold prints nothing is the disagreement this contract removes.
                "worked_seconds": round(run.worked_seconds, 3) if run.worked_any else None,
                # ADDITIVE, for the setting's own reader: the subset of the counts
                # the desktop HIDES when ``display.hide_cross_session`` is on
                # (``cross-session-visibility.ts``). A client with the setting off
                # ignores both fields; one with it on subtracts them instead of
                # re-deriving them from rows it cannot see.
                "cross_session_action_count": run.cross_actions,
                "cross_session_worked_seconds": (
                    round(run.cross_worked, 3) if run.cross_actions else None
                ),
            }
        )
    else:
        payload.update(
            {
                "action_count": None,
                "failed_count": None,
                "worked_seconds": None,
                "cross_session_action_count": None,
                "cross_session_worked_seconds": None,
            }
        )
    return payload


def build_frame(
    raw_entries: Iterable[Mapping[str, Any]],
    *,
    index: TranscriptIndex | FrameSummary | None = None,
    bounds: tuple[int | None, int | None] | None = None,
    resolved_runs: list[dict[str, Any]] | None = None,
    runs_state: str | None = None,
    head_cut: bool = False,
    has_more: bool = True,
    cursor_missing: bool = False,
    has_newer: bool | None = None,
    anchor_id: str | None = None,
    supplements: bool = False,
    memo: StripMemo | None = None,
    diff_bindings: str | None = None,
    session_id: str | None = None,
) -> FrameResult:
    """Strip, cap and publish one page from rows already read, newest last.

    ``session_id`` binds the ``truncated.ref`` of a clipped row (see below and
    ``session.row_clip``); without it a clipped row still clips, with no ref.

    The caps apply to the SERVED page — the bytes that cross the IPC hop — and
    ``head_cut`` is set by the caller when it asked for the extension and could
    not reach the head. Rows are dropped, never truncated: a half-row would be a
    shape no client's reader has ever seen.

    ``anchor_id`` IS THE JUMP TARGET, and when it is given the cap keeps it. An
    anchored read exists for one reason — a client asked for a POSITION — so a
    cap that cut the anchor away would answer a request that no longer contains
    its own answer, and the client would either paint a page without the row it
    asked for or re-request the same window forever. The window is then grown
    OUTWARD from the anchor instead of truncated from the newest end, which is
    also what keeps the two halves of an anchored page equally long.
    """
    ordered = list(raw_entries)
    raw_rows = len(ordered)
    strip = _stripper(supplements, memo, diff_bindings)
    # FROM THE NEWEST END, because the caps decide what a page can hold and the
    # rows a reader cannot lose are the recent ones: a page truncated at its
    # OLDEST end is a page with a short tail, which is the defect this contract
    # exists to remove. The single-row exception is deliberate — a first row that
    # exceeds the cap by itself is still served, because a page with no rows is
    # not a smaller page, it is a blank transcript, and today's reader serves
    # that row too.
    #
    # Track ``attention_started`` across the raw stream before dropping it so
    # each invocation's first paintable work/trigger row receives a sparse
    # ``"invocation_start": True`` stamp (never mutating ``StripMemo`` dicts in
    # place!). Already-durable ``job_result`` openers write ``attention_started``
    # immediately AFTER the ``job_result`` row, so stamp that preceding row.
    dropped = 0
    pairs: list[tuple[Mapping[str, Any], dict[str, Any]]] = []
    painted: list[dict[str, Any]] = []
    pending_invocation_start = False
    for raw in ordered:
        att = attention_started_info(raw)
        if att is not None:
            opener, input_count = att
            if opener == "job_result":
                target = find_preceding_job_result_index(painted, max_back=input_count)
                if target is not None:
                    stamped_prev = {**painted[target], "invocation_start": True}
                    painted[target] = stamped_prev
                    pairs[target] = (pairs[target][0], stamped_prev)
                    pending_invocation_start = False
                else:
                    pending_invocation_start = True
            else:
                pending_invocation_start = True
            dropped += 1
            continue
        stripped = strip(raw)
        if stripped is None:
            dropped += 1
            continue
        if pending_invocation_start:
            action = invocation_boundary_action(stripped)
            if action == "stamp":
                stripped = {**stripped, "invocation_start": True}
                pending_invocation_start = False
            elif action == "clear":
                pending_invocation_start = False
        pairs.append((raw, stripped))
        painted.append(stripped)
    size_of = memo.wire_size if memo is not None else wire_size
    sizes = [size_of(entry) for entry in painted]
    # A ROW OVER THE WHOLE PAGE BUDGET IS PROJECTED, NOT DROPPED. Such a row can
    # only ever be admitted alone (the newest-row and anchor exceptions above),
    # and admitted whole it made the opening snapshot larger than the
    # renderer's 8 MiB per-record cap — measured: one 12.58 MB tool row gave a
    # 12.59 MB snapshot the UI refused, so the conversation could not open.
    # Clipped to the same 1.5 MiB budget it keeps its position and id, and its
    # ``truncated`` marker names the ref that fetches the rest.
    for pos, size in enumerate(sizes):
        if size > OPEN_FRAME_MAX_BYTES:
            painted[pos] = dict(
                clip_row(
                    painted[pos],
                    full=pairs[pos][0],
                    session_id=session_id,
                    reason="open_frame_cap",
                    budget=OPEN_FRAME_MAX_BYTES,
                )
            )
            sizes[pos] = size_of(painted[pos])
    anchor_index = None
    if anchor_id is not None:
        anchor_index = next(
            (pos for pos, entry in enumerate(painted) if str(entry.get("id") or "") == anchor_id),
            None,
        )
    entries: list[dict[str, Any]] = []
    total_bytes = 0
    capped_older = False
    capped_newer = False
    if anchor_index is not None:
        entries, total_bytes, capped_older, capped_newer = _window_around(
            painted, sizes, anchor_index
        )
    else:
        for pos in range(len(painted) - 1, -1, -1):
            size = sizes[pos]
            if entries and (
                len(entries) >= OPEN_FRAME_MAX_ROWS or total_bytes + size > OPEN_FRAME_MAX_BYTES
            ):
                # A TAIL read walks newest-first, so the rows a cap refuses here
                # are always the OLDER ones; the newer side is untouched.
                capped_older = True
                break
            entries.append(painted[pos])
            total_bytes += size
        entries.reverse()
    runs: list[dict[str, Any]] = []
    state = runs_state or "unavailable"
    if index is not None and not isinstance(index, (TranscriptIndex,)):
        # A tail summary participates only in the head hunt; it is not a complete
        # run/checkpoint index. Facts arrive separately through resolved_runs.
        index = None
    if index is not None:
        # ``bounds is None`` with an index in hand is not a failure: it is a page
        # that holds no run a client could match a fact by (see
        # ``page_seq_bounds``). It answers ``ready`` with an empty list, because
        # the client's behaviour for an unmatched run is to keep its own
        # condensation — the same thing it does for a run with no facts — while
        # ``building`` would promise facts the next frame cannot have.
        runs = (
            publish_runs(index, first_seq=bounds[0], last_seq=bounds[1])
            if bounds is not None
            else []
        )
        state = "ready"
    elif resolved_runs is not None:
        # A witnessed worker projection already ran the SAME publish_runs
        # helper. It supplies facts, not a partial index or a lazy disk accessor.
        runs = resolved_runs
        state = "ready"
    return FrameResult(
        entries=entries,
        has_more=has_more,
        cursor_missing=cursor_missing,
        has_newer=has_newer,
        runs=runs,
        runs_state=state,
        head_cut=head_cut,
        capped=capped_older or capped_newer,
        capped_older=capped_older,
        capped_newer=capped_newer,
        raw_rows=raw_rows,
        dropped_rows=dropped,
    )


def _window_around(
    painted: Sequence[dict[str, Any]],
    sizes: Sequence[int],
    anchor_index: int,
) -> tuple[list[dict[str, Any]], int, bool, bool]:
    """The largest contiguous window of ``painted`` that holds ``anchor_index``.

    Grown outward one row at a time, oldest first then newest, so the page stays
    centred on its anchor and the two directions are treated alike; a row that
    would breach either cap ends the growth on that side and the walk continues
    on the other. Returns ``(entries, bytes, capped_older, capped_newer)``: one
    flag per SIDE, because the two feed different fields and a single ``capped``
    made ``has_newer`` a lie the moment the newer side was the one refused
    (review round 2, F10 — 50 newer rows existed and the page said there were
    none).
    """
    lo = hi = anchor_index
    total = sizes[anchor_index]
    capped_older = False
    capped_newer = False
    while True:
        grew = False
        if lo > 0:
            size = sizes[lo - 1]
            if (hi - lo + 1) < OPEN_FRAME_MAX_ROWS and total + size <= OPEN_FRAME_MAX_BYTES:
                lo -= 1
                total += size
                grew = True
            else:
                capped_older = True
        if hi + 1 < len(painted):
            size = sizes[hi + 1]
            if (hi - lo + 1) < OPEN_FRAME_MAX_ROWS and total + size <= OPEN_FRAME_MAX_BYTES:
                hi += 1
                total += size
                grew = True
            else:
                capped_newer = True
        if not grew:
            break
    return list(painted[lo : hi + 1]), total, capped_older, capped_newer


def page_seq_bounds(
    index: TranscriptIndex | FrameSelection,
    entries: Sequence[Mapping[str, Any]],
    *,
    reaches_eof: bool,
) -> tuple[int | None, int | None] | None:
    """The row-ordinal window the runs of this page are found in.

    THE PAGE DOES NOT CARRY ORDINALS, so the bounds come from the rows on it that
    the index does know: a checkpoint row's ``seq`` is its ordinal, and the ids on
    a page are its user rows and its completions — the two rows a client uses to
    match a run. ``None`` means NO FACTS ARE POSSIBLE for this page, and the
    caller states that honestly rather than guessing: a page holding no
    checkpoint row is a slice entirely inside runs, so its fragments have no id a
    fact could be matched by, and emitting the runs of some other region would be
    noise wearing the name of data.

    The window is a SUPERSET by one run on each side (see :func:`publish_runs`):
    the page's oldest row can be the middle of a run whose head is above it, and
    its newest can be inside a run that started after the newest checkpoint. A
    client looks a run up by an id it already holds, so an extra run costs bytes
    and a missing one costs the feature.
    """
    if not index.runs:
        return None
    known = {checkpoint.id: checkpoint.seq for checkpoint in index.checkpoints}
    ids = (str(entry.get("id") or "") for entry in entries)
    seqs = [known[row_id] for row_id in ids if row_id in known]
    if not seqs:
        return None
    first_seq = min(seqs)
    if reaches_eof:
        return (first_seq, None)
    containing = _run_start_ordinal(index.runs, max(seqs))
    following = containing + 1
    if following < len(index.runs):
        return (first_seq, index.runs[following].first_seq)
    return (first_seq, None)
