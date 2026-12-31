"""Conversation model identity, shared by owners and runtime-less viewers.

The journal is authoritative, not config.yml and not the effective fallback
route. Version 2 rows own the initial selection as well as explicit switches.
Legacy writers only journalled switches; their later frontend checkpoints can
therefore be newer evidence of the primary they actually selected on resume.
Reading never creates a directory or migrates a transcript: only its leased
owner may append the upgraded selection when it admits real work.
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, BinaryIO, Callable, Iterable, Iterator

# The two backward readers below used to walk rows with transcript.py's line
# walker (``_iter_complete_lines_backward``) and filter each line in Python.
# That loop was the whole cost of the settle scan on a long journal (see
# ``_SELECTION_ROW_SCAN_NEEDLE``), so the scan now reads raw blocks and finds
# the rows to parse in C; the row bytes it yields are the same rows the line
# walker produced (same split, same newline-free payload), including a row
# larger than a block and a row whose bytes straddle one.

SELECTED_MODEL_CUSTOM_TYPE = "selected_model"
SELECTION_VERSION = 2

#: The byte spellings a selection row's ``custom_type`` member can take: the
#: compact one :meth:`TranscriptEntry.to_json` writes, and Python's default
#: ``json.dumps`` separators (``": "``), the only other spelling a Python writer
#: produces for this all-ASCII member — ``ensure_ascii`` cannot escape it.
#:
#: WHY THE BACKWARD READERS FILTER ON THEM rather than on bare ``"custom_type"``:
#: ``frontend_state_checkpoint_v1`` rows also carry that marker and are by far
#: the largest rows in a long journal (~0.7 MB each, 160 of them in a measured
#: real journal), yet neither :func:`_settled_selection` nor
#: :func:`_read_refusal` can use one — both stop only on a ``selected_model``
#: row. Decoding them was the whole cost of the settle scan there. The VALUE is
#: what discriminates: a checkpoint's ``state`` carries ``"selected_model"`` as a
#: KEY, so a needle on the bare word would match every checkpoint row.
#:
#: SOUND ONLY BECAUSE NO WRITER SPELLS IT ANY OTHER WAY. Audited 2026-10-26:
#: every journal row is serialized by ``TranscriptEntry.to_json``, whose
#: ``separators=(",", ":")`` date from the file's first commit (381377fe82d),
#: including ``harness_import``; fork, compression, sync and mesh moves copy row
#: bytes verbatim and never re-serialize. ``tail_anchor._SELECTION_NEEDLES`` and
#: ``transcript.find_row_for_custom_type`` already depend on the compact
#: spelling. The spaced one is accepted too because it is free (one more
#: substring search on a skipped row) and is what a hand-written or test journal
#: built with plain ``json.dumps`` contains. The reachable hazard is a NEW
#: writer with non-standard separators — ``"custom_type" :`` (space before the
#: colon), a custom ``separators=`` pair, or a pretty-printer's newline — whose
#: selection rows these readers would skip: route it through ``to_json``. (An
#: escaped key is not reachable from a JSON library: the member is all-ASCII, so
#: ``ensure_ascii`` leaves it as is.) A false presence — the spelling inside
#: some string value — is harmless: the row is decoded and judged exactly as
#: before (and inside a JSON string the quotes are escaped, so it is rare).
_SELECTION_ROW_NEEDLES = tuple(
    b'"custom_type"' + separator + json.dumps(SELECTED_MODEL_CUSTOM_TYPE).encode("utf-8")
    for separator in (b":", b": ")
)


def _may_be_selection_row(raw: bytes) -> bool:
    """Whether ``raw`` could be a selection row; ``False`` is a proof it is not."""
    return any(needle in raw for needle in _SELECTION_ROW_NEEDLES)


#: The single substring EVERY row :func:`_may_be_selection_row` accepts carries:
#: both spellings of the ``custom_type`` member hold the quoted type literal.
#:
#: WHY A SECOND, RAW-BYTE SCAN EXISTS. The settle scan used to split the journal
#: into lines and test every row against both spellings in Python, and that
#: per-row loop is what made it O(file) in interpreter time: measured 2026-12-28
#: on the 207 MB / 18,301-row xl fixture, ``bytes.split`` alone was 123 ms and
#: the per-row ``in`` test 112 ms of a 248 ms CPU scan — to answer a two-field
#: question whose newest evidence sits at byte 104. Scanning blocks of raw bytes
#: with ONE ``bytes.find`` needle per block and materialising only the rows a hit
#: lands in costs the bytes once in C. The needle can only OVER-match (a
#: ``frontend_state_checkpoint_v1`` row carries the same literal as a state KEY):
#: every candidate row is still judged by :func:`_may_be_selection_row` and then
#: by the exact parse-and-validate body, so the accepted rows and their order are
#: the line walker's, and the needle cannot invent a row.
_SELECTION_ROW_SCAN_NEEDLE = b'"selected_model"'

#: Read granularity of the backward candidate scan. Large enough that the 207 MB
#: fixture is ~26 reads (16 MiB measured ~92 ms CPU for the whole scan against
#: ~98 ms at 4 MiB and ~106 ms at 1 MiB), small enough to stay a bounded buffer
#: on a journal of any size; tests override it to exercise rows that straddle a
#: block boundary.
_SELECTION_SCAN_BLOCK_BYTES = 16 << 20


def _selection_row_bounds(
    handle: BinaryIO, size: int, window: bytes, window_start: int, hit: int
) -> tuple[int, int]:
    """``(start, end)`` byte offsets of the row holding ``window[hit]``, newline excluded.

    ``end`` is the offset of the row's terminating newline, or ``size`` for a
    row that runs to EOF without one (the torn tail the line walker also yields
    as a row). ``window`` is the block read from ``window_start`` and may be
    shorter than the row: the bounds are extended by bounded reads in either
    direction only when the newline is outside it.
    """
    line_start = window.rfind(b"\n", 0, hit)
    if line_start >= 0:
        row_start = window_start + line_start + 1
    else:
        row_start = window_start
        while row_start > 0:
            block_start = max(0, row_start - _SELECTION_SCAN_BLOCK_BYTES)
            handle.seek(block_start)
            before = handle.read(row_start - block_start)
            if not before:
                break
            line_start = before.rfind(b"\n")
            if line_start >= 0:
                row_start = block_start + line_start + 1
                break
            row_start = block_start
    line_end = window.find(b"\n", hit)
    if line_end >= 0:
        return row_start, window_start + line_end
    row_end = window_start + len(window)
    while row_end < size:
        handle.seek(row_end)
        after = handle.read(min(size, row_end + _SELECTION_SCAN_BLOCK_BYTES) - row_end)
        if not after:
            break
        line_end = after.find(b"\n")
        if line_end >= 0:
            return row_start, row_end + line_end
        row_end += len(after)
    return row_start, size


def _selection_candidate_rows(
    handle: BinaryIO,
    size: int,
    *,
    block_bytes: int | None = None,
) -> Iterator[bytes]:
    """Complete journal rows that may be selection rows, newest first, at C speed.

    The byte-level equivalent of walking ``_iter_complete_lines_backward`` and
    keeping ``_may_be_selection_row`` rows: same rows, same newest-first order,
    same ``errors="replace"`` decode by the caller. Blocks are read backward from
    ``size`` and searched with a single ``bytes.find`` per block; the window
    reaches ``len(needle) - 1`` bytes past the block so a needle split across a
    boundary is still seen whole, and only hits that START inside the block are
    taken so the overlap never yields a row twice. A row a hit lands in is
    materialised once (later hits inside it are skipped) and only after the
    caller's own filter — a hit that is not a selection row costs one row read.
    """
    needle = _SELECTION_ROW_SCAN_NEEDLE
    overlap = len(needle) - 1
    if block_bytes is None:
        block_bytes = _SELECTION_SCAN_BLOCK_BYTES
    end = size
    # Hits at or above this offset sit in a row already yielded; rows are found
    # newest-first, so the boundary only ever moves toward the file's start.
    covered_from = size
    while end > 0:
        start = max(0, end - block_bytes)
        handle.seek(start)
        window = handle.read(min(size, end + overlap) - start)
        span = end - start
        hits: list[int] = []
        pos = window.find(needle)
        while 0 <= pos < span:
            hits.append(pos)
            pos = window.find(needle, pos + 1)
        for hit in reversed(hits):
            if start + hit >= covered_from:
                continue
            row_start, row_end = _selection_row_bounds(handle, size, window, start, hit)
            if row_start >= covered_from:
                continue
            covered_from = row_start
            if row_start >= start and row_end <= start + len(window):
                yield window[row_start - start : row_end - start]
            else:
                handle.seek(row_start)
                yield handle.read(row_end - row_start)
        end = start


#: Revision of the RULES that turn journal rows into a ``StoredModelSelection``:
#: :func:`_selection`, :func:`selection_from_payloads` and :func:`_settled_selection`.
#:
#: WHY IT EXISTS: the cold-open metadata record (``cold_metadata.ColdMetadata``)
#: persists the ANSWER of those rules across processes and upgrades, so a build
#: whose rules differ must not serve an answer an older build computed. BUMP THIS
#: whenever a change to any of the three functions could change the answer for
#: some journal; a stale bump costs one journal scan per open, a missed one serves
#: the old answer until the journal next moves. The provider registry, which the
#: rules also read, changes far more often and is covered automatically by
#: :func:`selection_rules_fingerprint` rather than by this number.
SELECTION_RULES_REVISION = 1


@dataclass(frozen=True)
class SelectionReading:
    """A journal's selection answer, tagged with the rules that produced it.

    ``selection`` is ``None`` for PROVED ABSENCE (the rules ran and found no
    usable selection), which is a real answer and distinct from "no reading" —
    callers that may have no reading hold ``SelectionReading | None`` and use the
    outer ``None`` for that. ``rules`` is :func:`selection_rules_fingerprint` at
    the time of the read, so a persisted reading can be refused by a process whose
    rules differ (a provider added, removed or reclassified since).

    ``source`` is the PLAIN journal's ``(st_ino, st_size, st_mtime_ns,
    st_ctime_ns)``, stat'd
    before the read and again after it, or ``None`` when the two disagreed, the
    journal is archived, or it could not be stat'd. It is what lets a persister
    prove the reading describes the journal version it is filed under: the cold
    record stores a reading only when ``source`` equals its own witness. A reading
    with no ``source`` is still a correct answer for this call; it just cannot be
    persisted.
    """

    selection: StoredModelSelection | None
    rules: str
    source: tuple[int, int, int, int] | None = None


def selection_rules_fingerprint() -> str:
    """A short digest of every input to :func:`_selection` besides the row itself.

    The rules read the provider registry (``get_provider_definition`` through the
    id/alias tables, and the decision/speech/media-only flags), so the digest
    covers exactly those tables plus :data:`SELECTION_RULES_REVISION`. Computed
    per call rather than cached — ~100 rows, tens of microseconds — so a registry
    that differs at run time (a test, a plugin) can never be masked by a stale
    module-level value.
    """
    import hashlib

    from local_operator.providers.registry import (
        get_provider_definition,
        known_provider_ids,
    )

    rows = []
    # ``known_provider_ids`` includes the aliases, and each is recorded with the id
    # it resolves to, so re-pointing an alias moves the digest too.
    for pid in known_provider_ids():
        definition = get_provider_definition(pid)
        if definition is None:  # pragma: no cover - every listed id resolves
            continue
        rows.append(
            (
                pid,
                definition.id,
                bool(definition.decision_only),
                bool(definition.speech_only),
                bool(definition.media_only),
            )
        )
    material = repr((SELECTION_RULES_REVISION, rows)).encode("utf-8")
    return hashlib.sha256(material).hexdigest()[:16]


#: Memoised answers for :func:`read_model_selection` and
#: :func:`refused_decision_only_selection`, keyed on the transcript's path plus
#: its own ``(st_ino, st_size, st_mtime_ns)``: ONE stat per call revalidates.
#: The key is sound by the argument the test-hosting verdict below makes — an
#: answer read out of a file whose bytes and timestamp are unchanged cannot
#: differ from the next read of it — and every writer here moves at least one
#: term: an append grows ``st_size``, ``compact_file`` REPLACES the journal (a
#: new ``st_ino``, the same term ``transcript_index``'s ``sig`` carries for
#: exactly this reason), and the bookkeeping ``_restore_mtime`` path grew the
#: file before restoring the clock (and cannot restore ``st_mtime_ns`` exactly
#: — ``os.utime`` goes through float seconds). WHY MEMOISE AT ALL: both readers
#: sit on a session OPEN (``cold_model``, ``session_factory``, the CLI's
#: /resume), and the backward walk they share costs 34-730 ms per call on real
#: journals (measured 2026-09-30: aida 656-732 ms, bda7 120-320 ms, 835f
#: 43-85 ms) while the answer is a pure function of the file — so a second
#: open paid the walk again for nothing. Process-local rather than on disk,
#: like the verdict below: both callers are long-lived (the serve backend, a
#: TUI's worker) and a durable copy would be derived state to invalidate for
#: an answer that costs one stat once warm. The path half of the key is the
#: path AS GIVEN, not ``realpath``: the budget is one stat per call, and two
#: spellings of one store cost one extra entry each rather than a wrong answer.
#:
#: The stat key includes ``st_ctime_ns``: the journal writer restores mtime after
#: a bookkeeping batch, so ``(ino, size, mtime)`` alone can stay equal across a
#: same-size interior rewrite, and the durable cold record
#: (``cold_metadata.ColdMetadata.selection``) persists whatever this memo answers.
#: A stale memo hit would therefore outlive the process. ctime cannot be restored
#: by an unprivileged writer, and the selection ledger already validates on it.
_SELECTION_MEMO: "OrderedDict[str, tuple[tuple[int, int, int, int], Any]]" = OrderedDict()
_SELECTION_REFUSAL_MEMO: "OrderedDict[str, tuple[tuple[int, int, int, int], Any]]" = OrderedDict()

#: Bound on each memo above, in entries. Why a bound: a long-lived daemon can
#: be asked about every session in a store over its lifetime. Why 128: the
#: WORKING set is the handful of sessions one process serves at once, and an
#: entry is a path string plus a small tuple — bytes of headroom over anything
#: observed, and one stat per miss once it is evicted. LRU rather than the
#: verdict cache's FIFO because these readers are REOPEN-heavy: the session a
#: user keeps coming back to stays hot while one-off reads pass through.
_SELECTION_MEMO_MAX = 128

#: Serialises the memos' hits, inserts and evictions: the readers run under
#: ``asyncio.to_thread`` and two workers can race one path. Compute stays
#: OUTSIDE the lock — a duplicate compute on a race is harmless (the second
#: store replaces the first with the same answer), while holding the lock
#: across a 700 ms walk would queue every other session's open behind it.
_SELECTION_MEMO_GUARD = threading.Lock()

#: Memoised test-hosting verdicts for :func:`session_uses_test_hosting`, keyed on
#: the journal's own ``(st_mtime_ns, st_size)`` (see that function's docstring for
#: the measurements and for why the key is sound). Per-process rather than on
#: disk: both callers are long-lived (the serve backend, a TUI's worker), and a
#: durable copy would be derived state to invalidate for a scan that costs a
#: ``stat`` once warm.
_HOSTING_VERDICT_CACHE: dict[Path, tuple[tuple[int, int], bool]] = {}

#: Bound on :data:`_HOSTING_VERDICT_CACHE`, in entries: a store has hundreds of
#: sessions and the readers are long-lived, so the cache needs a ceiling even
#: though a real tick touches the same handful of rows.
_HOSTING_VERDICT_CACHE_MAX = 256

#: The escape a HARNESS sets to exercise the notification path against a session
#: recorded on the test hosting.
#:
#: WHY A PRODUCTION SEAM EXISTS FOR THIS AT ALL. The test-hosting rule is about
#: what a USER sees: the desktop legs can only be asserted end to end by driving
#: a session the rule would otherwise suppress, and the fixtures that build a
#: real store for those tests create their sessions on the test hosting (the
#: deterministic wire). Without an escape the assertion has nothing to observe —
#: CI found exactly that when this rule first met the feed suites. The
#: alternative, making every such test run on a real provider, would make the
#: reply non-deterministic and put a network and a credit requirement in front of
#: the suite.
#:
#: SAME SHAPE AS :data:`local_operator.agent_shell.ALLOW_NESTED_SESSION_ENV`,
#: this repository's existing escape for a harness that must drive the real front
#: end: one variable, named for the thing it waives, read fresh, documented as a
#: test/QA seam rather than a user setting, and set by the harness rather than
#: by anything the product decides on its own.
#:
#: IT CAN ONLY EVER ENABLE. ``session_uses_test_hosting`` answering ``False``
#: means "not a test session", so a set escape can only make a notification
#: MORE likely: it cannot silence a real session's completion, and it cannot
#: touch a user's own notification preferences. THE PROCESS KILL SWITCH STILL
#: WINS, because every leg asks ``tui.notify.notifications_enabled`` FIRST — a
#: silenced process stays silent on every leg whether this is set or not, which
#: is what keeps a test rig from putting a banner on the operator's screen by
#: setting it.
ENV_ALLOW_TEST_HOSTING_NOTIFY = "LOCAL_OPERATOR_NOTIFY_TEST_HOSTING"


def test_hosting_rule_waived() -> bool:
    """Whether this process waived the test-hosting rule (see the constant).

    Read fresh on each call, like every other escape hatch here: a harness sets
    it for the length of one test and restores what it found.
    """
    return bool((os.environ.get(ENV_ALLOW_TEST_HOSTING_NOTIFY) or "").strip())


def fast_dial_from_row(stored: bool | None, spec: Any) -> bool | None:
    """The speed dial a journal row states for ``spec``, ``None`` when silent.

    ONE implementation for the two readers that must agree — the owner's restore
    (``Session._restore_selected_model``) and the runtime-less cold frame
    (``cold_model.resolve_saved_model``). A second copy is how the frame a
    reopened pane paints and the spec the first turn sends come to disagree,
    which is the reported defect (ui#1266) rather than a hypothetical.

    Three answers, and the third is why this is not a ``bool``:

    * ``True`` — the row recorded the dial ON and the route sells the tier;
    * ``False`` — the row recorded it OFF, OR the route cannot serve it (the
      clamp below). A row is a SNAPSHOT of a live dial, so an OFF is a DECISION
      and a restore must CLEAR a spec that arrived switched on: the create path
      can hand one over (``DraftModel.fast_mode``, ui#1265), and a restore that
      only ever ORs ``True`` brings a conversation the user turned off back on
      premium pricing at the next reopen;
    * ``None`` — the row predates the field (every row written before the dial
      was journalled) and says NOTHING. Reading absence as OFF would silently
      disable fast mode on every conversation older than the fix; reading it as
      ON would arm a premium tier nobody chose. The caller leaves the incoming
      spec's own answer alone.

    The clamp is the conjunction the failover carry uses
    (``providers.failover.spec_for_target``) and the OPPOSITE failure mode from
    the OFF edge: a row that says ``fast`` on a route that does not sell the
    tier puts the speed key on a request the provider 400s — the turn the
    restore exists to open. Both halves are read from the spec that will
    actually serve, never from the pair the row names.
    """
    if stored is None:
        return None
    return bool(stored) and bool(getattr(spec, "supports_fast_mode", False))


@dataclass(frozen=True)
class StoredModelSelection:
    provider: str
    model_id: str
    effort: str | None = None
    authoritative: bool = False
    recovered: bool = False
    # This is the conversation's birth selector, not the pair configured while
    # constructing a resumed owner. Existing /effort journalling depends on it.
    boot_selector: str | None = None
    #: The FAST dial the row recorded, or ``None`` on a row that has no opinion.
    #:
    #: ``None`` is "no evidence", never "off". Every row written before the dial
    #: was journalled carries it, and reading those as a decision to keep the
    #: dial off would silently disable fast mode on every conversation that
    #: predates the fix — the same defect one layer down. ``False`` is a real
    #: snapshot (the user turned it off), so the two spellings cannot collapse.
    fast: bool | None = None
    # Unmarked rows, including old v2 snapshots, keep their literal ID.
    auth_route_default: bool = False

    @property
    def selector(self) -> str:
        return f"{self.provider}/{self.model_id}"


def _selection(
    selector: Any,
    effort: Any,
    *,
    authoritative: bool = False,
    boot: Any = None,
    fast: Any = None,
    auth_route_default: Any = None,
):
    if not isinstance(selector, str) or "/" not in selector:
        return None
    provider, model_id = selector.split("/", 1)
    if not provider or not model_id:
        return None
    from local_operator.providers.registry import (
        get_provider_definition,
        is_decision_only,
        is_media_only,
        is_speech_only,
    )

    if get_provider_definition(provider) is None:
        return None
    # A provider that can serve no chat completion is not a selection this reader
    # may hand out, for the same reason the provider registry refuses one as a
    # hosting: TypeSafe's Jev rejects ``chat/completions`` on every host we reach
    # it through (``ProviderDefinition.decision_only``), ElevenLabs serves
    # speech-to-text with no chat route at all (``ProviderDefinition.speech_only``)
    # and FAL serves generative media with no chat route at all
    # (``ProviderDefinition.media_only``),
    # so honouring any such row would resume a conversation onto a model that 400s
    # every turn. Refused HERE, in the
    # one validator both owner-side readers go through —
    # ``session_factory.resolve_hosting_model_with_source`` and
    # ``Session._restore_selected_model`` — rather than only in the resolver, which
    # the second of those does not consult. A v2 row that reaches this therefore
    # reads as UNUSABLE (``recovered``), which is the existing "we cannot honour
    # what the journal says" outcome the callers already handle: the next turn
    # writes a selection that does describe a running session. The refusal is not
    # silent for a RESUME: ``refused_decision_only_selection`` below lets the
    # resolver name the provider and the remedy instead of falling back quietly —
    # and it answers for BOTH flag classes this reader refuses, so a speech-only
    # row gets the same named refusal (agent review round 1, R1-3).
    if is_decision_only(provider) or is_speech_only(provider) or is_media_only(provider):
        return None
    return StoredModelSelection(
        provider,
        model_id,
        effort if isinstance(effort, str) and effort else None,
        authoritative,
        boot_selector=(
            boot if isinstance(boot, str) and "/" in boot and all(boot.split("/", 1)) else None
        ),
        # Only a real boolean is evidence. A hand-edited row spelling ``"yes"``
        # says nothing this reader may act on, and the wire's own gate
        # (``supports_fast_mode``) is what decides whether it may ever be sent.
        fast=fast if isinstance(fast, bool) else None,
        auth_route_default=authoritative and auth_route_default is True,
    )


def selection_from_payloads(payloads: Iterable[dict[str, Any]]) -> StoredModelSelection | None:
    """Resolve CUSTOM-entry payloads; both callers enforce the envelope first."""
    authoritative = None
    legacy = None
    unusable = False
    for payload in payloads:
        kind = payload.get("custom_type")
        details = payload.get("details")
        if not isinstance(details, dict):
            continue
        if kind == SELECTED_MODEL_CUSTOM_TYPE:
            version = details.get("version")
            selected = _selection(
                details.get("selector"),
                details.get("effort"),
                authoritative=version == SELECTION_VERSION,
                boot=details.get("boot"),
                fast=details.get("fast"),
                auth_route_default=details.get("auth_route_default"),
            )
            if selected is not None:
                if selected.authoritative:
                    authoritative = selected
                    unusable = False
                elif version is None:
                    legacy = selected
            elif version == SELECTION_VERSION or (version is None and authoritative is None):
                unusable = True
        elif kind == "frontend_state_checkpoint_v1":
            state = details.get("state")
            model = state.get("selected_model") if isinstance(state, dict) else None
            if isinstance(model, dict):
                selected = _selection(
                    f"{model.get('provider', '')}/{model.get('model_id', '')}",
                    model.get("reasoning_effort"),
                )
                if selected is not None:
                    # A checkpoint refreshes the observed primary, not its
                    # birth. Retain known provenance only for the SAME primary;
                    # an abandoned old switch cannot lend its birth to a new one.
                    if legacy is not None and legacy.selector == selected.selector:
                        selected = replace(selected, boot_selector=legacy.boot_selector)
                    legacy = selected
    selected = authoritative or legacy
    return replace(selected, recovered=unusable) if selected is not None else None


#: Lines between cooperative GIL yields in the whole-journal selection fold
#: (:func:`_forward_payloads`): the same idiom (and cadence) as
#: ``transcript_index._SCAN_YIELD_ROWS``, so a legacy journal's fold never holds
#: the GIL for its whole length against an in-flight open.
_FORWARD_FOLD_YIELD_LINES = 512


def _forward_payloads(directory: Path, *, read_only: bool = False) -> Iterable[dict[str, Any]]:
    """Every custom payload in the journal, oldest first — the original scan.

    Kept because it is the answer for a journal that holds no valid
    ``version == 2`` row at all (the backward scan settles all but 103 of the
    operator's 5,527 transcripts; re-counted by the whole-store differential,
    which is also where this fold's equality with the scan is checked): those
    predate v2 writers, so their selection can come from a legacy
    row OR from a `frontend_state_checkpoint_v1` row that is NEWER than it, and
    only a fold over the whole file settles which. Costs exactly what it always
    cost, on exactly the population that has always paid it.

    The SAME rows are what :func:`refused_decision_only_selection` needs, which
    is why the two readers are stated together rather than each growing its own
    idea of which rows count — that reader walks them BACKWARD instead (it runs on
    exactly the journals whose fold here is expensive), and this is the shape it
    must stay in step with.

    THE LOOP YIELDS THE GIL PERIODICALLY: it JSON-decodes custom rows back to
    back on a worker thread of the serving process (the cold-open
    ``model_synthesis`` phase), and a whole-journal fold there starves an
    in-flight open's worker exactly as an unchunked scan would. CPython releases
    the GIL on ``time.sleep``, so a zero-length sleep every
    ``_FORWARD_FOLD_YIELD_LINES`` lines gives the loop its turn; the rows, their
    order and the fold are unchanged.
    """
    path = _journal_for_read(directory, read_only=read_only)
    if path is None:
        return
    try:
        with path.open(encoding="utf-8") as handle:
            for line_idx, line in enumerate(handle):
                if line_idx and line_idx % _FORWARD_FOLD_YIELD_LINES == 0:
                    time.sleep(0)
                # Large transcripts mostly contain messages. Do not parse
                # their payloads just to recover a two-field selector.
                if '"custom_type"' not in line:
                    continue
                try:
                    row = json.loads(line)
                except (ValueError, TypeError):
                    continue
                if (
                    isinstance(row, dict)
                    and row.get("type") == "custom"
                    and isinstance(row.get("payload"), dict)
                ):
                    yield row["payload"]
    except (OSError, UnicodeError):
        return


def _settled_selection(directory: Path, *, read_only: bool = False) -> StoredModelSelection | None:
    """The newest VALID ``version == 2`` row's selection, found from EOF.

    WHY BACKWARD, and why it is exact. :func:`selection_from_payloads` folds
    rows oldest-first, and the fold has one property that makes reading it from
    the end unnecessary: **a valid v2 row resets ``unusable`` and replaces
    ``authoritative``**, and the result is ``authoritative or legacy`` — so
    once ANY valid v2 row exists, the answer is the NEWEST one of them and
    ``legacy`` (every version-less row, and every
    ``frontend_state_checkpoint_v1`` row, which is what a legacy writer
    journalled its switches through) is discarded outright. Everything BELOW
    that row cannot change either field any more:

    - ``authoritative`` — only another valid v2 row above the settled one
      replaces it, and there is none by construction;
    - ``recovered`` — set only by a row at or above the settled one, because
      every valid v2 row clears it and only an INVALID v2 row, or a
      version-less row seen while no v2 row has been read, can raise it. The
      second case cannot arise above a settled v2 row.

    So the scan walks toward the head one chunk at a time, stops at the first
    valid v2 row, and reports ``recovered`` from the invalid v2 rows it passed
    on the way. Rows below the settled one are never read, which is the whole
    saving: the forward fold JSON-decodes every ``"custom_type"`` row in the
    file — 3,416 of 21,600 rows / 185 MB of the operator's 262 MB journal, of
    which 243 ``frontend_state_checkpoint_v1`` rows alone are 947 ms — to
    recover two fields it then throws away. Measured on that journal:
    1,244 ms -> 16.9 ms.

    ``None`` means NO valid v2 row was found, i.e. the case the fold alone can
    answer; the caller then runs it. That fallback is not a shortcut: it is the
    population (pre-v2 transcripts) whose answer genuinely depends on rows
    below the newest v2 one, and it keeps today's cost exactly.

    ONE NAMED DIVERGENCE, and it only reaches a journal no writer produces:
    rows are decoded with ``errors="replace"``, as the module's sibling
    backward readers (``read_transcript_page``, ``read_latest_custom_entry``)
    already do. :func:`_forward_payloads` decodes strictly, so a journal with
    an invalid byte raises out of ``read_text``/iteration and its fold ends at
    the corruption — silently answering from the prefix above it. This scan
    answers from the newest valid v2 row instead, in the same direction those
    two readers chose, and a malformed row is still skipped individually.
    Journals this build writes cannot contain such a byte: every append encodes
    the whole row before writing it.
    """
    path = _journal_for_read(directory, read_only=read_only)
    if path is None:
        return None
    try:
        handle = path.open("rb")
    except OSError:
        return None
    with handle:
        handle.seek(0, os.SEEK_END)
        size = handle.tell()
        unusable = False
        # Candidate rows, newest first (see _selection_candidate_rows): the
        # raw-byte scan that replaces the per-line spelling loop without moving
        # the answer. The forward fold stays broad: it folds checkpoints.
        for raw in _selection_candidate_rows(handle, size):
            if not _may_be_selection_row(raw):
                continue
            try:
                row = json.loads(raw.decode("utf-8", errors="replace"))
            except (ValueError, TypeError):
                continue
            if not isinstance(row, dict) or row.get("type") != "custom":
                continue
            payload = row.get("payload")
            if not isinstance(payload, dict):
                continue
            if payload.get("custom_type") != SELECTED_MODEL_CUSTOM_TYPE:
                continue
            details = payload.get("details")
            # ``details`` that is not a mapping is skipped by the fold too
            # (``selection_from_payloads``'s first test), and a version
            # that is neither 2 nor absent is neither authoritative nor
            # legacy there, so it cannot raise ``recovered`` either.
            if not isinstance(details, dict):
                continue
            if details.get("version") != SELECTION_VERSION:
                continue
            selected = _selection(
                details.get("selector"),
                details.get("effort"),
                authoritative=True,
                boot=details.get("boot"),
                fast=details.get("fast"),
                auth_route_default=details.get("auth_route_default"),
            )
            if selected is not None:
                return replace(selected, recovered=unusable)
            # A version-2 row whose selector is unusable: the fold records
            # this as `recovered`, clears it again if a NEWER valid v2 row
            # is read, and keeps looking back otherwise — which is exactly
            # what this flag does on the way toward the head.
            unusable = True
    return None


def _journal_for_read(directory: Path, *, read_only: bool = False) -> Path | None:
    """A readable journal for ``directory``, archive included, or ``None``.

    THE RESOLVER, so a resumed session keeps the model its journal names: a
    compressed session stores its selector rows inside the archive, and reading
    the plain name would answer "no stored selection" and silently resume on the
    configured hosting instead. Every reader below opens the path this returns,
    and the memo keys stat it — so the cache stays keyed on the bytes actually
    read.

    ``read_only`` is ``transcript_for_read``'s: a caller that only DISPLAYS the
    selection (the phone's session listing) must never fall through to the
    in-place restore when the cache copy cannot be made, so it gets ``None``
    ("no stored selection") instead of a re-inflated session.
    """
    from local_operator.session import compression

    try:
        return compression.transcript_for_read(directory, read_only=read_only)
    except (OSError, compression.ArchiveError):
        return None


def _memoised(
    memo: "OrderedDict[str, tuple[tuple[int, int, int, int], Any]]",
    path: Path,
    compute: Callable[[], Any],
) -> Any:
    """``compute()``'s answer for the journal at ``path``, revalidated with ONE
    stat per call and served from ``memo`` while that stat is unchanged.

    A journal that cannot be STAT'D is never cached: there is no key to
    revalidate, and recomputing costs one failed open. A compute that RAISES is
    never cached either — the exception propagates untouched and the next call
    recomputes — so a transient read failure cannot freeze an answer under the
    file's bytes (the direction ``session_uses_test_hosting`` documents for its
    walk). What IS cached, deliberately: a ``None``, found or folded.
    """
    stat_key: tuple[int, int, int, int] | None = None
    try:
        info = path.stat()
    except OSError:
        pass
    else:
        stat_key = (info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
    key = str(path)
    if stat_key is not None:
        with _SELECTION_MEMO_GUARD:
            entry = memo.get(key)
            if entry is not None and entry[0] == stat_key:
                memo.move_to_end(key)
                return entry[1]
    value = compute()
    if stat_key is not None:
        with _SELECTION_MEMO_GUARD:
            memo[key] = (stat_key, value)
            memo.move_to_end(key)
            while len(memo) > _SELECTION_MEMO_MAX:
                memo.popitem(last=False)
    return value


def read_model_selection(
    directory: Path, *, read_only: bool = False
) -> StoredModelSelection | None:
    """Read only identity rows without loading message attachments or history.

    The settle scan first (see :func:`_settled_selection`), then today's fold
    over the whole journal when the scan found no valid ``version == 2`` row.
    The two paths are provably equal (see that function's note), and the second
    one is the unchanged original code path rather than a re-derivation of it.

    This is the SHARED resolver — the cold desktop open
    (``cold_model.resolve_conversation_model``), ``draft_birth_selection`` on
    the desktop's own read path, and the CLI's /resume all call it — so the
    signature, the return type and the answers are load-bearing for callers
    rather than free to change. The memo does not move any of the three: while
    the journal's stat key is unchanged the previous answer is served, and
    otherwise the read below recomputes exactly what it always computed.

    THE MEMO IS WHY THIS IS A WRAPPER: the walk behind it is the per-OPEN cost
    this module's audit measured (see ``_SELECTION_MEMO``'s comment).

    ``read_only=True`` is the DISPLAY-ONLY variant (see :func:`_journal_for_read`):
    every journal resolution below refuses the in-place restore, so a compressed
    session whose cache copy cannot be made answers ``None`` and stays
    compressed. It shares the memo: the key is the stat of the same bytes either
    way, so the two variants cannot disagree about one journal version.
    """
    return _memoised(
        _SELECTION_MEMO,
        _journal_for_read(directory, read_only=read_only) or (directory / "transcript.jsonl"),
        lambda: _read_selection(directory, read_only=read_only),
    )


def read_selection_reading(directory: Path) -> SelectionReading:
    """:func:`read_model_selection`, as a :class:`SelectionReading` with its source.

    The SAME read (memo included), bracketed by two stats of the physical source.
    An archive is deliberately never a ``source``: the cold record that persists
    readings refuses archived journals outright (``cold_metadata._journal_still_at``),
    and the archive's read path materialises a cache copy whose stat is not the
    archive's, so no single tuple honestly names the bytes that were read.
    """
    from local_operator.session import compression

    def stat_key() -> tuple[int, int, int, int] | None:
        path, codec = compression.transcript_source(Path(directory))
        if codec is not None:
            return None
        try:
            info = path.stat()
        except OSError:
            return None
        return (info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)

    rules = selection_rules_fingerprint()
    before = stat_key()
    selection = read_model_selection(directory)
    after = stat_key()
    return SelectionReading(selection, rules, before if before == after else None)


def _read_selection(directory: Path, *, read_only: bool = False) -> StoredModelSelection | None:
    """Read source evidence, falling back to the unchanged settle/fold scans.

    The ledger is registry-independent: re-run the same fold so removed or
    reclassified providers, recovery flags and legacy birth provenance retain
    exactly their current meaning. Readers never create or repair the sidecar.

    THREE RECORDS, in order of what each costs:

    * the watermark memo (:func:`tail_anchor.read_settled_selection_payloads`) —
      the payloads from the newest ``version == 2`` row onward, which answers
      for an unchanged journal with one stat and for an appended one by reading
      only the appended bytes. Accepted ONLY when its fold is ``authoritative``:
      that is the proof the memo holds a valid v2 row, and once one exists the
      fold over the rows from it onward equals the fold over the whole journal.
      A memo whose newest v2 row THIS build's registry refuses folds to a legacy
      row or to nothing — not the answer — so the exact path below still runs.
      The ``read_only`` variant asks for today's exact path (display-only callers
      never take the memo). It is asked FIRST because on an unchanged journal
      it costs one stat and no journal read, where the ledger below still reads
      the boundary row to pin its digest;
    * the selection ledger (:func:`tail_anchor.read_selection_payloads`) — every
      selection payload from BOF, trusted only for the exact generation it was
      written for;
    * the settle scan and the forward fold, unchanged.
    """
    from local_operator.session.tail_anchor import (
        read_selection_payloads,
        read_settled_selection_payloads,
    )

    if not read_only:
        memo = read_settled_selection_payloads(directory)
        if memo is not None:
            settled = selection_from_payloads(memo)
            if settled is not None and settled.authoritative:
                return settled
    payloads = read_selection_payloads(directory)
    if payloads is not None:
        return selection_from_payloads(payloads)
    settled = _settled_selection(directory, read_only=read_only)
    if settled is not None:
        return settled
    return selection_from_payloads(_forward_payloads(directory, read_only=read_only))


def refused_decision_only_selection(directory: Path) -> str | None:
    """The provider id of a stored selection this build refuses to run as chat.

    WHY a second reader instead of a flag on the result: the row is refused by
    ``_selection`` (see the decision-only branch there), so it never reaches a
    caller as a ``StoredModelSelection`` — and the refusal still deserves to be
    EXPLAINED, because the alternative a resolver has without it is to fall
    through to the configured hosting and resume the conversation on a model its
    own journal never named. This answers the one question the resolver cannot ask
    of the row itself: "was there a stored identity, and did THIS build refuse it
    for being un-chattable?" The message it feeds names the provider and ``/model``.
    It must answer for BOTH flag classes the validator refuses — decision-only and
    speech-only — because the resolver's fallback is identical for the two: a probe
    wired to one flag would let the other resume silently onto the configured
    hosting, the exact outcome this reader exists to prevent (agent review round 1,
    R1-3).

    BACKWARD, like :func:`_settled_selection`, and for the same reason: this runs
    only on the journals whose forward fold is expensive (the resolver has already
    failed to find a usable row), so walking them forward again would re-introduce
    the very cost that scan exists to remove. It stops at the newest
    ``version == 2`` selector row, which is the row the fold would have settled on.

    Only a v2 row is inspected, and that is a claim about the population rather
    than a shortcut: a selector naming a decision-only or speech-only provider can
    only have been WRITTEN by a build that already shipped that provider — every
    writer today journals v2 — while a hand-edited version-less row still cannot
    become a selection at all (``_selection`` refuses it too), so the only thing
    lost on that path is the named explanation, never the refusal itself.

    MEMOISED like :func:`read_model_selection`, on its own answer key: this
    call runs exactly when the resolver above is about to explain a stored
    refusal on a session OPEN, so it rides the same measured per-open walk (see
    ``_SELECTION_MEMO``).
    """
    return _memoised(
        _SELECTION_REFUSAL_MEMO,
        _journal_for_read(directory) or (directory / "transcript.jsonl"),
        lambda: _read_refusal(directory),
    )


def _read_refusal(directory: Path) -> str | None:
    """The uncached read behind :func:`refused_decision_only_selection`."""
    from local_operator.providers.registry import (
        is_decision_only,
        is_media_only,
        is_speech_only,
    )

    path = _journal_for_read(directory)
    if path is None:
        return None
    try:
        handle = path.open("rb")
    except OSError:
        return None
    with handle:
        handle.seek(0, os.SEEK_END)
        size = handle.tell()
        # In step with _settled_selection: the same rows, the same filter, and the
        # same raw-byte candidate scan (_selection_candidate_rows).
        for raw in _selection_candidate_rows(handle, size):
            if not _may_be_selection_row(raw):
                continue
            try:
                row = json.loads(raw.decode("utf-8", errors="replace"))
            except (ValueError, TypeError):
                continue
            if not isinstance(row, dict) or row.get("type") != "custom":
                continue
            payload = row.get("payload")
            if not isinstance(payload, dict):
                continue
            if payload.get("custom_type") != SELECTED_MODEL_CUSTOM_TYPE:
                continue
            details = payload.get("details")
            if not isinstance(details, dict) or details.get("version") != SELECTION_VERSION:
                continue
            selector = details.get("selector")
            if not isinstance(selector, str) or "/" not in selector:
                # The newest v2 row is settled but unreadable, so the fold would
                # have kept looking below it and any name here would be a guess.
                return None
            provider = selector.split("/", 1)[0]
            refused = (
                is_decision_only(provider) or is_speech_only(provider) or is_media_only(provider)
            )
            return provider if provider and refused else None
    return None


def session_uses_test_hosting(directory: Path) -> bool:
    """Whether this session's journal says it is CURRENTLY on the TEST hosting.

    WHY A SECOND READER, given the process-wide kill switch in
    ``tui.notify.suppress_notifications_for_process``: the switch silences the
    process that RAN the mock, and a store outlives that process. A QA rig's
    scratch store keeps its mock conversations, and every other reader of that
    store — the machine-wide desktop feed, a bridge attached by the desktop
    app, an operator's TUI looking at a per-rig config dir — would still
    compose a banner whose body is a snippet of the session's last assistant
    line, which for a mock session is always "Hello from the mock provider!".
    That sentence on a lock screen is the reported symptom, and the mock exists
    only for tests, so a stored session that is on it must not be announced.

    THE NEWEST SELECTION WINS, which is the same rule every other reader of
    this journal follows (:func:`read_model_selection`): a conversation that
    switched onto the mock is a test surface from that point, and one that
    switched off it is a real session again — for the store's benefit, since
    the process that ran the mock has already silenced itself.

    IT IS NOT CHEAP, which this docstring used to claim. The backward scan is
    bounded by the NEWEST ``version == 2`` row, so a journal whose row is near
    the tail answers in **0.6 ms** — but a journal with no valid v2 row, or one
    written near the boot end, walks the whole file. Measured here (2026-09-19):
    a 63.5 MB synthetic journal answers in 0.6 ms with the row at the tail and
    **121-135 ms** with it at the boot end or absent, and the operator's real
    store costs 57 ms / **745 ms** / 94 ms for its three largest journals
    (265 / 108 / 80 MB). The callers ask once per CANDIDATE ROW PER TICK, so
    the old "cheap, by construction" claim was wrong in exactly the shape that
    matters: a serve backend doing this inline stalls its own event loop, and
    a TUI doing it on the loop drops frames.

    SO IT IS MEMOISED, on the journal's own ``(st_mtime_ns, st_size)`` — the
    same key and the same argument ``resume.py`` makes for its ``origin.json``
    verdict cache: a verdict read out of a file whose bytes and timestamp are
    unchanged cannot differ from the next read of it. The key is the whole
    truth about that claim, and it is worth being exact about what it covers:
    every writer in this codebase moves the SIZE — a journal grows by appending,
    and the only path that preserves an mtime is
    ``transcript.Transcript._restore_mtime`` on a bookkeeping batch, which is
    restoring the clock for a write that already grew the file. That path also
    cannot restore ``st_mtime_ns`` EXACTLY — ``os.utime`` takes float seconds,
    and the residual is sub-microsecond and of EITHER SIGN (measured at -97…+84
    ns across ten files, -53 ns on the first) — so such an append re-scans once.
    That is harmless, and not something to "fix" by making the restore precise:
    the size half of the key has already invalidated the entry, and a key that
    leaned on a precision-lossy mtime would be the weaker one. A hypothetical
    EXTERNAL writer that rewrote the journal in place to the same byte length
    AND restored the mtime to the nanosecond would serve a stale verdict; no
    writer in this repository can do that, and the readers here are one
    process's caches rather than a source of truth.

    A steady poll therefore pays a ``stat`` per row (~0 ms) and re-scans only
    when the journal actually changed. The cache is per-process and bounded
    (:data:`_HOSTING_VERDICT_CACHE_MAX`), because both readers are long-lived
    and nothing here is a source of truth.

    THREE THINGS ARE NEVER CACHED, for the reason ``resume.py`` gives for not
    caching an unreadable marker: they describe the MOMENT rather than the file.

    * A MISSING journal, and one that exists but cannot be OPENED — a store
      mid-write, an unmounted volume, EMFILE under descriptor pressure. Both
      answer ``False`` (the tolerant direction below) and are re-derived next
      time.
    * A WALK THAT RAISED. The failure can land after the file opened — an
      ``OSError(24)`` on a read under descriptor pressure, a volume that goes
      away mid-scan — and memoising it would be the operator's banner back
      again: the verdict for that file is then stuck at ``False`` for as long
      as its bytes and timestamp stand, so a MOCK session stops being seen as
      one and banners (review round 2, R2-1). ``_read_test_hosting`` reports
      that case as ``None`` rather than as a bool, the caller answers ``False``
      without memoising, and the next tick re-walks.

    TOLERANT, AND FAILS TOWARD NOTIFYING. ``False`` for a missing, unreadable
    or selection-free journal, and for an unusable row. Two reasons that is the
    right direction: an unreadable transcript is not evidence of a test
    session, and silencing a REAL session's completion is a worse failure than
    bannering a test one — the operator's complaint is about noise, and a
    "fix" that also mutes real work would be its own bug report. A mock
    session written by any build in this release carries a v2 row (see
    :func:`Session._persist_selected_model`), so the version gate loses nothing
    in practice; a version-less legacy row is deliberately not enough to
    silence a session.

    ASYNC CALLERS MUST RUN IT OFF THE LOOP (``asyncio.to_thread``) on a cache
    miss, which is why :data:`_HOSTING_VERDICT_CACHE` exists to make the miss
    rare rather than to excuse it.

    A HARNESS MAY WAIVE THE WHOLE RULE for the length of a test, through
    :data:`ENV_ALLOW_TEST_HOSTING_NOTIFY` — read FIRST, so a waived process does
    not even stat the journal. This is the one seam the three legs share (the
    TUI observer, the machine-wide feed and the per-session bridge all ask this
    function), and it exists because the desktop legs can only be asserted end to
    end against a session the rule would otherwise suppress. It can only ever
    ENABLE: the process kill switch is still asked first by every leg, so a
    silenced process stays silent whether the escape is set or not.

    THE OTHER GATE MAY STILL DISAGREE, and cannot be made to here: a process
    that ran the mock stays silenced for life (``tui.notify.
    suppress_notifications_for_process``), so a session that switched OFF the
    mock answers ``False`` from this reader while that process's switch still
    says no. Every leg asks the switch first, so the safe answer wins; the
    asymmetry and why it is not reconciled are spelled out on that helper.
    """
    if test_hosting_rule_waived():
        # A harness exercising the notification path (see the constant): the rule
        # is waived for this process, so this answers "not a test session" — the
        # only direction the escape can move, and the kill switch still wins
        # because every leg asks it first.
        return False
    path = _journal_for_read(directory)
    if path is None:
        return False
    try:
        info = path.stat()
    except OSError:
        return False
    key = (info.st_mtime_ns, info.st_size)
    cached = _HOSTING_VERDICT_CACHE.get(directory)
    if cached is not None and cached[0] == key:
        return cached[1]
    # A journal that exists but cannot be opened is a MOMENT, not a verdict —
    # answered without caching, exactly as the docstring says.
    try:
        with path.open("rb"):
            pass
    except OSError:
        return False
    verdict = _read_test_hosting(directory)
    if verdict is None:
        # INDETERMINATE: the walk raised after the file opened. Answered the
        # tolerant direction WITHOUT memoising it, because the alternative is
        # the operator's banner back — a transient read failure memoised as
        # "not a test session" stays that way for as long as the journal's bytes
        # and timestamp stand, so a MOCK session stops being recognised as one
        # and banners (review round 2, R2-1: one injected `OSError(24)` did
        # exactly that). Nothing is lost by re-walking: the caller's own process
        # switch still applies, and the next tick re-derives this.
        return False
    if len(_HOSTING_VERDICT_CACHE) >= _HOSTING_VERDICT_CACHE_MAX:
        # Insertion-ordered, so the oldest insert is the first key: a plain FIFO
        # bound is enough here (the callers touch the same handful of rows every
        # tick, and a re-read costs one stat when an entry is evicted).
        _HOSTING_VERDICT_CACHE.pop(next(iter(_HOSTING_VERDICT_CACHE)))
    _HOSTING_VERDICT_CACHE[directory] = (key, verdict)
    return verdict


def _read_test_hosting(directory: Path) -> bool | None:
    """The uncached read behind :func:`session_uses_test_hosting`.

    ``None`` means INDETERMINATE — the journal could not be read at all, so this
    call cannot say whether the session is on the test hosting. The caller
    answers the tolerant direction and does NOT memoise it; the distinction is
    why this has three answers rather than two (see the caller's docstring).

    IT RE-OPENS THE JOURNAL ITSELF, and it is worth being exact about how far
    that reaches, because the descriptors here are three and not one: the
    caller's pre-open is #1, this reopen is #2, and ``_settled_selection``'s own
    open is #3. This reopen closes the #2 route — a descriptor that goes between
    the caller's check and this function, the EMFILE window QA round 3
    reproduced — so "the journal cannot be opened at all" is no longer answered
    as a verdict and memoised for the life of the file.

    WHAT REMAINS OPEN, stated rather than implied (QA round 4, Q5): if the
    WALK'S OWN open (#3) fails, ``_settled_selection`` still answers ``None`` —
    the same answer it gives for a journal that opens fine and has no v2 row —
    so that route is folded into the tolerant ``False`` and memoised. Closing it
    properly means changing that conflation in ``_settled_selection``, whose
    second caller (:func:`read_model_selection`) relies on ``None`` meaning
    "fall back to the fold": a small design change with two call sites to
    reconcile, deliberately not made here. What is honest about the current
    shape is that the wrong ANSWER is pre-existing in the parent module while
    the PERMANENCE is this PR's, which is why the route this reopen can close is
    closed and the one it cannot is named.

    The whole body is inside the ``try``: the import, the reopen, the walk and
    the provider lookup are one decision, and a raise from any of them is the
    same INDETERMINATE. Only the provider lookup is unreachable today (a pure
    dict lookup), but a guard that stops one statement short of the body it
    claims is the shape that silently stops being true.
    """
    try:
        from local_operator.providers.registry import is_mock_provider

        path = _journal_for_read(directory)
        if path is None:
            return None
        with path.open("rb"):
            pass
        settled = _settled_selection(directory)
        return settled is not None and is_mock_provider(settled.provider)
    except Exception:  # noqa: BLE001 — a banner decision never fails on a store read
        return None


def _reset_for_tests() -> None:
    """Drop both selection memos (test isolation; never called in production —
    the entries revalidate themselves through their stat keys, and the LRU
    bounds them)."""
    with _SELECTION_MEMO_GUARD:
        _SELECTION_MEMO.clear()
        _SELECTION_REFUSAL_MEMO.clear()
