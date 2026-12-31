"""Projects: a tracked workstream row, one JSON file per project.

WHY THIS EXISTS
---------------
Work regularly spans several sessions — parallel features, a migration, a
release train — and nothing durable in the harness names that stream or says
where it stands. A *project* is that row. It is deliberately **not** an agent,
not a schedule and not a second team: it is the operator's own metadata about a
workstream, stored beside the teams they authored. (A team's own ``project``
brief — ``teams/<id>/project.md`` — is a different thing that happens to share
the word; see ``guide://projects``.)

STORAGE
-------
``<config_dir>/projects/<id>.json`` — one small document per project, plus a
store-wide lock file ``<config_dir>/projects/.lock``. Writes are
read-modify-write under a bounded ``flock``, published by a temp-write +
``fsync`` + ``os.replace``, so a reader never sees a torn row and a crashed
writer leaves at most a temp file. Reads are lock-free: ``os.replace`` is
atomic, so a reader sees complete bytes of one revision. This is the deliberate
simplification of :mod:`local_operator.teams`: a project has no briefs, so it
needs no per-row directory or swap machinery — and the ``schema`` int in the
row is the hook if that ever changes.

THE LINK IS STORED ONE WAY. A linked session id lives in the project row's
``sessions`` list; the reverse ("which projects is this session in") is derived
by scanning loaded rows (:meth:`ProjectRegistry.projects_for_session`). A
linked session that no longer exists is MARked, never auto-removed: silent
mutation on a read path is the class of bug this store refuses.

THE WRITE GUARD. Reads are lenient (``extra="ignore"``), so an older build can
read a newer row. A build REFUSES TO MUTATE a row whose ``schema`` exceeds
:data:`PROJECT_SCHEMA` — that is the rule which makes any future additive
format change bump safely while an older build is still in the field.

THE VIEW IS ONE COMPOSITION. :func:`build_project_view` is the single reading
of "what state is each linked session in" (runtime records, durable session
files, and an optional in-process overlay), used by the tool, the desktop
route and the mobile daemon alike — no second derivation per surface.
"""

from __future__ import annotations

import errno
import io
import json
import logging
import math
import mimetypes
import os
import re
import secrets
import shutil
import stat as _stat
import tempfile
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterable, Iterator, Literal, NamedTuple, Sequence

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    ValidationError,
    field_validator,
    model_validator,
)

from local_operator import advisories
from local_operator.atomic_files import is_link
from local_operator.coordination_rekind import keep_rule
from local_operator.procstate import O_BINARY

logger = logging.getLogger(__name__)

#: The row format this build writes. A row whose ``schema`` is HIGHER than this
#: is readable but not mutable (see the module docstring): it was written by a
#: newer local-operator, and this build cannot promise to preserve fields it
#: does not know about. Schema 2 adds ``coordination_sessions`` (the
#: "filed by" provenance list) and the ``progress_refreshed_at/_by`` assertion
#: pair; the guard is what stops an older build's rewrite from silently
#: dropping either.
PROJECT_SCHEMA = 2

#: A project name is also a slash-command argument and an ``@project:<name>``
#: token, so it cannot contain spaces — the exact rule team names follow
#: (``teams._NAME_RE``).
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")

#: IDs are filesystem row addresses. ``uuid4().hex`` at write time; the shape
#: check mirrors ``validate_team_id`` so a transported or hand-edited row can
#: never point a path outside the store.
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")

#: Session ids are the UI contract's shape (``src/shared/desktop-contract.ts``),
#: which is also the transcript directory name the harness generates.
_SESSION_ID_RE = re.compile(r"^[a-f0-9]{12}$")
# Recognize the observed external writer's ID solely as display provenance.
# This is not a supported writer identity or a foreign-session link.
_ANTIGRAVITY_REPORTER_RE = re.compile(
    r"antigravity:[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}"
)

#: ``q4``, ``payments-v2`` — short, lowercase, no spaces: a tag is a filter key.
_TAG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,23}$")

#: Markdown prose describing the workstream; the surfaces RENDER it, not
#: dump it. Raised 240 -> 2000 (issue #1815): the tool schema and
#: guide://projects promised multi-paragraph markdown while this cap refused
#: the prose they invited, and the refusal was a bare pydantic sentence.
#: 2000 matches the sibling prose fields (teams, instruction-set
#: descriptions) and every render surface stays bounded without it: listing
#: rows clamp to PROJECT_ROW_CAP CELLS, the @project: snapshot trims with a
#: marker, detail pages scroll. An over-cap write from the tool is refused
#: with the submitted size and the remedy (project_tool._project_edit).
DESCRIPTION_MAX = 2000
PROGRESS_MAX = 1000
TAGS_MAX = 8
SESSIONS_MAX = 64
MILESTONES_MAX = 20
MILESTONE_NAME_MAX = 80
ESTIMATE_MAX = 1000.0

#: One cap for the ``owner``/``team`` attributions, at the milestone-name scale
#: (80): both are short single-line labels, and a value that would not fit one
#: line is refused rather than silently truncated into a name nobody wrote.
ATTRIBUTION_MAX = 80

#: The optional display ``title``: a short single-line name, the same scale as
#: the other one-line labels (80). Longer is refused rather than truncated.
TITLE_MAX = 80

#: Soft bound on the append-only history: an APPEND keeps the newest
#: ``UPDATES_MAX`` entries and drops the OLDEST TEXT-ONLY ones beyond it. Only
#: an append trims — a write that does not append (``link_session``, a status
#: edit) persists an over-cap list unchanged, and a read never shortens it at
#: all (see :func:`_coerce_updates`). An entry that carries attachments is
#: never dropped, so a stored list may exceed this by the number of
#: attachment-bearing entries — deliberately: the cap trims prose, it never
#: deletes evidence whose files are on disk.
UPDATES_MAX = 500

#: Attachments are COPIED into the store, so both the count per update and
#: each file's size are bounded: 10 files of at most 5 MB. Beyond either, the
#: update is refused rather than trimmed — a silently dropped file is evidence
#: the writer believes was kept.
ATTACHMENTS_MAX = 10
ATTACHMENT_MAX_BYTES = 5 * 1024 * 1024

#: Extensions classified at copy time; everything else is ``data`` (the kinds
#: renderers branch on, so the classification is stated once here). Audio and
#: video are distinct from ``data`` so a renderer can pick a player instead of
#: guessing from the suffix; rows written before these kinds existed keep
#: ``data`` and stay valid.
_IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg"})
_AUDIO_SUFFIXES = frozenset({".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac", ".opus"})
_VIDEO_SUFFIXES = frozenset({".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v"})
_ATTACHMENT_KINDS = frozenset({"image", "audio", "video"})


def _attachment_kind(suffix: str) -> Literal["image", "audio", "video", "data"]:
    """The stored ``kind`` for a copied file, derived only from its suffix."""
    if suffix in _IMAGE_SUFFIXES:
        return "image"
    if suffix in _AUDIO_SUFFIXES:
        return "audio"
    if suffix in _VIDEO_SUFFIXES:
        return "video"
    return "data"


#: How long a progress snippet stays "fresh" when the operator has not said
#: otherwise. The live threshold is the settings key ``projects.stale_after_hours``
#: (int hours, default 4, bounds 1–168), resolved in ONE place —
#: :func:`stale_after_s` — which :func:`progress_is_stale` reads, so the badge,
#: the tool rows, the store payloads, the completion check and the wake-trigger
#: snapshot can never disagree about the window: a work turn yielding within it
#: of the last report is not asked to re-report; anything older is. This
#: constant stays as the code's DEFAULT (the settings registry's row is pinned
#: against it by ``tests/unit/test_settings_io.py``), and only the LIVE statuses
#: (``planning``/``active``/``qa``/``validation`` — :data:`PROJECT_LIVE_STATUSES`)
#: are ever stale at all (see :func:`progress_is_stale`: settled rows never read
#: stale).
PROJECT_PROGRESS_STALE_S: float = 14400.0

#: The settings key that configures the window. Spelled once; the resolver
#: below is its only reader, and the settings registry row carries the same
#: spelling.
STALE_AFTER_HOURS_KEY = "projects.stale_after_hours"

#: ``config.yml`` mtime (ns) per config dir → the resolved window. Read inside
#: per-row loops, so this must not re-parse the config per call, while an edit
#: must still land "at the next computation" (the section's LIVE promise): one
#: stat per call, a re-read only when the file actually moved. Bounded because
#: tests and multi-root callers each mint a key.
_STALE_AFTER_CACHE: dict[str, tuple[int | None, float]] = {}

#: Registry mutation lock budget: a bounded waiter, so a dead peer can never
#: park a tool call forever (the ``teams`` constants' shape).
_LOCK_TIMEOUT_S = 10.0
_LOCK_RETRY_S = 0.01

#: Cap on rows loaded into one snapshot. This is a PAGE over a recency
#: ranking, NOT a visibility boundary: every addressed read (:meth:`get_project`,
#: :meth:`get_project_by_name`) and every addressed mutation falls through to
#: the row's own file, so a project past the page is still readable, findable by
#: name, updatable, linkable and deletable. The page exists because every
#: mutation re-reads the store under the lock, and a store with thousands of
#: rows is a runaway writer, not a workload.
#:
#: The number, measured on this host by `time.process_time` (CPU only, page
#: cache warm, median of five) over a copy of the operator's store — 546 rows,
#: 10.1 MB: a COLD load (fresh registry, empty parse cache) costs 176 ms and a
#: WARM one 5.8 ms, so the parse cache buys ~30x; the largest row (580 KB) is 2%
#: of the cold load, so the cost is per-row overhead, not one outlier. At ~0.32 ms
#: of CPU and ~23 KB resident per row, a page of 2000 bounds a cold load near
#: 0.6 s and ~46 MB, and a warm one to ~20 ms.
#:
#: The cap ranks by recency, so the rows a working store is actually using are
#: the ones a page of 2000 holds; the previous 500 with filename order cut an
#: arbitrary tail out permanently (the ordinal-502 incident: a valid, active
#: project never loaded).
_MAX_ROWS = 2000

#: Bounded LRU cap for full-detail ``Project`` rows (with complete ``updates``
#: and ``attachments``) cached on a ``lite=True`` :class:`ProjectRegistry`.
#: Keeps repeat detail opens instant without pinning thousands of update trees.
_FULL_DETAIL_CACHE_MAX = 16

ProjectStatus = Literal["planning", "active", "qa", "validation", "paused", "done", "archived"]
EstimateUnit = Literal["points", "days"]

#: The status lifecycle, in the order the guide teaches it: planning (RFC or
#: research) → active (implementation) → qa (review/QA/design/copy cycles) →
#: validation (deployed and being validated, observation and fix-forward
#: included) → done (fully validated: requirements closed, todos addressed,
#: milestones complete), with ``paused`` a side-state and ``archived`` the end
#: of the drawer. The model literal above is the ONE source; a test pins it to
#: this tuple so a word can never exist in one surface and not another.
PROJECT_STATUSES: tuple[str, ...] = (
    "planning",
    "active",
    "qa",
    "validation",
    "paused",
    "done",
    "archived",
)

#: The statuses that are WORK IN FLIGHT: only these can read stale. ``paused``,
#: ``done`` and ``archived`` are deliberate statements that the record is
#: settled — the guard in :func:`progress_is_stale` and the filter in
#: :func:`stale_projects_for_session` both read this ONE set, so a badge and
#: the completion check cannot disagree about which rows can nag.
PROJECT_LIVE_STATUSES: frozenset[str] = frozenset({"planning", "active", "qa", "validation"})


class ProjectRegistryLockTimeout(TimeoutError):
    """The bounded wait for the cross-process projects registry lock expired."""


class ProjectNameConflictError(ValueError):
    """A create or rename landed on a name that is already taken (case-insensitive).

    A ValueError subclass so every existing ``except ValueError`` arm keeps
    catching it — the tool renders the same sentence it always did — while the
    desktop route can map THIS subclass to its 409 without matching on prose:
    a duplicate name is a state conflict the client resolves differently from a
    malformed value (422).
    """


class TemporarySessionError(ValueError):
    """A session to link is a TEMPORARY chat (``session/temporary.py``).

    A project link is a promise to keep the conversation; a temporary chat is a
    promise to delete it, so the link is refused until the user keeps the chat.
    A ValueError so every existing ``except ValueError`` arm still answers; the
    desktop and relay routes map THIS subclass to 409 ``session_temporary``.
    The message is model-facing English (the ``project`` tool renders it; an
    allowed i18n exemption): the human surfaces use their keyed sentence.
    """

    code = "session_temporary"

    def __init__(self, session_id: str) -> None:
        self.session_id = session_id
        super().__init__(
            f"Session {session_id} is a temporary chat and can't be linked to a project "
            "until the user keeps it. Use `ask` to ask the user whether to keep it; "
            "do not retry."
        )


def _refuse_temporary_sessions(config_dir: Path, session_ids: Sequence[str]) -> None:
    """Raise :class:`TemporarySessionError` for the first marked id in ``session_ids``."""
    from local_operator.session.temporary import is_marked

    for session_id in session_ids:
        if is_marked(config_dir, session_id):
            raise TemporarySessionError(session_id)


class AmbiguousProjectNameError(ValueError):
    """A tool selector must identify one row, not the most recently edited one."""

    def __init__(self, matches: Sequence[Project]) -> None:
        # Only validated ids and recognized status words belong in a refusal.
        # Stored statuses are deliberately open-ended for forward compatibility.
        self.candidates = sorted(
            (row.id, row.status if row.status in PROJECT_STATUSES else "unknown") for row in matches
        )
        super().__init__(self.describe(str))

    def describe(self, render_id: Callable[[str], str]) -> str:
        candidates = ", ".join(f"{render_id(pid)} [{status}]" for pid, status in self.candidates)
        return f"ambiguous project name: {candidates}. Use an exact project id in name= instead."


class ProjectDoneGateError(ValueError):
    """``status='done'`` was refused because milestones are still incomplete.

    A ValueError subclass for the same reason as :class:`ProjectNameConflictError`:
    every existing ``except ValueError`` arm (the tool's, the routes' fallbacks)
    keeps catching it and renders the SAME sentence, while a route can map THIS
    class to its own machine code (``project_done_incomplete``) without matching
    on prose. The code matters because the remedy is a deliberate choice the
    client can offer — close anyway with ``force_done`` — which a generic
    ``project_invalid`` 422 gave it no way to tell apart from a malformed value.

    ``incomplete`` carries the milestone NAMES (store order) so a confirm
    dialog can list what it is about to close over; the message text is the
    exact pre-existing sentence (the tool receipts, tests and the desktop's
    refusal-copy matcher read it).
    """

    def __init__(self, message: str, incomplete: Sequence[str] = ()) -> None:
        super().__init__(message)
        self.incomplete: tuple[str, ...] = tuple(incomplete)


class ProjectSchemaGuardError(RuntimeError):
    """A mutation was refused because the row was written by a newer build.

    Reads stay lenient on purpose; only writes are guarded, so a future format
    change can ship without an older build silently rewriting a row into a
    shape it does not understand (see the module docstring).
    """


def validate_project_id(project_id: str) -> str:
    """Return an ID that is exactly one safe filesystem path segment."""
    candidate = project_id or ""
    if not _ID_RE.fullmatch(candidate) or candidate in {".", ".."}:
        raise ValueError(
            "project id must be 1-128 characters of letters, digits, dot, "
            "underscore or hyphen, start with a letter or digit, and contain no "
            "path separators"
        )
    return candidate


def validate_project_name(name: str) -> str:
    """Return a stripped, legal project name or raise ``ValueError``."""
    candidate = (name or "").strip()
    if not _NAME_RE.match(candidate):
        raise ValueError(
            "project name must be 1-64 characters of letters, digits, dot, "
            "underscore or hyphen, and cannot start with a hyphen"
        )
    return candidate


def _iso_date_or_none(value: object, label: str) -> str | None:
    """Canonical ``YYYY-MM-DD``, or ``None`` for "not set".

    An empty string reads as unset: a row that echoed a cleared form can carry
    ``""`` meaning exactly what absent means, and a strict reader would drop a
    whole project row over it. Anything else must parse as an ISO date — the
    field is day-granular by design, and a value that is not a date is a bug
    worth refusing rather than storing.
    """
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        parsed = date.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(f"{label} must be an ISO YYYY-MM-DD date") from exc
    return parsed.isoformat()


def _edit_date(value: str | None, label: str) -> str | None:
    """A date as the EDIT vocabulary spells it.

    Three states reach an update: absent (leave as it is), cleared (``""`` or
    an explicit ``null``), and a real date. The empty string must NOT collapse
    into ``None`` at this layer — ``None`` is what "the caller said nothing"
    looks like after ``model_dump`` — so this validator keeps ``""`` intact and
    only canonicalises real dates. The apply path maps both clear spellings to
    ``None``.
    """
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{label} must be an ISO YYYY-MM-DD date, or '' to clear it")
    text = value.strip()
    if not text:
        return ""
    return _iso_date_or_none(text, label)


def _validate_estimate(value: object) -> float | None:
    """One estimate bound, shared by the row and by every input model.

    ``0 < estimate <= ESTIMATE_MAX``, fractional allowed: the two vocabularies
    Linear itself offers (points, days) are both summable numbers, and a value
    that could be zero or negative could not be rendered on any view.
    """
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("estimate must be a number")
    number = float(value)
    if not (0.0 < number <= ESTIMATE_MAX):
        raise ValueError(f"estimate must be greater than 0 and at most {ESTIMATE_MAX:g}")
    return number


def _validate_milestone_name(value: str | None) -> str:
    """One milestone-name rule, shared by the row and by every input model."""
    candidate = (value or "").strip()
    if not candidate:
        raise ValueError("milestone name must not be empty")
    if len(candidate) > MILESTONE_NAME_MAX:
        raise ValueError(f"milestone name must be at most {MILESTONE_NAME_MAX} characters")
    return candidate


def _validate_tags(tags: list[str] | None) -> list[str]:
    values = list(tags or [])
    if len(values) > TAGS_MAX:
        raise ValueError(f"at most {TAGS_MAX} tags")
    for tag in values:
        if not isinstance(tag, str) or not _TAG_RE.match(tag):
            raise ValueError(
                f"tag {tag!r} must be 1-24 characters of lowercase letters, "
                "digits, underscore or hyphen, and cannot start with a hyphen"
            )
    return values


def _validate_sessions(sessions: list[str] | None) -> list[str]:
    values = list(sessions or [])
    if len(values) > SESSIONS_MAX:
        raise ValueError(f"at most {SESSIONS_MAX} linked sessions")
    for session_id in values:
        if not isinstance(session_id, str) or not _SESSION_ID_RE.fullmatch(session_id):
            raise ValueError(f"session id {session_id!r} is not a 12-character hex id")
    return values


def _attribution(value: str, label: str) -> str:
    """One attribution field: a session id, ``"operator"``, or ``""`` (unknown).

    Shared by the freshness pair's ``progress_reported_by`` and the assertion
    pair's ``progress_refreshed_by`` so the two can never accept different
    vocabularies — a checker name that the content side would refuse must be
    refused on the assertion side too.
    """
    candidate = (value or "").strip()
    if candidate in {"", "operator"} or _SESSION_ID_RE.fullmatch(candidate):
        return candidate
    raise ValueError(f"{label} must be a session id, 'operator', or ''")


def _short_text_or_none(value: object, label: str, cap: int) -> str | None:
    """One optional short-text field (``owner``/``team``/``title``), trimmed.

    Optional-not-defaulted is the contract: absent means UNKNOWN (``None``),
    never a placeholder string — a row written before these fields existed must
    read as unknown, and a cleared field returns to exactly that state rather
    than to ``""``. One rule, shared by the row and every input model, so the
    tool, the desktop route and the phone refuse the same values with the same
    sentence.
    """
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a string (or '' to clear it)")
    text = value.strip()
    if not text:
        return None
    if len(text) > cap:
        raise ValueError(f"{label} must be at most {cap} characters")
    return text


def validate_milestones(milestones: list[Any] | None) -> list["ProjectMilestone"]:
    """The ONE list validator, shared by the row and by every input model.

    One validator and two entry points is the design's rule (the ``todo``
    tool's ``init``/``add`` split is the precedent): the full-replace form and
    the surgical ``milestone`` op must refuse the same lists, or a bulk edit
    could smuggle what the surgical op rejects.
    """
    values: list[ProjectMilestone] = []
    for item in milestones or []:
        if isinstance(item, ProjectMilestone):
            values.append(item)
        else:
            values.append(ProjectMilestone.model_validate(item))
    if len(values) > MILESTONES_MAX:
        # The remedy clause is what makes the two cap refusals one shape: the
        # link cap names ``unlink`` (which the guide's housekeeping section
        # promises of BOTH), so a caller told "at most 20" without "remove one
        # first" is the inconsistent one. The removal verb differs because the
        # surfaces differ: ``unlink`` is a slash verb, milestone removal is the
        # tool's ``op='milestone' remove=true``.
        raise ValueError(
            f"at most {MILESTONES_MAX} milestones; remove one with op='milestone' "
            "remove=true first"
        )
    seen: set[str] = set()
    for milestone in values:
        key = milestone.name.casefold()
        if key in seen:
            raise ValueError(f"duplicate milestone name {milestone.name!r}")
        seen.add(key)
    return values


class ProjectMilestone(BaseModel):
    """One milestone: a name, a target date, and the completion date."""

    # The rationale that used to sit in the docstring above — milestone status
    # (completed / overdue / upcoming) is deliberately NOT stored but derived
    # at render from ``completed_at`` and ``target_date`` (derived, not
    # stored), so a stored status can never drift from the dates that
    # contradict it — moved to ``read tool://project`` in the slimming wave
    # (audit item 2). Pydantic copies this docstring into the emitted schema's
    # ``description``, so anything here rides EVERY request (the context-budget
    # ratchet measures it); the tool:// doc is the reader that needs the rule,
    # and the schema keeps only what the field list must say.

    model_config = ConfigDict(extra="ignore")

    name: str = Field(description="Short milestone name, unique per project.")
    target_date: str | None = Field(
        default=None, description="ISO YYYY-MM-DD the milestone is due, or null."
    )
    completed_at: str | None = Field(
        default=None, description="ISO YYYY-MM-DD the milestone was completed, or null."
    )

    @field_validator("name")
    @classmethod
    def _name(cls, value: str) -> str:
        return _validate_milestone_name(value)

    @field_validator("target_date")
    @classmethod
    def _target_date(cls, value: object) -> str | None:
        return _iso_date_or_none(value, "milestone target_date")

    @field_validator("completed_at")
    @classmethod
    def _completed_at(cls, value: object) -> str | None:
        return _iso_date_or_none(value, "milestone completed_at")


class ProjectAttachment(BaseModel):
    """One file copied into the store beside an update entry.

    The FILE lives under ``<projects root>/attachments/<project id>/`` —
    copied in when the entry is written, never referenced from its original
    location (a scratch directory gets reaped; the evidence must survive).
    ``kind`` is classified from the extension at copy time, ``bytes`` is the
    size then, and ``path`` is where the copy lives — the resolvable handle a
    renderer opens. A reader tolerates junk here exactly as it does for the
    history itself (see :func:`_coerce_attachment`).
    """

    model_config = ConfigDict(extra="ignore")

    name: str = Field(default="", description="Original file name, for display.")
    kind: Literal["image", "audio", "video", "data"] = Field(
        default="data",
        description="``image``, ``audio`` or ``video`` by extension; ``data`` otherwise.",
    )
    path: str = Field(default="", description="Where the COPY lives, resolvable.")
    bytes: int = Field(default=0, description="Size at copy time.")
    added_at: str = Field(default="", description="ISO-8601 UTC copy time.")


class ProjectUpdateEntry(BaseModel):
    """One append-only progress report — the project's history entry.

    ``at`` is ISO-8601 UTC, ``text`` is the report as written (markdown,
    trimmed like every string field), ``by`` names the reporter (a session id
    or agent label; ``""`` when unknown), and ``attachments`` holds the files
    copied beside it. The log is append-only, newest last, with
    :data:`UPDATES_MAX` as a SOFT bound: an append trims text-only entries past
    it and keeps every entry that carries attachments, so a stored list may be
    longer. Malformed or missing history reads as ``[]``.
    """

    model_config = ConfigDict(extra="ignore")

    at: str = ""
    text: str = ""
    by: str = ""
    attachments: list[ProjectAttachment] = Field(default_factory=list)


def _coerce_attachment(raw: dict[str, Any]) -> ProjectAttachment:
    """One attachment OBJECT from a stored row, tolerantly: junk degrades.

    Junk FIELDS degrade (an unknown ``kind`` reads ``data``, a non-numeric
    ``bytes`` reads ``0``); a non-object list item never reaches here —
    :func:`_coerce_updates` drops those, the same rule entries follow — so a
    bare string cannot become an empty attachment nobody can explain.
    """
    kind = str(raw.get("kind") or "").strip().lower()
    try:
        size = max(int(raw.get("bytes") or 0), 0)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        size = 0
    return ProjectAttachment(
        name=str(raw.get("name") or "").strip(),
        kind=kind if kind in _ATTACHMENT_KINDS else "data",  # type: ignore[arg-type]
        path=str(raw.get("path") or "").strip(),
        bytes=size,
        added_at=str(raw.get("added_at") or "").strip(),
    )


def _coerce_updates(value: object) -> list[ProjectUpdateEntry]:
    """The stored history, tolerantly: malformed or missing reads as ``[]``.

    No migration and no refusal: an entry that is not an object is dropped and
    fields that lost their shape degrade to their empty values, so a hand-edited
    row reads and the next write re-saves it clean.

    A READ NEVER SHORTENS HISTORY. The bound is a WRITE-side policy now
    (:data:`UPDATES_MAX`, and even there only text-only entries are dropped):
    slicing the oldest entries off here silently destroyed them on the next
    write, because the shortened list is what that write then persisted — and
    with them the attachments those entries described.
    The cost is accepted deliberately: a hand-written row with a six-figure
    entry count is parsed in full on every load, because truncating on read is
    exactly the evidence loss this policy removes (N1).
    """
    if not isinstance(value, list):
        return []
    entries: list[ProjectUpdateEntry] = []
    for item in value:
        if isinstance(item, ProjectUpdateEntry):
            # The in-process write path hands over already-validated entries
            # (``create_project``/``update_project`` build them); only rows
            # that came off DISK arrive as plain objects.
            entries.append(item)
            continue
        if not isinstance(item, dict):
            continue
        raw_attachments = item.get("attachments")
        attachments = [
            _coerce_attachment(attachment)
            for attachment in (raw_attachments if isinstance(raw_attachments, list) else [])
            if isinstance(attachment, dict)
        ][:ATTACHMENTS_MAX]
        entries.append(
            ProjectUpdateEntry(
                at=str(item.get("at") or "").strip(),
                text=str(item.get("text") or "").strip(),
                by=str(item.get("by") or "").strip(),
                attachments=attachments,
            )
        )
    return entries


def _refuse_done_if_incomplete(milestones: Sequence[ProjectMilestone]) -> None:
    """The ``done`` gate's one refusal: what is incomplete, and the way through.

    Setting ``status='done'`` promises the plan is finished — requirements
    closed, milestones complete. An incomplete milestone is exactly the
    contradiction the gate exists for, so the refusal NAMES them and carries
    the deliberate escape hatch (``force_done=true``) rather than letting a
    false statement through. A plan with no milestones has nothing to prove
    and closes normally: the gate blocks an unfinished plan, not a plan-less
    row. Raises :class:`ProjectDoneGateError` (a ``ValueError``) so every
    ``except ValueError`` arm (the tool, the routes) renders the same sentence
    while the routes can still map it to its own machine code.
    """
    incomplete = [milestone.name for milestone in milestones if milestone.completed_at is None]
    if not incomplete:
        return
    names = ", ".join(repr(name) for name in incomplete)
    raise ProjectDoneGateError(
        f"cannot set status 'done': {len(incomplete)} milestone"
        f"{'' if len(incomplete) == 1 else 's'} still incomplete ({names}) — "
        "complete them, or pass force_done=true to close with them open",
        incomplete,
    )


def closed_with_open_milestones(
    project: Project, *, force_done: bool, was_done: bool = False
) -> bool:
    """Did a ``force_done`` update leave ``project`` done with milestones open?

    The store records NOTHING about a forced close: the milestones stay open
    and no history line is written, so "this row was closed over open work" is
    only knowable at the moment of the call. This is the one definition of that
    moment, shared by the ``project`` tool's receipt and the desktop/relay
    PATCH response so no surface can claim a force the others would not:
    the flag was passed AND the resulting status is ``done`` AND something is
    still incomplete. ``force_done`` on any other status, or with nothing open,
    is a harmless no-op and answers False.

    ``was_done`` (the status BEFORE the call) narrows this to the TRANSITION:
    the PATCH answer's ``forced_done`` means "THIS call closed the project over
    open work", so a re-send, a double-click, or a progress-only edit that
    merely carries the flag on an already-closed row must answer False — a
    client toasting "closed with N open" off it would repeat the notice on every
    later edit. It defaults False so the ``project`` tool's receipt, which has
    always described the resulting state, is unchanged.
    """
    return (
        force_done
        and not was_done
        and project.status == "done"
        and any(milestone.completed_at is None for milestone in project.milestones)
    )


def milestone_status(
    milestone: ProjectMilestone, *, today: date | None = None
) -> Literal["completed", "overdue", "upcoming"]:
    """The milestone's status, DERIVED at render, never stored.

    ``today`` exists for tests; left ``None`` the basis is :func:`_local_today`
    — the SAME date ``completed_at`` is stamped from — so "overdue" and "done
    today" cannot disagree about which day it is. The rule itself lives in
    :func:`milestone_state`, shared with the JSON-row readers.
    """
    moment = today or _local_today()
    return milestone_state(milestone.completed_at, milestone.target_date, today=moment.isoformat())


def milestone_state(
    completed_at: str | None,
    target_date: str | None,
    *,
    today: str | None = None,
) -> Literal["completed", "overdue", "upcoming"]:
    """The derived milestone status from its two raw fields — model OR JSON row.

    One rule, two shapes: :func:`milestone_status` passes a model's fields and
    the terminal renderers pass a composed row's, so the status the tool
    reports and the colour a footer or timeline paints cannot disagree about
    one milestone. Malformed dates compare as text rather than raising: the
    store tolerates a bad row, so a reader of that row must too (a receipt is
    a keystroke path and a canvas is a frame — neither may crash).
    """
    if completed_at:
        return "completed"
    target = str(target_date or "")
    if not target:
        return "upcoming"
    moment = today or _today_iso()
    try:
        overdue = date.fromisoformat(target) < date.fromisoformat(moment)
    except ValueError:
        overdue = target < moment
    return "overdue" if overdue else "upcoming"


class _ProjectReadDegradation(NamedTuple):
    progress: Literal["truncated", "unavailable"] | None
    reporter: bool
    external_reporter: str | None


class Project(BaseModel):
    """One project row, as stored in ``<config_dir>/projects/<id>.json``.

    The field name in the file is ``schema`` (the alias on ``schema_version``):
    a field literally named ``schema`` shadows ``BaseModel``'s own attribute
    and pydantic warns at class definition, so the attribute is named and the
    wire spelling is carried by the alias. Dump with ``by_alias=True`` for disk
    or the wire.
    """

    model_config = ConfigDict(extra="ignore", populate_by_name=True, hide_input_in_errors=True)

    # Read metadata must never cross the persisted/project-view model_dump seam.
    _read_degradation: _ProjectReadDegradation | None = PrivateAttr(default=None)
    # Lite-listing projection flags: when loaded by a ``lite=True`` registry,
    # ``updates`` is omitted from the in-memory model to avoid retaining tens of
    # thousands of nested Pydantic BaseModels/sets, while ``_updates_search_text``
    # retains the compact joined prose so search ranking stays identical.
    _updates_omitted: bool = PrivateAttr(default=False)
    _updates_search_text: str = PrivateAttr(default="")
    _updates_count: int = PrivateAttr(default=0)

    @property
    def read_degradation(self) -> _ProjectReadDegradation | None:
        """Losses in the read projection, rendered only by explicit project detail."""
        return self._read_degradation

    schema_version: int = Field(
        default=PROJECT_SCHEMA,
        validation_alias="schema",
        serialization_alias="schema",
        description="Row format version; a higher value than this build knows refuses mutation.",
    )
    id: str = Field(description="uuid4 hex; also the row's file name.")
    name: str = Field(description="Unique (case-insensitive), 1-64 [A-Za-z0-9._-].")
    description: str = Field(default="", max_length=DESCRIPTION_MAX)
    #: Who owns the stream / which team manages it. Optional by design: absent
    #: means UNKNOWN (``None``), never a default string — a row written before
    #: these fields existed reads as unknown, and clearing returns the field to
    #: that state rather than to ``""``.
    owner: str | None = None
    team: str | None = None
    #: The DISPLAY name when it differs from the addressing key ``name``:
    #: listings show it first with the key as secondary. Optional by design —
    #: absent falls back to ``name`` on every surface (:func:`display_name`).
    title: str | None = None
    #: NOT typed as the strict ``ProjectStatus`` literal: a row written by a
    #: NEWER build must still LOAD (QA round 1, Q1) — the word is preserved
    #: verbatim and rendered everywhere (the board's leading column, a
    #: ``[? word]`` chip). The WRITE surfaces constrain the vocabulary instead
    #: (``ProjectEdit``, the tool params and the routes all type it
    #: ``ProjectStatus``), so an unknown word can never be SET — only carried
    #: through untouched.
    status: str = "active"
    progress: str = Field(default="", max_length=PROGRESS_MAX)
    progress_updated_at: float | None = None
    #: Session id, ``"operator"`` (a surface with no session), or ``""``.
    progress_reported_by: str = ""
    #: The ASSERTION pair: when a writer last checked that the recorded line
    #: still describes reality (an identical-normalized re-send, or the
    #: textless ``op='refresh'``), and who checked. Set by a refresh; CLEARED by
    #: the next append — the old assertion described superseded text. The
    #: content clock (``progress_updated_at``) never moves on a refresh: the
    #: badge keeps telling the truth about content age, while the assertion
    #: quiets the completion check for one window.
    progress_refreshed_at: float | None = None
    progress_refreshed_by: str = ""
    tags: list[str] = Field(default_factory=list)
    #: Sessions that WORK on the stream — the working set every liveness count
    #: and the completion check read.
    sessions: list[str] = Field(default_factory=list)
    #: Sessions that FILED the stream without working on it (the chief of
    #: staff's create-time auto-link lands here — see ``link_session``'s role).
    #: Provenance only: disjoint from ``sessions`` (the ``_links_disjoint``
    #: validator), never counted as a working link, never a liveness claim.
    coordination_sessions: list[str] = Field(default_factory=list)
    created_at: float = 0.0
    updated_at: float = 0.0
    # -- v2 planning fields (they shipped in schema 1; the schema-2 bump is the
    # coordination/refresh pair above) -----------------------------------------
    start_date: str | None = None
    target_date: str | None = None
    completed_at: str | None = None
    estimate: float | None = Field(default=None, description="0 < estimate <= 1000.")
    estimate_unit: EstimateUnit = "points"
    milestones: list[ProjectMilestone] = Field(default_factory=list)
    # -- slice 2: the append-only history (rides any schema; the coordination
    # bump above does not touch it) --------------------------------------------
    #: Every write of a NEW progress line appends one entry here (newest last;
    #: :data:`UPDATES_MAX` is a soft bound an append trims text-only entries
    #: past, never an entry that carries evidence); the freshness pair above
    #: remains the "current" pointer at its tail. Malformed history reads as
    #: ``[]`` — a broken log never costs the row (:func:`_coerce_updates`).
    updates: list[ProjectUpdateEntry] = Field(default_factory=list)

    @field_validator("id")
    @classmethod
    def _id(cls, value: str) -> str:
        return validate_project_id(value)

    @field_validator("updates", mode="before")
    @classmethod
    def _updates(cls, value: object) -> list[ProjectUpdateEntry]:
        # BEFORE-validation: the tolerance is about SHAPE (a list of objects),
        # which must be read before the nested models ever see it.
        return _coerce_updates(value)

    @field_validator("name")
    @classmethod
    def _name(cls, value: str) -> str:
        return validate_project_name(value)

    @field_validator("owner")
    @classmethod
    def _owner(cls, value: object) -> str | None:
        return _short_text_or_none(value, "owner", ATTRIBUTION_MAX)

    @field_validator("team")
    @classmethod
    def _team(cls, value: object) -> str | None:
        return _short_text_or_none(value, "team", ATTRIBUTION_MAX)

    @field_validator("title")
    @classmethod
    def _title(cls, value: object) -> str | None:
        return _short_text_or_none(value, "title", TITLE_MAX)

    @field_validator("tags")
    @classmethod
    def _tags(cls, value: list[str]) -> list[str]:
        return _validate_tags(value)

    @field_validator("sessions")
    @classmethod
    def _sessions(cls, value: list[str]) -> list[str]:
        return _validate_sessions(value)

    @field_validator("coordination_sessions")
    @classmethod
    def _coordination(cls, value: list[str]) -> list[str]:
        return _validate_sessions(value)

    @field_validator("progress_reported_by")
    @classmethod
    def _reported_by(cls, value: str) -> str:
        return _attribution(value, "progress_reported_by")

    @field_validator("progress_refreshed_by")
    @classmethod
    def _refreshed_by(cls, value: str) -> str:
        return _attribution(value, "progress_refreshed_by")

    @field_validator("start_date")
    @classmethod
    def _start_date(cls, value: object) -> str | None:
        return _iso_date_or_none(value, "start_date")

    @field_validator("target_date")
    @classmethod
    def _target_date(cls, value: object) -> str | None:
        return _iso_date_or_none(value, "target_date")

    @field_validator("completed_at")
    @classmethod
    def _completed_at(cls, value: object) -> str | None:
        return _iso_date_or_none(value, "completed_at")

    @field_validator("estimate")
    @classmethod
    def _estimate(cls, value: object) -> float | None:
        return _validate_estimate(value)

    @field_validator("milestones")
    @classmethod
    def _milestones(cls, value: list[Any]) -> list[ProjectMilestone]:
        return validate_milestones(value)

    @model_validator(mode="after")
    def _range_order(self) -> "Project":
        """An inverted range renders as nonsense, so it is refused at write.

        Clearing one side expresses "TBD", so only the both-set case is
        checked. Milestone dates are independent of this range on purpose (a
        milestone may deliberately sit outside it).
        """
        if self.start_date and self.target_date and self.target_date < self.start_date:
            raise ValueError("target_date cannot be before start_date")
        return self

    @model_validator(mode="after")
    def _links_disjoint(self) -> "Project":
        """The two link lists are one link set: an id sits in at most one of them.

        Disjointness is what makes every reader correct BY CONSTRUCTION — a
        reader of ``sessions`` counts working links and nothing else, and
        overlaps could otherwise smuggled a filing into a liveness count. The
        union is capped by the same discipline as a single list (the store's
        ``SESSIONS_MAX``), so ``link_session`` moving an id between lists can
        never grow past the cap.
        """
        overlap = sorted(set(self.sessions) & set(self.coordination_sessions))
        if overlap:
            raise ValueError(
                "a session link cannot be both working and coordination: " + ", ".join(overlap)
            )
        if len(self.sessions) + len(self.coordination_sessions) > SESSIONS_MAX:
            raise ValueError(
                f"a project holds at most {SESSIONS_MAX} session links across both "
                "working and coordination lists"
            )
        return self


def _extract_updates_search_text(raw_updates: object) -> str:
    """Compact joined update prose extracted without building nested Pydantic models."""
    if not isinstance(raw_updates, list):
        return ""
    parts: list[str] = []
    for item in raw_updates:
        if isinstance(item, dict):
            text = str(item.get("text") or "").strip()
            if text:
                parts.append(text)
        elif isinstance(item, ProjectUpdateEntry):
            text = item.text.strip()
            if text:
                parts.append(text)
    return " ".join(parts)


def _to_lite_project(project: Project) -> Project:
    """Project a full ``Project`` into a lite listing copy with ``updates=[]``."""
    if project._updates_omitted:
        return project
    search_text = _extract_updates_search_text(project.updates)
    updates_count = len(project.updates)
    lite_proj = project.model_copy(update={"updates": []})
    lite_proj._read_degradation = project._read_degradation
    lite_proj._updates_omitted = True
    lite_proj._updates_search_text = search_text
    lite_proj._updates_count = updates_count
    return lite_proj


def _build_by_session(projects: Iterable[Project]) -> dict[str, tuple[Project, ...]]:
    """Build an immutable ``session_id -> sorted tuple[Project, ...]`` index."""
    grouped: dict[str, list[Project]] = {}
    for project in projects:
        for sid in project.sessions:
            grouped.setdefault(sid, []).append(project)
        for sid in project.coordination_sessions:
            grouped.setdefault(sid, []).append(project)
    return {
        sid: tuple(sorted(items, key=lambda project: project.name.casefold()))
        for sid, items in grouped.items()
    }


def _validate_stored_project(data: dict[str, Any], *, lite: bool = False) -> Project:
    """Keep a usable read projection when only the current report is invalid.

    When ``lite=True``, omit ``updates`` during model validation and retain only
    their joined prose in ``_updates_search_text`` (with ``_updates_omitted=True``)
    so long-lived listing caches avoid retaining tens of thousands of nested
    ``ProjectUpdateEntry`` / ``ProjectAttachment`` models.
    """
    if lite:
        raw_updates = data.get("updates")
        search_text = _extract_updates_search_text(raw_updates)
        updates_count = len(raw_updates) if isinstance(raw_updates, list) else 0
        payload: dict[str, Any] = {**data, "updates": []}
    else:
        search_text = ""
        updates_count = 0
        payload = data
    try:
        project = Project.model_validate(payload)
        if lite:
            project._updates_omitted = True
            project._updates_search_text = search_text
            project._updates_count = updates_count
        return project
    except ValidationError as exc:
        fields = {error["loc"] for error in exc.errors(include_input=False)}
        if not fields or fields - {("progress",), ("progress_reported_by",)}:
            raise

    # Never infer identity from invalid data (or from the history tail, which
    # need not describe the current report). Validate again so a degraded field
    # cannot mask a failure in a row-level validator such as disjoint links.
    recovered = dict(payload)
    progress_issue: Literal["truncated", "unavailable"] | None = None
    if ("progress",) in fields:
        progress = payload.get("progress")
        if isinstance(progress, str):
            recovered["progress"] = progress[: PROGRESS_MAX - 1] + "…"
            progress_issue = "truncated"
        else:
            recovered["progress"] = ""
            progress_issue = "unavailable"
    reporter_issue = ("progress_reported_by",) in fields
    external_reporter = None
    if reporter_issue:
        reporter = payload.get("progress_reported_by")
        if isinstance(reporter, str) and _ANTIGRAVITY_REPORTER_RE.fullmatch(reporter):
            external_reporter = reporter
        recovered["progress_reported_by"] = ""
    project = Project.model_validate(recovered)
    project._read_degradation = _ProjectReadDegradation(
        progress_issue, reporter_issue, external_reporter
    )
    if lite:
        project._updates_omitted = True
        project._updates_search_text = search_text
        project._updates_count = updates_count
    return project


def _row_error_summary(exc: Exception) -> str:
    """Store warnings name the bad fields, never Pydantic inputs or values."""
    if isinstance(exc, ValidationError):
        return ", ".join(
            f"{'.'.join(map(str, error['loc'])) or 'row'} ({error['type']})"
            for error in exc.errors(include_input=False)
        )
    return type(exc).__name__


class ProjectEdit(BaseModel):
    """The fields one create/update call may set.

    ABSENT means "leave it as it is"; every mutation path reads
    ``model_fields_set`` rather than treating ``None`` as a value, so a caller
    can set one field without clobbering the others. Dates accept ``""``/``null``
    as an explicit clear (see :func:`_edit_date`), as do ``owner`` and ``team``;
    ``milestones`` replaces the whole list.
    """

    model_config = ConfigDict(extra="forbid")

    name: str | None = None
    description: str | None = Field(default=None, max_length=DESCRIPTION_MAX)
    owner: str | None = None
    team: str | None = None
    title: str | None = None
    status: ProjectStatus | None = None
    progress: str | None = Field(default=None, max_length=PROGRESS_MAX)
    tags: list[str] | None = None
    start_date: str | None = None
    target_date: str | None = None
    completed_at: str | None = None
    estimate: float | None = None
    estimate_unit: EstimateUnit | None = None
    milestones: list[ProjectMilestone] | None = None

    @field_validator("name")
    @classmethod
    def _name(cls, value: str | None) -> str | None:
        return None if value is None else validate_project_name(value)

    @field_validator("owner")
    @classmethod
    def _owner(cls, value: object) -> str | None:
        return _short_text_or_none(value, "owner", ATTRIBUTION_MAX)

    @field_validator("team")
    @classmethod
    def _team(cls, value: object) -> str | None:
        return _short_text_or_none(value, "team", ATTRIBUTION_MAX)

    @field_validator("title")
    @classmethod
    def _title(cls, value: object) -> str | None:
        return _short_text_or_none(value, "title", TITLE_MAX)

    @field_validator("tags")
    @classmethod
    def _tags(cls, value: list[str] | None) -> list[str] | None:
        return None if value is None else _validate_tags(value)

    @field_validator("start_date")
    @classmethod
    def _start_date(cls, value: str | None) -> str | None:
        return _edit_date(value, "start_date")

    @field_validator("target_date")
    @classmethod
    def _target_date(cls, value: str | None) -> str | None:
        return _edit_date(value, "target_date")

    @field_validator("completed_at")
    @classmethod
    def _completed_at(cls, value: str | None) -> str | None:
        return _edit_date(value, "completed_at")

    @field_validator("estimate")
    @classmethod
    def _estimate(cls, value: object) -> float | None:
        return _validate_estimate(value)

    @field_validator("milestones")
    @classmethod
    def _milestones(cls, value: list[Any] | None) -> list[ProjectMilestone] | None:
        return None if value is None else validate_milestones(value)


class MilestoneEdit(BaseModel):
    """The ``milestone`` op's arguments: add-or-update by name, or remove.

    ``target_date``'s ALIAS is the tri-state: absent (leave it), ``""``/null
    (clear it), or a date (set it) — the same vocabulary the full-replace list
    speaks, validated by the same function.
    """

    model_config = ConfigDict(extra="forbid")

    name: str = Field(description="Milestone name; a name that does not exist is added.")
    target_date: str | None = None
    completed: bool | None = Field(
        default=None,
        description="True sets completed_at to today, False clears it, null leaves it.",
    )
    remove: bool = False

    @field_validator("name")
    @classmethod
    def _name(cls, value: str) -> str:
        return _validate_milestone_name(value)

    @field_validator("target_date")
    @classmethod
    def _target_date(cls, value: str | None) -> str | None:
        return _edit_date(value, "milestone target_date")


class ProjectUpdate:
    """What one :meth:`ProjectRegistry.update_project` call did.

    ``changed`` is False when every supplied field already held the value the
    caller sent (the no-op the model is told about rather than a silent write);
    ``refreshed`` is True when the call recorded an assertion that a stored
    line still describes reality (an identical-normalized re-send of stale
    text, or ``refresh_project``) — no append, content clock unmoved.

    ``dropped`` counts TEXT-ONLY history entries the soft cap removed on this
    write (oldest first). It is never nonzero merely for holding a long list:
    an entry carrying attachments is never dropped, so a receipt that says
    "history trimmed" must be able to say what survived — the evidence did.
    """

    __slots__ = ("project", "changed", "refreshed", "dropped")

    def __init__(
        self, project: Project, *, changed: bool, refreshed: bool, dropped: int = 0
    ) -> None:
        self.project = project
        self.changed = changed
        self.refreshed = refreshed
        self.dropped = dropped


class MilestoneUpdate:
    """What one :meth:`ProjectRegistry.set_milestone_with_progress` call did.

    ``action`` is ``"added"``, ``"updated"``, ``"removed"`` or ``"unchanged"``
    for the milestone edit itself; ``progress_changed``, ``progress_refreshed``
    and ``dropped`` report the atomic progress/attachment update that rode the
    same store lock acquisition.
    """

    __slots__ = ("project", "action", "progress_changed", "progress_refreshed", "dropped")

    def __init__(
        self,
        project: Project,
        *,
        action: str,
        progress_changed: bool = False,
        progress_refreshed: bool = False,
        dropped: int = 0,
    ) -> None:
        self.project = project
        self.action = action
        self.progress_changed = progress_changed
        self.progress_refreshed = progress_refreshed
        self.dropped = dropped


def stale_after_s(config_dir: Path | str | None = None) -> float:
    """The configured staleness window, in SECONDS.

    THE single reader of ``projects.stale_after_hours`` (int hours, default
    :data:`PROJECT_PROGRESS_STALE_S` worth of hours, bounds 1–168 enforced by
    the settings registry). Every staleness consumer — the badge, the tool
    rows, the store payloads, the completion check and the wake trigger's
    snapshot — resolves through :func:`progress_is_stale` and here, so they
    cannot disagree about the number; the wake-trigger side evaluates against
    the same key through the trigger settings snapshot.

    Never raises: an unreadable config, an unregistered key or a malformed
    value falls back to :data:`PROJECT_PROGRESS_STALE_S`. Cached per config dir
    by the config file's mtime — the read sits inside per-row loops and must
    not re-parse the config per call, while an edit must still land at the
    next computation. One stat per call is the price of that promise.
    """
    try:
        from local_operator.paths import config_dir as resolve_config_dir

        root = Path(config_dir) if config_dir is not None else resolve_config_dir()
        key = str(root)
        try:
            mtime: int | None = (root / "config.yml").stat().st_mtime_ns
        except OSError:
            mtime = None
        cached = _STALE_AFTER_CACHE.get(key)
        if cached is not None and cached[0] == mtime:
            return cached[1]
        value = PROJECT_PROGRESS_STALE_S
        if mtime is not None:
            # Only when a config file EXISTS: constructing a ConfigManager on
            # a directory whose config.yml is absent would create the
            # directory, and a read path must stay a read path. The registry
            # reads the value through the same reader the settings page uses,
            # so a hand-rolled YAML scan cannot silently disagree with it.
            from local_operator import settings_io
            from local_operator.config import ConfigManager

            setting = settings_io.resolve_key(STALE_AFTER_HOURS_KEY)
            if setting is not None:
                hours = settings_io.read_setting(ConfigManager(config_dir=root), setting)
                if isinstance(hours, (int, float)) and not isinstance(hours, bool) and hours > 0:
                    value = float(hours) * 3600.0
        if len(_STALE_AFTER_CACHE) > 16:
            _STALE_AFTER_CACHE.clear()
        _STALE_AFTER_CACHE[key] = (mtime, value)
        return value
    except Exception:  # noqa: BLE001 — a read path must never raise on its config
        logger.warning(
            "projects: could not read the staleness window; using the default", exc_info=True
        )
        return PROJECT_PROGRESS_STALE_S


def progress_is_stale(
    project: Project, *, now: float | None = None, window: float | None = None
) -> bool:
    """Whether the project's recorded progress needs refreshing.

    A report's content timestamp sets the clock. Without a report, the same
    CONFIGURED window (:func:`stale_after_s`, default
    :data:`PROJECT_PROGRESS_STALE_S`) runs from the original creation time.
    This gives a new project time to report without inventing a report or
    granting a new window on an edit or clear. Legacy rows without a known
    creation time have no grace. ``window`` is seconds — the default
    resolves through :func:`stale_after_s`; a caller holding a config dir
    resolves it once per payload and passes it down, so every row of one
    payload is measured against the same boundary.

    ONLY ``planning``, ``active``, ``qa`` AND ``validation`` RECORDS CAN READ
    STALE — the statuses that are work in flight. Paused, done and archived are
    deliberate statements that the record is settled — the same filter
    ``stale_projects_for_session`` applies before it can name a project — so a
    settled row's badge must not nag about a snippet that is simply old. The
    set lives in :data:`PROJECT_LIVE_STATUSES`, and the guard HERE, in the one
    derivation every payload renders, rather than in each surface.
    """
    if project.status not in PROJECT_LIVE_STATUSES:
        return False
    stamp = project.progress_updated_at if project.progress else None
    if stamp is None:
        # Zero is the persisted default for legacy rows with no creation time.
        if not project.created_at > 0:
            return True
        stamp = project.created_at
    moment = time.time() if now is None else now
    window_s = stale_after_s() if window is None else window
    return (moment - stamp) > window_s


def progress_asserted_within(
    project: Project, *, now: float | None = None, window: float | None = None
) -> bool:
    """Whether a refresh assertion is recent enough to quiet the completion check.

    THE nudge's assertion arm (P3): a writer that refreshed within the window
    has already acted on this record, so the reminder is retired for one
    window — while the operator-facing badge keeps reading the content clock's
    truth (two clocks, one name each: *content age* drives the badge and every
    summary, *assertion age* quiets the nudge). ``window`` defaults to the
    CONFIGURED window (:func:`stale_after_s`); the nudge passes the same
    resolved value staleness uses.
    """
    if project.progress_refreshed_at is None:
        return False
    moment = time.time() if now is None else now
    window_s = stale_after_s() if window is None else window
    return (moment - project.progress_refreshed_at) <= window_s


def _normalize_progress(text: str) -> str:
    """Normalized progress text for the refresh-vs-update classification.

    THE dedupe rule (P3): strip and collapse internal whitespace runs,
    case-SENSITIVE and punctuation-significant, so an exact-normalized re-send
    classifies as a refresh while everything else — including near-identical
    text — is an update that appends. There is deliberately NO similarity
    threshold: tiny edits flip meaning constantly (``QA 7/7`` vs ``QA 0/7``,
    ``merged as c9326d8`` vs ``merged as 0b2dc18``), and a threshold that
    swallows "(Refreshed …)" annotations swallows real outcomes too.
    """
    return " ".join((text or "").split())


def progress_date_text(updated_at: float | None) -> str | None:
    """The content clock as a LOCAL calendar day (``YYYY-MM-DD``), or ``None``.

    The day a reader sees in "no new content since <date>" / "the line still
    dates from <date>". Local because the stamp is a human-facing day (the
    same basis milestone derivation uses); ISO because that is the date
    vocabulary every other project field speaks.
    """
    if updated_at is None:
        return None
    return datetime.fromtimestamp(updated_at).date().isoformat()


def age_text(updated_at: float | None, *, now: float | None = None) -> str | None:
    """``3s``/``5m``/``2h``/``1d`` age of a raw stamp, or ``None``.

    The 90 s / 90 min / 48 h cut points live HERE — the one copy — and every
    surface imports this: :func:`reported_age` layers the ``progress`` guard on
    top for model callers, while the terminal renderers (which hold composed
    JSON rows, not ``Project`` objects) call it directly, and the row cap below
    travels with it (agent review round 1, F3/F4: the cut points and the caps
    had three copies whose comments each claimed canonicity).
    """
    if updated_at is None:
        return None
    moment = time.time() if now is None else now
    age = max(0.0, moment - updated_at)
    if age < 90:
        return f"{int(age)}s"
    if age < 5400:
        return f"{int(age // 60)}m"
    if age < 172800:
        return f"{int(age // 3600)}h"
    return f"{age / 86400:.0f}d"


#: One listing/receipt row stays scannable in a transcript. THE number, one
#: copy: the operator's listing (``slash_commands.project_listing_rows``) and
#: the model's listing (``tools/project_tool``) both import it, so the two
#: surfaces cannot truncate the same row at two different widths.
PROJECT_ROW_CAP = 160


def reported_age(project: Project, *, now: float | None = None) -> str | None:
    """``2h``-style age of the progress snippet, or ``None`` when none is stored.

    The caller composes the sentence, so one implementation of the age
    arithmetic serves the listing row, the ``show`` block, the update receipt
    and the completion-time reminder (``Session._project_reminder_text``)
    without any of them disagreeing about how old the snippet is. Lived in
    ``tools/project_tool.py`` until the completion check gained a fourth
    sentence to compose; it moved here with ``progress_is_stale`` for the same
    reason — the tool layer imports this module, never the other way round.
    The 90 s / 90 min / 48 h cut points themselves are :func:`age_text`'s,
    one copy for this and the JSON-row readers.
    """
    if not project.progress or project.progress_updated_at is None:
        return None
    return age_text(project.progress_updated_at, now=now)


def is_session_id(value: object) -> bool:
    """Is ``value`` shaped like a session id (the 12-hex UI contract)?

    Public because a RENDERER needs the answer too — the updates feed labels a
    reporter ``session <id>`` only when it is one, and an agent label otherwise
    — and reaching for the module's private ``_SESSION_ID_RE`` from another
    layer is a coupling nobody can change safely (agent review round 1, NIT-2).
    The shape itself stays defined HERE, beside the validator that enforces it.
    """
    return isinstance(value, str) and bool(_SESSION_ID_RE.fullmatch(value))


def _live_refresh_assertion(
    project: Project | Mapping[str, Any],
) -> tuple[float, float] | None:
    """``(refreshed_at, content_at)`` while the assertion is NEWER, else ``None``.

    "Live" is the one visibility rule the refresh annotation has: an assertion
    set before the line it describes was superseded (an append clears it, so
    this is a hand-edit guard as much as an invariant), and an assertion about
    no content at all paints nothing rather than a sentence without a date.
    Accepts the row model or its JSON dump, like :func:`display_name`.
    """
    if isinstance(project, Mapping):
        refreshed_at = project.get("progress_refreshed_at")
        updated_at = project.get("progress_updated_at")
    else:
        refreshed_at = project.progress_refreshed_at
        updated_at = project.progress_updated_at
    if refreshed_at is None or updated_at is None:
        return None
    if not isinstance(refreshed_at, (int, float)) or not isinstance(updated_at, (int, float)):
        return None
    if refreshed_at <= updated_at:
        return None
    return float(refreshed_at), float(updated_at)


def refreshed_age_text(
    project: Project | Mapping[str, Any], *, now: float | None = None
) -> str | None:
    """``1h``-style age of a live refresh assertion, or ``None``.

    The TOKEN every compact surface renders beside the content age ("the
    refreshed token beside the age"); the fuller :func:`refreshed_note` is the
    same fact as a sentence. Both read :func:`_live_refresh_assertion`, so a
    token and a sentence can never disagree about whether a refresh shows.
    """
    live = _live_refresh_assertion(project)
    if live is None:
        return None
    return age_text(live[0], now=now)


def refreshed_note(project: Project | Mapping[str, Any], *, now: float | None = None) -> str | None:
    """``refreshed 1h ago by session X — no new content since 2026-09-29``, or ``None``.

    THE operator-visible sentence for the assertion pair (P3 §4.3), shown only
    while the assertion is newer than the content. The by-clause follows the
    freshness pair's vocabulary: ``operator`` is named as such because a reader
    must not take it for a session id, and no checker reads as no clause at
    all.
    """
    live = _live_refresh_assertion(project)
    if live is None:
        return None
    age = age_text(live[0], now=now)
    if age is None:
        return None
    if isinstance(project, Mapping):
        checked_by = project.get("progress_refreshed_by") or ""
    else:
        checked_by = project.progress_refreshed_by or ""
    if checked_by == "operator":
        who = " by operator"
    elif checked_by:
        who = f" by session {checked_by}"
    else:
        who = ""
    return f"refreshed {age} ago{who} — no new content since {progress_date_text(live[1])}"


def display_name(project: Project | Mapping[str, Any]) -> str:
    """The human-facing name: the display ``title`` when set, else ``name``.

    THE fallback rule, here so every surface falls back the same way — the
    tool's rows and receipts, the terminal listing, the TUI canvases and
    footers. Accepts the row model or its JSON dump (the composed view's
    ``project`` mapping), because both shapes are read by those surfaces and
    neither may invent its own precedence. ``name`` stays the ADDRESSING key
    throughout (slash verbs, ``@project:<name>``, file names): this function
    decides what a reader SEES, never what a caller types.
    """
    if isinstance(project, Mapping):
        title = project.get("title")
        name = project.get("name")
    else:
        title, name = project.title, project.name
    return str(title or name or "")


def file_size_text(size: int) -> str:
    """Human size for refusals and attachment lines: ``12 B``/``4.0 KB``/``5.2 MB``.

    ONE decimal place for both units, deliberately: the natural ``:g`` format
    printed up to six significant digits (``4.00781 KB``, ``97.6562 KB``) —
    false precision for a screenshot size (design review round 1, D2) — and a
    conditional format (integer under 10, decimal above) would render the same
    magnitude in two shapes.
    """
    if size >= 1024 * 1024:
        return f"{size / (1024 * 1024):.1f} MB"
    if size >= 1024:
        return f"{size / 1024:.1f} KB"
    return f"{size} B"


#: How many history entries a plain-text ``show`` reader prints by default —
#: a bounded tail, because the full log stays one explicit count away.
HISTORY_DEFAULT_TAIL = 5


def _history_field(entry: object, key: str) -> Any:
    """One history field, from the row model or the view mapping (see below)."""
    if isinstance(entry, Mapping):
        return entry.get(key)
    return getattr(entry, key, None)


def history_lines(
    project: Project | Mapping[str, Any], *, tail: int = HISTORY_DEFAULT_TAIL
) -> list[str]:
    """One ``show`` reader's history section: a bounded tail of the log.

    Accepts the row model or the composed view's ``project`` mapping — the
    tool's ``show`` renders the model, the routed receipt renders the view —
    so the two readers state the same section from one copy (the rule
    :func:`display_name` follows). Newest entries LAST (the log's own order),
    with the total in the header whenever older entries are elided; attachment
    lines carry the stored path, the resolvable handle to the copied-in file.

    Rows pass through :func:`collapse_adjacent_updates` first (ruling §4.4): a
    legacy or hand-edited run of identical-normalized entries prints as its
    newest row with a ``(re-sent N×)`` note. The header keeps counting STORED
    entries while 'latest N shown' counts printed rows, so a fully collapsed
    tail can read ``history (5, latest 1 shown)`` with the row saying why.
    """
    raw_entries = project.get("updates") if isinstance(project, Mapping) else project.updates
    entries = list(raw_entries) if isinstance(raw_entries, list) else []
    if tail <= 0:
        # `0` OMITS the section — including the "none recorded" line, so the
        # tool description's "0 omits the section" holds for an empty log too
        # (agent review round 1, F2).
        return []
    total = len(entries)
    if total == 0:
        return ["history: none recorded"]
    # Collapse BEFORE the tail slice so a run's count is the run's WHOLE
    # count, not just the entries the window happens to hold.
    shown = collapse_adjacent_updates(entries)[-tail:]
    if len(shown) == total:
        lines = [f"history ({total}):"]
    else:
        lines = [f"history ({total}, latest {len(shown)} shown):"]
    for entry, repeats in shown:
        stamp = str(_history_field(entry, "at") or "").strip() or "(no timestamp)"
        by = str(_history_field(entry, "by") or "").strip()
        # One line per entry: whitespace-collapsed so a multi-paragraph
        # markdown report cannot wrap the block; the row keeps the raw text.
        text = " ".join(str(_history_field(entry, "text") or "").split()) or "(empty)"
        by_text = f" by {by}" if by else ""
        note = f" (re-sent {repeats}×)" if repeats > 1 else ""
        lines.append(f"  - {stamp}{by_text}: {text}{note}")
        raw_attachments = _history_field(entry, "attachments")
        for attachment in raw_attachments if isinstance(raw_attachments, list) else []:
            name = str(_history_field(attachment, "name") or "").strip()
            kind = str(_history_field(attachment, "kind") or "data").strip()
            raw_size = _history_field(attachment, "bytes")
            try:
                size = int(raw_size or 0)
            except (TypeError, ValueError):
                size = 0
            path = str(_history_field(attachment, "path") or "").strip()
            lines.append(f"      attachment: {name} [{kind}, {file_size_text(size)}] {path}")
    return lines


def collapse_adjacent_updates(entries: Sequence[Any]) -> list[tuple[Any, int]]:
    """Display-only: adjacent identical-NORMALIZED history entries → newest + count.

    Ruling §4.4's dedupe, renderer-side and nothing more: the stored log is
    append-only and is never rewritten, and the write path cannot produce
    adjacent duplicates any more (an exact-normalized re-send records a refresh
    and appends nothing), so a collapse only ever reads a run an OLDER build or
    a hand-edit left behind — the corpus holds zero such pairs today. The
    NEWEST entry of a run is the one kept, so the surviving row is the one a
    reader would verify against reality; attachment sub-lines follow it.

    Normalization is the refresh classifier's (:func:`_normalize_progress`:
    strip + collapse whitespace runs, case-sensitive, punctuation
    significant), and near-identical variants are deliberately NOT collapsed —
    the same false-positive argument the refresh rule carries.
    """
    collapsed: list[tuple[Any, int, str]] = []
    for entry in entries:
        key = _normalize_progress(str(_history_field(entry, "text") or ""))
        if collapsed and collapsed[-1][2] == key:
            collapsed[-1] = (entry, collapsed[-1][1] + 1, key)
        else:
            collapsed.append((entry, 1, key))
    return [(entry, count) for entry, count, _key in collapsed]


#: Lazily loaded ``(rich.cells.cell_len, IDENTIFIER_SPAN_OPEN, IDENTIFIER_SPAN_CLOSE)``
#: for :func:`truncate_row`'s non-ASCII / span-bearing path. Keeping the import
#: lazy avoids pulling ``rich`` or ``variables`` into the module import graph,
#: while caching avoids repeating import lookups per row.
_TRUNCATE_DEPS: tuple[Callable[[str], int], str, str] | None = None


def _truncate_deps() -> tuple[Callable[[str], int], str, str]:
    global _TRUNCATE_DEPS
    if _TRUNCATE_DEPS is None:
        from rich.cells import cell_len

        from local_operator.variables import IDENTIFIER_SPAN_CLOSE, IDENTIFIER_SPAN_OPEN

        _TRUNCATE_DEPS = (cell_len, IDENTIFIER_SPAN_OPEN, IDENTIFIER_SPAN_CLOSE)
    return _TRUNCATE_DEPS


def truncate_row(row: str, *, cap: int = PROJECT_ROW_CAP) -> str:
    """Truncate a listing row to ``cap`` VISIBLE CELLS with ``…``.

    Cells, not ``len``: the cap exists to bound what the reader SEES, and a
    CJK description measured 272 cells in a 160-character row — the row wrapped
    to three visual lines on the surface whose constant was supposed to bound
    it (agent review round 1, F4).

    SPAN-AWARE (LOH-28 Q3-1): an identifier is rendered as
    ``OPEN<token>:value CLOSE``; those marker bytes are invisible to the
    reader, so they must not be counted against the cap, and a cut inside one
    is forbidden — the caller would get a broken prefix (and the key, which is
    the addressing handle, would be destroyed). A span that would cross the
    cut is included WHOLE, then the row ends; ordinary text is never cut
    inside a span.
    """
    # Pure-ASCII fast path: ``IDENTIFIER_SPAN_OPEN`` (U+E000) is non-ASCII, so
    # an ASCII string cannot contain identifier spans. Every printable ASCII
    # byte (0x20..0x7E) occupies exactly 1 cell in ``rich.cells.cell_len`` and
    # every ASCII control byte occupies 0 cells, avoiding per-character
    # ``cell_len`` calls on the common listing path.
    if row.isascii():
        if len(row) <= cap:
            return row
        if row.isprintable():
            return row[: max(0, cap - 1)].rstrip() + "…"
        if cap < 0:
            return "…"
        if cap == 0:
            return "…" if any(0x20 <= ord(ch) <= 0x7E for ch in row) else row
        limit = cap - 1
        cells = 0
        cut = -1
        for index, ch in enumerate(row):
            if 0x20 <= ord(ch) <= 0x7E:
                cells += 1
                if cut < 0 and cells > limit:
                    cut = index
                if cells > cap:
                    return row[:cut].rstrip() + "…"
        return row

    cell_len, span_open, span_close = _truncate_deps()
    has_spans = span_open in row

    def visible_cells(text: str) -> int:
        if not has_spans:
            return cell_len(text)
        total = 0
        index = 0
        length = len(text)
        while index < length:
            next_open = text.find(span_open, index)
            if next_open < 0:
                total += cell_len(text[index:])
                break
            if next_open > index:
                total += cell_len(text[index:next_open])
            close = text.find(span_close, next_open + 1)
            if close < 0:
                index = next_open + 1
                continue
            colon = text.find(":", next_open + 1, close)
            total += cell_len(text[(colon + 1 if colon != -1 else next_open + 1) : close])
            index = close + 1
        return total

    if visible_cells(row) <= cap:
        return row

    parts: list[str] = []
    cells = 0
    index = 0
    capped = False
    limit = cap - 1
    length = len(row)
    while index < length:
        if has_spans and row[index] == span_open:
            close = row.find(span_close, index + 1)
            if close < 0:
                break
            colon = row.find(":", index + 1, close)
            content = row[(colon + 1 if colon != -1 else index + 1) : close]
            content_cells = cell_len(content)
            if capped:
                # Past the visible cap, ordinary prose is dropped but a LATER
                # identifier is still the address the caller needs (the key
                # after a wide title). Keep it whole, space-separated.
                parts.append(" " + row[index : close + 1])
            elif cells + content_cells > limit:
                # Extend THROUGH the span rather than cut its prefix: an
                # identifier is an address, not prose.
                parts.append(row[index : close + 1])
                cells += content_cells
                capped = True
            else:
                parts.append(row[index : close + 1])
                cells += content_cells
            index = close + 1
            continue
        if capped:
            if not has_spans:
                break
            next_open = row.find(span_open, index)
            if next_open < 0:
                break
            index = next_open
            continue
        ch = row[index]
        cells += cell_len(ch)
        if cells > limit:
            capped = True
            index += 1
            continue
        parts.append(ch)
        index += 1
    return "".join(parts).rstrip() + "…"


def store_error_text(exc: Exception) -> str:
    """A path-free one-line detail for a store failure.

    An ``OSError`` stringifies with the absolute path it touched
    (``[Errno 13] Permission denied: '/home/…/.lock'``); a user-facing receipt
    must not carry a filesystem path, so only the errno sentence survives.
    Unknown exceptions fall back to their own text (they carry no path).
    """
    if isinstance(exc, OSError):
        detail = exc.strerror or f"errno {exc.errno}"
        return detail[0].lower() + detail[1:] if detail else "i/o error"
    return str(exc)


def active_projects_for_session(
    registry: ProjectRegistry,
    session_id: str,
) -> list[Project]:
    """The in-flight projects ``session_id`` WORKS ON, name-sorted.

    WORK LINKS ONLY (``session_id in project.sessions``) and LIVE statuses
    (``planning`` / ``active`` / ``qa`` / ``validation`` —
    :data:`PROJECT_LIVE_STATUSES`). Shared by :func:`stale_projects_for_session`,
    the warm-prefix project-sync check, and the ``todo op='done'`` receipt hint
    so all three agree on which projects belong to this session.
    """
    return [
        project
        for project in registry.projects_for_session(session_id)
        if session_id in project.sessions and project.status in PROJECT_LIVE_STATUSES
    ]


def active_projects_fingerprint(
    projects: Sequence[Project],
) -> tuple[tuple[str, str, int, int, int, int], ...]:
    """Sub-second change identity of an in-flight project set.

    Sorted 6-tuple per project:
    ``(id, status, updated_ms, update_count, milestones_done, refreshed_ms)``.
    Any mutation — status transition, milestone flip, progress append or
    refresh — moves the fingerprint even within the same wall-clock second or
    under a frozen test clock, retiring the ephemeral sync reminder on the next
    render.
    """
    return tuple(
        sorted(
            (
                project.id,
                project.status,
                int(round(project.updated_at * 1000)),
                project._updates_count if project._updates_omitted else len(project.updates),
                sum(1 for milestone in project.milestones if milestone.completed_at),
                int(round((project.progress_refreshed_at or 0.0) * 1000)),
            )
            for project in projects
        )
    )


def stale_projects_for_session(
    registry: ProjectRegistry,
    session_id: str,
    *,
    now: float | None = None,
    window: float | None = None,
) -> list[Project]:
    """The active, stale projects ``session_id`` WORKS ON, name-sorted.

    THE single reading behind the completion-time project check: the producer
    (``Session._project_continuation``) and the expiry scan
    (``Session._live_project_reminders``) compute their set through here, so
    the nudge and the check that retires it can never disagree about which
    projects are stale. Only the LIVE statuses (``planning``/``active``/
    ``qa``/``validation`` — :data:`PROJECT_LIVE_STATUSES`) can be named —
    paused, done and archived are deliberate statements that the record is
    settled, and a reminder about one would nag the session to revive it.
    A project with no report gets the same window from its creation time;
    after it expires, the reminder can ask for the first honest line.

    WORK LINKS ONLY: a coordination link ("filed by" — the chief of staff's
    create-time auto-link) is provenance, not participation, so it can never
    make an unrelated session answer for a project it does not work on; the
    filter reads ``sessions`` itself. And the assertion arm applies here, in
    the one derivation both ends share: a refresh recorded within the window
    retires the reminder for one window
    (:func:`progress_asserted_within`) even though the operator-facing badge
    keeps reading stale — a reminder that repeats after the session checked
    is the bug the exit list exists to prevent.

    PAGE-SCOPED like :meth:`ProjectRegistry.projects_for_session`: a project
    that has aged off the recency page is not in this set, so the completion
    check cannot nag about it. Deliberate and bounded — the alternative is a
    full-store scan on every check — and documented rather than hidden (m2).
    """
    moment = time.time() if now is None else now
    window_s = stale_after_s(registry.config_dir) if window is None else window
    return [
        project
        for project in active_projects_for_session(registry, session_id)
        if progress_is_stale(project, now=moment, window=window_s)
        and not progress_asserted_within(project, now=moment, window=window_s)
    ]


def stale_projects_fingerprint(
    projects: Sequence[Project],
) -> tuple[tuple[str, str, int, int], ...]:
    """The latch/expiry identity of a stale set: ``(id, status, int(stamp), int(refreshed))``.

    Sorted so two reads of the same set compare equal; the integer stamps are
    ``progress_updated_at`` and ``progress_refreshed_at`` floored (``0`` when
    unset). A report, a status change OR a refresh ALWAYS moves it — a
    replaced content stamp is at least the staleness window old, and the
    assertion stamp is newer than the content it asserts about — so the
    remaining stale projects earn another nudge in the same turn, and a
    refresh is what retires the reminder whose assertion it just answered.
    """
    return tuple(
        sorted(
            (
                project.id,
                project.status,
                int(project.progress_updated_at or 0),
                int(project.progress_refreshed_at or 0),
            )
            for project in projects
        )
    )


def _utc_now() -> float:
    return time.time()


def _utc_stamp(now: float) -> str:
    """ISO-8601 UTC, second granularity — the history log's ``at`` format.

    ``time.gmtime`` + ``strftime`` rather than ``datetime.isoformat`` so the
    suffix is ``Z`` — the same shape ``session.goal`` stamps — and two readers
    can compare the strings as text.
    """
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now))


def _local_today() -> date:
    """The ONE "today" this module reasons about: the OPERATOR'S local day.

    ``completed_at`` is stamped from this date and every date COMPARISON
    reads it, so the two cannot drift apart (agent review round 1, n1). The
    basis is LOCAL, deliberately: the stamp is a human-facing day, and a UTC
    basis stored tomorrow's date for an evening toggle west of Greenwich
    (UX round 1 follow-up; measured: a 2026-09-29 20:5x EDT toggle stored
    2026-09-30). The store is this machine's, so the machine's clock is the
    human who saw the toggle — and the one-basis rule this helper exists for
    is unchanged; only the basis moved.
    """
    return datetime.now().date()


def _today_iso() -> str:
    return _local_today().isoformat()


def _try_lock_exclusive(fd: int) -> bool:
    """Take one non-blocking exclusive lock attempt on ``fd``."""
    if os.name == "nt":  # pragma: no cover - platform specific
        import msvcrt

        try:
            if os.fstat(fd).st_size == 0:
                os.write(fd, b"\0")
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            return True
        except OSError as exc:
            if exc.errno in (errno.EDEADLOCK, errno.EACCES, errno.EAGAIN):  # noqa: F821
                return False
            raise

    import fcntl

    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError as exc:
        if exc.errno in (errno.EAGAIN, errno.EACCES, errno.EWOULDBLOCK):  # noqa: F821
            return False
        raise


def _unlock(fd: int) -> None:
    """Release a lock acquired by :func:`_try_lock_exclusive`."""
    if os.name == "nt":  # pragma: no cover - platform specific
        import msvcrt

        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        return

    import fcntl

    fcntl.flock(fd, fcntl.LOCK_UN)


def _fsync_dir(path: Path) -> None:
    """Flush a directory entry, suppressing only unsupported implementations."""
    if os.name == "nt":  # pragma: no cover - exercised by Windows CI
        return
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    fd = os.open(path, flags)
    try:
        os.fsync(fd)
    except OSError as exc:
        unsupported = {
            errno.EINVAL,
            errno.EBADF,
            getattr(errno, "ENOTSUP", errno.EINVAL),
            getattr(errno, "EOPNOTSUPP", errno.EINVAL),
        }
        if exc.errno not in unsupported:
            raise
    finally:
        os.close(fd)


def _scrub_free_text(payload: dict[str, Any]) -> None:
    """Shape-scrub the prose an agent writes into a project row, in place.

    Persisted history is in the credential scrubber's scope (PR #3756, QA Q6):
    a progress line quoting a command's output put a raw value in the store's
    JSON, which every session and the dashboard read back. This is the one
    place a row reaches disk. Only free text — ``description``, ``progress``
    and each update's ``text`` — is scrubbed; names, ids, tags, sessions and
    dates are identifiers and keep their bytes. A mask can lengthen a field
    past its limit, which would make the row unreadable on load, so the masked
    text is clipped to the limit instead.
    """
    from local_operator.redaction_shapes import scrub_secrets

    for key, limit in (("description", DESCRIPTION_MAX), ("progress", PROGRESS_MAX)):
        value = payload.get(key)
        if isinstance(value, str) and value:
            payload[key] = scrub_secrets(value)[:limit]
    for entry in payload.get("updates") or ():
        if isinstance(entry, dict) and isinstance(entry.get("text"), str) and entry["text"]:
            entry["text"] = scrub_secrets(entry["text"])


def _stored_project_text(project: Project) -> str:
    """Encode the scrubbed row without changing the live text used by output sinks."""
    payload = project.model_dump(mode="json", by_alias=True)
    _scrub_free_text(payload)
    # Validate what readers will load: validating the instance would trust
    # unchecked assignments and model_copy(update=...).
    Project.model_validate(payload)
    return json.dumps(payload, indent=2, sort_keys=False) + "\n"


def _atomic_write_text(path: Path, text: str) -> None:
    """Publish one complete file without exposing a truncated target."""
    fd, raw_tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    tmp = Path(raw_tmp)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


class _RowFile(NamedTuple):
    """One candidate row file and the stat fields a cache key reads.

    The stat is captured ONCE per load: it is both the recency rank and the
    parse-cache key, so a page costs one stat per candidate and never a second
    one per parsed row. ``ctime_ns`` is in the key because an IN-PLACE rewrite
    can restore mtime (``os.utime``) and keep the size, while the kernel always
    moves ctime on a write — without it a test or a hand editor could serve the
    superseded bytes (m1).
    """

    path: Path
    mtime_ns: int
    ctime_ns: int
    size: int
    inode: int


class PageCounts(NamedTuple):
    """One load's page accounting, captured ATOMICALLY with that snapshot.

    Replaced whole, never field by field, so a reader that grabs
    ``registry.page_counts`` can never pair one load's rows with another load's
    counts while a concurrent ``_load`` runs (n4).

    ``on_disk`` is the row FILES the scan found; ``page`` the candidates the
    recency page admitted (``<= _MAX_ROWS``); ``loaded`` the rows that reached
    the snapshot; ``refused`` the admitted files that are not readable rows at
    all (torn JSON, an unparseable row, an id that disagrees with its file
    name) — those are not "dormant" and keep their own per-row warning.
    """

    on_disk: int
    page: int
    loaded: int
    refused: int

    @property
    def beyond_page(self) -> int:
        """Row FILES the page left out — the only count a listing may call hidden.

        Deliberately NOT ``on_disk - loaded``: that would count a row the page
        REFUSED as hidden too (QA Q1). The reverse caveat is real and cannot be
        fixed without parsing the tail: a TORN file beyond the page is counted
        here until a later load admits and refuses it, so a surface must describe
        this as rows not listed — never as rows every reader can open. Naming one
        answers exactly as any unreadable row does: ``get_project`` and
        ``get_project_by_name`` miss it, and the load only logged it once it was
        inside the page.
        """
        return max(0, self.on_disk - self.page)

    @property
    def total_rows(self) -> int:
        """Addressable rows: the page's rows plus the ones beyond it."""
        return self.loaded + self.beyond_page

    @property
    def truncated(self) -> bool:
        """True when the recency page left a row out."""
        return self.beyond_page > 0


class ProjectRegistry:
    """On-disk registry of projects under ``<config_dir>/projects``."""

    def __init__(
        self,
        config_dir: Path,
        refresh_interval: float = 5.0,
        *,
        lazy: bool = False,
        lite: bool = False,
    ) -> None:
        self.config_dir = Path(config_dir)
        self.projects_dir = self.config_dir / "projects"
        # Serializes in-process snapshot reads/refreshes/cache updates against
        # concurrent worker threads (e.g. off-loop roster scans alongside
        # event-loop mutations). Lock order with ``_persistence_lock`` is
        # strictly flock -> ``_state_lock`` so readers never block on cross-
        # process flock waits and deadlock is impossible.
        self._state_lock = threading.RLock()
        self._lite = lite
        self._projects: dict[str, Project] = {}
        #: O(1) reverse index ``session_id -> tuple[Project, ...]`` pre-sorted
        #: by ``project.name.casefold()`` so :meth:`projects_for_session` never
        #: scans all loaded projects.
        self._by_session: dict[str, tuple[Project, ...]] = {}
        #: Bounded LRU of full-detail ``Project`` rows (with complete ``updates``
        #: and ``attachments``) for ``lite=True`` registries, keyed by
        #: ``project_id`` and validated against ``(mtime_ns, ctime_ns, size, ino)``.
        self._full_detail_cache: OrderedDict[str, tuple[int, int, int, int, Project]] = (
            OrderedDict()
        )
        #: Optional pre-scanned row signatures staged by a caller (e.g.
        #: ``SharedProjectRegistry``) immediately before invoking ``refresh()``
        #: so a dirty reload reuses that single directory scan instead of
        #: re-scanning ``projects/``.
        self._pending_pre_scanned: Sequence[tuple[str, int, int, int, int]] | None = None
        #: Whether :meth:`_load` has populated ``_projects`` / ``_counts`` yet.
        #: ``lazy=True`` defers the eager full-page scan on session boot until
        #: a full-page reader or mutator actually needs it (hot turn-1 roster
        #: reads use :meth:`newest_projects` / :meth:`projects_fingerprint`).
        self._loaded: bool = False
        #: The page's accounting, replaced WHOLE by every load and every
        #: create/delete — one immutable tuple, so a reader cannot see counts
        #: torn across a concurrent load (n4).
        self._counts = PageCounts(on_disk=0, page=0, loaded=0, refused=0)
        #: ``filename -> (st_mtime_ns, st_ctime_ns, st_size, st_ino, Project)`` for the rows
        #: the last load PARSED — never for rows the page excluded, because the
        #: cache exists to make the page affordable, and caching the whole store
        #: would put back the memory a page is meant to bound. Pruned with every
        #: load, so a deleted row's parsed copy does not outlive its file.
        #:
        #: The key is safe because a publish is temp-write + ``os.replace``: a
        #: replaced row always changes INODE at minimum, so a cached entry can
        #: never be mistaken for a newer revision. ctime and size cover the other
        #: writer a store must survive — an in-place rewrite, whose mtime can be
        #: restored with ``os.utime`` but whose ctime always moves.
        self._row_cache: dict[str, tuple[int, int, int, int, Project]] = {}
        #: Duplicate-name sets already warned about, so the warning fires when
        #: a pair APPEARS or changes membership rather than on every load (M2).
        self._seen_duplicates: set[tuple[str, tuple[str, ...]]] = set()
        self._last_refresh_time = 0.0
        self._refresh_interval = refresh_interval
        # The directory mtime the snapshot was taken at. A peer's publish is a
        # create/rename inside this directory, so a changed mtime is proof the
        # snapshot is behind even when the interval has not elapsed — the
        # refresh stays bounded (ONE stat per read) and a fresh row is visible
        # without waiting out the interval.
        self._dir_mtime_ns: int | None = None
        #: The ``OSError`` that made the last snapshot empty, or ``None``.
        #: Kept so a surface can tell "nothing is stored" from "nothing could
        #: be read": the store deliberately degrades to EMPTY on an unreadable
        #: directory (a reader must not lose its page to a permission blip),
        #: and answering the empty-store sentence to a broken store is exactly
        #: the misleading receipt the QA round flagged (Q4).
        self._load_error: OSError | None = None
        if not lazy:
            self._load()

    @property
    def load_error(self) -> OSError | None:
        """The error that emptied the last load, or ``None`` when it was read.

        Refreshed with every :meth:`_load`, so a store that becomes readable
        again clears itself without old state (a peer surface re-reads this on
        each verb).
        """
        with self._state_lock:
            if not self._loaded:
                self._load()
            return self._load_error

    def _row_files(self, *, strict: bool = False) -> list[_RowFile]:
        """Every row file in the store, MOST RECENTLY WRITTEN FIRST.

        Recency, not filename, is the order because filename order is unrelated
        to activity: a cut taken in filename order freezes an arbitrary tail out
        permanently (the ordinal-502 incident — a valid active project sorted
        past the cap and never loaded again). A write moves a row's mtime to
        now, so the next load promotes it back onto the page, and only a row nobody
        has written recently ages out.

        The neighbourhood rules are the store's: dot-prefixed entries are the
        lock and in-flight temp writes, a symlink is never a row (a crafted one
        must not turn a read into an operation outside the registry root), and
        only regular ``.json`` files are candidates. Raises ``OSError`` from the
        listing only by default. Selectors request strict stat errors: a row
        whose identity cannot be checked cannot establish uniqueness. A row
        that disappears between listing and stat is still a normal publish gap.
        """
        rows: list[_RowFile] = []
        with os.scandir(self.projects_dir) as entries:
            for entry in entries:
                name = entry.name
                if name.startswith(".") or not name.endswith(".json"):
                    continue
                try:
                    info = entry.stat(follow_symlinks=False)
                except FileNotFoundError:
                    continue
                except OSError:
                    if strict:
                        raise
                    continue
                if not _stat.S_ISREG(info.st_mode):
                    continue
                rows.append(
                    _RowFile(
                        Path(entry.path),
                        info.st_mtime_ns,
                        info.st_ctime_ns,
                        info.st_size,
                        info.st_ino,
                    )
                )
        # Descending mtime with a filename tiebreak: the tiebreak only decides
        # between rows written in the same nanosecond, but it makes the page
        # deterministic (two identical loads cannot swap a boundary row in and
        # out of a listing).
        rows.sort(key=lambda row: (-row.mtime_ns, row.path.name))
        return rows

    def stage_row_sigs(self, pre_scanned: Sequence[tuple[str, int, int, int, int]] | None) -> None:
        """Stage pre-scanned ``(name, mtime_ns, ctime_ns, size, ino)`` sigs for ``refresh()``."""
        with self._state_lock:
            self._pending_pre_scanned = pre_scanned

    def _consume_staged_row_sigs(
        self,
    ) -> Sequence[tuple[str, int, int, int, int]] | None:
        with self._state_lock:
            staged = self._pending_pre_scanned
            self._pending_pre_scanned = None
            return staged

    def session_index_snapshot(self) -> dict[str, tuple[Project, ...]]:
        """Return a snapshot copy of the pre-sorted ``session_id -> projects`` index."""
        with self._state_lock:
            self._refresh_if_needed()
            return dict(self._by_session)

    def _update_by_session_locked(self, old: Project | None, new: Project | None) -> None:
        """Incrementally update ``_by_session`` for one replaced or removed project."""
        touched: set[str] = set()
        if old is not None:
            touched.update(old.sessions)
            touched.update(old.coordination_sessions)
        new_sids: set[str] = set()
        if new is not None:
            new_sids.update(new.sessions)
            new_sids.update(new.coordination_sessions)
            touched.update(new_sids)
        target_id = new.id if new is not None else (old.id if old is not None else "")
        for sid in touched:
            remaining = [p for p in self._by_session.get(sid, ()) if p.id != target_id]
            if new is not None and sid in new_sids:
                remaining.append(new)
            if remaining:
                remaining.sort(key=lambda project: project.name.casefold())
                self._by_session[sid] = tuple(remaining)
            else:
                self._by_session.pop(sid, None)

    def _cache_full_detail_locked(
        self, project_id: str, sig: tuple[int, int, int, int], project: Project
    ) -> None:
        self._full_detail_cache[project_id] = (*sig, project)
        self._full_detail_cache.move_to_end(project_id)
        while len(self._full_detail_cache) > _FULL_DETAIL_CACHE_MAX:
            self._full_detail_cache.popitem(last=False)

    def _read_full_project_cached(self, project_id: str) -> Project | None:
        """Read one full ``Project`` (with complete updates) using a bounded stat-keyed LRU."""
        if not project_id or "/" in project_id or "\\" in project_id:
            return None
        if project_id.startswith("."):
            return None
        path = self.projects_dir / f"{project_id}.json"
        try:
            info = path.lstat()
        except OSError:
            with self._state_lock:
                self._full_detail_cache.pop(project_id, None)
            return None
        if not _stat.S_ISREG(info.st_mode):
            return None
        sig = (info.st_mtime_ns, info.st_ctime_ns, info.st_size, info.st_ino)
        with self._state_lock:
            cached = self._full_detail_cache.get(project_id)
            if cached is not None and cached[:4] == sig:
                self._full_detail_cache.move_to_end(project_id)
                return cached[4]
        try:
            text = path.read_text(encoding="utf-8")
            data = json.loads(text)
        except (OSError, ValueError, RecursionError):
            return None
        if not isinstance(data, dict):
            return None
        try:
            project = _validate_stored_project(data, lite=False)
        except Exception as exc:  # noqa: BLE001 — an addressed miss, not a crash
            logger.warning("could not read project row %s: %s", path.name, _row_error_summary(exc))
            return None
        if project.id != project_id:
            return None
        with self._state_lock:
            self._cache_full_detail_locked(project_id, sig, project)
        return project

    def _load(self, *, pre_scanned: Sequence[tuple[str, int, int, int, int]] | None = None) -> None:
        """Replace the snapshot with the store's most recently active rows.

        The page is ranked by ``st_mtime_ns`` (:meth:`_row_files`), never by
        filename: see that method for why the order is the whole fix.

        Parsing is the expensive half of a load (~0.32 ms of CPU per row on this
        store's mix, measured; 546 rows = 176 ms cold against 5.8 ms warm), and
        every mutation re-loads under the lock, so rows are parsed at most once
        per revision: the cache above is keyed on the stat fields and survives
        across loads. Only the page is cached — a row this load excluded is not
        a row a surface is about to read.

        This is a PAGE over a recency ranking, not a visibility boundary: the
        addressed reads (:meth:`get_project`, :meth:`get_project_by_name`) and
        every addressed mutation fall through to the row's own file, so the cap
        never answers "not found" for a row that is on disk.
        """
        with self._state_lock:
            self._load_locked(pre_scanned=pre_scanned)

    def _load_locked(
        self, *, pre_scanned: Sequence[tuple[str, int, int, int, int]] | None = None
    ) -> None:
        loaded: dict[str, Project] = {}
        refused = 0
        try:
            if pre_scanned is not None:
                row_files = [
                    _RowFile(self.projects_dir / name, mtime_ns, ctime_ns, size, inode)
                    for name, mtime_ns, ctime_ns, size, inode in pre_scanned
                ]
                row_files.sort(key=lambda row: (-row.mtime_ns, row.path.name))
            else:
                row_files = self._row_files()
        except OSError as exc:
            # A store that has never been written is EMPTY, not unreadable:
            # `projects/` is created on first write, so its absence is the
            # normal initial state and the empty-store sentence is the right
            # answer there. Anything else — permissions, I/O — is a failure a
            # surface must not paper over as "nothing stored".
            self._load_error = None if isinstance(exc, FileNotFoundError) else exc
            self._projects = {}
            self._by_session = {}
            self._row_cache = {}
            self._counts = PageCounts(on_disk=0, page=0, loaded=0, refused=0)
            self._dir_mtime_ns = self._dir_mtime()
            self._last_refresh_time = time.time()
            self._loaded = True
            return
        page = row_files[:_MAX_ROWS]
        cache: dict[str, tuple[int, int, int, int, Project]] = {}
        for row in page:
            key = (row.mtime_ns, row.ctime_ns, row.size, row.inode)
            cached = self._row_cache.get(row.path.name)
            if cached is not None and cached[:4] == key:
                project = cached[4]
                loaded[project.id] = project
                cache[row.path.name] = cached
                continue
            child = row.path
            try:
                with child.open("r", encoding="utf-8") as handle:
                    data = json.load(handle)
                if not isinstance(data, dict):
                    refused += 1
                    continue
                project = _validate_stored_project(data, lite=self._lite)
                if project.id != child.name[: -len(".json")]:
                    logger.warning(
                        "ignoring project row %s: row id %s does not match",
                        child.name,
                        project.id,
                    )
                    refused += 1
                    continue
                if project.status not in PROJECT_STATUSES:
                    # QA round 1, Q1: an unknown status is a row from a NEWER
                    # build — it loads (the field is intentionally permissive)
                    # and renders in the board's leading column, but the drift
                    # is ANNOUNCED, because a silent load is how a vocabulary
                    # gap goes unnoticed until a surface misbehaves.
                    logger.warning(
                        "project row %s carries unknown status %r; loading it as-is",
                        child.name,
                        project.status,
                    )
                loaded[project.id] = project
                cache[child.name] = (*key, project)
            except FileNotFoundError:
                # The row was replaced between the scan and this open — the
                # documented atomic-publish gap, not a corrupt row.
                continue
            except Exception as exc:  # noqa: BLE001 — one bad file must not hide the rest
                logger.warning("invalid project row in %s: %s", child.name, _row_error_summary(exc))
                refused += 1
        hidden = len(row_files) - len(page)
        self._projects = loaded
        self._by_session = _build_by_session(loaded.values())
        self._warn_duplicate_names(loaded)
        # Replacing (not updating) the cache prunes every row this load did not
        # parse: a deleted row's parsed copy, and any row the page dropped.
        self._row_cache = cache
        self._counts = PageCounts(
            on_disk=len(row_files),
            page=len(page),
            loaded=len(loaded),
            refused=refused,
        )
        self._dir_mtime_ns = self._dir_mtime()
        self._last_refresh_time = time.time()
        # A readable store clears the flag (see ``load_error``). Set LAST so a
        # partial load never reports itself readable mid-scan.
        self._load_error = None
        self._loaded = True
        if hidden:
            # Once per load, with the exact counts — and the sentence a reader
            # needs to stop treating the page as the store: the rows left out
            # are OLDER BY WRITE TIME (quiet, not deleted), and addressing one
            # still resolves it. "Dormant" is deliberately not claimed: a live
            # row nobody has written recently can be off the page too (m3).
            logger.warning(
                "projects store at %s holds %d rows; loading the %d most recently "
                "written and leaving %d quiet row%s off the page. Addressed "
                "lookups (show/update/delete) still resolve every row.",
                self.projects_dir,
                len(row_files),
                len(page),
                hidden,
                "" if hidden == 1 else "s",
            )

    def _warn_duplicate_names(self, loaded: Mapping[str, Project]) -> None:
        """Announce rows ON THE PAGE that share a casefolded name. Warning only.

        Two rows may each hold history the other does not, so no auto-rename and
        no refusal: which survivor keeps the name is the operator's call. What a
        reader must not have to discover by hand is that a pair exists at all —
        the pre-fix create path could mint one — so the line names the name and
        every id, and renaming one is then an ordinary update.

        THIS CHECK SEES ONLY THE LOADED ROWS. It walks the recency page
        (:data:`_MAX_ROWS`); a pair whose two rows are both beyond the page is
        NOT reported, and finding it would cost a parse of the whole store on
        every load — the bound this store exists to keep. "Loaded" in the line
        is load-bearing: silence is not a guarantee about the store.

        Deduped IN PROCESS on ``(name, sorted ids)``: one load runs on
        construction and again inside every mutation (``_load`` under the lock),
        and an undeduped warning measured seven identical lines for a construct
        plus three updates and three links. A pair whose membership changes
        warns again; the memo is REPLACED each load, so a pair that vanishes is
        forgotten and a later reappearance is announced.
        """
        by_name: dict[str, list[str]] = {}
        for project in loaded.values():
            by_name.setdefault(project.name.casefold(), []).append(project.id)
        collisions: set[tuple[str, tuple[str, ...]]] = set()
        for name, ids in sorted(by_name.items()):
            if len(ids) < 2:
                continue
            collision = (name, tuple(sorted(ids)))
            collisions.add(collision)
            if collision in self._seen_duplicates:
                continue
            # An ADVISORY, not a failure: the rows stay readable and writable.
            # Routed through the shared helper so a captured `lop update`
            # stderr is not filled with a store notice before the updater has
            # said anything (2026-10-24); a terminal still shows it.
            advisories.emit(
                "the LOADED page of the project store at %s carries %d rows named "
                "%r (ids: %s); uniqueness applies when a name is ASSIGNED, so these "
                "rows stay readable and writable — rename one when convenient. A "
                "pair entirely beyond the page is not reported by this check."
                % (
                    self.projects_dir,
                    len(ids),
                    name,
                    ", ".join(sorted(ids)),
                ),
                logger=logger,
            )
        # Replacing (not updating) the memo forgets a vanished pair, so a later
        # reappearance is announced.
        self._seen_duplicates = collisions

    @property
    def page_counts(self) -> PageCounts:
        """This snapshot's page accounting, as ONE immutable value.

        Read this instead of the individual counters wherever a surface composes
        a sentence from more than one of them: two attribute reads could straddle
        a concurrent :meth:`_load` and report a page that never existed.
        """
        with self._state_lock:
            if not self._loaded:
                self._load()
            return self._counts

    @property
    def rows_on_disk(self) -> int:
        """Row files the last load found — the denominator of the page."""
        with self._state_lock:
            if not self._loaded:
                self._load()
            return self._counts.on_disk

    @property
    def rows_loaded(self) -> int:
        """Rows the last load put in the snapshot."""
        with self._state_lock:
            if not self._loaded:
                self._load()
            return self._counts.loaded

    @property
    def truncated(self) -> bool:
        """True when the recency page left a row out.

        A surface that returns a SET (a listing) must say so: the page is a
        recency page, so "not in the list" cannot honestly stand for "does not
        exist" (``get_project``/:meth:`get_project_by_name` still resolve it).
        A row the load REFUSED is not "truncated" — it is unreadable, and its
        own warning says so.
        """
        with self._state_lock:
            if not self._loaded:
                self._load()
            return self._counts.truncated

    def _dir_mtime(self) -> int | None:
        try:
            return self.projects_dir.stat().st_mtime_ns
        except OSError:
            return None

    def _is_snapshot_fresh(self) -> bool:
        """True when the full-page snapshot is loaded and still agrees with disk."""
        if not self._loaded:
            return False
        if (time.time() - self._last_refresh_time) > self._refresh_interval:
            return False
        return self._dir_mtime() == self._dir_mtime_ns

    def _refresh_if_needed(self) -> None:
        """Reload when unloaded, the interval elapsed, OR a peer changed the directory."""
        with self._state_lock:
            if not self._is_snapshot_fresh():
                self._load()

    def _parse_newest_rows(self, window: int) -> tuple[int, list[Project]]:
        """Parse only the top ``window`` most recently written project files.

        Shared by :meth:`newest_projects` and :meth:`projects_fingerprint` so
        turn-1 roster reads on a ``lazy=True`` registry avoid parsing all
        ``_MAX_ROWS`` files on large stores while reusing ``_row_cache`` across
        both calls and any subsequent full :meth:`_load`.
        """
        with self._state_lock:
            row_files = self._row_files()
            candidates = row_files[:window]
            parsed: list[Project] = []
            for row in candidates:
                key = (row.mtime_ns, row.ctime_ns, row.size, row.inode)
                cached = self._row_cache.get(row.path.name)
                if cached is not None and cached[:4] == key:
                    parsed.append(cached[4])
                    continue
                child = row.path
                try:
                    with child.open("r", encoding="utf-8") as handle:
                        data = json.load(handle)
                    if not isinstance(data, dict):
                        continue
                    project = _validate_stored_project(data, lite=self._lite)
                    if project.id != child.name[: -len(".json")]:
                        continue
                    parsed.append(project)
                    self._row_cache[child.name] = (*key, project)
                except Exception:  # noqa: BLE001 — one bad/disappeared file must not hide the rest
                    continue
            # Bound ``_row_cache`` unconditionally (whether ``_loaded`` is True or
            # False): once the recency page ages past ``_MAX_ROWS`` or rows rotate
            # on disk, keep only the newest ``_MAX_ROWS`` entries so memory stays
            # capped to the page budget.
            if len(self._row_cache) > _MAX_ROWS:
                keep = {row.path.name for row in row_files[:_MAX_ROWS]}
                self._row_cache = {k: v for k, v in self._row_cache.items() if k in keep}
            parsed.sort(key=lambda project: (-project.updated_at, project.name.casefold()))
            return len(row_files), parsed

    def newest_projects(self, limit: int) -> list[Project]:
        """Return up to ``limit`` most recently updated projects without a full load.

        Uses the already-loaded snapshot when fresh; otherwise parses only the
        top ``max(limit * 4, 48)`` files by mtime (or the entire store when it
        has ``<= max(limit * 4, 48)`` files so small/test stores keep exact
        ``updated_at`` ordering even with synthetic mtimes).
        """
        if limit <= 0:
            return []
        return self.project_roster_snapshot(limit)[1]

    def projects_fingerprint(self, *, window: int = 48) -> tuple[int, float]:
        """Fast ``(count, max(updated_at))`` change detector for the roster cache.

        Matches ``(len(list_projects()), max(updated_at))`` when the snapshot is
        already fresh or the store has ``<= window`` files, and avoids triggering
        a full ``_MAX_ROWS`` parse on a ``lazy=True`` registry for large stores.
        """
        return self.project_roster_snapshot(0, window=window)[0]

    def project_roster_snapshot(
        self, limit: int, *, window: int = 48
    ) -> tuple[tuple[int, float], list[Project]]:
        """The roster key and its rows from ONE directory scan.

        Even with a warm row cache a lazy registry must stat every project to
        find the newest page. Don't do that twice before the first decision,
        or pair a fingerprint with rows from a different generation. A zero
        limit is the warm fingerprint-only path and needs no snapshot sort.
        """
        with self._state_lock:
            if self._is_snapshot_fresh():
                projects = self._projects.values()
                fingerprint = (len(projects), max((p.updated_at for p in projects), default=0.0))
                if limit <= 0:
                    return fingerprint, []
                ordered = sorted(projects, key=lambda p: (-p.updated_at, p.name.casefold()))
                return fingerprint, ordered[:limit]
            bounded_window = max(window, limit * 4, 48)
            try:
                total_files, parsed = self._parse_newest_rows(bounded_window)
            except OSError:
                return (0, 0.0), []
            count = len(parsed) if total_files <= bounded_window else min(total_files, _MAX_ROWS)
            max_updated = max((project.updated_at for project in parsed), default=0.0)
            return (count, max_updated), parsed[: max(0, limit)]

    def refresh(
        self, *, pre_scanned: Sequence[tuple[str, int, int, int, int]] | None = None
    ) -> None:
        """Force one bounded re-read, ignoring the snapshot interval.

        The refusal surfaces read :attr:`load_error` BEFORE any read reaches
        the store, and a read is what refreshes the snapshot — so a store
        repaired since the flag was set kept refusing on the live surface
        (QA round 2, Q5: eight receipts over eleven seconds after a `chmod`
        back, every one stale). The snapshot's own staleness test cannot see
        a permission repair either: `chmod` moves the inode's ctime, not the
        directory's mtime, and the interval may not have elapsed. One stat +
        one listing per refusal is the bounded cost of telling the truth.
        """
        if pre_scanned is None:
            pre_scanned = self._consume_staged_row_sigs()
        self._load(pre_scanned=pre_scanned)

    def _selector_projection(self, project: Project, text: str) -> Project:
        # Only a just-saved row can still carry the original prose the model
        # sink needs to attribute a mask. A fresh snapshot alone isn't proof:
        # an in-place rewrite doesn't move the directory mtime. Compare the
        # actual validated row text, never put live prose in the parse cache.
        live = self._projects.get(project.id)
        cached = self._row_cache.get(f"{project.id}.json")
        if live is None or (cached is not None and cached[4] is live):
            return project  # Absent or reloaded from disk, not a local save.
        if project.read_degradation is None and self._is_snapshot_fresh():
            if _stored_project_text(live) == text:
                return live
        return project

    def _read_row_from_disk(self, project_id: str, *, selector: bool = False) -> Project | None:
        """One row read straight from its file, page or no page.

        Addressed reads are NEVER truncated: a caller that names a row has
        already decided which row it wants, so the page's job (bound what a
        listing parses) does not apply. The file rules are the neighbourhood
        rules ``_load`` applies — no dot names, no symlinks, a regular ``.json``
        file, and an id that matches the file name — so a crafted id can never
        read outside the store directory.

        ``None`` means "no such row": unreadable, unparseable, the wrong id, or
        absent. The caller turns that into its own refusal, which is why a
        genuinely missing row and an unreadable one read the same here: both
        mean this registry cannot answer for it.
        """
        if not project_id or "/" in project_id or "\\" in project_id:
            return None
        if project_id.startswith("."):
            return None
        path = self.projects_dir / f"{project_id}.json"
        if is_link(path) or not path.is_file():
            return None
        try:
            text = path.read_text(encoding="utf-8")
            data = json.loads(text)
        except (OSError, ValueError, RecursionError):
            return None
        if not isinstance(data, dict):
            return None
        try:
            project = _validate_stored_project(data)
        except Exception as exc:  # noqa: BLE001 — an addressed miss, not a crash
            logger.warning("could not read project row %s: %s", path.name, _row_error_summary(exc))
            return None
        if project.id != project_id:
            return None
        return self._selector_projection(project, text) if selector else project

    def _find_on_disk_by_name(self, name: str, *, exclude_id: str = "") -> Project | None:
        """Legacy first-match and conflict checks need only one valid row."""
        return next(self._matching_rows(name, exclude_id=exclude_id), None)

    def _matching_rows(
        self, name: str, *, exclude_id: str = "", strict: bool = False
    ) -> Iterator[Project]:
        """Projects by name across EVERY row file, not just the page.

        The snapshot holds the recency page, so a name lookup that only scanned
        it would answer "no such project" for a dormant row that is on disk and
        valid — the same false absence the addressed id read fixes, and the one
        that made a rename able to mint a duplicate name.

        Each row is parsed as RAW JSON and only the name match is validated: a
        miss costs one ``json.loads`` per row instead of a full model build, and
        a row that cannot be read as a project never blocks a name (an invalid
        row is invisible to every reader, so it must not be able to refuse a
        create either). ``exclude_id`` is the row doing the asking, so a save
        cannot find itself.
        """
        wanted = (name or "").strip().casefold()
        if not wanted:
            return
        try:
            row_files = self._row_files(strict=True) if strict else self._row_files()
        except FileNotFoundError:
            return
        except OSError:
            if strict:
                raise
            return
        for row in row_files:
            if exclude_id and row.path.stem == exclude_id:
                continue
            if strict:
                # resolve_project holds _state_lock. Reuse only a matching file
                # revision, not the interval snapshot or a stale in-place edit.
                cached = self._row_cache.get(row.path.name)
                revision = (row.mtime_ns, row.ctime_ns, row.size, row.inode)
                if cached is not None and cached[:4] == revision:
                    if cached[4].name.casefold() == wanted:
                        if not cached[4]._updates_omitted:
                            yield cached[4]
                            continue
                    else:
                        continue
            try:
                text = row.path.read_text(encoding="utf-8")
                data = json.loads(text)
            except OSError:
                if strict:
                    raise
                continue
            except (ValueError, RecursionError):
                # Unrelated malformed JSON isn't a project. An explicitly
                # addressed id is handled separately and never falls through.
                continue
            if not isinstance(data, dict):
                continue
            stored = data.get("name")
            if not isinstance(stored, str) or stored.strip().casefold() != wanted:
                continue
            try:
                project = _validate_stored_project(data)
            except Exception as exc:  # noqa: BLE001 — never return stored input in an error
                if strict:
                    raise ValueError("invalid project row matching that name") from exc
                continue
            if project.id == row.path.stem:
                yield self._selector_projection(project, text) if strict else project
            elif strict:
                raise ValueError("matching project row id does not match filename")

    def list_projects(self) -> list[Project]:
        """Every project on the page, metadata only, sorted by name (case-insensitive).

        A SET that can be PARTIAL: the page holds the store's most recently
        active rows, so a caller displaying this must also read
        :attr:`truncated`/:attr:`rows_on_disk`/:attr:`rows_loaded` and say so.
        Use :meth:`get_project`/:meth:`get_project_by_name` to address a row
        that is not here.
        """
        with self._state_lock:
            self._refresh_if_needed()
            return sorted(self._projects.values(), key=lambda project: project.name.casefold())

    def get_project(self, project_id: str) -> Project:
        """One project by id. Raises ``KeyError`` when the id is unknown.

        Never truncated: a miss on the page reads ``<id>.json`` directly, so a
        dormant row past the page still resolves (the ordinal-502 incident).
        On a ``lite=True`` registry, always returns a FULL ``Project`` with
        complete ``updates`` and ``attachments`` via a bounded stat-keyed LRU.
        """
        project_id = validate_project_id(project_id)
        if self._lite:
            found = self._read_full_project_cached(project_id)
            if found is None:
                raise KeyError(f"Project with id {project_id} not found")
            return found
        with self._state_lock:
            self._refresh_if_needed()
            found = self._projects.get(project_id)
        if found is None:
            found = self._read_row_from_disk(project_id)
        if found is None:
            raise KeyError(f"Project with id {project_id} not found")
        return found

    def _find_cached_project_by_name(self, name: str) -> Project | None:
        wanted = (name or "").strip().casefold()
        if not wanted:
            return None
        # Strip BOTH sides: ``_find_on_disk_by_name`` does, and two lookups of
        # the same name must not disagree about a padded one (n3).
        for project in self._projects.values():
            if project.name.strip().casefold() == wanted:
                return project
        return None

    def get_project_by_name(self, name: str) -> Project | None:
        """One project by name (case-insensitive), or ``None``.

        Never truncated: the page is tried first (one dict walk), then the whole
        store is scanned — ``op='show'`` printed "no project named …" for a row
        that was present and valid, which is a false absence, not a miss.
        On a ``lite=True`` registry, hydrates the matched row to a FULL
        ``Project`` with complete ``updates`` and ``attachments``.
        """
        with self._state_lock:
            self._refresh_if_needed()
            found = self._find_cached_project_by_name(name)
        if found is not None:
            if found._updates_omitted:
                wanted = (name or "").strip().casefold()
                full = self._read_full_project_cached(found.id)
                if full is not None and full.name.strip().casefold() == wanted:
                    return full
                return self._find_on_disk_by_name(name)
            return found
        return self._find_on_disk_by_name(name)

    def resolve_project(self, selector: str) -> Project | None:
        """Tool addressing: exact stored id first, else a unique folded name.

        Only an absent id permits lookup by name. The ordinary addressed reader
        treats damaged rows as misses, so distinguish absence first, then return
        the freshly validated revision (including any recoverable progress).
        """
        selector = validate_project_id(selector.strip())
        path = self.projects_dir / f"{selector}.json"
        with self._state_lock:
            try:
                path.lstat()
            except FileNotFoundError:
                pass
            else:
                project = self._read_row_from_disk(selector, selector=True)
                if project is None:
                    raise ValueError("unsafe, unreadable or invalid project row for that id")
                return project

            # A page hit alone says nothing about namesakes in the dormant tail.
            matches = list(self._matching_rows(selector, strict=True))
            if len(matches) > 1:
                raise AmbiguousProjectNameError(matches)
            return matches[0] if matches else None

    def _resolve_locked(self, project_id: str) -> Project:
        """The row for ``project_id``: the page first, else its own file.

        ONE copy of the fallback for every addressed mutation. Before it, each
        of ``update_project``/``refresh_project``/``link_session``/
        ``unlink_session``/``set_milestone``/``delete_project`` walked the page
        itself, so a row past the page answered ``KeyError`` for every verb — a
        receipt that read "does not exist" while the row's file did. Callers
        hold the store lock and have already run :meth:`_load`.

        The found row is deliberately NOT inserted into the page: an addressed
        read must not leak a dormant row into a listing. A mutation's save puts
        the row back through ``_save_project_locked``, which is correct — the
        write moved its mtime to now, so it belongs on the page.
        """
        found = self._projects.get(project_id)
        if found is not None and not found._updates_omitted:
            return found
        found = self._read_row_from_disk(project_id)
        if found is None:
            raise KeyError(f"Project with id {project_id} not found")
        return found

    def _raise_if_name_taken(self, name: str) -> None:
        """Refuse a name another row already uses — page or dormant tail.

        Both uniqueness checks (create, and ``_save_project_locked``'s guard on
        a rename) go through here so there is one rule: the page cannot prove a
        name is free, because the row that owns it may be past the page, and a
        create or rename that only consulted the page would mint two projects
        with one name.
        """
        if self._find_cached_project_by_name(name) is not None:
            raise ProjectNameConflictError(f"project {name!r} already exists")
        if self._find_on_disk_by_name(name) is not None:
            raise ProjectNameConflictError(f"project {name!r} already exists")

    def _stored_name(self, project_id: str) -> str | None:
        """The row's name AS STORED, or ``None`` when the store has no such row.

        Page first (one dict walk), then the row's own file — the same two arms
        every addressed read uses. Read-only: this answers "would this save MOVE
        the name", and a row that is not on disk (a create) has no stored name.
        """
        current = self._projects.get(project_id)
        if current is not None:
            return current.name
        row = self._read_row_from_disk(project_id)
        return None if row is None else row.name

    def _name_conflict(self, project: Project, *, stored: Project | None = None) -> Project | None:
        """Another row using ``project.name``, when this save MOVES the name.

        Uniqueness is enforced on ASSIGNMENT, never on EXISTENCE. A store can
        already hold two rows with one casefolded name — the pre-fix create path
        checked only the loaded page, so it minted duplicate pairs on a store
        larger than the page — and if merely HOLDING a duplicated name blocked
        writes, every update and refresh on either row would raise forever: a
        pre-existing duplicate would freeze two projects permanently.

        So the rule is: resolve this row's STORED name by id; an unchanged name
        returns ``None`` (this save cannot create a duplicate, whatever else is
        on disk); only a CHANGED name scans the page and the store, excluding
        this row, and still refuses a name another row owns. ``create_project``
        keeps its own refusal through ``_raise_if_name_taken`` — a new row has
        no stored name, so it always takes the scanning arm.
        """
        name_key = project.name.casefold()
        # ``stored`` is the row as this call already resolved it (``current`` in
        # every mutator): passing it saves re-opening a DORMANT row's file that
        # ``_resolve_locked`` just read. A page row is a dict hit either way.
        stored_name = stored.name if stored is not None else self._stored_name(project.id)
        if stored_name is not None and stored_name.casefold() == name_key:
            return None
        for stored in self._projects.values():
            if stored.id != project.id and stored.name.casefold() == name_key:
                return stored
        return self._find_on_disk_by_name(project.name, exclude_id=project.id)

    def projects_for_session(self, session_id: str) -> list[Project]:
        """Derived reverse lookup: the projects this session is linked to.

        MEMBERSHIP, either list: a coordination link ("filed by") is still a
        link, and the scoping sets that use this reading — nameless
        ``/project show``, the TUI's ◆ set — are sets of ROWS, not liveness
        claims. The completion check narrows to ``sessions`` itself
        (``stale_projects_for_session``), so a filing can never make an
        unrelated session answer for a project it does not work on.

        PAGE-SCOPED, and silently so: the snapshot holds the store's most
        recently active rows only (``_MAX_ROWS``), so a link owned by a row that
        has aged off the page is not in this set. That is the same page every
        listing paints, and it is why the sets built on this reading (the ◆
        membership, the completion check) are page-scoped too — an addressed
        read by name or id still resolves the row. Documented, not redesigned
        (m2). A surface that must show EVERY linked row (the chat view's
        linked-projects tab) adds :meth:`projects_linked_off_page`.
        """
        with self._state_lock:
            self._refresh_if_needed()
            return list(self._by_session.get(session_id, ()))

    def projects_linked_off_page(self, session_id: str) -> list[Project]:
        """The rows linked to ``session_id`` that the recency page did NOT load.

        The complement of :meth:`projects_for_session`: together they answer
        "every project this session is linked to", page or no page. Kept a
        separate call rather than a flag on the page-scoped reading because the
        ◆ membership and the completion check are deliberately page-scoped (see
        that method), and a chat's linked-projects tab is not — the operator
        asked for ANY linked project, and a dormant row a session filed months
        ago is exactly the one a page cut hides.

        Cost is bounded the way :meth:`_find_on_disk_by_name` bounds it: a stat
        listing, then for each off-page row one raw read with a SUBSTRING
        prefilter on the session id (a row that never mentions the id is skipped
        without a ``json.loads``), and only a row that really carries the id in
        ``sessions``/``coordination_sessions`` pays the model build. Callers run
        it off the event loop and only when the page is truncated. The file
        rules are ``_row_files``' (no dot names, no symlinks, regular ``.json``)
        and a row whose id does not match its file name is refused, as on load.
        Unreadable rows are skipped: an invalid row is invisible to every reader.
        """
        if not session_id:
            return []
        with self._state_lock:
            self._refresh_if_needed()
            on_page = set(self._projects)
        try:
            row_files = self._row_files()
        except OSError:
            return []
        found: list[Project] = []
        for row in row_files:
            stem = row.path.stem
            if stem in on_page:
                continue
            try:
                text = row.path.read_text(encoding="utf-8")
            except OSError:
                continue
            if session_id not in text:
                continue
            try:
                data = json.loads(text)
            except ValueError:
                continue
            if not isinstance(data, dict):
                continue
            work = data.get("sessions")
            filed = data.get("coordination_sessions")
            if not (
                (isinstance(work, list) and session_id in work)
                or (isinstance(filed, list) and session_id in filed)
            ):
                continue
            try:
                project = _validate_stored_project(data)
            except Exception:  # noqa: BLE001 — an unreadable row is invisible
                continue
            if project.id == stem:
                found.append(project)
        return found

    @contextmanager
    def _persistence_lock(self, *, wait: float | None = None) -> Iterator[None]:
        """Serialize one registry mutation across processes.

        The sidecar lives INSIDE ``projects/`` as ``.lock`` and is never
        mistaken for a row (dot-prefixed entries are skipped by ``_load``).
        Every kernel attempt is non-blocking and the retry loop is bounded; a
        timeout raises :class:`ProjectRegistryLockTimeout` so the tool boundary
        can present contention as a recoverable state rather than a traceback.
        Modifications keep the full budget — a write that gives up has failed
        to do the thing the user asked for.
        """
        self.projects_dir.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.projects_dir / ".lock", os.O_CREAT | os.O_RDWR | O_BINARY, 0o600)
        acquired = False
        budget = _LOCK_TIMEOUT_S if wait is None else max(0.0, wait)
        deadline = time.monotonic() + budget
        try:
            while not acquired:
                acquired = _try_lock_exclusive(fd)
                if acquired:
                    break
                if time.monotonic() >= deadline:
                    raise ProjectRegistryLockTimeout(
                        "Timed out waiting for the projects registry lock; "
                        "retry after the other lop process finishes"
                    )
                time.sleep(_LOCK_RETRY_S)
            with self._state_lock:
                yield
        finally:
            if acquired:
                _unlock(fd)
            os.close(fd)

    def _save_project_locked(
        self,
        project: Project,
        *,
        name_checked: bool = False,
        stored: Project | None = None,
        replaces_progress: bool = False,
    ) -> Project:
        """Validate and publish ``project`` while ``_persistence_lock`` is held.

        ``name_checked`` says the caller already proved the name is free inside
        this same lock (``create_project`` does, via ``_raise_if_name_taken``).
        Without it the guard below rescans the whole store for a name the create
        path has just scanned, because the new row is not in the snapshot yet and
        the by-name fallback cannot see it (m5).

        ``replaces_progress`` is reserved for an explicitly submitted new report,
        not a refresh or a carried/project metadata update.
        """
        project_id = validate_project_id(project.id)
        if project._updates_omitted:
            raise ValueError("refusing to persist a lite project projection without full updates")
        # The write guard: a row from the future is readable but never
        # rewritten by this build (see the module docstring).
        if project.schema_version > PROJECT_SCHEMA:
            raise ProjectSchemaGuardError(
                f"project {project.name!r} was written by a newer local-operator "
                f"(schema {project.schema_version}); update this build to change it"
            )
        if stored is not None and stored.read_degradation is not None and not replaces_progress:
            raise ValueError(
                "This project's stored progress needs recovery; explicitly replace progress "
                "with a new report before saving other changes"
            )
        # The row is written in THIS build's format: stamp the current schema so
        # the guard above protects the fields this build adds — from its first
        # write on, an older build's later rewrite must refuse rather than
        # silently drop ``coordination_sessions`` / the assertion pair. A row
        # already at PROJECT_SCHEMA is untouched by this line, and an UNTOUCHED
        # old row stays at its old schema until something writes it (the
        # migration's "untouched rows stay 1" rule).
        if project.schema_version != PROJECT_SCHEMA:
            project.schema_version = PROJECT_SCHEMA
        occupant = None if name_checked else self._name_conflict(project, stored=stored)
        if occupant is not None:
            raise ProjectNameConflictError(f"project {project.name!r} already exists")
        target = self.projects_dir / f"{project_id}.json"
        if is_link(target):
            raise ValueError("refusing to save through a symlinked project row")
        text = _stored_project_text(project)
        self.projects_dir.mkdir(parents=True, exist_ok=True)
        existed = target.exists()
        _atomic_write_text(target, text)
        try:
            _fsync_dir(self.projects_dir)
        except BaseException:
            # A NEW row is not acknowledged unless its directory entry is
            # durable, so remove the unacknowledged row and a retry cannot
            # discover phantom success. An UPDATE keeps the just-replaced
            # bytes: ``os.replace`` has already overwritten the old revision,
            # and unlinking here would turn "possibly not durable" into
            # "definitely gone".
            if not existed:
                target.unlink(missing_ok=True)
                _fsync_dir(self.projects_dir)
            raise
        # The durable row no longer needs a recovered read projection. Drop
        # only its transient marker before publishing the live project.
        project._read_degradation = None
        old_entry = self._projects.get(project_id)
        was_loaded = old_entry is not None
        stored_entry = _to_lite_project(project) if self._lite else project
        self._projects[project_id] = stored_entry
        self._update_by_session_locked(old_entry, stored_entry)
        if self._lite:
            try:
                info = target.lstat()
            except OSError:
                self._full_detail_cache.pop(project_id, None)
            else:
                if _stat.S_ISREG(info.st_mode):
                    sig = (info.st_mtime_ns, info.st_ctime_ns, info.st_size, info.st_ino)
                    self._row_cache[f"{project_id}.json"] = (*sig, stored_entry)
                    self._cache_full_detail_locked(project_id, sig, project)
        # A save puts its row IN this snapshot, so the counts move with it —
        # otherwise a listing paints a row it still counts as hidden (M2). An
        # addressed update of a row past the page adds no FILE but does admit a
        # row; a create does both. ``page`` is clamped to the files on disk: it
        # cannot admit more rows than exist, and the page legitimately holds
        # ``_MAX_ROWS`` plus rows this process has written since the last load.
        counts = self._counts
        on_disk = counts.on_disk + (0 if existed else 1)
        page = counts.page if was_loaded else min(on_disk, counts.page + 1)
        self._counts = PageCounts(
            on_disk=on_disk,
            page=page,
            loaded=len(self._projects),
            refused=counts.refused,
        )
        self._dir_mtime_ns = self._dir_mtime()
        return project

    def _store_attachments(
        self, project_id: str, paths: Sequence[str | Path], *, now: float
    ) -> list[ProjectAttachment]:
        """Copy ``paths`` beside the project's row and describe the copies.

        Two-phase on purpose: every path is checked (exists, is a file, within
        the size cap) BEFORE any byte is copied, so one bad file cannot leave
        half an update's files orphaned with no metadata pointing at them. The
        copies live under ``<projects_dir>/attachments/<project id>/`` with a
        fresh unique name each (``<uuid><suffix>``), so two updates attaching
        the same source never collide and the original location is never
        referenced — a scratch directory gets reaped; the evidence must
        survive. Returns the metadata for the caller's new entry.
        """
        if not paths:
            return []
        if len(paths) > ATTACHMENTS_MAX:
            raise ValueError(f"at most {ATTACHMENTS_MAX} attachments per update (got {len(paths)})")
        sources: list[Path] = []
        for raw in paths:
            source = Path(str(raw)).expanduser()
            if not source.exists():
                raise ValueError(f"no file at {source}")
            if not source.is_file():
                raise ValueError(f"{source} is not a file")
            size = source.stat().st_size
            if size > ATTACHMENT_MAX_BYTES:
                raise ValueError(
                    f"{source.name!r} is {file_size_text(size)} — attachments "
                    f"are limited to {file_size_text(ATTACHMENT_MAX_BYTES)} each"
                )
            sources.append(source)
        target_dir = self.projects_dir / "attachments" / project_id
        target_dir.mkdir(parents=True, exist_ok=True)
        stamp = _utc_stamp(now)
        stored: list[ProjectAttachment] = []
        try:
            for source in sources:
                suffix = source.suffix.lower()
                destination = target_dir / f"{uuid.uuid4().hex}{suffix}"
                shutil.copyfile(source, destination)
                stored.append(
                    ProjectAttachment(
                        name=source.name,
                        kind=_attachment_kind(suffix),
                        path=str(destination),
                        bytes=destination.stat().st_size,
                        added_at=stamp,
                    )
                )
        except BaseException:
            # A copy that dies mid-loop (disk full, revoked read) must not
            # leave earlier copies with no entry pointing at them; the
            # caller's own guard covers everything after this returns
            # (agent review round 1, F1).
            self._reclaim_attachment_files(attachment.path for attachment in stored)
            raise
        return stored

    def _reclaim_attachment_files(self, paths: Iterable[str]) -> None:
        """Best-effort unlink of stored attachment files; never raises.

        Only paths UNDER this store's ``attachments/`` root are ever removed:
        a row is a JSON file a human can edit, so a hand-written path must not
        turn a reclaim into an arbitrary-file delete. Failures are ignored —
        a leftover file is a leak, not corruption, and a reclaim error must
        never fail the operation that triggered it (agent review round 1, F1).
        """
        root = (self.projects_dir / "attachments").resolve()
        for raw in paths:
            try:
                target = Path(str(raw))
                if target.resolve().is_relative_to(root):
                    target.unlink(missing_ok=True)
            except OSError:  # pragma: no cover - best-effort reclaim
                continue

    def _row_references_paths(self, project_id: str, paths: Sequence[str]) -> bool:
        """True when the ON-DISK row references any of ``paths``.

        Used by ``update_project``'s take-back guard to tell a failure raised
        BEFORE the row replace (nothing references the new files — take them
        back) from one raised AFTER it: ``_save_project_locked`` keeps the
        just-replaced bytes when the follow-up directory fsync fails, and the
        file policy must mirror the row policy — unlinking here would leave a
        live row pointing at a deleted file (agent review round 2, F3). The
        disk artifact is the ground truth for "did the replace stand", so the
        check reads it rather than trusting a flag through the call. An
        unreadable or unparseable row reads as True: keeping a file can at
        worst leak, while unlinking one a landed row points at corrupts.
        """
        wanted = {str(path) for path in paths}
        if not wanted:
            return False
        try:
            payload = json.loads(
                (self.projects_dir / f"{validate_project_id(project_id)}.json").read_text(
                    encoding="utf-8"
                )
            )
        except (OSError, ValueError):
            return True
        entries = payload.get("updates") if isinstance(payload, dict) else None
        for entry in entries if isinstance(entries, list) else []:
            if not isinstance(entry, dict):
                continue
            for attachment in entry.get("attachments") or []:
                if isinstance(attachment, dict) and str(attachment.get("path") or "") in wanted:
                    return True
        return False

    def create_project(
        self,
        fields: ProjectEdit,
        *,
        sessions: Sequence[str] = (),
        coordination_sessions: Sequence[str] = (),
        progress_reported_by: str = "",
        force_done: bool = False,
    ) -> Project:
        """Create one project from ``fields``; the name must be free.

        ``sessions`` is the WORKING auto-link; ``coordination_sessions`` is the
        provenance ("filed by") link. The ``project`` tool and ``/project new``
        pass the calling session to exactly one of them — the role decision is
        the write surface's (:func:`local_operator.aida.state.is_aida_session`
        separates the chief of staff's filings from a worker's link, and a
        manager filing for a worker will read the same way). The desktop create
        route passes none, so a UI-created project starts unlinked and is
        linked from the projects surface.
        """
        name = validate_project_name(fields.name or "")
        now = _utc_now()
        _refuse_temporary_sessions(self.config_dir, [*sessions, *coordination_sessions])
        with self._persistence_lock():
            # Unconditional refresh INSIDE the lock: an interval-gated snapshot
            # cannot prove uniqueness when another process wrote since our last
            # read.
            self._load()
            self._raise_if_name_taken(name)
            supplied = fields.model_fields_set
            status = fields.status or "active"
            if status == "done" and not force_done:
                # The done gate, same rule as update: a create that declares
                # the plan finished must have finished milestones, or say so.
                _refuse_done_if_incomplete(fields.milestones or [])
            if "completed_at" in supplied:
                completed_at = None if not fields.completed_at else fields.completed_at
            elif status == "done":
                # Setting status='done' with completed_at OMITTED stamps today
                # (the one convenience of the pair; the full rule is stated in
                # the tool description).
                completed_at = _today_iso()
            else:
                completed_at = None
            project = Project(
                schema_version=PROJECT_SCHEMA,
                id=uuid.uuid4().hex,
                name=name,
                description=(fields.description or "").strip(),
                owner=fields.owner,
                team=fields.team,
                title=fields.title,
                status=status,
                progress=fields.progress or "",
                progress_updated_at=now if (fields.progress or "") else None,
                progress_reported_by=(progress_reported_by if (fields.progress or "") else ""),
                updates=(
                    [
                        ProjectUpdateEntry(
                            at=_utc_stamp(now),
                            text=fields.progress or "",
                            by=progress_reported_by,
                        )
                    ]
                    if (fields.progress or "")
                    else []
                ),
                tags=list(fields.tags or []),
                sessions=list(sessions),
                coordination_sessions=list(coordination_sessions),
                created_at=now,
                updated_at=now,
                start_date=fields.start_date or None,
                target_date=fields.target_date or None,
                completed_at=completed_at,
                estimate=fields.estimate,
                estimate_unit=fields.estimate_unit or "points",
                milestones=list(fields.milestones or []),
            )
            return self._save_project_locked(project, name_checked=True)

    def update_project(
        self,
        project_id: str,
        fields: ProjectEdit,
        *,
        reporter: str = "",
        attachments: Sequence[str | Path] = (),
        force_done: bool = False,
    ) -> ProjectUpdate:
        """Merge ``fields`` into one project under the store lock.

        Per-field last-writer-wins: only the fields present in
        ``fields.model_fields_set`` are touched, so two sessions updating
        different fields serialize without clobbering. The progress rule is
        refresh ≠ update (P3): an identical-NORMALIZED re-send on a STALE record
        is a refresh — no append, an assertion pair written, the content clock
        UNMOVED so the stale badge keeps telling the truth; an identical
        re-send on a FRESH record is a no-op; everything else — near-identical
        text included, there is deliberately no similarity heuristic — is an
        update that writes, stamps, and APPENDS one entry to the history
        (clearing the assertion, which described superseded text).

        ``attachments`` rides that new entry: the paths are copied into the
        store and described on it. Attaching without a new line (a refresh, an
        identical re-send, a clear, or an update that omits ``progress``) is
        refused, because there would be no entry for the files to belong to.
        """
        project_id = validate_project_id(project_id)
        now = _utc_now()
        with self._persistence_lock():
            self._load()
            current = self._resolve_locked(project_id)
            candidate = current.model_copy(deep=True)
            supplied = fields.model_fields_set
            changed = False
            refreshed = False

            if "name" in supplied and fields.name is not None:
                candidate.name = fields.name
            if "description" in supplied and fields.description is not None:
                candidate.description = fields.description.strip()
            if "tags" in supplied and fields.tags is not None:
                candidate.tags = list(fields.tags)
            if "owner" in supplied:
                candidate.owner = fields.owner
            if "team" in supplied:
                candidate.team = fields.team
            if "title" in supplied:
                candidate.title = fields.title
            if "start_date" in supplied:
                candidate.start_date = fields.start_date or None
            if "target_date" in supplied:
                candidate.target_date = fields.target_date or None
            if "estimate" in supplied and fields.estimate is not None:
                candidate.estimate = fields.estimate
            if "estimate_unit" in supplied and fields.estimate_unit is not None:
                candidate.estimate_unit = fields.estimate_unit
            if "milestones" in supplied and fields.milestones is not None:
                candidate.milestones = list(fields.milestones)

            # completed_at and status interact, so the rule lives here once:
            #   * completed_at provided ("" clears / a date sets) wins.
            #   * else a transition INTO "done" stamps today.
            #   * moving away from done leaves the date untouched.
            if "completed_at" in supplied:
                candidate.completed_at = fields.completed_at or None
            if "status" in supplied and fields.status is not None:
                if fields.status == "done" and not force_done:
                    # The done gate: a plan closes when its milestones do, or
                    # when the caller says so explicitly. Checked against the
                    # MERGED list, so a deliberate same-call replace to a
                    # complete set can close the plan in one move; no
                    # milestones means nothing to prove (see the helper).
                    _refuse_done_if_incomplete(candidate.milestones)
                was_done = current.status == "done"
                candidate.status = fields.status
                if fields.status == "done" and not was_done and "completed_at" not in supplied:
                    candidate.completed_at = _today_iso()

            progress_changed, refreshed, dropped, stored_attachments = (
                self._apply_progress_update_locked(
                    candidate,
                    current,
                    progress=fields.progress,
                    progress_supplied="progress" in supplied,
                    reporter=reporter,
                    attachments=attachments,
                    now=now,
                )
            )
            if progress_changed:
                changed = True

            # Re-validate the merged candidate through the model's own rules
            # before anything touches disk (dates order, caps, grammar).
            try:
                candidate = Project.model_validate(candidate.model_dump(mode="json", by_alias=True))
                candidate._read_degradation = current.read_degradation
                if candidate == current:
                    # Pydantic equality covers every field, so "nothing moved" is
                    # provable rather than inferred from the changed flags.
                    return ProjectUpdate(current, changed=False, refreshed=refreshed)
                if not changed:
                    # A merged value differs from the stored one only through
                    # equality above; reaching here with changed=False means the
                    # diff came from normalisation, which still deserves a write.
                    changed = True
                candidate.updated_at = now
                saved = self._save_project_locked(
                    candidate,
                    stored=current,
                    replaces_progress=progress_changed
                    and not refreshed
                    and bool(candidate.progress),
                )
            except BaseException:
                # A refusal raised BEFORE the row replace (name conflict,
                # schema guard, validation, a write that never published) must
                # take back the files this call already copied: an orphaned
                # copy has no entry to point at it (agent review round 1, F1).
                # AFTER the replace the file policy MIRRORS the row policy:
                # ``_save_project_locked`` deliberately keeps the just-replaced
                # bytes when the follow-up directory fsync fails, so the files
                # those bytes reference must be kept with them — unlinking
                # would leave a live row pointing at a deleted file (agent
                # review round 2, F3). "The replace stood" is read from disk,
                # the artifact the decision is about.
                if stored_attachments and not self._row_references_paths(
                    project_id, [attachment.path for attachment in stored_attachments]
                ):
                    self._reclaim_attachment_files(
                        attachment.path for attachment in stored_attachments
                    )
                raise
            # What the cap drops is TEXT-ONLY by construction, so there is
            # nothing to reclaim: eviction no longer touches attachment files.
            # ``_reclaim_attachment_files`` stays for the pre-save take-back
            # guard above and for ``delete_project``, where the row itself is
            # going away (agent review round 1, F1).
            return ProjectUpdate(saved, changed=changed, refreshed=refreshed, dropped=dropped)

    def _apply_progress_update_locked(
        self,
        candidate: Project,
        current: Project,
        *,
        progress: str | None,
        progress_supplied: bool,
        reporter: str,
        attachments: Sequence[str | Path],
        now: float,
    ) -> tuple[bool, bool, int, list[ProjectAttachment]]:
        """Apply refresh-vs-append, attachments, and evidence-preserving trim on ``candidate``.

        Shared by :meth:`update_project` and :meth:`set_milestone_with_progress`
        so milestone+progress updates obey the exact same classification,
        attachment contract, and ``UPDATES_MAX`` trim rules under one store lock.
        Returns ``(changed, refreshed, dropped, stored_attachments)``.
        """
        new_text = (progress or "") if progress_supplied else ""
        if progress_supplied and len(new_text) > PROGRESS_MAX:
            raise ValueError(
                f"project 'progress' is over the {PROGRESS_MAX}-character cap "
                f"(submitted {len(new_text)}) — shorten it; earlier updates stay in the history."
            )
        # The classification, computed before any mutation: normalized
        # equality is refresh, normalized difference is update, empty is
        # clear. There is NO similarity threshold (see _normalize_progress).
        new_normalized = _normalize_progress(new_text)
        stored_normalized = _normalize_progress(current.progress)
        recovering = current.read_degradation is not None
        # Echoing the display projection is not a replacement: a caller
        # saving other fields may send the text it just read back unchanged.
        appends = bool(new_normalized) and new_normalized != stored_normalized
        # The attachment contract, checked BEFORE any mutation: files
        # attach to the entry a NEW line appends, so a refresh, an identical
        # re-send, a clear or an update without ``progress`` has nothing to
        # carry them.
        if attachments and not appends:
            raise ValueError(
                "attachments ride a NEW progress line: send progress=<text> "
                "with attach in the same update (a refresh, an identical "
                "re-send or a clear appends no entry to carry them)"
            )
        stored_attachments: list[ProjectAttachment] = []
        changed = False
        refreshed = False
        dropped = 0
        if progress_supplied:
            if appends:
                candidate.progress = new_text
                candidate.progress_updated_at = now
                candidate.progress_reported_by = reporter
                # The old assertion described superseded text; an append is
                # exactly what clears it (T3's clock rule).
                candidate.progress_refreshed_at = None
                candidate.progress_refreshed_by = ""
                stored_attachments = self._store_attachments(candidate.id, attachments, now=now)
                appended = [
                    *candidate.updates,
                    ProjectUpdateEntry(
                        at=_utc_stamp(now),
                        text=new_text,
                        by=reporter,
                        attachments=stored_attachments,
                    ),
                ]
                # THE CAP TRIMS TEXT, NEVER EVIDENCE. An entry that carries
                # attachments is kept even when it is older than the newest
                # UPDATES_MAX entries: the entry is the only record
                # ATTRIBUTING a file to a history line, so dropping it
                # orphans the evidence from every surface — the file still
                # exists on disk, but no row, receipt or renderer names it.
                # (Deleting the ROW removes its attachment directory, which
                # is the one place the files themselves are reclaimed.)
                # Only text-only entries are dropped, oldest first, and
                # their count rides the receipt. Order is preserved:
                # protected parents stay ahead of the kept tail.
                if recovering:
                    # A repair supersedes the current report, not its history.
                    candidate.updates = appended
                else:
                    keep = appended[-UPDATES_MAX:]
                    overflow = appended[:-UPDATES_MAX]
                    protected = [entry for entry in overflow if entry.attachments]
                    candidate.updates = [*protected, *keep]
                    dropped = len(overflow) - len(protected)
                changed = True
            elif not new_normalized:
                # An empty (or whitespace-only) snippet IS "no progress
                # recorded": clearing the text clears BOTH pairs with it —
                # the freshness pair and the refresh assertion, which
                # described text that no longer exists — so a reader never
                # sees a timestamp over nothing.
                candidate.progress = ""
                candidate.progress_updated_at = None
                candidate.progress_reported_by = ""
                candidate.progress_refreshed_at = None
                candidate.progress_refreshed_by = ""
                changed = True
            elif progress_is_stale(candidate, now=now, window=stale_after_s(self.config_dir)):
                # REFRESH: identical-normalized text on a stale record. No
                # append and the content clock is NEVER moved — the stale
                # badge keeps reading the truth about content age — while
                # the assertion pair quiets the completion check for one
                # window. The checker is attributed separately from the
                # reporter: the line's authorship did not change.
                candidate.progress_refreshed_at = now
                candidate.progress_refreshed_by = reporter
                changed = True
                refreshed = True
            # else: identical-normalized text on a fresh record — the
            # documented no-op, no write ("no reason to send it every turn").
        return changed, refreshed, dropped, stored_attachments

    def refresh_project(self, project_id: str, *, reporter: str = "") -> ProjectUpdate:
        """Record a CHECK that the stored progress line still describes reality.

        The textless ``op='refresh'``: an identical-normalized re-send reaches
        the same mechanics through :meth:`update_project`. Appends nothing and
        never moves the content clock (``progress_updated_at``) — the line is
        unchanged — but sets the assertion pair, which is what quiets the
        completion check for one window. Allowed only when the record is
        content-stale: on a fresh record a refresh is a no-op ("no reason to
        send it every turn"), and a record with no progress at all has nothing
        to assert about (the first honest line is the right act — and one with
        no text would render a sentence about content that does not exist).
        """
        project_id = validate_project_id(project_id)
        with self._persistence_lock():
            self._load()
            current = self._resolve_locked(project_id)
            if not _normalize_progress(current.progress):
                return ProjectUpdate(current, changed=False, refreshed=False)
            now = _utc_now()
            window = stale_after_s(self.config_dir)
            if not progress_is_stale(current, now=now, window=window):
                return ProjectUpdate(current, changed=False, refreshed=False)
            candidate = current.model_copy(deep=True)
            candidate.progress_refreshed_at = now
            candidate.progress_refreshed_by = _attribution(reporter, "progress_refreshed_by")
            candidate.updated_at = now
            saved = self._save_project_locked(candidate, stored=current)
            return ProjectUpdate(saved, changed=True, refreshed=True)

    def link_session(
        self,
        project_id: str,
        session_id: str,
        *,
        role: Literal["work", "coordination"] = "work",
    ) -> tuple[Project, bool]:
        """Link one session to one project under ``role``. Returns ``(project, changed)``.

        ``role`` names WHICH list the link belongs to: ``work`` (default — the
        session drives the stream, feeds liveness counts and the completion
        check) or ``coordination`` ("filed by" — provenance only). The caller
        DECIDES the role at the write surface (the tool and ``/project new``
        ask ``is_aida_session``); the store only enforces the one representation
        rule. An id already linked under the requested role is a no-op; an id
        linked under the OTHER role MOVES between lists — that move is how a
        misfired migration demotion is restored with one ``op='link'``. The
        two lists share the one cap, and a move never grows it.
        """
        if role not in ("work", "coordination"):
            raise ValueError("role must be 'work' or 'coordination'")
        project_id = validate_project_id(project_id)
        session_id = _validate_sessions([session_id])[0]
        _refuse_temporary_sessions(self.config_dir, [session_id])
        target = "sessions" if role == "work" else "coordination_sessions"
        other = "coordination_sessions" if role == "work" else "sessions"
        with self._persistence_lock():
            self._load()
            current = self._resolve_locked(project_id)
            if session_id in getattr(current, target):
                return current, False
            linked = session_id in current.sessions or session_id in current.coordination_sessions
            if (
                not linked
                and len(current.sessions) + len(current.coordination_sessions) >= SESSIONS_MAX
            ):
                raise ValueError(
                    f"project {current.name!r} already has {SESSIONS_MAX} linked "
                    "sessions; unlink one first"
                )
            candidate = current.model_copy(deep=True)
            setattr(candidate, other, [s for s in getattr(candidate, other) if s != session_id])
            setattr(candidate, target, [*getattr(candidate, target), session_id])
            candidate.updated_at = _utc_now()
            return self._save_project_locked(candidate, stored=current), True

    def unlink_session(self, project_id: str, session_id: str) -> tuple[Project, bool]:
        """Unlink one session from one project, from EITHER list. Returns ``(project, removed)``.

        Target by id across both lists: the caller states "this session should
        not be linked", and which list held it is bookkeeping a reader should
        not have to look up first.
        """
        project_id = validate_project_id(project_id)
        session_id = _validate_sessions([session_id])[0]
        with self._persistence_lock():
            self._load()
            current = self._resolve_locked(project_id)
            if (
                session_id not in current.sessions
                and session_id not in current.coordination_sessions
            ):
                return current, False
            candidate = current.model_copy(deep=True)
            candidate.sessions = [s for s in candidate.sessions if s != session_id]
            candidate.coordination_sessions = [
                s for s in candidate.coordination_sessions if s != session_id
            ]
            candidate.updated_at = _utc_now()
            return self._save_project_locked(candidate, stored=current), True

    def adopt_carried(self, row: Mapping[str, Any], session_id: str) -> tuple[Project, str]:
        """Merge a project row carried by a mesh move into THIS store.

        WHY (2026-11-13 move, Mac → lop-remote-node-2): the moved session was
        linked to ``secret-guardrails-relax``, but the store is per-device, so on
        the node its ``project`` calls answered "no project named". The move now
        carries every project the session is linked to and this merges each one.

        Rules: a row NAMED the same here (case-insensitive) is MERGED — the moved
        session is linked, the progress history is unioned on ``(at, text, by)``
        in time order, and the newer progress line wins; every other field keeps
        this device's value. Otherwise the row is CREATED under its own id (a
        fresh id if that one is taken). Attachments are NOT carried: their files
        live in the source's store, so carried history entries arrive without
        them (the caller states that). The source row is never touched — other
        sessions may still link it there. Returns ``(project, "merged"|"created"
        |"unchanged"|"unlinked")``. ``"unlinked"`` (review r1 N2): the same-named
        row here already holds :data:`SESSIONS_MAX` links, so the history merged
        but the moved session could NOT be linked — said, never reported as a
        plain merge.

        RECEIVER-SIDE BOUNDS (review r1 M1, reproduced as a 14 MB row): the rows
        come off the wire from a peer, so the sender's trim is not trusted. Each
        carried entry's ``text`` is cut to :data:`PROGRESS_MAX` (the model sets no
        max on it), and a merged history gets the same text-only
        :data:`UPDATES_MAX` trim an append applies. The count/byte caps on the
        whole carry live with the caller (``network/carry.adopt_projects``).
        """
        session_id = _validate_sessions([session_id])[0]
        incoming = dict(row)
        incoming["sessions"] = [session_id]
        incoming["coordination_sessions"] = []
        incoming["updates"] = [
            {
                **dict(entry),
                "text": str(entry.get("text") or "")[:PROGRESS_MAX],
                "attachments": [],
            }
            for entry in (row.get("updates") or [])
            if isinstance(entry, Mapping)
        ][-UPDATES_MAX:]
        carried = Project.model_validate(incoming)
        with self._persistence_lock():
            self._load()
            current = self._find_cached_project_by_name(carried.name) or self._find_on_disk_by_name(
                carried.name
            )
            if current is not None and current._updates_omitted:
                current = self._read_row_from_disk(current.id)
            if current is None:
                candidate = carried.model_copy(deep=True)
                if (self.projects_dir / f"{candidate.id}.json").exists():
                    candidate.id = uuid.uuid4().hex
                candidate.updated_at = _utc_now()
                return self._save_project_locked(candidate), "created"
            candidate = current.model_copy(deep=True)
            changed = False
            unlinked = False
            if session_id not in candidate.sessions and session_id not in (
                candidate.coordination_sessions
            ):
                if len(candidate.sessions) + len(candidate.coordination_sessions) < SESSIONS_MAX:
                    candidate.sessions = [*candidate.sessions, session_id]
                    changed = True
                else:
                    unlinked = True
            seen = {(e.at, e.text, e.by) for e in candidate.updates}
            extra = [e for e in carried.updates if (e.at, e.text, e.by) not in seen]
            if extra:
                merged = sorted([*candidate.updates, *extra], key=lambda e: e.at)
                # The append's own rule (see ``update_project``): trim TEXT-ONLY
                # entries past UPDATES_MAX, never one that attributes a file.
                overflow = merged[:-UPDATES_MAX] if len(merged) > UPDATES_MAX else []
                keep = merged[-UPDATES_MAX:]
                candidate.updates = [*[e for e in overflow if e.attachments], *keep]
                changed = True
            if (carried.progress_updated_at or 0) > (candidate.progress_updated_at or 0):
                candidate.progress = carried.progress
                candidate.progress_updated_at = carried.progress_updated_at
                candidate.progress_reported_by = carried.progress_reported_by
                changed = True
            if not changed:
                return current, "unlinked" if unlinked else "unchanged"
            candidate.updated_at = _utc_now()
            saved = self._save_project_locked(candidate, stored=current)
            return saved, "unlinked" if unlinked else "merged"

    def set_milestone_with_progress(
        self,
        project_id: str,
        fields: MilestoneEdit,
        *,
        progress: str | None = None,
        reporter: str = "",
        attachments: Sequence[str | Path] = (),
    ) -> MilestoneUpdate:
        """Atomically update one milestone and an optional progress line + attachments.

        Runs both mutations under ONE ``_persistence_lock()`` acquisition so a
        milestone completion and its dated key-results line + evidence land in
        a single atomic row write — and any validation or attachment refusal
        aborts before the row touches disk (zero partial state).
        """
        project_id = validate_project_id(project_id)
        supplied = fields.model_fields_set
        progress_supplied = progress is not None
        now = _utc_now()
        with self._persistence_lock():
            self._load()
            current = self._resolve_locked(project_id)
            candidate = current.model_copy(deep=True)
            wanted = fields.name.casefold()
            index = next(
                (i for i, m in enumerate(candidate.milestones) if m.name.casefold() == wanted),
                None,
            )
            if fields.remove:
                if index is None:
                    raise KeyError(f"no milestone named {fields.name!r}")
                del candidate.milestones[index]
                action = "removed"
            elif index is None:
                candidate.milestones.append(
                    ProjectMilestone(
                        name=fields.name,
                        target_date=(
                            None if fields.target_date in (None, "") else fields.target_date
                        ),
                        completed_at=_today_iso() if fields.completed else None,
                    )
                )
                action = "added"
            else:
                milestone = candidate.milestones[index]
                before = milestone.model_dump(mode="json")
                if "target_date" in supplied:
                    milestone.target_date = fields.target_date or None
                if fields.completed is not None:
                    # NOTE: a re-completion re-stamps to today; the prior date
                    # is not kept (restoring it would need a completion
                    # history — a store-schema change, deferred in the UX
                    # round 1 remediation record).
                    milestone.completed_at = _today_iso() if fields.completed else None
                if milestone.model_dump(mode="json") == before:
                    action = "unchanged"
                else:
                    candidate.milestones[index] = ProjectMilestone.model_validate(
                        milestone.model_dump(mode="json")
                    )
                    action = "updated"
            if action != "unchanged":
                # The shared validator runs on the whole list BEFORE any
                # attachment file is copied, so a milestone refusal never
                # touches the attachment directory.
                candidate.milestones = validate_milestones(candidate.milestones)

            progress_changed, progress_refreshed, dropped, stored_attachments = (
                self._apply_progress_update_locked(
                    candidate,
                    current,
                    progress=progress,
                    progress_supplied=progress_supplied,
                    reporter=reporter,
                    attachments=attachments,
                    now=now,
                )
            )
            if action == "unchanged" and not progress_changed:
                # Nothing supplied (or nothing moved): report the truthful
                # no-change instead of churning ``updated_at`` on the row.
                return MilestoneUpdate(
                    current,
                    action="unchanged",
                    progress_changed=False,
                    progress_refreshed=progress_refreshed,
                )
            try:
                candidate = Project.model_validate(candidate.model_dump(mode="json", by_alias=True))
                candidate._read_degradation = current.read_degradation
                if candidate == current:
                    return MilestoneUpdate(
                        current,
                        action="unchanged",
                        progress_changed=False,
                        progress_refreshed=progress_refreshed,
                    )
                candidate.updated_at = now
                saved = self._save_project_locked(
                    candidate,
                    stored=current,
                    replaces_progress=(
                        progress_changed and not progress_refreshed and bool(candidate.progress)
                    ),
                )
            except BaseException:
                if stored_attachments and not self._row_references_paths(
                    project_id, [attachment.path for attachment in stored_attachments]
                ):
                    self._reclaim_attachment_files(
                        attachment.path for attachment in stored_attachments
                    )
                raise
            return MilestoneUpdate(
                saved,
                action=action,
                progress_changed=progress_changed,
                progress_refreshed=progress_refreshed,
                dropped=dropped,
            )

    def set_milestone(self, project_id: str, fields: MilestoneEdit) -> tuple[Project, str]:
        """Add, update or remove one milestone by name. Returns ``(project, action)``.

        ``action`` is ``"added"``, ``"updated"`` or ``"removed"`` — the receipt
        the tool and the routes report. Renaming is remove + add, documented
        and deliberate: two names in one call is a rename vocabulary the surgical
        op does not need.
        """
        outcome = self.set_milestone_with_progress(project_id, fields)
        return outcome.project, outcome.action

    def delete_project(self, project_id: str) -> None:
        """Permanently remove one row. Session directories are never touched."""
        project_id = validate_project_id(project_id)
        with self._persistence_lock():
            # Delete participates in the same ordering as save, so a
            # delete-recreate-stale-save sequence has one unambiguous winner.
            self._load()
            # Whether the PAGE admitted this row: it decides whether the delete
            # shrinks ``loaded`` and ``page`` or only ``on_disk``.
            was_loaded = project_id in self._projects
            current = self._resolve_locked(project_id)
            if current.schema_version > PROJECT_SCHEMA:
                # The GUARD covers removal too, deliberately: a row written by a
                # newer build holds fields this one cannot render, so deleting it
                # would destroy data the deleter was never shown. The remedy is
                # the same sentence every mutation uses (update this build).
                raise ProjectSchemaGuardError(
                    f"project {current.name!r} was written by a newer local-operator "
                    f"(schema {current.schema_version}); update this build before deleting it"
                )
            target = self.projects_dir / f"{project_id}.json"
            if is_link(target):
                raise ValueError("refusing to delete a symlinked project row")
            # Remove the on-disk copy FIRST: if the unlink fails, the cache
            # still agrees with disk and the row remains visible.
            if target.exists():
                target.unlink()
                _fsync_dir(self.projects_dir)
                # The mirror of the create's increment: the file leaves the
                # store, and the snapshot loses the row only if the page had
                # admitted it (a row deleted from the dormant tail was never in
                # ``loaded``, so its ``page`` count must not shrink either).
                counts = self._counts
                self._counts = PageCounts(
                    on_disk=max(0, counts.on_disk - 1),
                    page=max(0, counts.page - (1 if was_loaded else 0)),
                    loaded=max(0, counts.loaded - (1 if was_loaded else 0)),
                    refused=counts.refused,
                )
            # The row is gone; reclaim its copied-in files. Best-effort — a
            # leftover directory is a leak, never a reason to fail a delete
            # that already happened (agent review round 1, F1).
            shutil.rmtree(self.projects_dir / "attachments" / project_id, ignore_errors=True)
            old_entry = self._projects.pop(project_id, None)
            self._update_by_session_locked(old_entry, None)
            self._row_cache.pop(f"{project_id}.json", None)
            self._full_detail_cache.pop(project_id, None)
            self._dir_mtime_ns = self._dir_mtime()


# ---------------------------------------------------------------------------
# The view composer
# ---------------------------------------------------------------------------


def _load_subagent_summary(session_dir: Path) -> dict[str, Any] | None:
    """``{"running", "settled", "names"}`` from the roster sidecar, or ``None``.

    A missing sidecar and an unreadable one both read ``None`` ("no roster"),
    never zeroes: a session that never launched a child has no sidecar, and a
    0/0 summary would claim an empty roster it cannot prove.
    """
    path = session_dir / "subagent-roster.v1.json"
    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict) or payload.get("version") != 1:
        return None
    jobs = payload.get("jobs")
    if not isinstance(jobs, list):
        return None
    running = 0
    settled = 0
    names: list[str] = []
    for job in jobs:
        if not isinstance(job, dict):
            continue
        status = str(job.get("status", ""))
        label = str(job.get("label", "") or job.get("id", ""))
        if status == "running":
            running += 1
            if len(names) < 5:
                names.append(label)
        else:
            settled += 1
    for job in jobs:
        if len(names) >= 5:
            break
        if isinstance(job, dict) and str(job.get("status", "")) != "running":
            names.append(str(job.get("label", "") or job.get("id", "")))
    return {"running": running, "settled": settled, "names": names[:5]}


def _load_todo_summary(session_dir: Path) -> dict[str, int] | None:
    """``{"open", "total"}`` from the newest ``todo_snapshot`` row, or ``None``.

    The bounded backward scan (``read_latest_custom``) answers a one-row
    question without parsing the journal: transcripts reach tens of MB, and a
    project view must never pay a full parse for a count. A session that never
    persisted a snapshot reads ``None`` ("unknown"), never 0.
    """
    from local_operator.session.transcript import read_latest_custom

    details = read_latest_custom(session_dir, "todo_snapshot")
    if not details:
        return None
    items = details.get("items")
    if not isinstance(items, list):
        return None
    total = 0
    open_count = 0
    for phase in items:
        if not isinstance(phase, dict):
            continue
        rows = phase.get("items")
        if not isinstance(rows, list):
            continue
        for item in rows:
            if not isinstance(item, dict):
                continue
            total += 1
            if item.get("status") == "pending":
                open_count += 1
    return {"open": open_count, "total": total}


def scan_runtime_states(config_dir: Path) -> dict[str, dict[str, Any]]:
    """One runtime scan, keyed by session id, in the view payload's own shape.

    THE one audit of "is each session running, and where", read by
    :func:`build_project_view` and by callers that compose MANY projects (the
    desktop listing counts live sessions per row): one scan serves the whole
    call, so a listing of N projects does not walk the runtime registry N times.

    READER MODE (``reap=False``): a view must leave ``run/mobile``
    byte-identical — the record on disk is evidence a later "why did this die"
    question reads, and reaping is somebody else's job (every ``lop sessions``
    and every interactive boot sweeps). The run directory's EXISTENCE is checked
    first, so a machine that has never run a runtime does not get one created by
    a project view. Any failure degrades to an empty map: reading a project
    never fails on runtime state.
    """
    from local_operator.session.runtime import registry as runtime_registry
    from local_operator.session.runtime.types import RUN_DIRNAME

    root = Path(config_dir)
    by_session: dict[str, list[Any]] = {}
    if (root / RUN_DIRNAME).is_dir():
        try:
            for record, state in runtime_registry.scan(root, reap=False):
                by_session.setdefault(record.session_id, []).append((record, state))
        except Exception:  # noqa: BLE001 — a view never fails on runtime state
            logger.debug("could not scan runtime records", exc_info=True)

    states: dict[str, dict[str, Any]] = {}
    for session_id, records in by_session.items():
        picked = _pick_record(records)
        if picked is None:
            continue
        record, state = picked
        states[session_id] = {
            "state": state,
            "busy": bool(getattr(record, "busy", False)),
            "heartbeat_age_s": max(0.0, time.time() - record.heartbeat_at),
            "pid": record.pid,
        }
    return states


def _pick_record(records: list[Any]) -> Any | None:
    """The best record for one session id: live beats wedged beats stale, then newest."""
    rank = {"live": 2, "wedged": 1, "stale": 0}
    best: Any | None = None
    for record, state in records:
        if best is None:
            best = (record, state)
            continue
        best_record, best_state = best
        if (rank.get(state, 0), record.heartbeat_at) > (
            rank.get(best_state, 0),
            best_record.heartbeat_at,
        ):
            best = (record, state)
    return best


#: The runtime vocabulary this view already speaks (``live``/``wedged``/
#: ``stopped``), from a peer listing row's ``live_state`` token
#: (``peer_rows._live_state``'s four words, or ``""`` for a cold/stored row).
#: ``busy`` is True ONLY where the peer claimed a running turn; a live but idle
#: or watched session is ``False``, and every other state is ``None`` — no
#: claim either way, exactly like a local row with no runtime record.
_PEER_STATES: dict[str, tuple[str, bool | None]] = {
    "busy": ("live", True),
    "idle": ("live", False),
    "attached": ("live", False),
    "wedged": ("wedged", None),
    "": ("stopped", None),
}


def _holder(
    kind: str,
    *,
    device_id: str | None = None,
    device_name: str | None = None,
    source: str | None = None,
    title: str | None = None,
    state: str | None = None,
    busy: bool | None = None,
    listing_age_s: float | None = None,
) -> dict[str, Any]:
    """ONE shape for every holder answer, so a renderer never branches on keys."""
    return {
        "kind": kind,
        "device_id": device_id,
        "device_name": device_name,
        "source": source,
        "title": title,
        "state": state,
        "busy": busy,
        "listing_age_s": listing_age_s,
    }


def _holder_resolver(root: Path) -> Callable[[str], dict[str, Any] | None]:
    """Who holds a linked session that has NO directory here — CACHE-ONLY.

    WHY (remote-parity lane, 2026-11-25). A session minted on a peer (placement
    ``peer``, pinned to that device) never gets a directory on this one, so the
    view used to report it ``exists: False`` and the ``project`` tool printed
    ``[missing] — no session directory`` — the sentence the projects guide tells
    agents to unlink. The holder answer below lets every reader say "node2 holds
    it" instead, from metadata this device ALREADY has and is authorized to show:

    1. **Tombstones + membership** (``network.projection.read_tombstones``): a
       session this device handed away names its new device. Honoured only when
       that device is a CURRENT active member of one of this device's networks —
       the same rule ``projection.locate_owner`` applies — and a tombstone naming
       anyone else is ignored WITHOUT surfacing its device id or name.
    2. **The peer-listing cache** (``session.peer_rows``' module cache, the one the
       sidebar poll and ``seed_peer_row`` fill). Peeked through
       :func:`peer_rows.cached_listing` — never ``read_listing`` /
       ``peer_session_rows``, which DIAL the relay on a cold or expired cache. The
       cache is keyed by root, ``""`` for a root-less caller; the ``""`` entry is
       consulted only when ``root`` IS the default config dir, so an isolated
       root (every test, every capture) never reads a real install's answer.
       A row from a device outside the membership is ignored too.

    Answers ``None`` (no holder block; the row stays byte-identical to the
    pre-mesh view) on a device in no network at all. Otherwise every miss is
    ``unresolved`` — "not here, and no peer listing names it", which is NOT proof
    of deletion: the listing is a TTL'd cache that a process without a sidebar
    may never have filled. A peer that did not answer the last listing (an
    ``UnansweredPeer``, or a cached row stamped ``reachable=False``) is
    ``unreachable``: its device is named, but no title or other row metadata
    rides along, because the listing could not vouch for any of it.

    COST INVARIANT: this is called once per :func:`build_project_view` and only
    when some row lacks a directory; the membership, tombstone and cache reads
    happen at most ONCE per call, lazily on the first lookup, and the whole thing
    short-circuits on a missing ``network/networks`` directory. No relay call, no
    runtime wake, no per-row read — the TUI composes many projects per refresh
    (``tui/app.py``), and a dial here would put a peer's latency on that path.
    """
    from local_operator import paths

    networks = root / "network" / "networks"
    if not networks.is_dir():
        return lambda _session_id: None

    state: dict[str, Any] = {}

    def _load() -> dict[str, Any]:
        if state:
            return state
        from local_operator.network import store
        from local_operator.network.projection import read_tombstones
        from local_operator.session import peer_rows

        try:
            records = store.list_networks(root)
        except Exception:  # noqa: BLE001 — an unreadable store is "no network known"
            logger.debug("could not read network records", exc_info=True)
            records = []
        selves: set[str] = set()
        members: dict[str, str] = {}
        for record in records:
            if record.self_device_id:
                selves.add(record.self_device_id)
                own = record.member(record.self_device_id)
                if own is not None:
                    selves.update(str(item) for item in (own.previous_ids or ()))
            for member in record.active_members():
                members.setdefault(member.device_id, member.name or "")
        for device_id in selves:
            members.pop(device_id, None)
        if not records:
            # An empty (or wholly unreadable) store is "in no network": the
            # zero-peer answer, with no tombstone or cache read behind it.
            state.update(records=False)
            return state

        rows: list[Any] = []
        unanswered: dict[str, str] = {}
        ages: list[float] = []
        keys: list[Path | None] = [root]
        try:
            if root.resolve() == paths.config_dir().resolve():
                keys.append(None)
        except OSError:
            pass
        for key in keys:
            cached = peer_rows.cached_listing(key)
            if cached is None:
                continue
            rows.extend(cached[0])
            for peer in cached[1]:
                unanswered.setdefault(str(peer.device_id), str(peer.name or ""))
            age = peer_rows.listing_age_s(key)
            # ``inf`` is an entry only ``seed_peer_row`` wrote: never a listing,
            # so it has no age to claim (and JSON cannot carry it).
            if age is not None and math.isfinite(age):
                ages.append(max(0.0, age))
        state.update(
            records=bool(records),
            members=members,
            tombstones=read_tombstones(root),
            rows=rows,
            unanswered=unanswered,
            age=min(ages) if ages else None,
        )
        return state

    def resolve(session_id: str) -> dict[str, Any] | None:
        facts = _load()
        if not facts["records"]:
            return None
        members: dict[str, str] = facts["members"]
        unanswered: dict[str, str] = facts["unanswered"]

        tombstone = facts["tombstones"].get(session_id) or {}
        tomb_device = str(tombstone.get("device_id") or "")
        if tomb_device not in members:
            tomb_device = ""  # a non-member's id and name are never surfaced

        listed = [
            row
            for row in facts["rows"]
            if row.id == session_id
            and row.is_remote
            and str(row.owner_device or "") in members
            and (not tomb_device or row.owner_device == tomb_device)
        ]
        if listed:
            row = listed[0]
            device_id = str(row.owner_device)
            device_name = str(row.owner_device_name or "") or members.get(device_id) or None
            if not row.reachable or device_id in unanswered:
                return _holder(
                    "unreachable", device_id=device_id, device_name=device_name, source="listing"
                )
            from local_operator.resume import UNTITLED_CONVERSATION

            mapped, busy = _PEER_STATES.get(str(row.live_state or ""), ("stopped", None))
            title = str(row.name or "")
            return _holder(
                "remote",
                device_id=device_id,
                device_name=device_name,
                source="listing",
                title=None if not title or title == UNTITLED_CONVERSATION else title,
                state=mapped,
                busy=busy,
                listing_age_s=facts["age"],
            )
        if tomb_device:
            device_name = (
                str(tombstone.get("device_name") or "") or members.get(tomb_device) or None
            )
            if tomb_device in unanswered:
                return _holder(
                    "unreachable",
                    device_id=tomb_device,
                    device_name=unanswered[tomb_device] or device_name,
                    source="tombstone",
                )
            # The tombstone proves WHERE, not whether it is running: "unknown",
            # never "stopped", which would be a claim about the peer's runtime.
            return _holder(
                "remote",
                device_id=tomb_device,
                device_name=device_name,
                source="tombstone",
                state="unknown",
            )
        return _holder("unresolved")

    return resolve


def build_project_view(
    project: Project,
    *,
    config_dir: Path,
    live: dict[str, dict[str, Any]] | None = None,
    records: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compose the ONE view of a project: its row plus one row per linked session.

    Three sources, in priority order, exactly as the design states:

    1. **Runtime records** — one ``registry.scan`` for the whole call, filtered
       per session id. A record classifies ``live`` / ``wedged`` / ``stale``;
       no record at all reads ``stopped``, which is the common, honest case.
    2. **Durable session directory** — exists? title, creation date, archived
       flag; the subagent roster sidecar and the newest ``todo_snapshot`` row.
    3. **In-process overlay** (``live``, TUI only) — narrow per-session overrides
       merged over the computed row for the calling process's own session, whose
       in-memory values are fresher than disk.

    Work links get rows as before; a coordination link ("filed by") ALSO gets
    one, tagged ``role="coordination"`` and stripped of every liveness fact —
    no ``runtime``, ``subagents`` or ``todos`` key at all — so no renderer can
    misread a filing as a working session and every existing reader of
    ``sessions`` stays correct without a filter of its own.

    ``None`` means unknown and is never rendered as 0: a session that never
    launched a subagent has ``subagents: null``, and a session that never
    persisted a todo snapshot has ``todos: null``.

    ``records`` is :func:`scan_runtime_states`'s answer for a caller composing
    several projects from ONE scan (the desktop listing); ``None`` scans here.

    ``exists`` keeps meaning "a session directory exists HERE". A row WITHOUT one
    on a device in a network gains an additive ``holder`` block
    (:func:`_holder_resolver`: which peer holds it, from cache-only metadata);
    the top-level ``title``/``runtime`` stay as before, so every surface that
    reads ``exists`` (TUI, desktop, mobile, ``/project``) renders unchanged until
    it opts into ``holder``. A device in no network gets no ``holder`` key at all.
    """
    from local_operator.resume import read_title_state
    from local_operator.session.archived import archived_ids
    from local_operator.session.creation import session_created_at

    root = Path(config_dir)
    sessions_root = root / "sessions"
    states = scan_runtime_states(root) if records is None else records
    window = stale_after_s(root)

    try:
        archived = archived_ids(root)
    except Exception:  # noqa: BLE001
        archived = frozenset()

    resolver: Callable[[str], dict[str, Any] | None] | None = None

    def holder_for(session_id: str) -> dict[str, Any] | None:
        # Built on the first directory-less row only: an all-local project pays
        # nothing beyond the ``is_dir`` probes it always paid.
        nonlocal resolver
        if resolver is None:
            resolver = _holder_resolver(root)
        return resolver(session_id)

    rows: list[dict[str, Any]] = []
    for session_id in project.sessions:
        session_dir = sessions_root / session_id
        exists = session_dir.is_dir()
        title: str | None = None
        created_at: float | None = None
        if exists:
            state = read_title_state(session_dir)
            title = state.text if state is not None else None
            created_at = session_created_at(session_dir) or None

        runtime = states.get(session_id) or {
            "state": "stopped",
            "busy": None,
            "heartbeat_age_s": None,
            "pid": None,
        }

        row: dict[str, Any] = {
            "session_id": session_id,
            "role": "work",
            "exists": exists,
            "title": title,
            "created_at": created_at,
            "archived": session_id in archived,
            "runtime": runtime,
            "subagents": _load_subagent_summary(session_dir) if exists else None,
            "todos": _load_todo_summary(session_dir) if exists else None,
        }
        if not exists:
            holder = holder_for(session_id)
            if holder is not None:
                row["holder"] = holder
        if live and session_id in live:
            # The overlay is shallow and per field: the caller owns fresher
            # values for the fields it passes and nothing else.
            row.update(live[session_id])
        rows.append(row)

    # Coordination links ("filed by") get a row too, tagged and stripped of
    # every liveness fact — no runtime, no subagents, no todos — so nothing
    # exists on the row for a renderer to misread as a working session. The
    # provenance fields a detail list can honestly show stay.
    for session_id in project.coordination_sessions:
        session_dir = sessions_root / session_id
        exists = session_dir.is_dir()
        title: str | None = None
        created_at: float | None = None
        if exists:
            state = read_title_state(session_dir)
            title = state.text if state is not None else None
            created_at = session_created_at(session_dir) or None
        filed_row: dict[str, Any] = {
            "session_id": session_id,
            "role": "coordination",
            "exists": exists,
            "title": title,
            "created_at": created_at,
            "archived": session_id in archived,
        }
        if not exists:
            holder = holder_for(session_id)
            if holder is not None:
                # Provenance only: WHERE the filing session lives, never its
                # liveness — the holder's state/busy are dropped so no
                # renderer can misread a filing as a working session.
                filed_row["holder"] = {**holder, "state": None, "busy": None}
        rows.append(filed_row)

    return {
        "project": project.model_dump(mode="json", by_alias=True),
        "progress_stale": progress_is_stale(project, window=window),
        "sessions": rows,
    }


def readable_error(exc: Exception) -> str:
    """A one-line, human-readable rendering of a validation failure.

    ``ValidationError`` stringifies to a multi-line report with the input value
    repeated; both consumers (the ``project`` tool's result and the desktop
    route's 422 body) carry prose a model or a user reads, so the first error's
    message is quoted and the rest are dropped. Shared HERE rather than
    duplicated per surface: a caller must not be able to tell which one
    answered it.
    """
    if isinstance(exc, KeyError):
        # ``str(KeyError("x"))`` quotes its message; the sentence inside is the
        # one a caller wrote, so it is quoted out here.
        return str(exc.args[0]) if exc.args else str(exc)
    if isinstance(exc, ValidationError):
        problems = exc.errors()
        if problems:
            first = problems[0]
            location = ".".join(str(part) for part in first.get("loc", ()))
            message = str(first.get("msg", "invalid value"))
            return f"{location}: {message}" if location else message
    return str(exc)


# ---------------------------------------------------------------------------
# The schema-1 -> 2 coordination migration (run from the startup seam)
# ---------------------------------------------------------------------------
#
# WHY this exists at all: the chief of staff's create-time auto-link wrote her
# session id into ``sessions`` — the WORK set — so 30 rows on the operator's
# store count her as a worker, satisfy liveness, and earn her session a
# completion-check nudge for projects she filed but does not work on. Schema 2
# splits the two meanings; this migration moves the existing links to the side
# they always meant, PRESERVATIVELY (re-kind, never delete): a row where she is
# the actual owner, the sole link, or the author of every recorded entry keeps
# her as a working link.


def _coordination_keep_rule(
    project: Project, *, cos_session_id: str, cos_display_name: str
) -> str | None:
    """:func:`local_operator.coordination_rekind.keep_rule` for a validated row."""
    return keep_rule(
        owner=project.owner,
        sessions=project.sessions,
        authors=[entry.by or "" for entry in project.updates],
        cos_session_id=cos_session_id,
        cos_display_name=cos_display_name,
    )


def migrate_coordination_links(
    config_dir: Path | str,
    *,
    dry_run: bool = False,
    cos_session_id: str | None = None,
    cos_display_name: str | None = None,
) -> list[dict[str, Any]]:
    """Re-kind the chief of staff's create-time auto-links. Returns the plan.

    Selector: every SCHEMA-1 row whose WORK links include her session
    (:func:`local_operator.aida.state.session_id_of`). Decision per row:
    :func:`_coordination_keep_rule` or demote (move her id
    ``sessions`` -> ``coordination_sessions``, written ``schema=2``). Kept rows
    are NOT rewritten — "a wrong keep just leaves one row as today" — so they
    still match the selector on a later run and are re-decided (to keep) at
    the cost of one read each, writing nothing. That no-op IS the gate, exactly
    the config-migrations doctrine's shape: no stamp file, an idempotent
    predicate, backup-first, abort-if-no-backup.

    ``dry_run=True`` returns the full per-row plan (``id``, ``name``,
    ``decision`` in ``demote|keep``, the deciding ``rule``, and the planned
    ``sessions``/``coordination_sessions`` lists) and writes NOTHING — no lock,
    no backup dir, no row. Apply takes the store's own lock, re-derives the
    targets from a fresh read under it, backs every row it will rewrite into
    ``projects/.migrations-backup-<stamp>/`` BEFORE any rewrite, and aborts
    the whole run if any backup cannot be written (a later launch retries).
    ``cos_session_id``/``cos_display_name`` are injection points for tests and
    for the seam; both default to the live aida state/config.
    """
    root = Path(config_dir)
    if cos_session_id is None:
        from local_operator.aida.state import session_id_of

        cos_session_id = session_id_of(root)
    if not cos_session_id:
        # No chief of staff on this install (or no state yet): nothing can
        # match the selector, and the caller needs no error for that.
        return []
    if cos_display_name is None:
        from local_operator.aida.naming import display_name as aida_display_name

        cos_display_name = aida_display_name(root)

    # Use lazy/lite loading so startups with 0 remaining schema-1 rows avoid
    # hydrating nested update histories across every project on disk; matching
    # schema-1 rows are hydrated individually before rule evaluation / save.
    registry = ProjectRegistry(root, lazy=True, lite=True)

    def plan_row(project: Project) -> dict[str, Any] | None:
        # A startup rewrite must not convert a recovered read projection into
        # stored data. Skip that row without blocking other migration targets.
        if (
            project.read_degradation is not None
            or project.schema_version != 1
            or cos_session_id not in project.sessions
        ):
            return None
        if project._updates_omitted:
            try:
                project = registry.get_project(project.id)
            except KeyError:
                return None
            if (
                project.read_degradation is not None
                or project.schema_version != 1
                or cos_session_id not in project.sessions
            ):
                return None
        rule = _coordination_keep_rule(
            project, cos_session_id=cos_session_id, cos_display_name=cos_display_name
        )
        if rule is not None:
            sessions_after = list(project.sessions)
            coordination_after = list(project.coordination_sessions)
            decision = "keep"
        else:
            sessions_after = [s for s in project.sessions if s != cos_session_id]
            coordination_after = [*project.coordination_sessions, cos_session_id]
            decision = "demote"
            rule = "no_keep_clause"
        return {
            "id": project.id,
            "name": project.name,
            "decision": decision,
            "rule": rule,
            "sessions": sessions_after,
            "coordination_sessions": coordination_after,
        }

    plan = [entry for project in registry.list_projects() if (entry := plan_row(project))]
    if dry_run:
        return plan
    if not any(entry["decision"] == "demote" for entry in plan):
        return plan

    with registry._persistence_lock():
        registry._load()
        # Re-derive under the lock: the pre-lock scan chose the backup-dir
        # decision only; the rows actually rewritten are TODAY's, from this
        # read, with the same clauses applied (a frame that moved in between
        # must not be re-kinded on a stale decision). Hydrate each matching
        # schema-1 row to a full model before evaluating authors and saving.
        targets: list[Project] = []
        for candidate_row in registry._projects.values():
            if (
                candidate_row.read_degradation is not None
                or candidate_row.schema_version != 1
                or cos_session_id not in candidate_row.sessions
            ):
                continue
            full_row = (
                registry._read_row_from_disk(candidate_row.id)
                if candidate_row._updates_omitted
                else candidate_row
            )
            if (
                full_row is not None
                and full_row.read_degradation is None
                and full_row.schema_version == 1
                and cos_session_id in full_row.sessions
                and _coordination_keep_rule(
                    full_row, cos_session_id=cos_session_id, cos_display_name=cos_display_name
                )
                is None
            ):
                targets.append(full_row)
        if not targets:
            return plan
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        backup_dir = registry.projects_dir / f".migrations-backup-{stamp}"
        try:
            backup_dir.mkdir(parents=True, exist_ok=False)
            for project in targets:
                source = registry.projects_dir / f"{project.id}.json"
                (backup_dir / f"{project.id}.json").write_bytes(source.read_bytes())
        except OSError as exc:
            # Abort-if-no-backup: the rows are untouched and the next launch
            # retries (nothing records the attempt as done). The partial dir
            # is removed — it guards bytes that no rewrite ever replaced.
            logger.warning(
                "project migration: could not back up every row to %s (%s); "
                "no row rewritten, retrying at the next launch",
                backup_dir,
                exc,
            )
            shutil.rmtree(backup_dir, ignore_errors=True)
            return plan
        for project in targets:
            candidate = project.model_copy(deep=True)
            candidate.sessions = [s for s in candidate.sessions if s != cos_session_id]
            candidate.coordination_sessions = [*candidate.coordination_sessions, cos_session_id]
            # The re-kinded row carries the new field, so its schema must say
            # so or an older build would be free to drop it again.
            candidate.schema_version = PROJECT_SCHEMA
            # Deliberately NOT moving ``updated_at``: this is a provenance
            # correction, not operator activity, and the board sorts on it.
            registry._save_project_locked(candidate, stored=project)
        logger.warning(
            "project migration: re-kinded %d chief-of-staff link%s into "
            "coordination (backup at %s)",
            len(targets),
            "" if len(targets) == 1 else "s",
            backup_dir,
        )
    return plan


# ---------------------------------------------------------------------------
# Project attachment reading & bounded storage optimization
# ---------------------------------------------------------------------------

#: Orphaned files under ``projects/attachments/<pid>/`` must be older than 24h
#: before removal so an in-flight ``update_project`` copy is never swept.
PROJECT_ATTACHMENT_ORPHAN_GRACE_SECONDS = 24 * 60 * 60.0
#: Referenced PNGs above this threshold are candidates for WebP transcoding.
PROJECT_PNG_MIN_BYTES = 128 * 1024
PROJECT_OPEN_PNG_MIN_AGE_SECONDS = 14 * 24 * 60 * 60.0
PROJECT_CLOSED_PNG_MIN_AGE_SECONDS = 24 * 60 * 60.0
PROJECT_OPEN_WEBP_QUALITY = 80
PROJECT_OPEN_WEBP_MAX_DIM = 2048
PROJECT_CLOSED_WEBP_QUALITY = 75
PROJECT_CLOSED_WEBP_MAX_DIM = 1600
#: Closed/archived project text/log/JSON attachments above this size are
#: losslessly compressed to ``<uuid><ext>.zst``.
PROJECT_TEXT_ZSTD_MIN_BYTES = 64 * 1024
PROJECT_TEXT_ZSTD_EXTS: frozenset[str] = frozenset({".json", ".log", ".md", ".txt"})
PROJECT_COMPRESSION_SAVINGS_RATIO = 0.80
_PROJECT_ZSTD_LEVEL = 6
_PROJECT_CLOSED_STATUSES: frozenset[str] = frozenset({"done", "archived"})
_PROJECT_ATTACHMENT_MIMES: dict[str, str] = {
    ".json": "application/json",
    ".log": "text/plain",
    ".md": "text/markdown",
    ".markdown": "text/markdown",
    ".txt": "text/plain",
    ".csv": "text/csv",
    ".tsv": "text/tab-separated-values",
    ".xml": "application/xml",
    ".yaml": "application/yaml",
    ".yml": "application/yaml",
    ".pdf": "application/pdf",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
    ".svg": "image/svg+xml",
}


def project_attachment_content_type(
    path: str | Path, *, default: str = "application/octet-stream"
) -> str:
    """MIME type for one stored project attachment, stripping a trailing ``.zst``."""
    name = Path(path).name
    effective = name[:-4] if name.lower().endswith(".zst") else name
    suffix = Path(effective).suffix.lower()
    if suffix in _PROJECT_ATTACHMENT_MIMES:
        return _PROJECT_ATTACHMENT_MIMES[suffix]
    guessed = mimetypes.guess_type(effective)[0]
    return guessed or default


def read_project_attachment(
    path: str | Path,
    *,
    max_bytes: int = ATTACHMENT_MAX_BYTES,
    default_mime: str = "application/octet-stream",
) -> tuple[bytes, str]:
    """Read one stored project attachment, transparently decompressing ``.zst``.

    Enforces ``max_bytes`` on the decoded payload so a compressed file cannot
    expand past the project attachment ceiling in memory. Raises ``OSError``
    or ``ValueError`` when unreadable, oversized, or undecodable.
    """
    source = Path(path)
    st = source.stat()
    if not _stat.S_ISREG(st.st_mode):
        raise OSError(f"{source} is not a regular file")
    mime_type = project_attachment_content_type(source, default=default_mime)
    if source.name.lower().endswith(".zst"):
        from local_operator.session.compression import zstd_decoder

        decoder = zstd_decoder()
        if decoder is None:
            raise ValueError("zstd decoder unavailable for compressed project attachment")
        try:
            with decoder.ZstdFile(source, "rb") as stream:
                data = stream.read(max_bytes + 1)
        except Exception as exc:  # noqa: BLE001 - map decoder errors cleanly
            raise ValueError(f"could not decompress {source.name}: {exc}") from exc
        if len(data) > max_bytes:
            raise ValueError(f"{source.name} exceeds {max_bytes} bytes when decompressed")
        return data, mime_type
    if st.st_size > max_bytes:
        raise ValueError(f"{source.name} exceeds {max_bytes} bytes")
    return source.read_bytes(), mime_type


@dataclass
class ProjectAttachmentSweepResult:
    """Summary counters returned by :func:`sweep_project_attachments`."""

    projects_scanned: int = 0
    orphans_deleted: int = 0
    orphans_bytes_freed: int = 0
    images_transcoded: int = 0
    text_compressed: int = 0
    compression_bytes_freed: int = 0
    skipped_corrupt: int = 0
    budget_exhausted: bool = False


def _unlink_project_attachment_regular(path: Path, attachments_root: Path) -> bool:
    """Unlink one regular non-symlink file strictly inside ``projects/attachments/``."""
    try:
        lstat = path.lstat()
        if not _stat.S_ISREG(lstat.st_mode):
            return False
        if not path.resolve().is_relative_to(attachments_root):
            return False
        path.unlink()
        return True
    except OSError:
        return False


def _write_project_attachment_atomic(
    target: Path,
    data: bytes,
    *,
    attachments_root: Path,
    mtime_ns_pair: tuple[int, int] | None = None,
) -> bool:
    """Atomically write ``data`` to ``target`` strictly inside ``projects/attachments/``."""
    try:
        if not target.parent.resolve().is_relative_to(attachments_root):
            return False
    except OSError:
        return False
    tmp = target.parent / f".{target.name}.{os.getpid()}.{secrets.token_hex(6)}.tmp"
    created = False
    try:
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | O_BINARY, 0o600)
        created = True
        try:
            os.write(fd, data)
            os.fsync(fd)
        finally:
            os.close(fd)
        if mtime_ns_pair is not None:
            os.utime(tmp, ns=mtime_ns_pair)
        os.replace(tmp, target)
        created = False
        _fsync_dir(target.parent)
        return True
    except OSError:
        if created:
            _unlink_project_attachment_regular(tmp, attachments_root)
        return False


def _transcode_project_png_to_webp(raw: bytes, *, quality: int, max_dim: int) -> bytes | None:
    """Transcode PNG bytes to WebP preserving alpha, or ``None`` if Pillow unavailable."""
    try:
        from PIL import Image, ImageOps
    except ImportError:
        return None
    try:
        with Image.open(io.BytesIO(raw)) as img:
            if getattr(img, "is_animated", False) or getattr(img, "n_frames", 1) > 1:
                return None
            img.load()
            oriented = ImageOps.exif_transpose(img)
            if oriented is None:
                oriented = img
            has_alpha = oriented.mode in ("RGBA", "LA") or (
                oriented.mode == "P" and "transparency" in oriented.info
            )
            converted = oriented.convert("RGBA" if has_alpha else "RGB")
            if max(converted.width, converted.height) > max_dim:
                converted.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
            out = io.BytesIO()
            converted.save(out, format="WEBP", quality=quality, method=4)
            webp = out.getvalue()
        if not webp:
            return None
        with Image.open(io.BytesIO(webp)) as check:
            check.load()
        return webp
    except Exception:  # noqa: BLE001 - corrupt/unsupported image stays untouched
        return None


def _compress_project_text_zstd(raw: bytes) -> bytes | None:
    """Losslessly compress bytes with zstd and verify round-trip identity."""
    from local_operator.session.compression import zstd_decoder

    zstd_mod = zstd_decoder()
    if zstd_mod is None or not hasattr(zstd_mod, "compress"):
        return None
    try:
        compressed = bytes(zstd_mod.compress(raw, level=_PROJECT_ZSTD_LEVEL))
        if not compressed:
            return None
        if zstd_mod.decompress(compressed) != raw:
            return None
        return compressed
    except Exception:  # noqa: BLE001 - any codec error leaves original intact
        return None


_PROJECT_SKIP_STATE_NAME = ".project-attachment-skip.json"


def _load_project_skip_state(attachments_root: Path) -> dict[str, dict[str, Any]]:
    """Read incompressible project-attachment markers so failed ``<80%`` files aren't retried."""
    path = attachments_root / _PROJECT_SKIP_STATE_NAME
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {str(k): v for k, v in data.items() if isinstance(k, str) and isinstance(v, dict)}


def _save_project_skip_state(
    attachments_root: Path,
    state: dict[str, dict[str, Any]],
    *,
    attachments_root_resolved: Path,
) -> None:
    target = attachments_root / _PROJECT_SKIP_STATE_NAME
    payload = json.dumps(state, sort_keys=True).encode("utf-8")
    _write_project_attachment_atomic(
        target,
        payload,
        attachments_root=attachments_root_resolved,
        mtime_ns_pair=None,
    )


def sweep_project_attachments(
    config_dir: Path,
    *,
    now: float | None = None,
    budget_s: float = 15.0,
    dry_run: bool = False,
) -> ProjectAttachmentSweepResult:
    """Bounded maintenance pass over ``<config_dir>/projects/attachments/``.

    1. **Orphan GC (fail-closed):** unlinks regular files older than 24h under
       ``projects/attachments/<pid>/`` that are not referenced by ``<pid>.json``
       (or whose ``<pid>.json`` no longer exists). Skips any ``<pid>`` whose
       JSON row exists but is corrupt or unreadable.
    2. **PNG -> WebP compression:** transcodes referenced ``.png`` files > 128 KiB
       (open projects > 14d: q80/2048px; closed/archived projects > 24h:
       q75/1600px) when WebP < 80% of raw, updating ``path``/``bytes`` in
       ``<pid>.json`` atomically under the project store lock before unlinking
       the old PNG.
    3. **Closed-project text/log/JSON zstd:** compresses referenced ``.json``/
       ``.log``/``.md``/``.txt`` files > 64 KiB on closed/archived projects to
       ``<uuid><ext>.zst`` (when < 80% of raw), updating ``path``/``bytes``
       under lock before unlinking the uncompressed copy.
    """
    result = ProjectAttachmentSweepResult()
    moment = time.time() if now is None else float(now)
    deadline = time.monotonic() + max(0.0, float(budget_s))
    root = Path(config_dir)
    projects_dir = root / "projects"
    attachments_root = projects_dir / "attachments"
    try:
        if is_link(attachments_root) or not attachments_root.is_dir():
            return result
        attachments_root_resolved = attachments_root.resolve()
        pid_entries = sorted(os.scandir(attachments_root), key=lambda e: e.name)
    except OSError:
        return result

    registry = ProjectRegistry(root, lazy=True, lite=True)
    skip_state = _load_project_skip_state(attachments_root)
    skip_dirty = False
    seen_skip_keys: set[str] = set()

    for entry in pid_entries:
        if time.monotonic() >= deadline:
            result.budget_exhausted = True
            break
        try:
            if is_link(entry) or not entry.is_dir(follow_symlinks=False):
                continue
        except OSError:
            continue
        pid = entry.name
        try:
            validate_project_id(pid)
        except ValueError:
            continue
        pid_dir = Path(entry.path)
        try:
            pid_dir_resolved = pid_dir.resolve()
            if not pid_dir_resolved.is_relative_to(attachments_root_resolved):
                continue
        except OSError:
            continue

        result.projects_scanned += 1
        row_path = projects_dir / f"{pid}.json"
        row_exists = False
        try:
            row_lstat = row_path.lstat()
            row_exists = True
            if not _stat.S_ISREG(row_lstat.st_mode):
                result.skipped_corrupt += 1
                continue
        except FileNotFoundError:
            row_exists = False
        except OSError:
            result.skipped_corrupt += 1
            continue

        payload: dict[str, Any] | None = None
        if row_exists:
            try:
                loaded = json.loads(row_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                # Fail closed: never delete or rewrite when the row cannot be parsed.
                result.skipped_corrupt += 1
                continue
            if not isinstance(loaded, dict):
                result.skipped_corrupt += 1
                continue
            schema_ver = loaded.get("schema", 1)
            if (
                isinstance(schema_ver, int)
                and not isinstance(schema_ver, bool)
                and schema_ver > PROJECT_SCHEMA
            ):
                # Future-schema row: skip mutations to respect the write guard.
                continue
            payload = loaded

        referenced_resolved: set[str] = set()
        if payload is not None:
            updates = payload.get("updates")
            if isinstance(updates, list):
                for upd in updates:
                    if not isinstance(upd, dict):
                        continue
                    for att in upd.get("attachments") or ():
                        if isinstance(att, dict) and isinstance(att.get("path"), str):
                            raw_att_path = att["path"].strip()
                            if raw_att_path:
                                try:
                                    referenced_resolved.add(str(Path(raw_att_path).resolve()))
                                except OSError:
                                    referenced_resolved.add(raw_att_path)

        # -- Step 1: Orphan GC (>24h unreferenced files) -----------------------
        try:
            files = sorted(os.scandir(pid_dir), key=lambda e: e.name)
        except OSError:
            continue
        orphan_candidates: list[tuple[Path, int]] = []
        for fentry in files:
            try:
                if is_link(fentry) or not fentry.is_file(follow_symlinks=False):
                    continue
                fst = fentry.stat(follow_symlinks=False)
                if not _stat.S_ISREG(fst.st_mode):
                    continue
                fpath = Path(fentry.path)
                fresolved = str(fpath.resolve())
            except OSError:
                continue
            if fresolved in referenced_resolved:
                continue
            if moment - fst.st_mtime <= PROJECT_ATTACHMENT_ORPHAN_GRACE_SECONDS:
                continue
            orphan_candidates.append((fpath, fst.st_size))

        if orphan_candidates:
            if dry_run:
                for _fpath, fsize in orphan_candidates:
                    result.orphans_deleted += 1
                    result.orphans_bytes_freed += fsize
            else:
                try:
                    with registry._persistence_lock(wait=2.0):
                        # Re-verify against current on-disk row under lock so a
                        # concurrent update that just referenced a file wins.
                        live_refs: set[str] = set()
                        if row_path.exists():
                            try:
                                fresh = json.loads(row_path.read_text(encoding="utf-8"))
                            except (OSError, ValueError):
                                result.skipped_corrupt += 1
                                continue
                            if not isinstance(fresh, dict):
                                result.skipped_corrupt += 1
                                continue
                            for upd in fresh.get("updates") or ():
                                if not isinstance(upd, dict):
                                    continue
                                for att in upd.get("attachments") or ():
                                    if isinstance(att, dict) and isinstance(att.get("path"), str):
                                        try:
                                            live_refs.add(str(Path(att["path"]).resolve()))
                                        except OSError:
                                            live_refs.add(att["path"])
                        for fpath, fsize in orphan_candidates:
                            try:
                                if str(fpath.resolve()) in live_refs:
                                    continue
                                fst_now = fpath.lstat()
                                if (
                                    not _stat.S_ISREG(fst_now.st_mode)
                                    or moment - fst_now.st_mtime
                                    <= PROJECT_ATTACHMENT_ORPHAN_GRACE_SECONDS
                                ):
                                    continue
                            except OSError:
                                continue
                            if _unlink_project_attachment_regular(fpath, attachments_root_resolved):
                                result.orphans_deleted += 1
                                result.orphans_bytes_freed += fsize
                except (ProjectRegistryLockTimeout, OSError):
                    continue

        if payload is None:
            continue

        # -- Steps 2 & 3: PNG -> WebP and closed-project text/JSON -> .zst -----
        status = str(payload.get("status") or "").strip().lower()
        is_closed = status in _PROJECT_CLOSED_STATUSES
        # Prepare replacements OUTSIDE the lock: (old_resolved, old_path, new_path,
        # old_sig, old_size, new_size, kind_tag).
        pending: list[tuple[str, Path, Path, tuple[int, int, int], int, int, str]] = []
        seen_paths: set[str] = set()

        updates_list = payload.get("updates")
        if not isinstance(updates_list, list):
            continue
        for upd in updates_list:
            if time.monotonic() >= deadline:
                result.budget_exhausted = True
                break
            if not isinstance(upd, dict):
                continue
            for att in upd.get("attachments") or ():
                if time.monotonic() >= deadline:
                    result.budget_exhausted = True
                    break
                if not isinstance(att, dict) or not isinstance(att.get("path"), str):
                    continue
                old_path = Path(att["path"])
                try:
                    lst = old_path.lstat()
                    if not _stat.S_ISREG(lst.st_mode):
                        continue
                    old_resolved_path = old_path.resolve()
                    if not old_resolved_path.is_relative_to(pid_dir_resolved):
                        continue
                except OSError:
                    continue
                old_resolved = str(old_resolved_path)
                if old_resolved in seen_paths:
                    continue
                seen_paths.add(old_resolved)

                suffix = old_path.suffix.lower()
                age = moment - lst.st_mtime
                old_size = lst.st_size
                old_sig = (lst.st_ino, lst.st_size, lst.st_mtime_ns)
                mtime_ns_pair = (lst.st_atime_ns, lst.st_mtime_ns)

                # Step 2: PNG -> WebP
                if suffix == ".png" and old_size > PROJECT_PNG_MIN_BYTES:
                    min_age = (
                        PROJECT_CLOSED_PNG_MIN_AGE_SECONDS
                        if is_closed
                        else PROJECT_OPEN_PNG_MIN_AGE_SECONDS
                    )
                    if age <= min_age:
                        continue
                    quality = (
                        PROJECT_CLOSED_WEBP_QUALITY if is_closed else PROJECT_OPEN_WEBP_QUALITY
                    )
                    max_dim = (
                        PROJECT_CLOSED_WEBP_MAX_DIM if is_closed else PROJECT_OPEN_WEBP_MAX_DIM
                    )
                    skip_key = f"{pid}/{old_path.name}"
                    seen_skip_keys.add(skip_key)
                    profile_key = f"webp:q{quality}:d{max_dim}"
                    if skip_state.get(skip_key) == {
                        "sig": list(old_sig),
                        "profile": profile_key,
                    }:
                        continue
                    target = old_path.with_suffix(".webp")
                    if target.exists():
                        continue
                    try:
                        raw = old_path.read_bytes()
                    except OSError:
                        continue
                    webp = _transcode_project_png_to_webp(raw, quality=quality, max_dim=max_dim)
                    if webp is None:
                        continue
                    if len(webp) >= int(len(raw) * PROJECT_COMPRESSION_SAVINGS_RATIO):
                        if not dry_run:
                            skip_state[skip_key] = {
                                "sig": list(old_sig),
                                "profile": profile_key,
                            }
                            skip_dirty = True
                        continue
                    if dry_run:
                        result.images_transcoded += 1
                        result.compression_bytes_freed += len(raw) - len(webp)
                        continue
                    webp_tag = "webp_closed" if is_closed else "webp_open"
                    if _write_project_attachment_atomic(
                        target,
                        webp,
                        attachments_root=attachments_root_resolved,
                        mtime_ns_pair=mtime_ns_pair,
                    ):
                        pending.append(
                            (
                                old_resolved,
                                old_path,
                                target,
                                old_sig,
                                len(raw),
                                len(webp),
                                webp_tag,
                            )
                        )
                    continue

                # Step 3: Closed-project text/log/JSON -> .zst
                if (
                    is_closed
                    and suffix in PROJECT_TEXT_ZSTD_EXTS
                    and not old_path.name.lower().endswith(".zst")
                    and old_size > PROJECT_TEXT_ZSTD_MIN_BYTES
                ):
                    skip_key = f"{pid}/{old_path.name}"
                    seen_skip_keys.add(skip_key)
                    profile_key = f"zstd:{_PROJECT_ZSTD_LEVEL}"
                    if skip_state.get(skip_key) == {
                        "sig": list(old_sig),
                        "profile": profile_key,
                    }:
                        continue
                    target = old_path.parent / (old_path.name + ".zst")
                    if target.exists():
                        continue
                    try:
                        raw = old_path.read_bytes()
                    except OSError:
                        continue
                    compressed = _compress_project_text_zstd(raw)
                    if compressed is None:
                        continue
                    if len(compressed) >= int(len(raw) * PROJECT_COMPRESSION_SAVINGS_RATIO):
                        if not dry_run:
                            skip_state[skip_key] = {
                                "sig": list(old_sig),
                                "profile": profile_key,
                            }
                            skip_dirty = True
                        continue
                    if dry_run:
                        result.text_compressed += 1
                        result.compression_bytes_freed += len(raw) - len(compressed)
                        continue
                    if _write_project_attachment_atomic(
                        target,
                        compressed,
                        attachments_root=attachments_root_resolved,
                        mtime_ns_pair=mtime_ns_pair,
                    ):
                        pending.append(
                            (
                                old_resolved,
                                old_path,
                                target,
                                old_sig,
                                len(raw),
                                len(compressed),
                                "zstd",
                            )
                        )

        if not pending or dry_run:
            continue

        # Commit updated paths/bytes atomically under the project store lock,
        # rolling back newly written files if the row cannot be saved cleanly.
        committed: list[tuple[Path, int, int, str]] = []
        rollback_targets: list[Path] = [item[2] for item in pending]
        try:
            with registry._persistence_lock(wait=2.0):
                current = registry._read_row_from_disk(pid)
                if (
                    current is None
                    or current.schema_version > PROJECT_SCHEMA
                    or current.read_degradation is not None
                ):
                    raise ValueError("project row unavailable for attachment rewrite")
                current_closed = current.status.strip().lower() in _PROJECT_CLOSED_STATUSES
                by_old: dict[str, tuple[Path, Path, tuple[int, int, int], int, int, str]] = {}
                unused_new: list[Path] = []
                for old_res, old_p, new_p, old_sig, old_sz, new_sz, tag in pending:
                    # If a project was reopened while we compressed a closed-only
                    # file (either `.zst` or closed-profile WebP), roll back that
                    # replacement rather than mutating an open row under closed rules.
                    if tag in ("zstd", "webp_closed") and not current_closed:
                        unused_new.append(new_p)
                        continue
                    try:
                        st_now = old_p.lstat()
                        if (st_now.st_ino, st_now.st_size, st_now.st_mtime_ns) != old_sig:
                            unused_new.append(new_p)
                            continue
                    except OSError:
                        unused_new.append(new_p)
                        continue
                    by_old[old_res] = (old_p, new_p, old_sig, old_sz, new_sz, tag)

                candidate = current.model_copy(deep=True)
                matched_keys: set[str] = set()
                for upd_entry in candidate.updates:
                    for att_obj in upd_entry.attachments:
                        if not att_obj.path:
                            continue
                        try:
                            key = str(Path(att_obj.path).resolve())
                        except OSError:
                            key = att_obj.path
                        info = by_old.get(key)
                        if info is None:
                            continue
                        _old_p, new_p, _old_sig, _old_sz, new_sz, _tag = info
                        att_obj.path = str(new_p)
                        att_obj.bytes = new_sz
                        matched_keys.add(key)

                for key, info in by_old.items():
                    if key not in matched_keys:
                        unused_new.append(info[1])

                if matched_keys:
                    registry._save_project_locked(candidate, name_checked=True, stored=current)
                    rollback_targets = unused_new
                    for key in matched_keys:
                        old_p, _new_p, _old_sig, old_sz, new_sz, tag = by_old[key]
                        committed.append((old_p, old_sz, new_sz, tag))
        except Exception:  # noqa: BLE001 - roll back newly created files on any failure
            logger.debug("project attachment sweep: row update skipped for %s", pid, exc_info=True)
        finally:
            for unused in rollback_targets:
                _unlink_project_attachment_regular(unused, attachments_root_resolved)

        # Row is durable on disk; now safely remove replaced original files.
        for old_p, old_sz, new_sz, tag in committed:
            _unlink_project_attachment_regular(old_p, attachments_root_resolved)
            if tag.startswith("webp"):
                result.images_transcoded += 1
            else:
                result.text_compressed += 1
            result.compression_bytes_freed += max(0, old_sz - new_sz)

    if not dry_run:
        if not result.budget_exhausted and skip_state:
            pruned = {k: v for k, v in skip_state.items() if k in seen_skip_keys}
            if len(pruned) != len(skip_state):
                skip_state = pruned
                skip_dirty = True
        if skip_dirty:
            _save_project_skip_state(
                attachments_root,
                skip_state,
                attachments_root_resolved=attachments_root_resolved,
            )

    return result
