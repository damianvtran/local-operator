"""The ``/info`` snapshot's dataclasses. Pure data: no I/O, no rich, no Textual.

Split from :mod:`local_operator.info.collect` for the reason
``local_operator/analytics/`` splits ``model.py`` from ``store.py``, and for one
harder constraint on top of it. ``collect`` has to reach ``mobile.resources``,
``browser_bridge.state``, ``credentials``, ``agents`` and ``teams`` — none of
which belong anywhere near a ``lop --version`` — while this module is what a
future ``lop info`` renderer and every unit test import. Keeping the two apart
makes "the shapes are cheap and the probes are not" a property of the import
graph rather than of anyone's discipline, and ``test_model.py`` asserts it.

**Every field has a default, and an all-defaults instance must render.** That is
not tidiness: ``/info`` is the screen a user opens when something is already
broken, so the collector degrades field by field (see :func:`collect._safe`) and
hands the renderer whatever it managed to read. A dataclass with a required
field would turn one unreadable probe into an empty screen, which is the exact
failure this design exists to prevent.
"""

from __future__ import annotations

from dataclasses import dataclass, field

#: Sentinel a renderer prints for a scalar nobody could read. Matches what
#: ``lop sessions`` already prints for an unmeasurable pid
#: (``mobile/resources.py``: "the caller prints ``—`` for unknowns"), so the two
#: surfaces spell "we looked and could not tell" the same way.
UNKNOWN = "—"


@dataclass(frozen=True)
class InstallInfo:
    """Which build this is, where it came from, and whether it is current.

    The editable-vs-uv-tool distinction is the single most common source of "I
    fixed it and nothing changed" in this codebase (AGENTS.md devotes a whole
    section to it), so ``kind`` and ``prefix`` are as load-bearing as
    ``version``.
    """

    version: str = ""
    #: ``update.InstallKind`` value, as a plain string — this module must not
    #: import :mod:`local_operator.update` (see the module docstring).
    kind: str = ""
    prefix: str = ""
    executable: str = ""
    #: The package directory ``local_operator`` ACTUALLY resolved to, from
    #: ``local_operator.__file__``. Reported alongside :attr:`prefix` rather
    #: than assumed equal to it, because the two genuinely come apart and the
    #: divergence is invisible from every other surface:
    #:
    #: ``session/runtime/launch.py:287`` spawns the runtime as
    #: ``[sys.executable, "-m", ...]`` with NO ``cwd=``, so the launching
    #: session's working directory lands on ``sys.path[0]`` ahead of
    #: site-packages. A session whose cwd is a checkout of this repo therefore
    #: runs THAT CHECKOUT's code while every other field — version, install
    #: kind, prefix — describes the install it was launched from, and ``/reload``
    #: does not fix it. AGENTS.md documents the same class of trap for
    #: symlinked venvs: "an agent that tested the feature interactively this way
    #: has tested nothing, and will report a working change as broken — or
    #: worse, a broken change as working."
    #:
    #: This is the field that makes "which code am I actually running"
    #: answerable without inference, which is the whole reason the screen
    #: exists.
    import_path: str = ""
    #: True when :attr:`import_path` does not sit under :attr:`prefix`. A
    #: WARNING state, not an unavailable one: everything was read successfully,
    #: and what it says is that this runtime is executing code from somewhere
    #: other than the install it reports.
    #:
    #: Do NOT read this field directly to decide whether to warn — call
    #: :func:`is_shadowed_install`, which also excludes the benign editable
    #: case. QA round 1 (Q1) found the screen and the export reaching opposite
    #: conclusions from one snapshot because each spelled the condition itself.
    import_path_foreign: bool = False
    is_git_snapshot: bool = False
    source_ref: str = ""
    build_age_s: float | None = None
    #: The last PyPI answer already on disk, from ``update.cached_latest`` — a
    #: read that NEVER fetches. ``None`` means "never checked", which is a
    #: different fact from "up to date" and must render differently.
    latest_known: str | None = None
    latest_age_s: float | None = None
    behind: bool = False
    python_version: str = ""
    python_implementation: str = ""
    platform: str = ""
    machine: str = ""


@dataclass(frozen=True)
class ProcessInfo:
    """The runtime the user is typing into, and the directories it resolved.

    ``config_dir`` and ``cache_dir`` are carried side by side deliberately: the
    cache root derives from ``$HOME`` independently of
    ``LOCAL_OPERATOR_CONFIG_DIR``, which AGENTS.md documents as silently
    producing a *plausible wrong answer* in an "isolated" run. Showing both is
    how a reader sees the divergence instead of assuming it away.
    """

    pid: int = 0
    session_id: str = ""
    conversation_name: str = ""
    cwd: str = ""
    model_label: str = ""
    effective_model: str = ""
    uptime_s: float | None = None
    config_dir: str = ""
    config_dir_redirected: bool = False
    agent_home: str = ""
    agent_home_redirected: bool = False
    cache_dir: str = ""
    log_dir: str = ""
    #: Control-socket PORT only. The record's ``control_key`` is never carried
    #: anywhere in this module — see :class:`SessionLine`.
    control_port: int | None = None
    protocol: int | None = None
    kind: str = ""


@dataclass(frozen=True)
class SessionLine:
    """One session on this machine, as ``lop sessions`` already describes it.

    **``control_key`` is deliberately absent, and its absence is a tested
    invariant** (``tests/unit/info/test_redaction.py``). ``SessionRecord``
    carries a 64-hex control key that is the entire authorization story of the
    control socket, and ``/info``'s output is what lands in a GitHub issue.
    Omitting the field from the dataclass — rather than omitting it from one
    renderer — is what makes the guarantee survive a later renderer change:
    there is no attribute for a future ``asdict``-style dump to reach.
    """

    pid: int = 0
    kind: str = ""
    #: ``live`` | ``wedged`` | ``stale`` | ``stored``. ``stale`` means the scan
    #: just DELETED the record file (``registry.scan``), not that the session is
    #: idle. ``stored`` is a session directory with NO live record — the
    #: ``--all`` listing's addition — where the process-level fields (pid, RSS,
    #: uptime, heartbeat) are meaningless and left at their empty defaults.
    state: str = ""
    session_id: str = ""
    conversation_name: str = ""
    model_label: str = ""
    cwd: str = ""
    uptime_s: float = 0.0
    heartbeat_age_s: float = 0.0
    rss_bytes: int | None = None
    footprint_bytes: int | None = None
    #: Last-activity stamp for a ``stored`` row (transcript mtime), so the
    #: ``--all`` listing can sort and show recency for a session that has no
    #: uptime to report. ``None`` for a live/wedged/stale row, which carries
    #: ``uptime_s``/``heartbeat_age_s`` instead.
    last_activity_s: float | None = None
    #: WHEN THIS SESSION'S RUNTIME LAST LEFT THROUGH ITS OWN EXIT PATH — the
    #: ``at`` of ``journal.ExitRecord`` — or ``None`` when no exit record attests
    #: to one. ``None`` is the load-bearing half: a session whose runtime was
    #: SIGKILLed writes no record, and the listing must say "unknown" rather
    #: than dress the transcript's mtime up as a stop time. Only ``stored`` rows
    #: are filled in (see ``collect._stored_lines``), because a live row has
    #: nothing to report and the record on disk, if any, is HISTORY from a
    #: previous life of this session.
    stopped_at_s: float | None = None
    #: WHY it left, in the runtime's own words: the ``_clean_exit`` reason
    #: (``idle-exit``, ``retiring for 0.85.0``, ``SIGTERM``, ``socket-stop``).
    #: Empty string when no record exists, matching its neighbours' convention so
    #: no surface has to branch on key existence.
    stop_reason: str = ""
    #: DID A PERSON ASK FOR IT — ``True`` only when a durable stop marker covers
    #: that run, ``False`` for a policy exit or an unattributed signal, and
    #: ``None`` when there is no record to answer. The tri-state is deliberate:
    #: collapsing "no evidence" into ``False`` would report every crash as a
    #: departure nobody requested, which is a fact nobody observed.
    stop_requested: bool | None = None
    pending: str | None = None
    busy: bool = False
    #: This runtime HAS COMMITTED TO LEAVING and is finishing work in flight
    #: first: the phrase its record published (``SessionRecord.leaving``), or
    #: ``""``. The one field that makes a drain visible outside the runtime's
    #: own log — for up to ``SIGNAL_DRAIN_S`` a signalled runtime is alive,
    #: working and otherwise indistinguishable from an ordinary busy one, which
    #: is what made a plain ``lop stop`` on it destructive (U1/U2, PR #1141).
    leaving: str = ""
    #: An UPDATE WINDOW is open — this IDLE runtime is moving to the build on disk
    #: and QUEUEING admissions for the successor — and this is the build pair it is
    #: moving to (``SessionRecord.updating``), or ``""``. The drain's sibling field
    #: one line up, and the reason it is a second field rather than another value of
    #: ``leaving``: the two states promise opposite things to the person reading the
    #: row. A drain will not take a message; a window already has it and will run it
    #: one second later, which is the difference between "send it again" and "wait".
    updating: str = ""
    #: The runtime is STALLED WITH WORK IN FLIGHT: its bound fired, wrote every thread's
    #: stack to its dump, was still holding work at that moment, and did NOT end the
    #: process (``stall_watchdog.held_pids``, whose marker only a fire over work can
    #: carry — finding B of the 2026-09-23 convergence round). The state beside "no bound
    #: fired", and the ONE that needs the operator: it will not resolve on its own, and
    #: the way out is ``lop stop`` (design review round 1, D1 — before this the fact
    #: reached the JSON row and no screen). The same dump's OTHER reading — a fire over
    #: nothing, which is every idle, recovered or GIL-held observation — is deliberately
    #: not this one.
    stall_held: bool = False
    #: The runtime's OWN STALL DUMP: the path the search found for this life, or
    #: ``None``. Fenced like :attr:`stall_held`, and published as the FILE rather than
    #: as a path composed from the reader's own log directory — for a fire in another
    #: store the composed path names a file that does not exist (review round 1,
    #: MAJOR-1 / QA round 1, Q-1).
    stall_dump: str | None = None
    #: When this runtime's life began (``SessionRecord.started_at``), carried so a
    #: reader can fence a leftover artifact against it without holding the record.
    #: ``0.0`` on a ``stored`` row, which has no runtime at all.
    started_at: float = 0.0

    #: A window that FAILED — the pair it could not move to (``SessionRecord.update_failed``),
    #: or ``""``. Its own field rather than a value of the one above, because the two
    #: are opposite facts about the SAME move and a reader must be able to tell
    #: "still moving" from "gave up and stayed": one promises the message runs on the
    #: new build, the other that it runs on the old one. Precedence between the three
    #: update fields, and which one a surface should render, is
    #: ``types.update_phase``'s decision — not a reader's.
    update_failed: str = ""
    #: Seconds of NO PROGRESS the last beat measured (``SessionRecord.beat_lag_s``),
    #: or ``None`` for a runtime that does not report it. Rides beside
    #: :attr:`heartbeat_age_s` because the two answer different questions about the
    #: same quiet: the age says how long the owner has been silent, while this says
    #: how silent it had already been when it last spoke — and with the CPU pair
    #: below it separates a runtime starved by its own work from one the host
    #: stopped scheduling, which ``wedged`` alone cannot (2026-09-20: five sessions,
    #: 1.5-7.2 h each, all reading as that one word).
    beat_lag_s: float | None = None
    #: CPU time this process spent since its previous beat — all threads, read
    #: in-process (``time.process_time()``), never a ``ps`` fork per tick.
    cpu_since_beat_s: float | None = None
    detached: bool = False
    version: str = ""
    source_ref: str = ""
    #: Whether this row is the session running ``/info``. The reason the row
    #: builder was EXTRACTED rather than copied: ``lop sessions`` has no such
    #: concept, and a second implementation would have drifted on the subtler
    #: fields (the ``getattr`` defaulting for mid-upgrade records) long before
    #: it drifted on this one.
    is_self: bool = False
    #: Subagent trajectories this runtime published on its record. ``None``
    #: means the runtime did not report — an older build, or a handle that
    #: cannot answer the probe — which is NOT the same fact as zero and must
    #: never be summed as one. See :attr:`SessionsInfo.subagents_unreported`.
    # Presence is additive; None remains an unreported background-job count.
    waiting_on: int = 0
    jobs_running: int | None = None
    subagents_running: int | None = None
    subagents_queued: int | None = None
    #: The LAST STORED OUTCOME for this session, read from the attention store:
    #: its kind (``complete`` / ``error`` / ``interrupted`` ...) and the reason
    #: the harness recorded for it (``incidents.render_cut_off_reason``'s
    #: sentence). Empty when the store has no row for the session.
    #:
    #: WHY IT LIVES HERE RATHER THAN ON THE RECORD. ``runtime-killed`` is the
    #: token the 2026-09-13 kill wave reached the operator through, and the one
    #: question that wave left unanswerable from a shell — "why did this session
    #: die, and did I ask for it?" — needs the OUTCOME, which only the attention
    #: store holds: a dead runtime publishes nothing, so its record is gone and
    #: its reason outlives it in the store alone. The kind is carried beside the
    #: reason so a reader never has to parse English to tell an involuntary death
    #: from a stop somebody asked for (``incidents.is_deliberate_cause`` does that
    #: from the cause, and the cause is recoverable from the reason).
    completion_kind: str = ""
    completion_reason: str = ""


@dataclass(frozen=True)
class SessionsInfo:
    """Every session on this machine, plus the roll-ups the header reads from."""

    lines: tuple[SessionLine, ...] = ()
    total: int = 0
    live: int = 0
    wedged: int = 0
    stale: int = 0
    busy: int = 0
    pending: int = 0
    detached: int = 0
    #: More than one distinct non-empty ``(version, source_ref)`` among LIVE
    #: sessions: a host mid-upgrade, running two builds at once. Worth naming,
    #: because "I fixed it and the other window still does it" is that.
    build_skew: bool = False
    #: False when the memory probes returned nothing at all, so the screen can
    #: say "not measured" instead of printing a column of ``—`` that reads as
    #: every session using no memory.
    usage_available: bool = True
    #: False when the scan itself failed, which replaces the whole section
    #: header rather than annotating it.
    available: bool = True

    # -- fleet trajectories -------------------------------------------------
    # The operator's question: how many agent trajectories are running on this
    # machine right now. Summed over LIVE runtimes only, and split into what
    # was measured against what could not be, because a total with silently
    # missing terms is the failure this screen writes essays about.

    #: Live runtimes whose build reports subagent counts.
    subagents_reporting: int = 0
    #: Live runtimes that do NOT report them. The denominator of the honesty
    #: caveat: 3 non-reporting sessions is a different fact from 3 sessions
    #: with no subagents, and only this field can tell the reader which they
    #: are looking at.
    subagents_unreported: int = 0
    #: Summed across REPORTING live runtimes only. Each term is already a flat
    #: count over one session's complete roster (nested descendants included),
    #: so this is an addition over disjoint sets: a subagent never publishes a
    #: record of its own, so it can never also be counted as a runtime.
    fleet_subagents_running: int = 0
    fleet_subagents_queued: int = 0
    #: Session trajectories — live runtimes publishing ``busy``. The same
    #: number as :attr:`busy`, named separately so the header does not have to
    #: explain that the spinner field is also a trajectory count.
    fleet_session_trajectories: int = 0
    #: :attr:`fleet_session_trajectories` + :attr:`fleet_subagents_running`. A
    #: LOWER BOUND whenever :attr:`subagents_unreported` is non-zero, and the
    #: renderer must say so rather than presenting it as a total.
    fleet_trajectories: int = 0
    #: Ids of STORED sessions left out of :attr:`lines` because reading that
    #: one row raised. A bad row costs only itself, and it is NAMED rather than
    #: silently dropped so a listing can say what it could not show: before
    #: this, one crafted sidecar emptied the whole stored half and the listing
    #: read "no sessions to list".
    skipped_stored: tuple[str, ...] = ()


@dataclass(frozen=True)
class SubagentLine:
    """One node of this session's subagent lineage, flattened depth-first."""

    job_id: str = ""
    label: str = ""
    #: ``running`` | ``queued`` | ``starting`` | ``pausing`` | ``paused`` |
    #: ``completed`` | ``failed`` | ``cancelled`` | ``gone``.
    status: str = ""
    depth: int = 0
    agent_role: str = ""
    effort: str = ""
    parent_job_id: str | None = None
    session_id: str | None = None
    live: bool = False


@dataclass(frozen=True)
class AgentsInfo:
    """Agent profiles, teams, and the subagent tree of THIS session.

    The TREE is still this session's only, and always will be: ``SubagentComms``
    is a live in-memory object on one ``Session``, so another session's lineage
    cannot be drawn without putting a socket fan-out on a diagnostic screen that
    is opened precisely when peers are wedged.

    The COUNTS are another matter, and this docstring used to be wrong about
    them. It claimed a fleet view needed a new control-socket op and a
    ``PROTOCOL_VERSION`` bump; in fact each runtime now publishes its own
    ``subagents_running``/``subagents_queued`` on its ``SessionRecord`` — the
    same purely additive contract the ``busy`` and build-stamp fields use — and
    the protocol deliberately did NOT move for it. It must not: peers read
    ``record.protocol`` as a pre-dial promise about which FRAMES a runtime
    speaks (``attach_client``, ``session_factory``, ``remote``), and a JSON
    field that touches no frame changes nothing they are asking about. The
    fleet roll-ups live on :class:`SessionsInfo`, beside the scan that
    produces them.
    """

    profiles: int = 0
    teams: int = 0
    tree: tuple[SubagentLine, ...] = ()
    running: int = 0
    queued: int = 0
    #: Settled AND STILL RETAINED. ``SubagentComms._evict_overflow`` drops
    #: settled records past its cap, so this is not "settled ever" and the label
    #: must not claim it is — a count that silently under-reports inside a bug
    #: report is worse than one that states what it counts.
    settled: int = 0
    max_running: int | None = None
    at_capacity: bool = False
    max_depth: int = 0
    #: Number of nodes below the render depth cap, folded into one summary row
    #: rather than indented off the card.
    deeper: int = 0
    #: True when at least one live runtime OTHER THAN THIS ONE reported its
    #: subagent counts — i.e. when the fleet numbers describe more than the
    #: session being looked at. ``False`` on a single-session host or an
    #: all-older fleet, where the screen must keep saying that only this
    #: session is visible. Deliberately "someone else reported", not "the
    #: feature is compiled in": the note it gates claims knowledge of other
    #: windows, and on a host where nobody else answered that claim is false.
    cross_session_known: bool = False
    #: This session's roster could not be READ (a session exposing no comms
    #: facade, or a roster read that raised). Renders as ``UNKNOWN`` with the
    #: reason in the degraded block, never as "no subagents have been
    #: launched" — the screen must not state as fact something it failed to
    #: measure.
    roster_unread: bool = False


@dataclass(frozen=True)
class EnvInfo:
    """The debugging extras a bug report is asked for on the second round trip.

    Credential KEY NAMES only — never a value, a length, a prefix or a hash. A
    "first four characters" habit is how key prefixes end up in issues, and the
    diagnostic question ("is the key even set?") is fully answered by the name.

    **No tool-call or request success/failure RATE belongs here, deliberately.**
    ``/session`` owns call-outcome measurement (tool-call validity against
    execution errors, each with a stated denominator), and a second
    success-ish figure computed here would disagree with it in cases neither
    screen explains — leaving a user with two numbers and no way to tell which
    is right. The MCP counts below are a DIFFERENT quantity and stay: server
    reachability is not call outcome. The surface split this preserves is
    ``/analytics`` = historical spend across sessions, ``/session`` = this
    session's ledger and health, ``/info`` = install provenance and what is
    actually running.
    """

    mcp_configured: int = 0
    mcp_connected: int = 0
    mcp_failed: int = 0
    #: True while servers deferred past the startup gate are still connecting.
    #: Shown, because reporting "1 of 3 up" mid-handshake makes a user file a
    #: bug about a server that came up a second later.
    mcp_settling: bool = False
    mcp_failures: tuple[tuple[str, str], ...] = ()
    approval_mode: str = ""
    #: The TERMINAL theme name (the `tui.theme` scope) — an APP fact, not a host
    #: probe: `collect_live` takes it as a parameter and the TUI supplies
    #: `theme.current_theme()`. `docs/DESKTOP_API.md` keeps that scope distinct
    #: from the desktop's own theme, so a read with no TUI behind it (the desktop
    #: `/info` host view) has nothing to measure here and ships the default.
    #: `""` is therefore this field's documented UNKNOWN spelling rather than a
    #: value a reading could take — the name of a registered theme is never
    #: empty, since `set_theme` raises on an unknown one — which is why the
    #: desktop route does not null it the way it nulls `approval_mode`.
    theme: str = ""
    terminal_size: tuple[int, int] | None = None
    term: str = ""
    colorterm: str = ""
    multiplexer: str = ""
    is_tty: bool = False
    #: ``extension`` | ``extension (stale)`` | ``none``, from the FILE
    #: classification (``browser_bridge.state.liveness``) — 0.06 ms and unable
    #: to hang. Availability nuance is ``/browser``'s job, not a diagnostic's.
    browser_backend: str = ""
    browser_name: str = ""
    browser_paired: bool = False
    mobile_installed: bool = False
    mobile_healthy: bool = False
    #: ``None`` when the relay is not installed. A port is only a measurement
    #: when something is listening on it; publishing the module's DEFAULT_PORT
    #: regardless made an unconfigured host report a plausible number, which is
    #: the "absent is not a measured value" rule this screen inherits from
    #: ``/session`` (review round 1, N2).
    mobile_port: int | None = None
    credential_keys: tuple[str, ...] = ()
    guides: int = 0
    skills: int = 0


def format_duration(seconds: float | None) -> str:
    """``42s`` / ``4m`` / ``3h 12m`` / ``2d 4h``. ONE spelling for both surfaces.

    Lives here, beside the dataclasses, because both the screen and the export
    render the same fields and a quantity that reads two ways across two halves
    of one screen is a defect — this PR's own B2/Q1 finding was exactly that,
    two surfaces reaching opposite conclusions from one snapshot. The two copies
    happened to agree on every sampled value when they were measured, which is
    the argument FOR sharing rather than against it: they agree today and
    nothing made them keep agreeing.

    ``model.py`` is the right home because it is the module both already import
    and it is stdlib-only by contract, so sharing costs no new coupling.

    ``None`` is "not measured" and says so; it is never a zero duration.
    """
    if seconds is None:
        return "unknown"
    total = int(max(0.0, seconds))
    if total < 60:
        return f"{total}s"
    if total < 3600:
        return f"{total // 60}m"
    if total < 86400:
        return f"{total // 3600}h {(total % 3600) // 60}m"
    return f"{total // 86400}d {(total % 86400) // 3600}h"


def format_bytes(value: int | None) -> str:
    """``181 MB`` / ``1.9 GB``, or :data:`UNKNOWN` when nothing was measured.

    Shared for the same reason as :func:`format_duration`. ``None`` renders as
    the unknown sentinel rather than ``0 MB``: a process whose memory could not
    be read is not a process using no memory.
    """
    if value is None:
        return UNKNOWN
    if value >= 1 << 30:
        return f"{value / (1 << 30):.1f} GB"
    return f"{value / (1 << 20):.0f} MB"


def is_shadowed_install(install: InstallInfo) -> bool:
    """Whether the running code is a checkout SHADOWING the reported install.

    **The single source of truth for that judgement**, called by the screen and
    by the export. Both used to spell the condition themselves, and they drifted
    exactly as you would expect: the screen excluded the editable case and the
    export did not, so every contributor running an editable checkout — which is
    every contributor to this repo — copied a bug report asserting their install
    was shadowed, sending a maintainer after AGENTS.md's most-documented trap
    while it was not occurring (QA round 1, Q1).

    An editable install's package IS the checkout by design, so a divergence
    there is expected rather than alarming. Every other kind diverging is the
    ``runtime/launch.py`` trap: spawned with ``-m`` and no ``cwd=``, so the
    launching session's directory precedes site-packages on ``sys.path``.
    """
    return install.import_path_foreign and install.kind != "editable"


@dataclass(frozen=True)
class InfoSnapshot:
    """Everything ``/info`` renders, with each block degrading independently.

    :attr:`degraded` maps a block or field name to the one-line reason it could
    not be read. A bug report has to be able to say WHY a field is ``—``:
    without the reason, an unreadable value costs the reporter a second round
    trip, which is the cost this screen exists to remove.
    """

    install: InstallInfo = field(default_factory=InstallInfo)
    process: ProcessInfo = field(default_factory=ProcessInfo)
    sessions: SessionsInfo = field(default_factory=SessionsInfo)
    agents: AgentsInfo = field(default_factory=AgentsInfo)
    env: EnvInfo = field(default_factory=EnvInfo)
    degraded: tuple[tuple[str, str], ...] = ()
    captured_at: float = 0.0
