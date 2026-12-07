# Design: the generic wake-trigger layer, and its first trigger (project staleness)

Status: implemented (v1). The source of truth for behaviour is the code —
`local_operator/wakes/triggers/` (registry, records, bounds, snapshot) and its
first source, `wakes/triggers/sources/project_staleness.py`; the consuming
engine side lives in `local_operator/aida/proactive.py` (`consume_triggers`).
This document is the condensed record of the decisions; docstrings carry the
detail.

## 1. What a wake trigger is

A named **source** that periodically evaluates a condition over local state
and, when the condition holds, causes a **wake** in a **target session**
(default: Aida) whose message is labelled with the trigger. The wake is an
ordinary wake row (`WakeSchedule`) in the target's schedule list — triggers
add no new firing path and no new transcript writer.

## 2. Where it runs

The evaluation pass rides the existing wake supervisor loop
(`wakes/supervisor.py`), throttled at `TRIGGER_EVAL_INTERVAL_S` (300 s), never
a second daemon: the supervisor is the one always-on process whose job is
"make a runtime exist for this session", which is what a trigger needs. The
*possibility* of a future trigger deliberately does not keep the supervisor
resident (that would convert it into a cron); a **pending record** does count
as fireable work while it is owed, exactly like a spooled turn.

## 3. The registry and the source protocol

```
wakes/triggers/
  __init__.py                    registry + record/state IO + bounds + snapshot
  sources/__init__.py            the ONE place to add a source
  sources/project_staleness.py   v1 source
```

```python
@dataclass(frozen=True)
class TriggerInstance:
    source: str; key: str
    fingerprint: tuple  # identity of the CONDITION STATE
    payload: Mapping; age_s: float

class TriggerSource(Protocol):
    name: str
    def enabled(self, values) -> bool: ...
    def evaluate(self, ctx) -> Sequence[TriggerInstance]: ...

def register(source): ...
def evaluate_all(config_dir, now_ms, values): ...
def commit(instances, config_dir, now_ms, values): ...  # the ONLY record writer
```

Everything is stdlib-only at module scope, pinned by
`tests/unit/test_import_graph.py` alongside `store`/`spooled`/`deliveries`:
the supervisor must not pay for the harness. Heavier reads (the runtime
registry for liveness, the projects store for the re-verify) are function-local
imports inside the functions that need them.

## 4. Records, dedupe, bounds, state

```
<config>/wakes/triggers/
  settings.json               published snapshot of the trigger settings
  state.json                  dedupe fingerprints + rolling fire timestamps
  pending/<session_id>.json   ONE record per target — the owed check-ins
```

- **Dedupe & re-check backoff**: identity is `(source, key, fingerprint)` — the
  project source's fingerprint is `(id, status, int(progress_updated_at))`,
  stored as a bare list under `state["instances"]` (`STATE_SCHEMA = 1`) with
  additive per-key notification metadata (`at_ms`, `count`) in
  `state["notified"]`. An instance already sitting in the target's pending file
  with the same fingerprint is skipped; an unchanged settled condition re-checks
  with bounded exponential backoff starting from `projects.stale_after_hours`
  (4 h → 8 h → 16 h → 24 h cap, `RENOTIFY_CAP_S = 24 h`). An honest
  `op='refresh'` newer than `at_ms` resets the backoff as a fresh episode once
  another staleness window elapses; legacy entries lacking `notified` metadata
  unfreeze once and enter the normal ramp.
- **Bounds**: `wakes.triggers.max_per_day` (default 6, `0` disables) as a
  per-target rolling-24 h window, and `wakes.triggers.min_gap_minutes`
  (default 60) measured from the last fire. Blocked instances AND instances
  trimmed past `INSTANCE_CAP` (20, older-first; extras render as "and N more")
  stay unmarked in `state.json` until they actually land in the kept slice of a
  written pending record, so large backlogs drain in bounded 20-project batches
  instead of silently dropping overflow rows. Internal constants:
  `RECORD_TTL_S = 72 h`, retry walk 15 s → ×2 → 1 h cap.
- **Snapshots**: the supervisor cannot read `config.yml` (no YAML), so
  config-aware writers publish `settings.json`
  (`triggers.publish_settings` — settings write/reset, Aida's boot, ensure and
  reconcile) and the pass reads it (`triggers.read_settings`), falling back to
  the module defaults. A hand-edited `config.yml` converges at the next
  publish point (≤ her next reconcile).

## 5. Suppression matrix (fail-closed; checked every pass, at creation AND delivery)

1. `LOCAL_OPERATOR_NO_AIDA` truthy ⇒ skip.
2. `<config>/aida/state.json` absent/unreadable/nameless ⇒ skip (reads only;
   zero footprint).
3. `wakes.triggers.enabled` false, or the source's own `enabled()` false ⇒ skip.
4. `aida.enabled` false ⇒ skip — nothing creates, engages or arms a check-in
   for a target the operator turned off.
5. `aida.cadence.paused` true ⇒ skip. BOTH pause surfaces write this key,
   which is why the gate lives on it: the `held_at` marker below only exists
   while the entry carries schedules (a rowless entry cannot be stamped —
   `store.write_entry` treats an empty schedule list as "remove the entry").
6. Her wake-index entry is held (`store.is_held` — `stopped_at`/`held_at`) ⇒
   no record and no engagement. Since 2026-10-27 a stop of Aida's or the
   Librarian's DUTY session does not stamp `stopped_at`
   (`runtime/control._engine_owner`): nobody "reopens" a duty session, so a
   dormant stop switched her recurring pass off for good. The stop receipt says
   the pass still runs and names the pause lever; `held_at` is the off switch.
7. Reactive class ⇒ skip (a minimal, fail-closed mirror of
   `action_class.session_action_class`; any doubt reads reactive). The engine
   re-checks authoritatively at consume.
8. A record that predates a decline state is INERT — no engagement, no
   residency, no consume — until a lever lifts (a re-enable within the 72 h
   TTL reconsiders it) or `reconcile` drops it. THE ONE GATE
   (`triggers.declines`) is asked by creation, the supervisor's record
   plumbing (`_due_sessions`/`_has_fireable_wakes`) and the engine's consume,
   so no path can honour a lever the others ignore.

## 6. Supervisor integration

- `_load_and_reconcile_state` returns a fourth mapping (pending records) and
  reconciles it: TTL-expired and ghost (target session gone) records are
  dropped.
- `_due_sessions` appends `(target, cwd, due_ms)` for each pending record
  whose target is not scheduled/dormant, honouring `next_attempt_ms`.
- `_has_fireable_wakes` counts pending records as work (skipping dormant
  targets), so a lone owed check-in keeps the process resident.
- Failed/wedged engagements feed `triggers.note_attempt` (the spooled
  vocabulary: `wedged`/`failed`/`raised` move the walk; `started` does not).
- `serve()` kicks the pass detached at the top of each iteration; `--once`
  awaits it inline so its own state load sees the record and engages it.
- THE SHARED UNIT SERVES ONE STORE: this machine's default config root
  (`~/.local-operator`), because one user has exactly one label
  (`com.local-operator.wakes`, the systemd unit, the Windows task). A store
  other than that — `LOCAL_OPERATOR_CONFIG_DIR` pointed at an alternate or
  scratch root — is refused rather than repointed (the 2026-10-08 incident),
  and wakes there fire only while a session is open; that is the workflow a
  custom-store user should run, since the shared unit will not supervise it.
- THE SYSTEMD UNIT STOPS ONLY THE SUPERVISOR (`KillMode=process`, #3028). The
  session runtimes it engages are detached but stay in its cgroup, so the
  default `control-group` SIGTERMed every wake-spawned session on any unit
  stop/restart and SIGKILLed it at 90 s, shorter than the runtime's own signal
  drain. The relay's unit made the same choice for the same reason
  (`supervisors.render_systemd_unit`). An installed unit picks it up on the
  next `install` (the rendered text differs, so it is rewritten and reloaded).
- THE SUPERVISOR FORWARDS THE STOP, rather than leaving its runtimes behind.
  Each `serve()` invocation mints an owner token and puts it in its own
  environment (`LOP_WAKE_SUPERVISOR_OWNER`, beside its own pid in
  `LOP_WAKE_SUPERVISOR_PID`);
  `launch` passes it only to runtimes that invocation forks and scrubs it from
  every other spawn. Nothing is written to disk: the marker lives in the
  runtime's own environment, read back per pid. On a SIGTERM/SIGINT (never on
  `--once` or an ordinary retirement, which would kill the runtime it just
  started for a wake), and on uninstall, `wakes.owned_runtimes.sweep` SIGTERMs
  every runtime in THIS config root that carries the marker, whichever
  invocation's token it holds: a runtime outlives the invocation that spawned
  it, so the long-lived parked one is usually an earlier token. A process with
  no marker (the `lop serve` daemon's runtimes, interactive or mesh-created
  sessions) is never signalled. The marker means "a supervisor forked this
  runtime directly": `launch` stamps it only where the building process IS
  the supervisor (`LOP_WAKE_SUPERVISOR_PID` equals its pid) and strips it
  everywhere else, and a runtime drops it from its own environment at boot,
  so a session a wake turn messaged or spawned is never swept. The sweep
  re-checks argv, marker, config root and session at signal time against the
  exec-time environment, with a start-age check for pid recycling. It never
  signals by process name, never reaches a sibling root's runtime, and never
  SIGKILLs. A working runtime drains its turn and a
  parked approval is denied by the runtime's signal path; the supervisor does
  not wait for them, so the unit needs no longer stop timeout. A stopped or
  uninstalled supervisor no longer owns future wake delivery, and any next
  supervisor/engage applies the existing live-runtime lease rules.

## 7. The project-staleness source

The trigger staleness rule checks status in
`planning`/`active`/`qa`/`validation`, honors `progress_refreshed_at` within
`projects.stale_after_hours` (int hours, default 4, bounds 1–168, read from the
published snapshot), and applies a `created_at` grace window for brand-new
empty-progress / unstamped rows when `created_at > 0` (rows without `created_at`
remain stale by construction). `proactive._trigger_project_still_stale` mirrors
the exact same eligibility check at consume time while `projects.progress_is_stale`
keeps its immediate-stale semantics for UI badges and the in-session guardrail.
Payload per instance:
`{name, display_name, status, progress_age_s, milestones_done, milestones_total,
progress_snippet, refreshed_at_s, refreshed_age_s, sessions: [{id,
last_activity_age_s, live, busy?}]}` where `live` is `live|wedged` from the
runtime registry when it answers (`busy` included when `live == "live"`), else
`cold`/`missing` — a floor, not a verdict; "stalled" is the engine's call.

## 8. The behaviour contract (Aida)

On a project-staleness wake she triages in order using the compact payload
fields (without redundant `op='list'`/`op='show'` loops):
1. **Close-out check first (anti-scope-creep)**: when milestones (`M N/N`) or
   progress notes indicate agreed scope is already finished, message the linked
   session(s) to verify and record final milestones/evidence + `status='done'`
   (or `'paused'`) without expanding scope or unraveling operator-agreed bounds.
2. **Active unblocking**: for stalled or circularly-blocked sessions, diagnose
   what they wait on, check whether blockers cleared, resolve cross-session
   dependencies/routing, or make ONE bounded resume attempt (`lop exec --resume`)
   without force-stopping a wedged runtime — **never doing the project record
   updates herself**.
3. **Sessionless projects**: surface to the operator with a close-vs-resume
   recommendation instead of spawning unbounded work.
4. Reply briefly with what she unblocked, what closed, and what needs the
   operator.

The consume path arms ONE `aida-trigger-<8hex>` row (id over the sorted
fingerprints, idempotent), journals an `aida_trigger` receipt, and settles the
record only after the persist — the crash windows hang off that ordering.

## 9. Known residuals (accepted, watch-listed)

- **Live-target latency (closed)**: `ServingSessionHandle.tick_aida_triggers()`
  runs on `RuntimeServer._heartbeat_loop` (every 15 s) with zero I/O for
  non-Aida sessions, single `stat()` for idle Aida runtimes, and a `stat_key`
  anti-spam latch for declined or schedule-cap-full pending records. A live-idle
  Aida runtime therefore consumes newly written trigger records within one
  heartbeat instead of waiting for a restart or unrelated turn.
- **Disable/pause with leftovers**: a pending record is INERT until a lever
  lifts or the 72 h TTL drops it (the single decline gate); her own leftover
  INDEX rows still cost at most one boot, whose load-time filter drops them
  (unchanged, #1695).
- **Triple-crash duplicate**: a millisecond-scale window can re-arm one row
  once; bounded by the budget.
- **Snapshot lag** on a hand-edited `config.yml` until the next publish point.
- **Cap-at-consume**: at the 16-schedule ceiling the check-in is skipped with
  a note and the record stays pending.
