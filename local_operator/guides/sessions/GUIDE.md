---
name: sessions
description: "Use the `sessions` tool to list, inspect, spawn, resume, stop, park or peek at other local lop sessions; `lop sessions` and `lop exec --workstream` remain the CLI fallback."
---

# The `sessions` tool — local sessions, tool-first

The `sessions` tool manages other local `lop` sessions from inside a session:
top-level sessions and stored conversations. It is the tool-first path for
session work — listing what is running, opening a parallel session, ending one,
or reading a transcript — with the CLI (`lop sessions`, `lop exec`) as the
fallback for a human's terminal, a script, or a host where the tool is absent.

It does not cover subagents (they are never published sessions; `hub` owns that
surface), and it does not deliver messages or steer: `send` owns delivery, and
steering mid-turn is `send` with `now=True`. `guide://peer-messaging` carries
the message protocol.

## Ops

| op | what it does | approval tier |
| --- | --- | --- |
| `list` | live sessions as lean rows; `include_stored=true` adds stored conversations, and `query` searches names and recent content | read |
| `info` | one session: state, directory, transcript path, origin, opener, sidebar visibility | read |
| `spawn` | open a parallel session — a listed workstream by default; takes `prompt`, `name`, `tags`, `team`, `profile`, `model`, `visibility`, `background`, `peer` | write |
| `resume` | reopen a stored or stopped session headlessly | write |
| `stop` | end a running session gracefully; `force=true` is the operator-safety escalation (signals, cuts work); its wakes and monitors go DORMANT until it is reopened | exec |
| `park` | end an idle session's runtime to free memory while its wakes and monitors stay ARMED; no address parks THIS session once the current turn ends | exec |
| `peek` | a bounded transcript read — a window, a search, or a digest | read |
| `goal` | where advertised, read or set THIS conversation's standing objective | read / write |
| `loop` | where advertised, inspect, start or stop a loop in THIS conversation | read / write |
| `help` | the full per-op reference — accepted inputs with types and defaults, one example and the refusals per op | read |

Address a session with exactly one of `session` (exact id), `target`
(name/cwd substring), or `pid` — the same resolver `send` uses, so an
ambiguous target comes back with the candidate rows rather than a guess.

Cite a session inline in prose as `[Build fix](session://a1b2c3d4e5f6)` using
its `session_id` from `sessions(op='list')` (never a `task` `job_id`).

### This conversation's goal and loop

Only use these ops when the current `sessions` tool offers them. Never pass an
address, use a peer, or send the prompt back as another user message. A mention
of a goal or loop is not a request to change one. Change only what the user asks
for; setting a goal does **not** request a loop.

- `sessions(op='goal')` reads the standing objective. Add `prompt` to set or
  update it. Preserve exact wording when requested. Otherwise write a concrete
  outcome, the user's constraints, and how to verify completion or when to stop.
  For example: `sessions(op='goal', prompt='Fix the CSV export without changing
  column order. Stop when the sample round-trips and the export tests pass.')`
- `sessions(op='loop')` reads loop status. Start with **one** of `iterations=3`
  (repeat the standing goal) or `prompt='…'` (a temporary objective, not a
  replacement goal). Use the user's count or stopping criteria; don't invent
  extra work. `sessions(op='loop', stop=True)` stops the loop, not the session.
  Check the receipt before reporting a change. Neither op grants new permissions.

### Spawn inputs

| field | what it does |
| --- | --- |
| `prompt` | the task the new session runs as its first turn (required) |
| `name` | the conversation name it is listed under |
| `tags` | existing tag CATEGORIES to file it under; an unknown name is refused before anything launches |
| `team` | the team whose manager, roster and briefs it runs under; omit it and the session has NO team |
| `profile` | a reusable role/specialist (the `/agent` counterpart); it shares the one agent slot with `team`, so the two are exclusive |
| `model` | `provider/model-id`, or a bare id that keeps the configured hosting |
| `visibility` | `workstream` (the listed default) or `ephemeral` (hidden everywhere) |
| `background` | run it detached; the receipt then names the job to follow |
| `peer` | mint the session on another device instead of this one |

**A session opened for a domain with a standing team carries that team at
spawn.** `team=<name>` is what puts the team's collaboration and project briefs
in front of its manager on the first turn: a spawn does NOT inherit the caller's
team, and a `send` afterwards cannot carry a brief. The receipt echoes
`team: <name>` or `team: none`, and `op='info'` keeps reporting the binding.

## Remote sessions (mesh)

`list` covers local AND remote rows by default — each remote row names the
device that holds it — and `scope` (`all`/`local`/`remote`) or `peer` (one
device) narrows the view. With no mesh, or a relay that is not answering,
`list` shows the rows it could read plus ONE note saying why no remote rows
could be; a peer that did not answer is named. `info`, `peek`, `spawn`,
`resume` and `stop` take `peer` (a device name or id) and act ON that device's
runtime: `spawn` mints the session there; `resume` warms it, or with `prompt`
drives a turn there and returns the owner's reply; `stop` with `peer` is the
OWNER's idle-only stop — its runtime takes the same atomic idle latch a local
`stop` does, so a working or wake-due session is refused and no signal is ever
sent. It needs your drive grant on that device, and both this device's relay and
the peer's build must offer the idle-only stop (`session-stop-idle-v1`); an older
relay or peer is refused with nothing sent. `force` is never sent to a peer
(refused, nothing sent): the operator force-stops it on that device. If the
answer is lost after the request went out, the receipt says UNCONFIRMED — the
stop may have landed — and nothing is retried; check `list` with that `peer`
before asking again. `park` with `peer` is still refused. `peek` with `peer`
takes every local window — `steps`, `head` (the original request),
`before_id`/`around_id`, `query`/`regex`, `digest` — and the OWNER reads its
own journal with the same readers and budgets as a local peek, so stored
sessions are readable and nothing is started there. A peer-side `regex` is
length-capped and may not nest quantifiers (it runs on the owner's CPU). A
peer-side `query` counts matches in the NEWEST 16 MiB of the owner's transcript
and names that span plus the older bytes it left unscanned. To search those,
repeat the same query with `scan_before=<next_scan_before>` (CLI
`--scan-before`): each call scans the next 16 MiB back until the start. An
owner on an older build answers the newest `steps` of a LIVE session instead,
and the result's note names the reason and the dropped windows.
Message delivery to a session on another device is `send` with `peer`;
`guide://peer-messaging` carries it.

**Artifact provenance.** Cite a peer-session artifact with its owner peer, exact
session id and source reference: `peer=<owner>, session=<sid>,
ref=scratchpad://<relative-path>` (or `ref=attachment:<id>`). A peer's absolute
filesystem path is not a portable citation, and a bare `scratchpad://` reference
resolves in the reader's own session, not the source session. To inspect the
artifact, use the existing CLI pull recipe in `guide://network` under "Reading
an artifact from a peer session"; keep the original peer, session and reference
in review/evidence citations even after reading a local copy.

A session on a mesh node delegates its OWN lane's review, QA, design and UX
with `task` subagents (`agent='reviewer'`, `'qa-tester'`, `'designer'`,
`'ux-reviewer'`), exactly as locally — never by spawning parallel sessions.
`spawn` is only for work the user asked to run as its own session, or to host
another manager's lane at their request, and then ONE host session per lane,
never one per round or per reviewer. A role refused with "effort tier 'hi' is
unavailable" is a node missing `subagents.models.<tier>`: run `lop network
definitions push --peer <node>` (or `--all-peers`) from the operator's device —
the one that signs for the operator, the only one that sends tiers — or set the
tier on the node; a node keeping its own tier map needs the tier set there. It
is never worked around with `model=inherit` or a session unless the operator
asks.

Every session on a machine shares its memory, so `bash` queues heavy jobs (builds,
type checks, JS test runners, `pytest -n` or on a directory) machine-wide, in
arrival order: one large job at a time with 16 GB or less (parallel builds OOMed
such a host), up to four with more. Jobs capped at 1024 MB or less
(`memory_mb`, enforced) may run beside them when memory allows, so set it on
small heavy runs (at 1024 or more it makes any command heavy). A call that must wait returns a QUEUED job that keeps its place,
starts itself and delivers its result: do other work, never re-run it. It gives
up after an hour. `lop services heavy run -- <cmd>` holds a slot until it exits:
wrap only a script's heavy step. For a production fix or incident only, `heavy run
--first "<reason>"` or `heavy first <id> "<reason>"` goes ahead of the waiting jobs.
`lop services heavy status` lists holders and waiters. Switch:
`bash.heavy_jobs.enabled`; node tuning: `LOCAL_OPERATOR_HEAVY_JOB_SLOTS`,
`LOCAL_OPERATOR_HEAVY_JOB_WAIT_S`. Watchers and dev servers never queue.
On Linux a heavy `bash` call also runs in a systemd scope whose kernel limit is
its memory budget (`memory_mb`) x1.25 (at least +512 MiB), never above half the
machine's RAM; a kernel kill there reads `MEMORY LIMIT EXCEEDED: the kernel
stopped…`, and the limit counts tmpfs/`/tmp` writes and file cache. It is a
ceiling against accidental spikes, not a boundary: a command can lift or leave
it. The release row says `uncontained` when it saw that; a brief or indirect
escape can go unseen.
Turning it off (`bash.heavy_jobs.scope` or `bash.memory.enabled` false) is an
operator action: `lop config edit <key> false` or /settings, no restart. The
agent `setting` tool refuses it; that closes only that tool, and a bash
`lop config edit` still writes the key.
`pytest <named files> -n 0` needs no slot. Never escape the queue by
backgrounding a build with `nohup`/`setsid` or splitting it across sessions.
`systemd-run --user --scope -p MemoryMax=…` caps a job in addition to the queue, never instead of it.
Known limit: `uv cache prune` needs uv's exclusive cache lock, which no one
gets while any session runs `uvx workspace-mcp`, so prune only a quiet node.

## Visibility: `spawn` is listed by default

`spawn` opens the run as a **workstream** by default: the operator's sidebar,
`/resume` and the phone list show it, labelled with the session that opened it.
The default is deliberate — a parallel run should not go hidden because a flag
was forgotten — and every spawn/resume result names the visibility it produced.
`visibility="ephemeral"` is the explicit opt-out, for a throwaway run the
operator did NOT ask to see; ephemeral runs are hidden everywhere and silent.

Spawn only when the USER asked for the work to run separately. An independent
slice of the current job is still a `task` subagent — `guide://agents` carries
that decision.

`resume` never re-stamps: `origin.json` is written once at creation, so a
resumed session keeps its visibility. A hidden session stays hidden; the remedy
is a new workstream, not an edit.

`stop` ends an IDLE local session and releases its session lease. It never
signals and never cuts work: a session that is working (a turn, an approval, a
subagent or a job), one due a wake inside the hold window, or an older owner
that cannot promise an idle-only stop is REFUSED, and the refusal names which.
The same holds for a `peer` target: the owner decides idleness on its own device
(see above). Restart is two auditable calls (`stop` + `resume`).

`force=true` is the one escalation, for operator safety only: the operator asked
for that session to be ended, or it is a memory runaway. It runs `lop stop
--force`'s ladder — a stop marker the runtime's signal gate honours, an
identity-checked SIGTERM, the receiver's bounded drain, then SIGKILL of that exact
process — and it cuts the work in flight. A refusal names it; a refusal you have
no such reason to override is the answer. A bare `kill` from `bash` is refused by
the runtime itself (no marker sanctions it), so never reach for one instead.

The wake supervisor also ends a runtime on its own when that runtime's OWN memory
stays over `session.runtime_memory.limit_mb` (default 8192 MiB) for about three
minutes: its wakes and monitors go dormant, and the session reads why the next time
it opens.

## Stop vs park

Both end an idle runtime through the same idle-only ladder (never a signal,
never a cut turn). They differ in what happens to the session's schedules:

| | `stop` | `park` |
| --- | --- | --- |
| runtime process | ends | ends |
| wakes | DORMANT (`stopped_at`) — will not fire until someone reopens it | ARMED (`parked_at`) — the wake supervisor fires them and reopens the session |
| monitors | DORMANT | ARMED — the supervisor runs read-only checks (`bash` allow-listed commands, `read`, `grep`, `glob`, `web_fetch`, `code_requests`, read-only MCP tools) itself and reopens the session only when one changes, or when an unreachable MCP server's stall or give-up notice is due; `web_search` monitors reopen it on every due tick |
| use it when | the session's work is over | you only want the memory back |

The stop receipt says how many wakes and monitors it made dormant and names
`park` as the alternative. Free memory with `park`; reserve `stop` for ending
work. Reopening the session (any engage) clears either stamp.

**A park lasts until the next reopen.** Once a wake or a monitor change brings
the session back, it is an ordinary session again: when it later goes idle and
its runtime exits on its own, nothing is stamped, and its monitors go back to
reopening it on every due tick (the cold-session behaviour). Park it again if
you want the memory back for longer. A `web_search` monitor reopens a parked
session on every due tick, and so does an MCP monitor whose server needs a
credential only a session can use (a passphrase-locked secret store, or a
sign-in borrowed from another device); parking such a session saves little.
An MCP server that is down or needs re-authentication does not reopen it: the
supervisor records the retry and reopens it only to tell you, after 30 minutes.

**Self-park.** `sessions(op='park')` with no address parks the calling session
once the current turn ends: a detached helper waits for the owner's idle latch
and then parks it, so the turn is never cut. It is refused (nothing scheduled)
while this session has a running subagent, a background job or an open ask.
Use it when you have nothing left to do until a wake or monitor fires.

**macOS recovery.** `macos_bootstrap_dead` means the launcher lost access to
system services. No new worker started. If a surviving runtime loses account
lookup, launchd or DNS, its children can inherit the fault. Let it exit normally,
then let a healthy supervisor wake the **same session ID**, or use a healthy,
independent current install to `park` it only when detached and idle. Verify the
old owner is gone before `resume`: a scheduled self-park helper is not a park,
and a due wake can still reach the old process. If the loaded generation was
removed and the helper cannot import, use only that external idle-only park.
Never force it or override viewers, observers, open asks, jobs or a refusal.
Check what actually ran, including failures before the first model step, and
reconcile partial effects before resuming. Verify one owner and working services
on the same ID; don't replay work blindly.

**Under pressure, the fleet guard parks first.** When the machine memory pass
reaches its act line, or swap on the data volume outgrows the free space (or
free space drops under 2 GiB), the wake supervisor parks idle, detached
sessions — oldest-idle first, never a busy one, one a viewer is attached to,
the chief of staff (Aida) or an engine duty session — before it would end a
build. It also leaves alone a runtime inside its keep-alive window (just
opened, reopened by a wake or monitor, warmed for a viewer, or just left by
one; at least 5 minutes) and a session with an armed monitor the supervisor
cannot check itself (the cases above), which parking would only reopen every
tick. Each park logs one `pressure park:` line
in the supervisor log, and so does each monitor-based skip.

## Resume — the canonical flow

`sessions(op='resume', session='<id>', prompt='<what to do next>')` reopens a
stored or stopped conversation headlessly. The receipt says what was opened —
session, job and pid once published — and never claims more than the ledger
knows: a job that died before the session went live returns an error naming
the worker log and the CLI fallback below, and a job still booting says
"starting" and points at `lop exec --status <job>` rather than claiming a
reopen.

```
sessions(op='resume', session='a1b2c3d4e5f6', prompt='continue the audit')
→ reopened "audit" (session a1b2c3d4e5f6, job d83d63e37b63, pid 50601) — …

sessions(op='help')     # the full per-op reference, on demand
```

Validation is per op, and a refusal names the set the op DOES take — read it
instead of retrying blind:

```
sessions(op='resume', session='a1b2c3d4e5f6', prompt='go', timeout_ms=1)
→ `timeout_ms` is not a sessions parameter. `resume` takes:
  session|target|pid, prompt, background. Call op='help' for the full per-op
  reference.
```

The always-loaded description carries each op's accepted inputs; `op='help'`
prints the fuller reference (targets, defaults, refusals) any time, and
`read tool://sessions` serves the same text where that reader exists.

## Bounded peek

`peek` reads a transcript WITHOUT pulling the whole journal into context:
operator transcripts run to hundreds of megabytes, so every read is bounded and
every op's default output is budgeted (a `list` stays near 600 tokens; a
12-step `peek` near 1,800). When a body is over budget it is spilled — the
result's `details` carries a `spill` handle you can expand.

- `steps=N` — the last N steps (default 12, max 50).
- `head=N` — the first N steps, for how the session started.
- `before_id=...` / `around_id=...` — cursor windows using the entry ids an
  earlier peek returned; ids are stable across compaction, and the reply's
  footer carries the continuation hint plus `has_older`/`has_newer`.
- `query="..."` — walks the transcript BACKWARD from its end until a step
  matches (literal text; `regex=true` for a regex), then reads the window
  around the match. It reports `scanned_bytes`, and when the search budget is
  exhausted without a hit you get the honest miss and how to widen it.
- `digest=true` — a compact fold of the newest rows: counts per kind, the
  newest user ask and assistant line, the last tool calls, and live state.

One window per call: `steps`, `head`, `before_id` and `around_id` are mutually
exclusive; `regex` needs `query`; `digest` stands alone.

## Raising another session's ask

An ask belongs to ONE session. Its `a-xxxx` id is unique within that session,
no OTHER session's tools can settle it (the operator's surfaces — desktop,
phone, terminal — answer it in place), and nothing links a copy of an ask to the
ask it came from. So re-asking a watched session's question creates a SECOND
ask: the operator answers the copy, and the original stays open, unread, and in
every list.

- **Read before relaying.** `sessions op=list` already marks a live session
  whose ask is pending; `peek` it for what was asked, and never re-ask a settled
  question.
- **Point rather than copy.** "<session title> (<sid>) has open ask a-xxxx ("<few
  words>"): <one line>; answer it there." The operator answers once, in the
  session that owns the question. The few words are the ask's own first
  question in brief, so a person can match the id to what was asked.
- **If you must copy an ask into your own** — the operator is not looking at the
  origin — keep the copy attributable: its first line is `From <session title>
  (<sid>), ask a-xxxx ("<few words>"):`, its questions copied verbatim, and one
  original per copy, never mixed with your own items. Never copy a SECRET
  question: only its own card can answer it, so point at the origin ask.
- **Settle both ends.** Your copy answered: `send` the answer to the origin
  session — the operator answered it, words verbatim — asking it to settle with
  `ask_withdraw reason=answered_in_chat`, one of the tool's two reasons, which
  records those words in `answers`. Origin settled first: withdraw your copy
  with `ask_withdraw reason=moot`.

## What it does NOT do

- **No messaging or steering** — delivery, wake modes and model switches are
  `send`'s; there is no steer op here.
- **No subagent lifecycle** — subagents are `task`/`hub`'s surface.
- **No scheduling** — `wake`/`monitor` are untouched; a spawned session may
  arm its own.
- **No project linkage** — use the `project` tool.
- **No interactive launch** — the interactive path (`lop`, `lop --resume`)
  stays refused for every agent shell; resume here is headless.
- **No team or profile setter beyond `spawn`** — two setters live outside this
  tool: `/team <name> <request>` inside a RUNNING session (`guide://teams`,
  "Running a team"), and for a stopped one
  `lop exec --resume <session-id> --team <name> -- "<request>"`. The prompt
  there is a required POSITIONAL (exec's `command` argument), not a `--prompt`
  flag: `lop exec` has no such option — passing one exits 2 with
  `lop: error: unrecognized arguments: --prompt` — and a run with no prompt
  refuses with `exec failed:` and the no-prompt sentence. Consequence: a `send`
  cannot carry a team's brief, so a session asked to apply a team's standards
  must ALREADY carry that team — read the `team:` line from `op='info'` first.
- **No hand-editing under `~/.local-operator/sessions/<id>/`** —
  `attachment.json` there is the RESUME SIDECAR. Its only writer is
  `resume.write_session_attachment(session_dir, *, team, agent, goal)`: three
  keyword-only arguments, all three always written. A hand-written file holding
  only `team` therefore CLEARS `agent` and `goal` (they read back as `""`), and
  keys you invent are silently ignored. It is read back when the session is
  next constructed (the runtime restores the attachment) and by listings that
  paint the team badge. Change the binding through the real setters — spawn's
  `team=`, `/team`, `/agent`, `/goal` — so the record stays consistent.

## Fallback (CLI)

Where the tool is absent — a human's terminal, a script, a host without it —
the CLI remains:

```bash
lop sessions                                  # the live-session table
lop sessions --all --json                     # stored sessions too, machine-readable
lop exec --workstream --name <name> "<task>"  # the CLI fallback for a spawn
lop exec --resume <session-id> --background   # the CLI fallback for a resume
lop exec --status <job-id>                    # follow a background run
```

`--workstream` is what makes a CLI-spawned run listed; without it an
agent-opened run is hidden and silent, and the stamp is written once — it
cannot be promoted afterwards.
