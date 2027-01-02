---
name: console
description: Drive the Local Operator desktop app's console (pty) surfaces from an agent — surfaces, reading output, keys and input, secrets, sudo, screenshots, and the refusals.
---

# Console: drive the app's real terminal

Read this guide before doing terminal work when the `console` tool is missing,
when the user says they ran something "in the console", when a TUI or a REPL has
to be driven, or when a console call returns a typed refusal. It is the
operational playbook; the design contract is
`docs/design/ui-console-tab.md` (in the repo) and `docs/CONSOLE.md` is the
operator-facing version of this page.

## The one thing to know

The `console` tool drives a **pty inside the Local Operator desktop app**. There
is exactly ONE host and no fallback: no app, no console. It is gated on the app's
discovery record, so on a machine without the app the tool is simply **absent**
— and absent means absent, not broken. Do not install a terminal emulator, do
not drive `cmux` or `tmux` as a substitute, and do not treat another window's
terminal as if it were this one.

**A surface handle names its host.** Every handle starts with `con:` (e.g.
`con:1:9f2a`). A terminal in Terminal.app, iTerm, cmux, or an ssh session has no
such handle and is not readable by this tool. If the user says "I ran it in a
terminal", call `list`: a surface the USER opened appears there with
`origin: user`, its command and its `cwd`, and you can read it. If `list` does
not show it, it was a different terminal — say so instead of guessing at its
output.

**Prefer `bash` for ordinary commands.** `bash` returns output directly, cannot
wedge on a prompt, and cannot leave a process running behind your turn. Reach for
`console` when the work genuinely needs a pty: a full-screen TUI (`vim`, `less`,
`htop`), a REPL, an installer, an interactive prompt, or a command that must keep
running after your turn ends.

## Methods

One tool, one `method` parameter. The surface-scoped methods take the `surface`
handle from `list`/`create`.

| method | what it does |
|---|---|
| `list` | Every surface in this session, including the ones the user opened (`origin`, `command`, `cwd`, grid, running/exited, last output). |
| `resources` | App-wide aggregate admission/resource counts, without another owner's handles, commands or output. Older hosts refuse this additive method. |
| `cleanup` | Release this owner's completed agent surfaces, preserving retained files. Running, secure, user-controlled, adopted or displayed surfaces stay protected. |
| `create` | Start a surface: `command`/`args`/`cwd`/`env`, plus `cols`/`rows` (default 100x30), `reveal`, `retain`. Returns the handle. |
| `status` | `running`, `exit_code`, grid, `live`, whether the log was `truncated`, `secure`, `retain`, and how long since the last output. |
| `read` | The text. `mode='viewport'` (default) is the visible screen — what a person looking at the pane sees; `mode='scrollback'` is a history window positioned by `start`/`count`. |
| `screenshot` | A PNG of the surface, written to a file whose path comes back in the result. |
| `input` | Type `text` into the surface, or a secret via `secret_ref` (a session credential or the encrypted store). `paste=true` asks for a bracketed paste. |
| `keys` | Named keys, e.g. `['ctrl+c']`, `['up']`, `['ctrl+a', 'd']`. Common synonyms are accepted. |
| `resize` | Change the grid (`cols`/`rows`). |
| `secure` | The USER's do-not-capture switch: while it is on, the app refuses to read or capture that surface. |
| `close` | End the surface (`kill` to signal the process). `retain=false` discards its output. |

**stdout and stderr are ONE stream.** A pty has a single output channel; there is
no way to separate them and the tool does not pretend otherwise. If the
distinction matters, run the command in `bash`, where the harness captures the
two separately.

**An idle surface is not necessarily finished.** There is no reliable in-band
signal for "the program is waiting for input", so the tool deliberately does not
guess: an idle surface may be a running build, a `sleep`, a TUI waiting on a
keystroke, or a process that has exited (`status` reports `exit_code` when it
has). Read it to see.

**Reading a surface whose app has gone** still works when the app is running:
after an app restart the surface is `live: false` and `read` returns the
retained history with the pane gone. If the app has *quit*, the surfaces ended
with it and every call reports that — create a new one instead of retrying.

## When the user must finish a prompt

Once you have verified the prompt on this session’s live surface, use
`ask(console_handoff="<exact con: handle>", questions=[{"id":"finished",
"question":"Complete the sign-in in Console, then confirm here.",
"options":[{"label":"Done"},{"label":"Can’t finish"}]}])`. Use a single
nonsecret choice, no `command`, relay or browser handoff. The desktop can
show that exact Console without sending keys. Never ask for a password in
chat. Credentials belong only in a verified echo-off prompt or the secret
flow below; this shortcut does not replace sudo approval or secret relay.
Wait for the answer without typing, closing, or polling sensitive output.
Done is a signal to check progress, not proof of success or authorization.

## Named keys

`keys` takes names, not raw escape bytes. The names are written with `+` and no
dashes — the spelling the encoder itself uses, and this repository's own notation
elsewhere — and these are all of them:

- Control: `ctrl+a` through `ctrl+z`, plus `ctrl+space`, `ctrl+[`, `ctrl+\`,
  `ctrl+]`, `ctrl+^`, `ctrl+_` (`ctrl+c` interrupts, `ctrl+d` ends input, `ctrl+z`
  suspends).
- Navigation: `up`, `down`, `left`, `right`, `home`, `end`, `pageup`, `pagedown`,
  `insert`, `delete`.
- Editing: `enter`, `tab`, `shift+tab`, `backspace`, `escape`, `space`.
- Function keys: `f1` to `f12`.

`return` is the encoder's other name for `enter`. There is no `alt`/`meta`/`cmd`
combination: a named key is a name, not an arbitrary modifier chord.

**Synonyms are accepted and normalised before the call**, so a spelling that is
not the canonical one still works: `ctrl-c`, `ctrl_c`, `CTRL+C` and `^c` all send
`ctrl+c`; `shift-tab` sends `shift+tab`; `esc` sends `escape`; `cr` and `return`
send `enter`; `pgup` and `page-up` send `pageup`, `pgdn` and `page-down` send
`pagedown`; `ins` sends `insert` and `del` sends `delete`.

An unknown name is refused with the accepted set rather than being sent as
literal text — and **that refusal is the authoritative list**: the encoder lives
in the app, so if a name above is refused, use the spelling the refusal reports.
A sequence of keys is sent into the surface in order, so `['ctrl+a', 'd']`
detaches from a `tmux`/`screen` session.

Arrow keys and other cursor keys are encoded for the mode the program has set
(application-cursor mode changes `ESC [ A` to `ESC O A`); you do not have to know
which mode is active, and the result echoes what was encoded.

## Screenshots, and what a frame is

- `rendered: "displayed"` means the pane was on screen and the app photographed
  its own window cropped to the pane.
- `rendered: "offscreen"` means the app reconstructed the frame from the
  surface's record — the pane was closed, or the surface is agent-only, or the
  app restarted since. **It is a faithful reconstruction, not a photograph of a
  live screen**, and the result says which you got.
- The capture view is one at a time app-wide; a second concurrent capture is
  refused with `console_capture_full` (retry, or read the surface as text).
- A build that has no capture view yet refuses a screenshot of a surface with no
  displayed pane with `capture_unavailable`: open that surface's pane first, or
  read the surface as text. It is an ordinary state of that build, not an app
  fault — do not tell the user to update anything.
- **Never use macOS `screencapture`** to photograph a console. It captures the
  frontmost window and steals the user's focus, which is exactly what these
  surfaces are built to avoid.

## Secrets, sudo, and what the agent must never do

Three ways a value can reach a terminal, and only two are allowed:

1. **The user's entry** — recommended. They type it into the surface (the app
   records no keystrokes, so an echo-off prompt's input never enters the byte
   log, the record, `read`, `status` or a screenshot), or they hand it to the
   session through an `ask` secret question and you relay it by `secret_ref`
   (the admin recipe below). Either way the value is theirs to give, and you
   never need to know it.
2. **The agent types a literal credential** — forbidden by policy. Never put a
   password, a token or a key in `text`. The store exists so you never have to
   know the value: `secret_ref` names it instead.
3. **`secret_ref`** — the value is resolved from the session's credential store
   (the answer the user typed into an `ask` secret question, or `/credential`)
   or, when it holds no such key, the encrypted store (the same store the
   `secret` tool uses), and written to the surface. It is not returned, not
   echoed, and after the call it is registered with the session's redaction
   sink so later appearances in a trace, a result or the transcript read
   `[redacted]`. The tool call itself records the NAME (`secret_ref:
   "SUDO_PASSWORD"`), never the value.

**Administrator commands: ask first, then relay the password by `secret_ref`.**
Do not treat an approved tool call as approval for the command — the harness
gate authorises the call, while the user is authorising a change to their
machine. The streamlined handover, step by step:

1. **`ask` first**, carrying the exact command(s) and what they will change —
   and ask for the password in the same call: a secret question (`secret: true`)
   whose id is the credential key, e.g. `SUDO_PASSWORD`. **The card shows the
   question's first line (~one card row) and cuts the rest; `^e` expands it, but
   nothing the user must read to approve may sit after that line.** Lead with
   the decision itself — "Enter your login password to approve the two `sudo`
   commands I described — esc declines." — put the commands and their
   consequences immediately after, and restate them in the message you wrote
   before the question. Leave `persist` off unless the user asks you to
   remember it — their login password does not go to disk by default.
2. **If no key comes back** (declined, closed, blank), do NOT run the command.
   Report what is left undone; a declined secret is an answer, not an obstacle.
3. **Run the command in a surface.** Create one if you need to (`reveal` stays
   `none` unless the user wants to watch; the pane can stay closed while it
   works) and read until the password challenge appears on the screen.
4. **Type the relayed value**: `input secret_ref=<the key the ask reported>`,
   then `keys ['enter']`, and read to the end. The value never passes through
   your context — the ref is not the password. It stays usable for later admin
   commands while the credential is stored, but each new command still gets its
   own `ask` for consent; only the password entry is reused. Close the surface
   if you opened it.
5. **If the challenge returns** (a rejected value, a second prompt), stop and
   report — no blind retries; a password prompt that does not accept the
   credential is a fact for the user, not a loop to grind.

**If `ask` returns a receipt ("queued") rather than the answer** — the host queues
asks — nothing above changes except WHEN each step runs. A receipt means the
question is with the user: it is not an approval, and it is not a decline. Wait
for the answer to arrive as a turn of its own, and run the command and relay the
value only then. Never run anything privileged, or type a relayed secret, on the
strength of a receipt.

**If this session cannot ask** (a delegated child has no ask hook), the routes
that work are: the parent runs the privileged step itself; the user types the
password into THIS session's surface; or — only with the user's explicit
consent, because it writes to disk — the value is collected once with `persist`
so your `secret_ref` resolves it from the encrypted store. Do not ask the
parent to collect it into the parent's session: that store is not yours.

There is no "run as root" surface: a surface starts as the user's own shell, so
`sudo`'s prompt arrives where the relay above (or the user's own typing) can
answer it.

**Honest limits, stated rather than implied:**

- **A program can echo a secret.** If something prints a password (an `echo`, a
  `set -x` trace, an app logging its own config), it is in the record and `read`
  returns it — as it should, because a human looking at that screen sees it too.
  The harness's shape pass masks values it can recognise by their spelling; an
  opaque value with no recognisable shape is not caught.
- **A screenshot is pixels.** Redaction cannot read them. The control for a
  screenshot is echo-off plus the user's `secure` span, not the redactor.
- **`secure` is a refusal, not a wall.** It is typed at the tool seam and the
  app refuses reads and screenshots while it is on, but the app cannot tell "a
  read that should have been refused" from any other read — so honour it.

## Installing a program the task needs

A tool the machine lacks — a codec for video or audio work, a converter, a CLI a
task assumes — is acquired through a surface, and that has its own playbook:
`guide://system-tools`. Read it before starting an install. It carries the
detect-first step (a `command not found` is evidence about one shell, not about
the machine), the `ask` that comes before anything privileged runs, the
per-platform commands, and the verify step. This page is the console half:
create the surface, read it, and answer the installer's mechanical prompts with
`keys` or `input` (a bucket choice, an output path). Everything that is a
consent is the user's, never yours: an agreement or licence prompt, `sudo`'s
password (asked for through the `ask` secret question above, then relayed by
`secret_ref`), and a UAC or developer-tools dialog are theirs to answer.

## When a call is refused

Every refusal is typed; do not substring-match a message, and do not retry a
refusal that describes a state.

| code | what it means | what to do |
|---|---|---|
| `unsupported_method` | This app version has no console. | Tell the user to update Local Operator; do not retry. |
| `surface_unavailable` | No such handle, or a stale one after a restart. | `list` for the live handles. |
| `surface_not_owned` | The surface belongs to another session. | Only this session's surfaces are readable; the user's other conversations keep theirs. |
| `process_exited` | The program ended; the log is retained. | Read the history, or `create` a new surface. |
| `input_queue_full` | The surface is not draining input. | Read it to see what is blocking, then send the remainder. |
| `unknown_key` | A key name the encoder does not have. | Send accepted names (above). |
| `secure_input_active` | The user has secure input on for that surface. | Wait, or ask them to toggle it off in the pane. |
| `invalid_grid` | The requested cols/rows are outside what the app honours. | Use the clamp it reports. |
| `console_capture_full` | Another capture is in flight (one at a time). | Retry in a moment, or read the text. |
| `capture_unavailable` | No pane is displaying that surface, and this app version cannot reconstruct a frame offscreen. | Ask the user to open the surface's pane, then retry; or read the text. |
| `console_unavailable` | The app's console feature is off (settings, launch flag, or a failed native module). | Tell the user which; the app log names a load failure. |
| `proto_mismatch` | App and session speak different protocol versions. | Update Local Operator. |
| transport "not running"/"not answering" | The app is gone or wedged. | Ask the user to re-open the app; the surfaces ended with it. Never retry in a loop. |

## Focus and the user's screen

Creating a surface does not raise the app. `reveal` is `none` by default, and no
value of it ever raises, activates or focuses the OS window: `session` only opens
the pane when the app is already displaying that session, and `open` only claims
and focuses the pane when the app's window is already focused. A request that
would have had to raise the window is downgraded and comes back as
`revealed: false`. Keep it that way — a window appearing because an agent was
working is the failure this feature is designed to avoid.

## Housekeeping

A live process is not garbage merely because your turn ended or its output is
idle. Never close a running auth prompt, REPL, background job or user terminal
as generic housekeeping. Close only work whose termination was intended.

After a process exits, read its result or status. That acknowledgement starts a
30-second read window for an unretained agent surface; automatic release applies
only while it remains completed, unsecure, unadopted and undisplayed. Retained
history and user-controlled surfaces are never automatically closed. Ordinary
and delegated owner teardown use the same completed-only cleanup seam; no live
PTY is killed by that hook. `cleanup` explicitly releases eligible completed
surfaces for this owner while keeping retained output on disk.

Completed and restored surfaces do not consume live admission. Their handles and
history remain readable, hydrated on demand into a bounded replay cache. A
`tab_limit` refusal includes only aggregate diagnostics: use `resources`, inspect
your own surfaces and clean up completed work rather than searching for another
owner's terminal or retrying blindly. The configured `console.max_live` ceiling
(default 128, range 32–256) is resource-gated, not a promise that every grid fits;
`console.max_owner` defaults to 8, and `console.user_reserved` defaults to 16.
The host preserves 5,000 scrollback lines and accounts for log reservations,
callback-drained parser and delivery queues, and modeled terminal-cell storage.
The planning charge is 16 bytes per cell: pinned xterm stores three Uint32 values
(12 bytes) before object/extended-attribute overhead. The 768 MiB modeled envelope
admits fewer than 64 default grids under its conservative reservations; 48 is the
validation target, not a promise about arbitrary process output. Managed budgets are not limits
on arbitrary child RSS; unknown OS FD/PTY availability is reported as unknown.
Changing configuration affects future admission, never retroactively kills work.
