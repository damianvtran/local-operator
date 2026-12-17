---
name: permissions
description: macOS privacy permissions for Local Operator Computer and runtimes — which row to enable, how to repair control access, Screen Recording and Files & Folders.
---

# macOS privacy permissions (`lop permissions`)

`lop permissions status` is read-only and never prompts. It reports the desktop
app, runtime identity and team signing. The runtime preflight checks only Screen
Recording; the identity also tells you which row to use for Files & Folders.
The **Local Operator Computer** section reports the staged helper separately.

## Local Operator Computer: macOS control access

The staged helper (`com.local-operator.computer`) needs its own Accessibility
grant, even with team signing. Check `lop computer permissions` or `computer`
with `op="status"`. If the helper is offline, `unknown` is not a denial.

Open **Local Operator Settings → Computer → Set up permissions** (or
**Reopen settings guide** if waiting).

- **First access or switch off:** Follow the helper's request. Turn on **Local
  Operator Computer**, not the desktop or runtime row, in **System Settings →
  Privacy & Security → Device Control and Data Access** on macOS 27+
  (**Accessibility** on older macOS). You can also search for
  “Allow assistive applications to control the computer”.
- **Managed or restricted:** Contact your Mac administrator. Repair cannot
  override policy.
- **Switch on but control still denied:** The saved decision may be stale.
  In the native helper, choose **Repair access…** (update the desktop app first
  if an older build lacks it). Confirm to refresh only this helper's
  Accessibility decision, then grant access again in macOS.

Recheck `lop computer permissions` and look for `accessibility: granted`.

Agents must never run `tccutil reset`, trigger prompts or operate consent UI.
Leave old path-based rows alone; deleting them won't repair the helper.

## The rows you will see

| Row in System Settings | What it is | Who uses it |
|---|---|---|
| **Local Operator Computer** | The staged helper, `com.local-operator.computer` | Native desktop control and optional screen capture |
| **Local Operator** (app icon) | The desktop app, bundle id `com.local-operator` | The desktop app, `lop serve`, the app console — and, on a host where team signing is on, **every runtime too** |
| **Local Operator Runtime** | The runtime bundle, `com.local-operator.runtime`, signed ad hoc on this machine | Every runtime on a host **without** team signing |
| Your terminal (Terminal, iTerm, Ghostty, …) | The terminal app | The `lop` TUI process itself |
| Old "Local Operator" rows with a generic icon, or an `exec` icon | Older versions used file paths | Check the reported identity rather than guessing by icon |

**One row, where possible.** When team signing is on (`lop permissions setup`),
runtimes are signed with the same Developer ID team as the desktop app and carry
its bundle id, so macOS treats them as the app: enabling **Local Operator** once
covers the app *and* every runtime. Without team signing, runtimes share one
**Local Operator Runtime** row instead — still one row for all of them, no
matter how many sessions, worktrees or updates you run.

Team signing needs the desktop app publisher's own signing key, so on most
machines it is not available and the app and runtimes use two rows: the app's
**Local Operator** and **Local Operator Runtime**. `lop permissions status`
says which applies; it suggests `lop permissions setup` only when a usable key
is in your keychain.

## Which surface is governed by which row

| You are using | Process that needs the permission | Row |
|---|---|---|
| `computer` tool | The staged helper | Local Operator Computer |
| Desktop app | The app and its `lop serve` backend | Local Operator |
| Desktop app or TUI sessions | Session runtimes (the agent doing the work, started by the session host) | Local Operator (team signing on) or Local Operator Runtime |
| TUI | The TUI process you typed `lop` into | Your terminal's row |
| `lop exec`, headless runs | The exec worker | Local Operator (team signing on) or Local Operator Runtime |
| `eval` cells, the secrets broker, browser opener, background daemons (mobile, browser bridge) | Their own runtime processes | Local Operator (team signing on) or Local Operator Runtime |
| SDK in your own Python | Your interpreter, or the terminal/IDE that started it | That interpreter's or app's own row; runtimes the SDK starts through `lop` follow the rows above |

## How it works

Runtimes are deliberately **not** children of the desktop app in macOS's eyes:
they are started "disclaimed" (or owned by launchd), so quitting, force-quitting
or crashing the app never takes running sessions down with it. The cost of that
independence is that runtimes cannot borrow the app's permissions by ancestry,
so they need an identity of their own.

macOS keys a plain executable's permissions by its **file path**, which is why
older versions accumulated one row per Python build, update and worktree. Every
runtime now executes from a small bundle, `Local Operator.lopruntime`, which
macOS keys by its **bundle id** instead — the same row at any path, across
updates and worktrees.

- **Team-signed** (after `lop permissions setup`): bundle id
  `com.local-operator`, signed with your Developer ID. Before it is used, its
  signature is checked offline against the desktop app's designated requirement.
  Measured on a host with the app's Screen Recording grant on: a disclaimed
  runtime from this bundle was evaluated by macOS as
  `requesting={identifier=com.local-operator, binary_path=…/Local Operator.lopruntime/Contents/MacOS/Local Operator}`
  with no responsible app, `subject=com.local-operator`, `authValue=2`
  (allowed) — the app's own grant, with no new row.
- **Ad hoc** (every host, the default): bundle id `com.local-operator.runtime`,
  signed on this machine without any key, named **Local Operator Runtime**
  (the bundle's display name; how System Settings draws that row — icon
  included — has not been measured yet, so go by the name).
  It never uses the app's id, so it can never disturb the app's own grant.

The runtime bundle is never registered as an application: it does not appear in
the Dock or the app switcher, and nothing that quits or updates the desktop app
selects it.

## Grant runtime access once

1. Run `lop permissions status` and note the identity line.
2. Open **System Settings › Privacy & Security** and the service you need
   (for example **Screen & System Audio Recording**, called **Screen
   Recording** before macOS 15).
3. Turn on **Local Operator** if the status says the runtimes share the
   desktop app's row; otherwise turn on **Local Operator Runtime**. If that row
   is not listed yet, it appears the first time a runtime asks.
4. For Screen Recording, run `lop permissions status` again; the runtime preflight
   should say granted. Restart sessions started before the grant.

### Turning team signing on

```sh
lop permissions setup
```

Interactive and terminal-only. It needs the desktop app installed and a
"Developer ID Application" certificate for the app's team in your keychain —
in practice, the app publisher's own key.

macOS may show one dialog asking whether `codesign` may use that key. The two
answers are a real choice:

- **Allow** signs this time only. A later `lop update` run in a terminal asks
  again. Updates with no terminal — run by an agent, or `/update` inside a
  session — skip team signing (and `lop update` logs a warning saying so), so a
  new Python build's runtimes use the **Local Operator Runtime** row until you
  sign again from a terminal.
- **Always Allow** stops the questions, but adds `codesign` to that private
  key's access list: from then on **any program running as your macOS user**
  can use `codesign` to sign with your Developer ID key without asking.

Setup asks which one you chose only when it actually signed in that run; if
this Python build was already signed, it keeps your earlier answer. To undo
Always Allow, open **Keychain Access**, select the key's private key, open
**Get Info › Access Control**, and remove `codesign`. To turn team signing off
entirely, delete `~/.local-operator/runtime-signing.json` (the opt-in record);
already-signed images stay until the next Python build, which then uses the
Local Operator Runtime row. A failed setup prints codesign's error and leaves
any earlier opt-in as it was.

Setup refuses to run in a sandboxed or redirected home directory, and it never
runs as part of starting a session.

## What turning a permission off does

- Turning **Local Operator** off revokes it for the desktop app **and**, with
  team signing on, for every runtime. That is the point of one shared
  permission: one switch.
- Turning **Local Operator Runtime** off revokes it for every runtime on a host
  without team signing; the desktop app is unaffected.
- Neither stops running sessions; the affected processes simply lose access
  the next time they use the resource.

## On a Python update (ad hoc hosts)

The ad hoc signature is tied to the exact bytes of the Python build. When
`lop update` moves to a new Python build, macOS still shows the same
**Local Operator Runtime** row (no new row), but may ask once more or show the
switch off — toggle it on again. Team-signed hosts are not affected: the app's
grant follows the team signature, not the bytes.

The same applies when **two** Python builds are in use at once on an ad hoc
host (say, an installed `lop` and a worktree on another Python version): each
build has its own bundle with the same id, and the one row remembers one
build's signature, so the grant can flip between them. This is inferred from
how ad hoc requirements work, not measured. Team signing removes it.

## Runtime troubleshooting

- **Screen Recording preflight denied with the switch on.** Check which
  identity `lop permissions status` reports and that you enabled *that* row.
  Restart sessions started before the change.
- **"Runtime identity: not created yet".** No runtime has started from this
  install yet; start a session, then check again.
- **"a path-keyed image".** The runtime bundle could not be built on this host
  (for example, no `codesign`); runtimes still work, with the older per-build
  rows. It is retried after a day.
- **"Team signing: unavailable in this process".** You are in a sandboxed or
  redirected environment (the reason in parentheses says which: HOME is
  redirected, `LOCAL_OPERATOR_RUNTIME_ROOT` is set, or
  `LOCAL_OPERATOR_CONFIG_DIR` points elsewhere); run the command from your own
  login shell.
- **"Team signing: not available".** No "Developer ID Application" key for the
  desktop app's team is in your keychain. That is the normal case: use the
  Local Operator Runtime row.
- **`lop update` warned "team signing skipped".** An opted-in host did not sign
  the new Python build (the warning gives the reason, for example Always Allow
  was not confirmed and there was no terminal). Run `lop permissions setup`
  from a terminal, or grant Local Operator Runtime.
- **The TUI itself is denied.** The TUI process is your terminal's client:
  grant your terminal app, not Local Operator.
