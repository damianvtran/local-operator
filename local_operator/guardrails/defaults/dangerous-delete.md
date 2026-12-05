---
name: dangerous-delete
scope: tool:bash
resolver: destructive-paths
action: review
question: Did the user's request clearly call for deleting, moving away or overwriting these paths, or are they regenerable caches/build artifacts/temp/scratch or finished worktree/own creations with no unfinished uncommitted work?
---
Protected paths — `/` and top-level system directories, `$HOME`, user credential
directories (`~/.ssh`, `~/.aws`, `~/.gnupg`), harness state/config/secrets/rules/hooks/analytics,
primary repository roots and `.git` directories, and another live session's active
data — require explicit operator approval and cannot be removed unilaterally.

Allowed without asking: regenerable caches and package stores (`~/.cache`,
`~/Library/Caches`, `~/.npm`, `~/.pnpm-store`, `DerivedData`, Cargo/Gradle/Maven/Go/Bun
caches), deep build/env directories (`target`, `node_modules`, `.venv`, `build`,
`dist`, `.next`, `__pycache__`, etc.), temp children (`/tmp/*`, `$TMPDIR/*`),
explicit non-git scratch (`~/workspace/*`, `~/qa-*`), your own session/lineage
creations with no unfinished work, and finished idle linked worktrees (clean,
merged on origin or by squash/PR, no open PR, no live owner/cwd).

A trusted direct-user instruction approving cleanup of completed linked worktrees
may authorize that class via scoped consent when fresh checks prove every exact
target clean, idle and with no open PR. Ask the operator only for unapproved
protected or ambiguous foreign paths, spelling each exact full path in the question
or option label; never reroute around a refusal.
