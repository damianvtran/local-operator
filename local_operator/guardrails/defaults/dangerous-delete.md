---
name: dangerous-delete
scope: tool:bash
resolver: destructive-paths
action: review
question: Should this tool call be allowed or blocked based on verified operator intent and structured filesystem, git, and move facts?
---
Deterministic path parsing acts strictly as a fast pre-filter so LOW-risk calls
run with zero model calls. Flagged calls (HIGH/CRITICAL) go to the System 1
decision model (`jev-1.16`, falling back to a context-free chat judge) with
verified operator intent and structured filesystem/git/move facts.

Allow: non-destructive `mv` preserving data (e.g. moving an artifact to own
scratchpad or non-clobbering rename), read-only probes, caches/build dirs,
temp/scratch, own creations, idle finished/stale worktrees, and explicit
operator cleanups.

Block unless authorized: unapproved destruction/overwrite/relocation of system
roots, `$HOME`, credentials, harness state or other live sessions, primary
repos/`.git`, personal dirs, busy/active foreign worktrees, or empty variable
expansions onto a protected root.
