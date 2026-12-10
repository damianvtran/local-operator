---
name: harness-import
description: "Bring conversations and memory from one or more supported harnesses into Local Operator: select, preview, and import in one bulk job; read-only on the source."
---

# Importing another harness

Use the `harness_import` tool. It is read-only on the other harness and only
creates Local Operator sessions and memory records after an explicit preview and
admission through the normal tool approval policy. No filesystem path is accepted;
source names and source session IDs are the whole addressing surface.

## Safe flow

1. `op="sources"` — see which harnesses exist on this machine and how many
   sessions each lists.
2. `op="sessions", source="omp"` — inspect source session IDs, titles, update
   dates, message/compaction counts and availability. Follow `offset` to later
   pages of the same source. The read limit matches `sessions`: 20 rows by
   default, up to 100 per page, with no limit on the import selection. Source
   paths are never returned.
3. Use the requested scope in one `op="preview"` call. For all conversations,
   pass `all=true` and either `source="omp"` or `sources=["claude", "omp"]`.
   For particular conversations, pass `session_ids={"claude": ["…"], "omp": ["…"]}`
   with no `all` or `sources`. If the request does not say which conversations
   or sources to import, resolve the scope rather than guessing `all=true`.
   The preview writes no sessions or memory. Its text includes counts,
   warnings for missing IDs, and a session-bound handle to pass as
   `preview_token`. Follow any next-page instruction with that handle to read
   more warnings from the same preview before starting the import.
4. Call `op="import", confirm=true, preview_token="…"` once with the same
   selection and options. `confirm=true` is part of the protocol, not person
   approval. In ask mode the normal WRITE approval covers the entire previewed
   batch, not each conversation; do not ask the operator separately for a
   scope they already specified. Auto/YOLO follows the configured approval
   policy. There is no default-all import. A source-only preview is shorthand
   for looking at one source; starting that import still requires `all=true`.
5. Poll `op="status", job_id="…"` until done/cancelled/failed. `done` means
   the worker finished, not that every approved ID imported. Report the
   outcome counts and warnings, following any next-page instructions, and
   share the paths of any instruction or memory review artifacts. Only IDs
   actually seen in the preview are eligible: later arrivals are not picked
   up, and approved IDs that go missing are reported.
6. Re-run is safe with a fresh preview; each token admits at most one job. An
   unchanged transcript is a no-op, a grown source can resume, and a rewritten
   source creates a new target instead of splicing histories. Restoring a missing
   attachment blob alone does not repair an already imported row. The existing
   target keeps `image_blob_missing`; eligible new rows or a fresh target can
   use the restored blob.

## What it does not do

- It never modifies, locks, checks out, or writes inside the foreign harness.
- It never reads `auth.json`, credential stores, `.env`, settings, or plugin
  stores. Credential-shaped text in conversations is redacted before writing;
  counts are reported, values are not.
- It never auto-selects every session without an explicit import scope or
  accepts arbitrary paths. `op="sources"` is the current adapter list.
- It does not append a rewritten Claude branch or Codex rolled-back turn to an
  existing conversation; it creates a new target with a recorded predecessor.

## Antigravity journals

Use `source="antigravity"` for the local step journals at the
[`transcriptPath` locations documented by Google](https://antigravity.google/docs/hooks.md):
`~/.gemini/{antigravity,antigravity-cli,antigravity-ide}/brain/<conversation-uuid>/.system_generated/logs/transcript.jsonl`.
Conversation IDs have distinct `app:`, `cli:`, or `ide:` prefixes even when their
UUIDs match. Supported journals import chat and verified historical tool call/result
pairs without running those tools. Checkpoints and recognized system steps are
redacted provenance only, not context-compaction boundaries or live instructions.
The adapter does not read arbitrary exports or stream formats, follow attachment
URIs, import unverified media payloads, or migrate Antigravity memory or settings.
A missing or unsupported journal is reported per conversation without hiding
supported siblings. A journal that changed during import can be retried from a
fresh preview.

## Memory and instructions

Curated foreign memory becomes Local Operator facts under the core scope rules:
durable personal facts are global, work state tied to an imported conversation
is session-scoped, and untethered work state goes to a review artifact.
Instruction files (`CLAUDE.md`/`AGENTS.md`) are written to a review artifact
under `<config>/imports/instructions/`; they are never appended to live
instructions automatically. Tell the operator where the review copy is and let
them choose what, if anything, to adopt.

`include_memory=false` skips both stages. `include_instructions=false` skips
only instruction review when memory is included.
`include_subagents` is honored where the source has child transcripts: omp
includes nested sessions, Claude reports its sidechain boundary, and Codex has
no child transcript files. `include_cleared_segments` is not a parameter of
this tool in the current slice; do not pass it.

## Cancel and failures

`op="cancel"` with a `job_id` stops a running import between write batches. A
cancelled target is left with a partial manifest; importing the same source
again resumes it. Per-session failures are reported in the result and do not
abort the other sessions. If a source is oversized or unreadable, that row is
marked `unsupported` and its siblings remain importable.
