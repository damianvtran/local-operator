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
   up, and approved IDs that go missing are reported. If a staged conversation
   changes after that preview, preview it again before importing it.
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

Pi (`source="pi"`) and omp (`source="omp"`) keep the source's active branch and
compaction boundaries. They are separate sources even when their local stores
share a directory.

## ChatGPT exports

[Download an official ChatGPT export](https://help.openai.com/en/articles/7260999-exporting-your-chatgpt-history-and-data)
from OpenAI and extract it yourself. Copy **only** `conversations.json` or the
numbered `conversations-000.json`, `conversations-001.json`, … directly into
`<config>/imports/inbox/chatgpt/` (create the directory if needed; use ordinary
files, not symlinks). `<config>` is the Local Operator config directory, usually
`~/.local-operator`. Use one export at a time and copy all its shards; the
importer does not read manifests or infer whether a numbered shard is missing.

Use the same flow above with `source="chatgpt"`, `all=true` and
`include_memory=false`: preview once, then start one approved bulk job with
that preview handle. Only the previewed conversation IDs are eligible. Chats
with the same title stay separate; duplicate IDs keep the newest exported
version (ties keep the first in filename/file order). Re-importing an unchanged
conversation is a no-op even if another chat in the JSON changed. Changes to an
imported conversation's snapshot create a separate native target.

The import keeps the exported active branch's user text and visible assistant
text, including visible final and commentary messages, text alongside
unsupported content, and supplied Markdown for some interactive replies.
Private channels are not replayed, but still preserve the active path. The
import reports skipped branches, malformed graphs, and unsupported content
rather than guessing the conversation path. It does not restore attachments,
citation widgets, summaries, reasoning panels, tools, account data, or memory,
and never opens archives, `chat.html`, asset paths, or URLs.

Shards are scanned as UTF-8 JSON arrays, and only the selected records are
read back for mapping. Each file uses the shared source byte cap; each
conversation uses the shared record cap. A framed oversized record can be
skipped without discarding its siblings. A malformed shard is reported and
never supplies partial results or hides readable shards.

Format evidence: [OpenAI's export naming](https://help.openai.com/en/articles/9106926-transfer-exported-conversations-between-chatgpt-accounts),
chatgpt-exporter's pinned [synthetic graph](https://github.com/pionxzh/chatgpt-exporter/blob/8a79b8509a157a28fc7094cd3400de62ba5658ac/tests/process-conversation.test.ts)
and [shard parser](https://github.com/pionxzh/chatgpt-exporter/blob/8a79b8509a157a28fc7094cd3400de62ba5658ac/src/utils/importFiles.ts),
and [convoviz's pinned export format notes](https://github.com/mohamed-chs/convoviz/blob/6f94e83599912579eacf13607eebc2bc408667c2/docs/dev/export-format.md).

## OpenCode exports

Use an already exported **OpenCode v2.0.27** conversation: the `{info,messages}`
JSON written to stdout by `opencode session export <session-id>`. Stage one
session per ordinary `.json` file under `<config>/imports/inbox/opencode/`. Use a
plain filename beginning with an ASCII letter or digit; the JSON supplies the
session ID. The limit is 16 MiB per complete file, including base64. The importer
never starts OpenCode, reads its live database, finds project sessions, or
accepts older v1 message/parts exports or API envelopes.

Use `source="opencode", all=true` or select staged IDs with
`session_ids={"opencode": ["…"]}` in the same bulk flow above. Stage wanted child
exports and their parent chain separately, and pass `include_subagents=true` in
both preview and import. Forks are separate conversations. Identical copies
count once; resolve conflicting copies of an ID in the inbox before importing.
An unreadable or unusable file does not prevent valid siblings from importing.

Portable textual compactions retain the summary and recent text, with earlier
rows still on disk; private provider checkpoints, signatures and reasoning do
not replay. Historical shell, synthetic, skill and tool content stays in the
transcript; importing never runs a command or tool, activates a skill, applies
revert patches or installs instructions. The staged export contains no portable
curated memory. Verified embedded images and UTF-8 `text/plain` attachments are
restored from the JSON itself; unbacked references, invalid bytes and unsupported
media are reported, never fetched from a path or URL.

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
includes nested sessions, OpenCode requires staged child exports and their
parent chain, Claude reports its sidechain boundary, and Codex has no child
transcript files. `include_cleared_segments` is not a parameter of
this tool in the current slice; do not pass it.

## Cancel and failures

`op="cancel"` with a `job_id` stops a running import between write batches. A
cancelled target is left with a partial manifest; an unchanged source can
resume it. A changed ChatGPT snapshot starts a new target instead. Per-session
failures are reported in the result and do not abort the other sessions. If a source is oversized or unreadable, that row is
marked `unsupported` and its siblings remain importable.
