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

## Conversation names

Browse, search, preview and newly imported sessions prefer the source's sidebar
name. If no usable name is available, the importer falls back to a heading from a
visible turn or a source label. Names are redacted for display. Select by ID, not
by name: two conversations can share a title. Re-importing into an existing
session preserves a local rename.

- Claude Code prefers `custom-title`, then the matching Claude Desktop **Code**
  session name, then `ai-title`. This does not import Claude cloud chats.
- Codex uses the last usable `thread_name` for that ID in `session_index.jsonl`
  before the stored thread title.
- ChatGPT uses the export's `title`, not a live Desktop account. OpenCode uses
  `info.title`, Pi uses `session_info.name`, and omp uses its title records.
- Grok Bot and Antigravity can use optional local names as described below.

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

## Grok Bot desktop snapshots

Use `source="grokbot"` for the **captured desktop cache**, not Grok web, Grok
Build or a cloud export. List sessions first: there is one opaque ID per cached
account and Bot, including accounts that may no longer be signed in. No account
selector is read. For one Bot use `session_ids={"grokbot": ["…"]}`;
use `source="grokbot", all=true` only for all listed snapshots. Set
`include_memory=false` in both preview and import. There is no portable memory.

Discovery looks in `~/Library/Application Support/Grok Bot/sand-client-persistence/`
on macOS or `~/.config/Grok Bot/sand-client-persistence/` on Linux. To limit the
scope or use a nonstandard installation, create `<config>/imports/inbox/grokbot/`
and copy the wanted v1 transcript `.blob` files there **without renaming**.
That directory overrides native discovery even when empty. Use regular files,
not links, at most 16 MiB each. Transcript filenames are lowercase, unpadded
Base32 encodings of `sand.client.slice.account.<slot>.transcript.replicas.<bot-uuid>`
with a `.blob` suffix. Supported slots start with `grok%7Cuser_` or `google-oauth2%7Cuser_`.

For sidebar names you can also stage the exact same-account sibling blob for
`sand.client.slice.account.<slot>.roster.last-roster`. The importer looks only
beside a transcript in the selected native or staged directory, never in another
account or across directories. A roster alone never triggers source detection
or adds a session.

Do not copy credentials or the whole store. The importer does not read
`~/.grokbot`, authenticate, or follow links, paths or URLs in the snapshot.

The window may have evicted older messages. Preview and result details flag
observed gaps and unfinished text. Replay plus history-only counts cover the
captured entries; omitted details can overlap either count. Windows without any
replayable chat are listed as metadata only and create no target. Each imported
entry gets one inert provenance row in array order. Only settled, unambiguous user and
assistant text replays as chat. A Bot's `send-message` text is assistant output.
Bot handoffs, group ambiguity, drafts, controls, notices, events, streaming text
and unknown kinds remain history only. Only selected safe fields survive; no
attachment bytes, form answers, secret values, executable tools or instructions
are restored. No branches or replies are inferred. Invalid snapshots, including
duplicate IDs or sequence numbers, do not prevent importing readable siblings.
A cache flush changing only `persistedAt` does not duplicate the conversation.
Re-importing the same snapshot does nothing. A changed window creates a separate
target, not a continuation; preview again if the file changes during approval.

Format evidence: AIWG's [desktop v1 notes](https://github.com/jmagly/aiwg/blob/ee8d0fb68b36b224c76c8acfc5d24af59f6d7279/docs/providers/grokbot-sessions.md)
and [synthetic replicas](https://github.com/jmagly/aiwg/tree/ee8d0fb68b36b224c76c8acfc5d24af59f6d7279/test/fixtures/sessions/grokbot/native),
Codeburn's [entry shapes](https://github.com/getagentseal/codeburn/blob/27ae7ca4eba33619b5013d65ca7f42480f595019/tests/providers/grokbot.test.ts#L60-L73)
and [handoffs](https://github.com/getagentseal/codeburn/blob/27ae7ca4eba33619b5013d65ca7f42480f595019/tests/providers/grokbot.test.ts#L169-L209),
and Raycast's [chat projection](https://github.com/raycast/extensions/blob/49dc935c5bbdbf41ee981b5fafdf6edcfb763715/extensions/grok-bots/src/lib/roster.ts#L138-L181).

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
pairs without running those tools. A native request keeps its text, not the
surrounding metadata or settings change. Repeated progress updates, tool batches
with missing arguments or results, checkpoints and recognized system steps
(including `SYSTEM_MESSAGE` from `SYSTEM_SDK`) stay in redacted history only,
not replay or live instructions.

The sidebar name comes from `conversation_summaries.db` beside `brain/`,
matching the exact journal UUID in the same product. The importer makes a
private temporary copy of the database and any write-ahead log. It reads
`conversation_id`, `title` and available parent/depth metadata in the
[summary table](https://seanthegeek.net/doubleagent/research/antigravity.html#summaries-database),
never `preview`. The index cannot add sessions.
Without a usable title the importer tries a user request, then a visible reply.

A leading `/name` in a wrapped user request can select an existing Local Operator
team by name or alias, ignoring case. A native skill marker must agree if present;
its path is never opened. A new session binds to the local team's identity, so a
replacement team cannot inherit the conversation by reusing the name. Missing,
conflicting or unreadable team information leaves an ordinary conversation.
Re-importing into the same session preserves later team changes.

The adapter does not read arbitrary exports or stream formats, follow attachment
URIs, import unverified media payloads, or migrate Antigravity memory or settings.
A missing or unsupported journal is reported per conversation without hiding
supported siblings. A journal that changed during import can be retried from a
fresh preview.

## Importing linked subagents

Pass `include_subagents=true` in **both** preview and import to include linked
children recursively, or in `op="sessions"` to browse child transcripts. For
example, preview `session_ids={"claude": ["parent-id"]}` with the flag, check
the expanded count and warnings, then reuse that selection and flag with the
preview token. The job admits only IDs seen in the preview. It rechecks the
approved parent chain and embedded result identity before writing. A missing
or changed link cannot authorize its descendants. Preview again to retry or
include new children. Selecting a child does not select its ancestors;
overlapping selections count once. The default never expands a selection.
A child imports as a separate session with source ancestry in its manifest,
not a running agent or a set of instructions. Message counts are estimates.

- **Antigravity:** the default list hides verified children. The importer joins
  same-product journal IDs using native `.system_generated/subagents/<uuid>.json`
  descriptors and available summary-index parent IDs, not titles, task text or
  embedded paths. Missing journals are not recovered from summary text.
- **Claude Code:** reads verified `subagents/**/agent-<id>.jsonl` sidecars under
  the parent session directory, including nested SDK agents linked by
  `parentAgentId` within one unambiguous project tree. Conflicting parent
  claims and inline sidechains without a verified journal are skipped. No
  agent profile or instructions are restored.
- **Codex:** uses `session_meta.source.subagent.thread_spawn.parent_thread_id`
  in local rollouts. A fork alone is not a spawn. The child excludes inherited
  history when the [rollout boundary](https://github.com/openai/codex/blob/main/codex-rs/protocol/src/protocol.rs#L3722-L3727)
  is present. Previously visible standalone rollouts remain selectable.
- **Pi and omp:** a top-level `parentSession` alone is a fork, not a child.
  The importer joins nested transcripts only to discovered parent files. Pi
  also supports active-branch subagent tool results containing embedded
  `details.results[].messages`; summaries without messages are not transcripts.
- **OpenCode:** stage the exports and their parent chain as described above.
  ChatGPT and Grok Bot do not expose verified child transcripts here.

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
`include_cleared_segments` is not a parameter of
this tool in the current slice; do not pass it.

## Cancel and failures

`op="cancel"` with a `job_id` stops a running import between write batches. A
cancelled target is left with a partial manifest; an unchanged source can
resume it. A changed ChatGPT or Grok Bot snapshot starts a new target instead. Per-session
failures are reported in the result and do not abort the other sessions. If a source is oversized or unreadable, that row is
marked `unsupported` and its siblings remain importable.
