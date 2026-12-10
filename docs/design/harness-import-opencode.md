# OpenCode conversation imports

Stage **one already-exported OpenCode v2.0.27 session per `.json` file** under
`<config>/imports/inbox/opencode/`. Use a plain filename beginning with an ASCII
letter or digit; the session ID comes from the JSON, not the filename. Preview
`opencode` in `harness_import`, then use the same selection with its preview
handle for the normal bulk approval. Export each wanted child separately, stage
its parent chain, and opt in with `include_subagents=true`. Forks are independent
conversations. Byte-identical copies deduplicate; conflicting copies of one ID
must be resolved in the inbox before that ID can be imported.

The input is exactly the `{info,messages}` stdout envelope of `session export`,
not an API response, v1 message/parts archive, database, or project inventory.
OpenCode's own listing is scoped to its selected project; this importer does
not launch OpenCode, enumerate its live projects, or export other sessions on
its behalf. The inbox is the only source root. The shared 16 MiB import-record
limit applies to each complete export, including base64 overhead.

A completed textual checkpoint resumes from the checkpoint's `summary` and
`recent` plus the subsequent messages; older rows remain available for audit.
The export provides usage for the summarizer request, not the source model's
context limits or an exact pre-cut token count. Provider-native checkpoints
remain inert provenance; no provider state, instruction updates, or permission
policies are installed. A staged v2 revert selects the remaining transcript
without applying any source file changes. Only validated embedded image bytes
are restored, including images embedded in tool output; references without
backed bytes and unsupported file types report omissions. Historical tool
records are paired as transcript messages and are never executed by import.

Contract reference: [OpenCode's pinned CLI specimen][specimen], its
`packages/schema/src/session-{transfer,message}.ts`, `prompt.ts`, `tool.ts`, and
`packages/core/src/session/{transfer,history,projector}.ts` at the same revision.

[specimen]: https://github.com/anomalyco/opencode/blob/1f4d07a4a519185955ae8ab2ea3607805509e386/packages/cli/test/import-export.test.ts
