# es: PR #5714 move working-set copy, independent audit (pr5714-r1)

Auditor: i18n-auditor (lopdev) session 48866a2987c9, model anthropic/claude-opus-5-6 (no fallback), 2026-12-23. Translator: coder (lopdev) session e08e9100dd0c, same model.
Scope: the 20 keys PR #5714 adds to `cli.sessions_move_workset`, at 74afac8a2f. The other 117 keys are byte-identical to the certified catalogue (en d782f1de).

Found 0 BLOCKER, 1 MAJOR, 6 MINOR in 7 of 20 strings. All are fixed; 4 of the fixes change or clarify meaning, not only wording.

| Key | Severity | Kind | Why |
|---|---|---|---|
| `reason.left_by_choice` | MINOR | wording | Agrees with the sibling reasons, or replaces a calque. |
| `unsaved_counts` | MAJOR | meaning | "sin confirmar" is this namespace's word for an unconfirmed move, so uncommitted files read as unconfirmed ones; uses the shipped "sin commit". |
| `unclear_lead` | MINOR | meaning | "suyas" can read as "yours"; names the conversation. |
| `withheld_more` | MINOR | wording | The old wording was ungrammatical when the count is 1. |
| `unknown_transcript` | MINOR | meaning | "allí" after "mover la conversación" could point at the destination; names {source}. |
| `yes_unclear` | MINOR | meaning | Same "suyas" fix; opening matches the sibling --yes refusals. |
| `subagents_stay` | MINOR | wording | Says together with the conversation, or house spacing. |

- `reason.left_by_choice`
  - before: elegiste dejarla
  - after: elegiste dejarlo ahí
- `unsaved_counts`
  - before: archivos sin confirmar: {files}, commits que no están en ningún remoto: {commits}
  - after: archivos sin commit: {files}, commits que no están en ningún remoto: {commits}
- `unclear_lead`
  - before: Esta conversación ejecutó comandos en estas carpetas de {source}. Contienen trabajo sin guardar y lop no puede saber si son suyas. El movimiento espera a que decidas sobre cada una:
  - after: Esta conversación ejecutó comandos en estas carpetas de {source}. Contienen trabajo sin guardar y lop no puede saber si pertenecen a la conversación. El movimiento espera a que decidas sobre cada una:
- `withheld_more`
  - before: y {count} más retenidos por el mismo motivo; --json los muestra todos
  - after: otros archivos retenidos por el mismo motivo: {count}; --json los muestra todos
- `unknown_transcript`
  - before: No se pudo leer el historial de esta conversación en {source}, así que se desconocen sus archivos de trabajo y no se movió nada. Vuelve a ejecutar con --without-working-set para mover la conversación y dejar allí todos los archivos de trabajo.
  - after: No se pudo leer el historial de esta conversación en {source}, así que se desconocen sus archivos de trabajo y no se movió nada. Vuelve a ejecutar con --without-working-set para mover la conversación y dejar todos los archivos de trabajo en {source}.
- `yes_unclear`
  - before: --yes no confirmó: esta conversación ejecutó comandos en carpetas de {source} con trabajo sin guardar, y lop no puede saber si son suyas. No se movió nada. Decide sobre cada una con --take-folder o --leave-folder.
  - after: --yes no confirmó nada: esta conversación ejecutó comandos en carpetas de {source} con trabajo sin guardar, y lop no puede saber si pertenecen a la conversación. No se movió nada. Decide sobre cada una con --take-folder o --leave-folder.
- `subagents_stay`
  - before: Conversaciones de subagentes en {source}: {count}. Un movimiento las dejaría atrás, así que por ahora se rechaza. Moverlas juntas llegará en una actualización. Con --keep, la copia se hace sin ellas.
  - after: Conversaciones de subagentes en {source}: {count}. Un movimiento las dejaría atrás, así que por ahora se rechaza. Poder moverlas junto con la conversación llegará en una actualización. Con --keep, la copia se hace sin ellas.

Limits: the auditor wrote the corrected strings, so those have not had a second reader. No native-speaker review. Rendered as text through `workset_text.summary_lines`; no terminal frame was captured.

Target sha256: 4477de486f5fdb895537b7e71f91259bd065f2494133253cf5d8f4639f9cc10f
