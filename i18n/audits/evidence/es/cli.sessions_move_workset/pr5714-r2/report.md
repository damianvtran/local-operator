# es: PR #5714 move working-set copy, second independent audit (pr5714-r2)

Auditor: i18n-auditor (lopdev) session 6780035d1ba9, model anthropic/claude-opus-5-6 (no fallback), 2026-12-23. Translator: coder (lopdev) session e08e9100dd0c, same model. First auditor: session 48866a2987c9, same model.
Scope: 32 strings of `cli.sessions_move_workset` at 6849b019c0b2: every key PR #5714 adds or changes, and the first audit's 7 corrections (1 of them reworded by the translator since).

Found 0 BLOCKER, 0 MAJOR, 1 MINOR. All are fixed; 1 change or clarify meaning, the rest are wording, terms, register or typography.

| Key | Severity | Kind | Why |
|---|---|---|---|
| `yes_named` | MINOR | meaning | "it prints" attached to the wrong flag or to nothing; names --dry-run as the shipped yes_cwd_unknown does. |

- `yes_named`
  - before: --yes no confirmó nada: los comandos de esta conversación nombran carpetas de {source} que tienen trabajo sin guardar o que no se pudieron revisar, y un movimiento las deja allí. No se movió nada. Revísalas con --dry-run y vuelve a ejecutar con --confirm-working-set y el digest que muestra, o con --without-working-set.
  - after: --yes no confirmó nada: los comandos de esta conversación nombran carpetas de {source} que tienen trabajo sin guardar o que no se pudieron revisar, y un movimiento las deja allí. No se movió nada. Revísalas con --dry-run y vuelve a ejecutar con --confirm-working-set y el digest que muestra --dry-run, o con --without-working-set.

Limits: the auditor wrote the corrected strings, so those have not had a second reader. No native-speaker review. Rendered as text through `workset_text.summary_lines`; no terminal frame was captured.

Target sha256: 71030309e016f5fe4bf7dea219b2ba43e7fc3ef08ff57847c7defeeacd39bf0b
