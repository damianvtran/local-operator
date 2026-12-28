# Style guide — French (`fr`)

Read with `i18n/glossary.md`; everything here is fr-specific and binding for
translators and the auditor. Wave 1 locale. The guide supersedes the template
for `fr`; when this file and a habit disagree, this file wins.

## Formality & tone

- Address: **vous**, lowercase mid-sentence ("vous", not "Vous"). Recorded
  decision: a professional tool — "tu" would read over-familiar or juvenile,
  and the fr developer surfaces users already read (JetBrains, MDN fr, GitHub
  fr) address the user as vous. The terseness of the English lives in sentence
  *length*, not in pronouns.
- Imperative for actions: "Enregistrer", "Reprendre", "Ignorer". No
  "Veuillez…" (bureaucratic); "Merci de…" only where the English says
  "please".
- Terse: statuses are past participles ("Enregistré", "Repris") — never
  "Votre session a bien été enregistrée avec succès".
- Sentence case; compact fragments and statuses may stay lowercase ("en
  cours") per fr UI convention. Never Title Case.

## Product-name policy

- Keep exactly as in glossary §1: "Local Operator", `lop`, tool names,
  `--flags`, config keys, paths, identifiers. No article: "Local Operator",
  not "le Local Operator".
- Kept-English technical list (settled fr dev vocabulary that stays English):
  commit, push, pull, merge, rebase, fetch, tag · token, cache, endpoint,
  script, prompt · API, CLI, TUI, JSON, YAML, HTTP, URL, GPU · bug. Reason:
  translating them ("validation", "bogue") reads foreign to fr developers.
- Wave-1 recorded addition: runtime (kept English; mirrors the es guide).
- Wave-2 recorded addition (fr `wire.errors.files` backfill): bearer, as the
  HTTP authorization scheme named in a 401 (`Authorization: Bearer …`).
  "token d’accès" keeps "token" English by the list above; "bearer" is the
  scheme token beside it, and the shipped fr corpus uses no French rendering
  of it. Naming the scheme is what tells the caller what to send.
- Prefer French where settled: serveur, fichier, dossier, réseau, stockage,
  paramètres (settings), appareil (device), équipe, compétence (skill).

## Locale calls (fr)

- session → session (feminine: "une session")
- wake → réveil ("réveils programmés"); never the `wake` tool name in prose.
- tool trace → trace · transcript → transcription
- approvals → approbations; `/approvals` stays.
- schedule → planification (Windows fr precedent: "Planificateur de tâches");
  one scheduled item reads "prompt planifié".
- usage → utilisation · cost → coût
- job → tâche (a backgrounded shell job — recorded 2026-10-11).

## Plurals

- Categories: `one` (0 and 1 — "0 session"), `many` (exact multiples of 10⁶
  only — "1 000 000 de sessions"; 1 500 000 → `other`), `other`. `few` is
  not a French category — never use it.
- Example: `{count, plural, one {# session} many {# de sessions} other {# sessions}}`
- `#` renders the formatted number; never pre-format inside the branch.

## Numbers, dates, digits

- Never hand-written — the formatter renders "1 234,5" (espace fine insécable
  U+202F) and dates "10 oct. 2026"; 24-hour times.
- Digits: Latin (v1, all locales).

## Width rules

- fr runs roughly 15-25% longer than en. Tighten: prefer "Enregistrement
  auto" over "…automatique" when a budget is tight; shorter synonyms over
  truncation, always.
- Budgets: `maxCells` from the en sidecar; pinned: PERSIST_HINT 42/43 cells,
  tip pool 59, `/help` ≈ 55. French typographic spaces (U+202F) count one
  cell each — account for them.
- Recorded width exception: `relay.chrome`, five keys over their declared
  `maxCells`, all accepted because the French is the correct rendering and no
  shorter correct synonym exists: `list.search_close` 19/16 (an accessible
  name — announced, never laid out, so it cannot truncate; accessibility-only),
  `list.mark_all` 21/20, `row.unpin` 11/10, `row.saving` 15/12 and
  `session.loading` 30/28 cells with `rich.cells.cell_len`. The four visible
  overruns are 1–3 cells; shortening any of them (`Tout marquer lu`,
  `Sauvegarde…`, `Chargement…`) drops either the standard French form or the
  noun that names what is loading. Recorded rather than rewritten, per the
  shorter-synonym rule above.
- Recorded width exception: `cli.services_status` in this wave:
  `serve_linger_required` measures 102 and `unsupervised_unknown` 92 cells with
  `rich.cells.cell_len` against the 80/78 status budget. The durability clause
  and the scope name lengthen them; shortening either drops the logout-only
  qualification this copy exists to keep.
- Recorded width exception: `tui.transcript_fold.verify_live` (verify-bar delta,
  2026-12-27) reads `vérification…` at 13 cells with `rich.cells.cell_len`
  against the 12-cell `maxCells`. One cell over, accepted: `vérification…` is
  the standard French nominal status beside `démarrage…` and `connexion…`, and
  the only shorter form (`vérif…`) is an informal abbreviation. Recorded rather
  than rewritten, per the shorter-synonym rule above.

## Punctuation & typography

- Quotes: « … » (U+202F inside); apostrophe ’ (U+2019, not '); ellipsis …;
  em dash " — " with spaces.
- Espace fine insécable (U+202F) before : ; ! ? — required within prose;
  never inside code spans, flags or paths (those stay byte-identical).
