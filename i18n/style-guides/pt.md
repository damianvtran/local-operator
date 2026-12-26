# Style guide — Portuguese (`pt`) — Brazilian Portuguese (pt-BR) reference

Read with `i18n/glossary.md`; everything here is pt-specific and binding for
translators and the auditor. `pt` is `status: supported`, `dir: "ltr"`. Where
this file and a habit disagree, this file wins; where it and the glossary
disagree, the glossary wins and the contradiction comes back to that file.

## Locale tag and variant

- **Canonical tag is `pt`, with no region.** The backend `normalise_locale`
  strips the region (`pt_BR`, `pt_BR.UTF-8`, `pt-BR` → `pt`), and the UI /
  mobile primary-subtag matcher maps `pt-BR` and `pt-PT` → `pt`. One catalogue
  therefore serves every Portuguese-speaking user.
- **The reference standard is Brazilian Portuguese.** Recorded reason: Brazil
  is the overwhelming majority of Portuguese-language software users, it is
  what the Node `Intl.PluralRules('pt')` rules implement (measured, see
  Plurals — `pt-PT` has a *different* `0` rule), and the ordinary developer
  vocabulary there (arquivo, tela, equipe) is the one the shipped corpus
  should use. Write for a reader in São Paulo; a reader in Lisbon still
  understands every string.
- **Portugal-only vocabulary and forms are forbidden:**

  | Never (pt-PT) | Use (pt-BR) |
  |---|---|
  | ecrã | tela |
  | rato | mouse |
  | ficheiro | arquivo |
  | equipa | equipe |
  | utilizador | usuário |
  | telemóvel | celular |
  | ligação (a network/URL connection) | conexão |
  | transferir / descarregar | baixar (download) · enviar (upload) |
  | guardar (save) | salvar |
  | monitorização, registo | monitoramento, registro / log |
  | a (gerund, "a carregar…") | gerund only: "carregando…" |
  | `tu` / `teu` / `-ste` forms (2nd-person singular) | `você` / `seu` (see Formality) |

  `pasta` (folder) is the same in both and stays `pasta`.
- Spelling follows the 1990 Orthographic Agreement as applied in Brazil: no
  trema (`frequente`, `consequência`), no accent on `ideia`, `para`, `voo`,
  hyphen rules per VOLP. Always NFC (precomposed `ã é ç`); never combining
  marks.

## Formality & tone

- Address: **você**, with third-person verb agreement ("você pode", "sua
  sessão", "seus arquivos"). Recorded decision: this is the standard pt-BR
  software register (Apple, Google, Microsoft, GitHub pt-BR all address the
  user as *você*). **Never `tu`** (`tu podes`, `teu`, `tua`) — it is regional in
  Brazil and reads as European Portuguese elsewhere. Never `o senhor` / `a
  senhora` (customer-service register). Mid-sentence, `você` is lowercase and
  frequently dropped altogether: "Você pode tentar novamente" → "Tente
  novamente" when the sentence is an instruction.
- Tone: plain, warm, direct — a competent colleague, not a bank. The brevity
  of the English lives in sentence *length*, not in pronouns. No "!" unless
  the English has one; no "por favor" unless the English says "please"; no
  padding ("com sucesso", "foi realizada").
- **Possessive agreement:** `seu/sua/seus/suas` agrees with the possessed
  noun, never with the user. `seu` can be ambiguous (his/hers/yours); when the
  English says "your session" and the context is the user's own, `sua sessão`
  is correct and normal. Where no possessive is needed, use the article
  ("a sessão", "os arquivos").
- **Buttons, menu items, command labels, column headers that are actions:
  infinitive**, never imperative and never noun phrases. Examples:
  `Salvar`, `Cancelar`, `Abrir`, `Executar`, `Parar`, `Fechar`, `Excluir`,
  `Aprovar`, `Negar`, `Tentar novamente`, `Copiar`, `Retomar`, `Manter`,
  `Enviar`, `Voltar`. Rule: the label answers "what will this button do?"
  with a verb in the infinitive, one or two words ("Tentar novamente", not
  "Tente novamente" and not "Nova tentativa").
- **Inline instructions / help sentences (prose)** use the imperative in the
  *você* form ("Tente novamente", "Abra as configurações", "Execute
  `lop serve`"). Note the contrast: **label = infinitive, sentence =
  imperative.** `Tentar novamente` on a button; "Tente novamente mais tarde."
  in a sentence. Do not mix both in one surface.
- **Statuses** are past participles or gerunds, lowercase fragments allowed:
  `Salvo`, `Retomado`, `salvando…`, `em execução`, `pendente`.
- **Sentence case**, never Title Case ("Configurações de aprovação", not
  "Configurações De Aprovação"). Months/days follow the formatter
  (lowercase in pt: `out.`, `segunda-feira`). Proper nouns keep capitals.
- **Gender-neutral phrasing around placeholders.** `{name}` may be a masculine
  or feminine noun, so avoid agreement that depends on it: prefer "Sessão
  `{name}` salva" over "`{name}` foi salvo(a)"; prefer "Aprovações
  pendentes: {count}" over "{count} pendente(s)". Never use `(a)`, `o(a)`,
  `@`, `x`, or `e` neutral-gender spellings.
- **Contractions with placeholders.** Portuguese fuses `de/em/por/a` +
  article (`do`, `da`, `no`, `na`, `pelo`, `ao`). A fusion needs the noun's
  gender, which a placeholder hides. Rule: with a placeholder, use the bare
  preposition without the article ("em {path}", "de {name}", "para {device}"),
  or restructure ("Sessão: {name}"). Fusing is fine around words you control
  ("na sessão", "do projeto").

## Product-name policy

- Keep exactly as in glossary §1: "Local Operator", "Radient Console" (full
  name, capital `R` and `C`, one ASCII space; never translated, inflected or
  replaced by "Console da Radient" — restructure the surrounding sentence
  instead, e.g. "no Radient Console"), `lop`, `lo`, `omp`, tool names,
  `--flags`, config keys, paths, identifiers, URLs, and official technology
  spellings (Python, Node, JSON, YAML, Git, GitHub, macOS, Windows, Linux, iOS,
  Android).
- No article is required before "Local Operator" when it is a bare product
  name ("Local Operator está pronto"); use a masculine article when a
  determiner is needed ("o Local Operator").
- **Locale calls for glossary §2 nouns (the 30 proposals live in
  `glossary-proposals-pt.json`; this section is the nuance behind them):**
  - session → **sessão** (f.): plural *sessões*.
  - wake → **despertar** (m., noun label: "despertares agendados"); verb in
    sentences "vai despertar às 10:00"; never the `wake` tool name in prose.
  - temporary chat → **chat temporário** (m.). `chat` is settled in
    pt-BR; do not use `bate-papo`. `/temporary` stays.
  - keep (a temporary chat) → **manter** ("Manter este chat"); never
    `salvar` (that is the save/persist action).
  - agent → **agente** (m./f. by context — "o agente"); subagent →
    **subagente**. `task(agent=…)` role names stay.
  - tool → **ferramenta** (f.); tool names stay (`bash`, `read`, `edit`).
  - tool trace → **trace** (m., kept as settled pt-BR dev vocabulary: "stack
    trace", OpenTelemetry "traces"); `rastro`/`rastreio` read as generic or
    European and are not used.
  - transcript → **transcrição** (f.).
  - workspace → **espaço de trabalho** (m.).
  - approvals → **aprovações** (f.); one approval *aprovação*; `/approvals`
    stays. Approve → `Aprovar`, deny → `Negar`. Do not mix with
    `confirmações`.
  - project → **projeto**; model → **modelo** (model ids stay).
  - prompt → **prompt** (m., kept — see list below).
  - compaction → **compactação** (f.).
  - schedule → **agendamento** (m.); the act "agendar"; one scheduled item
    "prompt agendado". Tool/command names stay.
  - monitor → **monitoramento** (the Brazilian form; `monitorização` is
    pt-PT); the stored object may read "monitor" (m.) where English says
    "a monitor"; tool name `monitor` stays.
  - relay → **retransmissor** (m., the relay *server/service*); the act is
    "retransmitir". Identifiers (`relay.*`) stay.
  - usage → **uso** (m.); cost → **custo** (m.; `coste` is pt-PT/es).
  - telemetry → **telemetria** (f.).
  - team → **equipe** (f.); never `equipa`.
  - skill → **habilidade** (f.).
  - device → **dispositivo** (m.); never `aparelho` as a second term.
  - credentials → **credenciais** (f. pl.); one `credencial`.
  - job (backgrounded shell job) → **tarefa** (f.). The English `task` tool
    name stays `task`; prose "task" also reads *tarefa*, so a string that
    names both a `job` and a `task` must disambiguate with the surrounding
    noun ("tarefa em segundo plano" for a job).
  - unit (systemd) → **unidade** (f.); `systemd`/`loginctl` and unit names
    stay Latin.
  - service → **serviço** (m.); `lop serve` and `--install-service` stay.
  - supervised → **supervisionado** (adj.; agrees: *supervisionada*). Same
    note as glossary §2 fn. 7: it names a process under a supervisor unit and
    nothing else; `monitoramento` is *not* reused for it.
  - linger → **linger** (kept — `loginctl`'s own setting name).

## Kept-English technical list

Extend the glossary's list; these are settled pt-BR developer vocabulary and
translating them reads foreign to Brazilian developers:

- commit, push, pull, merge, rebase, fetch, tag, branch, pull request · token,
  cache, endpoint, script, prompt, runtime, harness, hook(s), handshake,
  backoff, bearer, deploy, build, log (noun, "logs"), webhook, proxy, plugin,
  template, thread, timeout, streaming, input/output (only in code context).
- Acronyms stay uppercase and undeclined: API, CLI, TUI, JSON, YAML, HTTP,
  HTTPS, URL, SSH, OAuth, GPU, CPU, USB.
- Inflect around them: "faça pull do agente", "dois commits", "tokens" (add
  `s` for plural in prose; not inside code).
- Prefer Portuguese where settled: servidor, arquivo, pasta, rede,
  armazenamento, configurações (settings), dispositivo, equipe, habilidade,
  senha, conta, janela, atalho, mensagem, aplicativo (BR — never
  `aplicação`), baixar (download), enviar (upload), conexão.
- **`pasta` is a folder the user browses; `diretório de trabalho` is a
  session's cwd.** Same split as the es guide (`carpeta` vs `directorio de
  trabajo`): never write `pasta de trabalho` for a session's directory.
- macOS UI labels (System Settings, Privacy & Security, Screen & System Audio
  Recording, Allow, Always Allow, Keychain Access) are shown to the user
  verbatim in whichever language the OS runs; macOS ships a pt-BR UI, so the
  translator must not invent a rendering — keep the English label quoted
  and add the pt-BR gloss in parentheses only if the English string has no
  gloss and space allows.

## Digits

- **Latin digits `0-9`** (measured: Node 24 `Intl.NumberFormat('pt')` renders
  Latin digits). No native-digit variants exist for pt.
- Grouping **`.`** (period), decimal **`,`** (comma): `1.234.567,5`. Measured:
  `new Intl.NumberFormat('pt').format(1234567.5)` → `1.234.567,5`;
  `1234` → `1.234` (grouping applies from four digits, unlike `es`).
- **Never hand-formatted inside a message.** `#` / `{count, number}` renders
  through the formatter; never write `1.234` or `0,5` into a branch.
  Percent renders `50%` (no space); sizes `12,5 MB`; currency `US$ 1.234,50`;
  all from the formatter, not from the catalogue.
- Dates, times, relative time and lists come from the `Intl`-derived
  `formats.json` layer: date `10 de out. de 2026`, 24-hour time `15:04`,
  relative `há 3 minutos`, list `a, b e c`. Messages never contain hand-written
  date patterns, nor `AM/PM`.

## RTL

- **LTR — not RTL.** `pt` is `dir: "ltr"`. No bidi handling, no FSI/PDI,
  nothing mirrored. Do **not** insert bidi control characters (U+200E, U+200F,
  U+202A–U+202E, U+2066–U+2069, U+061C) into any string; the core TUI render
  layer, web, Electron and RN all lay out LTR text natively.

## Width rules

- pt runs roughly **20–30 % longer than en** (articles and prepositions:
  "of the", "in the" become `do`, `no`; verbs inflect). Prefer shorter native
  synonyms over truncation, in this order of tools:
  1. drop the article/possessive ("Salvar sessão", not "Salvar a sua sessão");
  2. a shorter verb ("Abrir" over "Visualizar", "Apagar" over "Remover permanentemente");
  3. a status participle over a clause ("salvo" over "foi salvo");
  4. a settled abbreviation ("config." is **not** settled — do not use; "min",
     "s", "h" for units are fine; `auto` only as the cell budget forces it,
     as in `Salvamento auto`).
- Budgets: `maxCells` from the English `en/<ns>.context.json` sidecar (never
  translated); pinned `PERSIST_HINT` 42/43 cells, tip pool 59 cells, `/help`
  wrap ≈ 55 cells. All pt characters (including `ã ç é ô`) are one terminal
  cell; there are no double-width or combining characters in normal pt copy.
- When a field cannot fit, shorten; if the correct rendering overruns by
  1–3 cells and no shorter correct synonym exists, record a width exception in
  this section (key, measured cells vs `maxCells`, reason), as the fr/es
  guides do. None recorded yet.

## Punctuation & typography

- Quotes: **“ … ”** (U+201C/U+201D) for prose, nested **‘ … ’**; used
  consistently. Guillemets « » are *not* used (pt-PT editorial). Code spans,
  flags, paths and backtick literals stay byte-identical — never apply pt
  typography inside them (no curly quotes inside `` `…` ``).
- **No space before `: ; ? !`** (unlike French): "Erro: arquivo não
  encontrado", "Continuar?". No inverted `¿ ¡` (that is Spanish).
- Em dash `—` with spaces on both sides (" — ") where English uses it for an
  aside; en dash only in numeric ranges the English already has. Ellipsis is the
  single character `…` (U+2026), never three dots, with **no space before it**
  ("carregando…"). Apostrophe: pt almost never needs one; where the English
  uses `’` in a technical token, keep it.
- Lists: serial comma is **not** used — "a, b e c" (the formatter's
  `ListFormat` gives exactly this). Only when assembling a list by hand
  (which is discouraged) mirror that: no comma before `e`.
- Decimal comma and thousands period only through the formatter (see Digits);
  `%` attaches to the number with no space; units follow the formatter.
- Non-breaking-space changes are not made inside technical strings (flags,
  paths); no manual NBSP elsewhere either.
- Capitalisation of days/months/languages: lowercase in running text
  ("em outubro", "em português") unless sentence-initial.

## Plurals

- **CLDR/Intl categories for `pt` are exactly `one`, `many`, `other`** — read
  from `new Intl.PluralRules('pt').resolvedOptions().pluralCategories`
  (`['one','many','other']`). **`zero`, `two` and `few` are NOT categories of
  `pt`; using them fails `scripts/i18n/check.py`.** Only `one`, `many`, `other`
  and exact `=N` selectors may appear, and `other` is required.
- Measured `Intl.PluralRules('pt').select(n)` (Node 24):

  | n | category | | n | category |
  |---|---|---|---|---|
  | 0 | `one` | | 2 | `other` |
  | 0.5 | `one` | | 5 | `other` |
  | 1 | `one` | | 1500000 | `other` |
  | 1.5 | `one` | | 1000000 | `many` |
  | | | | 2000000 | `many` |

  Rule: `one` is the integer part being 0 or 1 (so `0`, `0.5`, `1`, `1.5`);
  `many` is an exact multiple of 1 000 000 with no fraction; everything else
  is `other`. (Contrast: `pt-PT` puts `0` in `other` and `0.5`/`1.5` in
  `other`; the `pt` catalogue follows the Brazilian rule above.)
- **`many` is optional on ordinary plurals.** With the standard decimal
  formatting used by `#`, write `1.000.000 arquivos`, `2.000.000 arquivos`
  and `1.500.000 arquivos`, without inserting `de` before the counted noun.
  The construction with `de` belongs to a written-out nominal scale word,
  such as `um milhão de arquivos` or `dois milhões de arquivos`; CLDR's
  category name does not cause `#` to emit that wording. A message with only
  `one` and `other` is valid: `many` counts fall back to `other`. If an
  explicit arm is required, use `many {# arquivos}` (never `many {# de
  arquivos}`).
- **EXCEPTION — native mobile:** the three keys `mobile.sidebar.row.asks`,
  `mobile.sidebar.row.agents` and `mobile.sidebar.row.todos` require **every**
  category (`one`, `many`, `other`) because the app tests assert it. Use
  e.g. `{count, plural, one {# pergunta} many {# perguntas} other {# perguntas}}`.
  All other mobile / UI / core plurals follow the optional rule above.
- `#` renders the locale-formatted number; never pre-format. Never drop the
  count where the sentence needs it. On core `number` kind arguments,
  `{x, number}` also works. A `plural` argument stays `plural`.
- **Handling `0` idiomatically.** Because `0` falls in `one`, the default
  CLDR rendering is `0 arquivo` — the *standard and correct* Brazilian reading
  ("0 arquivo" is what pt-BR UIs print for a counter). Two renderings, and when
  to use each:
  - **Counters, badges, tables, statuses (a number is expected):** keep the
    plain CLDR `one` rendering — no `=0` arm.
    `{count, plural, one {# arquivo} other {# arquivos}}` → `0 arquivo`,
    `1 arquivo`, `2 arquivos`. Predictable, scannable, matches Intl.
  - **Empty-state sentences and prose where the count is *absence*** (the
    English has an explicit `=0`/"No …" branch, or the sentence reads
    unnaturally with the digit): add an exact `=0` arm — it wins over `one`.
    `{count, plural, =0 {Nenhum arquivo} one {# arquivo} other {# arquivos}}`
    → `Nenhum arquivo`, `1 arquivo`, `2 arquivos`. Agree gender: `Nenhum
    arquivo` / `Nenhuma sessão` / `Nenhum dispositivo` / `Nenhuma
    aprovação`. Mirror the English: if English renders `0` with a digit
    ("0 sessions"), pt renders `0 sessão`; only add `=0` where English has the
    absence wording.
- Examples (all valid):
  - `{count, plural, one {# sessão} other {# sessões}}`
  - `{count, plural, =0 {Nenhuma sessão} one {# sessão} other {# sessões}}`
  - `{count, plural, one {# token} many {# tokens} other {# tokens}}`
  - `{minutes, plural, one {Exclusão em # min} other {Exclusão em # min}}`
    (invariable abbreviation — both arms identical is valid).
- Invariable and adjective agreement: `{count, plural, one {# pendente} other
  {# pendentes}}`; ordinal-free; never `(s)` ("arquivo(s)").

## Core placeholder-order rule (`local-operator` only)

- `scripts/i18n/check.py` compares `local_operator.i18n.runtime.message_arguments`
  tuples **positionally** — first-appearance order *and* kind. In core strings
  (`tui.*`, `cli.*`, `wire.*`, `relay.*` …) placeholders must appear in the
  **same first-appearance order as English** and keep their kind (`plural`
  stays `plural`; never turn a `{count, number}` into a plural or vice versa).
  Restructure with prepositions and punctuation so the native order matches:
  EN `Moved {count, plural, one {# session} other {# sessions}} to {path}`
  → `{count, plural, one {# sessão movida} other {# sessões movidas}} para {path}`
  (count first, path second — the same order as English). In practice:
  - EN `{name} was moved to {path}` → `{name}: transferência para {path} concluída`
    (`concluída` agrees with the explicit noun `transferência`, not with `{name}`);
  - EN `Waiting for {device} ({seconds}s)` → `Aguardando {device} ({seconds}s)`;
  - when natural pt order would flip two placeholders, do not flip them:
    keep English order with a neutral frame ("{name} → {path}", "{name}:
    {detail}") or use a preposition that lets the same order read naturally
    ("Origem {name}, destino {path}" only if English also names the source first).
- **Desktop UI** (`local-operator-ui`) and **native mobile**
  (`local-operator-mobile`) enforce placeholder **name-set** parity only (mobile
  also forbids changing a placeholder's kind; the core order rule does *not*
  apply) — reorder freely there when it is more idiomatic.
- Markup tags, backticks, `%s`, emojis/glyphs, ICU structure and `{name}`
  spelling are preserved byte-exactly; never add, drop or rename keys.

## TUI vs Web / Electron / RN stance

- **Core TUI / CLI:** LTR, full support, no degradation. Width is the only
  constraint — see Width rules; Rich measures every pt character as one cell.
  Help text wraps at ≈ 55 cells.
- **Web / Electron / React Native:** identical strings; layout needs no
  direction handling. Allow ≈ 30 % more horizontal room for labels (tab bars,
  buttons, chips) — flag likely overflow in the ledger note rather than
  clipping copy. Mobile uses a Latin-script font (Figtree) that covers every
  pt glyph — no fallback font is needed.
- Surface split for `Radient Console`, commands, flags and paths: identical to
  English on every surface.

## Fonts / orthography

- Latin script with diacritics `á à â ã ç é ê í ó ô õ ú ü`. Every system and
  terminal font in common use covers them; nothing is bundled. Store NFC.
- `ü` is not used in post-1990 BR spelling (`frequente`, `cinquenta`);
  accept it only inside quoted names.
- Never use `ª`/`º` as abbreviations for "number" in new copy (`Nº` is
  allowed for ordinal rows only if English has `No.`).

## English-identical values

Translate real words. Only pure placeholder/token strings and glossary §1
brands may equal English: `Local Operator`, `Radient Console`, `iOS`,
`Android`, `USD`, model ids, command names, `{n}`-only strings. Words that
*happen* to be identical in pt (`Status` → `Status`, `Offline`, `Online`,
`Chat`, `Login`, `Token`, `Prompt`, `Email`) are still *kept English by this
guide* and must be listed in the report/identical-by-design tables
(`locale-parity.test.mjs`, mobile `catalogues.test.ts`) with a one-line
justification — "settled pt-BR UI loanword". Prefer a native word where one is
natural: `Status` fine, but "Offline" → "Offline" (settled), "Login" →
`Entrar` (button), "Sign out" → `Sair`.

## Concrete native example table

| # | Context | English source | Portuguese (pt-BR) |
|---|---|---|---|
| 1 | button | Save | Salvar |
| 2 | button | Cancel | Cancelar |
| 3 | button | Try again | Tentar novamente |
| 4 | button | Approve / Deny | Aprovar / Negar |
| 5 | button | Run | Executar |
| 6 | button | Stop | Parar |
| 7 | button | Keep this chat | Manter este chat |
| 8 | button | Open in {app} | Abrir em {app} |
| 9 | settings label | Auto-approve this session | Aprovar esta sessão automaticamente |
| 10 | settings label | Appearance | Aparência |
| 11 | settings label | Usage and cost | Uso e custo |
| 12 | settings label | Workspace | Espaço de trabalho |
| 13 | help sentence | Run `lop serve` to start the service. | Execute `lop serve` para iniciar o serviço. |
| 14 | help sentence | You can change this later in Settings. | Você pode alterar isso depois em Configurações. |
| 15 | empty state | No sessions yet | Nenhuma sessão ainda |
| 16 | empty state | No messages yet | Nenhuma mensagem ainda |
| 17 | count badge | `{count, plural, one {# session} other {# sessions}}` | `{count, plural, one {# sessão} other {# sessões}}` (0 → `0 sessão`) |
| 18 | count (empty-state arm) | `{count, plural, =0 {No files} one {# file} other {# files}}` | `{count, plural, =0 {Nenhum arquivo} one {# arquivo} other {# arquivos}}` |
| 19 | status | Saved · Saving… · Retrying | Salvo · Salvando… · Tentando novamente |
| 20 | approval prompt | Allow this command to run? | Permitir a execução deste comando? |
| 21 | approval prompt | Guardrail refusals and dangerous-delete review still apply. | As recusas de guardrail e a revisão de exclusões perigosas continuam valendo. |
| 22 | safety prompt | This will permanently delete {name}. | Isso excluirá {name} permanentemente. |
| 23 | error refusal | The bot does not delete branches. {detail} | O bot não exclui branches. {detail} |
| 24 | error refusal | Cleanup blocked: {detail} Nothing was closed. | Limpeza bloqueada: {detail} Nada foi fechado. |
| 25 | error | Could not reach the relay; check your connection. | Não foi possível acessar o retransmissor; verifique sua conexão. |
| 26 | temporary note | Deletes in {minutes} min | Exclusão em {minutes} min |
| 27 | wake | Kept while a wake is set | Mantido enquanto houver um despertar agendado |
| 28 | tooltip | Copied | Copiado |
| 29 | tip (≤ 59 cells) | Press Esc to cancel | Pressione Esc para cancelar |
| 30 | tool card | Running `bash`… | Executando `bash`… |

(Examples 17, 18 and 26 are format illustrations of the Plurals section and
the core order rule; real keys come from the catalogues.)

## `Aida` persona name spelling (native audit decision, 2026-12-25)
- Portuguese uses the Latin alphabet natively: keep the default persona name as **`Aida`** (unaccented — Infopédia convention for Aida; never `Aída`).
- User-customized `{name}` values pass through unchanged; `/aida` and `aida.*` config tokens stay Latin.
