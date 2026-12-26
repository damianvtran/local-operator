# Style guide — Ukrainian (`uk`)

Read with `i18n/glossary.md`; everything here is uk-specific and binding for
translators and the auditor. Where this file and a habit disagree, this file
wins; where it and the glossary disagree, the glossary wins and the
contradiction comes back to that file. Ukrainian is a **separate language from
Russian**: this guide borrows only the shared Slavic plural *engineering*
(`one`/`few`/`many`/`other`) from `ru.md` — never its vocabulary, spelling or
grammar.

## Locale metadata

| Field | Value |
|---|---|
| code | `uk` (BCP-47 primary subtag, no region) |
| native name | `Українська` |
| English name | `Ukrainian` |
| `dir` | `"ltr"` — **left-to-right, NOT RTL** |
| `status` | `"supported"` |
| position in `SUPPORTED_LOCALES` | last: `en, fr, es, zh-CN, ru, vi, ur, hi, ar, ko, pt, uk` (appended after `pt`) |

- **Canonical tag is `uk`, with no region.** The backend `normalise_locale`
  strips region and encoding (`uk_UA.UTF-8`, `uk_UA`, `uk-UA` → `uk`), and the
  UI / mobile primary-subtag matcher maps `uk-UA` → `uk`. One catalogue serves
  every Ukrainian-speaking user. `Intl` resolves `uk` to `uk-Cyrl-UA`.
- Standard: the **2019 Ukrainian Orthography** (Український правопис 2019) —
  e.g. `проєкт` (not `проект`), `каталог`, `ґ` kept in native words.
  Always NFC (precomposed); never combining marks (no stress marks U+0301).

## Orthography & script purity

### Alphabet

`а б в г ґ д е є ж з и і ї й к л м н о п р с т у ф х ц ч ш щ ь ю я`
(33 letters, plus the apostrophe — see next section).

### Letters that must never appear (mechanically rejected)

Russian-only letters **`ы`, `э`, `ё`, `ъ`** (lowercase **and** uppercase
`Ы Э Ё Ъ`) are banned in every `uk` value. Their presence means Russian leaked
in; fix the word, not the letter. Ukrainian letters that Russian lacks —
**`і`, `ї`, `є`, `ґ`** — must be written wherever Ukrainian spelling needs
them; writing Russian `и` where Ukrainian requires `і` is an orthography error
even though both are Cyrillic.

### `и` vs `і` vs `ї` (the rule translators must internalise)

| Situation | Rule | Examples |
|---|---|---|
| native Ukrainian words | pronounced `[ɪ]` → `и`; pronounced `[i]` → `і` | `писати`, `мило`, `кінець`; `світ`, `ліс`, `хліб` |
| word-final `-ія` in feminine nouns | `-ія` (never Russian `-ия`) | `сесія`, `подія`, `функція`, `версія`, `дія` |
| loanwords after `д т з с ц ч ш ж р` before a consonant | `и` | `диск`, `система`, `тип`, `директорія`, `ризик`, `цикл`, `шифр`, `сигнал`, `тираж`, `дизайн`, `дистрибутив` |
| loanwords elsewhere (after `б в г к л м н п ф х`, and word-initially) | `і` | `інтерфейс`, `інструмент`, `ім’я`, `ліміт`, `міграція`, `біт`, `відео`, `офіс`, `літера`, `фільтр`, `кіт` |
| `ї` | only for iotated `[ji]`: after a vowel, at a word start, or after an apostrophe | `їх`, `її`, `проїзд`, `мої`, `країна`, `п’ять`, `з’їзд`, `під’їзд` |
| `є` | iotated `[je]`; also the verb `є` ("is/are") — never Russian `является` | `є`, `проєкт`, `заєць`, `своє` |

Quick self-check for Russian leakage: if a word has `и` where the Russian
sibling has `и` too but Ukrainian says `і` (`сессия`→`сесія`, `история`→`історія`,
`иногда`→`іноді`, `список`→`список` is the same in both), look it up. When in
doubt, use the Ukrainian dictionary form (ULIF / «Словник української мови»),
not a Russian dictionary with the letters swapped.

### Apostrophe — ABSOLUTE rule (FormatJS safety)

- The Ukrainian apostrophe is written **only as the typographic `’` (U+2019)
  in every catalogue value. The ASCII apostrophe (U+0027) is forbidden in every
  `uk` prose value.** Reason: FormatJS (UI, mobile) treats an ASCII apostrophe
  as ICU escape syntax — `об'єкт` can swallow `{placeholders}` and break
  message parsing — and `’` is the correct Ukrainian typography anyway.
- Also forbidden as an apostrophe: U+02BC `ʼ` (modifier letter — the `Intl`
  *formatter* may emit it for weekday names such as `пʼятниця`; that is
  formatter output, not catalogue text), U+2018 `‘`, U+00B4 `´`, and the
  backtick `` ` `` (that is a code-span delimiter, never an apostrophe).
- **Where it is required** (always `’`): after a labial/`р` consonant before
  `я ю є ї`, and after a prefix ending in a consonant before `я ю є ї`:
  `об’єкт`, `п’ять`, `дев’ять`, `м’який`, `комп’ютер`, `пам’ять`,
  `обов’язковий`, `з’єднання`, `з’явитися`, `під’їзд`, `ім’я`, `інтерв’ю`,
  `розв’язати`, `б’є`. Not after `д т з с ц ч ш ж` inside a
  word root before `я ю є ї` (`дядько`, `тьма`, `духовенство` — no apostrophe).
- **Only exception:** a backticked code span copied **byte-identical** from
  `en` — if the English code span contains an ASCII `'` (for example a shell
  quote around an argument), copy it verbatim; the English catalogue already
  parses under FormatJS with that span, so a byte-identical copy is safe.
  Never add a new ASCII `'` inside or outside a code span.

## Formality & tone

- **Address: «ви» (polite plural), always lowercase mid-sentence** — never
  capitalised «Ви»/«Ваш» (letter-writing register); never «ти»/«твій».
  Recorded decision: the modern Ukrainian software register (Apple, Google,
  Microsoft, GitHub uk) addresses the user with polite plural *ви*; «ти» is
  over-familiar for a professional tool and «Ви» reads as a formal letter.
  Possessives follow: «ваш», «ваша», «ваші» (lowercase) — and drop them where
  the article-less noun is clear (`Збережіть сесію`, not `Збережіть вашу сесію`).
- **The pronoun «ви» is normally omitted.** Ukrainian instructions carry the
  subject in the verb ending: `Перевірте підключення`, not `Ви повинні
  перевірити підключення`. Use impersonal «Якщо…», «Можна…», «Щоб…, виконайте…».
- **Tone:** plain, warm, direct — a competent colleague. Match the English
  register; do not upgrade or downgrade per string. No «!» unless the English
  has one; no «будь ласка» unless the English says "please"; no padding
  («успішно», «було здійснено», «шановний користувачу»). Sentence case, never
  Title Case.
- **Buttons, menu items, chips, command labels = infinitive** (the action
  verb in `-ти`/`-тися`), one or two words, answering "what will this do?":
  `Зберегти`, `Скасувати`, `Виконати`, `Зупинити`, `Повторити`,
  `Спробувати ще раз`, `Відкрити`, `Закрити`, `Видалити`, `Схвалити`,
  `Відхилити`, `Дозволити`, `Копіювати`, `Продовжити`, `Назад`, `Залишити`.
  Never mix infinitives with imperatives («Збережіть») on one toolbar/dialog.
- **Settings labels, section headers, tab names, column headers = nouns / noun
  phrases** (nominative): `Налаштування`, `Зовнішній вигляд`, `Дозволи`,
  `Схвалення`, `Використання та вартість`, `Робоча область`, `Пристрої`. Rule
  of thumb: **action ⇒ infinitive; place/thing/section ⇒ noun.** A toggle
  that *is* a feature gets the noun phrase (`Автоматичне схвалення`), not a verb.
  Concrete mapping: button `Схвалити` ↔ section `Схвалення`; button
  `Дозволити` ↔ section `Дозволи`; button `Виконати` ↔ status `Виконання…`.
- **Prose instructions (sentences) = polite imperative, «ви»-form, pronoun
  omitted:** `Збережіть зміни`, `Підключіть пристрій`, `Перевірте підключення`,
  «Виконайте `lop serve`, щоб запустити службу.» Contrast to remember:
  **label = infinitive, sentence = imperative** (`Спробувати ще раз` on the
  button; `Спробуйте ще раз пізніше.` in a sentence).
- **Statuses:** impersonal participle `-но/-то` or verbal noun:
  `Збережено`, `Скопійовано`, `Видалено`, `Збереження…`, `Завантаження…`,
  `Виконання…`, `Повторна спроба…`, lowercase fragments allowed (`очікує`,
  `виконується`, `у черзі`).
- **Never** Russian-calque passive chains or bureaucratese: not «було
  здійснено збереження», «є таким, що», «Ваш обліковий запис був
  заблокований»; write `Не вдалося зберегти зміни` / `Обліковий запис заблоковано`.
  Prefer `Не вдалося …` (impersonal, genderless) over `Не вдається …` and over
  `Помилка при …` (Russianism «ошибка при» → `Помилка під час …` / `Помилка …`).

### Gender neutrality around placeholders

`{name}`, `{device}`, `{model}` etc. hide grammatical gender. **Never write a
participle or adjective that must agree with a placeholder** (`{name}
збережений`, `{name} збережена`, `{name} видалений(а)`). Never use `(а)`, `-/ка`,
`@`, `x` neutral spellings. Use one of three canonical patterns:

1. **Noun-anchored colon label** — the noun carries the gender, the
   placeholder follows after `:`: `Сесія: {name}`, `Збережено: {name}`,
   `Помилка: {detail}`, `Пристрій: {device}`.
2. **Impersonal `-но/-то` with an explicit noun in the accusative** — the noun
   fixes the case; the impersonal predicate is genderless:
   `Сесію {name} збережено.` · `Файл {name} видалено.` ·
   `Пристрій {device} підключено.` · `Агента {name} зупинено.` (animate
   masculine takes the accusative `-а`: `агента`, not `агент`).
3. **`Не вдалося` / infinitive / verbal-noun frame** — fully genderless:
   `Не вдалося зберегти {name}.` · `Помилка збереження: {name}` ·
   `Очікування: {device}`.

Avoid first-person plural «ми» assistants («Ми не змогли…») — the English
source does not use them.

## Product-name policy

- Keep exactly as in glossary §1: `Local Operator`, `Radient Console` (full
  name, capital `R` and `C`, one ASCII space; never translated, inflected or
  replaced by «консоль Radient» — restructure the sentence: «у Radient Console»,
  «відкрийте Radient Console»), `lop`, `lo`, `omp`, tool names, `--flags`,
  config keys, paths, identifiers, URLs and official technology spellings
  (Python, Node, JSON, YAML, Git, GitHub, macOS, Windows, Linux, iOS, Android).
- **Surface/product names stay Latin and undeclined** (binding for every slice,
  so ten translators agree): `Local Operator`, `Radient Console`, `Radient
  Guard`, `Radient Pass`, `Voice Lock`, `Team Bridge`, `Agent Hub`,
  `Librarian`, `cmux`, `omp`. They
  are brand/product-surface names, not common nouns; restructure around them
  instead of inflecting them: «у Team Bridge», «через Agent Hub», «налаштування
  Voice Lock», «вхід через Radient Pass». A generic concept next to the name still translates («агент
  Librarian» is acceptable; «бібліотекар» alone is not the product).
  Capitalisation and internal spacing exactly as in `en`.
- No article exists in Ukrainian; a bare brand needs nothing: «Local Operator
  готовий», «Radient Guard заблокував виконання». Use no «компанія»,
  «додаток» filler.
- **Locale calls for glossary §2 nouns** (the 30 proposals live in
  `glossary-proposals-uk.json`; this section is the nuance behind them). Cited
  forms are nominative singular; inflect naturally (Ukrainian has seven cases —
  a row is violated by a different *term*, not by a case ending):

  - session → **сесія** (f.): `сесії` / `сесію` / `сесій`. Never Russian
    `сессия` and not `сеанс` (a different word: a screening/seance).
  - wake → **пробудження** (n.; plural nominative = singular form): «заплановані
    пробудження»; verb in sentences «прокинеться о 10:00». The tool name `wake`
    stays Latin; prose never says «вейк».
  - temporary chat → **тимчасовий чат** (m.). `чат` is settled; never `бесіда`,
    `розмова`, `переписка`. The relay says «тимчасова сесія» (own `session`
    row). `/temporary` stays.
  - keep (a temporary chat) → **залишити** (verb, button «Залишити цей чат»).
    **Never `зберегти`** (that is *save*). Judgment call, flagged for the
    auditor: `залишити` also means "leave"; the object noun (`цей чат`) and
    the sibling action `Видалити`/«видалиться через {minutes} хв» disambiguate.
    Do not use the bare verb on a surface that also offers "leave".
  - agent → **агент** (m., animate: gen/acc `агента`); subagent → **субагент**.
    `task(agent=…)` role names stay.
  - tool → **інструмент** (m.); tool names stay (`bash`, `read`, `edit`).
  - tool trace → **трасування інструментів** (n.; one term, short form
    `трасування` when the tool context is already visible). Not `слід`,
    `лог`, `журнал викликів`.
  - transcript → **транскрипт** (m.). Not `розшифровка` (that is speech-to-text
    decoding), not `стенограма`.
  - workspace → **робоча область** (f.; pl. `робочі області`). Not `робочий
    простір`, not `простір`. A session's cwd is **`робочий каталог`** (distinct
    — never `робоча область` for the cwd).
  - approvals → **схвалення** (n.; the same form in pl. nominative; gen. pl.
    `схвалень`); act `схвалити`, deny `відхилити`. **Decision:** `схвалення` is
    the literal "approval" and matches GitHub/Apple uk usage for approve/reject.
    **Do not** render it `дозволи` (those are *permissions*/grants — a separate
    concept, e.g. «дозвіл на запис») nor `підтвердження` (confirmations, `OK`
    dialogs). `Allow` (the macOS/OS-level or command "allow") → `Дозволити`;
    approvals as a feature/list → `Схвалення`. `/approvals` stays.
  - project → **проєкт** (2019 orthography; never `проект`); model → **модель**
    (model ids stay).
  - prompt → **промпт** (m.; `промпти`, `промпта`). Keep `запит` free for an
    HTTP/API request and `query`. A scheduled prompt = «запланований промпт».
  - compaction → **стиснення контексту** (n.); short `стиснення` where the
    context noun is already present. Act `стиснути`. Not `ущільнення`
    (physical density), not `компактизація`, not `стискання`.
  - schedule → **розклад** (m.); act `запланувати`; one scheduled item
    «запланований промпт». Tool/command names stay.
  - monitor → **моніторинг** (m.); verb «відстежувати» for the act. The stored
    monitor object is also «моніторинг» (pl. `моніторинги`). **Never `монітор`**
    — in Ukrainian that is a computer *display*. Tool name `monitor` stays.
  - relay → **ретранслятор** (m.; the relay server); act `ретранслювати`.
    `реле` is an electrical switch — rejected. Identifiers (`relay.*`) stay.
  - usage → **використання** (n.); cost → **вартість** (f.); never `ціна`
    (price) and never `кошти`.
  - telemetry → **телеметрія** (f.).
  - team → **команда** (f.). **Collision note:** `команда` is also "command"
    (`lop serve` is a *команда*). Disambiguate by form: a shell/slash command
    is always adjacent to a code span («команда `lop serve`»); a team is
    adjacent to people/members («учасники команди»). If one string contains
    both, rephrase the command side («виконайте `lop serve`» — no noun).
  - skill → **навичка** (f.; pl. `навички`, gen. pl. `навичок`). Not `скіл`,
    `скілл`, `вміння`, `компетенція`.
  - device → **пристрій** (m.; pl. `пристрої`). Never `девайс`, `прилад`.
  - credentials → **облікові дані** (pl. only; gen. `облікових даних`). **Not**
    `обліковий запис` (that is an *account*), not `ідентифікатори`, not
    `посвідчення`. The stored secret itself stays `секрет`. Count with the
    colon frame («Облікових даних: {count}»), never `# обліковий запис`.
  - job (backgrounded shell job) → **завдання** (n.). The English `task`
    tool name stays `task`; prose "task" also reads `завдання`, so a string that
    names both a `job` and a `task` disambiguates with the neighbouring noun:
    «фонове завдання» = job; `завдання` + role/agent name = task. **`задача`
    is banned for this sense** — in Ukrainian `задача` means a maths or
    logic *problem* (and is the Russian `задача` calque); never use it for
    task/job/todo. Todo list = «список завдань».
  - unit (systemd) → **юніт** (m.; `юніта`, `юніти`, `юнітів`); `systemd` /
    `loginctl` and unit names stay Latin.
  - service → **служба** (f.) — the OS-managed background service installed by
    `--install-service`. Matches the localized Windows/macOS/Linux «Служби».
    **Not `сервіс`** (colloquial web-service/repair-shop sense; two names for
    one concept is a drift). `lop serve` and `--install-service` stay Latin.
  - supervised → **під наглядом** (adverbial phrase, invariant): «процес під
    наглядом юніта {unit}». Per glossary §2 fn. 7 it names a process under a
    supervisor unit and nothing else; `моніторинг` is *not* reused for it, and
    `керований` (managed/controlled) is not used.
  - linger → **linger** (kept Latin — `loginctl`'s own setting name).

### Frequent non-glossary calls (uk)

| English | Ukrainian | Notes |
|---|---|---|
| app / application | **застосунок** | not `додаток` (also "appendix/attachment" — Russian `приложение` calque) |
| program (executable) | **програма** | |
| file / folder / directory | **файл** / **папка** / **каталог** | `тека` is not used; `каталог` for cwd/parents |
| settings | **налаштування** | not `настройки`, not `установки` |
| connection / connect | **підключення** / **підключити** | one term; `з’єднання` only for a network link state; `під’єднати` not used |
| error | **помилка** | not `ошибка`, not `збій` unless "failure" |
| message | **повідомлення** | |
| log / logs | **журнал** / **журнали** | `лог` not used in prose |
| user | **користувач** | |
| account | **обліковий запис** | |
| sign in / sign out | **Увійти** / **Вийти** | |
| default (adj./adv.) | **типовий** / **типово** | one form everywhere: `Типово: вимкнено`, «типове значення»; `за замовчуванням` is not used; **`по замовчуванню` is banned** (Russian calque) |
| link | **посилання** | |
| search | **пошук** (noun), **шукати** | |
| send | **надіслати** | not `відправити` |
| choose / select | **вибрати** | |
| goal | **мета** | `ціль` only for a physical/build *target* |
| memory | **пам’ять** | note `’` |
| runtime | **середовище виконання** | |
| copy | **копіювати** / `Скопійовано` | |

## Kept-English technical list

Extends the glossary's list; settled developer vocabulary that reads foreign
when translated, or machine tokens:

- **Latin, undeclined** (inflect *around* them; add case endings only to a
  Cyrillic noun beside them): `commit`, `push`, `pull`, `merge`, `rebase`,
  `fetch`, `branch`, `pull request`, `endpoint`, `extra`, `shell`, `cmux`,
  `webhook`, `proxy`, `handshake`, `bearer`, `stdout`/`stderr`, `lop`, `systemd`,
  `loginctl`. Per glossary wave-2 set: `endpoint`, `extra`, `merge`, `pull`,
  `push`, `commit`.
- **Acronyms Latin and uppercase, undeclined:** API, CLI, TUI, JSON, YAML, HTTP,
  HTTPS, URL, SSH, OAuth, GPU, CPU, USB, SSE, MCP, PID, UUID, OK.
  - `ID` stays `ID` in labels («ID сесії»); in running prose `ідентифікатор`
    is allowed only if the English spells "identifier" out. Never `айді`.
- **Cyrillic transliterations (established):** `промпт`, `токен`, `кеш` (single
  `е` — never `кэш`), `чат`, `агент`, `субагент`, `скрипт`, `плагін`, `сервер`,
  `проксі`, `інтерфейс`, `формат`, `контекст`, `провайдер`.
- Units: `с`, `хв`, `год`, `МБ`, `ГБ` etc. come from the formatter
  (`formatBytes`); in a hand-written fragment use `с`/`хв`/`год` with a regular
  space after the number: `{seconds} с`, `{minutes} хв`, `{hours} год`.
- **Voice/safety product names** (see Product-name policy) stay Latin.
- macOS/OS UI labels (System Settings, Privacy & Security, Screen & System Audio
  Recording, Keychain Access) are shown verbatim in whatever language the OS
  runs; macOS ships a Ukrainian UI, so do not invent a rendering — keep the
  English label quoted «…» and add the Ukrainian gloss only if the English has
  one and space allows.

## Digits

- **Latin digits `0-9` everywhere** (`Intl.NumberFormat('uk')` renders Latin
  digits — measured). No native-digit variants exist.
- Grouping **NBSP (U+00A0)**, decimal **comma `,`** — measured on Node:
  `1234567.5` → `1 234 567,5`; `1234` → `1 234` (grouping from four digits).
  **Never hand-formatted inside a message**: `#`, `{count, number}` and the
  formatter render numbers; never write `1 234` or `0,5` inside a branch.
- Percent renders `25%` (no space — measured `Intl` output for `uk`);
  `{percent}%` stays attached, never hand-spaced to `25 %`. Sizes render
  `12,5 МБ` via the formatter.
- Dates/times/relative time/lists come from the `Intl`-derived formatter layer:
  `25 груд. 2026 р., 13:04`, `25 грудня 2026 р.`, `3 хвилини тому`,
  list `a, b і c`. Messages contain no hand-written date patterns, no `AM/PM`
  (24-hour clock). Weekday and month names are lowercase in running text
  («у понеділок», «у грудні») unless sentence-initial.

## RTL

- **LTR — not RTL.** `uk` is `dir: "ltr"`. No bidi handling, no FSI/PDI, nothing
  mirrored. Do **not** insert bidi control characters (U+200E, U+200F,
  U+202A–U+202E, U+2066–U+2069, U+061C) into any string. The core TUI render
  layer, web, Electron and RN all lay out Ukrainian LTR natively.

## Width rules

- Ukrainian runs roughly **15–30 % longer than en** (case endings, polite
  imperatives, `-ння`/`-ість` nouns). Tools to shorten, in this order:
  1. drop the pronoun and possessive («Збережіть сесію», not «Ви можете
     зберегти вашу сесію»);
  2. a shorter verb («Відкрити» over «Переглянути», «Зберегти» over
     «Зберегти зміни»);
  3. a status participle over a clause («збережено» over «було збережено»);
  4. settled abbreviations: `хв`, `с`, `год`, `МБ` (no trailing dots); `напр.`
     is not settled — do not use. Never invent abbreviations; never truncate.
- **Budgets:** `maxCells`/`maxChars` from the English `en/<ns>.context.json`
  sidecar (never translated); pinned `PERSIST_HINT` 42/43 cells, tip pool 59,
  `/help` wrap ≈ 55. All Ukrainian letters (including `ґ ї є і`) measure **one
  terminal cell** (`rich.cells.cell_len`); no double-width and no combining
  characters in normal Ukrainian copy (never use U+0301 stress marks).
- When a field cannot fit, prefer a shorter synonym; if the correct rendering
  overruns by 1–3 cells and no shorter correct synonym exists, record a width
  exception in this section (key, measured cells vs `maxCells`, reason). None
  recorded yet.

## Punctuation & typography

- **Quotes: «…»** (guillemets, U+00AB/U+00BB) for prose; **nested „…“**
  (U+201E opening, U+201C closing) inside them: «команда „відхилити“».
  Straight `"` is not used in Ukrainian prose. Backticked code spans, flags,
  paths and literals stay **byte-identical** to `en` — never apply uk
  typography (no curly quotes, no `’`) inside `` `…` ``.
- **Dash:** the em dash `—` **with spaces on both sides** (`Сесія — це робочий
  контекст`) both as an aside and in the nominative-predicate (`X — це Y`)
  construction. Hyphen `-` (no spaces) for compounds and prefixes
  (`веб-застосунок`, `будь-який`, `що-небудь`, `по-українськи`); en dash `–` only
  in numeric ranges the English already has. Never a spaced hyphen as a dash
  (` - `).
- **Ellipsis:** the single character `…` (U+2026), **no space before it**
  (`Завантаження…`).
- **No space before `: ; ? !`** (unlike French): `Помилка: файл не знайдено`.
- **Apostrophe:** `’` U+2019 only (see Orthography). Repeated here because it is
  the single most breakable rule.
- **Spaces:** use ordinary space (U+0020) everywhere. Ukrainian editorial
  practice places a non-breaking space after one-letter prepositions and before
  `—`, but catalogue values are wrapped by the render layer and a stray NBSP
  next to `{placeholder}` breaks parity tools — **never insert NBSP (U+00A0)
  or NNBSP (U+202F) into catalogue values**; never double spaces.
- **Percent / numbers:** see Digits — no hand spacing, no hand grouping.
- **Lists:** serial comma is **not** used (`a, b і c`; the formatter's
  `ListFormat` gives exactly this); do not put a comma before `і`/`та`/`й`
  joining the last two items.
- **Sentence case**, never Title Case; **full stop** ends sentences, never labels
  or fragments (`Зберегти`, not `Зберегти.`).
- Capitalisation: days, months, languages, nationalities lowercase in running
  text («українською», «у вівторок»); proper nouns keep capitals.

### Euphony (`у/в`, `і/й`, `з/із/зі`, `та`)

Ukrainian alternates short words for pronounceability. Apply when **both**
neighbours are literal words you control; around `{placeholders}` follow the
placeholder rule below.

| Pair | Use | Examples |
|---|---|---|
| `у` / `в` | `в` after a **vowel** before a consonant; `у` after a **consonant** before a consonant; at sentence start before a consonant → `У`; `в` after a vowel before a vowel is fine, `у` after a consonant before a vowel is fine | «сесія в проєкті», «файл у папці», «Відкрити в {app}», «У налаштуваннях» |
| `і` / `й` | `і` between consonants; `й` between vowels or after a vowel before a consonant | «пристрої й агенти», «файли і папки», «агенти та пристрої» |
| `з` / `із` / `зі` | `з` before a vowel or a single consonant; `із` between consonants after a consonant; `зі` before a consonant cluster | «з {name}», «зі списку», «із сесії», «з проєкту» |
| `та` | conjunction `та` is euphony-neutral and may always replace `і/й` | «Використання та вартість» |

**Placeholder rule:** a placeholder's first sound is unknown. Before `{path}`,
`{name}`, `{app}` etc. use the form that fits an ASCII identifier/path (a
consonant or `/` start): after a vowel `в`, after a consonant `у`; `з` stays
`з`; prefer `та` over `і/й` when either neighbour is a placeholder. Never
restructure a sentence only for euphony.

## Plurals

- **CLDR/Intl categories for `uk`: `one`, `few`, `many`, `other`** — read from
  `new Intl.PluralRules('uk').resolvedOptions().pluralCategories` →
  `['one','few','many','other']`. **`zero` and `two` are NOT categories of
  `uk`; using them fails `scripts/i18n/check.py`.** Allowed: `one`, `few`,
  `many`, `other` and exact `=N` selectors; **`other` is required on every
  plural.**
- Measured `Intl.PluralRules('uk').select(n)` (Node 24):

  | n | cat | n | cat | n | cat |
  |---|---|---|---|---|---|
  | 0 | `many` | 11, 12, 14 | `many` | 111, 112 | `many` |
  | 1 | `one` | 21 | `one` | 101 | `one` |
  | 2, 3, 4 | `few` | 22, 23, 24 | `few` | 1000001 | `one` |
  | 5…20 | `many` | 25…30 | `many` | 1000000 | `many` |
  | 1.5, 0.5, 2.5 | `other` | | | | |

  Rule: `one` = integer ending in 1 but not 11; `few` = integer ending in 2–4
  but not 12–14; `many` = integer ending in 0, 5–9, or 11–14 (so `0` is
  `many`); `other` = any non-integer.
- **Noun forms per category (the paradigm that anchors every plural):**
  - `one` → **nominative singular** (`1 сесія`, `21 сесія`, `101 сесія`).
  - `few` → **nominative plural** (`2 сесії`, `23 сесії`).
  - `many` → **genitive plural** (`5 сесій`, `0 сесій`, `11 сесій`).
  - `other` (fractions) → **genitive singular** (`1,5 сесії`, `0,5 сесії`).
- **`#` rule: `#` appears in every arm** that renders the number (`# сесія`,
  `# сесії`, `# сесій`, `# сесії`). It renders the locale-formatted number;
  never pre-format. Never drop the count where the sentence needs it, and
  never a bare singular without `#` (even in `one`: it may be `21`).
- **Reference paradigm table** (verified forms; copy these, do not guess):

  | Noun (en) | `one` | `few` | `many` | `other` (1,5) |
  |---|---|---|---|---|
  | сесія (session) | # сесія | # сесії | # сесій | # сесії |
  | день (day) | # день | # дні | # днів | # дня |
  | тиждень (week) | # тиждень | # тижні | # тижнів | # тижня |
  | місяць (month) | # місяць | # місяці | # місяців | # місяця |
  | рік (year) | # рік | # роки | # років | # року |
  | година (hour) | # година | # години | # годин | # години |
  | хвилина (minute) | # хвилина | # хвилини | # хвилин | # хвилини |
  | секунда (second) | # секунда | # секунди | # секунд | # секунди |
  | файл (file) | # файл | # файли | # файлів | # файлу |
  | папка (folder) | # папка | # папки | # папок | # папки |
  | повідомлення (message) | # повідомлення | # повідомлення | # повідомлень | # повідомлення |
  | питання (question) | # питання | # питання | # питань | # питання |
  | завдання (job/task) | # завдання | # завдання | # завдань | # завдання |
  | схвалення (approval) | # схвалення | # схвалення | # схвалень | # схвалення |
  | агент (agent) | # агент | # агенти | # агентів | # агента |
  | субагент (subagent) | # субагент | # субагенти | # субагентів | # субагента |
  | інструмент (tool) | # інструмент | # інструменти | # інструментів | # інструмента |
  | пристрій (device) | # пристрій | # пристрої | # пристроїв | # пристрою |
  | проєкт (project) | # проєкт | # проєкти | # проєктів | # проєкту |
  | модель (model) | # модель | # моделі | # моделей | # моделі |
  | токен (token) | # токен | # токени | # токенів | # токена |
  | команда (team/command) | # команда | # команди | # команд | # команди |
  | навичка (skill) | # навичка | # навички | # навичок | # навички |
  | помилка (error) | # помилка | # помилки | # помилок | # помилки |
  | спроба (attempt) | # спроба | # спроби | # спроб | # спроби |
  | запис (entry) | # запис | # записи | # записів | # запису |
  | рядок (line) | # рядок | # рядки | # рядків | # рядка |

  The `other` arm is reached only by fractions; many keys can legitimately
  repeat the genitive singular there. Never put the `many`/genitive-plural
  form in `other`, never `один`/`два` words in an arm (`#` renders digits).
- **Accusative objects after verbs** (`Переміщено # …`, `Видалено # …`): the
  noun takes the **accusative**, which differs from the nominative only in
  feminine `-а/-я` nouns and in animate masculine nouns:

  | Noun | `one` | `few` | `many` | `other` |
  |---|---|---|---|---|
  | сесія (f.) | # сесію | # сесії | # сесій | # сесії |
  | папка (f.) | # папку | # папки | # папок | # папки |
  | файл (m., inanimate) | # файл | # файли | # файлів | # файлу |
  | агент (m., animate) | # агента | # агентів | # агентів | # агента |

  (Animate masculine: acc.pl = gen.pl in *every* count — `Видалено 2 агентів`.)
  When the case is awkward, prefer the colon frame: `Агентів: #`,
  `Файлів: {count}`.
- **Counted noun with an adjective:** agree per arm —
  `{count, plural, one {# активна сесія} few {# активні сесії} many {# активних сесій} other {# активної сесії}}`
  and masculine
  `{count, plural, one {# активний агент} few {# активні агенти} many {# активних агентів} other {# активного агента}}`.
  A verb after the count: `one {# сесія очікує} few {# сесії очікують} many {#
  сесій очікують} other {# сесії очікує}`.
- **Handling `0`:** `0` is `many`, so the default rendering is `0 сесій`,
  `0 файлів` — correct for counters, badges and tables. For empty-state
  sentences where English has an explicit `=0`/"No …" branch, add an exact
  `=0` arm — it wins over `many`: `=0 {Сесій поки немає}` / `=0 {Файлів немає}`.
  Mirror English: if English prints `0` as a digit, Ukrainian prints `0 сесій`.
- Examples (all valid):
  - `{count, plural, one {# сесія} few {# сесії} many {# сесій} other {# сесії}}`
  - `{count, plural, =0 {Файлів немає} one {# файл} few {# файли} many {# файлів} other {# файлу}}`
  - `{minutes, plural, one {Видалення через # хв} few {Видалення через # хв} many {Видалення через # хв} other {Видалення через # хв}}`
    (invariable abbreviation — identical arms are valid).
  - `{n, select, …}`: option keys (`other`, ids) are never translated.
- Never `(s)`-style hedges, never hand-rolled `count == 1`.

## Core placeholder-order rule (`local-operator` only)

- `scripts/i18n/check.py` compares `local_operator.i18n.runtime.message_arguments`
  tuples **positionally** — first-appearance order *and* kind. In core strings
  (`tui.*`, `cli.*`, `wire.*`, `relay.*` …) placeholders must appear in the
  **same first-appearance order as English** and keep their kind (`plural`
  stays `plural`; never turn `{count, number}` into a plural or vice versa;
  `select` option keys are never translated). Ukrainian's rich case system
  lets you keep English order while the sentence stays native: choose the
  preposition/case frame that governs the same placeholder order.
- **Worked example 1 (two plain arguments):**
  EN `{name} was moved to {path}` → **`{name}: переміщено до {path}`**
  (`name`, `path` — same order; the impersonal `переміщено` needs no gender
  agreement with `{name}`).
  EN `{source} synced with {target}` → **`{source} синхронізовано з {target}`**.
- **Worked example 2 (plural + argument):**
  EN `Moved {count, plural, one {# session} other {# sessions}} to {path}` →
  **`Переміщено {count, plural, one {# сесію} few {# сесії} many {# сесій} other {# сесії}} до {path}`**
  (`count` first, `path` second; accusative `сесію` in `one`).
  EN `{count, plural, one {# update} other {# updates}} — {time}` →
  **`{count, plural, one {# оновлення} few {# оновлення} many {# оновлень} other {# оновлення}} — {time}`**.
- If a natural Ukrainian word order would flip two placeholders, **do not flip
  them**: keep English order inside a neutral colon/dash frame
  (`{name}: {detail}`, `Джерело — {source}, призначення — {target}` only if
  English also names the source first) or pick a preposition that makes the
  same order read naturally (`до`, `з`, `від`, `для`, `через`).
- Placeholders cannot be declined: put a **preposition + invariant token**
  (`для {name}`, `до {path}`, `з {model}`) or a noun-anchor (`сесію {name}`),
  never a bare `{name}` in a slot that grammar demands in a particular case
  without a governing word; do not append case endings to `{name}`
  (`{name}у`, `{name}ом` — forbidden).
- **Desktop UI** (`local-operator-ui`) and **native mobile**
  (`local-operator-mobile`) enforce placeholder **name-set** parity only
  (mobile also forbids changing a placeholder's kind); the core order rule does
  *not* apply — reorder freely there when it is more idiomatic.
- Markup tags, backticks, `%s`, emojis/glyphs, ICU structure and `{name}`
  spelling are preserved byte-exactly; never add, drop or rename keys.

## TUI vs Web / Electron / RN stance

- **Core TUI / CLI:** LTR, full support, no degradation. Width is the only
  constraint — see Width rules; Rich measures every Cyrillic letter (including
  `ґ ї є і`) as one cell. Help text wraps at ≈ 55 cells. No bidi isolation.
- **Web / Electron / React Native:** identical strings, `dir="ltr"`, `lang="uk"`
  on the document so browsers apply Ukrainian hyphenation and font fallback.
  Allow ≈ 30 % more horizontal room for labels (tab bars, buttons, chips) —
  flag likely overflow in the ledger note rather than clipping copy.
- Surface split for `Radient Console`, commands, flags and paths: identical to
  English on every surface.

## Fonts / orthography

- Cyrillic script. Every system UI font on macOS, Windows, Linux and Android
  (San Francisco, Segoe UI, Noto Sans, Roboto) covers all 33 letters,
  including `ґ`, `є`, `і`, `ї`; terminal monospace stacks cover them as well.
  Nothing is bundled and no font-family name goes into copy. The mobile
  Figtree-only stack relies on per-glyph system fallback for Cyrillic (as ru/ar
  do); this guide makes no claim beyond that.
- Store NFC. Never `ы э ё ъ` (see Orthography). No manual hyphenation, no soft
  hyphen (U+00AD), no zero-width characters.

## English-identical values

Translate real words. Only pure placeholder/token strings and glossary §1 brands
may equal English: `Local Operator`, `Radient Console`, `iOS`, `Android`, `USD`,
model ids, command names, `{n}`-only strings. Words that happen to read
identically in loan form (`Online`, `Offline`, `OK`, `ID`, `API`) are still
*kept English by this guide* and must be listed in the identical-by-design
tables (`locale-parity.test.mjs`, mobile `catalogues.test.ts`) with a one-line
justification — "settled uk UI loanword". Prefer a native word where one is
natural: `Online` → `У мережі`, `Offline` → `Не в мережі`, `Login` → `Увійти`,
`Sign out` → `Вийти`, `Status` → `Стан`, `Settings` → `Налаштування`.

## Russian-interference ban table (Russicisms and false friends)

Ukrainian is not Russian with the letters swapped. Every row below is a word or
construction that leaks Russian into Ukrainian copy; the auditor flags the left
column. (The left column is shown here only as the thing to avoid — it never
appears in a catalogue value.)

| # | Do NOT write (Russian / calque) | Write (Ukrainian) |
|---|---|---|
| 1 | задача (task/job/problem) | **завдання** (`задача` = maths problem only) |
| 2 | среда (Wednesday) | **середа** |
| 3 | понедельник | **понеділок** |
| 4 | участие / принимать участие | **участь** / **брати участь** |
| 5 | согласие | **згода** |
| 6 | безопасность | **безпека** |
| 7 | благодаря / дякуючи | **завдяки** |
| 8 | поэтому | **тому** / **через це** |
| 9 | только | **лише** / **тільки** |
| 10 | кроме | **крім** |
| 11 | сейчас | **зараз** |
| 12 | здесь | **тут** |
| 13 | очень | **дуже** |
| 14 | хорошо | **добре** |
| 15 | конечно | **звісно** / **звичайно** |
| 16 | нужно | **потрібно** / **треба** |
| 17 | можно | **можна** |
| 18 | если | **якщо** |
| 19 | чтобы | **щоб** |
| 20 | когда | **коли** |
| 21 | потому что | **тому що** / **бо** |
| 22 | так как | **оскільки** |
| 23 | сделать | **зробити** / **створити** (per sense) |
| 24 | работать | **працювати** / **виконуватися** (per sense) |
| 25 | ошибка | **помилка** |
| 26 | настройки | **налаштування** |
| 27 | поиск | **пошук** |
| 28 | отправить / відправити | **надіслати** |
| 29 | удалить | **видалити** |
| 30 | сохранить | **зберегти** |
| 31 | открыть | **відкрити** |
| 32 | закрыть | **закрити** |
| 33 | подтвердить | **підтвердити** |
| 34 | нажать / нажати | **натиснути** |
| 35 | выбрать | **вибрати** / **обрати** |
| 36 | пользователь | **користувач** |
| 37 | приложение | **застосунок** |
| 38 | ссылка | **посилання** |
| 39 | учётная запись | **обліковий запис** |
| 40 | сообщение | **повідомлення** |
| 41 | вопрос | **питання** |
| 42 | ответ | **відповідь** |
| 43 | строка | **рядок** |
| 44 | значение | **значення** |
| 45 | следующий / слідуючий | **наступний** (or **далі** on a button) |
| 46 | возможно | **можливо** |
| 47 | является / являється | **є** |
| 48 | с помощью | **за допомогою** |
| 49 | по умолчанию / по замовчуванню | **типово** / **типовий** (`за замовчуванням` is not used; **`по замовчуванню` banned**) |
| 50 | в течение / на протязі | **протягом** |
| 51 | относиться / відноситися | **стосуватися** |
| 52 | в зависимости от / в залежності від | **залежно від** |
| 53 | самый важный (superlative via `самий`) | **найважливіший** (`най-` prefix; never `самий`) |
| 54 | верно / вірно (= correct) | **правильно** (`вірно` = faithfully) |
| 55 | приводить пример / приводити приклад | **наводити приклад** |
| 56 | принимать меры | **вживати заходів** |
| 57 | цель (goal) / ціль | **мета** (`ціль` = physical target only) |
| 58 | согласно + dative / згідно наказу | **згідно з** + instrumental: `згідно з правилом` |
| 59 | ошибка при … / помилка при … | **помилка під час …** / **помилка …** |
| 60 | вопрос стоит (is the matter) | **йдеться про** |
| 61 | на протяжении | **протягом** |
| 62 | всегда | **завжди** |
| 63 | никогда | **ніколи** |
| 64 | пока что (for now) | **поки що** |
| 65 | ещё | **ще** |

Also banned: Russian prepositional government (`по` + dative for cause or way:
«по причині» → `через`; «по замовчуванню»; «згідно наказу» → `згідно з наказом`),
the Russian superlative `самий`, the reflexive-passive calque «питання
вирішується» for an impersonal result (write `Питання вирішено`), and `и`
written for Ukrainian `і` in `-ія`/`-ії` endings (`сесии` → `сесії`).

## Concrete native example table

Binding exemplars; all apostrophes are `’` (U+2019), no NBSP.

| # | Context | English source | Ukrainian |
|---|---|---|---|
| 1 | button | Save | Зберегти |
| 2 | button | Cancel | Скасувати |
| 3 | button | Try again | Спробувати ще раз |
| 4 | button | Retry | Повторити |
| 5 | button | Approve / Deny | Схвалити / Відхилити |
| 6 | button | Allow / Always allow | Дозволити / Завжди дозволяти |
| 7 | button | Run / Stop | Виконати / Зупинити |
| 8 | button | Keep this chat | Залишити цей чат |
| 9 | button | Open in {app} | Відкрити в {app} |
| 10 | button | Sign in / Sign out | Увійти / Вийти |
| 11 | settings label | Appearance | Зовнішній вигляд |
| 12 | settings label | Usage and cost | Використання та вартість |
| 13 | settings label | Workspace | Робоча область |
| 14 | settings label | Auto-approve this session | Автоматичне схвалення для цієї сесії |
| 15 | help sentence | Run `lop serve` to start the service. | Виконайте `lop serve`, щоб запустити службу. |
| 16 | help sentence | You can change this later in Settings. | Це можна змінити пізніше в налаштуваннях. |
| 17 | empty state | No sessions yet | Сесій поки немає |
| 18 | empty state | No messages yet | Повідомлень поки немає |
| 19 | count badge | `{count, plural, one {# session} other {# sessions}}` | `{count, plural, one {# сесія} few {# сесії} many {# сесій} other {# сесії}}` (0 → `0 сесій`) |
| 20 | count (empty arm) | `{count, plural, =0 {No files} one {# file} other {# files}}` | `{count, plural, =0 {Файлів немає} one {# файл} few {# файли} many {# файлів} other {# файлу}}` |
| 21 | status | Saved · Saving… · Retrying | Збережено · Збереження… · Повторна спроба… |
| 22 | approval prompt | Allow this command to run? | Дозволити виконання цієї команди? |
| 23 | safety prompt | This will permanently delete {name}. | Це назавжди видалить {name}. |
| 24 | error | Could not reach the relay; check your connection. | Не вдалося підключитися до ретранслятора; перевірте підключення. |
| 25 | error | Something went wrong | Сталася помилка |
| 26 | error refusal | Cleanup blocked: {detail} Nothing was closed. | Очищення заблоковано: {detail} Нічого не закрито. |
| 27 | temporary note | Deletes in {minutes} min | Видалення через {minutes} хв |
| 28 | wake | Kept while a wake is set | Залишається, доки заплановано пробудження |
| 29 | moved (core order) | {name} was moved to {path} | {name}: переміщено до {path} |
| 30 | gender-safe | Session {name} saved | Сесію {name} збережено |
| 31 | waiting | Waiting for {device} ({seconds}s) | Очікування: {device} ({seconds} с) |
| 32 | tooltip | Copied | Скопійовано |
| 33 | tip (≤ 59 cells) | Press Esc to cancel | Натисніть Esc, щоб скасувати |
| 34 | tool card | Running `bash`… | Виконується `bash`… |
| 35 | apostrophe | Memory is full | Пам’ять заповнена |
| 36 | apostrophe | Object not found | Об’єкт не знайдено |
| 37 | apostrophe | The device is connected | Пристрій підключено |
| 38 | monitor | A monitor watches {target} | Моніторинг відстежує {target} |
| 39 | credentials | Stored credentials | Збережені облікові дані |
| 40 | supervised | Supervised by unit {unit} | Під наглядом юніта {unit} |

(Examples 19, 20 and 29 are format illustrations of the Plurals section and
the core order rule; real keys come from the catalogues.)

## `Aida` persona name transliteration (operator decision, 2026-12-25)
- Render the default persona name **`Aida`** in Ukrainian Cyrillic as **`Аїда`** (with `ї`, `U+0410 U+0457 U+0434 U+0430` — standard Ukrainian orthography for foreign `ai`, not Russian/English `Айда`).
- In literal strings inflect naturally (`Аїда`, `Аїди`, `Аїду`, `Аїдою`); in `{name}`-parameter templates, `{name}` always arrives in **nominative**, so place `{name}` in nominative subject/label position (never genitive/accusative verb-object position demanding `Аїди`/`Аїду` from an uninflected parameter).
- Slash commands and config/env tokens (`/aida`, `aida.name`, `aida.enabled`, `LOCAL_OPERATOR_NO_AIDA`, `lop`) stay Latin.
