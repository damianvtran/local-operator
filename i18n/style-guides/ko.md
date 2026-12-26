# Style guide — Korean (`ko`) — `한국어`

Read with `i18n/glossary.md`; everything here is `ko`-specific and binding for
translators and the auditor. Locale metadata: code `ko`, native name `한국어`,
English name `Korean`, `dir: "ltr"`, status `supported`. Korean is an LTR script
with precomposed Hangul syllables and grammatical SOV word order; it has **no
grammatical number agreement** on nouns and **no CLDR plural category other than
`other`**.

Cross-surface mechanical contract for `ko` (measured against
`scripts/i18n/check.py`, `local_operator/i18n/runtime.py`,
`tests/unit/i18n/locale_coverage.py`, and the wave slice verifiers for core, UI
`@formatjs/icu-messageformat-parser`, and mobile `generate.ts`):

- Never translate keys, never add or drop keys, never author a
  `ko/<ns>.context.json` sidecar (`context.json` sidecars exist **only** under
  `en/`; read `en/<ns>.context.json` for `maxCells` and `note`).
- Never insert manual bidi control characters or line/paragraph separators
  (`U+061C`, `U+200E`, `U+200F`, `U+202A`–`U+202E`, `U+2066`–`U+2069`, `U+2028`,
  `U+2029`) in any `ko` value — zero exceptions on all three repos.
- Preserve inline markup tags (`<b>`, `</b>`, `<strong>`, `<link>` and literal
  angle-bracket command arguments such as `<ask|auto>` or `<name>` — the verifiers'
  regex `</?[A-Za-z][^>]*>` matches those too): the **multiset** of tags in the
  translation must equal the English multiset (never drop, duplicate, or rename
  a tag; position may move only where the repo's argument rule allows). Also keep
  Rich markup tokens (`[bold]`, `[/]` etc.) byte-identical when present in `en`.
- Preserve `{placeholder}` names byte-exactly, `select` option keys (`yes`, `no`,
  `true`, `false`, … — translate **only** the branch body, never the selector
  key), `%s` tokens, emojis and structural glyphs (`↑↓`, `✓`, `…` progress
  ellipses, `·` separators, ` — ` asides), and layout-mandated leading/trailing
  spaces and `\n` newlines (always read the key's `.context.json` `note` first —
  several `tui.small.*` and `ui.projects.*` strings pin leading spaces or note
  why a leading space must stay).
- **Backticks do not escape ICU braces, and straight apostrophes are syntax in
  FormatJS.** Never introduce literal `{` or `}` characters beyond `en`'s own
  placeholders (a `{` inside `` `…` `` still starts an ICU argument and fails
  parsing). Never use a straight ASCII apostrophe `'` in Korean prose (FormatJS
  on UI treats `'` as escape syntax); use Korean curly quotes `“ ”` / `‘ ’`.
  Keep ASCII `"` and `'` only inside byte-identical backticked code/flags from
  `en` (for example `--authorised-by '<who, when>'`). Keep `#` strictly inside a
  `plural` branch body.

## Formality

- Address / person / number: polite **해요체** for every full sentence (implied
  second person, pronoun dropped). Never use `당신` in ordinary product copy
  (sounds translated or confrontational in Korean software) — omit the subject
  or use a topic/object phrase instead; use `여러분` never. Grammatical number is
  unmarked on Korean nouns: do **not** add the plural suffix `-들` to inanimate
  nouns or labels (`세션`, not `세션들`; `도구`, not `도구들`); avoid `-들` on
  agents/people too unless human plurality itself is the point.
- Exact register decision — **해요체 (`-아요` / `-어요` / `-해요`, copula `예요` /
  `이에요`) everywhere a predicate ending is used**, with polite directive
  `-하세요` / `-해 주세요` in instructions. Why: Local Operator's English voice is
  terse, direct, and developer-warm (`i18n/style-guides/en.md`). 합니다체
  (`-습니다`/`-입니다`) adds bureaucratic weight in compact TUI statuses and
  tempts translators to mix stiff `-습니다` banners with blunt fragments, while
  합쇼체/archaic forms are out of register. 해요체 is the standard register of
  modern Korean consumer and developer software ( Toss / Apple KR / ChatGPT KR
  class ). **Never mix registers within a key or a dialog**: do not mix `-습니다`
  with `-아요/-어요`, and **never use 반말 or blunt written declaratives**
  (`-해`, `-야`, `-지`, `-한다`, `-이다`, `-임`, `-음` as sentence endings) in
  product sentences. Nominal state labels ending in `-됨` / `-중` on bare status
  badges (`저장됨`, `실행 중`, `연결됨`) are noun phrases, not 반말 predicates,
  and are allowed only as standalone status tags — full sentences take 해요체.
- Honorific infix `-시-` is for **human users only**, and even then omit it when
  natural (`선택한 항목` over `선택하신 항목` unless needed). Never apply `-시-`
  to the product, system, model, or an agent (`에이전트가 완료하셨어요` is wrong →
  `에이전트가 완료했어요`); agents are non-human subjects in Korean honorific
  grammar even when they speak politely to the user. Aida speaking in first
  person may use polite 해요체 (`무엇을 도와드릴까요?` / `준비했어요`), never
  반말.
- Tone: plain-warm, terse, problem-first — match the English source's register;
  do not upgrade a fragment into a formal speech or downgrade a safety refusal
  into casual chatter. No marketing adjectives ("원활한", "강력한" padding), no
  `!` exclamation marks in status or product copy, and use `해 주세요` only where
  the English says "please" or a blocking error/dialog genuinely directs the
  user's next step (otherwise state the step plainly: `다시 시도하면 연결돼요` or
  label form). Do not add `성공적으로` for "successfully" — say what happened
  (`저장했어요`, matching `en.md` "no successfully").
- Full sentences vs fragments (one rule, applied by string shape):
  - Full sentences (help sentences, error bodies, multi-clause notices, dialogs):
    해요체 with sentence-final `.` (half-width period, no space before it, one
    ASCII space after it before the next sentence).
  - Buttons, menu items, tabs, chips, settings labels, headings, input hints, and
    bare status tags: **no predicate ending and no trailing `.`** (`저장`,
    `취소`, `설정`, `실행 중`, `임시`).
- **Button / menu label grammar (standardized convention):** concise verbal-noun
  root (`하다` stripped) or `-기` noun, applied uniformly:
  - `하다` verbs → bare verbal-noun root: `저장` (Save), `취소` (Cancel), `실행`
    (Run), `중지` (Stop), `삭제` (Delete), `승인` (Approve), `거부` (Deny),
    `유지` (Keep — never `저장`), `재개` (Resume), `설정` (Settings). **Retry is
    always `다시 시도`** (not `재시도` on buttons and never `다시 시도해 주세요`
    on a button). `Dismiss` in `tui.asks` dismiss flows: use `닫기` (consistent
    across `dismiss` buttons — see example table).
  - Non-`하다` native verbs → `-기` nominal form: `열기` (Open), `닫기` (Close),
    `보기` (View/List), `걸러내기` (Filter, prefer `필터` as a settings noun).
  - Menu/tab/settings nouns stay nouns: `일반`, `모델`, `도구`, `승인`, `언어`,
    `사용량`.
  - Never put `하다` (`저장하다`), `-세요` (`저장하세요`), `-해요` (`저장해요`), or
    `-기` on a `하다`-root (`저장하기`) on a standard action button. A dialog
    *heading* that asks a yes/no question is a sentence, so it uses polite
    해요체 question form with `?` (`사이트를 열까요?`), while its buttons are
    still root labels (`승인` / `거부`, `삭제` / `취소`).

## Product-name policy

- Keep English per `i18n/glossary.md` §1, byte-identical and untransliterated:
  `Local Operator`, `Radient Console` (capital `R` and `C`, one internal ASCII
  space `U+0020` — never insert Korean characters inside it, never abbreviate it
  to `Radient` in prose that names the console, and never inflect its spelling),
  `Radient Guard` / `Guard` (brand labels in `tui.guard` such as `Guard:` stay
  Latin), `iOS`, `Android`, `USD`, model names and model ids, `lop`, `lo`,
  `omp` / `oh-my-pi`, tool names (`bash`, `read`, `edit`, `wake`, `monitor`, …),
  slash commands (`/approvals`, `/temporary`, `/model`, `/settings`, `/login` —
  including literal arguments inside a command such as `/temporary off`, which
  stays `/temporary off` byte-identical), `--flags`, config keys, file paths,
  identifiers, URLs, namespaces/keys (`wire.errors.…`, `tui.…`), event types,
  `--json` keys, and technology names (`Python`, `Node`, `JSON`, `YAML`, `Git`,
  `GitHub`, `macOS`, `Windows`, `Linux`).
- Never put a 받침-dependent particle directly after a Latin brand or command
  either. Use an invariant particle directly attached (`Radient Console에서`,
  `Local Operator에`) or a space-separated Korean noun phrase
  (`Radient Console 연결`, `` `/temporary off` 명령을 실행해요 `` — the space
  separates the eojeols `` `/temporary off` `` and `명령을`, and `을` attaches
  directly to the fixed noun `명령`). Surrounding prose must be
  natural Korean — do not leave English scaffolding words around a brand.
- **Tool name vs prose concept** (glossary §1 collision rule): `` `wake` `` the
  tool invocation or a tool card name stays Latin; prose about waking or
  scheduled wakes translates (`깨우기`, `깨워요`). Same for `monitor` (tool name
  Latin vs `모니터링` activity), `schedule` (`예약` feature vs a schedule command),
  `relay` (`중계` concept vs `relay.*` namespace/`lop` subcommand tokens),
  `project` (`프로젝트` concept vs a project id/path kept verbatim).
- **macOS system UI labels** (`ko` differs from `ur` because macOS ships a full
  Korean UI): use macOS's standard Korean labels `시스템 설정` (System Settings)
  and `개인정보 보호 및 보안` (Privacy & Security), and `허용` (Allow) for the
  Korean button name — where the user may be on an older macOS or English OS
  locale and precision matters, add the verbatim English label in parentheses
  once (`개인정보 보호 및 보안(Privacy & Security)`). Local Operator's own
  settings are `설정`, not macOS `시스템 설정`.

### Per-locale glossary calls (`ko`, citation forms — inflect/compose naturally in prose)

These are the citation forms proposed in `glossary-proposals-ko.json`. Korean
citation forms do not take case endings on the glossary word itself when used as
labels; in sentences attach particles to them normally when their 받침 is known
(`세션을` — `세션` ends in `ㄴ`; `에이전트를` — `에이전트` ends in open syllable
`트`; `도구를` — `도구` ends in `구`).

| Glossary §2 term | `ko` citation form | Usage notes & counter default |
|---|---|---|
| `session` | `세션` | Standard software loanword (not `회화`/`대화` when naming a session). Counter `개`. |
| `wake` | `깨우기` | Noun label `깨우기`; verb forms in sentences use 해요체 (`깨워요`); scheduled wake `예약 깨우기`. Tool name `` `wake` `` stays Latin. Count badge `깨우기 #개` or noun-first `깨우기 예약` context permitting. |
| `temporary chat` | `임시 채팅` | **One term on every surface** for `temporary chat` (ChatGPT KR precedent; never alternate with `임시 대화`). The relay's *temporary session* uses `session` row → `임시 세션`. Standalone status tag `임시`. `/temporary` stays Latin. |
| `keep (a temporary chat)` | `유지` | The act of turning a temporary chat into a retained one — **never `저장`** (`저장` is reserved for Save). Button `유지` (or `임시 채팅 유지` where budget allows; relay `Keep session` → `세션 유지`); verb `유지해요` / `유지하려면`. |
| `agent` | `에이전트` | `task(agent=…)` role names and agent ids stay Latin. Counter **`명`** (`에이전트 #명` → `에이전트 3명`): Local Operator agents are named teammates/roles, so person/member counter `명` reads naturally and gives fixed-받침 particles. |
| `subagent` | `하위 에이전트` | One ASCII space between `하위` and `에이전트` (standard 띄어쓰기). Counter `명` (same as `agent`). |
| `tool` | `도구` | Tool names stay Latin. Counter `개`. |
| `tool trace` | `도구 기록` | Compact label for tool trace cards/rows (pairs with `대화 기록` for transcript); in explanatory prose `도구 실행 기록` is acceptable when `maxCells` allows, never mix random synonyms in one namespace — default `도구 기록`. |
| `transcript` | `대화 기록` | Conversation transcript. Do **not** use `트랜스크립트`/`전사` for conversation transcripts — those belong to speech-to-text transcription (`transcribe` / voice dictation = `전사` / `음성 전사`). `history` (retained archive of past sessions) is `기록` / `보관 기록` — see `wire.slash.clear` example. |
| `workspace` | `작업 공간` | One ASCII space (VS Code / Windows KR precedent). Counter `개`. |
| `approvals` | `승인` | Approval mode `승인 모드`; `/approvals` stays Latin. Keep `승인` (permission to run an action) distinct from `확인` (confirmation prompt). Singular/plural form invariant: `승인`. |
| `project` | `프로젝트` | Standard loanword. Counter `개`. |
| `model` | `모델` | Model ids (`openai/gpt-5`, `anthropic/claude-…`) stay Latin byte-identical. Counter `개`. |
| `prompt` | `프롬프트` | Settled Korean developer term (not `질문`/`명령문` which narrow the meaning). Counter `개`. |
| `compaction` | `컨텍스트 압축` | One ASCII space (matches JSON value). Context compaction process/noun; verb `압축해요`. In an ultra-tight button where the context label is already adjacent, `압축` is acceptable — otherwise `컨텍스트 압축`. Never confuse with file compression `압축` without context when ambiguous. |
| `schedule` | `예약` | Feature/setting label `예약`; a scheduled item `예약 항목` or `예약 작업`; verb `예약해요`. Tool/command names stay Latin. Counter `개`. |
| `monitor` | `모니터링` | **Activity vs stored object split** (mirrors the deliberate `hi` noun/activity split in glossary note 7): watching/monitoring activity → `모니터링`; a stored monitor object/entity → `모니터`. Tool name `` `monitor` `` stays Latin. Never reuse either for `supervised` (below). |
| `relay` | `중계` | Compact native term for the relay service/concept (`Mobile relay` → `모바일 중계`; `relay gateway` → `중계 게이트웨이`; a relay server host → `중계 서버`). Identifiers, `relay.*` namespaces, paths, and URLs stay Latin. Counter `개`. |
| `usage` | `사용량` | Resource/token/quota consumption (`Usage analytics` → `사용량 분석`). Not `사용` (the act of using) when English means usage volume. |
| `cost` | `비용` | Spend/cost amounts (`비용` not `요금`, which means tariff/pricing plan). |
| `telemetry` | `원격 측정` | Native technical rendering (avoid long `원격 측정 데이터` padding). Guard stats sharing prose uses plain wording (`통계`/`공유`) where English does. |
| `team` | `팀` | Team member `팀원` / `멤버` (pick `팀원` for member counts in prose consistently — member count badge `팀원 #명` or `{shown}명` in member-count context). Counter `명` for members. |
| `skill` | `스킬` | Agent skill = `스킬` (never `기술`, which means technology/engineering). Skill names/ids stay Latin. Counter `개`. |
| `device` | `기기` | Native standard software term (Apple/Microsoft KR precedent; `디바이스` unnecessary). `{device}` is a device name placeholder — apply Fixed-Coda Rule. Counter `개`. |
| `credentials` | `자격 증명` | One ASCII space (standard Korean security term). Invariant form — no `-들`. Literal command paths like `lop network mcp credentials` stay Latin. Counter `개` if counted as credential entries. |
| `job` | `작업` | Background job / task (`백그라운드 작업` when English stresses background). Standardized counter for jobs/tasks is **`개`** (`작업 #개` → `작업 3개`), not `건` (`건` is for claims/inquiries and is not the default). |
| `unit (systemd)` | `유닛` | `systemd`, `loginctl`, unit file names (`*.service`, `*.timer`) and unit identifiers stay Latin byte-identical. Counter `개`. |
| `service` | `서비스` | Daemon/service concept; `lop serve` and `--install-service` stay Latin. Counter `개`. |
| `supervised` | `관리 대상` | Process supervision (`supervised service` → `관리 대상 서비스`; status contrast `관리 대상` / `미관리` or prose `관리 대상이 아니에요`). **Deliberately NOT translated with `모니터링`** — glossary note 7 warns against conflating supervision with monitoring; in `ko` supervision is lifecycle management (`관리`) and monitoring is watching (`모니터링`), two distinct words. |
| `linger` | `linger` | **Keep English per glossary §2** (`loginctl`'s own setting name; the remedy beside it is the literal command `` `loginctl enable-linger` ``). Never transliterate to `린거` in product copy. A bare `linger` value is English-identical by glossary mandate — list and justify it in wave notes. |

## Kept-English technical list

Extend glossary §1 and §2's wave-2 kept set — never contradict them:

- **From glossary §2 wave-2 kept set (all locales):** `endpoint` (Latin, keep
  undeclined — attach an appositive Korean noun with space, `endpoint 주소` or
  invariant particle `endpoint에`), `extra` (pip extras, e.g. `` `.[all]` `` extra
  names stay literal), and `merge` / `pull` / `push` / `commit` for git/hub
  operations (keep Latin or backticked per English source — do not write `병합`/
  `가져오기` for git subcommand names; ordinary non-git prose verbs like "pull the
  latest version" still translate naturally by meaning). `linger` stays Latin
  (above).
- **Technical acronyms & protocols (half-width Latin, uppercase as official):**
  `API`, `CLI`, `TUI`, `SDK`, `MCP`, `JSON`, `YAML`, `TOML`, `HTTP`, `HTTPS`,
  `URL`, `URI`, `GPU`, `CPU`, `PID`, `SSH`, `TLS`, `OAuth`, `SSO`, `SQL`, `LLM`.
  Reason: Korean developers read and speak these in Latin/acronym form; Hangul
  transliterations (`에이피아이`, `제이슨`) obscure scan-ability in CLI/TUI copy.
- **Keycap / modifier names (pinned class decision — see `i18n/allowlist.toml`
  comment):** `enter`, `esc`, `tab`, `shift`, `shift+tab`, `cmd`, `ctrl`, `alt`,
  `win`, `super`, `Option`, `Command`, `Control`, and key chords like `ctrl+l`,
  `cmd+k`. Keep byte-identical lowercase/casing as in `en` — never write `엔터`,
  `에스크`, or `커맨드`. Physical Korean keyboards print these legends in Latin,
  and hint tests pin keycap tokens.
- **Tokens and LLM terms split:**
  - LLM/API **token** count unit → `토큰` (Korean loanword is native and compact:
    4 cells). Auth/bearer token → `토큰` or `인증 토큰` when disambiguation is
    needed (`access token` → `액세스 토큰`). Counted with `개` (`토큰 1,234개` —
    or `{count, number} 토큰` for a non-plural number phrase).
  - `prompt` → `프롬프트` (above); `context` (LLM context window) → `컨텍스트`
    (e.g. `컨텍스트 창` for context window); `hook` (software hook) → `훅`;
    `webhook` → `웹훅`; `cache` → `캐시`; `daemon` → `데몬`; `shell` → `셸`;
    `server` → `서버`; `client` → `클라이언트`. Use these spellings consistently
    in prose; preserve literal command names and identifiers byte-identically.

## Digits

- **Latin digits `0-9` everywhere in v1** (measured on Node v24.22.1: `Intl` for
  `ko` uses Latin digits, group separator `,` and decimal `.`).
- **Never hand-write numbers, dates, times, or relative times into catalogue
  strings** — never build `"2025년 …"` or `"오후 …"` patterns by hand in message
  copy. Date/time/relative formatting comes from the formatter layer
  (`local_operator/i18n/runtime.py` reading `local_operator/i18n/data/formats.json`
  in core, and `Intl` formatters on TS surfaces). Use ICU `{d, date}` /
  `{t, time}` (when present in `en` — keep exact kind!) or numeric placeholders
  only as `en` provides them.
- **Measured Node v24.22.1 `Intl` values for `ko`** (measured with
  `scripts/i18n/emit.mjs`'s exact options: `timeZone: "UTC"`, fixture
  `2025-07-09T04:05:09Z`, `Intl.RelativeTimeFormat('ko', {numeric: "always"})`):
  - Number `1234567.5` → `1,234,567.5` (group `,`, decimal `.`, 3-digit groups);
    percent `0.25` → `25%` (`{n}%`, no space before `%`).
  - Date `short` → `25. 7. 9.` (`{yy}. {m}. {d}.`); `medium` → `2025. 7. 9.`
    (`{yyyy}. {m}. {d}.` — periods followed by one ASCII space, final period at
    end); `long` → `2025년 7월 9일` (`{yyyy}년 {m}월 {d}일` — no trailing period
    on long dates).
  - Time `short` → `오전 4:05` and PM `오후 4:05` (`{ampm} {h}:{min}`; hour cycle
    `h12`; periods `오전` / `오후` followed by one ASCII space, `:` with no
    spaces around it); `medium` → `오전 4:05:09` (`{ampm} {h}:{min}:{ss}`).
  - Date+time `medium`+`short` → `2025. 7. 9. 오전 4:05` (joined by one ASCII
    space).
  - Relative (`numeric: "always"`) → `1일 전`, `3일 전` (`{n}일 전` shape: `일`
    glued to digits, one space before `전`; future: `1일 후`).
- **Table-generation note for the coordinator (not a translator task):** in this
  worktree `scripts/i18n/emit.mjs` `LOCALES` (line 41) and the committed
  `plural_rules.json` / `formats.json` still list the original 8 locales and do
  not yet include `ko` (or `ar`/`pt`). Adding `ko` to `emit.mjs` `LOCALES` and
  running `scripts/i18n/generate.py` emits the `ko` Python tables from the same
  `Intl` values measured above. Never hand-edit `plural_rules.json` or
  `formats.json`.

## RTL / bidi

- **`ko` is LTR — not RTL** (`dir: "ltr"`). No mirroring, no RTL isolation pass,
  and no degraded TUI stance: Korean renders natively left-to-right in terminals.
- **Never insert manual bidi control characters** into `ko` catalogue strings:
  `U+061C` (ALM), `U+200E` (LRM), `U+200F` (RLM), `U+202A`–`U+202E` (LRE/RLE/PDF/
  LRO/RLO), `U+2066`–`U+2069` (LRI/RLI/FSI/PDI) — nor `U+2028`/`U+2029` line or
  paragraph separators. This is stricter than "unnecessary": every `ko` verifier
  (`verify_slice.py:bidi_bad`, `verify_ui.mjs:hasBidi`) rejects any of them for
  `ko` with **no `ko` exemptions** (the mobile scheme-isolate exemption is only
  for `locale == "ar"` on four keys), and core
  `local_operator/i18n/display.py:isolated_status_text` raises `ValueError` on
  bidi controls before doing any locale check.
- **Render-layer behavior (measured from `display.py`):**
  `isolated_status_text` wraps lines in `RLI…PDI` and declared technical spans in
  `LRI…PDI` **only when `record.source_locale == "ur"`** (line 133). For `ko`
  (`source_locale == "ko"`) it returns `text` unchanged, and English fallback is
  byte-identical. Storage in logical LTR order is therefore already exact.
- Web/Electron/RN set `dir="ltr"` and `lang="ko"` at layout/HTML level (relay SPA
  and login HTML per design §3.3; desktop UI per §3.2); `src/i18n/bidi.ts` on UI
  leaves LTR output byte-identical. Keep storage in logical order everywhere.
- Commands, flags, paths, URLs, model ids, keycaps, and code spans stay
  byte-identical LTR — never transliterate, never insert spaces inside them,
  never wrap them in added quotation marks unless `en` or the sidecar `note`
  calls for quotes.

## Plurals

- **CLDR categories for `ko`: `other` ONLY.** Measured:
  `new Intl.PluralRules("ko").resolvedOptions().pluralCategories` → `['other']`
  on Node v24.22.1. Literal selectors `zero`, `one`, `two`, `few`, `many` are
  **REJECTED** by `scripts/i18n/check.py` (`_check_plural_categories`: "plural
  category … not in ['other']"), by `verify_slice.py`, and by `verify_ui.mjs`.
  Even ❌ `{count, plural, one {#개} other {#개}}` fails the checker — never copy
  `en`'s `one` arm into `ko`.
- **Whole-message `plural` with `other` arm is required for every `en` `plural`:**
  - Always include `other`; never leave a branch body empty; never drop the
    count where the sentence needs it. `#` renders the locale-formatted number —
    never pre-format numbers or replace `#` with `{count}` inside the branch.
  - **Never remove the `plural` wrapper because Korean nouns do not inflect.**
    Writing `{count}개` or `{count, number}개` in place of `en`'s
    `{count, plural, one {…} other {…}}` changes kind `plural` → `simple`/`number`
    and **fails** `check.py` ("The reverse is NOT allowed"), `verify_slice.py`
    (core exact `(name, kind)` tuple equality), UI `plCount` parity, and mobile
    kind parity. Keep `{count, plural, other {…}}` — since `other` is the only
    category, its body always renders.
  - **Never reduce the number of `plural` expressions:** the slice verifier
    rejects `len(t_sels) < len(s_sels)`. If `en` has two plural counts
    (`{s, plural, …} · {m, plural, …}`), `ko` keeps two separate `plural`
    expressions with their own `#` (e.g. `{s, plural, other {세션 #개}} · {m, plural, other {메시지 #개}}`).
  - **Exact `=N` selectors are allowed by the runtime and checkers** (`=0` etc. —
    `plural_selectors` skips `=` selectors in category validation, and `other`
    must still be present). For `ko` prefer plain `{count, plural, other {세션 #개}}`
    because Korean does not inflect at zero; use `=0` only when `en` uses an
    `=N` arm whose copy genuinely differs (and keep argument order/kind intact).
- **Standard counters and spacing (ONE standard everywhere):**
  - **`개`** — default counter for general countable items: sessions, messages,
    files, tools, models, projects, items, scheduled wakes, AND jobs/tasks
    (`작업 #개`). Do not switch jobs/tasks to `건` in one namespace and `개` in
    another — `개` is the house default for `ko`.
  - **`명`** — for agents, subagents, people, team members (`에이전트 #명`,
    `하위 에이전트 #명`, `팀원 #명`, or `{shown}명` where `{shown}` is the count
    argument).
  - **Spacing inside a count phrase: `<명사> #<단위>` — noun first, then one ASCII
    space, then `#` immediately followed by the counter with NO space (`#개`,
    not `# 개` and not `세션#개`).** Example: `{count, plural, other {세션 #개}}`
    renders `세션 3개`; `{count, plural, other {에이전트 #명}}` renders
    `에이전트 3명`. This noun-first order is idiomatic Korean UI badge/status
    style, shorter than `#개의 세션` (no `의 ` overhead), and never separates
    digits from their counter. Do not switch to `#개의 세션` word order inside
    `other` — keep `<명사> #개` uniform. Exception (narrow): a pure count badge
    sitting directly under/beside an already-translated noun label may be just
    `#개` / `#명` when `maxCells` requires it and `en` omits the noun there too;
    if `en`'s branch contains the noun (`{# agents}`), keep the noun
    (`에이전트 #명`) by default.
  - **Particles after a `#개` / `#명` phrase are deterministic — chosen by the
    counter's 받침, never by the digits:**
    - `개` has **no 받침** (open syllable) → subject **`가`**, topic **`는`**,
      object **`를`**: `세션 #개가 열려요` → `세션 3개가`, `세션 #개를 저장했어요`
      → `세션 3개를` (attached directly to `개` — no space before particle!).
    - `명` has **받침 `ㅇ`** → subject **`이`**, topic **`은`**, object **`을`**:
      `에이전트 #명이 응답했어요` → `에이전트 2명이`, `에이전트 #명을 초대해요` →
      `에이전트 2명을`.
  - **Duration / numeric units after placeholders:** unit suffixes `분`, `초`,
    `일` (day duration) attach directly to digits with no space (`{minutes}분`,
    `{minutes}분 동안` — space before the separate word `동안`). Standalone Hangul
    unit nouns after a `number` placeholder take one space (`{count, number} 토큰`
    when `en` has `{count, number} tokens` outside a plural — but only keep
    non-plural `number` when `en` is non-plural `number`!).
  - **`number` and `select` arguments stay in their own kind** in `ko` on every
    surface: never rewrite `{x, number}` as `plural` (strict slice parity
    requires exact kind equality on core), and never convert `select` to prose
    without its selector.
  - **Nested placeholders inside `other` branches must survive.** `message_arguments`
    walks nested branch bodies, and deduplicates by first appearance. Example:
    `tui.app.skills.member_count` `en` is
    `{count, plural, one {{shown} member} other {{shown} members}}` →
    `message_arguments` is `(('count', 'plural'), ('shown', 'simple'))`. Correct
    `ko`: `{count, plural, other {{shown}명}}` — keeps both `count` (`plural`) and
    `shown` (`simple`) in exact order; renders `4명` when `shown=4`. Dropping
    `{shown}` to write `{count, plural, other {#명}}` **fails** argument parity.

## Core placeholder-order rule (and UI / mobile parity)

- **Core (`local-operator` only — `tui.*`, `cli.*`, `wire.*`, `relay.*`,
  `network.*`, `tunnel.*`, `browser.*`, `mobile.*` strings inside core
  `catalogues/`):** `scripts/i18n/check.py` compares
  `local_operator.i18n.runtime.message_arguments` tuples **POSITIONALLY** —
  identical **first-appearance order AND kind** (`want_args == got_args` in
  `verify_slice.py`). Kinds are `simple` (`{x}`), `number` (`{x, number}`), `date`
  (`{x, date}`), `time` (`{x, time}`), `plural` (`{x, plural, …}`), `select`
  (`{x, select, …}`). First appearance is depth-first through nested branch
  bodies, with the outer argument recorded before its branches and later repeats
  deduplicated (`seen.setdefault`).
- Korean is SOV (verb last) while English is SVO (verb early), so naive SOV
  reordering often swaps two placeholders and fails core CI. **Restructure with
  Korean modifiers, label-colon framing, preposed noun phrases, and postposed
  particles so the Korean reads natively while first-appearance order still
  matches `en`:**
  - `Saved {file} to {directory}` — naive SOV `{directory}에 {file}…` puts
    `directory` first and **FAILS** core parity.
    **Correct core `ko`:** `{file} 항목을 {directory}에 저장했어요.` — `{file}`
    first, `{directory}` second (same order), `항목을` carries the object
    particle, `에` is invariant, predicate `저장했어요` at the end — natural SOV
    Korean with **zero** particle guessing.
  - Another: `{name} could not wake up: {reason} — retry /aida or /login.`
    → `{name} 깨우기에 실패했어요: {reason} — /aida 또는 /login 명령으로 다시 시도해 주세요.`
    (`name` → `reason` order kept; `깨우기에` carries invariant `에`).
  - Never repeat an `en` placeholder fewer times in a way that drops its first
    appearance, and never introduce an `{arg}` that is not in `en` (invented
    placeholders fail keygen/`message_arguments` parity and render-time lookup).
- **Desktop UI (`local-operator-ui`) and native mobile (`local-operator-mobile`):**
  - **Placeholder NAME SET parity** is enforced (every `{name}` from `en` must
    appear in `ko` and vice versa — no missing names, no invented names).
    **Core's first-appearance order rule does NOT apply there**: natural Korean
    SOV reordering is welcome and expected (`{directory}에 {file} 항목을` —
    invariant `에` and fixed-coda `항목을` keep particles correct after moving).
  - Kind & plural structure:
    - Mobile (`generate.ts`): **kind parity enforced** — `plural` stays `plural`,
      `number` stays `number`, `simple` stays simple, `select` stays `select`.
    - UI (`verify_ui.mjs` + `@formatjs/icu-messageformat-parser`): argument name
      set parity, `plural` node count must equal `en`'s plural node count
      (`plCount` — never collapse two plurals into one or turn a plural into a
      bare `{n}`), every `plural` has `other`, literal selectors ⊆ `{other}` (or
      `=N`), FormatJS parse must succeed. Keeping kind unchanged on UI too is
      the house rule for `ko` so one mental model serves all three repos.
  - Inline HTML-like tags (`<b>…</b>`) on UI may be repositioned around Korean
    clauses for natural reading, but their **tag multiset must match `en`**
    exactly (balanced open/close counts preserved).

## Width rules

- **Budgets come from `en/<ns>.context.json` (`maxCells`) — never translate
  sidecars and never create `ko/*.context.json`.** The three pinned budgets are
  hard: `PERSIST_HINT` **42/43 cells**, tip pool **59 cells** (individual tip
  sidecars can declare tighter budgets — e.g. `tui.welcome.tip.*` declares
  `maxCells: 57` in this tree — **respect the smaller of declared `maxCells`
  and the pool cap**), and `/help` wrap **~55 cells**.
- **Cell measurement rule:**
  - **Hangul syllables measure 2 terminal cells each** in Rich/Textual
    (`rich.cells.cell_len` — verified: `저장` = 4 cells, `한국어` = 6 cells).
  - **Estimate formula:** `2 × (Hangul syllable count) + 1 × (ASCII char count,
    including ASCII spaces)` (half-width ASCII letters, digits, spaces, and
    punctuation = 1 cell each; `·` U+00B7 and `—` U+2014 also measure 1 cell in
    `cell_len`; bidi isolates cost 0 cells and are forbidden in `ko` anyway).
    Because Hangul packs meaning densely, Korean strings are compact in syllable
    count — count syllables × 2, not eojeol count.
  - **Measure the RENDERED string, never the raw ICU template, with
    `rich.cells.cell_len`.** `cell_len("{count, plural, other {{shown}명}}")` is
    meaningless because it counts literal `{count, plural, other …}` ASCII
    syntax as ~30 cells. Substitute realistic sample values first (e.g.
    `shown=4` → `{shown}명` renders `4명` = 3 cells; `count=12` → `작업 #개`
    renders `작업 12개` = 4 + 1 + 2 + 2 = 9 cells; test 1-, 2-, and 3-digit counts
    for badges). For plain strings with no placeholders, measure the literal
    string directly.
- **Compact labels for tabs, chips, buttons, and badges** — this is where Korean
  width is won or lost:
  - Use the short root forms: `취소` (4 cells) in a 12-cell or 8-cell `Cancel`
    slot (`relay.ask.dismiss.cancel` `maxCells: 12`, `tui.notifications.hint_cancel`
    `maxCells: 8`); `저장` (4 cells) not `저장하기` (8); `다시 시도` (9 cells)
    not `다시 시도해 주세요` (18); `임시` (4 cells) for `tui.status.temporary`
    (`maxCells: 12`, not `임시 채팅` at 9 cells if the badge is just a status tag).
  - Key-hint bars keep keycaps Latin and shorten verbs: `enter 닫기 · esc 취소`
    is 21 cells against `maxCells: 40` (`tui.asks.dismiss.hint`). Never translate
    `enter`/`esc` into Hangul (`엔터` costs 4 cells and breaks keycap scanning).
- **Never trade correctness or safety for width:** do not drop negations (`안`,
  `않`, `없음` — `Nothing was approved` → `아무것도 승인되지 않았어요`), scope
  qualifiers (`on that machine` → `그 기기에서`), placeholder names, or glossary
  terms to fit `maxCells`. Prefer a shorter correct synonym (`유지` over
  `유지하기` on buttons, `닫기` over `닫아 주세요`, `승인` over `승인하기`).
  Never truncate mid-syllable or end with an ASCII `...` unless `en` uses `...`
  inside a code enumeration (prose/progress ellipsis stays `…`).
- If a budget genuinely cannot fit the shortest correct Korean rendering,
  record the exception in the ledger/wave `note` with the measured rendered
  `cell_len` (for sample values), the budget, why shortening loses meaning, and
  flag it in the wave report rather than silently overflowing or truncating.

## Punctuation & typography

- **Periods (`.`):** half-width ASCII `.` at the end of full 해요체 sentences
  (`저장했어요.`), with **one ASCII space** between two sentences inside one
  string (`…저장했어요. 다음을 확인해 주세요.`). **No trailing `.`** on buttons,
  menu items, settings labels, headings, tabs, chips, input placeholders, or bare
  status tags (`저장`, `연결 중`, `임시`). Never use Japanese `。` or full-width
  `．`.
- **Question marks (`?`):** half-width ASCII `?` attached directly to the last
  syllable with **no space before it** (`열까요?`, `{org} 조직과 Guard 통계를
  공유할까요?` — never French-style `공유할까요 ?` or full-width `？`).
- **Colons (`:`):** half-width ASCII `:` attached directly after a label with
  **no space before it**, one space after it when a value or clause follows on
  the same line (`경로: {path}`, `설정:`, `Guard: /guard에서 선택해요` — never
  `설정 : 값`). Do not add spaces inside aligned code-like templates unless
  matching `en`'s pinned layout columns (see TUI stance for aligned blocks).
- **Commas (`,`) and semicolons (`;`):** half-width ASCII with no space before and
  one ASCII space after in prose (`아니에요, 다시 시도해 주세요`); never full-width
  `，` / `；` and never Korean `、` (not used in modern Korean prose).
- **Parentheses `(` `)`:** half-width ASCII. Attach an explanatory opening
  parenthesis to the preceding word with no intervening space, and add no
  padding inside the parentheses: `대화 기록 지우기(기록은 그대로 유지)`,
  `메시지 #개(마지막 {time})`. After the closing parenthesis, apply normal
  word spacing: `세션(임시) 삭제` has a space before the independent word
  `삭제`. Keep `()` inside backticked code/flags byte-identical to `en`. Avoid
  받침-dependent particles after `)` when the final sound is unknown;
  restructure with a fixed Korean noun or an invariant particle.
- **Quotes:** Korean curly double quotes **`“ ”`** for quoting UI labels or
  phrases in prose (`“승인”`), with nested quotes in **`‘ ’`** — **no spaces
  inside the quotation marks** (`“저장”`, not `“ 저장 ”`) and no space between a
  closing quote and its attached particle if a known Korean word precedes
  (`“저장”을` — better: put a Korean noun after or restructure so no particle
  sits on an unknown quoted value). Straight ASCII `"` / `'` appear only inside
  byte-identical code/flag spans from `en`. Never use corner brackets `「」`
  (Japanese convention) or `《》`.
- **Dashes and ellipses:** keep `en`'s spaced em dash **` — `** (U+2014 with one
  ASCII space each side) for asides; keep `…` (single U+2026 character, never
  three ASCII dots `...` in prose) on progress/loading strings where `en` has
  `…` (`connecting…` → `연결 중…`, `starting…` → `시작 중…`). Keep structural
  middle dots ` · ` (U+00B7 surrounded by single ASCII spaces) exactly as
  separators in compact key-hint bars and metadata lines where `en` uses them
  (preserving the glyph, while `glossary-proposals-ko.json` values themselves
  never contain ` · `).
- **Korean spacing (`띄어쓰기`) — non-negotiable basics:**
  - **Never put a space between a Korean noun and its particle** (`세션을` not
    `세션 을`, `모델을` not `모델 를`, `세션 3개가` not `세션 3개 가`) and **never
    put a space between a closing backtick/quote and an attached particle** if
    you choose to attach one — better, follow Fixed-Coda Rule and put a Korean
    noun before the particle so the space separates eojeols, not a particle
    (`` `/login` 명령을 실행해요 `` — space is between `` `/login` `` and
    `명령을`; `을` is attached to `명령`).
  - One space between independent words (`임시 채팅`, `작업 공간`, `대화 기록`,
    `자격 증명`, `컨텍스트 압축`, `하위 에이전트`, `관리 대상`, `원격 측정`,
    `다시 시도` — each written with exactly one ASCII space as in the glossary
    table above). Attach explanatory `(` to the preceding word; after `)`,
    apply normal word spacing (above). No leading or trailing
    whitespace on a catalogue value unless `en` deliberately has it for layout
    (verified in `note`).
- **Latin / Hangul boundaries:** when a Korean noun or invariant particle follows
  a backticked code span or Latin word, attach an invariant particle directly
  with no space (`Local Operator에`, `` `/approvals`에서 ``) or separate two
  independent words/noun phrases with one ASCII space
  (`` `loginctl enable-linger` 명령 ``). Never insert decorative spaces inside
  fixed identifiers, flags, or paths.

## TUI vs Web/Electron/RN stance

- **Core TUI / CLI (`local-operator`, Rich + Textual):**
  - **First-class LTR locale — no degraded stance.** Layout stays LTR (which is
    also Korean's native direction); `display.py` applies no RLI/LRI wrappers to
    `ko` and expects none in storage. Hangul renders precomposed per glyph in the
    user's terminal font; glyph shaping is the terminal's job.
  - `tr(Msg)` strings flow through Rich/Textual widgets. Keep `maxCells` budgets
    (measured with `rich.cells.cell_len` on rendered samples), and keep the three
    pinned budgets (`PERSIST_HINT` 42/43, tip pool 59 / declared 57, `/help` ~55)
    green. Prefer concise root labels over reflowing hints onto extra lines.
  - **Fixed-column / padded ASCII blocks** (for example
    `tui.small.network_panel.relay_running`:
    `'  relay:      running, pid {pid} — {state}\n'`): preserve leading spaces,
    trailing `\n`, and placeholders byte-exactly in position/count. Because
    `relay` (5 ASCII cells) becomes `중계` (4 cells), do not blindly keep extra
    padding spaces that misalign the value column — follow the sidecar `note`
    first; where `note` specifies alignment rather than exact byte padding,
    adjust ASCII filler spaces between the Korean label and its value so the
    value column lines up in rendered `cell_len` (and re-measure the whole
    rendered line with `cell_len`), while never touching leading indent or
    trailing newline. If `note` says spacing is pinned literally, keep it
    literally and record any visual note for the reviewer.
  - Rich/Textual markup tags (`[bold]` etc.) and `<tag>` strings stay intact;
    backticked commands (`/temporary off`, `lop config edit …`) stay Latin and
    untranslated. `select` option bodies translate; `yes`/`no` option selectors
    do not.
- **Relay Web (SSR/SPA) and Desktop Electron UI:**
  - `dir="ltr"`, `lang="ko"` on the document/root; logical CSS properties with
    LTR flow — **no mirroring** of layout or directional arrows (`←` back and
    `→` forward keep English's orientation in `ko`; never flip an icon because
    another locale is RTL). LTR islands for code/paths/diffs/terminal output.
  - Strings are formatted through UI `t()` / `@formatjs` ICU messageformat:
    FormatJS rules apply (apostrophe escaping — avoided entirely by our curly-
    quote rule; `#` only inside plural; argument name-set parity; natural Korean
    SOV order welcome). Centralised `Intl` formatters render numbers/dates/times.
  - **Accessible names / screen-reader-only copy:** translate into complete,
    natural Korean (screen readers read Korean TTS). Check sidecar `note` —
    several keys say "Accessible name only" or "Must differ from X": keep them
    distinct from sibling labels exactly as `note` instructs, and keep the
    action verb identical to the button it names (e.g. a button labelled
    `복원` and its screen-reader label referring to that control both use
    `복원`, never `복원` in one and `되돌리기` in the other). Do not apply visual
    `maxCells` truncation to non-laid-out screen-reader-only strings unless
    `note` sets a character limit.
- **Native mobile (`local-operator-mobile`, React Native / Hermes `Intl`):**
  - LTR layout (`dir` LTR, `I18nManager` not forced RTL for `ko`); Korean iOS and
    Android conventions match our 해요체 / concise root button grammar (`저장`,
    `취소`, `다시 시도`). Logical properties (`marginStart`/`paddingStart` etc. —
    owned by app code, not copy).
  - Catalogue delivery is JS-only OTA per design §3.4 (`src/i18n/`). Native
    strings (`NSMicrophoneUsageDescription`, Android notification channel
    names in `mobile.native`) translate naturally into Korean (`마이크 접근
    권한…`) but are tied to native builds, not OTA expectations.
  - Mechanical gates: placeholder name-set parity with **strict kind parity**
    (`generate.ts` forbids kind changes), `other` arm present with only CLDR
    `other` selectors (`=N` allowed), no manual bidi controls, tag multiset
    parity, and `ROW_COUNTS` plural rows (`mobile.sidebar.row.asks`,
    `mobile.sidebar.row.agents`, `mobile.sidebar.row.todos`) retain `plural`
    with the `other` arm. Use `개` for asks and todos, and `명` for agents.
    Keep the noun when English includes it (`에이전트 #명`); use a bare counter
    only under the pure-count-badge exception in Plurals. Never use `건` for
    these three rows. Attach each counter directly to `#`, with no space.

## Fonts & orthography

- **Precomposed Hangul NFC only:** every Hangul syllable must be written as its
  precomposed Unicode syllable in `U+AC00`–`U+D7A3` (standard NFC text saved as
  UTF-8 without BOM). **Never write decomposed Jamo sequences** (conjoining Jamo
  `U+1100`–`U+11FF` or compatibility Jamo `U+3130`–`U+316F` such as typing `ㅅㅔ`
  instead of `세`). Never insert zero-width space (`U+200B`) or zero-width joiner/
  non-joiner (`U+200C`/`U+200D`) characters into Korean text (only keep a ZWJ if
  it is already inside an emoji sequence byte-identical from `en`).
- **Orthography (`한글 맞춤법`, `표준어 규정`, `외래어 표기법`):**
  - Particles attach directly to the preceding syllable (`조사는 앞말에 붙여
    쓴다` — 한글 맞춤법 제41항).
  - Use the glossary's exact spelling and spacing. Write `셸` (not `쉘`)
    and `스킬` consistently. Write `깨우기`, the noun form of `깨우다`: its
    first syllable `깨` begins with `ㄲ`, and its final syllable `기` begins
    with `ㄱ`. Do not substitute `개우기` for `깨우기`.
  - Use `돼요`, not `되요` (`돼` is the contracted form of `되어`); write
    `삭제돼요`, not `삭제되요`. The negative adverb `안` precedes a predicate
    and is separated from it (`실행이 안 돼요`). Use `않-` in `-지 않다`
    (`사용하지 않으면`, `사용하지 않아요`). Distinguish the lexical verb
    `안되다`, which is written as one word when it means that something is
    unsuccessful (`일이 잘 안돼요`); do not ban `안돼요` in every meaning.
    Write `할 수 없어요` with spaces, not `할수없어요`.
- **Fonts by surface** (grounded in `docs/design/i18n.md` §4 and platform stacks):
  - **TUI:** inherits the user's terminal font (no font control from copy). macOS
    ships Hangul-capable system fonts (Apple SD Gothic Neo and system CJK
    fallback) and common developer monospace stacks include or fall back to
    `D2Coding` / `Noto Sans Mono CJK KR` / `Sarasa Mono K`. Budget copy as
    **monospace Hangul = 2 cells**; never insert spaces to "fix" glyph shape.
  - **Web / Electron:** system UI font stack with `lang="ko"` so Hangul falls
    back to system Korean fonts (Apple SD Gothic Neo / Noto Sans KR / Pretendard
    if installed); no bundled `@font-face` today — never put font-family names
    or CSS into message strings.
  - **Mobile (RN):** `Figtree` is primary and **lacks Hangul glyphs** — iOS/Android
    per-glyph system fallback renders Hangul (Apple SD Gothic Neo / Noto Sans KR
    / `sans-serif` Korean fallback). This is expected; never pad strings or mix
    Latin transliterations to force the Latin font. Bundled Hangul font subsets
    would be a native-asset/build-budget change, not a copy change (design §4).

## Fixed-Coda Rule (`받침` rule for placeholders, Latin brands, and commands)

Korean particles depend on the **final sound (받침)** of the word they attach to.
A placeholder `{name}`, `{model}`, `{provider}`, `{path}`, `{org}`, `{label}`,
`{session_id}` has unknown runtime text, so a translator cannot reliably choose
a 받침-dependent particle in advance. Latin tokens may also have different
Korean readings. Never guess and never clutter with parenthetical alternatives.

**ONE standardized rule — apply in this order:**
1. **Never write 받침-variable particles directly after `{placeholder}` (or a
   backticked command / Latin brand / closing parenthesis whose content's 받침 is
   not fixed Korean).** Forbidden directly after `{x}`: `을/를`, `이/가`, `은/는`,
   `와/과`, `으로/로`, and copula `이에요/예요` (`{x}이에요` is wrong whenever
   `{x}` ends in a vowel!). Also **strictly forbidden anywhere**: parenthetical
   clutter `을(를)`, `(을)를`, `이(가)`, `을/를` slash alternatives, or a **space
   before a particle** (`{name} 를`, `모델 를` — particles never take a preceding
   space).
2. **Preferred canonical fix — appositive Korean head noun (동격 명사구) after
   one ASCII space, carrying the particle (and copula):**
   write `{x} <한국어 명사><조사>` where `<한국어 명사>` names what `{x}` is and
   has a **known** 받침, and `<조사>` attaches directly to that noun with no
   space. The space sits between `{x}` and `<명사>` (two separate eojeols, valid
   appositive spacing), **never** between `<명사>` and `<조사>`.
   Known-coda head nouns verified for this guide (`모델`/`파일` end in
   `ㄹ` → `을`; `항목` ends in `ㄱ` → `을`; `세션` ends in `ㄴ` → `을`/`은`/`이`;
   `경로` ends in vowel → `를`/`가`/`는`; `에이전트` ends in open `트` → `를`/`가`;
   `작업` ends in `ㅂ` → `을`/`이`; `이름` ends in `ㅁ` → `을`/`이`/`은`;
   `명령` ends in `ㅇ` → `을`/`이`):
   - Object: `{x} 항목을 …` / `{x} 경로를 …` / `{x} 파일을 …` / `{x} 모델을 …` /
     `{x} 세션을 …` / `{x} 명령을 …` / `{x} 작업을 …`
   - Subject: `{x} 항목이 …` / `{x} 경로가 …` / `{x} 세션이 …` / `{x} 모델이 …`
   - Topic: `{x} 세션은 …` / `{x} 경로는 …` / `{x} 항목은 …`
   - Copula `이에요`/`예요`: put it on the Korean head noun, never on `{x}` —
     `{x} 세션이에요` (`세션` 받침 `ㄴ` → `이에요`), `{x} 항목이에요` (`항목`
     받침 `ㄱ` → `이에요`), `{x} 모델이에요` (`모델` 받침 `ㄹ` → `이에요`) — or
     attach to a vowel-final Korean noun for `예요` (`{x} 경로예요` — `경로`
     vowel-final → `예요`).
   Choose the head noun that matches what the placeholder actually denotes
   (`{path}` → `경로` or `파일` when it names a file; `{model}` → `모델`; `{org}`
   → `조직`; `{provider}` → `공급자` (vowel-final → `공급자를` / `공급자가`);
   `{name}` for an agent → `에이전트` (open syllable `트` → `를` / `가`); if no
   fitting noun exists, use the invariant-particle or particle-free forms in
   option 3 below).
3. **Second canonical option — invariant-particle or particle-free restructure
   (use directly after `{x}` only with invariant particles, or drop the particle
   in a noun phrase):**
   - **Invariant particles** never change with 받침 and may attach **directly**
     to `{x}` (no space before them!) or to a Latin token/brand/command:
     **`에`** (to/at — destination/time), **`에서`** (from/at — location of
     action), **`에게`** (to a person/recipient in written Korean), **`부터`**
     (from), **`까지`** (until/to), **`의`** (possessive/genitive — `{org}의 팀`,
     `{user}의 세션` always correct!), **`도`** (also/too — 보조사 invariant),
     **`만`** (only — 보조사 invariant). Never use `와/과` or `으로/로` directly
     on `{x}` (both inflect with 받침 — `와` vs `과`, `로` vs `으로`: use `및` /
     `·` / appositive noun + `와`/`과` or restructure instead).
   - **Particle-free noun/verbal-noun phrase or label-colon form** — ideal for
     headlines, labels, and tight TUI strings: `{name} 깨우기 실패` ("Could not
     wake {name}"), `경로: {path}`, `모델: {model}`, or a Korean predicate noun
     that takes `에` (`{name} 깨우기에 실패했어요`).
4. **Never** solve the problem by silently keeping English sentence order with
   broken Korean grammar, or by violating core first-appearance placeholder
   order (in core combine Fixed-Coda Rule with the order-preserving examples
   above — `{file} 항목을 {directory}에 저장했어요` satisfies both).

**Worked examples (at least 4 — eight verified here, core-order checked):**

| English source | ❌ Rejected (why) | ✅ Standard `ko` (rule used) |
|---|---|---|
| `Saved {file} to {directory}` | `{directory}에 {file}을 저장했어요.` (swaps core arg order `directory` before `file`; `{file}을` static `을` fails on vowel-final paths) | `{file} 항목을 {directory}에 저장했어요.` (appositive `항목을` + invariant `에`; core order `file`→`directory` kept) |
| `{model} is not available` | `{model}은(는) 사용할 수 없어요.` (`은(는)` clutter) | `{model} 모델은 사용할 수 없어요.` (appositive `모델` 받침 `ㄹ` → `은` fixed; `을` alternative: `{model} 모델을 사용할 수 없어요.`) |
| `Could not open {path}` | `{path}를 열 수 없어요.` (fails when `{path}` ends in 받침, e.g. `/tmp/app` with final `app` read as `앱`) | `{path} 경로를 열 수 없어요.` (appositive `경로` vowel-final → `를` fixed) |
| `Could not wake {name}` | `{name}를 깨울 수 없어요.` (`{name}` 받침 unknown; stiff literalness) | `{name} 깨우기 실패` (headline — particle-free noun phrase) or `{name} 깨우기에 실패했어요.` (invariant `에` on `깨우기`) |
| `Session {session_id} is a temporary chat` (shape: `conversation {session_id} is a temporary chat`) | `대화 {session_id}는 임시 채팅이에요.` (`{session_id}는` static `는` after unknown digits/id) | `{session_id} 세션은 임시 채팅이에요.` (appositive `세션은` — space before `세션은`, none before `은`) |
| `Restart {service} from {path}` | `{path}에서 {service}를 다시 시작해요.` (`{service}를` guessed particle; swaps core arg order) | `{service} 서비스를 {path}에서 다시 시작해요.` (`서비스` vowel-final → `를` fixed; invariant `에서` on `{path}`; order `service`→`path` kept) |
| `Open {org}'s team` | `{org}의 팀을 여세요.` on a button (predicate ending + okay particle but button must be root form) | `{org}의 팀 열기` (invariant `의` directly after `{org}` + `-기` button noun) or `{org} 조직의 팀 열기` |
| ``Run `lop update` now`` | `` `lop update`를 지금 실행하세요. `` (`를` is guessed on the command; the directive ending `실행하세요` itself is valid 해요체) | `` `lop update` 명령을 지금 실행하세요. `` (space before `명령을`; fixed noun `명령` carries `을`; polite directive preserves the source instruction and command) |

## Concrete native example table (shared voice across translators and auditors)

English sources are verbatim values from this worktree's
`local_operator/i18n/catalogues/en/` (key in the second column). Check Korean
examples with `local_operator.i18n.runtime.message_arguments` for identical core
first-appearance order and kind, and with `plural_selectors` for `other` only.
For strings without placeholders, measure the literal value with
`rich.cells.cell_len`. For strings with placeholders, measure actual formatted
output and state the sample arguments. A raw ICU template width is not a
rendered width or a guaranteed upper bound: substituted names and numbers may
be longer. Rows are voice examples, not substitutes for translating whole keys.

| # | Category / key | English (`en`) | Korean (`ko`) | Budget / notes |
|---|---|---|---|---|
| 1 | Button (`relay.ask.dismiss.cancel`) | `Cancel` | `취소` | `maxCells` 12; 4 cells |
| 2 | Button (`relay.chrome.session.resume`) | `Resume` | `재개` | `maxCells` 12; 4 cells |
| 3 | Button (`tui.hub_links.action.retry`) | `Retry` | `다시 시도` | 9 cells; the one two-word label, standard everywhere |
| 4 | Footer hint (`tui.library.hint_save`) | `save` | `저장` | 4 cells; no trailing period |
| 5 | Button (`browser.site_approval.option_approve`) | `Approve` | `승인` | 4 cells |
| 6 | Button (`browser.site_approval.option_deny`) | `Deny` | `거부` | 4 cells |
| 7 | Button (`relay.session.temporary_keep`) | `Keep session` | `세션 유지` | 9 cells; `keep` = `유지`, never `저장` |
| 8 | Settings label (`wire.settings.language.label`) | `Language` | `언어` | 4 cells |
| 9 | Status tag (`tui.status.temporary`) | `temporary` | `임시` | `maxCells` 12; 4 cells |
| 10 | Slash help (`wire.slash.clear`) | `Clear the transcript (history is untouched)` | `대화 기록 지우기(기록은 그대로 유지)` | 36 cells; transcript = `대화 기록`; explanatory `(` attaches to `지우기`; both label and aside use noun phrases |
| 11 | Slash help (`wire.slash.compact`) | `Compact the context now` | `컨텍스트 지금 압축` | 18 cells; noun-phrase label, no period |
| 12 | Tip (`tui.welcome.tip.approvals`) | `/approvals <ask\|auto> sets whether tools ask first` | `/approvals <ask\|auto> — 도구 실행 전 승인 여부 설정` | `maxCells` 57; 51 cells. The backslash only escapes the Markdown table cell; the JSON value has a plain `|` |
| 13 | Empty state (`tui.analytics.empty.title`) | `No usage recorded yet.` | `아직 기록된 사용량이 없어요.` | 28 cells; 해요체 sentence keeps its period |
| 14 | Count badge (`tui.status.agents`) | `{count, plural, one {# agent} other {# agents}}` | `{count, plural, other {에이전트 #명}}` | `other` only; renders `에이전트 3명`; agents use `명` |
| 15 | Count badge (`tui.status.jobs`) | `{count, plural, one {# job} other {# jobs}}` | `{count, plural, other {작업 #개}}` | `other` only; renders `작업 3개`; jobs use `개` |
| 16 | Nested placeholder (`tui.app.skills.member_count`) | `{count, plural, one {{shown} member} other {{shown} members}}` | `{count, plural, other {{shown}명}}` | `maxCells` 14; arguments `count` (plural) then `shown` (simple); renders `4명` |
| 17 | Sentence with count (`tui.app.skills.led_by`) | `Led by {manager} · {count, plural, one {{shown} member} other {{shown} members}}` | `{manager} 리드 · {count, plural, other {팀원 {shown}명}}` | Order `manager`, `count`, `shown` matches English; ` · ` kept |
| 18 | Count + time (`tui.asks.context.messages`) | `{count, plural, one {# message from you since this was asked (last {time})} other {# messages from you since this was asked (last {time})}}` | `{count, plural, other {내가 보낸 메시지 #개가 있어요(이 요청 이후, 마지막 {time}).}}` | `maxCells` 78; rendered 58 cells for count=3, time=12:34; `#개` attached; order `count`, `time`; user messages and count precede the parenthetical tail |
| 19 | Approval prompt (`tui.guard.prompt_title`) | `Share Guard stats with {org}?` | `{org} 조직과 Guard 통계를 공유할까요?` | Particle `과` attaches to the fixed noun `조직`, never to `{org}` |
| 20 | Refusal (`browser.site_approval.refused_unreachable`) | `Your answer could not reach the node's browser. Nothing was approved; try again in a moment.` | `답변이 노드의 브라우저에 전달되지 못했어요. 아무것도 승인되지 않았어요. 잠시 후 다시 시도해 주세요.` | The safety statement `아무것도 승인되지 않았어요` must survive verbatim in meaning |
| 21 | Refusal (`browser.site_approval.refused_expired`) | `This site request expired before your answer reached the node's browser. The agent has to ask again.` | `답변이 노드의 브라우저에 전달되기 전에 사이트 요청이 만료됐어요. 에이전트가 다시 요청해야 해요.` | `만료됐어요`; the agent must re-ask, kept |
| 22 | Error (`wire.errors.desktop.session_temporary`) | `conversation {session_id} is a temporary chat; keep it first` | `{session_id} 대화는 임시 채팅이에요. 먼저 유지해 주세요.` | Fixed-Coda Rule: `는` attaches to the fixed noun `대화`; one argument, so reordering is safe |
| 23 | Notice, two arguments (`tui.app.aida.waking_failed_notice`) | `{name} could not wake up: {reason} — retry /aida or /login.` | `{name} 깨우기에 실패했어요: {reason} — /aida 또는 /login 명령으로 다시 시도해 주세요.` | Order `name`, `reason` kept; no particle glued to the command, `명령으로` carries it |
| 24 | Key hint (`tui.asks.dismiss.hint`) | `enter dismiss · esc cancel` | `enter 닫기 · esc 취소` | `maxCells` 40; 21 cells; key names stay Latin |
| 25 | Notice (`tui.notices.temporary_on`) | `temporary chat: left out of history and deleted after {minutes} idle minutes — /temporary off keeps it` | `임시 채팅: 기록에 남지 않고, 유휴 상태로 {minutes}분이 지나면 삭제돼요 — 유지하려면 /temporary off` | rendered 91 cells for minutes=15 (94 for 1440); `{minutes}분` has no space; the command stays last so no particle follows it |

### Notes for translators and auditors

- Row 12: the Markdown table needs `\|` to hold a pipe; the catalogue string is
  `/approvals <ask|auto> — 도구 실행 전 승인 여부 설정` with a plain `|`.
- For every `maxCells` row with placeholders, format representative sample
  arguments first and measure the resulting text with `rich.cells.cell_len`;
  record those arguments beside the result. Test 1-, 2-, and 3-digit badge
  counts and realistic placeholder values. Raw template widths are not
  guaranteed upper bounds and must not be used as rendered-fit evidence.
- Never save a clause excerpt as a key's value. Translate the whole English
  value; for long refusal bodies (for example `browser.site_approval.question`)
  verify argument order per key with `message_arguments(en)` and keep it.
- If a sentence would need a particle after a placeholder, restructure with a
  fixed noun (`{name} 항목은`, `{model} 모델을`) — see the Fixed-Coda Rule.

## `Aida` persona name transliteration (operator decision, 2026-12-25)
- Render the default persona name **`Aida`** in Hangul as **`아이다`** (`아` + `이` + `다`, syllables `아이`+`다` — never `아디아`).
- User-customized `{name}` values pass through unchanged, so templates must never glue a 받침-dependent particle directly onto `{name}` — prefer space + noun phrase (`{name} 깨우는 중`), `의`, or colon/dash separation.
- Slash commands and config/env tokens (`/aida`, `aida.name`, `aida.enabled`, `LOCAL_OPERATOR_NO_AIDA`, `lop`) stay Latin.
