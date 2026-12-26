# Style guide — Arabic (`ar`) — the second RTL locale

Read with `i18n/glossary.md` and `ur.md` (the other Arabic-script RTL locale —
same TUI stance). Everything here is ar-specific and binding for translators
and the auditor. Read **RTL & bidi** and **Plurals** before translating a
single string: `ar` is the only locale with all six CLDR plural categories.

## Formality & tone

- Language: **Modern Standard Arabic (الفصحى)** in its contemporary software
  register — clear, warm, direct, as in top-tier Arabic consumer and developer
  apps. Not classical or ornate, not dialect (no عامية: «شو», «ليش», «دلوقتي»,
  «هاد»), and never a word-for-word English calque (do not write «القيام
  بـ…» for "do", «يتم» + noun where a plain verb exists, «من أجل» for every
  "for", «بواسطة» for every "by"). Prefer a plain active Arabic verb.
- Address: **second-person singular, written gender-neutrally.** Recorded
  decision (one convention for every surface):
  - Possession and objects use the suffix **ـك** («جلستك», «يمكنك»), which is
    spelled identically for every reader. Never the plural/formal «ـكم»
    («يمكنكم», «جلستكم») and never a spelled-out pronoun «أنت».
  - **Ability / options / explanation** → «يمكنك …» + **verbal noun (مصدر)**:
    «يمكنك تغيير ذلك لاحقًا». A finite verb here would need «أن» + the
    subjunctive («يمكنك أن تغيّر…»); this guide uses the verbal-noun
    construction consistently, which also avoids a gender-marked second-person
    finite verb. Not «تستطيع», not «بإمكانك» (keep one form).
  - **Instruction in a sentence** (tips, hints, next steps) → the
    **masculine-singular imperative**, which is Arabic's unmarked generic
    form (as in Windows/Android/Google Arabic): «شغّل `lop login`», «تأكد من
    الاتصال». Never a feminine («شغّلي») or plural («شغّلوا») imperative.
  - **"Please" / a required next step in an error or blocking body** →
    «يُرجى» + **verbal noun** (gender-neutral and the settled formal idiom):
    «يُرجى إعادة المحاولة», «يُرجى تسجيل الدخول». Use it only where English says
    "please" or the body is a blocking error/refusal that tells the reader
    what to do; do not sprinkle it onto tips. Never «من فضلك» / «رجاءً».
  - **Never conjugate a second-person verb that would be gendered**
    (تفعل / تفعلين, فعلتَ / فعلتِ). Restate English "you replied / you
    chose" with a neutral noun that keeps the actor visible: «ردّك موجود
    بالفعل», «اختيارك محفوظ». Use an impersonal passive («لم يتم اختيار شيء»)
    only where the actor is not "you". Never «تم الرد بالفعل» for "you
    already replied" — it hides who replied.
- **Buttons, menu items, tab and column labels, status verbs-as-labels:
  verbal noun (مصدر), indefinite, no article, no imperative**:
  «حفظ», «إلغاء», «تشغيل», «إيقاف», «إعادة المحاولة», «حذف», «إغلاق», «فتح»,
  «نسخ», «إرسال», «متابعة», «تخطّي». Never mix «احفظ» and
  «حفظ»: an imperative on a button is a defect. Option labels in a radio /
  menu that read as a phrase are noun phrases: «السؤال دائمًا» (Always ask),
  «الموافقة التلقائية».
- **Progress** states use «جارٍ» + verbal noun: «جارٍ التحميل…», «جارٍ إعادة
  الاتصال…». **Completed** states use the passive participle or «تم» +
  verbal noun: «تم الحفظ», «متصل», «منتهي الصلاحية». **Negative state**: «غير
  متصل», «لم يتم تسجيل الدخول».
- **Input placeholders / filter hints** are verbal-noun phrases with no
  pronoun: «بحث في الأوامر والإعدادات والجلسات والوكلاء…».
- Terse; no «!»; no «سوف» for plain future (use present «س» only when a delay
  is the point: «سيستيقظ الساعة 10:00»); no padding such as «بنجاح» after every
  verb.
- Definiteness: headings/labels that name a thing take the article
  («الإعدادات», «الجلسات السابقة»); action labels do not («حفظ»).
- Orthography: do not fully vocalize prose. Use **shadda** where it
  distinguishes meaning or is customary («شغّل», «تتبّع», «مرحّل», «موجّه»)
  and **tanwin** where needed («دائمًا», «ثوانٍ», «يومًا»). Retain the light
  lexical disambiguation marks fixed by this guide — «يُرجى», «عن بُعد»,
  «جارٍ» — the ban is on unnecessary full vocalization, not on these
  established forms. Hamza written correctly (إ أ آ ؤ ئ). Taa marbuta ة vs ha ه
  correct; alef maqsura ى vs ya ي correct (final ي in Arabic spelling, ى only
  where the word takes it: «على», «إلى»).

## Product-name policy

- Keep exactly as in glossary §1: `Local Operator`, `Radient Console` (capital
  R and C, one ASCII space), `lop`, `lo`, tool names, `--flags`, config keys,
  paths, URLs, model ids, technology names — as Latin runs, byte-identical,
  never transliterated into Arabic script and never inflected.
- **No Arabic clitic is ever joined to a Latin token or `{placeholder}`.**
  Arabic prefixes (ب ل و ف ك ال) attach to Arabic words only. Rewrite with a
  separate preposition/noun so the Latin run is preceded by a space:
  «يمكن لأمر `lop services restart`…» (not «لـ`lop`»), «عبر Radient Console»
  (not «بـRadient Console»), «خاصية linger» (not «الـlinger»), «للحساب {identity}»
  (not «لـ{identity}»). No hyphen/tatweel (ـ) as a bridge either.
- Brand grammar: Radient Console is a proper noun used as-is: «افتح Radient
  Console», «سجّل الدخول إلى Radient Console», «في Radient Console».
- Kept-English acronyms stay uppercase Latin and undeclined: API, CLI, TUI,
  JSON, YAML, HTTP, URL, SSH, GPU, MCP, ID.
- Settled Arabic is preferred: ملف (file), مجلد (folder), خادم (server), شبكة
  (network), إعدادات (settings), ذاكرة تخزين مؤقت (cache), جهاز (device),
  فريق (team), مهارة (skill), حساب (account), كلمة المرور (password),
  تسجيل الدخول / الخروج (sign in / out), إشعار (notification), تحديث (update),
  إصدار (version), سجل (log / history), خطأ (error), تحذير (warning),
  نسخة احتياطية (backup), أمر (command), وسيطة (argument), خيار (option).
- **LLM `token`** → loanword in Arabic script «توكن» (pl. «توكنات»), the
  settled AI-community form; **auth/access token** → «رمز الوصول» (generic
  «رمز مميز» is not used). Do not render either as «رمز» alone (ambiguous
  with "code/symbol").
- Git/dev operations stay Latin like every locale (glossary wave-2 set):
  `commit`, `push`, `pull`, `merge`, `endpoint`, `extra`; inflect around them
  with a noun («عملية `push`», «طلب `merge`»).
- macOS UI labels stay verbatim English when they name the macOS app screen
  (System Settings, Privacy & Security, Keychain Access) — macOS ships an
  Arabic UI, but Local Operator cannot know the user's system language, so
  follow the ur precedent: keep the label in English; an Arabic gloss may
  follow in parentheses, never replace it. Local Operator's own settings are
  «الإعدادات».
- Guardrail → «حواجز الحماية» ("guardrails"); Radient Guard → keep `Radient Guard`.

## Locale calls (ar) — glossary §2 renderings

The 30 citation forms (proposed; the glossary row stays the default until the
wave merges them):

| English | ar | Note |
|---|---|---|
| session | جلسة | pl. جلسات |
| wake | استيقاظ | noun label; verb «يستيقظ». The tool name `wake` stays Latin |
| temporary chat | محادثة مؤقتة | same on every surface; relay «جلسة مؤقتة» |
| keep (a temporary chat) | احتفاظ | button; with object «الاحتفاظ بالمحادثة». Never «حفظ» |
| agent | وكيل | pl. وكلاء |
| subagent | وكيل فرعي | pl. وكلاء فرعيون / فرعيين |
| tool | أداة | pl. أدوات |
| tool trace | تتبّع الأدوات | |
| transcript | نص المحادثة | not «سجل» (that is log/history) |
| workspace | مساحة العمل | |
| approvals | موافقات | sing. موافقة; `/approvals` stays |
| project | مشروع | pl. مشاريع |
| model | نموذج | pl. نماذج |
| prompt | موجّه | pl. موجّهات (cf. «موجّه الأوامر»); never «مطالبة» or «أمر» |
| compaction | ضغط | «ضغط السياق» |
| schedule | جدولة | an item: «مهمة مجدولة» |
| monitor | مراقبة | an item: «مراقبة»; pl. «عمليات مراقبة» |
| relay | مرحّل | pl. مرحّلات |
| usage | استخدام | |
| cost | تكلفة | |
| telemetry | قياس عن بُعد | with article «القياس عن بُعد» |
| team | فريق | pl. فرق |
| skill | مهارة | pl. مهارات |
| device | جهاز | pl. أجهزة |
| credentials | بيانات الاعتماد | |
| job | مهمة | pl. مهام; background job «مهمة في الخلفية» |
| unit (systemd) | وحدة | `systemd`/`loginctl` and unit names stay Latin |
| service | خدمة | `lop serve` stays Latin |
| supervised | تحت الإشراف | invariable — no gender agreement; see below |
| linger | linger | keep English (glossary) — «خاصية linger» |

Recorded calls:

- **supervised vs monitor**: Arabic has two settled words, so `ar` keeps them
  apart (unlike ur/hi/vi): *supervision* = «إشراف» (systemd restarting a
  unit), *monitor* = «مراقبة» (the watch tool). «تحت الإشراف» never reads
  «تحت المراقبة».
- **job vs task**: English prose "task" also renders «مهمة»; the two never
  share a sentence in the product copy. If one ever does, keep «مهمة» for the
  background job and say «مهمة الوكيل» for the delegated task.
- **conversation / chat**: both «محادثة». "Temporary chat" is therefore «محادثة
  مؤقتة»; the relay drawer's "Conversations" is «المحادثات».
- **schedule**: the feature/noun is «جدولة»; one schedule row is «مهمة
  مجدولة»; "cadence" «التكرار»; "one-shot" «مرة واحدة».
- **wake**: noun label «استيقاظ» («استيقاظات مجدولة» for several); inside a
  sentence use the verb: «سيستيقظ الوكيل الساعة 10:00».

## Plurals — all six CLDR categories on every `plural` message

Categories for `ar`: `zero`, `one`, `two`, `few`, `many`, `other`.

**Authoring policy (Local Operator Arabic):** every `plural` argument in `ar`
— core, UI and mobile — carries **all six non-empty arms** (`zero`, `one`,
`two`, `few`, `many`, `other`). Our wave verifiers check this.

This is an authoring policy, not a claim about `scripts/i18n/check.py`: for an
ordinary plural the checker requires only `other` and rejects literal
selectors outside the locale's CLDR set; it does not require all six
categories. It enforces the full category set (and an explicit count in every
branch) only when a message upgrades from an English `number` argument to
`plural` — a kind change this programme forbids anyway. Measured with Node 24
`Intl.PluralRules("ar")`:

| count | category | count | category |
|---|---|---|---|
| 0 | `zero` | 11 | `many` |
| 1 | `one` | 99 | `many` |
| 2 | `two` | 100 | `other` |
| 3 | `few` | 101, 102 | `other` |
| 10 | `few` | 1.5 | `other` |
| 103–110 | `few` | 111 | `many` |

(Rule: `few` = n mod 100 in 3–10; `many` = n mod 100 in 11–99; `other` =
100–102, 200–202…, and every non-integer.)

**ONE pattern per category — everyone uses exactly this** (noun = the counted
noun; "#" renders the locale-formatted number, Latin digits):

| category | pattern | template | worked example (جلسة / session) |
|---|---|---|---|
| `zero` | numeral + **plural** noun | `# <plural>` | `# جلسات` → "0 جلسات" |
| `one` | **bare singular noun** (prose default; no `#`, no «واحد») | `<singular>` | `جلسة` |
| `two` | **bare dual noun** (prose default; no `#`) | `<dual>` | `جلستان` / `جلستين` |
| `few` | numeral + **plural** noun | `# <plural>` | `# جلسات` → "3 جلسات" |
| `many` | numeral + **singular accusative** (تمييز منصوب) | `# <singular-acc>` | `# جلسة` → "11 جلسة" |
| `other` | numeral + **unvocalized singular (compact UI convention)** | `# <singular>` | `# جلسة` → "100 جلسة", "1.5 جلسة" |

**Numeric UI exception** (badges, status counters, numeric table cells, chips,
and anything upgraded from an English `number` argument): keep an explicit `#`
in **every** branch, using the label–value form in all six arms — see the
bullet below.

Details every translator applies identically:

- **Ordinary prose and relative time**: `one` is a bare singular and `two` a
  bare dual, no `#` («جلسة», «جلستان», «منذ ثانية», «منذ ثانيتين»); a numeral
  there would be redundant for 1 and wrong Arabic for 2 («2 جلسات»). This is
  not a global ban on `#`.
  **Numeric UI exception:** a badge, status counter, numeric table cell or
  chip keeps an explicit numeral in every branch. Where a number beside a
  bare dual would be awkward, use the **label–value** form in **all six**
  arms: `الجلسات: #`, `الملفات: #`, `الوكلاء: #`, `المهام: #`. The form also
  sidesteps dual inflection. `tui.status.agents` (live subagents) and
  `tui.status.jobs` (background shell jobs) are plain numeric status counters
  — the English sidecars say "plain count" — so they use it:
  `{count, plural, zero {الوكلاء: #} one {الوكلاء: #} two {الوكلاء: #} few {الوكلاء: #} many {الوكلاء: #} other {الوكلاء: #}}`
  and
  `{count, plural, zero {المهام: #} one {المهام: #} two {المهام: #} few {المهام: #} many {المهام: #} other {المهام: #}}`.
  Likewise an expression such as "1 of 3" keeps its explicit numerals and is
  translated as written, not as a counted-noun message.
- `zero` is rendered with the numeral («0 جلسات»), mirroring English "0
  sessions" — not «لا توجد جلسات» (an empty-state sentence belongs to its own
  key). `zero` and `few` share the plural noun but stay separate arms.
- **Plural noun** for `zero`/`few` = the sound or broken plural of the noun
  (جلسات, ثوانٍ, رسائل, ملفات, أجهزة, وكلاء). Use the correct broken plural
  for the 3–10 range; never an invented regular plural.
- **`many`** takes the singular in the **accusative**. Write the accusative
  alif where Arabic spelling requires it: «11 يومًا», «12 ملفًا», «20
  عنصرًا», «15 وكيلًا». Do not add another alif after ة, after a final
  alif / alif maqsura, or after a hamza preceded by alif. For ة-final nouns
  this guide uses the ordinary unvocalized UI forms «11 جلسة», «20 ثانية» in
  its tables and examples. The fully marked «11 جلسةً», «20 ثانيةً» are also
  grammatical: tanwin goes on the ة itself with no added alif, never
  «جلسةًا». This is a vocalization convention, not a prohibition on tanwin
  on ة.
- **`other`** uses the **unvocalized singular citation form** for compact
  numeric UI copy: «100 يوم», «100 ملف», «100 جلسة», «1.5 يوم». This is a
  display convention, not a claim that every number mapped to CLDR `other`
  governs a genitive: in fully inflected Arabic the noun after مئة / مائة is
  a singular genitive («مئة ملفٍ»), and compound numbers and fractions need
  their own syntactic analysis. Under this guide's unvocalized ة convention,
  `many` and `other` show the same ة-final noun form and differ only for
  non-ة nouns («11 ملفًا» / «100 ملف»); keep both arms.
- **`two` case**: choose by the **grammatical role in the final Arabic
  sentence**, not by English word order. Use nominative `-ان` for a
  standalone noun label and for a subject («جلستان نشطتان», «وصل وكيلان»).
  Use accusative / genitive `-ين` for a direct object or a noun governed by a
  preposition or an إضافة («احذف ملفين», «منذ ثانيتين», «في جلستين», «حذف
  ملفين»). A preceding verb does not itself require `-ين`: its subject stays
  nominative. Adjectives agree in case and dual number; a following predicate
  verb agrees in the dual («الوكيلان يعملان»), whereas a verb that precedes
  its dual subject is singular («يعمل وكيلان»). A label–value counter
  («الوكلاء: #») needs no dual inflection at all.
- Agreement with a following adjective/verb in the sentence: after `zero`,
  `few` use the **plural** adjective for people/animates and the **feminine
  singular** for inanimate plurals («3 جلسات نشطة», «5 ملفات محدّثة»); after
  `many`/`other` use the singular noun's gender («11 جلسة نشطة», «20 ملفًا
  محدّثًا»); after `one` use the singular («جلسة نشطة»). Prefer rewording so
  the adjective follows the noun in the same arm.
- Time units (use these exact nouns; plural in `few`; accusative in `many`,
  unvocalized singular in `other`; `one` / `two` bare in relative-time
  prose, `two` nominative or oblique by sentence role):

| unit | one | two (nom./obl.) | few | many | other |
|---|---|---|---|---|---|
| ثانية second | ثانية | ثانيتان / ثانيتين | # ثوانٍ | # ثانية | # ثانية |
| دقيقة minute | دقيقة | دقيقتان / دقيقتين | # دقائق | # دقيقة | # دقيقة |
| ساعة hour | ساعة | ساعتان / ساعتين | # ساعات | # ساعة | # ساعة |
| يوم day | يوم | يومان / يومين | # أيام | # يومًا | # يوم |
| أسبوع week | أسبوع | أسبوعان / أسبوعين | # أسابيع | # أسبوعًا | # أسبوع |
| شهر month | شهر | شهران / شهرين | # أشهر | # شهرًا | # شهر |
| رسالة message | رسالة | رسالتان / رسالتين | # رسائل | # رسالة | # رسالة |
| ملف file | ملف | ملفان / ملفين | # ملفات | # ملفًا | # ملف |

- Worked full message (core, argument order `count` → `time`, kind `plural`
  preserved; `tui.asks.context.messages`):
  `{count, plural, zero {# رسائل منك منذ طرح هذا السؤال (آخرها {time})} one {رسالة منك منذ طرح هذا السؤال (آخرها {time})} two {رسالتان منك منذ طرح هذا السؤال (آخرها {time})} few {# رسائل منك منذ طرح هذا السؤال (آخرها {time})} many {# رسالة منك منذ طرح هذا السؤال (آخرها {time})} other {# رسالة منك منذ طرح هذا السؤال (آخرها {time})}}`
- Worked relay example (`relay.chrome.link.since_seconds`):
  `{count, plural, zero {جارٍ إعادة الاتصال · آخر مزامنة منذ # ثوانٍ} one {جارٍ إعادة الاتصال · آخر مزامنة منذ ثانية} two {جارٍ إعادة الاتصال · آخر مزامنة منذ ثانيتين} few {جارٍ إعادة الاتصال · آخر مزامنة منذ # ثوانٍ} many {جارٍ إعادة الاتصال · آخر مزامنة منذ # ثانية} other {جارٍ إعادة الاتصال · آخر مزامنة منذ # ثانية}}`
  (`zero` uses the plural «ثوانٍ» — «منذ 0 ثوانٍ». Every branch carries the
  full clause: ICU branches never inherit text from another arm, and `…` is
  never used to abbreviate a branch body.)
- Every literal selector must be one of the six categories; exact `=0` /
  `=1` selectors are allowed by the runtime but this guide does not use them
  (they would shadow `zero`/`one`).
- Never drop the count in `zero`/`few`/`many`/`other`; never pre-format inside
  a branch.

## Core placeholder-order rule

- **`local-operator` (`tui.*`, `cli.*`, `wire.*`, `relay.*`, …)**:
  `scripts/i18n/check.py` compares `local_operator.i18n.runtime.message_arguments`
  tuples **positionally** — first-appearance order **and kind**. Every
  `{placeholder}` must appear in the same first-appearance order as the English
  and keep its kind (`plural` stays `plural`, `select` stays `select`).
  Arabic is flexible enough to keep English order without clunkiness:
  - Use the **nominal sentence** (جملة اسمية: subject first) instead of
    verb-first when the English subject is the first placeholder:
    «{org} بانتظار اختيارك في /guard» (English: `{org} is waiting for your
    choice in /guard`).
  - Use a preposition, apposition or a verbal noun («تم إرسال {a} إلى {b}»),
    or the passive («تم …») to keep the first-appearance order of
    {a}…{b}.
  - Never repeat a placeholder to make an order work; never merge two
    placeholders into a fixed Arabic phrase.
- **Desktop UI (`local-operator-ui`)** and **native mobile
  (`local-operator-mobile`)**: placeholder **name-set parity** only (mobile also
  forbids changing a placeholder's kind). Natural reordering is welcome where
  idiomatic.
- Keep ICU structure byte-exact: `plural`/`select` keywords, arm selectors,
  braces, `#`, tags, `%s`, backticked code.

## Digits and formats

- **Latin digits `0-9` everywhere** (measured Node 24 `Intl.NumberFormat("ar")`:
  `numberingSystem: "latn"`, `1,234,567.5`). Never Eastern Arabic-Indic digits
  (٠١٢٣٤٥٦٧٨٩ U+0660–U+0669) nor Persian/Urdu digits (۰-۹ U+06F0–U+06F9),
  nor Arabic decimal/thousands separators «٫» U+066B, «٬» U+066C or percent
  «٪» U+066A — use `.`, `,` and `%`.
- Dates, times, relative times and numbers come from the formatter layer
  (`Intl`-derived `formats.json`); never hand-write date patterns. Time
  suffix handling is the formatter's.
- Digit–noun spacing: one space («3 جلسات», «45 ثانية»). Units from the
  formatter are not retyped.

## RTL & bidi

- **`ar` is an RTL locale (`dir: "rtl"`).**
- **Storage is logical order.** Write strings in the order a reader reads
  them; never reorder visually. **Zero manual bidi control characters** in
  catalogue values — never U+200E (LRM), U+200F (RLM), U+202A–U+202E
  (LRE/RLE/PDF/LRO/RLO), U+2066–U+2069 (LRI/RLI/FSI/PDI) or U+061C (ALM). The
  render layer adds isolation; hand-added marks are double-applied.
- **LTR islands**: commands, `--flags`, config keys, paths, URLs, model ids,
  code spans, product names and `{placeholders}` that hold such values stay
  byte-identical Latin, separated from Arabic words by ordinary spaces. Do
  not put Arabic punctuation (، ؛ ؟) inside a code span, command, path, flag
  or URL; punctuation that follows an island is Arabic punctuation outside
  it («شغّل `lop login`، ثم…»).
- Mixed lines: a sentence may end with an LTR island followed by ASCII `.`;
  the `.` belongs to the Arabic sentence and the renderer isolates the island.
  Prefer to move the island away from the end when a trailing `.`/`؟` would
  visually attach to a Latin run: «شغّل `lop login` بعد ذلك» rather than
  «بعد ذلك شغّل `lop login`.».
- **TUI** — layout stays LTR; `ar` ships **best-effort/degraded**, exactly the
  `ur` stance (design `docs/design/i18n.md` §4): Rich/Textual contain no
  bidi and no Arabic shaping code, a Rich round-trip preserves storage order.
  The **render layer** (`display.py` / `i18n_status.py`) wraps each translated
  line in **RLI…PDI** and technical spans in **LRI…PDI** at paint time
  (zero cells). Result: correct (connected glyphs, right-to-left order)
  on a bidi- and Arabic-shaping terminal (e.g. **iTerm2 3.7+**); legible but
  unordered/unjoined elsewhere (isolated letter forms, possibly reversed word
  order). Documented on the locale-picker row and in the user-facing note —
  a known degraded stance, **never a translation defect**: do not "fix" a
  string (reverse it, add marks, pre-shape, use presentation forms
  U+FB50–U+FEFF) to compensate.
- **Web (relay), desktop Electron UI, native mobile (RN)**: full mirroring —
  `dir=rtl` on the document, logical CSS / Yoga properties
  (`margin-inline-start`, `paddingStart`, `start`/`end`), directional chevrons
  and arrows mirrored (back/forward, disclosure, progress), checkmarks and
  non-directional icons not mirrored, code blocks, terminal output, diffs,
  paths and URLs rendered `dir=ltr` inline-isolated. The strings are the
  same ones as the TUI.
- Numerals inside RTL text keep Latin digits; the layout engine places them
  correctly (they are weak LTR). Do not wrap them.

## Width rules

- TUI strings carry `maxCells` in the English `.context.json` sidecar
  (`en/<ns>.context.json` — never translated); budgets pinned:
  `PERSIST_HINT` 42/43 cells, tip pool 59, `/help` wrap ≈ 55.
- Arabic letters are ≈ **1 cell per base character**; tashkeel (shadda,
  tanwin) and isolates (RLI/LRI/PDI) cost **0 cells**. Spaces cost 1. A
  non-shaping terminal still allots one cell per letter, so the budget math is
  the same as for ur. Arabic prose measures roughly 5–15% **shorter** than
  English in cells; verbal-noun labels («حفظ») are very short.
- Prefer a shorter native synonym over truncation: «جارٍ إعادة الاتصال…» (18)
  → «إعادة الاتصال…» where the cap is tight and the progress sense is clear;
  «غير متصل» over «لا يوجد اتصال».
- Sentence-initial «تم» + verbal noun is one word shorter than the English
  passive; use it.
- Record any `maxCells` exception in the wave's ledger note, as ur/fr do.

## Punctuation & typography

- Arabic punctuation inside Arabic prose: comma **«،»** (U+060C), question mark
  **«؟»** (U+061F), semicolon **«؛»** (U+061B). These are **not** used inside
  code spans, commands, flags, paths or URLs, nor between two Latin tokens.
- **Full stop: ASCII `.`** (U+002E). **Never the Urdu full stop «۔» (U+06D2).**
- Colon `:` ASCII; ellipsis `…` (single U+2026, as in English; never `...`);
  exclamation: avoid; dash: spaced em dash « — » as in English; separator
  ` · ` kept as in English; parentheses `( )` ASCII.
- **Quotes: guillemets «…»** for quoted words and UI labels («إعادة المحاولة»);
  no straight `"…"` or curly “…” in `ar` prose. Code/commands keep their
  backticks and are never wrapped in guillemets: «اضغط «إعادة المحاولة» ثم
  شغّل `lop login`». English straight quotes around a command become
  backticks only if the English has them; otherwise leave the Latin.
- **Forbidden characters in `ar` values** (the auditor greps for them):
  - Urdu-only letters **ٹ ڈ ڑ ں ے ھ ہ** and the Urdu full stop **۔**;
  - Persian/Urdu letter forms where Arabic has its own: **ک** (U+06A9; use
    ك U+0643), **ی** (U+06CC; use ي U+064A), **ۃ**, **ھ**, **گ پ چ ژ**
    (Persian-only);
  - Eastern Arabic-Indic digits ٠–٩ and Persian digits ۰–۹, **٫ ٬ ٪**;
  - tatweel/kashida **ـ** (U+0640) as decoration (a pure typographic
    stretch is never part of a value);
  - manual bidi controls (listed above) and Arabic presentation forms
    U+FB50–U+FDFF, U+FE70–U+FEFF.
- **Never attach a clitic to a Latin token / placeholder** (see Product-name
  policy).
- No space before «،» «؛» «؟» «.»; one space after.
- Sentence-final `.` on full sentences, none on short labels and statuses.
- Hyphen-minus `-` and `—` follow the English source; `/commands` keep the
  leading slash and are never translated.

## TUI vs Web/Electron/RN stance

| Surface | Direction | Handling |
|---|---|---|
| Core TUI (`tui.*`, `cli.*`) | LTR grid, best-effort | RLI…PDI per line, LRI…PDI per technical span at paint; needs bidi + Arabic-shaping terminal (iTerm2 3.7+); degraded elsewhere — same stance as `ur` |
| Relay web | full RTL | `dir=rtl`, logical CSS, mirrored chevrons, LTR islands for code |
| Desktop Electron UI | full RTL | same as web |
| Native mobile (RN) | full RTL | Yoga start/end, `I18nManager`-driven mirroring, LTR code blocks |

Same strings on every surface; the difference is layout, not copy.

## Fonts / orthography

- Web, Electron and React Native use the **system Arabic stack**: macOS/iOS
  **SF Arabic** / Geeza Pro / Noto Sans Arabic; Windows Segoe UI / Tahoma;
  Android Noto Sans Arabic / Roboto. No bundled Arabic font in v1 (mobile's
  Figtree-only stack relies on per-glyph system fallback, as for ur/hi).
- The TUI inherits the user's terminal font — recommend a Naskh-style font
  (**SF Arabic**, **Noto Sans Arabic / Noto Naskh Arabic**, or Geeza Pro)
  with an Arabic-shaping terminal; **not** Nastaliq (that is the Urdu
  recommendation). Glyph shaping is the terminal's job, never the copy's.
- Orthography: standard Arabic Unicode (U+0600 block base letters), no
  presentation forms, no tatweel, no pre-joined ligature glyphs.

## Native example table

Core placeholder order and kinds are preserved in every row.

| Context | English | Arabic (`ar`) |
|---|---|---|
| Button | Save | حفظ |
| Button | Cancel | إلغاء |
| Button | Retry | إعادة المحاولة |
| Button | Stop | إيقاف |
| Button (temporary chat) | Keep | احتفاظ |
| Button | Continue | متابعة |
| Settings label | Settings | الإعدادات |
| Drawer label | Past sessions | الجلسات السابقة |
| Drawer label | Conversations | المحادثات |
| Status (progress) | Reconnecting… | جارٍ إعادة الاتصال… |
| Status | Connected · this phone | متصل · هذا الهاتف |
| Status | Offline · retrying | غير متصل · جارٍ إعادة المحاولة |
| Status | not logged in — /login {provider} | لم يتم تسجيل الدخول — /login {provider} |
| Search placeholder | Search commands, settings, sessions, agents… | بحث في الأوامر والإعدادات والجلسات والوكلاء… |
| Empty state | No matches found | لم يتم العثور على نتائج |
| Option label | Always ask | السؤال دائمًا |
| Option label | Auto-approve this session | الموافقة التلقائية في هذه الجلسة |
| Approval help | This request still needs your answer. | لا يزال هذا الطلب بحاجة إلى ردّك. |
| Safety note | Guardrail refusals and dangerous-delete review still apply. | تظل قرارات الرفض الصادرة عن حواجز الحماية ومراجعة عمليات الحذف الخطرة سارية. |
| Dismiss reason | Answered in chat | تم الرد في المحادثة |
| Dismiss note | you already replied in the conversation | ردّك موجود بالفعل في المحادثة |
| Dismiss reason | No longer needed | لم يعد مطلوبًا |
| Dismiss hint | enter dismiss · esc cancel | enter تجاهل · esc إلغاء |
| Guard indicator | Guard: sharing with {org} | Guard: المشاركة مع {org} |
| Guard indicator | Guard: {org} is waiting for your choice in /guard | Guard: {org} بانتظار اختيارك في /guard |
| Error refusal | Reset was not sent for {identity} — nothing was spent | لم يُرسل طلب إعادة الضبط للحساب {identity} — لم يُنفق شيء |
| Error body | Please try again | يُرجى إعادة المحاولة |
| CLI hint (linger) | linger is off: run `loginctl enable-linger` to keep this unit after logout | خاصية linger متوقفة: شغّل `loginctl enable-linger` لإبقاء هذه الوحدة بعد تسجيل الخروج |
| CLI note (supervision) | `lop services restart` can reload it, but cannot supervise it | يمكن لأمر `lop services restart` إعادة تحميلها، لكنه لا يستطيع الإشراف عليها |
| CLI note | supervised by: {unit} | تحت الإشراف: {unit} |
| Count badge | `{count, plural, one {# session} other {# sessions}}` | `{count, plural, zero {الجلسات: #} one {الجلسات: #} two {الجلسات: #} few {الجلسات: #} many {الجلسات: #} other {الجلسات: #}}` |
| Count badge | `{count, plural, one {# file} other {# files}}` | `{count, plural, zero {الملفات: #} one {الملفات: #} two {الملفات: #} few {الملفات: #} many {الملفات: #} other {الملفات: #}}` |
| Relative time | `{count, plural, one {# second ago} other {# seconds ago}}` | `{count, plural, zero {منذ # ثوانٍ} one {منذ ثانية} two {منذ ثانيتين} few {منذ # ثوانٍ} many {منذ # ثانية} other {منذ # ثانية}}` |
| Schedule | cancel {id}? · y cancel · esc keep | إلغاء {id}؟ · y إلغاء · esc إبقاء |
| Sign-in | Sign in to Radient Console | سجّل الدخول إلى Radient Console |

## `Aida` persona name transliteration (operator decision, 2026-12-25)
- Render the default persona name **`Aida`** in native Arabic script as **`آيدا`** (`U+0622 U+064A U+062F U+0627`, NFC, no manual bidi marks).
- User-customized names (`{name}` when the operator renamed her) pass through unchanged; templates keep `{name}` free of awkward attached clitics (`مع {name}`, `إلى {name}`).
- Slash commands and config/env tokens (`/aida`, `aida.name`, `aida.enabled`, `LOCAL_OPERATOR_NO_AIDA`, `lop`) stay Latin.
