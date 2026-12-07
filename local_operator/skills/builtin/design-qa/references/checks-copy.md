# Copy checks

Deterministic scans over user-visible strings before judging tone. Every finding cites location, exact offending string, and concrete replacement.

## 1. Mechanical scan

- **Placeholders and raw tokens:** `"TODO"`, `"lorem"`, `"XXX"`, `"FIXME"`, `"undefined"`, `"null"`, raw template braces, stack traces, or internal variable/field names.
- **Generic dead-end errors:** `"Something went wrong"`, `"An error occurred"`, `"Invalid input"` without naming what happened and how to fix it.
- **Vague CTAs and dead links:** bare `"Submit"`, `"Continue"`, `"OK"`, `"Confirm"`, `"Click here"`, or `"Learn more"`. Require specific `Verb + Noun` labels ("Save API key", "Delete workspace"); verify unlabelled icons carry accessible labels.
- **Punctuation and ellipsis:** require the ellipsis character `…` (not `...`) on actions opening further input ("Rename…") and in-progress states ("Saving…").
- **Numerals, units, and pluralisation:** flag `"1 items"` / `"0 item(s)"`, spelled-out counts in UI (`"eight items"` -> `"8 items"`), missing space between numbers and units (`"10MB"` -> `"10 MB"`, using non-breaking space in HTML), mixed decimal/currency precision (`$4` beside `$4.00`), and ambiguous date formats.
- **Inconsistency and truncation:** same concept named two ways (`Save`/`Store`/`Apply`), casing drift within a flow, or longest real strings clipping at narrow viewports.
- **AI copy tells:**
  - Em dashes (`—`) and en dashes used as em dashes (replace with comma, colon, period, or parentheses).
  - Hype adjectives: `seamless`, `effortless`, `powerful`, `robust`, `blazing`, `supercharge`, `unleash`, `revolutionize`, `game-changing`, `cutting-edge`, `next-generation`, `world-class`, `best-in-class`, `elevate`, `unlock`, `empower`, `delve`, `leverage`.
  - Reframes (`"It's not X, it's Y"`), rebuttal cadence (`"No X. No Y. Just Z."`), rhetorical questions, and exclamation marks in product or evidence UI.
- **Eyebrows, numbering, and leaked authoring jargon:** all-caps tracked eyebrows/overlines, decorative numbered headings (`01 / 02`), genre-label headings ("OVERVIEW") instead of sentence-case claims, and internal design/authoring terms (`"hierarchy"`, `"composition"`, `"focal relationship"`, or process narration explaining how the page was organized) leaking into user copy.

## 2. How to run

- **Web:** inspect rendered visible text (not just source), `<title>`, `lang`, accessible names, and error/empty states.
- **Terminal:** capture rendered pane text including help lines, key hints, headers, and status bars.
- **Code:** grep changed user-visible string files for the pattern lists above.

## 3. Judgement (after the scan)

- **Claim headings and zero redundant recaps:** does each heading state the specific claim or user question? Flag duplicate summary, rationale, and conclusion sections that restate the same verdict without answering a new question.
- **Exit-guiding errors and empty states:** does every failure or empty screen name what happened, why, and the concrete next action without blaming the user?
- **Simplify language, never the claim:** does plain wording preserve every decisive unit, time period, population, condition, and caveat right beside the claim (never buried in a footnote or widened beyond what evidence supports)?
- **Product truth:** every claim matches shipped behavior (for example, never say `"Saves automatically"` beside a manual Save button). Active voice, concrete nouns, second person.

## Evidence format

Per item: location, exact string, and concrete replacement. Example: `settings.tsx:42 "Continue" -> "Save API key" (bare verb hides scope/action)`.
