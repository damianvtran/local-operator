# Russian activation consent details — independent audit

Record: `i18n/audits/evidence/ru/wire.team_integrations/enable-hook-details-20261129/record.json`. Audit date: 2026-11-29. Frozen HEAD: `aa3c8837988de9178deb68625b5ff6c6210a6fb1`.

**Verdict: passed.** Two additions independently reviewed; 23 inherited members carried byte-for-byte across EN, context and RU, including the earlier activation question. Zero unresolved blockers or majors. The effective prior passing suffix row binds all three baseline inputs and the tracked prior evidence bundle. Exact paths, raw hashes, suffix baseline and reviewer provenance are in the record.

Pass A: `activation-r2-audit-a-ru`, session `52232b680adc`, actual `openai/gpt-6.2-sol`. Pass B: `activation-r2-audit-b-ru`, job `a3c9a3644d9c`, session `471cb6ad8f77`, actual `openai/gpt-6.2-sol`; separately passed the same inputs with zero unresolved blocker/major findings and requested no wording changes. Translator: session `b211d2940f54`, actual `openai/gpt-6.2-sol`. Pass A was decided before consulting Pass B. No MT or back-translation was used.

## MINOR RU-R2-A-01 — `wire.team_integrations.ask.enable_hook.effect`

Current: «Будет включена только эта автоматизация. Каналы доставки и учётные данные не изменятся.»

Только immediately modifies эта автоматизация, which can put the emphasis on which automation rather than making activation the only change. The adjacent sentence correctly protects destinations and credentials; no material consent error.

Suggested: «Автоматизация будет включена — это единственное изменение. Каналы доставки и учётные данные не изменятся.»

The current effect remains safe in context: the existing automation is enabled and destinations and credentials stay unchanged; the copy does not imply activating an agent responder. `effect` takes no arguments.

## Fallback — no finding

«Резервный канал для оповещений, не подпадающих ни под одно правило: {channel}.» is natural, neutral Russian. It describes an alert that matched no routing rule, not a failed delivery. Exactly one simple opaque placeholder receives the complete `#name [id]` label or localized `нет`. The copy adds no quoting, case inflection or split inside the supplied value. The unchanged title presents posting as a possibility, not a delivery promise.

## Checks and limitations

- Repo catalogue validator exited 0 with zero problems. The Pass A supplemental probe verified strict JSON and the exact two-key byte delta before exiting 1 on an overly strict history-prefix assertion. The targeted history read showed the recorded prior base correctly had one row; the later `changes_requested` row was not on that base revision. The intended Pass A formatter samples did not run. See `audit.log` for the captured command output, including the assertion.
- Placeholder, consent meaning, glossary and plain register were reviewed independently. The additions have no plural/select, markup, code literals, manual bidi controls or fixed `maxCells` / `maxChars` limits. The sidecar specifies wrapping. Actual truncation, native wrapping and mixed-direction shaping for user-supplied labels were not verified.
- Pass B separately reported its own Core text-render check; its raw execution logs are not included here. Neither verdict claims native UI visuals, live-service QA or release proof. This scratch packet was not written to the worktree and was not appended.
