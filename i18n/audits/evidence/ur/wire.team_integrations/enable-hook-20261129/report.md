# Urdu consent copy audit — independent pass A

Evidence record: `i18n/audits/evidence/ur/wire.team_integrations/enable-hook-20261129/record.json`. This report contains audit notes, not an execution log.

On 2026-11-29, `consent-audit-a-ur` (session `450b5e977b82`, actual model `openai/gpt-6.2-sol`) audited only `wire.team_integrations.ask.enable_hook.question`. **Passed; no findings.**

- The repository catalogue validator reported zero problems. Separate checks found no duplicate JSON members, exact key parity, identical names/order/types for the three placeholders, and no ICU branches, markup, code spans, or manual bidi controls.
- The Urdu asks to enable the named automation for the named app in the named organization. “پوسٹ ہو سکتے ہیں” preserves possibility, not guaranteed delivery. “نیچے درج چینلز” refers to the existing destinations listed below. No consent to create credentials, edit destinations, or activate an agent responder is implied.
- Wording is neutral, idiomatic, and glossary-consistent. Urdu punctuation and logical order are correct. The sidecar has no width hint; two inert Rich samples measured 112–116 cells versus 98–102 in English. Wrapping and the visual order of mixed Latin/Urdu names were not verified in a native UI.
- Independent pass B also passed with zero findings on the same frozen bytes, per its preserved final report in transcript `c77fb85b04ff` (job `dbbcc35fe315`). This is a reference to that auditor’s result, not a reissue of their report.
- The namespace receipt carries forward earlier approval of the 22 unchanged keys from `a791797527d1b1d3ba1d3d5307da761d6cb2b602`. Neither current pass re-audited those keys. The earlier receipt, including all its findings and caveats, remains in history. No native UX, RTL shaping, launch, or release sign-off is claimed.
