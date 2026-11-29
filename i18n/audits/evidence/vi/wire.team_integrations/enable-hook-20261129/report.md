# Vietnamese consent delta — independent audit A

Audit date: 2026-11-29. Record: `i18n/audits/evidence/vi/wire.team_integrations/enable-hook-20261129/record.json`. Auditor: `consent-audit-a-vi`, session `2a7bc20c2d17`, actual model `openai/gpt-6.2-sol` (runtime declaration; no fallback reported), independent of translator session `8861e2d41e2a`.

**Passed** for `wire.team_integrations.ask.enable_hook.question` only; zero unresolved blockers or majors. The operator cited preserved pass B by `consent-audit-b-vi` (job `7f5814afb204`, transcript `a504d15bf63d`, actual model `openai/gpt-6.2-sol`) on the same three frozen hashes. Pass B is cited, not authored or re-inspected here. The 22 unchanged rows retain prior coverage and were not re-audited.

The copy asks to enable one existing automation for the named app in the named organization. `Có thể được đăng` preserves possible delivery, not a guarantee, to the channels listed below. No creation of credentials, destination changes, or enabling an agent responder is implied. Punctuation and Vietnamese developer register are appropriate, and no glossary term conflicts. Vietnamese is LTR.

## VI-A-01 — MINOR, optional

Key: `wire.team_integrations.ask.enable_hook.question`.

- Current: `Bật tự động hóa “{automation_name}” cho “{app_name}” trong {org_name}? Cảnh báo có thể được đăng lên các kênh bên dưới.`
- Issue: `Bật tự động hóa` can briefly read as enabling automation in general rather than one named automation. The rest of the sentence resolves the meaning.
- Suggested: `Bật quy trình tự động “{automation_name}” cho “{app_name}” trong {org_name}? Cảnh báo có thể được đăng lên các kênh bên dưới.`
- Disposition: optional; retain the audited wording.

## Audit notes (not an execution log)

The repository catalogue validator ran and reported 0 problems. Independent checks confirmed duplicate-free JSON, equal key sets, exact ordered string placeholders, NFC, and no ICU branches, markup, code spans or bidi controls. The sidecar sets no fit limit; one inert sample measured 116 Vietnamese terminal cells versus 110 English cells with the same names. No native UI, live consent interaction, or launch proof is claimed.

On append authorization, all three base Git blobs at `a791797527d1b1d3ba1d3d5307da761d6cb2b602` matched the latest passed Vietnamese receipt, which had 0 unresolved blockers or majors. All three live files added exactly the same key, leaving 22 prior entries unchanged, and matched the audited frozen hashes. On that proof the operator authorized namespace-level delta retention. The supported dry run returned the intended Vietnamese history path. These notes summarize observations and are not a command transcript.
