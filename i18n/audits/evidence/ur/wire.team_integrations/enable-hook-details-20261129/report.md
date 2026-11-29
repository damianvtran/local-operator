# Urdu activation details audit — 2026-11-29

Record: `i18n/audits/evidence/ur/wire.team_integrations/enable-hook-details-20261129/record.json`. This report is audit notes, not an execution log.

**Final verdict: passed; zero unresolved blocker or major findings.** Pass A: `activation-r2-audit-a-ur` / `ecffddd2b174`. Independent Pass B: `activation-r2-audit-b-ur` / `3e3a3573d45e` (job reference `f170d183088f`, coordinator-supplied). Translator: `activation-copy-r2-ur` / `b487bf84ff01`. All used actual `openai/gpt-6.2-sol`; see record for provenance.

## Scope and checks

Only `ask.enable_hook.effect` and `ask.enable_hook.fallback` were added to the Urdu namespace, English catalogue and English sidecar. On baseline HEAD `aa3c8837988de9178deb68625b5ff6c6210a6fb1`, the effective passing Urdu ledger row binds all three raw baseline hashes. Removing only the two insertions restores the old bytes and JSON values in all three inputs. This carries forward all 23 inherited keys, including the existing approval question; they were not re-audited as new copy.

The retained catalogue validator output reports zero problems. Independent checking found 25/25 key and placeholder parity; the effect has no arguments and the fallback has one simple opaque `{channel}`. No plural/select branches, changed technical literals or manual bidi controls. The three inherited option labels measured 10, 24 and 10 cells against 24-cell limits. The added details have no fixed cap and wrap on the review card.

- **`ask.enable_hook.effect`**: “اس منظوری سے صرف یہ آٹومیشن فعال ہوگی۔ الرٹس کے لیے مقررہ چینلز اور اسناد میں کوئی تبدیلی نہیں ہوگی۔” Natural Urdu: approving activates only this existing automation, with no changes to destinations or credentials. No implication of enabling a responder or guaranteeing delivery.
- **`ask.enable_hook.fallback`**: “جن الرٹس پر ترسیل کا کوئی اصول لاگو نہ ہو، ان کے لیے متبادل چینل: {channel}۔” The routing rule does not apply; this is not a delivery failure. The localized `کوئی نہیں` means no fallback. The placeholder stays opaque, in logical order, with Urdu punctuation outside it. No wording change is required.

## UR-B-01 — closed

The original concern was visual interpretation of the configured Latin label in RTL prose, not the Urdu wording. In the frozen 80-column TUI configured frame, `#fallback` is followed by its complete bracketed channel ID on one line. The absent frame shows `کوئی نہیں` without a fallback ID. The regular destination is still visible. The primary trace shows value-level LTR isolation for the configured label only, RTL prose for the absent fallback, and an isolate-free clipboard in both cases. Both auditors independently viewed the same frames and closed the finding.

The capture ran with a different **test fixture** than the final frozen worktree (hashes and identities in the record). Reversing the two added-only hunks in memory recovered the exact captured fixture SHA-256. The 40 additions are imports and a separate two-case row-only regression; existing constants, `loopback` and `rig` imported by the styled capture harness were not changed. The other 10 listed source hashes match. This reconciles the earlier fixture mismatch without asserting a fresh run on the final fixture. The original A paragraph-only FriBidi probe did not complete its exact `#`-position assertion; closure rests on the primary TUI capture and paint trace, not that probe. Broader optional historical companion checks timed out; they are not claimed as passing.

The reviewed evidence is TUI source plus the archived compositor capture. Detached Urdu glyphs in that compositor are not native shaping proof. Desktop's Urdu refusal is not signed Desktop validation. No fresh rendering, live server/release QA, or ledger mutation was performed when assembling this packet.
