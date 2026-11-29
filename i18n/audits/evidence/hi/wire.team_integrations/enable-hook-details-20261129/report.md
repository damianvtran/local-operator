# Hindi `wire.team_integrations` — Pass A, Core #4679

**2026-11-29 · `passed` · 0 unresolved blocker/major findings · no findings at any severity.** This is the auditor's temporary report, not a tracked bundle or proof of ledger append.

Pass A: `activation-r2-audit-a-hi`, session `f71541f95d98`, actual `openai/gpt-6.2-sol` per runtime session header, no fallback indicated. Translation was done in separate session `1211440a3d60`, actual `openai/gpt-6.2-sol` per coordinator. Pass B is separate corroboration, not my audit: `activation-r2-audit-b-hi`, job `59972574eb76`, session `4a7125811d0f`, actual `openai/gpt-6.2-sol` verified by the coordinator; passed with zero blocker/major on the same frozen digests. I read its completed verdict only after finalizing my own independent judgment.

## Newly audited copy

- `wire.team_integrations.ask.enable_hook.effect`: “सिर्फ़ यह ऑटोमेशन चालू होगा। गंतव्य और क्रेडेंशियल्स नहीं बदलेंगे।” Plain, idiomatic Hindi; only the existing automation is activated and destinations and credentials stay unchanged. No placeholder, no credential creation/replacement or responder activation implied; no changes requested.
- `wire.team_integrations.ask.enable_hook.fallback`: “किसी रूटिंग नियम से मेल न खाने वाले अलर्ट के लिए फ़ॉलबैक: {channel}।” The condition is not matching any configured routing rule, not delivery failure. The singular opaque placeholder renders once as the supplied `#name [id]`, or as `कोई नहीं`; the production text probe preserved tokens byte-for-byte, including sample labels with mixed Hindi/Latin and literal braces. Colon, danda, nukta, Latin digits in labels, and LTR copy with no injected directional controls are appropriate. No changes requested.

## Inherited coverage and measured limits

The 23 inherited rows, including `ask.enable_hook.question`, are semantically and byte-identical across source, context, and target after excising precisely these two additions. Baseline is HEAD `aa3c8837988de9178deb68625b5ff6c6210a6fb1`. The two-row suffix and the linked prior passing record bind the three baseline hashes; the old 22-row coverage plus the prior separately audited question explain all 23 inherited strings. No inherited record or dated bundle changed.

The repo catalogue validator exited 0 (0 problems). The targeted probe exited 0 and checked strict JSON, full 25/25 ICU argument and literal parity, no plural/select branches (Hindi CLDR one/other not applicable), controls, script and static widths. The capped labels measured 6, 18 and 6 out of 24 Rich cells; neither new line has a fixed width hint, and both are marked wrapping. The effect is 44 Rich cells; the fallback is 41 cells plus the opaque argument. Rich measures static text and does not prove native wrapping, shaping or mixed-script paint. The probe exercised real Hindi consent-text assembly through ICU, not native UI, real delivery, server authorization, or release QA. No MT or translation service was used.

An initial probe that included whole history timed out at 40 s; an early scoped invocation timed out at 25 s. Their stdout is partial, not validation proof. The later scoped probe completed successfully. A first resume verification printed the expected hashes but its inline row-count command failed on Python quoting; the corrected, bounded read-only freeze check then exited 0. No whole-history rerun or ledger command was performed on resume.

The sanctioned create-only `evidence` tool is not exposed to this resumed session (`Unknown tool: evidence`), and no sanctioned owned handoff was identified in the brief or existing scratch. Canonical creation is blocked; the worktree and ledger were left untouched.
