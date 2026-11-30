---
name: i18n
description: Contribute localized product copy, add message keys or locales, check language fallback and audit eligibility, and verify i18n programme holds.
---

# Localizing product copy

1. Read `docs/I18N.md` in the source checkout for the contributor HOWTO and
   `docs/design/i18n.md` for the accepted contract (§§2, 4, 6). Verify live
   repository state rather than assuming completion from older plans.
2. Key rendered product copy in a small owned namespace with immutable dotted
   keys. Author English source plus role/tone/width/placeholder context sidecars.
   Keep technical/model-facing docs, prompts, machine tokens, and identifiers
   English; migrate English-parsing clients to stable codes before translation.
3. Use generated Python per-key functions and the existing render/envelope path.
   Run `scripts/i18n/generate.py`, `generate.py --check`, and `check.py` with
   the checkout's interpreter and Node. Never hand-edit generated keys or
   `shipped.json` or raise a baseline; lower only touched extracted files with
   `--update PATH`. Core generation also emits/checks the relay type-only
   `local_operator/mobile/web/src/i18n/keys.gen.ts` from the same ICU arguments;
   run each client repo's own i18n scripts for client catalogues.
4. Treat backend `language` as the single source for config, TUI, and connected
   UI settings: explicit config → `LOP_LANG` → OS → `en`, then shipped
   eligibility. Missing namespaces or keys fall back to English **source and
   English formatting/plural rules**.
5. **Single-pass translation & independent audit for routine PRs:** Delegate
   translation only to an LLM translator (`i18n-translator`) and verify with an
   independent `i18n-auditor` (never translate and audit your own work; never
   use an MT service/API). **For routine PR deltas (≤ ~30 new/changed keys),
   translate all target locales in ONE `i18n-translator` pass and audit all
   changed locales in ONE independent `i18n-auditor` pass** — never fan out
   separate per-locale subagents for small PRs (reserve per-locale splits for
   bulk migrations > ~50 keys or bootstrapping a new language).
   - Append audit receipts to `i18n/audit-history/<locale>/<namespace>.json` via
     `scripts/i18n/ledger.py append --receipt <scratch-json> --expected-history-sha <digest> --dry-run/--apply`
     (get the digest with `ledger.py history-sha --locale <locale> --namespace <namespace>`).
     Last row per key wins; never rewrite immutable historical `i18n/ledger.json`
     snapshots. Run `ledger.py export`, `generate.py --check`, and `check.py`.
6. Prove counterfactual guard failures and passing controls in isolated
   fixtures. Exempt only legitimate non-product text with a narrow reason,
   owner, and expiry/removal condition.
7. Preserve the English stable-prefix language preference once per main session
   and subagent spawn; context may override reply language. Setting changes
   affect the next prefix/session, never a cached prefix mid-turn.
