---
name: i18n
description: Contribute localized product copy, add message keys or locales, check language fallback and audit eligibility, and verify i18n programme holds.
---

# Localizing product copy

1. Read `docs/I18N.md` in the source checkout for the contributor HOWTO and
   `docs/design/i18n.md` for the accepted contract (§§2, 4, 6). Re-read primary
   programme PRs before reporting completion; the RFC plan is not shipped status.
   Packaged installs do not bundle those repo docs: fetch/read their source
   revision, do not invent a `guide://` reference for them.
2. Key rendered product copy in a small owned namespace with immutable dotted
   keys. Author English source plus role/tone/width/placeholder context sidecars.
   Keep technical/model-facing docs, prompts, machine tokens and identifiers
   English; migrate English-parsing clients to stable codes before translation.
3. Use generated Python per-key functions and the existing render/envelope path.
   Run `scripts/i18n/generate.py`, `generate.py --check`, and `check.py` with the
   checkout's interpreter and Node. Never hand-edit generated keys/shipped data
   or raise a baseline; lower only touched extracted files with `--update PATH`.
   Core generation also emits/checks the relay type-only
   `local_operator/mobile/web/src/i18n/keys.gen.ts` from the same ICU arguments.
   This is not all-client generation/typechecking; use each client's actual scripts.
4. Treat backend `language` as the single source for config, TUI and connected
   UI settings: explicit config → `LOP_LANG` → OS → `en`, then shipped eligibility.
   Missing namespace/key uses English **source and formatting/plural rules**.
   Recognized `SUPPORTED` is not audited `SHIPPED`; a held locale is no exemption.
5. Delegate translation only to the LLM `i18n-translator` (not a machine
   translation service/API), then to an independent `i18n-auditor`. Record actual
   agent/model identities (including fallback), source hash, native glossary/style
   choices and per-carried-namespace results.
   Require placeholder/CLDR/RTL/pseudo and rendered evidence; high-visibility
   copy needs a second independent audit. Routine PR deltas (≤ ~30 new/changed
   keys) batch that work: one translator pass across all changed locales, then
   one independent consolidated auditor pass across them; per-locale splits are
   for bulk migrations (> ~50 keys) or a new language. Batching changes the
   shape of the work, not what is required: the second audit, per-(locale,
   namespace) receipts and the coverage/evidence gates all stay in full.
   Mechanical green is not native/design sign-off. Do not translate/audit your
   own contribution or erase a failed row.
   Append the audit receipt to `i18n/audit-history/<locale>/<namespace>.json`
   using `scripts/i18n/ledger.py append --receipt <scratch-json>
   --expected-history-sha <digest> --dry-run/--apply` (obtain the digest with
   `ledger.py history-sha --locale <locale> --namespace <namespace>`). Last file
   row per key wins, never timestamps. Preserve failed/stale rows and provenance.
   The immutable marker pins `i18n/ledger.json` and locale shards as historical
   snapshots: never rewrite them. Use `ledger.py export` for current JSON, then
   `generate.py`/`--check` and normal `check.py` for generated/base-aware validation.
   Salvage old branches with explicit detached `import-legacy`, not the old shard
   writer or an integrity bypass. Follow the HOWTO's actual-merge-tree preflight
   when one-time migration overlaps an old-format append. External raw-file
   current-view consumers remain unknown; retained snapshots are not current APIs.
6. Prove counterfactual guard failures and passing controls in isolated fixtures.
   The current Python ratchet blocks only activated scopes; advisory green does
   not prove global enforcement. Exempt only legitimate non-product text with
   narrow reason, owner and expiry/removal condition; owner/expiry are review
   obligations, not automatically validated allowlist fields today.
7. Preserve the English stable-prefix language preference once per main session
   and subagent spawn; context may override the reply language. Setting changes
   affect the next prefix/session, never mutate a cached prefix mid-turn.

## Supported languages (12)

`SUPPORTED_LOCALES` = `en, fr, es, zh-CN, ru, vi, ur, hi, ar, ko, pt, uk`; `en` is
the source, the other 11 are translation targets (`i18n/languages.json`). Style guides
live at `i18n/style-guides/{en,fr,es,zh-CN,ru,vi,ur,hi,ar,ko,pt,uk}.md`; read the
target's guide and `i18n/glossary.md` before writing copy.

| Code | Native name | Dir | Plural categories |
|---|---|---|---|
| `en` | English | ltr | one, other |
| `fr` | Français | ltr | one, many, other |
| `es` | Español | ltr | one, many, other |
| `zh-CN` | 简体中文 | ltr | other |
| `ru` | Русский | ltr | one, few, many, other |
| `vi` | Tiếng Việt | ltr | other |
| `ur` | اردو | **rtl** | one, other |
| `hi` | हिन्दी | ltr | one, other |
| `ar` | العربية | **rtl** | zero, one, two, few, many, other (author all six, non-empty) |
| `ko` | 한국어 | ltr | other |
| `pt` | Português | ltr | one, many, other |
| `uk` | Українська | ltr | one, few, many, other |

Region tags normalize to the language (`pt-BR`/`pt_BR`/`pt-PT` → `pt`, `uk-UA` → `uk`,
`ar-*` → `ar`, `ko-*` → `ko`). RTL is exactly `RTL_LOCALES = {ur, ar}`: web/Electron/RN
mirror both; the TUI keeps LTR layout and applies best-effort per-string bidi
isolation (RLI…PDI, LRI…PDI around Latin tokens; storage order unchanged, no controls
in catalogues; no terminal-shaping claim). Do not hand-insert bidi controls in `ur`/`ar`
values (sole exception: `http(s)://` isolated in LRI…PDI on four mobile `own_tunnel`
keys). Per-locale first pitfalls:

- `ar`: Modern Standard Arabic, gender-neutral address via the suffix `ـك`
  («جلستك»), never «ـكم» or gendered second-person verbs; all six plural arms.
- `ko`: polite 해요체, never `당신`; counters attach with no space (`#개`, `#명`).
- `pt`: Brazilian reference (`você`, not pt-PT forms); never `# de` after a bare numeral.
- `uk`: typographic apostrophe `’` (U+2019), never ASCII `'` (FormatJS treats it as an
  escape); `ru`-style `one/few/many/other` arms.

Manifest `supported` ≠ shipped: a locale becomes selectable only once `shipped.json`
lists it (every carried namespace has a `passed` ledger row for the current English
hash). Newly added languages ship as their complete catalogues and audits land.

**Verify current state, not a snapshot.** At the source revision in question,
read generated `local_operator/i18n/data/shipped.json` and `SECURITY_HELD_LOCALES`
in `scripts/i18n/generate.py` for eligibility. `i18n/coverage-allowance.json`
records reviewed coverage exceptions, not a live census of missing keys. For
actual coverage, run `test_every_missing_key_is_covered_by_the_shrink_only_allowance`
in `tests/unit/i18n/test_language_manifest.py` at that revision. It compares the
catalogues with recorded debt and rejects unlisted missing keys, stale entries,
and unknown pairs. A pass can coexist with recorded exceptions.

Eligibility is not namespace completeness: translation and the independent LLM
audit are per namespace; native-speaker review is not a gate for any locale
(operator decision, 2026-10-29). Check caller contracts and any remaining English
pins against current source and `docs/design/backend-originated-strings.md`
(including `wire.errors.sdk_spec`, `wire.errors.sdk_startup`,
`wire.errors.agents` and `wire.errors.desktop`).
Use the HOWTO's primary links and verify the GitHub Release, PyPI publication and
installed generation separately. None of those proves namespace coverage, audit,
or caller-contract completion.
