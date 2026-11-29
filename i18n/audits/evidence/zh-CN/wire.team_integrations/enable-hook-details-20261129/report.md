# Core #4679 — zh-CN activation details, Pass A

Record: `i18n/audits/evidence/zh-CN/wire.team_integrations/enable-hook-details-20261129/record.json`. This is Pass A's report (audit notes, not an execution log).

**Passed; no findings at any severity, including 0 unresolved BLOCKER/MAJOR.** This is an independent native re-audit of the two additions to `wire.team_integrations`, not a fresh review of 23 inherited strings.

- Pass A: `activation-r2-audit-a-zh-CN`, session `42c68c29f81c`, actual `openai/gpt-6.2-sol` from runtime metadata, no fallback observed.
- Independent Pass B: `activation-r2-audit-b-zh-CN`, job `30ba905d7727`, session `f6bbd127aedf`, actual `openai/gpt-6.2-sol`; passed the same frozen inputs with zero unresolved BLOCKER/MAJOR. The manager verified the binding, and Pass B's completed verdict was read only after Pass A was finalized.
- Translator: session `b3a09a95d6d8`, actual `openai/gpt-6.2-sol`, manager-confirmed. Translator agent label was not supplied.

## Mechanical and semantic review

Repo catalogue validator: 0 problems. Independent strict JSON, exact key and placeholder name/type/count checks covered all 25. No plural/select branches or altered tags, literals or code; zh-CN CLDR plural categories therefore not applicable.

- `wire.team_integrations.ask.enable_hook.effect` — `只会启用这项自动化，不会更改投递目标或凭据。`
  Idiomatic activation-only consent; delivery destinations and credentials stay the same. Does not imply a separate route, fallback, credential or responder change. No arguments; width 44 cells.
- `wire.team_integrations.ask.enable_hook.fallback` — `告警未匹配到规则时的备用频道：{channel}。`
  Natural zh-CN; alert matches no configured routing rule, not delivery failure. One opaque simple {channel}; actual host assembly and ICU samples preserved canonical #name [id] or rendered 无 for absent fallback. Latin, CJK and mixed-direction/tag-like samples are logical-order text, not native bidi evidence. Static prose width 32 cells; none form 34 cells.

## Frozen inputs and carry-forward

HEAD `aa3c8837988de9178deb68625b5ff6c6210a6fb1`. The effective prior passing receipt binds the baseline English, context and zh-CN bytes. Deleting exactly the two inserted members restores all three baseline files byte-for-byte. All 23 inherited values, including the approval question and its context, are unchanged. Current and historical input hashes are recorded in `record.json`.

The prior suffix is **2 rows**, history SHA-256 `61b4a15fc73917b411233c65c6a5e32d6ea5b20e3ead26da54ac48b5011cea6e`, file SHA-256 `06168b47c537e8a1db81fe9ab4c540ca5edd83117ef11d9e7a38e6843e5ecd8a`. The single-row `receipt.json` is prepared, not appended.

## Execution and limitations

`audit.log` contains Pass A's two preserved execution-output segments, each labelled and hashed; `probe.py.txt` contains the exact independent probe source, not output. The catalogue validator and host plain-text probe exited 0. Canonical label/absence, ICU argument opacity, text order, width and byte stability were probed. The detail lines are intended to wrap; no maxCells/maxChars hints on either. The inherited capped labels measure 4, 10 and 4 cells versus 24. No native visual, wrapping/clipping, bidi shaping, real server or release QA. Initial discovery found no worktree-local .venv (exit 2); both substantive Pass A commands succeeded using the existing repo interpreter. No whole-history validation was rerun.

Pass B's whole-history `ledger.py validate --base HEAD` was killed after 120 seconds (exit -9); targeted `history-sha` succeeded. The incomplete run is not execution evidence of an overall pass and is not included in this Pass A log.
