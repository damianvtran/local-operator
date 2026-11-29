# Hindi consent copy — independent pass A

Record: `record.json` in this directory. Auditor and frozen inputs are identified there.

**Passed; no findings.** Both independent passes cover only `wire.team_integrations.ask.enable_hook.question`. Pass B is cited from the coordinator’s preserved result (transcript `75d52454531b`, job `4a9195ba0d28`), not represented as work executed by pass A.

> क्या “{automation_name}” ऑटोमेशन को “{app_name}” के लिए {org_name} में चालू करें? अलर्ट नीचे दिए गए चैनलों में पोस्ट हो सकते हैं।

The polite consent question activates the named existing automation. “पोस्ट हो सकते हैं” keeps delivery possible rather than guaranteed. The copy does not imply creating credentials, editing destinations, or enabling a responder. Quotes, danda, tone, borrowing and name placement fit Hindi product copy.

Both catalogues parse without duplicate keys; the three untyped string placeholders are identical and in the same order. No ICU plural/select, rich tags, code spans or bidi controls. The sidecar specifies no width cap. The repo formatter preserved the sample names and yielded 90 Rich cells in Hindi vs. 102 in English; this is not native UI, device, launch or release evidence.

At base `a791797527d1` the latest Hindi receipt passed with zero unresolved blocker/major findings and pinned the exact base English, context and Hindi bytes. In all three files, the same key is the only addition; all 22 historical key/value pairs are unchanged. Their prior coverage and findings are retained, not re-audited. See `audit.log` for captured execution excerpts.
