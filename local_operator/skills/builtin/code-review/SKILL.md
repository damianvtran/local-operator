---
name: code-review
description: "Reviewing code for defects: diff-first reading, severity classification, evidence over inference, finding caps, and terminal verdicts. Use when reviewing a diff, PR, or patch, or auditing someone else's work."
---

# Code review

The same practice for any agent: reviewing a diff, a patch, or another agent's work.

## Read the diff first

- `git diff <base>..<head>` (or the PR's diff) IS the review. Read the tree only where the diff raises a question you can state.
- Open a file when you can name the question it answers; re-reading files you already read is waste.
- Review what changed plus what it touches: callers, shared state, and the tests near the change.

## Judge against the request

- Review the change against the operator's request, intent, acceptance criteria and non-goals the brief carries. If the brief lacks the request, ask once or state your assumed scope at the top of the round.
- Pre-existing defects the diff neither introduced nor worsened are listed as `out of scope — pre-existing` and never gate. Do not propose redesigns or features the request did not ask for.
- Collaborative tone: state the problem, the evidence and a suggested fix; acknowledge what works in a line. No retraction or correction theatre; settle disagreement once, with evidence.

## Classify every finding

| Severity | Means |
|---|---|
| BLOCKER | Wrong, unsafe, or loses data. Ship it and something breaks. |
| MAJOR | A real defect or missing case that will bite, but not stop-ship. |
| MINOR | Correctness-preserving improvement. |
| NIT | Style, naming, wording. |

- Caps: at most 5 MINOR and 5 NIT per round, the highest-value ones. A long tail of nits buries the blockers and costs a remediation round to answer.
- Severity is about consequence, not effort to fix. Do not inflate; do not deflate to avoid an awkward round.

## Evidence over inference

- Every finding carries a location: file, line, and the code path. Without one it is a lead, not a finding, and a lead is never posted as BLOCKER/MAJOR.
- Reproduce cheaply where possible: the targeted test, the query, a tiny probe. A finding you reproduced outranks one you reasoned to.
- Where you cite a number or status, derive it or name its source. A value read from a summary is a lead.
- Say plainly when nothing blocks. Padding a report to look thorough is a failure mode; so is agreeing to be agreeable.

## Remediation rounds (round 2 and later)

- Rounds are waves, not pushes: wave 1 is the full review of the first pushed
  head, every applicable stream on it; wave 2 is the same stream re-checking
  only the remediation delta (`<prev>..<head>`) plus its prior FAILs. A head
  that moves after wave 2 gets a delta check from the same reviewer stream,
  recorded as a later pass of round 2 — `### Agent review — round 2 (delta
  check)` — never a new round number.
- Scope to the delta: `git diff <previous_reviewed_head>..<current_head>`. Verify the fixes; do not re-audit unchanged, previously approved files.
- No new out-of-scope findings; note them as follow-ups instead.
- A fix that unexpectedly touches more is in scope again: check its blast radius.
- A genuine late BLOCKER/MAJOR with a reproduced code path stays admissible;
  delta scope is not a waiver for correctness, security or regression risk.
- Collect all initial review streams before ONE batched remediation round,
  defaulting to ONE commit; never per-finding commit/review cycles.
- A clean stream whose surface the delta misses is retained, not re-run; a
  test-only, CI-fix or comment-only commit after clean rounds gets at most a
  delta code check. See `guide://delivery`.

## Verdict

- Post rounds only for pushed heads, one comment per stream per round; no `re-pin`/`addendum` comments. A later commit is a **delta check** of the same round, recorded as a later pass — `### Agent review — round 2 (delta check)` — so the round number stays the wave count (never a new round number past wave 2); its scope stays `Scope: <prev-head>..<head>`. Amend your own round only for provenance or typo fixes, before any remediation reply, and never change its `Scope:`.
- End with a terminal verdict: with no BLOCKER and no MAJOR left, the verdict is `clean` and you state the round is terminal; remaining minors and nits are follow-ups, not a reason for another round.
- Language is precise: "blocked on X", "clean with follow-ups". Never "LGTM" with no checks behind it.

## Red flags

- Reviewing the tree instead of the diff.
- Speculative findings ("there might be a race") with no code path named.
- Silent scope creep into unrelated code.
- Style preferences dressed as defects.
- A finding the author cannot act on because it names no change.
