---
name: code-requests
description: "When to use the code_requests tool versus gh/glab for PR/MR state, review rounds, CI and freshness."
---

# Code requests (PRs and MRs) of a session

The `code_requests` tool answers "which pull requests and merge requests did
**this conversation** touch, and where is each one up to?" — including the
review-round convention this fleet merges by. Prefer it over ad-hoc `gh`/`glab`
calls **when the question is about this session's work or about review rounds**:

* `list` — the session's rows: relations (`opened`, `acted`, `mentioned`,
  `unknown`, `inherited`), states and links. No network.
* `show {ref}` — one row in full: state, CI, per-lane review rounds (round,
  state, freshness vs the current head, verdict), and quoted excerpts of the
  convention comments. `ref` can be any PR/MR URL or qualified ref
  (`owner/repo#123`, `group/project!45`), including one this session never saw.

Reach for `gh`/`glab` directly when you need something the tool does not carry —
a diff, a file, an action (comment, merge, push) — or when no `code_requests`
tool is present.

## What it reads, and the review-round convention

The tool parses the comment convention this team merges by:

`### Agent review — round N`, `### Design review — round N`,
`### QA report — round N`, `### UX review — round N` (and
`### … remediation — round N`), with `Reviewer:`/`Scope:`/`Head:`/`Verdict:`
fields in the first lines. Lane states: *awaiting review*, *findings open*,
*remediation posted*, *clean*, *terminal*, *reviewed — verdict not stated*;
freshness is a prefix match of the reviewed SHA against the current head —
`fresh`, `stale` (both SHAs are shown) or `unknown`, and **unknown is never
guessed at**. A verdict that cannot be classified is reported as unstated, not
invented. Comment author is never used to judge independence (the account is
shared — the `Reviewer:` text is, and is reported verbatim).

A review lane shows its newest round, how many rounds it has used and how many
review passes it has: the round number is the wave count (guide://delivery), so
a later pass at the same round number — `### Agent review — round 2 (delta
check)` — is a delta check of that wave recorded as a later pass, not a new
wave. Remediation comments are not review passes. More than two rounds is
labelled `over the 2-wave budget`; a lane with one round and one pass prints
neither count.

## Supported hosts

| Host | Fetch |
|---|---|
| GitHub (github.com + GitHub Enterprise) | full |
| GitLab (gitlab.com + self-hosted) | full |
| Gitea/Forgejo/Codeberg, Bitbucket, Azure DevOps, Gerrit | detect-and-link (the row exists and opens; no state) |

Rows without a usable login degrade to link-only with the sign-in remedy
(`gh auth login` / `glab auth login`); a rejected or missing credential is
never an error wall. Data is cache-backed and revalidated conditionally, so a
revealed `stale` marker means the forge could not be refreshed this pass —
read it as "last known", not as "current".

While a row's first state read is still in flight the row shows a loading
state and no remedy; the sign-in remedy appears only once a read has resolved
without a usable login.

## Release copy is separate from gate evidence

The review-round comments above are internal engineering evidence, not public
release copy. When releasing this repository, `AGENTS.md` owns the release
procedure and `.github/RELEASE_NOTES_TEMPLATE.md` owns the public-copy format.
Use that template for both the claim/bump PR's public-notes section and the
publication file; do not copy review/QA/design narratives or CI counts into
release notes consumed by update cards.

## Tracking and monitoring

Rows are derived from the session's own activity as it happens: opening,
commenting, pushing, merging, reviewing. You can be told when something moves:
arm `monitor(code_requests show <ref>)` — a scheduled check of the read-only
tool — instead of polling by hand.
