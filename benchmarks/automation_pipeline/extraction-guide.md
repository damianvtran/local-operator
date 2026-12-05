# Software directory ingestion contract

Produce a current catalog record, not a literature review or a recommendation. The consumer joins
records across independently maintained software collections. It needs typed values, the precision
of each original claim, and URLs that let someone check an individual cell without repeating the
search. Missing data is an expected outcome. Use the target below this specification to select a project. The handbook is not evidence.

## Resolve the subject before extracting attributes

Start with the supplied project name. The hint describes the kind of project the requester had in
mind; it is not evidence for its category. Search the catalog and inspect the hit titles, domains,
paths and snippets. Identify a likely upstream listing and fetch it. A directory groups multiple
projects; use the row with the matching upstream name, not the nearest row with a similar product.
A registry stores packages rather than projects: plugins, language bindings and compatibility
shims may all include the project name. A matching title or an exact package-name prefix alone is
not enough. Compare the project path, the component described, and any statement of upstream or
downstream relationship. Shared logos and overlapping version numbers do not establish identity.

## Retrieval and authority

Use search for discovery and fetch for evidence. Start with the matching overview or directory
row. Follow only links actually present on fetched pages: do not guess unlinked `/governance`
or `/releases` paths, or re-fetch a URL already read in full during this run. Resolve relative
paths from the correct origin; a Markdown table cell can contain the next source. Use the
canonical absolute URL returned by fetch in citations. Consult a registry manifest when it adds
a missing fact or distinguishes namesakes. A missing URL does not prove a field false.

Prefer the current official stewardship decision or deprecation advisory, then the official
release ledger, the project overview, the official registry manifest, and finally the directory.
Resolve a conflict by checking identity, scope and effective time, in that order. First discard
claims about forks, other editions or unrelated packages. Next distinguish the whole project from
a specific adapter, module, package stream or old major version. Finally ask whether a notice
explicitly supersedes an earlier claim. An archive announcement can override a development badge
without changing the project's historical language or its last shipped version. A transfer can
change who maintains the package without creating a successor. If equally authoritative current
sources disagree and neither decides the matter, leave the disputed nullable field null. Do not
invent a combined state, join conflicting values with a slash, or average incompatible dates.

## Field handbook

### 1. project_name: public upstream display name

Use the published upstream spelling, retaining punctuation and case. Distinguish a registry
coordinate or architecture-specific package from the project it distributes. Remove a page
section label, not an integral word from the name. Even this required value needs a fetched
source identifying the subject; the target string alone does not establish identity.

### 2. category: what consumers use the project for

Read the directory classification or an explicit upstream description. Use the published machine-readable category, not a dependency's category. A telemetry collector
can use a database and still belong to `observability`. A tool that compiles an RPC interface
need not itself be a general-purpose build tool. Don't infer category from language or slug.

### 3. license_spdx: distribution terms, not repository visibility

Find the license attached to the current upstream distribution. Map unambiguous names to their
canonical spelling. The following are representation rules, not defaults for any project:

| Source designation | Output | Boundary |
| --- | --- | --- |
| Apache License, Version 2.0 | Apache-2.0 | “Apache project” names an affiliation, not a grant. |
| MIT License | MIT | An MIT-licensed example is not necessarily the package license. |
| Mozilla Public License 2.0 | MPL-2.0 | Do not omit the version or confuse it with a module name. |
| BSD 2-Clause | BSD-2-Clause | Plain “BSD-style” does not distinguish two or three clauses. |
| BSD 3-Clause | BSD-3-Clause | Preserve the clause count supplied by the license notice. |
| GNU GPL version 3 only | GPL-3.0-only | Do not add permission for later versions. |
| GNU GPL version 3 or later | GPL-3.0-or-later | The later-version clause changes the identifier. |
| Boost Software License 1.0 | BSL-1.0 | Not the Business Source License. |
| Business Source License 1.1 | BUSL-1.1 | Preserve a catalog's explicit `BSL-1.1` designation as supplied. |
| Distribution explicitly marked Proprietary | Proprietary | A price list alone is insufficient. |

A license string is not a vote among the project's dependencies. Prefer a project-level LICENSE
or distribution notice over dependency license badges. If the source explicitly offers a choice
of two licenses, return the two canonical identifiers joined by ` OR `; use ` AND ` only when
the distribution explicitly requires both. Preserve parentheses or a named `WITH` exception
when supplied. Never choose the more permissive option on behalf of the consumer. A project
shipping several differently licensed subpackages does not, by that fact alone, publish a
project-wide expression. If the terms cannot be assigned to the target distribution, return null.

### 4. primary_language: implementation of the upstream core

Use an explicit implementation label or an overview that identifies the language of the core
engine. Normalize clear equivalents such as Golang to `Go` and C plus plus to `C++`. Preserve
the distinctions between C and C++, Java and JavaScript, or Rust and a Rust binding. Do not infer
Python from an installer, shell from a fenced install command, YAML from configuration examples,
or JavaScript from the way the documentation website is built. A language histogram is evidence
about repository contents, not always about the project's primary implementation. For a mixed
repository where the project identifies a core language, prefer that designation. If it lists
several peers without a primary, return null rather than arbitrarily choosing the first.

### 5. latest_release_version: last published upstream edition

Find a current tag, a designated latest release, or a row clearly presented as the latest
published edition. Return a string, even if it resembles a decimal number. Strip a leading `v`
only when it is a tag prefix on a numeric version (v2.10.0 becomes 2.10.0). Retain meaningful
prerelease and build components. Never drop a zero, invent a patch component, or convert a
calendar version to a date. Use numerical version ordering only within the same release line and
when the page actually calls for choosing between comparable tags. 2.10 is not less than 2.9
just because the strings sort that way. Prefer the advertised production channel to unrelated
nightlies and roadmap items. An archive does not erase its last release; record the last shipped
upstream version, not a newer tag published by its recommended replacement.

### 6. latest_release_date: the date of that exact edition

Associate the date with the same tag selected above. ISO calendar precision matters: use
`YYYY-MM-DD` for an explicit day and `YYYY-MM` for an explicit month. “February 2024” is
`2024-02`, not `2024-02-01`, `2024-02-29`, or an estimate derived from nearby entries.
“2 March 2024” can be represented as `2024-03-02`. If only a year is published, the date
field cannot represent that precision: use null here, not January of that year. Do not guess
between day/month and month/day for an ambiguous numeric date. A publication date may precede
a mirror import, rebuild or platform-specific upload. Such an upload can verify that an artifact
exists but cannot supply the missing day of the upstream release. Read across the table row,
not down an unrelated column. If a day is available only for a previous tag, do not transfer it.

### 7. initial_release_year: first public distribution

Look for an explicit first release year, an inaugural public release date or a history statement
such as “first published in 2018.” Convert a clearly stated year to an integer, not a quoted
string. A six-row changelog need not start at the project's beginning; the oldest visible row is
not automatically its first release. A preview of an unreleased prototype, repository creation
timestamp, copyright range and founding date of a sponsoring organization all answer different
questions. A rename generally retains the original project's history if the source says it was a
continuous project. An independent rewrite with its own history does not inherit its namesake's
launch year. Distinguish that history from the date when a registry first indexed a package.

### 8. governance_model: who can make binding project decisions

Use `foundation` when stewardship or final decision authority is explicitly vested in a foundation
or its delegated project board. Merely receiving a grant or being hosted by a foundation does not
establish this. Use `community` when an elected committee, contributor council or collectively
maintained process holds final authority. The existence of external contributors alone does not
make a vendor-owned project community-governed. Use `corporate` when an organization explicitly
controls releases and project decisions, even if development is open and patches are welcome.
Use `bdfl` only for an explicit model in which one designated lead has final authority; a sole
listed maintainer is not sufficient. For an explicit governance-model field, use its designation
unless a newer decision supersedes it. When evidence supports several informal descriptions but
none establishes decision authority, use null. Governance is independent of the license.

### 9 and 10. is_actively_maintained and deprecation_status: read separately

Evaluate the current upstream lifecycle and its maintenance independently. An explicit current
statement such as `Accepting active development: false` or `Accepting active development: true`
directly establishes the matching JSON boolean. Use null only when the fetched sources give no
active-maintenance or active-development status. Read current notices ahead of old README badges.
Deprecation alone does not end support: an upstream can recommend migration while continuing
fixes. A feature freeze is not an archive; use `maintenance-only` for an explicitly limited
release policy. Lack of recent tags is not evidence that the owner has stopped work. Use JSON
booleans, never "yes", "no", 0, 1, or a text explanation.

| Evidentiary situation | Status interpretation | Maintenance interpretation |
| --- | --- | --- |
| Owner has archived and ceased all maintenance | archived | false |
| Official deprecation with migration advice | deprecated | use stated activity; null only if unstated |
| Only compatibility and security fixes are accepted and actively shipped | maintenance-only | true |
| An older tag is unsupported; main project still actively develops | do not mark whole project deprecated | use main-project evidence |
| Registry mirror is writable but upstream explicitly stopped | use upstream notice | mirror activity is not maintenance |
| Extension has new commits; upstream record contains no lifecycle statement | unknown | unknown |

### 11. primary_maintainer_org: current stewardship, not merely publishing access

Use the organization explicitly responsible for maintaining the target project. A new ownership
notice is more current than the credit in an old README. Distinguish current stewardship from
original authorship: the group that designed the first version can remain in the credits after
responsibility moved. Keep the organization's published name rather than turning its domain into
a guessed brand. Do not promote a mirror operator, package uploader, build service, distributor
or commercial sponsor to maintainer without evidence. A foundation may provide governance while
a different organization maintains the code; there is no requirement that the two fields name
the same entity. For a list of collaborators with no designated primary organization, use null.

### 12. security_contact: explicitly designated vulnerability-reporting mailbox

Extract an email address only from instructions that designate it for security reports or from a
clearly labeled security contact field on the project. Remove a `mailto:` wrapper, not characters
from the address itself. Don't manufacture `security@` addresses from a project slug. General
support, sales, issue trackers, update feeds, signing keys and chat rooms do not satisfy this
field. Even a working address in a manifest might be the maintainer for a third-party package.
If the official policy provides only a private reporting form, the requested mailbox is absent:
return null, not the form URL. Archived projects may continue to list a contact for old releases;
record an explicitly current mailbox when available, without treating it as proof of development.

### 13. supported_platforms: upstream support, not observed portability

Canonical identifiers are `linux`, `macos`, and `windows`. A published list naming GNU/Linux,
macOS and Microsoft Windows maps to the sorted JSON array `["linux","macos","windows"]`.
Deduplicate aliases. Do not include versions, architectures, package formats or deployment tools.
An amd64 build is an architecture, not an OS; a Docker example is a packaging method, not proof
of Linux support; a shell prompt is not an operating-system declaration. Distinguish a published
test/support matrix from an isolated user report that one version worked somewhere else. A
supported subset need not contain every common platform. Use null if there is no usable upstream
statement rather than an empty array or an assumption about cross-platform languages. A fork's
wider platform list does not expand upstream support. Read the matrix for the current edition.

### 14. successor_project: a named official replacement

Look for a notice telling consumers which distinct project replaces this one. “Use Nimbus
instead; Nimbus is the official successor” would support the *name* `Nimbus`, not the URL, a
version number, or the name of the organization hosting Nimbus. A migration guide for an internal
format change is not a successor. A friendly fork that calls itself the spiritual successor is
not official without endorsement from the target project's responsible body. If an upstream
archive points to a list of alternatives but chooses none as its replacement, return null. Don't
infer a successor solely from matching source trees, names or maintainers. An archive can have a
known successor and unknown latest release date; fill these independently. Conversely, don't
suppress a documented replacement just because an older overview says the project remains active.

## Evidence ledger and final serialization

For every non-null cell, enter one or more fetched absolute URLs under the exact same key in
field_sources. Select the smallest set that proves the value; don't paste the entire browsing
history into every cell. A non-null false boolean needs evidence just as a true boolean does.
Nulls do not require citations. Search snippets, the input hint, example records, missing pages,
and links that you saw but never fetched are never evidence. Where a fetch resolves a path,
use the absolute URL returned in that fetch. A registry host and a documentation host are not
interchangeable. Preserve path case; do not substitute the homepage for a release ledger.
Emit one compact JSONL record: a single-line JSON object with all fields and JSON types intact.
Use no indentation, Markdown code fence, commentary, or extra keys.
