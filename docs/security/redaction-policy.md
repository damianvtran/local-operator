# Redaction policy

**Owner:** Damian Tran (`@damianvtran`) — the operator of this harness.
**Status:** active.
**Version:** 1, 2026-10-22.
**Applies to:** every surface that runs the credential redactor — the loop's
`redact_tool_result` / `redact_tool_arguments` hooks, `VariableStore.redact`,
`VariableStore.redact_with_report`, `VariableStore.redact_arguments`, the bash
pipe filter, background-job peeks, persisted transcripts, and replayed history.

This is the prose definition of what the redactor treats as a secret. The shape
table in `local_operator/redaction_shapes.py` is the implementation, not the
policy; when the two disagree, this document and its tests are the authority,
and the code is wrong.

## 1. Why this document exists

Two operator reports about this redactor over-firing were each answered with a
narrow rule patch, and the class survived both:

| Report | What was asked | What actually landed | Where it died |
| --- | --- | --- | --- |
| 2026-10-16, session `03b9caa1027e` | Do not mask key names or package/crate names | PR **#2504** fixed one rule (`client-inline-password` anchoring on a filename stem) | Its own PR body deferred the `credential-assignment` strong-name class and the `is_registerable_component` amplifier as "pre-existing and orthogonal". Both are the class the operator reported. |
| 2026-10-18, LOH-28, session `aefe6e48b331` | Identifier fields (project key/name, session title/id, agent/team key/name, skill name) must never be masked | PR **#2628** added identifier-span markers at render sites; PR **#2751** released keywords/identifiers from the argument pass and the registration gate | The fix was scoped to *rendered* identifiers and to the argument pass. A raw `key: <slug>` from an unmarked render site, and a store name after `--secret`, still masked. |
| 2026-10-19, i18n audit, commit `ebb70df3a8` | Read the public catalogue key `wire.slash.credential` to audit its translation | The catalogue was withheld at 51/52 and the commit records "no redaction bypass was used" | There was no sanctioned route for redacted-but-public copy, so an auditor's only options were to work around the control or to stop. |
| 2026-10-28, mobile i18n, `local-operator-mobile` commit `8b384da` | Read `mobile.home.greeting` from the mobile app's own catalogue to audit the translation | Refused: the app's `src/i18n/` tree had no recognised identity, and the sentence named the **UI** repository, so the mobile checkout's own committed copy was unreachable | The identity list was written when there was one consumer checkout, so the second app arrived as "which repository may serve this path" — answered in §4 by binding each consumer root to the app that ships it, not by a path rule (**#3122**). |

The common cause is not a regex. It is that the policy had **no owner, no prose
definition and no negative-test table**, so every report became an instance fix
and every fix was free to widen again. This document, its owner and
`tests/unit/secrets/test_redaction_policy.py` are the missing amendment path.

## 2. Definitions

### 2.1 A secret

A secret is a **value**, not the name of a value. The following are secrets and
are masked wherever they appear on a model-visible surface:

* credential values: passwords, passphrases, API keys, access/refresh tokens,
  session cookies, private keys and key material;
* the password/userinfo of a connection string (DSN), a bearer/basic
  authorization header, and an issuer-prefixed token (`ghp_`, `glpat-`,
  `sk-`, `xoxb-`, …);
* any value the session was explicitly told is secret: stored credentials,
  broker-delivered values, and values registered by a shape hit;
* a value in a credential position that carries **value evidence** — issuer
  prefix, entropy, a key header, a DSN structure, or a known stored value.
* every value under `data:`/`stringData:` of a Kubernetes object whose own
  `kind` is `Secret` (YAML or JSON, `List` items, the escaped copy in a
  `last-applied-configuration` annotation, and Go's `map[… data:map[K:V …]
  kind:Secret …]` rendering that `kubectl -o go-template` prints on a
  template error). The object declares them secret;
  key names, `metadata` and every other field stay readable, and a `ConfigMap`
  is never touched by this rule — also when it shares one output with a Secret
  and no `---` (an object ends at its next `apiVersion` or a repeated key).
  Lines carrying the `read` tool's ` 9| ` gutter are read after the gutter.
  Template and reference expressions (`{{ … }}`, a whole `${…}` or `$(…)`) are
  code, not values, and stay readable;
* an **encoded spelling** of a credential: a base64/base64url, hex, `%xx`, or
  JSON-escaped (`\/`, `\uXXXX`) token is masked whole when its DECODING is
  masked by the rules above (a DSN with an inline password, a PEM key,
  service-account JSON, a docker `auth`, a vendor token…). Decoding alone is
  not evidence: a token that decodes to ordinary text, a digest, a SHA or binary
  keeps its bytes. Nesting is followed two levels deep (a docker config inside
  a Secret);
* a service-account key's `private_key_id`. Its `client_email` and
  `project_id` are identifiers and stay readable.
* in a URL the **browser tool** reports (page URL, page title — which echoes
  the URL on an untitled page — and every other string of the same result),
  the VALUE of a sign-in callback parameter, in the query AND in a `k=v&k=v`
  fragment: `access_token`, `id_token`, `refresh_token`, `logout_token`,
  `client_secret`, `client_assertion`, `assertion`, `SAMLResponse`, `SAMLart`,
  `code_verifier`, `interaction_code` (Okta IDX), `oauth_token`,
  `oauth_verifier`, `token`, `password`,
  `passwd`, `secret`, `sig`, `signature` in any URL; and `code`, `state`,
  `nonce`, `session_state` only on a callback-shaped URL (one of the former, or
  a `code` of 16+ characters beside `session_state`/`iss`/`client_info`,
  beside an opaque `state` — 8+ characters, not letters only — beside
  GitHub's install-time `setup_action`, on a loopback host exactly
  `127.0.0.1`/`[::1]`/`localhost` (RFC 8252 §7.3 native-app redirect, any
  port), or under a sign-in path segment). Only BEARER values (the always-sensitive names and a
  callback `code`) that pass the shared promotion gate
  (`is_registerable_component`; no ordinary word, DNS name, path or origin)
  are scrubbed as exact strings (and their percent-decoded spelling, 8+
  characters) from the rest of that result, and those of 12+ characters are
  registered session-wide; `state`/`nonce`/`session_state` and gate-refused
  values are masked inside their URL only, so a return path, route name or
  host in a `state` never becomes a session-wide mask. Key names, scheme, host, path and every other parameter
  (`scope`, `prompt`, `RelayState`, `redirect_uri`) stay byte-identical;
  `?code=US&state=CA`, `?code=SUMMERSALE2026PROMO&state=CA`, `?state=closed` and a URL with none of these names are
  untouched (`local_operator/callback_url_redaction.py`, applied in
  `execute_browser`).
* inside a JSON string that is itself JSON (`aws secretsmanager
  get-secret-value`'s `SecretString`), the same rules as above apply to the
  decoded JSON — no new keywords; a string that is a command or code is not
  read this way.
* a value a Terraform plan JSON (`terraform show -json`, Terraform Cloud's
  `/plans/<id>/json-output`) itself marks sensitive: `before_sensitive`/
  `after_sensitive` leaves, `sensitive_values`, a sensitive output, and an
  input variable whose configuration declares `sensitive: true`, and an
  input variable whose NAME is a credential name (`is_credential_name`: an
  HCP variable set marked sensitive is not declared so in the configuration,
  so the plan prints it with no marker). The `read` gutter is stripped for the
  parse and restored. Keys,
  resource addresses, types, names and every unmarked value stay readable; a
  plan that does not parse whole (truncated) is left to the plaintext rules.
* a value whose credential NAME sits one step away: the sibling `key`/`name`
  field of a `{"key": NAME, "value": V}` object (HCP Terraform vars API,
  GitLab CI variables API, Kubernetes `env:` entries, generic key/value
  arrays) or the parent key of `{NAME: {"value": V}}`, in JSON (minified,
  pretty, `read` gutter) and YAML. The name is judged by `is_credential_name`
  and the value by the assignment rule's own value proof (a value with
  whitespace is prose, as it is for `NAME=V`); only `V` is masked, in place
  and unregistered. A URL value stays with the DSN/URL rules (they
  keep user and host).
* `is_credential_name` reads a name without its trailing environment
  qualifiers (`_PROD`, `_PRODUCTION`, `_DEV`, `_STAGING`, `_STG`, `_QA`,
  `_TEST`, `_LIVE`, `_SANDBOX`, numeric suffixes), and recognises
  `…_SERVICE_ACCOUNT_JSON`, `…_CREDENTIALS_JSON` and a Slack/Discord/Teams
  `…_WEBHOOK_URL` (whose URL is masked whole). A generic `*_URL` or `*_JSON`
  is not a credential name.
* a Minerva application key: `mrva-[qa-](live|dev)-` plus 32 or more
  base64url characters (the bare prefix stays readable).

### 2.2 Not a secret

The following are **never** masked and never registered into the session-wide
redaction set, even when they sit next to a credential word:

* **Key names and entry names** — `OPENAI_API_KEY`, `GITHUB_TOKEN`,
  `MINERVA_UI_NPROD_USERNAME`, `wire.slash.credential`, a store entry after
  `--secret` when it has name structure (dotted, hyphenated, or the store's
  caps/underscore spelling). A name is a reference; a reference must stay
  readable or the lookup cannot be written. A single lowercase word after
  `--secret` remains masked (§6).
* **Package, crate and module names** — `minerva-core-engine`,
  `mda-category-sources`, `local-operator`, `cargo test -p …`,
  `pip install …`.
* **Public catalogue keys and copy** — everything under
  `local_operator/i18n/catalogues/**`, `local_operator/i18n/keys/**`,
  `local_operator/mobile/web/src/i18n/keys.gen.ts` and
  `bundled.gen.ts`. These strings are shipped to every user; they are not
  secret by construction.
* **Documentation, help text and release notes** — prose that *describes*
  credentials, including the guard's own source and test corpus. An **actual
  credential pasted into prose** is still a secret: this bullet is about the
  words, not a value that happens to sit in a document.
* **Identifiers and slugs at their render sites** — project keys, session ids,
  agent/team keys, skill names, DNS-1123 object names, file paths, dotted key
  paths. A renderer that knows a field is an identifier wraps it in
  `VariableStore.identifier_span` (LOH-28); a raw `key: <long phrase>` is not
  that route and stays masked (§6).
* **Placeholders and references** — `${TOKEN}`, `$GITHUB_TOKEN`, `<password>`,
  `%s`, `{{ … }}`, `changeme`, `your-token-here`.
* **Explicitly fake test values** — fixtures labelled as fake in their own
  source, and the existing credential-shape corpus.

### 2.3 The boundary

A **name-shaped value in a credential position** is read as a name when it
carries name structure and no value evidence. "Name structure" is DNS-1123 or
store grammar: a dotted/path identifier (`wire.slash.credential`,
`auth-svc.cluster.local`), a multi-segment hyphen identifier with no digits
(`mda-internal-contribution-delivery`), or the store's caps/underscore spelling
(`OPENAI_API_KEY`). A **strong** credential name (`SECRET_KEY`, `DB_PASSWORD`,
`token:`) keeps its mask for a value with no name structure. A weak name
(`key:`) releases only the base readable-phrase class up to 32 characters; a
longer raw phrase is ambiguous and stays masked. Identifier **fields** are
released by the render-site span (`VariableStore.identifier_span`), not by
label strength — that is the LOH-28 contract and the reason a raw
`key: <long phrase>` remains a keep-masking control.

`--secret` is the one flag whose argument is a store **entry name**, not a
value (`secrets/cli.py`'s `NAME[=VAR]` metavar). Its argument is therefore
released when it has name structure: a dotted or hyphenated DNS-1123 name with
no digits, or the store's caps/underscore spelling. A single lowercase word or
a digit-bearing hyphenated token after `--secret` stays masked (§6), and
`--password`, `--token` and `--api-key` bind values and keep masking.

## 3. The rule

1. A **value** is masked when it is a secret by §2.1.
2. A **name** is never masked and never registered, even when a shape rule
   matched it. Registration is the amplifier: one false hit rewrites every later
   occurrence in the session, including the model's own tool arguments.
3. A stream that cannot read the redaction sink must **refuse to emit**, not
   emit unfiltered bytes. `_REDACTION_SEAM_BROKEN` in
   `local_operator/tools/builtin.py` is that control and this policy does not
   weaken it for any route.
4. The sanctioned public-copy route (§4) is the only place a result may reach
   the model without the normal result pass. It is keyed to the tool identity
   `read_public_copy`, never to an argument a caller supplies.
5. **Ordinary words are never promoted.** A value a shape rule matched that is
   an ordinary word or a plain identifier built from them — ASCII letters in one
   case (`internal`, `Staging`, `READONLY`), or lowercase words joined by `-`/`_`,
   at most 16 characters — is masked **in place** where the rule saw it and is
   never registered into the session-wide set (`is_ordinary_word_value` in
   `redaction_shapes.py`, gated in `is_registerable_component`, for every rule
   label). Why: a promoted word is masked everywhere afterwards, including inside
   identifiers, because the exact-value pass treats `-` as a word boundary.
   minervaai core-svc `d20e5acb` is the incident — `x-alert-disposition-<word>-key`
   was shown with the marker in the middle, the agent copied it into a test rig,
   and the rig sent a 34-byte header name where the client sends 32 (a 401). A
   digit, mixed case inside a part, any other symbol, or more than 16 characters
   is credential character and keeps containment. Values the session **knows**
   are secrets (injected session credentials, broker retrievals via
   `lop secret get`, the eval ledger) are not judged by shape and stay masked
   whatever they look like.
6. **A placeholder never round-trips into a file.** `[redacted]` means "hidden from
   your view; the original is unavailable". `write` and `edit` refuse content
   that would ADD `[redacted]` markers the target file does not already contain
   (a count comparison against the file's current bytes, so docs and fixtures
   that already hold the marker stay editable). The refusal tells the agent to
   reference a secret via env/`lop secret get`, copy ordinary text from its
   source with `sed`/`cp`, or spell a deliberate marker without the literal.
   `bash` is never refused for it: a command that writes the literal marker to
   a file gets one steering line in its result (`_bash_marker_write_steer`).

## 4. Sanctioned read path for redacted-but-public copy

`read_public_copy` (in `local_operator/tools/public_copy.py`) is the deliberate,
narrow route for §2.2 public copy that the shape pass would otherwise mask. It
is **not** a redaction toggle:

* It opens only these roots: `local_operator/i18n/catalogues/*/*.json`,
  `local_operator/i18n/keys/*.py`,
  `local_operator/mobile/web/src/i18n/keys.gen.ts`,
  `local_operator/mobile/web/src/i18n/bundled.gen.ts`, and — in the consumer
  checkouts — `src/i18n/catalogues/*/*.json` plus the generated map that app
  ships: `src/i18n/keys.gen.ts` in the companion UI checkout,
  `src/i18n/catalogue.gen.ts` in the companion mobile checkout.
  The consumer repositories are separate checkouts, but their committed product
  copy is equally public, so an auditor must be able to read a catalogue key
  where it lives. There is no directory rule and no extension rule for any
  checkout; adding a root is an amendment under §5, and the commit-clean/`HEAD`-blob
  and audit-record requirements below apply identically in all three.
* `repo_root` is an optional per-call checkout selector. Omitted or null keeps
  the session's cwd as the root; selecting a root changes neither session cwd nor
  configuration/approval state. An explicit root must be an exact checkout or
  linked worktree root — not a subdirectory — whose origin is
  `damianvtran/local-operator`, `damianvtran/local-operator-ui` or
  `damianvtran/local-operator-mobile` **on github.com**, as SSH or HTTPS and
  exactly `owner/repo`. **One parser, two policies**: the identity is parsed by
  the same function the per-root gate below uses, but ACCEPTANCE for a selector
  is host-pinned, because a selector names an arbitrary path the caller chose —
  a local mirror, another host, a nested path or another owner is refused. The
  session's own cwd keeps the host-insensitive identity that rule already
  publishes. Relative selectors resolve against the session cwd, never the
  process cwd. The selector chooses where to read and grants no access — it is
  not a permission, and it widens neither the root list above nor any path
  family.

   **Origin identity is not an authenticity proof.** It guards against accidental
   cross-repo reads, but it comes from the checkout's own configuration: three
   commands — `git init`, `git remote add origin <allowlisted>`, and a commit —
   produce an admitted checkout. The `read_public_copy` result is redaction-exempt
   by tool name, so no downstream redaction catches a fabricated checkout. The
   allowlist, pinned committed blob, read-time identity re-check and audit receipt
   constrain and record the read; they do not establish who authored the bytes.
* The consumer roots are keyed to **checkout identity, not path shape**: a
  `src/i18n/...` path is served only when the workspace root is the checkout
  root and the **last two path components** of `git remote get-url origin`,
  compared case-insensitively, name the repository that ships that root —
  `damianvtran/local-operator-ui` for `src/i18n/keys.gen.ts`,
  `damianvtran/local-operator-mobile` for `src/i18n/catalogue.gen.ts`, and
  either for `src/i18n/catalogues/*/*.json`, which both apps keep under the same
  spelling. The binding is per root, so **neither consumer checkout can serve
  the other's generated map**: the catalogue root is shared by construction, the
  compiled manifest is not. The host is not compared, so an SSH alias or mirror
  URL with that repository path qualifies; a different `owner/repo` does not —
  including the *other* consumer repository for a map it does not ship. Any
  repository can contain a `src/i18n/` tree — a contributor's project, or one
  the agent creates in a single command — so a matching spelling alone must not
  lift redaction. A checkout with no origin, a different `owner/repo`, or an
  unusable origin is refused with a sentence naming the expected identity (both,
  for the shared catalogue root), never the raw URL, which can embed a
  credential. This repository's own roots carry no identity gate of their own:
  they are gated by the committed-blob rule below, though an explicit
  `repo_root` still names which checkout serves them, so a core root asked of a
  consumer checkout is reported as the wrong checkout rather than as an
  uncommitted file. Either way a consumer checkout has no route to a core
  catalogue it does not itself commit.
* A refusal is `refused: <code>` followed by one JSON line of technical repair
  fields (the accepted repositories and their path families, plus the one
  requirement that failed: the checkout that was found against the checkout the
  path needs, the path or driver at fault, the confinement root, the pinned
  commit). The same object is in the result `details`, but providers never see
  `details`, so the text line is the model's only copy. The prose explaining
  those fields is a comment above `ReadPublicCopyParams`, not the published
  schema: every request pays for schema characters and a context-budget gate
  measures them, so the schema states the rule tersely and the comment carries
  it in full. The route adds no new human-facing sentence, in keeping with
  AGENTS.md "Internationalization is mandatory". The pre-existing refusal
  sentences are unchanged.
* It serves **the committed blob only**: the file must be tracked and its
  working tree clean against one captured `HEAD` commit (`git ls-files
  --error-unmatch` plus `git diff --quiet <commit> --`). The immutable commit
  is used for both comparison and blob retrieval: a concurrent branch switch
  can cause refusal, never misattribute the returned bytes. A working-tree
  difference or an untracked file is refused, and the bytes returned are that
  commit's blob — so a clean CRLF checkout
  still reads correctly. Commit the public copy before auditing it; that keeps
  the route from becoming a two-call bypass (write a secret into a catalogue,
  read it back). The route requires `git` on `PATH`.
* Git runs with `--no-replace-objects`, so a `git replace` ref cannot substitute
  the served blob while the index/worktree comparison still looks clean.
  Inherited Git redirection variables are removed, external diff/textconv and
  fsmonitor hooks are disabled, and optional index writes are disabled. Lazy
  fetching is disabled and the transport allowlist is empty: missing objects
  refuse rather than causing network or credential activity. Before comparing
  working-tree cleanliness, `check-attr` inspects only the selected path's
  `filter` attribute without executing it; paths requiring a clean/process
  filter refuse. This deliberately tightens compatibility for filtered public
  copy rather than executing repository commands under a read-tier tool.
  Built-in CRLF normalization remains supported; arbitrary custom filters do not.
* A trusted session confinement applies to the selected root and resolved copy
  path **before any Git/content read**. Confined Git commands use the existing
  kernel sandbox or refuse. The sandbox alone is not enough, so the reader also
  refuses when `git rev-parse --git-dir`, `--git-common-dir` or any
  `objects/info/alternates` entry resolves outside the confinement root. That
  closes a measured gap: the macOS sandbox deliberately allows reads of
  `/private/var/folders` (per-user temp), so a linked worktree confined to its own
  directory whose common `.git` sat in per-user temp was readable by Git inside
  the sandbox. The shared sandbox allowlist is unchanged. No root selector
  broadens confinement or creates a persistent permission grant.
* The resolved workspace root must equal `git rev-parse --show-toplevel`:
  `ls-files` and `diff` are cwd-relative while `show HEAD:<path>` is
  toplevel-relative, so a workspace below the checkout root could validate one
  file and serve another. A subdirectory workspace is refused.
* It returns a named catalogue key, or the lines of a key module / generated
  map that name the key. A whole catalogue is returned only when it is small
  and no key was given.
* Every successful read appends a JSON line to
  `<config dir>/audit/public-copy-reads.jsonl` **before** the content is
  returned: timestamp, session, path, key, character count, selected-content
  SHA-256, canonical repository root, repository identity, whether that
  identity was verified, pinned commit SHA (also recorded as `checkout_head`)
  and this document. `checkout_head` is captured before the content is served,
  so a commit landing mid-call can only understate the revision. The identity
  is re-checked immediately before the blob is served and a change refuses the
  read, naming the expected and actual reduced identities. The identity is
  recorded only from the host-pinned GitHub-origin check (the same parser), as `null` with
  `repository_verified: false` otherwise; the default root keeps its historical
  looser gate for admission but never claims a verified identity from it. The
  same provenance is in the result `details` (transcript and audit; not
  model-visible, because providers never see `details`). The audit store stays
  the caller's, not the selected repository's. If the record cannot be written,
  the read is refused. On POSIX the log is opened without following links
  (`O_NOFOLLOW`, relative to a directory opened the same way, and `O_NONBLOCK`
  so a FIFO fails the open instead of blocking it), must be a regular file,
  lives in a `0700` directory and is kept at mode `0600`; a symlinked log or
  audit directory refuses the read, and an existing permissive file is
  tightened on the pinned descriptor or the read is refused. Windows has none of
  those flags: it refuses the two link cases by `lstat`, checks that the opened
  handle is a regular file, and relies on ACLs rather than mode bits.
* Nothing else is exempt. `bash`, `read`, `grep` and every other tool still go
  through the normal redaction pass; a genuine secret read with any of them is
  masked exactly as before.

The exemption is wired in `local_operator/harness/redaction.py`
(`PUBLIC_COPY_TOOLS`) and consumed by `_redact_content` / `_redact_details` in
`local_operator/harness/loop.py`. A unit test asserts the set is exactly
`{"read_public_copy"}`.

**Trust boundary.** The allowlisted roots are public by policy; a secret
committed into a catalogue is a policy violation, not something the reader can
detect (a credential scan there would reproduce the false positive the route
exists to avoid). Review of changes under those roots is the control.

## 5. Amendment

1. Propose the change against this document first: which §2 entry moves, and
   why. A rule change without a policy change is not a policy change.
2. Add a row to `tests/unit/secrets/test_redaction_policy.py` for every new
   non-secret class, and a positive control proving a genuine secret still
   masks on the same surface. Both directions are required; a widening with no
   positive control is rejected.
3. The owner approves. The lopdev manager may draft and run the review, but the
   owner is the only one who can change §2.
4. The test file is the gate: a future widening that breaks a non-secret row
   fails loudly instead of silently blocking an auditor.

## 6. Known residuals

Stated rather than implied away; each is pinned by a test row or a source
comment.

* **Residual — callback values outside the browser tool.** The callback rule
  (§2.1) runs at the browser tool's result funnel only. A callback URL pasted
  into `bash`/`read` output keeps the shared shape rules, which mask
  credential-named parameters (`access_token`, `id_token`, `token`, …) but not
  a bare `code`/`state`/`SAMLResponse` or a fragment `#sig=`; the shared table
  was not widened because a global `code=`/`state=` rule could not be shown
  near-zero-FP across ordinary output. A `code` with no companion and no
  sign-in path segment, and a `code` under 16 characters, are not read as a
  grant.
* **Residual — a bare `code` on an ordinary path.** A provider that returns
  `code` with only a word `state` (Cognito's documented `state=abcdefg`) or
  none, on a non-sign-in, non-loopback path, is not masked: the same URL shape
  is a promo link (`?code=SUMMERSALE2026PROMO&state=CA`) that must stay
  readable. JARM `response=` and `id_token_hint` need no callback rule: their
  JWT value is already masked by the shared JWT shape rule.
* **Residual — the desktop app's own history.** The desktop host's browser
  history (`browser-history.json` in the app's user data) stores the page URL
  without its fragment but WITH its query, plus the page title. That file is
  operator-local and never model-visible; it is owned by the UI repository.

* A raw `key: <long hyphen phrase>` stays masked: it is indistinguishable from
  a passphrase and is not a render-site identifier. The sanctioned route for an
  identifier field is `VariableStore.identifier_span`, which the project tool
  already uses. The one base release that still applies is a value that repeats
  its own name (`_repeats_its_own_name`); that is pre-existing and not widened
  here.
* A single lowercase word after `--secret` still masks in both passes. A
  digit-bearing hyphenated name after `--secret` is released by the **argument**
  pass (the flag is a name carrier and the command must execute) while the
  **result** pass masks it; the exact-value pass covers it once the session
  knows it. Both directions are pinned in the policy test.
* A credential that is genuinely spelled as a DNS-1123 identifier with a
  workload/environment qualifier is released by name-driven rules. It is still
  masked by DSN, bearer, PEM and vendor rules, and by exact value once known.
* `read_public_copy` serves the allowlisted roots **at `HEAD`**. `HEAD` is the
  committed copy, not necessarily a reviewed one: a secret committed into a
  catalogue by a mistaken commit will be returned verbatim, so review of
  changes under those roots is the control. The route refuses working-tree
  changes precisely so an agent cannot create that state silently. Git's
  cleanliness check honours `assume-unchanged`/`skip-worktree`: a file marked
  so can hide a working-tree change, and the route then serves the `HEAD` blob
  without the refusal sentence — no working-tree secret is exposed, because the
  bytes still come from `HEAD`. A hard link is another working-tree name and
  does not change `HEAD`; it is served for the same reason.
* The checkout-identity rule reads the checkout's own `origin` configuration;
  it is not a signature. A process running as the same user can rewrite
  `remote.origin.url` and claim the UI or the mobile identity (either opens
  the shared `src/i18n/catalogues/` root), just as it can reach the files with
  `bash`. The rule removes the accidental/unreviewed-tree class — a
  `src/i18n/` tree in an unrelated project no longer qualifies — and the audit
  log records use; it is not a sandbox against a same-user process.
* The audit log is append-only by construction, not tamper-proof: a process
  running as the same user can rewrite, truncate or delete
  `public-copy-reads.jsonl` (or create it first) after a record is written. The
  route refuses symlinked logs and directories and keeps the file private, so
  the record exists before content is returned; that is a policy control, not a
  MAC.

* The encoded-credential pass is bounded per scrub call (20,000 candidate
  tokens, 4 MiB decoded): past either bound the remainder is not decoded. The
  plaintext rules still run over all of it. Base64 of non-ASCII text is not
  decoded (the cheap pre-check reads base64 of ASCII only).
* The live `bash` stream (card, `jobs` peek, checkpoint `output_tail`) keeps
  the last 256 KiB it released as lookbehind, and once an `apiVersion` has
  appeared it holds an open `data:`/`stringData:` block until its object's
  `kind` line or the object's end. A held data block may grow to 4 MiB (the
  API server caps a Secret at 1 MiB); past that it is **withheld** — its bytes
  are dropped from the stream and from the command's result, and a one-line
  `[output withheld: …]` notice naming the safer read takes their place —
  never released unchecked. Output with neither anchor is released exactly as
  before.
* The live stream holds a Terraform plan object (`{"format_version": …,
  "terraform_version": …,` then `variables`, `planned_values`,
  `resource_changes` or `prior_state`) until its closing brace, then releases
  it whole, so the command's result is the masked plan with the ordinary
  head + tail retention. State JSON (`terraform show -json` of state, `values`
  third) is not held. While a plan is held the live card reads `[output held
  for a credential check]`; `jobs` peek shows no new output until it is
  released. A plan may be held up to 32 MiB (the plan rule's own parse bound;
  measured linear, ~0.43 s/MiB). **Residual:** past 32 MiB the held bytes and
  the rest of the plan are released to the plaintext rules only — base
  behaviour, with a one-line notice — so a sensitive value in a plan that
  large is not masked.
* **Residual — truncated plans.** A plan cut before its end (`terraform show
  -json | head -c N`, `| head -n 40`) cannot be judged: the sensitivity of an
  input variable is declared in `configuration`, which prints after
  `variables`, so `variables.*.value` of a sensitive variable is shown in the
  clear. Masking every variable value on a prefix would be the broad masking
  this policy rules out; the `terraform show -json` / Terraform Cloud
  `json-output` steer (`DUMP_SHAPES`, `redaction_shapes.py`) points at
  the redacted reads instead.
* Terraform plan JSON is parsed only when it carries a plan anchor and a
  sensitivity marker, and only up to 32 MiB; a larger or truncated plan keeps
  only the plaintext rules. Masked plan values are not registered session-wide
  (a sensitive attribute is often an ordinary short word).
* The argument pass (code) and the team-bridge guard skip the Secret and
  Terraform structure rules: a manifest the agent writes may carry an ordinary value that
  must not be rewritten in its own program. The decode pass still runs there.
* **Residual — a name printed after its value on a later stream release.**
  The live `bash` stream gives the indirect-name rule a 4 KiB lookbehind, so
  a `"key": NAME` line released before its `"value"` line is still read
  together; a value printed BEFORE its name and released first has already
  left. The settled result is judged whole. The YAML spelling looks at most
  64 lines either side of a `value:` for its name (a cost bound).
* `transcript.jsonl` (and its compaction temp) is created and kept `0600`;
  an older transcript becomes `0600` on its next append. Every string in a
  tool result's `details` is scrubbed before it is persisted, not only the
  diff and the MCP payload. The details copy is masked in place and never
  registered (a match only details shows cannot mask later output), and an
  identifier-shaped details string (no whitespace, `=` or `:`) gets only the
  exact values the session already holds.
* A quoted `"key"`/`"name"` field whose value is a word-led identifier
  (`setting_1042`, `release-20261111`) is a NAME and is kept; an opaque value
  there (a UUID, a hex key) is still masked.
* `client-inline-password` does not read `-p` followed by a port (all digits)
  or a UUID as a password, and leaves `-p` to `kubectl` when `kubectl` is the
  last command word before it (`kubectl logs -p <pod>`).

* A weak password that is a single ordinary word (`--password <word>`) is
  masked where a rule sees it but is no longer contained in a later bare
  occurrence (§3.5). Mixed case, a digit, a symbol or more than 16 letters
  restores containment; a stored secret retrieved through the broker is
  masked regardless.
* A KNOWN secret whose value is an ordinary word is still masked on letter-run
  boundaries, so it is masked inside a hyphen- or underscore-joined identifier
  too. That fails toward masking for a real secret; the `write`/`edit` refusal
  (§3.6) keeps such a mask from reaching a file.

## 7. Enforcement map

| Concern | Where |
| --- | --- |
| Shape table (values) | `local_operator/redaction_shapes.py` |
| Store values + registration | `local_operator/variables.py` (`VariableStore.redact`, `redact_with_report`, `redact_arguments`, `_register_shape_hits`) |
| Live stream / seam | `local_operator/tools/builtin.py` (`_stream_redaction_values`, `_REDACTION_SEAM_BROKEN`) |
| Result/argument hooks | `local_operator/harness/loop.py` (`_redact_content`, `_redact_details`) |
| Browser callback URLs | `local_operator/callback_url_redaction.py`; funnel `execute_browser` → `_redact_browser_callbacks` (`local_operator/tools/builtin.py`) |
| Public-copy route | `local_operator/tools/public_copy.py`, `local_operator/tools/registry.py` |
| Ordinary-word promotion gate | `local_operator/redaction_shapes.py` (`is_ordinary_word_value`, `is_registerable_component`) |
| Placeholder round-trip guard | `local_operator/tools/builtin.py` (`_marker_introduced`, `_marker_introduced_refusal`, `_bash_marker_write_steer`) |
| Policy tests | `tests/unit/secrets/test_redaction_policy.py` |
