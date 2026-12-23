---
name: credentials
description: Use stored secrets from bash and eval, rotate or update them autonomously for authorized tasks, review masked output, and keep raw credentials out of commits, messages and logs.
---

# Working with credentials and secrets

This is for an agent in the middle of a task that has just been handed a
credential, or needs one that is already stored. It says how to use a secret
without exposing its raw value, and what the store does and does not protect against.

## The three places a secret can live

| Where | Lifetime | You can read the value | Reach it with |
|---|---|---|---|
| **Session credential** — `/credential`, `ask secret=true`, or an authorized remote read | this session | no, never | `$NAME` in `bash`, `secrets["NAME"]` in `eval` |
| **Long-term store** — `lop secret`, the `secret` tool | forever, encrypted | only through the paths below | `$(lop secret get NAME)`, `secrets["NAME"]` |
| Provider API keys | forever, plaintext | not yours to touch | the harness reads them itself |

A session credential is injected into every `bash` child's environment, so it
is already `$NAME` there and needs nothing from you. Everything below is about
the long-term store. The sharpest instance of the provider-key row is the
QwenCloud console ticket — plaintext, captured by the *user* from a browser,
and never yours to read; `guide://qwencloud` carries the capture ritual.

## From bash

Interpolate it **directly into the command that needs it**:

```bash
curl -H "Authorization: Bearer $(lop secret get GITHUB_TOKEN)" https://api.github.com/user
```

The value crosses a pipe into the child's argv. You never see it, and it never
enters the transcript.

Do **not** do either of these — the transcript is the one place a value must
never land, because the transcript is the model's context:

```bash
echo "$(lop secret get GITHUB_TOKEN)"          # prints it
TOKEN=$(lop secret get GITHUB_TOKEN); echo $TOKEN   # same, one step later
```

What happens to such a call depends on whether the harness can mask it:

- **Warn (it runs).** A *verbatim* print — `echo "$v"`, a bare
  `lop secret get NAME`, `| cat`, a `set -x` trace, an env dump,
  `lop secret file NAME -- cat "$GOOGLE_APPLICATION_CREDENTIALS"`, reading back
  a file the value was just written into, or an eval cell's `print(token)` —
  runs when the session's redaction chain is live (a store with a redaction
  seam on macOS or Linux). The value shows as `[redacted]` in the stream, in
  `jobs` peeks and in the result, and one `[secret sink] ran: …` line under
  `exit code:` steers you to the better form. Treat it as a nudge, not a
  channel: the mask matches only the exact value, its quoted/escaped
  spellings (`declare -p`, `set -x`, `repr`, JSON) and each line of a
  multi-line value. Whole-line filters (`head -n`, `tail -n`, `sort`, `uniq`)
  run the same way.
- **Refused (nothing runs).** Anything that defeats the mask: a re-spelled
  value (`| base64`, `| rev`, `| xxd`, `| tr`, `| cut`, `head -c`, `cat -A`,
  `echo -e`, `printf '%q'`, an unquoted `$v`, a custom `IFS`, `${v:0:8}`,
  `token[::-1]`, `.upper()`, `.strip("…")`, `.encode("utf-16")`), a question
  about the value (`grep`, `[[ $v == ghp_* ]]`, `case`, `.startswith()`,
  `in`), an in-place edit whose program prints (`sed -i '…w /dev/stdout'`), a
  value handed to an inline interpreter (`python3 -c …`, `sh -c 'echo …'`), a
  read-back in the same call that replaced the value (`lop secret update K
  && lop secret get K`: split it into two calls), `export -p`/`declare -p`/
  `set -x` of a multi-line value, `HOME=`/`LOCAL_OPERATOR_CONFIG_DIR=` in
  front of `lop`, text the scanner cannot classify around a
  `lop secret get`, and **every** print when the redaction chain is not live. The error names the rule, the span and the rewrite;
  re-spell the call rather than route around it.
- **Not a print at all (no message).** `sed -i`/`perl -i`/`gawk -i inplace`
  rewriting a file with `$(lop secret get NAME)`, `| wc -c`, piping into a
  consumer, `[ -n "$v" ]`, `[ "$a" = "$b" ]` and `secrets["A"] ==
  secrets["B"]` (rotation checks) all pass.

Other routine secret work — `lop secret update|rotate`, `gh secret set`,
`aws secretsmanager put-secret-value`, reading or editing a `.env` (its values
are masked on read) — is never blocked. Some shapes get a one-line
`[credential guard]` advisory and still run: `cat .env`, a bare `op read` or
`security find-generic-password -w` whose output is not piped, and
`git add`/`git commit` of a credential file (`.env`, `*.pem`, `id_*`).

`lop secret get` writes the value to stdout with no trailing newline and exits
non-zero with empty stdout on any failure, which is what makes `$( )` safe: a
missing secret gives you an empty string and a failed command, never a partial
or a diagnostic in place of a value.

A FILE is a different matter. `lop secret get NAME > /tmp/token` puts the value
on disk unencrypted, which is **not** treated as a compromise — the model never
sees it — but it is a cleanup debt: delete the copy afterwards **without
reading it**, because reading it is what would turn a contained value into a
leaked one (a read of that copy in the same command runs masked, with a steer,
only where the redaction chain is live, and is refused elsewhere).
Prefer a form that never leaves a copy at all:

For a secret that is a FILE (a service-account JSON, a PEM), use the form that
materialises it for one command and removes it afterwards:

```bash
lop secret file GCP_SA_JSON -- gcloud auth activate-service-account --key-file "$GOOGLE_APPLICATION_CREDENTIALS"
```

To hand several secrets to one command as environment variables:

```bash
lop secret run --secret GITHUB_TOKEN --secret NPM_TOKEN=NODE_AUTH_TOKEN -- npm publish
```

## Identifying a secret without reading it

Most of what an agent needs from a secret is its IDENTITY, not its bytes: is the
value I am about to use the one that is stored, and is this the same secret the
runbook means? `describe` answers that without printing anything:

```bash
lop secret describe GITHUB_TOKEN --length --fingerprint
```

```
name         GITHUB_TOKEN
kind         string
...
length       40 bytes
fingerprint  hmac-sha256:191abdba80c8f80cbd072522719bf381
```

`length` is the value's exact size in bytes — compare it with the `stored NAME
(N bytes)` line from when it went in, and a mismatch says the wrong thing was
written. `fingerprint` is an HMAC-SHA256 over the value, keyed on the store's
master key and truncated to 16 bytes: two calls, two names holding the same
bytes, and two sessions all produce the same digest, while a different value
produces a different one. Neither flag prints the value, and `describe` has no
flag that does — the one verb with a flag that prints a value on purpose is
`get --reveal`, below, and it is audited as such.

**What a fingerprint proves, and what it does not.**

- It proves the two values you compared are the same bytes.
- It is **not** a hash you can compare against a copy you already hold: a plain
  `shasum -a 256` of that copy gives a different string, because the fingerprint
  is keyed.
- It is **not** stable across a master-key rotation (`lop secret rotate`), and
  **not** comparable between two stores — the same value fingerprints
  differently under a different master key, so a changed fingerprint means "the
  store's key changed" as often as it means "the secret changed".
- It is **not** proof that a value is secret or unguessable. Whoever holds the
  master key can confirm a guessed value against it (and can decrypt the store
  anyway, so gains nothing); whoever does not, cannot.

The round-trip check above — `lop secret get NAME | shasum -a 256` against the
original — still works and is still the right tool when you have a plaintext
copy to compare with. The fingerprint is for when you do not: it answers the
same question with no value-bearing pipeline to get wrong.

### Inspecting a secret's structure (`lop secret inspect`)

When you need to check a credential's *shape* — DSN scheme, host/port, database
name, JSON top-level keys, `.env` variable names, or PEM block types — without
ever printing raw credential bytes, use `lop secret inspect` instead of ad-hoc
`sed`, `awk`, `cut`, or shell parameter slicing:

```bash
# Inspect an external secret piped on stdin (runs offline, no store needed)
kubectl get secret app-creds -o jsonpath='{.data.MONGO_DSN}' | base64 -d | lop secret inspect
aws secretsmanager get-secret-value --secret-id prod/db --query SecretString --output text | lop secret inspect --json

# Inspect a stored secret directly (audited as `inspect`, never bumps `last_used_at`)
lop secret inspect DB_DSN
lop secret inspect DB_DSN --json --fingerprint
```

`lop secret inspect` is **fail-closed** and value-free across all five formats
(`pem`, `json`, `dsn`, `env`, `opaque`, auto-detected in that order or pinned
with `--format`):

- **`dsn`**: prints scheme, userinfo booleans (`has_username` / `has_password`,
  never username text), validated host(s)/port, `path_segments` count (plus
  `database` only for allowlisted database schemes with a single non-token
  segment — never webhook URL paths), and allowlisted query key names. Fails
  closed with `parse_warning: unencoded-delimiter-in-userinfo` if an unencoded
  `/`, `?`, or `#` appears inside userinfo before `@host`.
- **`json`**: prints object keys and field types up to depth 2 (or array item
  count and element types), masking non-identifier or token-like keys as
  `<opaque-key>` and emitting zero scalar values.
- **`pem`**: prints block count, allowlisted `BEGIN`/`END` block types, and
  whether encrypted headers are present — zero base64 body lines.
- **`env`**: prints sorted variable names, comment count, and blank-line count
  (zero values). In `auto` mode, requires multiple uppercase `KEY=...` lines or
  an explicit `export KEY=...` line so a single-line password containing `=`
  degrades to `opaque`.
- **`opaque`**: emits base metadata only (`kind`, `length_bytes`, `line_count`,
  `has_trailing_newline`, `is_utf8`). Any parse error degrades cleanly to
  `opaque`, and `--fingerprint` is reserved for stored secrets (keyed HMAC) and
  refused on stdin.

## Removing a named credential

Use `secret(op="delete", name="NAME")` when the user asks you to remove a
credential. The tool shows a one-time approval through the normal approvals
mechanism, even if routine approvals are set to Auto. Do not ask the user to
run `/credential` or send a separate `ask` for consent. Nothing is removed if
the approval is declined or no one can answer it; don't retry that deletion via
a shell command.

A session credential (including one entered with `/credential`) and a saved
credential are separate copies. Use `scope="session"` to remove the current
session's copy only, or `scope="stored"` for the encrypted local store. If the
name exists in both and the user's request does not identify which, clarify the
scope before requesting approval. This does not revoke the credential with its
provider or remove provider-managed sign-ins.

## When a human has to see the bytes

The path set aside for that is `--reveal`, at a terminal:

```bash
lop secret get GITHUB_TOKEN --reveal      # asks at the terminal, then prints it
```

It is refused — exit 3, **empty stdout**, and the reason on stderr — unless stdin
AND stdout are both a terminal, so a plain `bash` call, a redirect and a pipeline
never get the bytes: there is nobody to ask, and nobody to ask is not permission.
Answering `n` at the prompt reveals nothing and exits non-zero. There is
deliberately no flag, environment variable or config setting that stands in for
the prompt, because anything the model can set in the same call it uses is a
default, not an opt-in.

**What that check is and is not.** It is an accident net, not a control: it asks
"does this caller have a terminal", and a caller willing to allocate one
(`script`, a `pty` from a script of its own) satisfies it and answers its own
prompt. Nothing `lop` can observe tells that apart from a human typing `y`, and
it would change little if it could — anything running as the user can read the
master key beside the store and decrypt it directly. So do not treat
`--reveal` as a wall, and do not read a `reveal` row as proof that a person was
present. What the announcement does give you is the half that matters: the value
is fetched through the same seam as `$(lop secret get NAME)`, so where a broker
and the owning session are reachable the session is told to redact it *before*
any byte exists, and a session that will not acknowledge that gets no value at
all.

**The announcement is not unconditional, so do not read its absence as
impossibility.** Where no broker or session is reachable, and in the default
keyfile tier where a live broker refuses the caller's ancestry (`unauthorized` /
`unauthenticated`, which includes this user's own plain terminal, since it has no
`lop` session among its ancestors) the seam degrades to the **unannounced local
read**, exactly as `$(lop secret get NAME)` does: same bytes, no notice to any
session. The fallback is narrower than "any refusal": codes this code path does
not catch — `unredactable`, `locked`, `version` — propagate instead, so a broker
that answered and said one of those serves nothing at all. The broker is the
audit trail and the redaction notice in that tier, not a boundary, because the
master key sits on disk beside the store and a refused caller can read it
directly anyway. In the hardened passphrase tier the refusal stands and
there is no local read to fall back to. "What is recorded" below is how you tell
the two apart afterwards.

If you are an agent wondering whether you need this: you almost certainly need
`describe --length --fingerprint` above, or one of the forms in "From bash" that
hand the value to a consumer without printing it. The reveal is for the user.

## From eval

```python
token = secrets["GITHUB_TOKEN"]
requests.get(url, headers={"Authorization": f"Bearer {token}"})
```

`secrets` is already bound in the kernel namespace — no import needed. Each
lookup is one round trip and one audit entry. `"NAME" in secrets` checks
existence without retrieving. `import secrets` still gets the stdlib module, as
usual.

The value is a real `str`, so f-strings, concatenation and `.encode()` all work.
Its `repr` shows `[redacted]`, and anything it does reach — stdout, stderr,
`display`, the cell's result — is scrubbed before the model sees it. **Do not
rely on that as permission to print it**: a cell that prints or logs a retrieved
value verbatim runs only behind that scrub (with a steer), and one that prints a
re-spelled value (a slice, an encoding) or runs where the scrub is not live is
REFUSED before the kernel sees it. A value you deliberately write to a
file or post to a service has left the harness entirely.

## When to store a secret

`secret` tool, `op="store"` — or `lop secret set NAME` from bash. Storing is
your decision to make.

**List before asking.** When you need a credential, `list` the store (or `lop
secret list`) before asking the user for something they may have already given
you — re-asking for a value already stored is the friction this store exists to
remove.

**Store it when:** you have just minted a token that will be needed after this
session; the user pasted a credential they will clearly need again; a setup step
produced a key. Prefer this store over writing to a plaintext `.env`.

**Do not store:** anything the user said not to keep; a value needed for exactly
one command; provider API keys the harness already manages; anything you are not
sure the user wants persisted — ask instead, with `ask` and `secret=true`
(add `persist=true` and the answer is saved long-term as well as for the
session). A host may QUEUE asks, in which case the call returns a receipt rather
than the answer: the ask is then pending, so store nothing until the answer
arrives.

To promote a credential the user already handed to this session, they run
`/credential --persist NAME`.

**Storing a multi-line secret: use `--from-file`, not stdin.** `lop secret set`
and `lop secret update` read stdin and strip ONE trailing newline, because
`echo` and every heredoc add one and `echo hunter2` means five characters, not
six. That is right for a token on a single line and silently wrong for anything
that legitimately ends in a newline — a PEM private key, a service-account
JSON, an SSH key. Piping one in costs it its final byte, and the value comes
back one byte short with no error at any point; you find out when the key fails
to verify, far from the cause.

```bash
lop secret set DEPLOY_KEY --from-file ./deploy_key.pem   # exact bytes, newline kept
printf %s "$TOKEN" | lop secret set API_TOKEN            # single-line: stdin is fine
```

`--from-file` reads the file's exact bytes and strips nothing. It does not
remove the file, so delete the plaintext afterwards. Verify a round trip with
`lop secret get NAME | shasum -a 256` against the original when the value has
to be byte-exact.

## Sharing a credential with teammates

The default long-term store (`secret` tool, `lop secret`, `/credential --persist`) is **this machine only**.
It cannot share a value with a teammate by itself. Pairing your devices (`guide://network`) is different.
Radient Vault requires a Radient Team plan (including active 30-day free trials). **Vaults** is visible in the Radient
console sidebar (`https://console.radienthq.com/dashboard/vaults`) even without access. Don't infer eligibility or pitch it when unknown.

On an explicit operator request, check the current tools. Sending a stored credential to a teammate's agent,
reading a Vault item, or blind-sharing an existing credential is only possible when your tools offer it.
Follow the listed `radient-vault` guide if available (it also covers a credential a teammate sent you). Share
by name, never via a raw value. A Bridge Vault reference neither grants access nor proves receipt.

Inspect only `lop vault status --json | jq '{state,available,connected,can_share,generation,transfer_state:.transfers.state}'`.
Report the state, not the full output. If signed out, ineligible for Team or locally stopped, stop and say why.
For transfers use `transfer_state`, not Vault `available`: `ready` means local setup, not permission.
`signin_required`: run `lop login radient`; after the operator signs in via browser, ask for a new explicit request.
Missing (older build), unknown or `unavailable`? No transfer; the `radient-vault` guide, if listed, has the other route. Never retry or reroute a send, even via a person.
`enroll_required` is for Vault access only. `connected` doesn't prove write access; native `can_share` isn't authoritative.
Ready but tool absent? Check a fresh session. Unknown command? Check `lop --version` for an unsupported build.
Report holds and refusals. No hidden operations, re-entry or values in chat, a Team Bridge message, PR or shared or committed file.

## Published copies and secret names

In supported published-copy consumers, the complete-text redaction callback
additionally masks known values through one complete valid escaped JSON
string-value layer, judged as a decoded scalar. Nested JSON-string documents
are not recursively interpreted. This is not global live-stream containment:
pipe fragments and raw execution events retain their existing behavior. The
executor's inputs and file bytes are unchanged; copying a masked published read
back into a write can still put masks on disk. Invalid/truncated JSON escapes
are not decoded by this additive pass; existing exact-value and credential-shape
rules still apply. These limits do not unblock an ambiguous catalogue audit.
Secret names remain readable in normal receipts, lists, and variable refusals,
except when a name is byte-identical to an independently registered secret
value: masking wins that collision. There is no name-based exemption for values.
Resolving that ambiguity requires semantic name authority, not a text bypass.

## What actually counts as a compromise

Detection still runs on every result, and masking and containment still work —
but since v0.63.12 a shape hit is **silent**. Nothing is narrated to you and
nothing is narrated to the OPERATOR: no `[credential redaction] …` row is
written to the transcript, no live receipt is emitted, and no credential-
detection context is injected into the model. A credential-shaped value the
table catches is still masked out of the text you are given and still registered
to the session's store, so the same value is masked wherever it appears next;
what is gone is the *notice*, not the protection.

**Silence is not a claim that the detector got smarter.** The shape rules are
unchanged and they still fire on benign, credential-SHAPED text. Two such
firings were reproduced against the shipped table, both grading ESCALATED
(which is the grade that used to file): a read of the agent-server CI workflow
YAML produced five hits and named no shape at all, and a value appearing twice —
masked once under a `token:`-style name, readable elsewhere — escalates even
when the value is an ordinary harness-generated id. (That workflow is a rich
fixture rather than a typical one, and its siblings draw far fewer hits.) What
changed is only that those firings no longer surface as an incident: the false
positives were **not reduced**, they stopped being reported (a ruling on the
noise, verbatim: *"Remove the operator-facing information too, it's false
positive so it would confuse users."*). So do not read a quiet session as
evidence that no credential-shaped text was seen.

The distinction below is what *you* act on, because you are the one who decides
once you have actually seen a value — and a rotation is the user's work that a
false alarm spends:

- **A value in the MODEL'S CONTEXT is compromised.** Something of it is readable
  there — the mask did not remove every copy, whether it fell short or a rule
  kept a run by design — so it is in the transcript in plain text, replays into
  later requests, and may be in training data. Nothing can undo that: the
  credential has to be rotated, and only the user can do it. No notice asks for
  it any more, so the judgement is yours: if you have seen a real credential in
  your own context, say so and ask for the rotation.
- **A value that reached `bash` is not compromised.** A command's `argv`, a
  child's environment, a pipeline, an output pipe: the value was *used*, not
  *read*, and the model never saw it. **Do not ask for a rotation for this** —
  the harness masks it, and the only thing it owes is cleanup (below).
- **A value in this process's memory is not compromised.** Same reason.
- **A plaintext file on disk is not compromised either** — but it is the one
  case with work in it: delete the copy without reading it (`rm -f`), then
  carry on. Reading it to "check" is exactly what would create the compromise.

One residual you may still meet: transcripts written by an **older build** carry
these rows and a resume replays them, so a resumed session can paint a
`[credential redaction] …` row that no current build would have written. The row
keeps its own message type and replays exactly as it did live; read it as
history, not as a signal about this session.

## What you must never do

- **Never expose raw secrets in messages, commits or logs.** Authorized use,
  rotation and updates can proceed autonomously; masked bash/eval output and
  masked file review are allowed, not reasons to halt or ask permission.
- **Never stage or commit secrets.** An untracked local `.env` or config edit
  needed by the requested task is allowed; keep it out of version control and
  avoid unnecessary plaintext copies.
- **Never put one in a commit, a PR body, an issue, or a message** to anyone.
  If you think you have, say so immediately. Whether it has to be rotated
  depends on where it went: a value that reached the model's context must be
  rotated by the user. A value used only by an authorized shell command or local
  config edit is not by itself compromised; remove unnecessary copies safely.
- **Never paste one into a tool argument** that is echoed back, including your
  own reasoning text.
- **Prefer metadata or key names to whole-object output.** `kubectl get
  secret NAME -o yaml|json`, `printenv` and `cat .env` may print every value;
  masked review needed by the task is allowed. A
  `bash` result for one carries a `[credential guard] …` line under its exit
  code that names the safer form: key names only (`kubectl get secret NAME -o
  jsonpath='{.data}' | jq 'keys'`), or one key piped straight into the command
  that consumes it (`-o jsonpath='{.data.KEY}' | base64 -d | <consumer>`).
  The same steer covers `aws secretsmanager get-secret-value` printed to the
  terminal (check the name with `describe-secret`; redirected, piped or
  `$( )`-captured, it stays quiet), Terraform Cloud's `/plans/<id>/json-output` (read
  `json-output-redacted`) and `terraform show -json` (the human view masks
  sensitive values). The
  warning is steering, not a command to halt or ask permission. Masking is a
  backstop, not a guarantee for unknown or short values or every transformed
  spelling; avoid exposing raw values and prefer the safer consumer forms.
- **Never use fail-open text transforms to "redact" or inspect secrets.** Never
  pipe secret material through `sed`, `awk`, `cut`, `tr`, `rev`, `head`,
  `tail`, `grep`, `xxd`, inline `python -c`/`node -e`, or shell parameter
  slicing (`${raw:0:8}`, `${raw#*@}`) to extract a host, prefix, or scheme.
  When a pattern does not match, text transforms fail OPEN and emit raw or
  mutated credential fragments into the transcript where output redaction
  cannot recognize them. Use `lop secret inspect` (stdin or stored name) or
  key-only `jq 'keys'` / `env | cut -d= -f1` instead; pre-execution guardrails
  block secret-to-transform pipelines outright.
- **Never decode external secrets into shell variables that are echoed,
  printed, or transformed.** Keep decoded credentials (`kubectl get secret … |
  base64 -d`, `aws secretsmanager get-secret-value`, `gcloud secrets versions
  access`, `vault kv get`, `op read`) flowing straight into the consuming tool
  (`psql`, `mongosh`, `curl`, `lop secret set`) or into `lop secret inspect` —
  never `raw="$(…)"; echo "$raw"` or `printf '%s' "$raw" | sed …`.
- **Never move a secret between stores** without being asked. Reading one out of
  the long-term store to put it somewhere more convenient defeats the store.

## What is recorded

Every store, retrieval, update, delete and failed authorization is appended to a
hash-chained audit trail with a timestamp, the secret's id (never its value),
the session id, and the calling process's pid and executable path. An audited
reveal leaves two rows and they say different things: the retrieval that fed it
(`get`, carrying the session id when the broker announced the value) and
`reveal` — `tty` when bytes went to a terminal, `refused` when nobody could be
asked, `cancelled` when the human declined. Read together they answer "was a
value fetched?" and "was one printed?" separately. **To tell an announced
reveal from an unannounced one, read the pids, not the session id**:
`LOCAL_OPERATOR_SESSION_ID` is supplied by the caller and nothing verifies it,
so an unannounced local read carries whatever session id its caller asked for.
The announced case's retrieval row is written by the **broker**, so its pid is
the daemon's and differs from the `reveal` row's; the unannounced case's is
written by the `reveal` process itself — the same pid as its `reveal` row — and,
when a broker was reachable enough to refuse it, is preceded by that broker's
`deny:retrieve` and `deny:key` rows, attributed to that same pid. An identity
check that reads the value (`describe --length`/`--fingerprint`) is recorded as
`describe` with the fields it was asked for (`length`, `fingerprint`, or both);
a plain `describe` reads no value and writes no row. `lop secret audit --verify`
checks the chain. So "I just read one to check" is visible to the user
afterwards.

## What this actually protects against — do not overstate it

Be accurate if the user asks, because the honest answer is the useful one.

The store is AES-256-GCM encrypted with blind-indexed names, so **the "scan the
disk for credential files" malware that a bad link actually drops finds
nothing** — no readable `.env`, no greppable `API_KEY=`, not even the names. In
the default mode the master key is a file beside the store, so an attacker who
knows to look for it reads both and decrypts; the opt-in passphrase mode holds
the key only in a running broker's memory, where reading it needs a macOS
authorization prompt the user would see.

A credential the user hands you (an API key for a service, a token for a
script) is a NORMAL thing to `store`, with a good `description` so it is findable
later — and a non-technical user hands one over through the `/credential`
gesture rather than a shell command.

**But anything running as the user that is willing to run `lop` can read these
secrets**, exactly as you do — `lop` is on `PATH` and a script that spawns a
session is a legitimate caller. Ancestry proves lineage, not intent. That is the
fundamental limit and no design confined to one user account removes it.

So: **a large and worthwhile increase in the cost of stealing these credentials,
not a vault.** Never tell the user their secrets are "safe" or "protected"
without that qualification.
