# Desktop control API

The desktop control plane is additive. It reuses provider registry/auth-store and
`settings_io` authorities; it does not replace legacy chat, transcript, or SSE
contracts. Feature negotiation, not just the installed package version, decides
which controls a client may offer.

## Transport and trust

`GET /v1/capabilities` is public and returns a `CRUDResponse` with
`desktop_contract`, `desktop_available`, `desktop_auth`, and a versioned `features`
map. Version 1 advertises `auth`, `settings`, `commands`, `catalogues`, `lifecycle`,
`mcp` and `radient`. These version backend HTTP subsystems, not renderer completion
or third-party authorization. Later keys join the same map as they are added —
`diagnostics` (the `/info` host read and the `/session` ledger report) is one — and a
key's presence is the whole negotiation: a control whose key is absent must show an
update action rather than call a route the backend does not have. See
[DESKTOP_CONTROLS.md](DESKTOP_CONTROLS.md) for the
all-command acceptance matrix and the new control routes. A missing route means an older backend;
show an update/setup action rather than falling back to an unprotected write.

`features.references` is the ONE key whose presence is a runtime fact rather than a
build fact, so it is the one key the map may omit on a current backend. `@path` in an
ordinary submitted message is expanded into an `<operator-references>` block by
`Session.prompt` — the single expansion site every NON-ASIDE surface reaches (the CLI,
headless runs, the server, the scheduler, the mobile service and every subagent), with
the TUI's aside worker as the one other expanding caller `references.py`'s docstring
names — and `LOCAL_OPERATOR_AT_REFERENCES` (`references.AT_REFERENCES_ENV`, read per
call rather than cached at import) is the kill switch for it.

**It means PROMPT, not "any text a client sends".** The messages route takes
`mode: "prompt" | "steer"`, and a STEER bypasses `prompt`: `Session.steer` queues the
message and expands nothing (`session/session.py` lists `steer`, a wake delivery and an
aside FORK as the three entry paths that predate the feature and leave an `@path` as
inert prose — and the aside half of that is true only of the adopted ROW, since the
TUI's own aside worker expands the text it hands the model). A client that can send
either must withhold the `@` affordance for the steer half — the shipped desktop
composer does exactly that — because the key would otherwise be read as a promise about
a draft the backend delivers as literal text.

A process told not to expand therefore advertises nothing: the app gates its `@`
picker, its inline chips and its composer tip on this key, so advertising it from a
process that would send the literal `@path` would show the user a reference the model
never receives. Clients read it exactly as they read any other key — present at `>= 1`
means the composer may offer the affordance, absent means the draft is sent as typed
and no affordance is drawn.

**The omission has TWO causes, and a client cannot tell them apart.** Absent covers
both a backend older than the key and a current one whose operator turned the expansion
off, and for the gate the two are identical (`0` would read the same way, which is why
omitting it costs a client nothing). A client should therefore answer both with one
statement of the state and may name the update as the way out: that is the cause a user
can act on, the other is a switch the operator set deliberately, and neither is worth a
second sentence the client has no evidence to choose between.

`features.commands` versions the messages endpoint's slash policy: **2** means a draft
that merely BEGINS with a command word is a message, and only a text that as a whole
IS a command is refused; **1** means every leading slash was refused. Nothing is gated
on it — no surface is withheld — and its one consumer is the refusal alert's remedy,
which differs by whether a correct client can reach that refusal at all.

"IS a command" means the word plus an argument the desktop actually consumes — a
prompt, a value from a list, or a shape the command route validates, forwards or
REFUSES (`argument_shape` / `argument_words` on the catalogue, see
[DESKTOP_CONTROLS.md](DESKTOP_CONTROLS.md)). So `/compact hello`, `/usage more
prose` and a draft that merely OPENS with `/mcp logout` are messages, while
`/mcp logout`, `/login openai`, `/move ~/x` and `/credential <key> <value>` are
still refused — each of those is a control the composer runs. The refusal case is
the one where the text's destination is another surface rather than this one:
`/credential`'s typed text is answered on `/commands` with "Enter credentials in
the masked credential form, not command text", so a whole-draft form of it is
refused on `/messages` too rather than posted as a message. The two booleans
decide FIRST and a row they carry publishes `any` rather than `none`, so a client
may read the shape alone or OR the three facts and reach the same answer.

Electron **main**, not the renderer, generates a random 32-byte token for each
managed backend lifetime. Supply it only through `LOCAL_OPERATOR_DESKTOP_TOKEN`
in that child's environment. Never put it in argv, logs, config files, build
variables, renderer storage, or URLs. Main's typed IPC adapter supplies
`Authorization: Bearer <token>` for allowlisted operations, verifies its owned
main-frame sender and rejects redirects. Browser development uses a server-side
proxy with the isolated token; client JavaScript must not receive it.

The bearer has **two sources**, and they exist for two different daemons:

1. **The environment token** above, for a backend main started itself.
2. **The claim handshake**, for a daemon main did *not* start — the one the
   user's TUI, a terminal or launchd started, which has no capability in its
   environment. Such a daemon mints `claim_key = secrets.token_urlsafe(32)` at
   startup and publishes it in its **discovery record** at
   `<config>/run/serve/<pid>.json`, `0600` inside a `0700` directory — the same
   boundary that already protects a session's `control_key`. That boundary is the
   whole story for a session's ORDINARY operations; the operations that increase
   a running gate's authority are additionally gated on a per-session operator
   capability that is never written to any record (issue #1310, see
   `docs/design/approval-authority.md`), which is why this section governs the
   daemon and not the approval gate. Main reads the
   record, finds the daemon, confirms `instance_id`, and presents the key once
   to `POST /v1/desktop/claim` as `Authorization: Bearer <claim_key>`. The key
   is never returned by a route, never logged, and never written anywhere but
   the record. A daemon the app started publishes no key at all (the
   environment already governs it, and its claim is refused with `409`).

`POST /v1/desktop/claim` is the **only** desktop route not behind the bearer,
because it is the door that bearer stands in front of — gating it would mean no
app could ever attach to a discovered daemon. It answers `200` with
`{"claimed": true, "instance_id": …}` once; `409` if the plane is already
governed (the latch is one-way — one app owns a daemon for its lifetime); `503`
if the daemon published no record and therefore no key; `401` for a missing or
wrong key.

Its body is optional and carries at most `origins`: a list of the origins the
caller's **renderer** is served from, which the claim adds to the allowlist.
Each entry must be a plain `http(s)` origin with no path, query or fragment;
`null`, `*`, a non-string, an unparseable value, or an origin the operator's own
`LOCAL_OPERATOR_DESKTOP_ORIGINS` list excludes is refused, each with its own
error detail. The field exists because a packaged renderer loads from `file://`,
whose origin is the literal `null`, which is never admittable — so without a
declaration the app could not admit the dev-server origin it is developed
against. A native caller may also simply send an `Origin` header.

**A browser can never claim**, even holding the key: a claim request carrying
`Sec-Fetch-Site` is refused. That header is attached by the browser's own fetch
stack and is on the forbidden-header list, so page script cannot forge or remove
it, while the intended caller (main) sends none. Defence in depth rather than a
capability boundary — the request that installs an Origin puts the *spender* on
the allowlist, so a leaked key must not be spendable by page script.

New routes return 503 if the backend was not started with a token **and no claim
has been accepted**, 401 for a missing/wrong bearer, and 403 for an unapproved
Origin. No-Origin requests still need the token. Origins are rejected unless
they exactly match the allowlist in force: the comma-separated
`LOCAL_OPERATOR_DESKTOP_ORIGINS` environment setting, plus whatever the accepted
claim installed. `null` is never allowed.

**A daemon is `503` or governed; there is no third state.** Accepting a claim
puts the daemon into the same posture the app imposes when it starts the backend
itself — `/v1/capabilities` flips `desktop_available` to `true`, the legacy
control surface (`/v1/config`, `/v1/credentials`, `/v1/agents`, `/v1/jobs`,
`/v1/schedules`, `/v1/models`) becomes bearer-gated for every other local
caller, and an `Origin` that is not on the allowlist loses its CORS grant
altogether. That last part — the echo, not the bearer check — narrows only when
the allowlist in force is **non-empty**: an `Origin` that is not admitted gets
no grant, and an allowlist-less daemon keeps the historical wildcard CORS. That
residual is deliberate and measured: the shipped app's renderer is loaded from
`file://`, so it sends the opaque origin `null`, and it reads `/health`
directly as its "server offline" signal, so suppressing the echo there made the
app report a healthy daemon as down. This is why the docs do **not** claim that
a claim removes the wildcard echo on every daemon: it removes it where the claim
admits an origin, and the control half above is what protects the rest. The cost
is deliberate and named: an operator's own `curl` script against a claimed
daemon starts seeing `401`, and the daemon logs an audit line naming the
instance and the origin the claim installed so that is diagnosable.

In managed mode — a `LOCAL_OPERATOR_DESKTOP_TOKEN` in the environment **or** an
accepted claim, which are one posture — the legacy `/v1/config`,
`/v1/config/system-prompt`, and `/v1/credentials` reads/writes also require that
bearer. Otherwise they would bypass the new central-control boundary. Unmanaged
legacy servers retain their old behavior; this is not a redesign of every legacy
route's security. Central Radient credential consumers (`/v1/models`, speech,
transcription and agent ZIP upload) also require this boundary in managed mode;
see DESKTOP_CONTROLS.md for their compatibility resolver and media-relay obligations.
Sensitive responses are `Cache-Control: no-store`; rejected input is not echoed
by validation responses.

Two surfaces are deliberately **outside both gate families**, so no bearer and no
claim gates them: `/v1/chat`, `/v1/sse`, `/v1/static`, and the
`/v1/models/...` sub-paths (the gate matches the exact `/v1/models` template).
This predates the claim handshake and is unchanged by it; on a daemon whose
allowlist admits an origin, a claim still removes their CORS grant from every
other origin, so a page can no longer *read* them cross-origin, while an
allowlist-less daemon keeps the echo (see the `null`-origin residual above) --
**except `/v1/static`, which drops it on every daemon, see below** -- and an
unauthenticated local caller can still reach them either way. Widening the
gate to cover them is a separate, larger decision and is recorded rather than
made here.

`/v1/static/*` is the one of those four that now carries its own hardening
(`server/utils/static_roots.py`), because it is the one that reads arbitrary files
(except the Host check below, which since P1.5 covers every route of the app):

- **The bound is the connection, not a directory list.** `lop serve` refuses every
  non-loopback bind (`0.0.0.0`, `::`, LAN addresses, non-loopback-resolving names:
  exit 1, no override flag), and the route itself serves UNCLAMPED only on a
  connection the kernel accepted on a loopback address: `path` may be any absolute
  path that resolves (symlinks followed) to a readable regular file. Anything else
  -- a non-loopback, unknown or missing accepted address (fail-closed) -- gets the
  v0.68.23 clamp: the file must resolve inside the agent home, `<config>/sessions`,
  `<config>/uploads`, the working directory of a running session, or an explicit
  root (`static.roots` / `LOCAL_OPERATOR_STATIC_ROOTS`; the settings row is now
  labelled as fallback-only). In that fallback a session whose working directory is
  `$HOME` or contains it adds nothing, a registered agent's working directory is not
  a source at all (it is writable through the ungated `PATCH /v1/agents/<id>`), a
  configured root that contains `$HOME` (`/`, `/Users`, `~/..`) is refused, and a
  dot-directory below a root (`~/.ssh` under a root at `~`) is never served; the
  `403` does not say whether the file exists and names the remedy. `..` is refused
  outright in both postures. This design is
  `docs/design/file-serving-and-surface-convergence.md` §3.
- **Host check -- every route, not just this family (P1.5, RFC §3.6).** A `Host`
  that is a DNS name other than `localhost` (or the daemon's own `--host`) is
  refused with `403` on every route of the app, so a DNS-rebinding page, which is
  same-origin and needs no CORS grant, cannot use any of them. Admitted: IP
  literals (the app dials `http://127.0.0.1:<port>`), `localhost` in its port,
  case and trailing-dot spellings, and the daemon's announced bind when it is a
  specific name; a wildcard/empty announced host fails closed -- only IP literals
  and `localhost` pass and a DNS name is refused (the former wildcard-bind bypass
  is deleted); an absent `Host` passes (HTTP/1.0 clients; no browser omits it).
  No route or client exemption exists: the shipped surfaces and the CLI dial
  `127.0.0.1` literals, and a tunnel or SSH port-forward presents the literal it
  dialed.
- **Response policy.** Every response, errors included, carries `nosniff` and a
  `Content-Security-Policy` ending in `frame-ancestors` (the app only), and no CORS
  grant is made to an origin that is not on the admitted allowlist -- including, unlike
  the rest of the legacy surface, on an allowlist-less daemon, because nothing reads
  these routes with `fetch` (`<img>`/`<video>`/`<iframe src>` are not CORS-gated).
- **Still open: enforcement.** The routes accept the Phase A token and signed
  query URLs now (the subsection below carries the contract) but refuse nothing
  on them yet; the UI change to present either is the recorded follow-up. Also
  open: a symlink swapped between the check and the open (TOCTOU -- robustness
  rather than a boundary once no root list bounds the read; the recorded fix is
  Phase 3), and the accepted `<img>`-observable residual: general mode widens
  that path existence/dimension signal to the whole disk, and it stays bounded
  only because the document CSP keeps a preview page off the network
  (`connect-src https:`, `worker-src blob:` -- pinned by a core-side test; any
  future widening is a security change through the supplements-lane review,
  RFC §3.7 item 10).
- **The former 403 class is retired.** Every UI consumer that passes a user- or
  agent-named path (composer thumbnails, message attachments, video/HTML previews,
  canvas file viewer) is served on loopback -- `~/Downloads` picks, session
  scratchpads, agent output anywhere -- so the `static.roots` remedy is no longer
  needed in normal operation. What stays open is enforcement of that
  authentication (above and below): the minting half has landed, refusing
  arrives with the design's Phases B/C.

### Local surface tokens and signed URLs (Phase A, permissive)

The remaining gap above is authentication, and this is its first phase
(`docs/design/file-serving-and-surface-convergence.md` §4). It ships
PERMISSIVE: the credentials exist, validate and are observable, but nothing
refuses on them yet. That is deliberate -- it lets every surface adopt them
over a compat window before the later phases switch enforcement on, with no
mixed-version cliff.

**The serve-record fields.** Every announced boot draws a 256-bit seed
(`secrets.token_bytes(32)`) and derives two values with HKDF-SHA256 (stdlib):
the ACCESS TOKEN below, published in the record, and a signing key that never
leaves the process. The seed is never stored. The record gains two additive
fields: `access_token` (`"<generation>.<secret>"`) and `boot_generation`; an
older reader drops them, and an older record parses with empty defaults. A
restart re-derives the secret and bumps the generation, so a token and the
record that carried it are classifiable against each other.

**Presenting the token.** A surface reads the record and sends the token as
`X-Local-Token: <generation>.<secret>`. Phase A, on the general
(loopback-accepted) posture: a valid token is validated and counted; an
invalid or stale one is treated as ABSENT -- never a refusal, and every
malformed shape classifies as invalid rather than erroring -- and the first
sighting of each stale generation logs one WARNING line (visible at the
daemon's default log level). Rooted-mode STATIC reads ignore tokens -- the
observation rides the general posture -- while the sign door accepts them in
every mode (a valid token opens it on a rooted connection too). A surface
can compare its token's generation prefix (or the `boot_generation` it cached)
against the record and re-read on a mismatch. The later phases turn a missing
or invalid token on a static GET into `401` with the stable code
`files_token_required`, so clients get one re-read-and-retry rule.

**Signed URLs for `src=` loads.** `POST /v1/static/sign` mints a URL for one
static route + path + expiry. Authentication: the local access token or the
desktop bearer; any failure is one stable `401` (the endpoint does not reveal
which door refused). Body and response:

```jsonc
// POST /v1/static/sign
{"route": "images",            // one of images|videos|audio|html
 "path":  "/Users/me/x.png",   // the path string the URL will carry
 "ttl_s": 600}                 // optional; default 600 s, cap 3600 s

// 200
{"url": "/v1/static/images?path=%2FUsers%2Fme%2Fx.png&exp=1730000000&sig=0000000000000000...",
 "exp": 1730000000}
```

**The canonical signed bytes** -- both ends build exactly this, nothing else:

```text
sig = HMAC-SHA256(signing_key, f"{route}\n{path}\n{exp}")    # lowercase hex
```

`route` is the id above; `path` is the DECODED query value exactly as the
request carries it (the URL percent-encodes it for the wire and the server
decodes before verifying -- there is no second canonicalisation dialect);
`exp` is unix seconds in decimal. The signature binds all three, so swapping
the path, the route or `exp`, editing `sig`, or using the URL after `exp`
fails verification -- which runs before any filesystem resolution, so an
invalid signature can never probe what exists.

**Replay and log exposure.** A signed URL is a bearer URL: whoever holds one
can replay it until `exp`, and it travels in the query string, so the daemon's
access log records `path`, `exp` and `sig` on every fetch. The token itself
never lands in a log (headers are not logged).

**`<video>` Range/seek lifetime.** Streaming issues many Range GETs against
one URL. Mint with a `ttl_s` covering the viewing session (up to the 3600 s
cap) and re-sign when the UI's existing version/mtime key changes
(`html-preview.tsx:137`'s re-key is the precedent); when the later phases
enforce expiry, a stale URL is a `401`-and-re-sign, not a stream failure.

The deprecated `/v1/ws` socket surface was also in that ungated set and is now
**gone** — route, mount and fan-out — so it is no longer listed. This is a
wire-protocol change, not a widening of the gate: an installed desktop build
that probes `/v1/sse/capabilities` and falls back to the socket when SSE is
unavailable or goes silent now has no second transport against this backend and
must be updated. The capabilities payload names `"sse"` alone; a client that
reads `transports` still finds it, and a client that reads the removed
`websocket` key finds no such key rather than a malformed one.

## Providers and accounts

All following responses use `{status,message,result}`. No status response
contains an API key, access token, refresh token, or complete stored grant.

- `GET /v1/auth/providers`: `result.providers` contains canonical provider rows
  with `id`, `name`, `storage_id`, `search_aliases`, `auth_methods`, `local`,
  `accepts_api_key`, `configured`, `stored_credentials`, and non-secret metadata.
  Each method carries `id`, `label`, `kind` (`browser`, `device`, `api_key`),
  `requires_secret_input`, and `paste_fallback`. Aliases are methods on their
  storage provider. The mock test transport is not an end-user provider.
  `configured` means credential presence, **not** a successful connection test.
- `GET /v1/auth/status`: redacted stored account identities and credential types.
  Environment credentials are not removable stored accounts. The result also
  carries `radient_login` and `tunnel_remedy`, because a row can be `configured`
  with an unexpired access token and still be refused by the identity provider.
  **Both are objects, not strings.** `radient_login` is
  `{"credential_id": int|null, "state": "ok"|"login_required"|"unknown"|"deferred"|"owner_missing"}` —
  the same shape as the `login` object on `GET /v1/desktop/tunnel` — and
  `tunnel_remedy` is `{"command": str, "url": str}` or `null`, the same shape as
  `remedy` there. A renderer written from a sentence that called them a state and
  a command reads a dict where it expects a string.
  `unknown` means the check could not run and never means "the login is dead".
  `deferred` is a state the store is WAITING OUT, not a failure and not an
  expired login: the refresh token's last exchange is unsettled, so presenting it
  again could revoke the whole token family and the store holds off until the
  marker expires (about two minutes, re-armed by a repeating stall) or an exchange
  resolves it. It clears by itself, so `remedy` is `null` for it and no surface
  offers a sign-in; a renderer that knows three states must treat this fourth one
  as "waiting", never as "expired".
  `owner_missing` is the fifth state: the configuration names a login this
  device does not have (logged out, account removed, or a config written when a
  different row existed). It is NOT `login_required` — a fresh sign-in is a NEW
  row and nothing re-points the tunnel configuration, so a sign-in callout for
  it can never clear the state (issue #1711) — and `tunnel_remedy` carries the
  command that does re-point it, `lop tunnel configure`. Renderers (including
  local-operator-ui) should say the tunnel's saved login is gone and offer that
  command; the sign-in sentence is wrong here.
  The verdict is decided from this machine's own credential store, but it is not
  free of the network: a stored access token outside its refresh skew makes the
  store attempt a refresh, which is a POST to a token endpoint. That one call is
  bounded (`tunnels/report.py`'s `REFRESH_WAIT_S`, 2 s) and a non-`ok` verdict is
  reused for the window the store's own cascade blocks a failed credential for
  (`VERDICT_TTL_S`, 60 s), so a partitioned network costs this poll one bounded
  wait per window and the answer on expiry is `unknown`. Both bounds exist
  because this route is polled beside an interactive login form.
  `login_required` here is the SAME condition `POST /v1/desktop/radient` types as
  `grant_invalid` (401 `radient_credential_refused`): both key on the store's own
  dead-grant verdict (`CredentialInvalidError`), which this branch also widened
  to cover a token endpoint that answers in prose (Radient's
  `{"error": "Token refresh failed: refresh token is expired or revoked"}`). A
  renderer may treat the two as one state; the vocabulary differs because this
  one is the tunnel's persisted reason (the park file, `lop tunnel status` and
  the phone's 503 all use it) and that one is a per-request refusal code.
- `POST /v1/auth/login` with `{provider: <method id>}` starts a login operation.
- `GET /v1/auth/operations/{id}` returns `id`, `provider`, `state`, `message`,
  `auth_url`, `instructions`, `input_required`, `prompt_id`, and `expires_in`.
  States: `starting`, `waiting`, `input_required`, `succeeded`, `failed`,
  `cancelled`, `expired`. Terminal responses clear the authorization URL.
- `POST /v1/auth/operations/{id}/input` with `{prompt_id,value}` answers only the
  currently pending prompt. Stale/repeated prompt IDs conflict (409). Input is
  ephemeral, masked by the UI, and must never enter the chat transcript.
- `DELETE /v1/auth/operations/{id}` cancels and joins the flow, closing callback
  listeners and pending input. Closing a status poll is not cancellation.
- `PUT /v1/auth/providers/{id}/key` with `{value}` stores an API key through the
  same AuthStore login tier as the terminal. Existing credential precedence is
  preserved; adding a key does not silently delete an OAuth account.
- `DELETE /v1/auth/providers/{id}/credentials` removes stored provider grants.
  Require explicit confirmation in the UI. Environment keys are unchanged.

Only one login may be active per backend: provider aliases share fixed callback
ports and credential targets. Operations time out after 15 minutes and only 32
receipts are retained in memory. A backend restart invalidates those receipts.
Provider OAuth implementations still own PKCE/state/callback validation and
refresh. The desktop injects a per-flow no-op browser opener and forwards the
published authorization URL to main to open **once**, not twice. Only HTTPS
provider destinations and HTTP loopback URLs are accepted. Device instructions
are display/copy content; input-required prompts are paste controls. The
QwenCloud usage-OAuth method also requires its inference API key; a device grant
alone is not an inference credential.

## Tunnel state

- `GET /v1/desktop/tunnel`: this machine's remote-access state, read-only, as
  `lop tunnel status --json` reports it. `result.configured` is false when no
  tunnel is enrolled on this machine (every other field is then a null/empty
  placeholder, and the connector state is the literal `not configured`).
  `result.cloud.source` is always `cached` here: the route answers about THIS
  machine and never waits on an upstream call, which is also the only kind of
  answer available when the login or the network is what is broken.
  `result.connector.state` is one of `parked`, `connected`, `connecting`,
  `not serving`, `stopped`, `not configured`, `unknown` (`unknown` only when a
  caller asked not to probe the loopback gateway); `result.login.state` is one
  of `ok`, `login_required`, `unknown`, `deferred`, `owner_missing`, where
  `unknown` means the check could not run and never means "the login is dead",
  `deferred` means the store is waiting out an unsettled refresh (see
  `GET /v1/auth/status` above: self-clearing, no remedy offered), and
  `owner_missing` means this device no longer holds the login the tunnel was
  enrolled with — there a sign-in cannot clear the state, so `remedy` is the
  re-point command `lop tunnel configure`. `result.remedy` is
  `{"command": str, "url": str}` or `null`: the command that clears the
  condition, with the console URL that belongs beside it. The remedy is a
  terminal command, so the UI shows it rather than running it, and this route has
  no poll-side write half. Explicit setup is separately gated below. It is an
  OBJECT rather than a bare string for that reason — the
  URL travels with the command.
  **`connector.detail` names no command.** It is one surface-neutral sentence
  that this route, `lop tunnel status` and the park file all print verbatim, and
  the TUI renders it too, so a command baked into it would be a slash command
  handed to a desktop callout (or a shell command handed to a composer). A
  renderer that wants to offer the fix appends `remedy.command` in its own
  surface's spelling: `lop login radient` in a shell, `/login radient` in the
  app's composer. The same applies to `radient_login`/`tunnel_remedy` on
  `GET /v1/auth/status`.

There is no SSE frame for this. It changes when a person signs in or edits the
console, so the app polls it on open and refetches when a sign-in it started
settles; a new frame kind would carry minutes-old news.

### Explicit phone setup (`tunnel_setup: 1`)

This additive capability does not change `tunnel: 1` or its health GET. Clients
must not expose/call setup when the key is absent. It grants the same bounded
setup authority as `lop tunnel setup apply`, not arbitrary browser-side shell
execution. The existing desktop bearer, Origin allowlist and Sec-Fetch-Site
checks apply unchanged; authentication/terms remain the existing human OAuth
flow. There is no credit purchase, package/bundle build, new grant, bind change,
revocation/re-creation of a healthy route or silent owning-account repoint.

| Route | Request | Authority |
|---|---|---|
| GET `/v1/desktop/tunnel/setup` | optional positive `credential_id` query | Local metadata/probe only: read-only auth store, no upstream read/token refresh/store creation. `quote:null`, `verified:false`, `url:null`; cached active never means verified. |
| POST same | `{\"action\":\"plan\",\"credential_id\":17}` | Explicit fresh account/quote/preparation observation, no setup mutation. Owner optional here for account choice, never for run. |
| POST same | `{\"action\":\"run\",\"credential_id\":17,\"accept_monthly_price\":\"0.05\"}` | Shared forward-only runner; explicit positive integer owner required. Price optional only when activation is not required; exact fresh amount/owner are rechecked. |

Bodies are strict (`extra=forbid`): IDs are not coerced from strings/bools, and
prices are finite nonnegative decimal **strings** (max64 characters). Plan
rejects price acceptance; run without an owner is422. Wrong/stale amount is an
expected200 blocker (`step:quote_changed`), never a charge/setup operation.
Do not parse human sentences to select a client action.

Responses use the normal `{status,message,result}` envelope. `result` contains:
- `step`, `blocked_on`, `configured`, `ready`, `verified`, `url`;
- selected `credential_id`, safely masked `identity_label`,
  `credential_choices:[{id,identity_label}]` (no token/payload);
- `quote:null|{monthly_price_usd,positive_balance,eligible,account_valid}`;
- `receipts:[{step,ok,text}]`, `done:[step]` and optional
  `billing_outcome`, `reservation_outcome`, `failure_stage`, `accepted_price_usd`;
- `remedy:null|{kind,text,command,url}`; `command` is an optional **report**, not
  authorization for a client to execute a shell command. `kind` drives the
  existing sign-in/account-choice/quote/prerequisite affordance;
- `source:local|fresh`, `request_timeout_ms`, `in_progress`, `progress:[text]`,
  `active_credential_id`. Polling exposes only fixed-copy ephemeral progress,
  not raw provider responses or another persisted setup journal.

`blocked_on` vocabulary: `none`, `login`, `choose_account`, `owner_missing`,
`repoint`, `quote`, `quote_unread`, `account`, `cloudflared`, `mobile_bundle`,
`supervisor`, `balance`, `stopped`, `verification`, `failed`, `in_progress`.
`repoint` is a ready, non-terminal blocker: the pinned credential is dead or
gone and a provable same-account successor sits on this device, so the remedy is
`kind: run` — the client renders its primary control when `ready` is true and
posts the plan's own `credential_id` back as `run`, which moves the pin. It is
not an account choice (`credential_choices` stays empty here) and answers the
same on the local poll and the fresh plan, so a client may not substitute a
credential of its own for it. Prerequisite
remedies direct an approved normal installation/preparation step; the route
never installs cloudflared or builds the interface silently. Only fresh active
cloud route + actual connected producer + gateway + healthy/protected mobile
origin gives `verified:true` and the exact URL. This is not phone-side login
or reachability proof.

One POST owns the backend slot across accounts; another POST returns409
`setup_in_progress` while it is active. Mutation additionally uses the shared
CLI/TUI/API in-process guard and existing nonblocking kernel claim over the
same journal. Healthy/no-op and default observation do not create that claim.
Interrupted creation retains its original key/payload. Request cancellation,
including repeated cancellation, and server shutdown **drain** owned work before
releasing the mutation lease, rather than orphaning blocking installation.

Request budgets are120000ms for observation/plan and900000ms for run. These
are conservative client budgets around existing bounded network/probe/bundle/
supervisor calls, not a promise of native-install latency. On expiry, response
is504 `setup_deadline` **after safe drain**; drain can exceed the nominal budget.
Never retry speculatively as a second owner—poll local state and retry the saved
journal after work settles. HTTP401/403/503 admission and strict422 validation
remain unchanged. Expected business blockers are200. A safe503
`setup_unavailable` does not imply rollback. With no completed configuration,
invalid saved `create.json` shape/required fields return503
`setup_intent_corrupt`: preserve the original file and recover its original
request explicitly; never overwrite/repair it or choose another account as a
fallback. An unused old intent is ignored when configuration already exists,
so corrupt leftovers cannot block a healthy existing no-op.

The backend contract is additive; desktop renderer consumption/design/real-device
acceptance is a separate slice, not established merely by advertising this key.

## Settings

- `GET /v1/settings`: `result.sections` has `name`, `title`, `scope`, `description`;
  `result.settings` has every registered key, label, help, kind, choices/members,
  bounds, current/default values, `is_default`, `empty_unsets`, `redacted`, the
  registry-authored search vocabulary `synonyms`, and the three annotations
  `warning`, `placeholder` and `gated_by`. Search this complete projection by
  label, help, key, the section's `title`, each choice's label and description,
  and `synonyms` - the extra words the registry authored where the row's own copy
  names the thing differently from the way a person types it (`tui.theme` answers
  to "dark mode", the hotkey rows to "keyboard" and "hotkey"). `synonyms` is
  additive and optional - `[]` for a key that carries none - and it is matched,
  never drawn: it is not copy, so it has no translation and no row paints it.
  A registry row never repeats a word it already shows (its own copy, its
  section's title, or a choice's label/description) in `synonyms`: the search
  result names the word that hit, so a duplicate would make that reason false.
  `tests/unit/test_settings_io.py` enforces it. Scope comes from the row's
  section. Desktop theme and terminal `tui.theme` are different scopes, not two
  spellings of one setting.
  The annotations are registry copy and a registry fact, not renderer inference:
  `warning` is a consequence stated for one key (the desktop draws it in danger ink,
  always visible, never behind a reveal), `placeholder` is an example for a field
  whose label cannot show its shape, and `gated_by` names the key whose value decides
  whether this one may be edited at all (the desktop disables the row and names its
  gate). They are additive and optional - `""`, `""` and `null` for a key that
  carries none - so a client that ignores them sees the response it saw before, and
  an older server leaves a newer desktop at its previous behaviour. They ride on the
  `PATCH` and `reset` responses as well, because those return the same row through
  `_view`: a client never has to re-read the collection to learn one row's
  annotations. `features.settings` stays `1` - these are added fields, and nothing is
  withheld or moved behind a new bit.
- `PATCH /v1/settings/{key}` with `{value}` writes one typed value. Integers are
  actual integers (not booleans/fractions), numbers are finite, enum choices
  preserve type identity, lists use declared string members. Unknown keys are
  404; invalid/read-only values are 422. Empty unsetting fields delete the key.
- Cascade edits use `{value: <chain map>, base: <original chain map>}`. The base
  is mandatory because unchanged rows from a stale screen must not replace
  concurrent terminal edits or flatten their stored effort metadata.
- `POST /v1/settings/{key}/reset` deletes the stored value and returns the
  authoritative row. Literal dotted keys retain the registry's exact paths.

Only registered keys are serialized, never arbitrary config mappings. Endpoint
URLs with userinfo/query/fragment content have `redacted: true` and `value: null`;
they must not be blindly saved back as null. This surface accepts only endpoints
without inline credentials/query parameters; secrets need their own masked
credential flow. A broken config returns 409 without renaming/replacing it. The
single-process write lock serializes this HTTP server's merge/write operations;
it is not a cross-process compare-and-swap guarantee.

## Canonical viewer protocol

The existing runtime attach protocol remains `client: "attach"`; desktop
adapters additionally send `surface: "desktop"` only after discovering
`desktop-watch-v1` in the runtime record's capabilities. An old runtime is refused
before dialing, since it would otherwise mistake the HTTP proxy for a person at
a terminal. Terminal and phone handshakes retain their existing defaults.

`desktop_watch` renews the connection's `{visible, can_notify}` lease for 45
seconds. Visible means the selected conversation is actually in a focused,
visible window. Delivery capability is separate: a background Electron main
process can notify without making the model believe a person is watching. Main
must not set `can_notify` when native notifications are unavailable or denied.
Expired desktop leases count neither as interactivity nor as idle-runtime
residency. The runtime's existing heartbeat re-evaluates expired leases and
restores parked-gate OS fallback. A valid desktop notification lease suppresses
that fallback, so one gate does not produce both an Electron and runtime toast.
`desktop_withdraw` is the explicit end of the `desktop_watch` lease: the bridge
sends it once the last live lease has run out (45 s with no beat), never at a
transient stream end.

`activity` is the terminal's input half of that same question, and it exists
because `viewer_watch` alone could not answer it (R6-1). `viewer_watch` says
WHICH conversation a multiplexing terminal is displaying; a conversation can be
on screen while the operator is away from the keyboard. The item ladder stands
its rung 4 down only for a conversation that is BOTH displayed and being typed
in, so an attached TUI sends `{"op": "activity", "input_at_ms": <epoch ms>}` on a
real `Key`/`MouseDown` edge, throttled by the client to one report per 10 s. The
payload is one positive integer and nothing else: the age of the newest edge is
the whole of what routing needs, and keystroke content never leaves the UI. A
runtime keeps, per attach connection, the newest stamp; the rung-4 check reads
the newest stamp among connections that have not declared they are away, and
answers `None` — "cannot tell" — when no such connection ever reported. `None`
falls through to notifying, so an old client, a silent client and a stale stamp
all keep today's behaviour. A frame whose `input_at_ms` is not a positive
integer is refused, and a refused frame is never stored.

A lease is also the one signal that CREATES residency rather than only
preserving it. While a live lease says `visible`, the HTTP bridge starts the
session's runtime in the background (`refresh_watch`), because that is term 3 of
the residency predicate's own premise: a user looking at the conversation is
about to type, and paying the child spawn inside their first click is the stall
this removes. A lease that says only `can_notify` creates nothing: it is
delivery reachability, not attention, and it never did more than keep an
already-running runtime warm.

The bounds are the ones already in place rather than new ones, and they are
worth stating exactly, because the trigger is now "a window nobody is clicking
on":

* **One runtime per session** — the engage path is shared, so a lease-driven
  warm, an explicit `POST /warm`, and a command all serialise on the same lock
  and the losers return at their own `is_cold` check. One WINNER, rather than
  one spawn: the launch loop lets every contender spawn a candidate inside the
  ~300 ms before the transcript lease is taken and the losers exit 0, so a
  command landing in that window starts a doomed second candidate. That is the
  launch loop's designed behaviour and predates this change.
* **The lease is the lifetime.** The constant that decides how long the runtime
  is kept is the runtime-side `DESKTOP_WATCH_LEASE_S` (45 s today), which the
  bridge's own subscription lease `WATCH_TTL` happens to equal — same value by
  agreement, not by construction, and they must not drift now that one of them
  governs creation. Stop heartbeating and the lease expires, term 3 stops
  counting the viewer, and the runtime's existing idle drain reaps it. The warm
  itself dies with the bridge: it lives only while some user holds it (an open
  event subscription), so a lease that arrives with no subscription is recorded
  and creates nothing, exactly as `POST /warm` without one does.
* **The aggregate is the number of FOCUSED windows, not one runtime.** `visible`
  is `visibilityState === "visible" && hasFocus()` and the app mounts one
  lease-bearing chat view per focused window, so one warm exists at a time
  (~82 MB idle measured for the runtime, against the ~283 MB the reaper budgets
  for one) while every session touched in the last ~48 s may hold one
  transiently. This is why no cap is needed today — and the assumption is
  load-bearing: a future that mounts several lease-bearing views at once (a
  split pane, a per-pane lease, a "watching" surface that asserts `visible`
  without focus) multiplies the residency by the number of panes and needs a
  real cap.
* **A failure is paced, not repeated per heartbeat.** The bridge keeps a live
  lease's warm intent across attempts, but an attempt that actually ran waits
  out a backoff (30 s doubling to a 120 s ceiling) before the next one, so a
  session whose runtime cannot start does not spawn a child every beat. The
  pace follows the ATTEMPT rather than its outcome, which is what covers a
  runtime that comes up and then dies on every beat (a late boot failure): the
  charge stands while the window is still looking, and the next beat finds the
  viewer cold with the deadline still ahead. An attempt that was refused before
  doing any work — the viewer is in owner recovery, or another engage is
  already in flight — is retried at a 1 s poll instead, which is what carries
  the warm across the recovery window a single attempt used to lose to. The
  pace is dropped as soon as no live visible lease remains (the window was
  hidden, navigated away from, or closed), so a viewer who returns is not
  charged for the last intent's failures.
* **A deliberately stopped session stays stopped.** `lop stop` (or a `/stop`
  from another surface) ends the runtime whatever the presence says, and the
  lease-driven warm refuses while the session is stopped — the same fact
  `_recover_runtime` refuses on, so a focused window's beat cannot resurrect
  the session the user just ended; `/resume` re-opens it, and only a user
  action does. The limit of the guard is the marker's own: it is this facade's
  own flag, OR the durable `stopped_at`, which is written only for a session
  that HAS wakes — a stop from another surface on a wake-less session leaves no
  trace, so the guard closes the common cases rather than the whole class. An
  explicit `POST /warm` is still not gated: it is the keystroke path, a user
  action, and it is the route that has always kept a stopped session's
  `/resume` prompt honest by routing the send into it.

`AttachedSession(surface="desktop")` carries this metadata through its existing
runtime binding/recovery path. It goes cold rather than becoming the runtime
in the HTTP process; reconnect does not resurrect an expired desktop lease. Its
`bind_runtime`, `update_desktop_watch`, and identity-checked `answer_gate` helpers
are host adapters, not another session daemon. Detach still closes only the
viewer, never the canonical runtime.

The command registry and resolver now live in `local_operator/slash_commands.py`.
The TUI imports that same registry; canonical frontend capabilities derive from
it without importing the Textual application. A desktop command UI must consume
these names, aliases, argument and prompt-consumption semantics rather than
maintain a second vocabulary.

## Canonical HTTP sessions (implementation checkpoint)

These additive routes use the same bearer/Origin boundary and `no-store` policy
as the adapters above. Command/native-action, MCP and lifecycle adapters are now
specified in [DESKTOP_CONTROLS.md](DESKTOP_CONTROLS.md). The Electron streaming,
attachment and renderer surfaces still require their own acceptance gate. Do not
enable the production composer merely because these routes exist. Legacy chat/SSE
shapes are unchanged.

`DesktopSessions` shares one `DesktopSessionBridge` per canonical 12-lowercase-hex
session ID. An agent profile is not a session ID. Creation is explicit and writes
a small `sessions/<id>/desktop.json` draft marker with the chosen cwd; it starts
no runtime. This makes a blank desktop conversation reopenable after an HTTP
restart without inventing a new session per request. Ordinary transcript/session
origin metadata remain authoritative; no `desktop` origin hides the session from
terminal/phone lists. Older sessions use their saved frontend checkpoint cwd,
falling back to the parent of the config root when no cwd was retained.

**A row says WHO opened it when an agent did.** `opened_by` is an additive,
nullable field on every `GET /v1/desktop/sessions` row:
`{"agent": str | null, "label": str | null, "session": str | null}`, and `null`
on every row a person started. It is populated only for a session an agent opened
as a WORKSTREAM the operator asked for (`lop exec --workstream`, whose
`origin.json` reads `agent-workstream`) — the one machine-started population that
is LISTED rather than hidden — and it carries the OPENING session's role, task
label and session id, read from that session's own marker at creation time.

Why it exists: the 2026-09-18 incident was not merely that a machine-started
session appeared in the sidebar — it was that the row was indistinguishable from
one the operator had opened. A listed workstream therefore has to name its owner,
or the fix would repeat the confusion with the row visible instead of hidden. The
three member names are FROZEN (`local_operator.resume.OPENED_BY_KEYS`): the
renderer is written against exactly them, and a rename here would surface as an
empty label rather than as an error. A member that could not be read is `null`,
never guessed, and the key is always PRESENT (as `null`) so a client cannot read
its absence as a claim. Every other listing reaches the same fact through the
same predicate — `resume.is_user_session` — so the sidebar, `/resume` and the
phone list cannot disagree about which rows exist to be offered.

**A new conversation can be born on a chosen model and reasoning level.**
`model` is an **optional, additive** field of both `POST /v1/desktop/sessions`
and its `preview` twin, carrying the same three fields the canonical frontend
state publishes for a conversation's model — `{provider, model_id,
reasoning_effort}` — so a picker row can be handed back unmodified.
`reasoning_effort: null` means "no level chosen", not "this model has no
ladder": the conversation is then born on the configured `model_effort` (clamped
to the model's ladder), so a level nobody picked is never stored and never
replaces the machine's configured one.

- **Omitted or null ⇒ unchanged.** The body, the `desktop.json` marker (still
exactly `{version, cwd}`) and the launch are byte-for-byte what an earlier
client produced.
- **A pick of a model with no level is not a pick of a level.** The marker
records `reasoning_effort: null`, and the pane, the child's construction and the
first turn's admission row all resolve the machine's configured `model_effort`
(clamped into the picked model's ladder) — exactly what a launch that named no
model resolves. The model's own default rung is a seed, not a choice: it is never
STORED. It IS carried when the machine configures no level, because it is then the
machine's own resolution — and it has to travel explicitly rather than be left
out, because the birth sample rides the owner's model RPC as well as the spawn
environment and that RPC rebuilds the spec from the model's metadata, reseating
the conversation on the seed.
- **Rendered before it is refused, never after.** An unknown provider, a model
id the provider's catalogue does not serve, a pair that cannot be resolved into
a spec, or a level the model's ladder does not offer is refused with `422`
(`detail.code` ∈ `provider_unknown`, `model_unknown`, `model_unavailable`,
`effort_unsupported`) on **both** routes, which apply the same admissions in the
same order — working directory, model, target — and so answer the same refusal
for the same body. Refusals happen before anything the REQUEST would write,
including the create route's receipt claim, so a corrected retry of the same
`request_id` still creates. Two scopes are stated rather than implied: the
directory and model admissions are pure reads (a `stat`; the catalogue and the
metadata cache), while the target admission builds the registries `create` would
build anyway, and on a fresh root that materialises `<config>/agents` — the same
carve-out the `preview` route documents. A retry of a request that SUCCEEDED is
answered from its receipt without re-running any admission, so a working
directory that has since vanished does not turn a success into a failure. A
catalogue that cannot be enumerated offline (an aggregator on a cold cache, a
local endpoint) is not a refusal: an unserved pair then surfaces at the first
turn, exactly as it does today.
- **Preview answers the readings for the conversation that would be created** —
the identity *and* the spec the first turn will run on, from the same synthesis a
cold open uses — while staying session-less and side-effect free: no directory, no
marker, no receipt row. With a `model` that is the picked pair at the level it will
run at; with **no** `model` it is the CONFIGURED pair, resolved through the same
model metadata, so the effort ladder and the level are answered for an unpicked
draft too. (A config-only projection answered an empty ladder and no level, which
hid the desktop strip's effort chip and left its picker unreachable on every new
conversation.) Which field is whose, stated precisely: the LADDER
(`reasoning_efforts`) and the LEVEL are MODEL-derived and answered here; the
WINDOW is model-derived here but ACCOUNT-derived in a real cold open, which may
apply account metadata (`resolve_context_metadata`) and a window the account's plan
scopes. A draft must not read account metadata at all (a synthetic stickiness key
would move a real account's stickiness), so an account-scoped window can still
differ between this payload and the first cold frame.
- **Create stores the choice in the marker** (additively, under `model`), and
the FIRST turn is born on it: the plane seeds the cold viewer from the marker,
which carries it into the spawn (`LOP_MOBILE_CHILD_PROVIDER`/`_MODEL`/`_EFFORT`
plus the explicit-selection override), so the constructed spec, the first
frontend snapshot, the first provider request and the selection row journalled
at admission all agree. The choice is stored in **normalised** form (provider
alias resolved, level lowercased).
- **The journal wins.** The seed applies only while the conversation has no
selection of its own; once its leased owner has journalled one — including a
later `/model` switch — re-opening or resuming resolves from the journal and the
birth seed is not re-applied. A marker naming a pair or level that no longer
exists degrades to the configured default (or the nearest rung of the model's
remaining ladder) rather than failing an open.
- Advertised as `features.draft_selection: 1`. A client that does not see it must
keep a draft's model and effort chips **inert** rather than dispatching into a
`422`; `features.draft_preview` alone means the backend can only *report* the
readings.

| Endpoint | Request | Result inside `CRUDResponse.result` |
| --- | --- | --- |
| GET `/v1/desktop/sessions` | `limit` 1..500, default100; `include_archived`; and with the `session_catalogue_page` key `scope_kind`, `scope_name`, `cursor`, `with_counts` | `{sessions:[...],truncated,limit,degraded,next_cursor,cursor_missing,scope,counts}` - canonical rows plus explicit desktop drafts, then the first page's extras: **every running row** below the window (head and scoped pages alike) and, on the head answer only, the off-page pinned rows |
| GET `/v1/desktop/sessions/search` | `q` (<=256 chars), `limit` 1..500, default100 | `{sessions:[{id,name,mtime,forked,rank,body_match}],query,limit}`, best match first |
| POST `/v1/desktop/sessions` | `{request_id, cwd, target?, model?, draft_id?}` | `{session_id}`; cwd must exist; a `draft_id` materialises that draft (unknown/expired → a fresh id; already materialised → `422` `draft_already_materialised`) |
| POST `/v1/desktop/sessions/draft` | `{request_id, cwd, target?, model?}` | `{draft_id, replayed?}`; registers an in-memory warmable draft — no directory, no runtime, no listing row (`session_draft_warm`) |
| POST `/v1/desktop/sessions/preview` | `{request_id, cwd, target?, model?}` | `{frontend: <wire sync payload>}` for a session that does not exist |
| POST `.../{id}/working-directory` | `{request_id, cwd}` | `{cwd,label,outcome:cold\|rebound\|unchanged,will_wait}`; gated by `features.session_move >= 2` AND `features.frontend_replace >= 1` |
| GET `/v1/desktop/sessions/{id}` | optional `entry_ts=1`, `open_frame=1`, `condensed=1`, `display_mode=by-turn\|by-response`, `hide_cross_session=0\|1` | snapshot frame below (**read envelope**); flags apply to the page embedded in `payload.history` (`open_frame=1` = §"The open frame", `condensed=1` = §"Condensed transcript loading") |
| GET `.../{id}/history` | optional `before_id`, `around_id`, `limit` 1..500 (default 100; default 12 / max 50 when `condensed=1`), `entry_ts=1`, `open_frame=1`, `condensed=1`, `display_mode=by-turn\|by-response`, `hide_cross_session=0\|1` | `{entries,has_more,cursor_missing}` (**read envelope**); for a peer-owned id a cold page is served from the OWNER's stored journal, and an unservable one is `cursor_missing: true` (read envelope, §"A read never needs an answering owner"). `entry_ts=1` asks for the per-row `ts_source` vocabulary — see §"The history entry envelope"; `condensed=1` adds `condensed`, `condensed_state`, `collapsed_segments`, `next_before_id` — see §"Condensed transcript loading" |
| GET `.../{id}/history/span` | required `from_id`, `to_id`; optional `after_id`, `limit` 1..500 (default 400), `max_bytes` 65536..4194304 (default 1572864), `entry_ts`, `journal_order`, `supplements`, `diff_bindings`, `inline_ui` | `{entries,has_more_in_span,next_after_id,remaining_rows,journal_generation?,journal_order_state?,inline_ui?}` (**read envelope**) — bounded forward raw slice for lazy bar expand (`condensed_history: 1`); local sessions only |
| GET `.../{id}/files` | optional `scope=family\|self`, `kind`, `origin`, `highlighted=0\|1`, `q`, `sort=recent\|name\|kind\|modified\|created\|size`, `order=asc\|desc`, `limit` 1..200 (default 100), `cursor` | `{state,revision,scope,sort,order,total,counts,rows,next_cursor,cursor_reset,stat_complete,scan}` — the per-session file index (`session_files`); see §"The per-session file index" |
| GET `.../{id}/user-attachments` | — | `{state:ready\|unsupported\|unavailable,items,truncated}` — every document and picture the USER attached, oldest first, metadata only (`session_attachments`); see §"The user-attachment inventory" |
| POST `.../{id}/user-attachments/{digest}/materialise` | — | `{path,name,size_bytes,created}`; copies a user attachment's retained bytes to `<session scratchpad>/generated/` so open/reveal/copy-path have a real, correctly named file (`session_attachments`) |
| POST `.../{id}/files/{file_id}/materialise` | — | `{path,name,size_bytes,created}`; copies a digest-only artifact to `<session scratchpad>/generated/` (`session_files`) |
| GET `.../{id}/bridge-cards/{entry_id}/body` | — | `{v:1,items:[{message_id,conversation_id,state:admitted\|pending\|held\|refused\|not_admitted\|unavailable,body?,source?:local\|hub,hold?:{class:awaiting_review\|transient,held_for_s},reason?:signed_out\|other_account\|not_member\|deleted\|hub_unsupported\|offline}],more,card?:{received_at?:ISO-8601 UTC,thread_reply:bool}}` (**read envelope**) — what one inbound Team Bridge card's messages are to THIS viewer (`team_bridge_card_body`; relay twin `/api/sessions/{id}/bridge-cards/{entry_id}/body`). Keyed by a `team_bridge_message` row (404 otherwise); `body` is UNTRUSTED markdown; ≤20 items, rest counted in `more`. Sources: the local display store, local hold/reservation state, then the hub's admitted-only history read — never the classification fetch |
| GET `.../{id}/files/{file_id}/content` | optional `Range` | raw bytes (200, or 206 for a `Range`) of one row of a PEER's conversation, fetched from the owner on miss and streamed; local sessions answer 404 (`remote_files`); see §"Remote files" |
| POST `.../{id}/files/{file_id}/download` | — | `{path,name,bytes,sha256,created,origin_device}`; lands one row of a PEER's conversation on THIS device (`remote_files`); see §"Remote files" |
| POST `.../{id}/messages` | `{request_id,text,images?,mode?:prompt|steer}` | `{status:admitted|queued,command_id,duplicate,detail,replayed?}`; `queued` is a durable inbox row (a busy live-inbox owner, or any local session that is cold, recovering or not yet `owner_reachable` — made durable before waiting on runtime bind/warm; staged image/file refs and dictated `input_mode`/`input_path` ride the row and `stt_receipt_ids` are claimed once after queueing — see §"Admission and retry semantics") |
| POST `.../{id}/commands` | `{request_id,command,args?,images?}` | `{command,result:SlashResult,replayed?}` |
| POST `.../{id}/answers` | `{epoch,request_id,value,question_index}` OR `{epoch,request_id,approved}` OR `{ask_id,answers,images?}` / `{ask_id,decline:true}` | runtime receipt; stale runtime/request/question409. A **queued ask** is answered by `ask_id` with NO epoch check (an ask outlives the owner that queued it), and the refusal is the ask's own sentence (expired / already answered by `<surface>` / already declined) as a `409`. **`dismiss`** (`features.ask_dismiss >= 1`): `{ask_id,dismiss:true,reason?}` with `reason` one of `answered_in_chat` \| `moot` (default `moot`) puts an OPEN ask away — the fourth body shape, and the same epoch-free queued-ask door. It carries no `answers`/`decline`/`revise`/`images` (a body that does is a `422`), it is accepted while the agent is RUNNING (mid-turn the receipt reaches the model at the runner's next boundary; an idle live session holds it with no turn), and it **boots nothing**: a session with no live owner is settled by the no-boot door, and only an owner that is present is dialled. `200 {detail:"dismissed"}`; the ask's own sentence as a `409` (already answered / already dismissed / relayed / team-bridge / not in this session's queue). `dismiss:false` is the same statement as omitting it; `reason` without `dismiss` is a `422`. A relayed or team-bridge OPEN ask stays refused — it is settled where its own model reads it. A body with neither answers nor `decline:true` is a `422`: `decline:false` is not a way to answer with nothing **`images`** (`features.ask_attachments >= 1`): at most 8 `{question_id,data_b64,mime_type}` objects, valid only beside `answers` (never with `decline`, `revise` or a gate body); every `question_id` must be a key of `answers`; the whole body is capped at 900,000 B. A violation of those shapes is the route's generic `422` (`The request has invalid fields.` — the validator's own sentence is not surfaced, so a client pre-gates the shapes). An owner runtime that predates image answers refuses the answer in words (`this session's runtime predates image answers; update the runtime or send the answer as text`, a `409`) and records **nothing** — the text is not kept without its pictures; a secret question refuses images. The images are stored once and the ask row publishes REFS only (`attachments: {question_id:[{attachment,mime_type,bytes}]}`, `null`/absent when none); the model receives them in question order. Revisions stay text-only. **`consent_bearing`** (`features.ask_consent_bearing >= 1`): an ask answer or revision receipt is `{detail, consent_bearing: bool}` (`null` on a decline, a gate answer, a dismissal or a bridge decision: a decline is never consent, whatever proof was presented). `true` only when this backend holds the operator capability of the runtime it answered (it started that runtime) and presented the proof, so the runtime stamped `desktop`; `false` means the runtime stamped `unverified` — the answer is recorded and settles the ask but can never authorise a delete or move (incident a-48e3: a runtime started by the wake supervisor). Computed server-side from the attach handshake; a body field of that name is a `422` (`Answer` forbids unknown fields). A peer conversation always reads `false`. A hint for the card, never consent itself |
| GET `/v1/desktop/asks` | — | `{asks:[PendingAsk + {session_id,cwd}]}`. An OPEN row also carries `user_messages_since` and `last_user_message_at` (ms) when the writing runtime could count them — how many operator messages were admitted after the ask was raised, and when the latest one arrived, for the card's "N messages from you since this was asked" line. ABSENT (never `0`) means the writer could not count it: an older runtime, a session with no operator message yet, or an ask older than the runtime's retained window. `0` is a fact and draws no line. Index-backed: served with nothing running, from `<config_dir>/asks/<sid>.json`. **The key is a plain list here**: unlike a session frame, its presence is NOT the queued-ask capability proxy — this route only exists on a build that has the feature, and an empty list is the ordinary "nothing is waiting" answer |
| GET `.../{id}/events` | optional `epoch`, `after_seq`, `frontend_replace=1`, `entry_ts=1`, `open_frame=1`, `condensed=1`, `display_mode=by-turn\|by-response`, `hide_cross_session=0\|1` | authenticated SSE, `data: <DesktopSessionFrame>` (**read envelope**). `entry_ts=1`, `open_frame=1`, and `condensed=1` govern the page embedded in the open frame's snapshot, exactly as on `GET .../{id}` |
| POST `.../{id}/watch` | `{subscription_id,visible,can_notify}` | `{lease_seconds:45}`; disconnected/wrong-session ID404 (**read envelope**; the visible lease still creates residency) |
| POST `.../{id}/notified` | `{completion_token}` | `{claimed:bool}`; cold, never marks read |
| POST `.../{id}/seen` | `{completion_token,human?}` | `AttentionState`; default current completion, or explicit retained reply (below) |
| POST `/v1/desktop/attention/seen` | `{items:[{session_id,completion_token,human?}]}`, 1..500 items | `{read:[<store state>], superseded:[session_id], unknown:[session_id]}`; cold, 200 even when nothing cleared |


### Pre-engaging a new chat (`session_draft_warm: 1`)

A brand-new chat's first send otherwise pays the whole cold engage inline — the
`/warm` story above, for a conversation that does not exist yet. A renderer that
sees `session_draft_warm` may move that engage off the send path:

1. On the pane's first keystroke, `POST /v1/desktop/sessions/draft` with the same
   `{request_id, cwd, target?, model?}` body `create` takes. It runs the SAME
   admissions, registers an in-memory draft, and answers `{draft_id}`. The mint
   writes NOTHING: no directory, no marker, no runtime. Its `request_id` IS
   journalled, so a retry (a StrictMode double-effect, a lost response) returns
   the same id — two ids for one pane would warm two runtimes.
2. The pane opens `GET .../{draft_id}/events` and beats `POST .../{draft_id}/watch`
   with the subscription the stream published, exactly as for a session. THEN it
   fires `POST .../{draft_id}/warm`. The ordering is a precondition, not advice:
   a warm whose only bridge user is its own request is cancelled when that
   request returns (see the `/warm` note below).
3. On send, it posts the ordinary `create` body with `draft_id` added. A
   REGISTERED draft is used as the session id and consumed; unknown / expired /
   evicted / lost (a daemon restart) mints a fresh id — the warm was wasted and
   the send still works; an id that already became a conversation REFUSES with
   the typed `422 draft_already_materialised`, because answering it with a
   different, empty conversation is the one thing this contract must not do.

**What a draft unlocks, and what it does not.** A draft id is not an
authorization surface: exactly five routes resolve it — `snapshot`, `history`,
`watch`, `warm` and `events` — and every other door (messages, commands, answers,
interrupt, move, children, the lifecycle routes) refuses it exactly as it would
refuse an unknown id, until `create` materialises it and it becomes an ordinary
session id with every refusal ladder unchanged.

**Lifecycle, stated honestly.** The registry is in memory: a 30-minute TTL, 32
entries (minting at the cap evicts the oldest), single-use, and LOST on a daemon
restart. A draft's warm DOES engage a runtime, and the engage leaves exactly two
bookkeeping files in the draft's own session directory — `.execution-lease` and
`.session.pid` (measured) — which every listing ignores: the catalogue ranks by
the transcript and the mail spool, and a row needs the `desktop.json` marker
that only `create` writes. An abandoned pane therefore leaves no visible row
anywhere and its runtime exits through the ordinary residency drain; `create`
tolerates that residue directory, and its marker write is what materialises the
session.


### Scoping and paging the catalogue (`session_catalogue_page: 1`)

A bare `GET `/v1/desktop/sessions`` answers the WHOLE listing: on a store of a few hundred
sessions that is a multi-second read, and a large group's conversations can fall
past the page entirely -- so a collapsed group's badge under-reports and
expanding it draws "No chats yet" over real conversations. A client that sees
`features.session_catalogue_page >= 1` may instead ask for one group's page and
walk it by cursor:

| parameter | type | default | meaning |
| --- | --- | --- | --- |
| `scope_kind` | `team` \| `agent` | - | filter the page to one binding; the two halves travel together |
| `scope_name` | str <=64 | - | the team or profile display name |
| `cursor` | str <=256 | - | an opaque position taken from a previous `next_cursor` |
| `with_counts` | bool | false | include the per-group census |
| `limit` | int 1..500 | 100 | unchanged: the page size **within** the scope |
| `include_archived` | bool | false | unchanged |

The answer carries four more fields, always present and defaulted -- which is how
a client tells "this answer is not paged" apart from "this server is too old to
page it":

* **`next_cursor`** -- the resume position of the page's last row. It is non-null
  **exactly when `truncated` is true**; the two are one fact.
* **`cursor_missing`** -- true when the request carried a cursor this server could
  not use: unreadable, minted for another scope, or from a token version this
  server does not know. The answer is then the scope's FIRST page. An unusable
  cursor is never an error, because a cursor can outlive the shape it names.
* **`scope`** -- the scope the answer belongs to, echoed so a page landing after
  the group was collapsed can still be attributed to the request that asked.
* **`counts`** -- the census, present only with `with_counts=true`. Its POPULATION
  is the one a default list can draw: **visible sessions that are not archived**.
  Every default list in the app hides archived rows, and a badge inflated by rows
  the panel cannot show is a badge that invites a person into an empty group. The
  request's own `include_archived` still governs which ROWS come back; a client
  that asks for archived rows gets them and the counts do not move.

Refusals are named (422, `{code, message}`): `scope_name_required`,
`scope_kind_required`, `scope_kind_unknown`, `scope_name_too_long`. An
out-of-range `limit` keeps the framework's own generic validation detail, exactly
as it did before this key existed. An empty scope is not an error: it is a 200
with an empty page and a census entry of 0, because a team with no conversations
yet is a legitimate state and a name in `attachment.json` outlives the registry
entry it came from.

A first page carries TWO populations of extras, and they are different promises.
**Every running row** below the window -- ``status_code`` a Running code
(``approval``, ``answer``, ``busy``, ``wedged``, ``waiting`` or ``delegating``)
or ``background_work`` true -- is appended to the first page of ANY scope, head or group: the ranking puts work in progress behind every
unread completion, so a page bound can leave a live turn out of the answer
entirely, and a row the client is never handed is one it has no way to ask for
again. **Off-page pinned rows** are appended to the **first page of the head**
only: the pinned set as a whole rides the answer the Pinned section is drawn
from, and a later page is merely the scope's continuation -- a scoped answer
cannot speak for the pinned set, and a pinned extra there would be a row outside
the scope that asked for it. Both populations ride in the page's own order,
below every page row; a row whose own rank the walk reaches still comes back
there as an ordinary row -- the row union is id-keyed -- but it is never a
second extra.

`POST .../{id}/seen` with `{completion_token}` is the default read receipt,
and **a 2xx from it means this
conversation is read**: `unseen: false`, the receipt advanced through the token's
sequence, both computed inside the same write transaction that admitted the call.
Two 409s are refusals that move nothing, and both mean the caller is looking at a
result the conversation has moved past: `unknown completion token` for a token
this conversation never published, and `superseded_completion_token` (a machine
`code` in the body, see `local_operator.session.attention.SUPERSEDED_TOKEN_CODE`)
for a real but no-longer-current one. Neither refusal carries state — the remedy
is for the caller to re-read its own attention state and acknowledge the token
that names, which is the projection it is already subscribed to. The receipt
contract itself, including the anchors and the mobile parity, is in
[ATTENTION.md](ATTENTION.md).

**Retained direct reply (opt-in).** When the displayed `human_unread` names
an older token A than the current completion B, send
`{"completion_token":"<A>","human":true}` to read A only. This strict boolean
is optional (default `false`) and travels to the owner for a remote session.
The owner still compares against its current direct reply: a newer direct
reply supersedes A. On success apply the returned state: `human_unread` clears
but `unseen` can stay true and `completion_token` still names B. Without the
opt-in A is superseded while B is unread. Do not send the flag for B.

#### Clearing a pile (`POST /v1/desktop/attention/seen`)

The bulk sibling of that receipt, for the sidebar gesture that clears every
mark at once. The body carries the completions the CLIENT rendered — one
`{session_id, completion_token, human?}` per row — and the server derives the
conversation identity from the session id, so a caller cannot write a receipt
for a conversation it could not enumerate. There is no "mark everything read"
form; the sweep is refused by construction rather than by policy (see
ATTENTION.md, R10). `human: true` opts in **per item** as above; a batch-wide
flag is rejected (422).

Per item, in input order, inside ONE write transaction:

| Verdict | Meaning | What the caller may claim |
|---|---|---|
| `read` | current completion, explicitly targeted retained reply, or already read; includes the post-write state | the target is read; check `unseen` for broad state |
| `superseded` | a real completion of that conversation that a newer one has replaced; nothing written | nothing — the row stays unread, and the receipt names it |
| `unknown` | no such completion: a session this machine has no directory for, a foreign root, or a token never published | nothing |

**No silent partial success.** The three buckets are the answer, so a batch
that clears nothing is still `200` — a non-2xx would make a client discard the
partial result it did get — while a per-item failure is `unknown` for that item
rather than a 404 for the call. A store failure (`sqlite3.Error`) goes through the
shared classifier (`session/store_failures.py` — the same module the TUI's
`/unread` (formerly `/notifications`) consumes, so one store cannot be described two ways), which
splits it by condition: contention (`SQLITE_BUSY`) answers the retryable `503`,
a full volume `507` `store_out_of_space`, and a store this process cannot read or
open `500` `store_unavailable`. Each call writes inside a single transaction, so
no refusal can describe a partial result: the contention and full-volume arms say
in those words that nothing was written, and the unreadable-store arm says the
write could not be made.

**Both receipt routes compose their own sentence** (`receipts_refusal`) rather
than publishing the classifier's — this one and the per-session
`POST /v1/desktop/sessions/{session_id}/seen` beside it: the classifier's copy
belongs to the send path ("the message could not be written", "send it again"),
and a receipt clear has no message in it and sends nothing. The codes, the
statuses and the log levels are the shared ones — a client keys on the code — and
the sentence says what the route was doing, condition by condition:

| condition | status / code | message |
| --- | --- | --- |
| contention | `503` `store_busy` | `Read state is busy right now, so nothing was written. Try again in a moment.` |
| volume full | `507` `store_out_of_space` | `This computer is out of disk space, so nothing was written. Free some space on the volume holding <root>, then try again.` |
| unreadable store | `500` `store_unavailable` | `The read state could not be written. Retrying will not help; check <root> and the disk it is on.` |

A `store_busy` answer is never an instant refusal -- it arrives only after the
store's own bounded retries are spent (`AttentionStore` attempts twice against a
5 s lock window each, `_CONTENTION_ATTEMPTS = 2`, `_BUSY_TIMEOUT_MS = 5000`,
plus a 0.2 s pause between attempts, so up to ~10 s and ~12 s worst case), and
client timeouts and loading states should be sized for that window.

`422` covers the malformed bodies: empty, more
than 500 items, a session id that is not 12 lowercase hex characters, a
token that is not a UUID, and any unknown field (`extra="forbid"`, like every
other body in this module).

Each `read` entry is the store's own state dict — byte for byte what
`GET /v1/desktop/sessions` publishes as a row's `attention` — and deliberately
**not** `AttentionState`: that model defaults `supported` to `null`, and the
renderer's merge honours only `undefined` as "inherit what you were told", so a
`null` would switch off its visible-read receipt for a row this batch just
cleared. The store's dict has no such key, so the wire omits it and the merge
inherits.

The renderer performs the whole gesture in two steps, and neither is a refresh:
send the rows whose `attention.unseen` is true and that carry a
`completion_token`, then merge `result.read` into the store. It does not wait
for a feed frame and does not re-fetch the catalogue — a `sessions.list` costs a
per-row preview scan, which is the cost the feed exists to remove. Every other
window and surface converges on its own (the feed's `attention` frames, the
TUI's catalogue poll, the phone's revision scan), because a bulk write moves the
same `SUM(acknowledged)` term of the store revision every other acknowledgement
does.

Gated by `features.completion_ack_bulk == 1`, a key of its own rather than a
bump of `completion_ack`: a client that does not see it must neither draw the
control nor send the op, while the per-session receipt has to keep working
against a backend that lacks the batch route. The desktop app's native IPC gate
covers the op by name (`guardForegroundReceipts`), because a read receipt stays
a foreground act: a hidden or minimised window may not clear marks.

Create/message/command `request_id` is a canonical lowercase UUID string, reused
for a retry of the **same** operation. Answer `request_id` is instead the pending
gate's opaque ID, and answer `epoch` is the **runtime** epoch from frontend state,
not the HTTP stream epoch. Approval booleans and question indices are strict.
Answer bodies are never retained in the HTTP receipt journal or echoed back.

### Moving a live session (`POST .../{id}/working-directory`)

A live session's working directory can be changed with the route the terminal's
`/move` is built on: one shared implementation, so both surfaces answer "where
does this session work" the same way. `cwd` may be relative or carry `~`, and it
resolves against the **session's** current directory (not the server process's),
so `../sibling` means what the user sees. `outcome` is `cold` (nothing was
running; the next engage spawns in the new directory), `rebound` (a runtime was
retired and its successor is owed) or `unchanged` (the session was already
there; nothing was written and nothing was retired).

**At most once.** The request is receipted with `retry_safe=False`. A row that
FINISHED replays its stored receipt; a row still PENDING is answered `409
Request outcome is indeterminate. Reconcile session state before issuing a new
request` and is never re-executed — a relative target re-resolved against the
directory the first attempt may already have moved to is a second move
(`child/child`), and an absolute one can undo a later accepted move. A client
that still wants the move mints a NEW request id; it must not re-id an
indeterminate relative path.

**Refusals.** An ordinary refusal is a `409` carrying the session's own
sentence: mid-turn, a runtime too old to be moved, work that arrived during the
retire, an absent or unenterable directory, a marker that cannot be read or
written, another client attached (below), or an older desktop window (below). An
UNKNOWN owner outcome is NOT a refusal: if the retire request left the process
and no definitive answer came back, the owner may already have accepted, so the
answer is `503 {"detail": {"code": "move_outcome_unknown", "message": ...}}` — the
named-condition shape this ladder already uses (the `code`/`message` pair sits
under `detail`, which is what the shipped error handler and the desktop client
both read) — nothing is rolled back, and the
client reconciles before claiming either directory. A client must not treat
every move failure as a 409 refusal.

**Exclusivity, and why it is bounded.** A move is honoured by retiring the
runtime, and every facade attached at that moment engages a successor from its
OWN cwd, so a second attached client would ask for a runtime in the directory IT
believes in and the loser of that race decides where the session works. The route
therefore refuses while another actual attach is registered (`409 … open in
another terminal or attached client. Disconnect that client, then move again.`)
and while a mounted desktop viewer cannot render the replacement frame below
(`409 … Update the desktop app, then move again.`). Several desktop windows
behind ONE bridge are one attach and are unaffected: the owner counts attach
CONNECTIONS, not windows or visibility. The owner enforces the fence itself and
only for a caller that saw `exclusive-move-v1` in its attach capability list; an
owner that does not advertise it gets the `/reload` update guidance rather than a
silent unguarded retire. A TUI-initiated `/move` keeps the legacy,
non-exclusive shape — mixed-viewer target propagation is a non-goal of this
release, not something it solves.

Two facts a client must not assume away. **Durability:** the new directory is
written to this session's `desktop.json` marker and to the bridge's own `cwd`
*before* any runtime is retired, so a server restart or a bridge eviction resumes
the session where it was moved to; a refused move restores both. Two designed
exceptions, both reported as indeterminate rather than hidden: an unknown owner
outcome keeps the target, and a rollback that could not run leaves the marker at
the target while the facade returns to the owner's directory. A later move
settles that state against the LIVE OWNER'S OWN RECORD — never against the marker
alone, which is a copy the failed operation wrote — and repairs the durable copy
when the owner's record proves it stale. **Re-engage:** the successor is started by the retire
frame on the bridge, not by this request — the runtime leaves by the `retiring`
route (never `stopping`), which flips the viewer cold and engages a replacement
easily, and the successor's own bind is what publishes the new `frontend.cwd`
that settles the working-directory chip. A client therefore paints its own
optimistic value and lets the stream confirm it, rather than treating this
receipt as proof that the successor is up.

**The replacement frame.** A move installs the accepted directory on the facade
without the owner's epoch or sequence moving, so it cannot travel as an ordinary
`frontend.update`: that delta carries the owner's UNCHANGED clock, and a renderer
that requires a newer sequence drops it — leaving a mounted viewer painting the
old directory forever, with no successor frame to repair it in the cold case. The
bridge instead publishes, synchronously and exactly once per accepted move,
`frontend.replace`: `{session_id, epoch, seq, type, payload:{frontend, cold}}`.
The outer `epoch`/`seq` are the BRIDGE's own cursor (so the frame is ordered
against every delta around it), `payload.frontend` is the whole bounded
`FrontendSync` carrying the true owner epoch and sequence, and there is no
`history` field — this replaces the paint projection, it does not reset the
conversation. It is replayable, and a renderer applies it only when the outer
epoch matches the active stream and the outer `seq` is newer than the cursor it
held BEFORE the frame; duplicates and out-of-order copies are ignored.
Negotiation is additive: the events stream accepts `frontend_replace=1` and
`features.frontend_replace: 1` advertises it.

The route is advertised as `features.session_move`, which is **2** from the
exclusivity fence and the replacement frame onwards. A renderer must offer the
move controls only with `features.session_move >= 2` AND
`features.frontend_replace >= 1`; a move refuses before mutating while any
mounted subscriber has not negotiated the flag, so no successful move can leave
an already-mounted viewer showing the old directory. A renderer that does not see
those keys keeps its read-only working-directory chip; a typed `/move <path>`
must report the same degradation rather than firing a request such a backend
answers with a 404. `move` itself is NOT an owner command: a bare `/move` still answers a
`native_action` with destination `session.move`, which asks the renderer to open
its picker and claims nothing ran.

`GET /v1/desktop/sessions/search` is the CLI's `/resume` search over HTTP: the
same `local_operator.session.session_search` implementation the TUI picker and
the phone daemon run, so a query that finds a conversation on one surface finds
it on the others. It matches the session's displayed name, its id, an exact
case-insensitive substring of the conversation body (from the cached digest
index, re-digested only for transcripts that changed), and — when the query is
not already answered precisely — a bounded soft tier (prefix, word-order, edit
distance <= 2 on words of 4+ characters). `rank` is the relevance tier
(0 name, 1 id, 2 body, 3 soft) and `body_match` says the conversation is why the
row surfaced, so a client can label a row it would otherwise show with no
visible reason. `rank` is NOT MEANINGFUL when `q` is empty: an empty query is
the store listing (every session, newest first) and nothing matched anything, so
the tier is the constant 0 rather than "this matched on its name". A client that already holds the catalogue should merge these
results into the rows it has rather than replacing the list, and must skip the
whole call when `/v1/capabilities` does not advertise `features.session_search`
— an older backend answers 404 there.

Images use the runtime's `{data_b64,mime_type}` shape (png/jpeg/gif/webp), at most8;
the encoded message/command body must fit900,000bytes. Empty prompts without an
image, invalid base64 and a text that as a whole IS a command on `/messages`
return422 before runtime binding; a draft that merely BEGINS with a command word is
accepted as a message (`features.commands >= 2`). The existing Electron request
transport currently has a smaller262,144byte body budget: this checkpoint does not
claim larger native image uploads work.

The command endpoint now accepts every shared canonical command and alias.
Runtime controls return actual SlashResult data; native/interactive controls return
typed destination, arguments and form/source/submit metadata, never fake execution
success. See [DESKTOP_CONTROLS.md](DESKTOP_CONTROLS.md) for all 35 rows and explicit
frontend responsibilities.

**Every action receipt the desktop viewer declares is admitted here, once.** The
runtime defers that submit to the client whose auth frame declared the receipt
type (`SLASH_ACTION_RECEIPTS`), and the desktop viewer declares all of them, so
the bridge admits the request — for `team_attached`, `agent_attached` **and
`goal_set`** — under the original request UUID, with the body's images, and
records it in `result.admission`. The renderer must not independently re-submit
that consumed request. A receipt whose `data.request` is empty carries no action
(a detach, a listing, a status), and staged images do not turn one into a turn.

`admission.status` is a ONE-WORD answer to "did the owner take this text", and it
is the field a renderer branches on:

| `status` | means | `detail` | caller action |
|---|---|---|---|
| `admitted` | the owner acknowledged the admission | the owner's own sentence (`prompt admitted`, `steering queued`) | treat the text as delivered; what becomes of the turn comes from the events and the durable history, never from this field |
| `pending` | the acknowledgement had not arrived when the receipt was sent; the request was written to the owner's connection, unacknowledged | `pending; the owner has not acknowledged it`, or `pending; the steer into the turn already running is not acknowledged yet` when the text went to the steer path | **wait — do NOT re-issue.** The text is with the owner and may already have been delivered, so a second submit under a new id duplicates the turn. The user row through the event relay is the confirmation, and `admission.failed` reports a late failure |
| `failed` | the owner, or the transport, answered with an error — the request was **not** admitted | a vetted sentence naming the reason (`failed; the owner did not answer in time`, `failed; the session owner could not be reached`, an enumerated admission refusal) | the text was NOT delivered: re-issue it under a NEW request id |

The wait before `pending` is bounded (2 s, well inside the client's 15 s ack
deadline) and returns the instant the owner answers, so a receipt is never
withheld for a running turn's duration and the ack deadline is never reached.
`admitted` and `pending` are therefore both prompt answers to the same question;
they differ in whether the owner had answered yet, and neither implies the turn
completed — the canonical events and durable history remain the authority for
that. Retrying under the SAME id replays this receipt rather than re-delivering
the text, in every disposition: `pending` and `failed` are honest answers for
THIS id, and a re-issue therefore takes a NEW one.

**A submit is ACKNOWLEDGED on the stream before the runtime is engaged.** The
receipt above is the authority on whether the owner took the text, and on a
session with no runtime it is seconds away — the submit POST carries the cold
engage (spawn, import, construct, bind), measured at p50 2.6-9.5 s — so until it
lands the viewer has nothing to paint and the user is told nothing. The host
therefore publishes an `admission.accepted` frame on the SESSION's stream
(`{request_id,mode}`) BEFORE it acquires the bridge, i.e. before anything can be
engaged, and the viewer treats it as "the host has this request and is starting
the runtime for it" — never as the owner's acknowledgement, and never as the
turn having run. It is not emitted at all by a daemon that has latched against
new work, and a retry under the same id replays its receipt without a second
frame.

**And it is RESOLVED, on the same stream, by whatever follows it.** Because the
acknowledgement precedes everything that can refuse the request, an
`admission.failed` frame with the SAME `request_id` is published when the inline
admission is refused — an unreachable runtime, an owner that leaves
mid-admission, a daemon that latches after the acknowledgement. A viewer reads
the pair as one submit; a caller that only reads HTTP sees the same outcome as
the 5xx it was answered with. Without the outcome a mounted viewer — and every
later viewer that replayed the acknowledgement — would hold a promise that never
resolves, which is a defect rather than an omission (review round 1, R1).

**"At most once" is per ATTACHMENT and bounded, not a global guarantee**, and the
qualifier is the honest half of it: the dedupe memory lives on the bridge
(`ANNOUNCED_ADMISSION_HISTORY`, 64 ids), it is cleared when the epoch rolls, and
a session with no attached viewer has no bridge to publish on at all — so a
client must treat both frames as notices about the connection it is reading, the
same way it treats everything else on the session stream. What a client can rely
on is the pair's ORDER and its correlation: same `request_id`, and the outcome
never before the acknowledgement.

**An admission that fails is ANNOUNCED, not logged.** Two paths reach the same
frame. The DETACHED one (`/commands`) has already sent its receipt — `pending` —
so the failure has no caller left to reach. The INLINE one (`/messages`) has
already acknowledged the submit on the stream (see "A submit is ACKNOWLEDGED"
above) even though its caller is still on the line. Either way the host publishes
an `admission.failed` frame on the SESSION's stream — `{request_id,mode,status,`
`detail}` where this host submitted the turn itself, `{request_id,command,status,`
`detail}` for a dispatched `/commands` receipt, with the same vetted `detail` in
both — where the mounted viewer reads it, and the log line stays for an operator
looking at the process.

The frame is LIVE AND RETAINED **for the life of the attachment**, and that
qualifier is the whole of what it promises. A viewer already connected reads it,
and so does one that connects while something else still holds the session (a
mounted viewer is itself a holder, and the frame is replayed to a second
connection on the same facade). A viewer that arrives AFTER the session went cold
does not: in the case this frame exists for — a `pending` receipt with nothing
else holding the session — the failing admission IS the session's last holder, so
its release detaches the bridge, and the next attach rebuilds the facade with a
NEW epoch and an EMPTY replay — the one act that discards the retained frame is
the reconnect that came to read it, and the `after_seq` a reconnecting client
holds belongs to the dead epoch anyway. **This frame is an in-session notice, never a
durable record of the failure.** A client that must know whether the text was
delivered reconciles against the transcript — the user row such a text produces —
and against the receipt, which still reads `pending`. A `pending` admission that
SUCCEEDS announces nothing: the user row appearing through the event relay is the
confirmation, exactly as for any other admitted prompt.

Set `/goal <text>` while a turn is running therefore behaves as it does on one
Enter in the terminal: the text is steered into the turn in flight rather than
parked, and the reply is never withheld for the running turn's duration.

### Following a running child's own trajectory (`.../children/{job_id}/trajectory`)

A child's conversation can be read without a runtime (the child transcript
route), and while the child RUNS its events are retained in memory on the job
that launched it — the serialized child events the runtime is already relaying
to its parent, each stamped with a monotonic `_lo_seq`.
`POST /v1/desktop/sessions/{session_id}/children/{job_id}/trajectory` hands that
retained window over **and subscribes this connection to its appends, in one
call**; `DELETE` of the same path releases the subscription.

`{job_id}` is the **job id** the session's roster publishes (`/snapshot`'s
`jobs[].id`), not the child's session id. The retained window lives on the job,
every lookup beneath this route is job-keyed, and a child that ran more than one
attempt has several job ids over one session directory — a reader holding one of
them must be shown that one. A job id that is not one of this conversation's own
child jobs is refused `404 {"code": "child_not_found"}`, the same refusal on the
same terms as the child transcript route.

**The reply is the seed, not an acknowledgement:**

```json
{"rows": [{"type": "message_update", "delta": "\u2026", "_lo_seq": 41}],
 "base_seq": 7, "total": 63, "trajectory_length": 63,
 "watchers": 1, "joined": false,
 "available": true, "reason": null}
```

`rows` are the events the runtime retains for that job — what its own
`job_trajectory` op pages and what the live append stream extends — neither
re-stamped nor re-ordered, and with each `_lo_seq` appearing **at most once** (the
first occurrence wins, at its own position), so a reader folds them through the
SAME reducer it uses for the parent's live events. `base_seq` is the `_lo_seq` of
`rows[0]`. `total` and `trajectory_length` both count the window this reply
carries and are equal by construction: after a successful load the reply IS the
whole retained window (the pager loops until the owner's own total is reached), so
"what this reply carries" and "what the runtime retains for the job" are the same
window. Neither is the roster row's own `trajectory_length` — that one is the
follower's COPY of the runtime's number and it drifts in both directions (it lags
the window just read, and it is inflated by the duplicated rows the seed drops) —
so a reader that wants the runtime's own figure reads the roster row it already
has, and a reader that wants the window reads these rows.

The dedupe is the runtime's job because the race is the runtime's: the
subscription is taken BEFORE the window is paged, and the owner computes each
delta against its own last published window, so a run of rows emitted in that
overlap is delivered twice — once inside the seed and once as an append. Measured
on a live child: 16 re-opens, 17 rows for 15 distinct stamps, the repeated pair
being `turn_start`/`message_start`. An APPEND may therefore still repeat a row the
seed already carried, which is exactly why the rule below is a stamp watermark
rather than a position.

`watchers` and `joined` say what the call did to the session's shared count:
`watchers` is how many readers hold this child's window after it (`1` for an open,
more when it joined one a sibling window already had live) and `joined` is
`watchers > 1`. Every `POST` increments and one `DELETE` releases one, so a client
that re-seeds without unmounting (a rotation, a double mount) accumulates a
reference; these two fields are what make that visible at the call that caused
it, instead of at a release nobody sends.

**A reader may rely on identity, never on order.** The seed arrives over HTTP
while appends arrive on the session's event stream, and either may overtake the
other — the runtime subscribes BEFORE it pages the window, so an append can land
before the seed does. A reader applies an append **iff its `_lo_seq` is greater
than the highest stamp it has already applied**. That one rule makes the
interleave safe in both directions: a seed that arrives after an append discards
nothing (the appends it already holds are at or below the seed's maximum, so the
seed contains them), and one that arrives first cannot lose rows (later stamps
only add). Rows carrying no stamp — an older runtime, a restored roster row —
fall back to position.

**The appends ride the session's existing stream; no second subscription is
opened.** They arrive as `job_trajectory_appends: {job_id: [row, …]}` on
`frontend.update`, beside `changes`, with `job_trajectory_replacements: [job_id]`
naming any job whose rows were dropped to keep the frame inside its byte budget:
the marker means the window is a REPLACEMENT rather than a suffix, so a reader
resets that job's local rows to exactly what the frame carried. **Both fields are
per-job and opt-in.** A session whose reader has loaded no job receives `{}` and
`[]` — byte-identical to the frame an older backend sends — and a session with
several loaded jobs receives each of them. The rows are byte-bounded by the
runtime (newest kept, oldest dropped), so a client must not trim them again: what
it is given is what the socket could carry, and a job that lost a row is the one
named in the replacements list.

**The opt-in is per SESSION BRIDGE, not per subscriber**, and that is the scope a
client should build against. Two `GET …/events` streams on one session share one
bridge, so once ANY window has loaded a job, every subscriber to that session's
stream receives that job's rows: a second subscriber that never opened the child
sees them too, and pays their bytes on every frame for as long as a sibling's
reader is open. That is deliberate rather than an oversight — every subscriber to
a session's stream is already authorised for that session, the rows are the
runtime's bounded projection, and the app holds ONE subscription per session by
its own doctrine, so in the app there is exactly one subscriber and nothing extra
is ever fanned out. Scoping per subscriber would need a load-to-subscription
identity the client must echo on every `POST`, and getting it wrong fails to a
silently empty child page, which is a worse bug than a few bounded rows.
**Follow-up**: per-subscriber scoping, with the load naming the subscription it
serves. Until it exists, opening a second stream on a session means seeing the
rows of whatever another window has loaded.

**Releasing.** `DELETE` is a RELEASE, not an unconditional unsubscribe: several
windows can watch one child through the same session bridge, and the count is per
job, so closing one window leaves the others' stream live. Both the release and
the `POST` that opened the window state what is left or what it left behind
(`{"watching": bool, "watchers": int}` and `"watchers"`/`"joined"`), so a client
can see an accumulation at the call that caused it rather than at a release it
never sends. A release never BUILDS a bridge — a cleanup must not be the request
that attaches a session — so a session with no resident bridge answers
`{"watching": false, "watchers": 0}` rather than being refused, while a
malformed session or job id IS refused (`404 child_not_found`): a value that could
not name a child is not a cleanup target, so send a release only for an id you
loaded. Send it on unmount: until the last reference is released the runtime
keeps relaying a window nobody is reading. Nothing about the CHILD changes on a
release — a reader is never load-bearing on a child's execution — and the rows
stay cached on both sides, so reopening re-seeds cheaply.

**When there is nothing to follow**, the answer is a `200` with `available:
false` and a `reason` TOKEN, never an error:

| `reason` | means | the reader's move |
|---|---|---|
| `no-owner` | no owner is attached, the owner is too old for the subscription op, or the connection dropped mid-fetch | retry on the next pulse |
| `unsupported` | this job type records no trajectory at all (`bash` rather than `task`) | stop asking |

`available: true` with `rows: []` is a third state and the opposite of both: the
job DOES record a trajectory and none has been relayed yet, so the reader keeps
polling. A settled child answers like a running one — its retained window is
there until the job is swept — so a reader opened after the child finished still
sees its final events.

Capability: `features.subagent_trajectory` (see the keys table).

**The seed body is the one unbounded path here, and leaving it so is deliberate.**
`rows` carries the whole retained window (≤500 events) in a single HTTP body,
where the frame path is bounded to 262 KiB against a 1 MiB line. Measured bodies:
3.6 KB for 14 text rows, 24.6 KB for 87 — so the risk lives entirely in
TOOL-RESULT-sized rows, and the trigger to watch for is a reader opened on a
~500-row window of large results. A bound must ship with a page route (this op has
none to fall back on, so trimming the seed would silently truncate a child's
history instead of letting the reader fetch the rest), which is why it is a
follow-up rather than part of this op.

### Messaging a child from its reader (`.../children/{child_id}/{messages,model,recall,pause,status}`)

Capability: `features.subagent_messaging` (see the keys table). Design contract:
`docs/SUBAGENT_COMPOSER.md` §3.6. The child reader's composer is the PARENT's
composer, pointed at one subagent: the same `Prompt` body, the same attachment
upload (`POST /v1/desktop/attachments` is content-addressed, not session-scoped),
the same receipt journal keyed by `request_id`. Each route is one control op on
the parent's runtime; the child is addressed by the job id the roster shows.

| Route | Body | Answer |
|---|---|---|
| `POST …/children/{child_id}/messages` | `Prompt` verbatim (`text`, `images`, `files`, `audio`, `input_mode`, `input_path`, `inline_ui`) + `delivery?: steer\|queue\|both`, `resume?: bool`, `model?: "provider/model_id"\|"inherit"` (resume only). `mode` is ignored — a message to a child is always a steer. | `{status: "admitted", command_id, job_id, outcome: injected\|queued\|resumed, resumed_from?, detail}`. `job_id` is the CANONICAL id after the call: a resume returns the NEW child's id and the old id keeps resolving to it. |
| `POST …/children/{child_id}/model` | `{request_id, provider?, model_id?, effort?}` — omit the pair to change effort alone | `{detail, model_label, effort, effort_choices}` |
| `POST …/children/{child_id}/recall` | `{request_id, command_id}` — the id of a queued send | `{recalled: bool}` (`false` when the row already ran) |
| `POST …/children/{child_id}/pause` | `{request_id, reason?}` | `{detail, job_id, outcome: "paused"}`; the child becomes resumable |
| `GET …/children/{child_id}/status` | — | `{job_id, status, live, paused, resumable, streaming, queued_steers, input_ready, model{provider, model_id, label, requested_label}, effort, effort_choices, audio_capable, session_id, label}` — the composer's header facts, read once on open; the roster row's `streaming`/`queued_steers`/`input_ready`/`paused` fields keep it current between reads. |

Refusals carry a `code` beside the ladder's `text`, and `resumable` on every
child-op refusal, so the reader keys on the condition rather than the prose:

| Status | `code` | Meaning / what the reader does |
|---|---|---|
| 404 | `unknown_job` | the id names no job of this conversation |
| 404 | `foreign_job` | the id is a job here but not a subagent (a `bash`/`video` row has no composer) |
| 409 | `child_not_live` (`resumable: true`) | the child settled or is paused: offer "send to resume" (repeat the send with `resume: true`); `model`/`pause` are refused the same way — pick the model ON the resume |
| 409 | `attachment_missing` | a `files` digest is no longer in the store; nothing was sent — remove and re-attach |
| 409 | `model_refused` | the owner refused the pair/effort (unknown model, no such level) |
| 422 | — | an oversized body (`Prompt` bounds: 8 images, 8 files, 1 audio) |

What lands in the child is a real user row, never a parent aside: the text is
wrapped in `<operator-message>…</operator-message>` and the row's
`provider_payload.hub_receipt` marker reads `{actor: "operator", surface:
"desktop", steer: true, body}`, which the child reader renders as "You" rather
than as a hub exchange. The parent is told once, as an aside coalesced per job,
that the operator spoke to its child. Stopping a child from the reader is the
existing `POST …/jobs/{job_id}/cancel`: a `task` row stopped there is attributed
(`ended_by: operator-desktop`) exactly as one stopped from the TUI.

### A read never needs an answering owner

Every route in the endpoint table marked **read envelope** answers from the
durable transcript even when the session's runtime is alive but not answering.
Its ATTACH is one bounded attempt and never a refusal: `READ_ATTACH_BUDGET_S`
(2.0 s) is a deadline for that whole attempt — the dial, its welcome and the
canonical sync — so a read that does not land answers cold inside the budget
rather than raising, whatever the owner is doing. The read-envelope
routes are exactly those whose answer exists without an owner, and the list is
closed: `GET .../{id}` (snapshot), `GET .../{id}/history`, `GET .../{id}/events`,
`POST .../{id}/watch` (the presence beat), and the five session-scoped GETs whose
rows come from the checkpoint, the local registries or the config store —
`GET .../{id}/mcp`, `GET .../{id}/variables`, `GET /v1/desktop/skills`,
`GET .../{id}/failovers` and `GET .../{id}/command-entities`. Everything else
that takes a session — every mutation, every receipt, `/warm`, `/interrupt`,
`/move` — keeps the control envelope, because none of those can be served
without the owner that admitted them.

`GET /v1/desktop/skills` splits by form the same way: its `cwd` arm (home when
omitted) answers for a folder with NO session — no bridge is taken — while the
`session_id` form in the list above keeps the read envelope, so that entry stays
true for it. A composer reaches the sessionless form behind
`features.skill_catalogue`.

`GET /v1/desktop/mcp` is outside that list because it is outside the session: it
answers the MCP catalog from the config files and the grant store for a folder, so
there is no owner to wait for at all. Its optional `session_id` is an ENRICHMENT, not
a dependency — an already-bound runtime in that same folder may overlay live
statuses inside a 2 s bound, and a cold, silent or foreign one degrades to the
config answer rather than to a refusal. That is the whole reason the key exists
(`features.mcp_catalog`): the Settings page must be able to list servers on an
install with no model configured, which is the install that could not start a
session to ask. The two writes beside it are the same shape: `POST /v1/desktop/mcp`
takes one control, and `POST /v1/desktop/mcp/credentials` takes the MCP credential
body (`{name, values, confirmed_replace?}`) plus the same optional
`cwd`, plus ONE request-only field, `header` — the `add_key` form, where the server
declares no `${ID}` for a key to fill, so the request also names the header the key
travels in and the server binds `headers[<header>] = "${<id>}"` before storing the
value. `header` is request-only: no response, no catalog row and no fixture carries
it, because what crosses back is the row's own `auth.secret_refs`. A `header` on a
row the catalog does not offer `add_key` for (an OAuth server, a server that
already sends a credential header, a stdio server), or with more than one id, is
`200` with `code: "invalid_target"`, and the whole code vocabulary of that route is
in [DESKTOP_CONTROLS.md](DESKTOP_CONTROLS.md).

`features.plugins >= 1` adds `GET /v1/desktop/plugins?cwd=…` and
`POST /v1/desktop/plugins/install` (`{id, cwd?}`). Both return the desktop
`result.data.items` list with `id`, `name`, `kind` (`builtin` or `mcp`),
`description`, `installed`, `enabled`, `server_name`, `setup_action`, and
`docs_url`. As with MCP, an omitted folder or `~` means the owner's home. The
shelf is a release-owned list, not a browsing or arbitrary manifest-install
endpoint. `installed` reflects the store and matching global config; `enabled`
reflects the chosen workspace. Only an effective shelf-owned MCP exposes its
`server_name` for the existing Integrations controls. Native state comes from
the native store, and those cards do not install through this route.

Installs are desktop-bearer authenticated and local-transport only. They write
a fixed global definition, or no-op on the same install, without contacting a
provider. `cwd` checks the workspace for collisions; it does not select a
write scope. A conflicting name returns `409` with `detail.code: "exists"`;
an unlisted ID returns `404` with `detail.code: "unknown_plugin"`. Native
(`native_google`, `native_microsoft`) and `provider_setup` rows reject installs
with `409` / `operation_unavailable`. Only `oauth` and `token` install: continue
via the existing MCP sign-in or encrypted key route respectively. Slack and
HubSpot require provider setup; managing a pre-existing provider-specific config
remains in Integrations. The shelf never accepts a token, exposes a manifest,
or starts an OAuth flow. The phone relay does not advertise this feature.

`plugins` defaults to the last destination in More. A sidebar layout PUT
that omits it (an older app) keeps its stored region and nearest surviving
neighbor there, or appends it to More if it was never positioned. A PUT that
includes it explicitly sets its position, including when resetting to defaults.

`POST .../{id}/watch` is the one route whose envelope is WIDER than that budget,
and it says so rather than leaving it to be discovered: after the attach it
re-states the viewer's presence lease to the owner, bounded by
`_DESKTOP_WATCH_ACK_BOUND_S` (5 s) — the LEASE's own bound, not the read's — so a
silent-but-connected owner answers the beat in ≤ 2 s + 5 s while the snapshot,
`/history`, `/events` and the five GETs above stay inside the budget. The hint is
best-effort by design (design D2.1): its TTL expires it and the next beat (15 s)
states it again, and clamping it to whatever remains of one request's budget would
make a lease renewal's patience depend on which request happened to arrive first.

A read makes ONE bounded attempt to attach to an existing runtime and then
serves the cold facade. It never answers `503` for a session that exists on
disk, and it never starts a runtime: `POST .../{id}/warm` (fired on the first
keystroke) and a live **visible** `/watch` lease remain the only creators, which
is what keeps a GET side-effect free on a 100-row sidebar sweep. The attempt is
bounded because a runtime that is merely busy will answer again as soon as its
loop is free, while the durable answer — the same transcript `/history` reads —
is available the whole time: with a silent-but-alive owner the read used to be
refused after ~15 s, while the identical rows came back in 0.02 s with no owner
at all.

The same rule holds for a conversation ANOTHER device owns, and there the
"durable answer" has a different source. A peer's runtime is the only thing that
can serve its display window, so a cold one — idle-exited, or deliberately
**stopped**, which no engage may warm — used to answer `/history` with
`{entries: [], has_more: false, cursor_missing: false}`: byte-identical to a
conversation with no rows, which is the defect
`docs/design/mesh-cold-read-stored-history.md` fixes. The page now comes from the
OWNER's stored journal, served by the OWNER's own relay over the mesh (the op
`net_session_history`, capability `view`), through the same reader and the same
visibility filter the owner's own `/history` uses — never from this device's
`<root>/sessions/<id>`, which for a peer's id is absent or a different
conversation wearing the same id (`mesh-session-mobility.md` §3.4). Three
consequences a client can rely on:

* **an empty page on a peer means the OWNER HAS NO ROWS**, because an answer that
  could not be produced is not published as one (below);
* **entries carry their own `ts`**, unlike the wire path's serve-time stamp — the
  source is journal rows, not messages, so the ordering and the timestamps are
  the owner's own (`id`/`ts`/`type`/`payload`, the shape a local page has). Such
  a row is `ts_source: "entry"` — every row on a local page is, for the same
  reason. See §"The history entry envelope: where a row's `ts` came from";
* **a read starts nothing on the peer**: no runtime is spawned and no lease is
taken, which is what makes a stopped session readable at all and keeps the GET
side-effect free across the mesh too;
* **a page can come back SHORTER than `limit`**, and then it says so: the reply
travels as ONE mesh record (8 MiB), so the owner serves as many of the requested
rows as fit — newest first, `has_more: true` for the older ones it left behind,
which the same `before_id` cursor then pages back — rather than letting the frame
oversize and take the whole peer link down with it. A single entry too large to
fit that record is refused by name (`page_too_large`), which a reader sees as the
unservable page above.

When the stored page cannot be SERVED — this device has no relay, the peer
refuses for any reason but the one below, or the hop expires — the answer is an
empty page marked
`cursor_missing: true`. That is the contract's existing word for "this page cannot
be trusted as complete", and it is deliberately not the open path's refusal
(`409 session_is_remote`): the session exists and the row resolved, so the reader
is missing a TRANSCRIPT, not a SESSION. A renderer must therefore never claim
exhaustion over a peer page whose `cursor_missing` is true — the same rule it
already applies to a local page it could not anchor.

### A peer conversation follows the owner's current access (`403 remote_view_denied`)

Rows and state a peer's stream delivered are served to a new reader only while
that stream is live. While it is down, the snapshot, `/history` and `/events`
answer as on a first open: the owner's stored page, or the unservable page above.
An `epoch`/`after_seq` cursor does not resume in that state (`gap: true`). A stream
that was already open is not interrupted, and continues when the owner is back; one
opened meanwhile is sent `gap` and a new snapshot then.

When the owner answers that this device may not view the conversation, those three
routes answer `403` with `detail.code` `"remote_view_denied"` and a sentence naming
the device. `/events` does so before the stream starts. So do the other reads of
the conversation's own state (`children/{id}/status`, `mcp`, `variables`,
`failovers`, `skills`, command entities, `profile-action-status`) when they are the
first to hear it. The answer is about now:
every read asks again, so the next one after access returns is an ordinary `200`
under a new `epoch`. A device that cannot be reached never produces this code.
Local conversations are not affected.

### An unresolved id is not a missing conversation (`409 session_unresolved`)

When this device cannot place an id at all — the id is not local and the peer
listing does not hold it — the answer used to be the shared `404` for every
reason, and the two reasons are not the same fact:

* **every device answered, and none holds the id** — the honest `404`
  (`"Requested session, profile, team or subscription not found"`). Unchanged.
* **a device did not answer the read that missed** — this device does not know
  whether the conversation exists. The answer is `409` with `code`
  `"session_unresolved"` and a sentence naming the devices that stayed **silent**:

  ```
  a1b2c3d4e5f6: build-box did not answer, so this conversation may be on that
  device. Retry once the connection is back; /network doctor diagnoses the link.
  ```

  (One line on the wire; wrapped here. With two silent devices the list is
  coordinated — `build-box and radiant-m4` — and the clause reads `one of them`.)

The distinction is the point: a renderer maps the `404` to `missing` and paints
"This conversation is no longer on this machine" with the composer refused — a
deletion claim this device cannot support about a conversation the user is
looking at. `session_unresolved` is deliberately **in the same 409 family as
`session_is_remote`** (the conversation is not known to be gone) and just as
deliberately a **different code**, because the remedy differs: there is no device
to name, only a connection to wait for.

What a client may rely on:

* **the sentence headlines what the devices DID, not what the id is not.** It
  opens on the silence (`<id>: <names> did not answer`), never on the resolution
  miss: "could not be resolved" is this product's own wording for NOT FOUND
  (the UI's `mini-copy.ts` captions its *missing* state that way), so opening with
  it would state the reading this whole code exists to prevent.
* **the sentence never claims ownership, and never pins one device as the
  holder.** Silence is not evidence about WHERE the conversation is — with more
  than one silent device the sentence says "one of them", and a silent device is
  named only as a device that did not answer. A device the membership never named
  still appears, as the app's own `"unnamed device"` (`resume.UNNAMED_DEVICE`).
* **absence is never stated.** The sentence says where the conversation may be
  and stops; it does not report it deleted, and it does not raise the deletion
  word in order to deny it either (design round 1, D2).
* **the state carries no transcript, no row and no seed** — it is a resolution
  answer, not a session. Nothing is created or written on this device for it.
* **it is not a retry loop's answer.** One resolution, one answer: the silence
  and the rows come back from ONE call (`peer_rows.read_listing`), which is the
  one listing read a miss pays, so the refusal cannot cost a second fan-out and
  cannot report a silence older than the read that missed.
* **`/network doctor` is named bare, deliberately.** It is the only spelling
  valid on both surfaces: `/network doctor <device>` is rejected by the CLI's
  parser (`doctor` declares only `--peer`) and `/network doctor --peer <device>`
  is mangled by the TUI's own translation of the command. A refusal that names a
  device in the pointer must use `--peer` and is CLI-only.
* **it inherits through the door**: `sessions.get` (snapshot), `/history` and
  `/events` all reach it through the same error ladder, so a client sees one code
  for one situation whichever read it made. The same miss refuses with the same
  sentence on the shell: `lop --resume <id>` (its startup pre-check composes it
  from the same read, for a real session id only — the bare `--resume` sentinel
  and a path-shaped string keep their own refusals) and the TUI's in-app
  `/resume` (the `viewer_factory` arm in `cli.py`, which guards the mid-session
  path). `lop network <verb>` resolves through its own refusal taxonomy
  (`session_unknown` / `peer_unreachable`) on the id-resolution path; it can still
  raise `session_unresolved` through `open_remote_viewer` when a row resolved from
  the cache and the later open then misses, so the composer is shared there too.

**The surface contract (the UI lane's half, `mesh-wire-honesty.md` §S2):** an
unresolved id must not be presented as a deletion and must not close the
composer; a Retry/reconnect affordance replaces "Start a new chat" as the only
action offered. A `404` keeps today's behaviour exactly.

**The boundary, stated** (QA round 1, Q2): the state covers silence *reported by
this device's own relay* — "a device the relay named as not answering" — because
that is the only silence signal the listing read carries. If this device's **own
relay** is stopped or unreachable while the peer is up, every peer is unreachable
from here, no row arrives, and the answer is still the shared `404`. That is the
documented residual `peer_rows.park_edges` also records (a whole-relay failure
has no answered/not-answered signal to read); it is not a regression, and no peer
row is on the user's screen to contradict it. Do not read this code as covering a
relay-wide outage.

One limit is stated rather than hidden: the genuinely-unknown `404` copy ("no
longer on this machine") is the UI lane's to refine — this route does not change
it, and nothing here is a claim that it is accurate once every device HAS
answered.

The snapshot frame reports WHY it is cold, in a TOKEN rather than a sentence
(the copy belongs to the app, the same discipline `code` follows in the error
ladder), and it also reports an in-flight attempt:

- `cold_reason: "no-runtime"` — no pid holds this session's transcript lease.
  Also the default a reader must assume for a cold frame from a backend that
does not send the field at all.
- `cold_reason: "owner-silent"` — a pid DOES hold the lease and did not deliver
  canonical state inside the budget. A stuck (wedged-heartbeat) record and a
  live pid publishing nothing dialable both land here rather than being
  reported as "no runtime", which is a claim the registry has not made.
- `cold_reason: "owner-leaving"` — the record carries a `leaving` phrase: the
  runtime has committed to a handover and is finishing work in flight first.
- `cold_reason: null` — the frame is live.
- `attaching: true` — the dial authenticated and its canonical state has not
  arrived yet. The reads keep answering from disk, and when the sync lands the
  bridge publishes the rollover (`frontend.update`, new epoch, full changes,
  `cold: false`) that the renderer already handles for a canonical epoch change.
  An authenticated dial is RETAINED for that purpose, bounded by a hard landing
  deadline (30 s): an attach socket is a residency term of the runtime's own exit
  predicate **for a VISIBLE panel** — `runtime.server.attach_clients` counts a
  desktop client only while its lease is live and `visible` or `can_notify` — so
  a viewer that has given up must hand the slot back, and a background read that
  asserted `visible=false` was never pinning the process to begin with.

Both fields are ADDITIVE and DEFAULTED (`cold_reason` null, `attaching` false),
so a renderer that predates them reads exactly what it read before. They ride the
snapshot, `frontend.replace` and `frontend.update` frames, computed together so
no frame can state one and contradict another.

The CONTROL routes keep their refusal, because a request that was not admitted
must be able to say so: `503` with `{"detail": {"code": "runtime_unreachable",
"message": …}}` — the same envelope the move refusal uses (`{"detail": {"code":
"move_outcome_unknown", …}}`) — for a session-scoped unreachability, distinct
from a `503` that is the server not answering at all. Clients key on the `code`; the sentence rides along
for the ones that do not.

A control call against an owner that IS reachable but does not answer inside
the desktop control envelope (`DESKTOP_CONTROL_ATTACH_S`, 3 s over the whole
dial + sync) is answered `503` with `{"detail": {"code": "runtime_busy",
"message": <the same sentence>, "retryable": true, "retry_after_ms": 2000}}` and
a `Retry-After: 2` header, instead of spending 15 s on the welcome and answering
`runtime_unreachable`. `runtime_busy` means the runtime is alive and busy (a loop
mid-turn, a long synchronous step): resending the SAME request id is safe
(admissions are at-most-once by the receipt journal) and will very likely
succeed shortly. `runtime_unreachable` keeps its meaning — nothing could be
dialled — and carries no retry fields. Every field is additive: a client that
predates them reads the unchanged sentence.

The 3 s is PER CALL, and it starts once the call holds the facade's bind lock.
Control calls to one conversation still dial one at a time, so a second call
issued while the first is waiting on the same silent owner is refused after
about twice the envelope (measured: 3,034 ms then 6,046 ms, both
`runtime_busy`), and N concurrent calls stack to about N × 3 s. Reads are not
part of this queue. `retry_after_ms` (2 s) is deliberately shorter than the
envelope: it is the pause before the next attempt, and the retry spends its own
3 s waiting for the owner, so refuse + pause cycles keep three attempts inside
a 20 s client deadline.

### Fork boundary on history pages

Local `/history` pages (raw, open frame and condensed) and the history page in
`snapshot` may include `forked_at`: the positive, finite Unix time in seconds,
including fractional seconds, when **this conversation** was forked. A nested
fork carries only its own boundary. The field is page metadata, not a journal
row: it remains the same across pages and renames, even before the first new
user message. It is absent for the original, peers, older servers and missing
or invalid origin stamps. Do not infer it from the title or session start time.

### The history entry envelope: where a row's `ts` came from

A `snapshot` or `/history` page is a list of entries, and every entry is
`{id, ts, ts_source, type, payload}`. `ts_source` is ADDITIVE: a daemon that
predates it omits it, and an older renderer drops an unknown key (the entry
model's extra policy is `ignore`), so nothing here breaks in either direction.
It exists because a row's `ts` has three provenances, and a renderer that treats
them as one orders a turn wrongly:

| `ts_source` | what `ts` is | how a consumer must treat it |
| --- | --- | --- |
| `"entry"` | the row's TRUE entry time (seconds): the moment the owner wrote the journal entry | safe to order by and to display |
| `"unstated"` | `null`: no instant exists for this row | order by position/arrival and display **no** time; never default it to `0` |
| `"served"` | a transport arrival approximation — the moment THIS machine served the page | NOT a stated instant: do not order it as a clock and never display it as the message's time |

The vocabulary is CLOSED: those three strings and nothing else.

**The consumer contract** (the renderer's half). A row without a true stamp is
ordered and labelled by the CONSUMER's own rule — by its position in the turn it
arrived in — and displays no time it does not have. It is never defaulted to
zero (which paints 1970) and never dressed in the reader's clock (which dates a
user's own message to whenever they opened the window). The two clocks that must
agree are the OWNER's: a tool row's `started_at_epoch` (the live event's stamp,
`harness/loop.py`) and a user row's `ts` under `"entry"` are the same clock, so
the mid-turn join sorts in the order the turn happened. `"served"` is exactly
the value that is NOT on that clock.

**When a row is `"entry"`.** Every row on a LOCAL page: the page is journal rows,
so `ts` is the write time by construction. A peer page is `"entry"` for the same
reason where its rows come from the OWNER's stored journal — the daemon stamps
them as it serves them, since the mesh op that fetches that page (`net_session_history`)
returns journal rows verbatim and classifies nothing. The WIRE path is the one
that may not know: it carries MESSAGES, and a
message has no entry time of its own. The owner puts the true times on the
display window it serves (an owner-side, mesh-internal capability), and the
daemon stamps each wire row from that join when it has it. A row ABSENT from the
join — one the owner's display replay subtracted, or one that arrived live after
the page — has no provable instant, and that is what `"unstated"` says.

**Negotiation.** `entry_ts=1` on `GET .../{id}/history`, `GET .../{id}` and
`GET .../{id}/events` declares that this renderer reads the vocabulary. WITH it,
a wire row the daemon cannot stamp comes back `ts: null`,
`ts_source: "unstated"`. WITHOUT it — every client built before this — nothing
changes: the row keeps the serve-stamp it has always received and carries
`ts_source: "served"`. The matching capability key is `entry_ts` in
`GET /v1/capabilities`' `features`, so a renderer can check before asking.

### Clipped rows: `truncated` and `GET .../{id}/history/rows/{ref}`

The renderer refuses any single IPC record over 8 MiB, and the opening reads —
the open frame, the bare `/history` page, and the snapshot that embeds either
(including every in-band resync snapshot) — used to serve journal rows whole:
one 12.58 MB tool result made a 12.59 MB opening snapshot and the conversation
could not open. Rows are now bounded per row, and the bare page in total
(`local_operator/session/row_clip.py`):

| read | per-row budget | page budget | `reason` |
| --- | --- | --- | --- |
| open frame (`open_frame=1`) | 1.5 MiB (`OPEN_FRAME_MAX_BYTES`) | 1.5 MiB (unchanged; the newest row is always admitted) | `"open_frame_cap"` |
| bare `/history` | 1.5 MiB | 4 MiB, newest rows first; older rows go to the next page and `has_more` is `true`. With `around_id` the page grows outward from the anchor, which is always kept; rows left out on the newer side set `has_newer: true` | `"history_cap"` |
| condensed snapshot (`condensed=1` on `GET .../{id}` or SSE `snapshot`) | 1.5 MiB (`OPEN_FRAME_MAX_BYTES`) | 256 KiB (`CONDENSED_SNAPSHOT_MAX_WIRE_BYTES`), measured in SSE wire bytes across `entries`, `collapsed_segments`, `journal_ordinals`, `inline_ui`, and page metadata; newest item is always admitted, older omitted items set `has_more: true` and anchor `next_before_id` on the earliest surviving item | `"open_frame_cap"` |
| condensed `/history` (`condensed=1`) | 1.5 MiB (`OPEN_FRAME_MAX_BYTES`) | 4 MiB (`CONDENSED_HISTORY_MAX_WIRE_BYTES`), newest-first on tail/`before_id` or outward from anchor on `around_id`; omitted older items set `has_more: true` (anchoring `next_before_id` on the earliest surviving item), and omitted newer items on `around_id` set `has_newer: true` | `"open_frame_cap"` |

**Every budget counts WIRE bytes**: the row's compact JSON with non-ASCII
escaped (`\uXXXX`), i.e. exactly its bytes inside the SSE `data:` record the
snapshot travels in (`row_clip.wire_json`, which the event stream itself
uses). A 2-byte character costs 6 wire bytes and an emoji 12, so a budget in
UTF-8 bytes would let a non-Latin page reach ~3x its bound on the wire. The
per-row budget INCLUDES the `truncated` marker. Plain-JSON HTTP answers are
never larger than the wire form, so they are bounded too.

A row over its budget stays on the page, at its position, with its id, and
carries an ADDITIVE field (absent on every row that fits, so unclipped pages
keep today's bytes). Both of its byte counts are UTF-8 (compact JSON, not
escaped), so `shown_bytes < bytes_total` on every clipped row; only the
budgets above are measured in wire bytes:

```
truncated: {
  bytes_total: int,   // UTF-8 bytes of the FULL row: exactly what the rows route reassembles to
  shown_bytes: int,   // UTF-8 bytes (same unit as bytes_total) of the row as served, without `truncated`
  ref: str | null,    // opaque, bound to this session; null = not fetchable here
  reason: "open_frame_cap" | "history_cap",
  omitted?: true      // payload WITHHELD rather than cut (see below)
}
```

**Message rows are cut, other rows are withheld.** A `message` row keeps its
shape; every string leaf longer than one shared ceiling is cut to it, so every
part keeps its start. A non-message row (a `frontend_state_checkpoint_v1`, a
spend receipt) cannot be meaningfully half-present: it keeps its envelope and
`payload.custom_type` only, with `omitted: true`. Most such rows are never
painted, but the desktop UI does paint `supplement_v1` custom rows, so a
withheld one would render as an empty block: a reader that paints a row
carrying `truncated.omitted` should render its own placeholder for it (or fetch
the full row by `ref`) rather than paint the empty payload.
A peer's row clipped by its owner carries `ref: null` — this device has no mesh
lane that fetches one.

**The rows route.** `GET /v1/desktop/sessions/{id}/history/rows/{ref}?offset=&limit=`
answers `{bytes_total, offset, limit, length, eof, data}`, where `data` is
standard base64 of bytes `[offset, offset+length)` of the full row's compact
JSON (UTF-8, the desktop wire envelope `{id, ts, type, payload, ts_source}`).
Concatenate the decoded ranges, then decode UTF-8 once (a range may split a
character). `limit` defaults to and is CLAMPED at 1 MiB (the answer's `limit`
states the applied value); `offset == bytes_total` is an empty `eof` range;
`offset > bytes_total` is 416 `row_offset_past_end`.

**Authority and threat model.** The route passes the same door as `/history`
(bearer auth, the same read-mode session admission, the same remote-owner and
draft handling), so a full row is never reachable where its page is not. The
`ref` is `r1.<base64url row id>.<base64url HMAC-SHA256(session_id NUL row_id)
truncated to 128 bits>` under a per-process secret: a ref from another session,
a forged or guessed one, and one minted by an earlier serve process all answer
404 — the same answer as a row that no longer exists.

**Reading a clipped row back (client procedure).**

1. `ref: null` means the row is not fetchable from this serve (a peer's row
   clipped by its owner, or a producer with no session): show the clipped
   preview as final; do not call the rows route.
2. Page `offset=0, 1 MiB, 2 MiB, …` and on EVERY answer compare its
   `bytes_total` with the marker's `bytes_total`. If they differ the row
   changed under you: discard the bytes collected so far and restart from
   `offset=0` with the new total.
3. Concatenate the base64-decoded `data` of each range until `eof`. Decode
   UTF-8 only AFTER joining all ranges — a range boundary may fall inside a
   multi-byte character, so decoding range by range corrupts text. The joined
   length equals `bytes_total` exactly.
4. A 404 on a `ref` (most often a serve restart: the ref secret is per
   process, by design) is recovered ONCE: re-read
   `GET .../history?around_id=<row id>&before=0&after=0` to mint a fresh ref
   for that row, and retry the procedure from step 2 with it. If that read
   does not return the row clipped with a ref, or the retry fails again, show
   the clipped preview as final.

### The open frame: a turn-aligned, paint-only page (`open_frame: 1`)

The open is the one read every surface performs and the one whose shape every
surface then re-derives. `open_frame=1` asks the backend for the page in the
unit the surfaces actually PAINT — rows, runs and their facts — so a renderer
can draw its final layout from one answer instead of reconciling and
re-condensing for the next several hundred milliseconds. It is additive in both
directions: without the flag every answer is byte-for-byte today's, and a
renderer that reads none of the new fields sees today's page inside them.

**Negotiation.** `open_frame=1` on `GET .../{id}` (the snapshot), `GET
.../{id}/history` and `GET .../{id}/events` (where it governs the page embedded
in the open frame's snapshot, exactly as `entry_ts=1` does). The matching
capability key is `open_frame` in `GET /v1/capabilities`' `features`, so a
renderer can check before asking. A client sends the flag on all three or on
none: the snapshot's embedded page and `/history` are served by the same reader,
and two shapes for one page is the defect the capability exists to prevent.

#### What the flag changes

1. **`limit` counts PAINTABLE rows.** A paintable row is one that survives the
   strip below — the rows a transcript paints. Today the count is journal
   entries, so bookkeeping rows (a 349 KB checkpoint, a 716 KB compaction, a
   `session_spend.v1` row) take window slots AND bytes: on the operator's 40
   largest journals 1,480 of 3,999 served rows on the tail pages were
   bookkeeping customs or compactions. `limit` is unchanged in range (1..500);
   its unit is.
2. **The page cut extends back to the oldest included run's opening user row.**
   A page that ends mid-run is what makes a client condense a partial run and
   then re-condense it as pages land: the run's head is the row that says the
   run started, and its absence is the whole reason the desktop's align walk
   exists. The cut therefore counts `limit` paintable rows from the newest end
   and then continues back to the next USER row above them — a user row is the
   client's own run opener (`walkTurns`), so a page starting there begins a run
   rather than cutting one. The rows that hunt added are bounded by
   `OPEN_FRAME_MAX_EXTRA_ROWS` (100), so a page holds `limit` paintable rows plus
   at most 100 more — AND THE CAPS WIN OVER `limit` WHEN THEY CONFLICT: `limit`
   goes up to 500 while `OPEN_FRAME_MAX_ROWS` is 400, so a request for 500 rows
   of a 3 KB-per-row journal is answered with 400 rows and `head_cut: true`, not
   with fewer than `limit` rows silently or with more than the page can carry. A
   page is therefore `min(limit, what the caps allow)` paintable rows, and the
   flags say which of the two decided it.
3. **A head the hunt cannot reach is not paid for, and the page says so.**
   When no user row is within that budget — the operator's own case is a settled
   run of 600 rows whose head sits hundreds of rows above the window — the page
   is EXACTLY the `limit` paintable rows the client asked for and
   `head_cut: true` states that its oldest run is a fragment. Serving the
   overshoot instead was measured on the S3 fixture at 231 rows and 264 KB
   against 100 rows and 114 KB, with a partial run at the top either way: the
   extra rows cannot complete that run, and `runs` (below) states its true size
   exactly. Two consequences a renderer depends on:

   - `head_cut: true` is NOT a reason to fetch older pages. When `runs` covers
     the run — matched by `run_key`, `opening_user_id` or `closing_answer_id` —
     the page and the facts together ARE the final layout: draw the bar from
     `action_count` / `worked_seconds` and do not walk.
   - `head_cut: false` does not mean "every run on the page is whole" either: a
     STEERED run's head is its first user row, and a page can begin at the steer.
     The facts carry the whole run's span, which is what the bar is drawn from.

   The hard caps still bound the read itself: `OPEN_FRAME_MAX_ROWS` (400)
   paintable rows or `OPEN_FRAME_MAX_BYTES` (1,572,864) of served entries,
   whichever comes first, so a 600-row run cannot turn a 300 ms open into a
   mega-payload. A SNAPSHOT's embedded open-frame page (`open_frame=1` on
   `GET .../{id}` or the SSE `snapshot`) is the conversation-switch mount
   window instead: it asks for `OPEN_FRAME_SNAPSHOT_MAX_ROWS` (80) paintable
   rows and skips the head-hunt overshoot, so it serves exactly the newest 80
   rows with an honest `has_more`/`head_cut`; `/history` keeps the aligned
   extension.
4. **Non-painted bytes are stripped.** The strip is built from what each client
   actually reads, checked in all three repositories before anything was
   deleted (the file each read was found in is named below, and the whole list
   is in the PR):
   - **`custom` rows: an ALLOW-LIST.** The desktop projects a durable row in ONE
     function (`transcript-reducer.ts::durableRecord`), and that function ends
     every non-message row it does not recognise: among `type: "custom"` rows
     only `completion_attention` survives (the notice branch at `:2543`, ahead of
     the `if (entry.type !== "message") return null` gate at `:2592`). So exactly
     that one is served and every other `custom` envelope is dropped, whatever it
     holds. The types that appear in real journals and are dropped this way
     include `frontend_state_checkpoint_v1` (39.1% of the tail bytes on this
     machine's 40 largest journals, in rows of about 349 KB), `session_spend.v1`,
     `session_state`, `system_prefix` (3.2%), `selected_model`,
     `attention_started`, `wake_schedules`, `monitor_schedules`,
     `subagent_roster`, `todo_snapshot`, `active_model_route`,
     `conversation_name`, `aida_*`, `stt_transcript_v1` and
     `mesh_credential_binding.v1`.
     `system_prefix` is on that list DESPITE a module comment in
     `transcript-rows.ts` claiming the prefix rows paint — the audit's strip list
     repeated the claim. The reducer's gate refuses them, and the comment
     describes a shape this build does not write; the reducer is the authority.
     **A `custom` type added later is dropped until it is named**, which is the
     fail-safe direction: a row no surface can paint may not spend the client's
     row budget. Message-ROW customs are a different envelope with different
     rules — the receipts, `job_result`, the ask rows and
     `session_mcp_unavailable` are PAINTED, and the reducer's
     `SILENT_CUSTOM_TYPES` names the ones that are not (`hub_communication`,
     `wake_schedule`, `prune`), so both shapes are handled by the same reader
     with one predicate each.
   - **Unknown TOP-LEVEL types are served verbatim.** The allow-list is about the
     `custom` envelope; an entry type this build has never seen is not this
     contract's to judge, and a client already ignores what it does not recognise.
   - **Compaction rows** keep their envelope and three payload keys:
     `{id, ts, type, payload: {tokens_before, preview_text}}`. `tokens_before`
     is the pairing fingerprint the reducer matches a live pass against
     (`transcript-reducer.ts`), and `preview_text` is the marker's own one-line
     summary (capped at 200 characters) for a surface that wants a caption. The
     full `summary`, `preserve_data`, `preserved_user_turns*`,
     `first_kept_entry_id` and `tokens_before`'s siblings are gone: no client
     in the three repositories reads any of them from a history row, and they
     are ~700 KB each on this machine.
   - **Message rows** lose, inside `provider_payload`, `native_replay`,
     `system_fingerprint` and the response `id` — the provider-replay material
     the backend needs and no renderer paints (28% of message-row bytes on the
     real tail pages) — and lose the top-level `usage`. Everything else a
     renderer reads stays: `content`, `kind`, `role`, `custom_type`,
     `custom_type`'s `details`, `tool_calls`, `tool_call_id`, `tool_name`,
     `stop_reason`, `is_error`, `attribution`, and inside `provider_payload`:
     `details` (tool paths, diffs, counts, `__fault`, `delivery`),
     `duration_s`, `useless` and `harness_injected`.
5. **Per-run facts**, for every run that intersects the page, derived from
   `session/transcript_index.py` (already cached and incremental):

   | field | meaning |
   | --- | --- |
   | `run_key` | the key the client's own record for the closing row carries, in `walkTurns`' vocabulary: a tool result is `tool:<call_id>`, a completion-marker notice is the **producer's** `completion-<token>` (the row's `details.anchor`; `prov-<token>` only for a row that carries no anchor — a legacy-journal path, since both producer paths set the anchor and a client derives nothing from the fallback (QA round 2, Q9)), anything else is its entry id. It is a convenience, not the only way in — a client matches a fact to a run it holds by scanning that run's rows for `run_key`, `opening_user_id` or `closing_answer_id` (review round 2, F11) — but a value the client never derives matches nothing on a head-cut run, and the bar falls back to the span it loaded (measured: 99 of 400 actions on a head-cut interrupted run, and "50+" for a 150-action run) |
   | `opening_user_id` | the run's opening user row; `null` for a run that opens off a non-user row |
   | `closing_answer_id` | the run's elected answer row, or `null` |
   | `settled` | the run's outcome was recorded — a marker resolves it, or a newer settled run followed it |
   | `outcome` | `complete` / `error` / `interrupted` / `open` / `null`, the rail's own vocabulary |
   | `action_count` | tool rows in the run |
   | `failed_count` | tool rows whose outcome is a genuine error, by the client's own predicate (a partial `send` delivery, a never-sent call, a stopped call and an interrupted fault are excluded) |
   | `worked_seconds` | the sum of the run's `duration_s` values — the same quantity the bar and the turn's foot already state — and **`null`, never `0`, when no row reported one** (`workedSeconds` in `trace-fold-model.ts` states null for that case) |
   | `cross_session_action_count` | how many of `action_count`'s calls are the ones the desktop HIDES when `display.hide_cross_session` is on: tool rows whose `tool_name` is `send`, the same arm as `cross-session-visibility.ts::visibleRecords`, counted whether or not the row's body survived the strip (the client hides the ROW). A client with the setting ON subtracts it — and `cross_session_worked_seconds`, the same split of `worked_seconds` — so its bar matches its own fold; a client with it off ignores both. **Failures are not split**: a hidden `send` row's failure stays inside `failed_count`, because the client's own filter does not split them (review round 2, F12) |
   | `started_ts` / `ended_ts` | the run's opening row and its closing row, on the journal's clock |
   | `complete` | `true` unless the index had to drop a row body inside this run (a row over the scanner's 2 MiB keep limit), in which case a count below is a lower bound. Measured 0 of 65,755 tool rows across the twelve largest journals here exceed that limit — the flag exists so a pathological row can never be reported as an exact count |

   **`settled` is the honesty gate.** The count fields are filled ONLY for a
   settled run. A run still in flight gets `settled: false`, no counts and no
   `worked_seconds`: a live tail's tool rows are still arriving, so a number
   taken now is a number the client would have to correct — the exact class of
   after-paint change this contract exists to remove. A client keeps its own
   fold for a run it does not find facts for.

   **`runs_state` says where the facts came from**, and it is not decoration:
   `"ready"` (facts present), `"building"` (no fresh index, so a background
   scan was started and this answer carries none), `"unavailable"` (no index
   could be built), `"unsupported"` (this page's source cannot carry facts —
   see the remote scope below).

   **A FLAGGED OPEN ON A COLD INDEX COSTS MORE THAN THE SAME READ UNFLAGGED, AND
   THE DEADLINE DOES NOT BOUND THE EXTRA WORK.** The fact wait is bounded
   (120 ms); the read in front of it is not, because a cold index makes it do work
   the plain read never does. Measured on 41.5 MB journals with the arms
   alternated, cold index on both sides: **at least the deadline, and measured
   +82 ms to +720 ms over the same read unflagged**, the upper end at host load
   39-55 — the spread is the host state, not the protocol, so the mechanism is the
   figure to carry and the band is a lower bound. Three of four pairs exceeded the
   deadline in both arm orders; the 118 MB pairs are inconclusive because
   page-cache order dominates. That is a stated exception, not a defect to discover: a client that
   needs the plain read's timing on a cold index should not negotiate the
   capability for the FIRST open and let the next one (warm, with the facts) pay
   nothing extra (QA round 2, Q6).

   **`building` CAN REPEAT ACROSS THE OPENS OF ONE COLD READ.** The facts wait is
   a deadline spent out of the read's own budget (`OPEN_FRAME_SNAPSHOT_BUDGET_S`,
   120 ms), so a cold scan that does not land inside the snapshot does not land
   inside the `/history` that follows it either: measured at 118 MB with a
   checkpoint, the `/history` right after a `building` snapshot answers
   `building` too (the scan is 559 ms). That is the contract, not a defect — the
   next frame, or the next open, has the facts, and the client keeps its own
   condensation meanwhile — and it is stated here so a client does not retry in a
   loop waiting for a state the same open cannot produce.

   **Why `building` rather than a scan on the hot path.** The index is the only
   whole-journal source for a run's counts, and its cost was measured on this
   host before it was put on the open path: `_scan_full` is 28 ms on the 5.9 MB
   S3 fixture but 169 ms at 35 MB and 559 ms at 118 MB, against a whole open
   budget of 300 ms. A full scan therefore does NOT ride the open. Facts are
   served from an index that is already resident and current for the journal's
   stat (the `checkpoints_view` fast path, one stat); when there is none, the
   route starts the refresh and answers without facts, and the very next frame
   — the client's own follow-up, the rail's poll, the reconnect — carries them.
   An incremental refresh (the append case) measured 8/54/160 ms at 5.9/35/118 MB,
   which is why a warm index stays cheap and why an unchanged journal costs a
   stat.

#### Scheduling the index behind the first frame

The desktop `GET /v1/desktop/sessions/{id}/checkpoints` manifest reads the index
without attaching a session or constructing a cold facade. It uses the pool's
same identity/draft/peer checks and retirement predicate; peer rows still return
`unsupported`, registered drafts return an empty `ready` manifest, and a latched
daemon still refuses the read. It does not acquire the bridge lock, so the
parallel `/events` request never queues behind the manifest's facade build.

The desktop `/events` route takes a **per-session paint hold** before its attach
and releases it after writing the snapshot frame. While held, a cold index
refresh whose full scan cannot fit the existing first-paint scan-rate budget
waits instead of competing with the first frame for CPU/GIL time. This is the
same size/rate predicate as the manifest's bounded wait, not another threshold.
Small journals and existing index caches are not deferred. Unpayable scans
already answered `building` before this scheduling change; clients must re-read
a `building` manifest to obtain the completed ticks. There is no query flag and
no change to the manifest or frame schema.

Holds are reference-counted: two concurrent opens of the same session release
the scan after the last snapshot (or teardown). Acquire failures, stream errors,
disconnects and unconsumed response bodies release their own hold idempotently;
a 15-second ceiling also prevents a missed release from starving the scan.
The frame does not wait on a scan deferred by its own hold. Other sessions are
independent. The TUI and mobile relay never take a desktop paint hold, so their
index scheduling remains unchanged. `LOP_OPEN_TRACE` records
`index.refresh_start` alongside `a.wire.frame kind=snapshot` for timing evidence.

#### The anchored read keeps the reader's own counts

`around_id` is the renderer's FAR JUMP: it asks for a POSITION, and its
`before`/`after`/`limit` keep counting JOURNAL ROWS exactly as they do today,
because re-centring the window on paintable rows would move the row the client
jumped to. The strip still applies (the bytes are the bytes) and `runs` still
covers the runs intersecting the window, so a jump target's turn facts are
available; what such a page does NOT promise is that it holds `limit` paintable
rows.

#### Scope: local journals only, and the seams

**A peer's frame is built by its OWNER, and the stored read is the path that
reaches it.** A peer-owned id is served by different readers (`_remote_history`
for the wire window, `_peer_stored_history` through `net_session_history` for
the owner's stored journal), and the frame — the strip, the cut and the run
facts — is the owner-side twin of the local build
(`relay.RelayServer._open_frame_detail`, over the owner's own journal rows).
THE LIVE WIRE WINDOW KEEPS TODAY'S SHAPE **AND SAYS SO**: its rows are MESSAGES
rather than journal entries (the strip's key list does not describe them), its
run facts would need a transcript index over a journal this device does not
hold, and it answers `runs_state: "unsupported"` when the flag was asked for.
An owner older than the facts half answers today's page without the three keys;
the viewer defaults them to `runs: []` / `runs_state: "unsupported"` /
`head_cut: false`, so a renderer MUST treat `unsupported` and an absent `runs`
alike: draw today's page and keep its own condensation — no client meets a
value it does not already tolerate.

**The relay's first frame is not served from this builder in this revision**,
and the reason is a precondition rather than an appetite: the phone's projection
folds todos, subagents and asks from rows the strip removes, so a fold started
from this page would lose derived state that no later read can restore (the
`/history` fold cannot recover a row the window never carried). The seam is the
module itself — `local_operator/session/open_frame.py` is a pure function of
(rows, index facts, limits) with no HTTP or bridge in it, so the daemon can call
it the day its fold has a bounded suffix to fold from. Until then the daemon
keeps `DurableFoldCache` and the mobile plane is unchanged by this contract.

**Nested write/edit diff bindings (`diff_bindings: 1`).** A `write`/`edit` run
inside an `eval` cell is journaled as a host `custom` row,
`tool_call_diff_binding_v1`, which the open frame drops by default (an older
client cannot paint it, so it must not spend that client's row budget). A
viewer that can paint it sends `diff_bindings=1` on the snapshot, `/history`
(open-frame) and `/events` routes; the initial SSE snapshot frame honours the
same declaration. Each surviving row is rebuilt from validated fields only —
`details: {v, session_id, outer_call_id, call_id, tool: "write"|"edit",
diff_full: {v, state, rows?, digest?}}` — and is served only when it binds
**the viewed session** (exact ids, `v`, and the nested id carrying its
`<outer_call_id>:` prefix as a consistency check, never as authority). Any
forged, malformed or extra-field row is dropped. The full diff itself is then
fetched through the existing scoped full-diff GET, unchanged. `diff_bindings=0`
(the default) serves exactly the pre-flag rows and counts.

### Condensed transcript loading (`condensed_history: 1`)

Dense tool-heavy conversations contain hundreds of intermediate tool-call and
tool-result rows per turn that the desktop renderer immediately folds into a
single summary bar. Advertising `"condensed_history": 1` in
`GET /v1/capabilities`' `features` (desktop-only; stripped by the mobile relay)
enables server-side condensed paging plus O(1) lazy bar expansion.

**Negotiation.** Clients send `condensed=1` with optional
`display_mode=by-turn|by-response` (default `by-turn`) and
`hide_cross_session=0|1` (default `0`) on `GET /v1/desktop/sessions/{id}`,
`GET .../{id}/history`, and `GET .../{id}/events`. When `condensed=0` (or
omitted), `HistoryPage` omits all condensed keys so legacy responses stay
byte-identical. On `/history` with `condensed=1`, `limit` counts visible
turns/runs (default `12`, capped at `50`); with `around_id`, the page returns
surrounding condensed runs with the single collapsed segment containing
`around_id` pre-expanded verbatim in `entries`.

**Additive fields on `HistoryPage` (present only when `condensed=1`).**
- `condensed: bool` — `true` when served condensed; `false` on peer fallback.
- `condensed_state: "indexed" | "streaming" | "unsupported"` — `"indexed"`
  when served from the v9 / SCHEMA 4 SQLite companion (or verified
  append-prefix hybrid / resident index), `"streaming"` when served by the
  bounded cold backward streaming fallback (a background v9 index refresh is
  scheduled after first paint), and `"unsupported"` for peer-owned sessions.
- `collapsed_segments: CollapsedSegment[]` — ordered collapsed work and
  quiet-group summaries carrying stable `id` (`"seg-span:<span_start_id>"`),
  `segment_key` (`"seg:<anchor>" | "qg:<first_id>"`), `first_id` (first
  painting row), inclusive raw journal span `[span_start_id..span_end_id]`
  (including leading empty tool-call-only assistant rows so lazy expand
  restores tool arguments), structural parity flags (`saw_work`, `is_step`,
  `closes_quietly`, `quiet_close_id`, `has_narration_rows`,
  `all_cross_session`, `has_internal_origin`, `exits_receipt_context`),
  language-neutral `action_buckets` for client i18n,
  `group` / `internal` facts, and hydrated attachment-backed `media` refs
  (base64 inline media rows stay verbatim in `entries`).
- `next_before_id: string | null` — earliest journal entry id covered by the
  page across runs, `entries`, and `collapsed_segments`, so backward
  pagination never skips or duplicates rows. When the wire-byte page budget
  omits older items, `next_before_id` anchors strictly on the earliest
  surviving item (`entries[0].id` or `collapsed_segments[0].span_start_id`) and
  `has_more` is forced `true` so the next `before_id` page resumes immediately
  before the trimmed boundary.

**Wire-byte page budget & pagination.** Every condensed read (SQLite companion,
append-prefix hybrid, resident index, and cold backward streaming) bounds the
total serialized `HistoryPage` in SSE wire bytes (`row_clip.wire_size`, compact
ASCII JSON with `\uXXXX` escaping) across `entries`, `collapsed_segments`,
`journal_ordinals`, `inline_ui`, and page metadata:

- Snapshot reads (`GET /v1/desktop/sessions/{id}` and initial/resync SSE
  `snapshot` frames, `snapshot_budget=True`): **256 KiB**
  (`CONDENSED_SNAPSHOT_MAX_WIRE_BYTES`). The first-paint frame is what a click
  waits on: a 12-turn condensed page on a tool-heavy journal measured 679 rows
  / 1.44 MB of wire bytes (145-192 ms CPU for the read alone, 0.6-1.5 s wall on
  a loaded host, plus the renderer's parse and paint of the same 1.4 MB). The
  page keeps its newest row and reports `has_more: true` with `next_before_id`
  for the rest, which `/history` (below) pages in. It also keeps the combined
  SSE `snapshot` record far below the desktop renderer's 8 MiB per-record IPC
  limit. On top of the byte budget the snapshot page admits at most
  `CONDENSED_SNAPSHOT_MAX_ITEMS` (80) painted items — kept `entries` plus
  `collapsed_segments` — newest-first: the conversation-switch mount window,
  sized to what the first paint shows. Older items set `has_more: true` and
  anchor `next_before_id` on the earliest surviving item; explicit `/history`
  pages are NOT item-capped (only the byte budget and `limit` bound them).
- Explicit history pages (`GET /v1/desktop/sessions/{id}/history?condensed=1`,
  `snapshot_budget=False`): **4 MiB** (`CONDENSED_HISTORY_MAX_WIRE_BYTES`,
  matching bare `/history`).

`entries` and `collapsed_segments` are interleaved chronologically by sequence
ordinal before trimming so capping never introduces transcript holes. On tail
and `before_id` reads, the newest item is always admitted (so a page is never
empty when paintable rows exist) and items are admitted newest-first until the
budget is reached; any omitted older item forces `has_more: true` and sets
`next_before_id` to the earliest surviving item's id (`id` or `span_start_id`).
On `around_id` reads, the anchor item (exact `around_id` entry or nearest item
to its ordinal) is always admitted and the window grows outward alternating
older and newer, setting `has_more: true` / `has_newer: true` whenever items
are omitted on that side. `journal_ordinals` is pruned to surviving items plus
explicitly requested `order_ids`, and `inline_ui` is computed only over
surviving entries. Backward `before_id` pagination is strictly exclusive
(`< before_id`) inside both settled and unsettled runs.

**Switch-mount payload (SSE paint opens).** On the conversation-switch mount
frame — the SSE `snapshot` yielded by `GET .../{id}/events?open_frame=1` or
`?condensed=1` (initial open and in-band resync) — `payload.frontend.snapshot`
carries only the fields the first paint reads (title, streaming/asks/gate,
identity/cursor, model/effort, and the rest of the state minus the two fields
below). Two non-paint frontend lists are DEFERRED instead of served on that
frame: `jobs` (the roster, ~105 KB on a manager session) and
`usage_components` (the per-call receipts, ~68 KB). Immediately after the
snapshot the stream yields one follow-up `frontend.update` frame to the same
subscriber: `{epoch, sequence, changes: {epoch, jobs, usage_components,
live_events}}` — the full-state merge shape (the shed-body `replace_and_notify`
form the renderer accepts when `changes.epoch === update.epoch`, including at
the same owner sequence) — so the roster lands without touching turn state,
history, or cursor. Only a NON-EMPTY list is deferred: an empty `jobs` /
`usage_components` costs a few bytes and stays on the mount frame unchanged (so
nothing is popped without being restored, and a session with neither list gets
no follow-up frame). The follow-up carries
the owner's CURRENT fields and epoch/sequence at publish time: any live delta
published while the snapshot was being built is delivered BEFORE the follow-up,
and a delta that `_frontend` queued off-loop (large roster/collection tick, or
any update while its drain is running) is chained ahead of the follow-up in the
same FIFO — the follow-up is never published before a queued update it was
stamped after. The follow-up then restates the current
roster/receipts/live_events (live events bounded exactly as on the wire
snapshot) at the owner's current sequence (equal to the last applied update,
hence an accepted full-state merge) instead of the snapshot's older copy. If
the owner epoch rolled over during the build (or before the queued follow-up
is emitted) no follow-up is sent — the pending rollover update already carries
the full state. The follow-up is live-only (not replayed by outer seq; a reconnect
gets a fresh snapshot and its own follow-up). Non-paint opens — `GET .../{id}`
without `open_frame`/`condensed`, or a bare SSE subscription with neither flag —
keep both fields in `payload.frontend.snapshot` byte-for-byte as before.
Clients that predate this already tolerate their absence (`frontend.jobs ?? []`;
the renderer never reads `usage_components`), so no capability key is needed.

**Fail-safe & live tail invariants.** Unknown future entry types and legacy
inline-base64 media rows stay verbatim in `entries`. Active or unsettled tail
runs (including live streaming, waiting, or parked ask/approval sessions) are
never collapsed, and large unsettled runs are bounded by the wire-byte page
budget above (paginating backward via `before_id`).

**Lazy bar expansion (`GET /v1/desktop/sessions/{id}/history/span`).** Behind
the exact same desktop admission door as `/history` and `/history/rows/{ref}`,
accepts `from_id`, `to_id`, optional continuation `after_id`, `limit`
(default `400`, `1..500`), `max_bytes` (default `1_572_864`,
`65_536..4_194_304`), and `entry_ts`, `journal_order`, `supplements`,
`diff_bindings`, `inline_ui`. Seeks in O(1) via witnessed `nodes(byte_start,
byte_end)` (falling back silently to backward scan on any mismatch), streams
bounded forward through `to_id` inclusive, applies `visible_transcript_rows` →
`strip_entry` → `clip_row(..., reason="history_cap")`, cuts cleanly before
assistant `tool_calls` boundaries so calls stay paired with their results,
and returns `HistorySpanPage`: `{entries, has_more_in_span, next_after_id,
remaining_rows, journal_generation?, journal_order_state?, inline_ui?}`.

### Admission and retry semantics

A200 message receipt means the canonical runtime acknowledged admission, not
that the model succeeded or the turn completed. The runtime's canonical events
and durable history are the authority for completion and side effects. Explicit
mutations use `AttachedSession.bind_runtime` / existing `engage_runtime` lease
arbitration. A cold read or stream attaches only to an already-live runtime — and
attaches to it BOUNDED (see "A read never needs an answering owner" above),
never starts one, and answers from disk if it does not.
HTTP shutdown/last-reader cleanup only disposes the viewer; it never stops work.

**A brand-new local conversation's first prompt is queued inbox-first, not awaited
across the bind.** When the bridge is local and not a peer row, `remote.is_cold`
is strictly `True` (non-cold facades keep direct `admit_prompt` so `RuntimeRetiring`
`409 runtime_retiring` and `TurnInFlight` semantics surface), the session is not
explicitly stopped, the transcript is empty (absent or zero-byte plain file, no
archive), any `attachment.json` is readable and resolves locally (a team
attachment carries the completed `local-team-binding.json` create wrote and a
`validate_target`-resolvable team/agent; a missing, half-written or foreign
binding, an unreadable attachment, an unresolvable target, or an unbound
`mesh.json` stamp with no completed `local-team-binding.json` superseding it
keeps direct admission's restore/`409 unresolved_attachment`),
and the request is an
ordinary `mode="prompt"` with no raw `audio`, pinned `queue`/`both` delivery or
on-screen Computer directive, `POST .../{id}/messages` writes the durable
`inbox.jsonl` row up front (`wake=True`, `source=user`, `command_id=request_id`,
staged `image_refs`/`file_refs`, and `input_mode`/`input_path` carried on the row),
and answers `200 {status:"queued", detail:"queued for the next runtime — it will run it"}`
immediately. A prewarmed runtime record or spawning `owner_pid` does NOT disqualify
an empty first prompt. To keep the fire-and-forget warm alive when no SSE viewer
holds the bridge, the route takes one extra `bridge.acquire(control_only=True)`
reference BEFORE writing the row and a background monitor holds it until the row
leaves `inbox.jsonl` (bounded by a 60s deadline, warm-failure grace or explicit
stop), releasing it in `finally`; the runtime child then finishes the turn in the
background and normal residency rules reclaim idle runtimes. Dictated/mixed
`input_mode` and `stt_receipt_ids` ARE eligible on this path: `input_mode`/`input_path`
ride the spool row into `handle.prompt` on the boot/live drain, and `stt_receipt_ids`
are claimed once after the durable queue write (replays only run `replay=True`
handoff repair and never double-claim). Non-empty follow-ups, pre-binding or
team/agent-attached sessions, and warm/reachable owners take direct `admit_prompt`
through normal `join_warm`/`attach_existing` acquisition and return `"admitted"`
(backed by in-queue `TurnInFlight` retry and dispose-time spool, so an admitted
prompt is never lost to a cold/busy race or session rotation). When
`live_inbox_owner` is absent only because a runtime is still booting/transitioning
(record/pid or cold/warming bridge, and not stopped), `_queue_or_refuse` likewise
writes with `raise_reader=True` plus the held-reference background `warm()` instead
of returning a 503; healthy live owners keep `raise_reader=False`. Still never
cold-queued: `steer`, raw audio, pinned delivery modes, an on-screen Computer turn,
peer bridges, or a stopped session. Post-admission bookkeeping after the owner has
accepted a turn is best-effort and never turns an owned turn into a 5xx.

The private0600 `desktop-receipts.db` stores request fingerprints and completed
non-secret responses, not raw request or answer bodies. Reusing a UUID with
changed input returns409. A completed receipt survives HTTP restart. A control
interrupted between durable reservation and result commit is **indeterminate**:
a retry returns409 and requires state reconciliation, not another side effect.
Only natural prompt/steer admissions can retry an indeterminate receipt, because
the runtime already reserves those UUIDs durably. This is at-most-once control
execution with honest crash ambiguity, not a claim of transactional exactly-once
execution across the HTTP worker and the canonical runtime. Receipts currently follow
the retained session lifetime; no automatic deletion/expiry is claimed.

### Stream ordering and lifecycle

Frames carry `{session_id,epoch,seq,type,payload}`; `heartbeat` and overflow `gap`
carry only `{session_id,type}`. This outer epoch/seq is the HTTP **semantic receipt
cursor**, independent of the inner canonical frontend `{epoch,sequence}`.

1. `open` supplies `{subscription_id,gap,watch_ttl_seconds,attaching}`. Its seq is connection
   metadata, **not** permission to discard replay up through that number.
   `attaching` is the SAME fact the snapshot that follows carries, stated one
   frame earlier so a client can paint a neutral working cue on the open frame
   instead of committing to "nothing is running" and then correcting itself:
   `true` means an authenticated dial is in flight and canonical state has not
   arrived, so live is COMING and the cold frame under it is a placeholder, not
   an answer. It is `false` on a session with no runtime at all, which is the
   distinction that matters to a viewer (nothing is coming, so the cold paint IS
   the answer). Additive: a client that ignores it keeps today's behaviour.
   **The stream does NOT hold its first frame for that dial.** The read
   envelope already spends `READ_FIRST_FRAME_GRACE_S` (50 ms) on the attach
   before this generator runs, and on the fixture S4 the attach landed 356-985 ms
   after the open — a second 50 ms hold would delay every attaching open for a
   frame that does not land inside it, which is the cost this contract refuses.
   What a client gets instead is the truth at the moment of the open, and the
   `frontend.replace`/rollover frame it already handles when the attach lands.
   `gap:false` is a claim the bridge can honour, and it means exactly this: every
   frame this bridge published after the cursor supplied on the query is in the
   replay that follows, in order. It does **not** mean the painted state is
   current — the `snapshot` after the replay is authoritative either way, and a
   client that holds paint across a gap-free reopen must still apply it.
   `gap:true` means the replay cannot cover the cursor (a fresh attach that
   supplied no epoch, a cursor from a previous epoch, or a cursor older than the
   oldest retained frame), and the snapshot is then the only reconciliation.
2. If retained, ordered frames after the supplied receipt cursor are replayed.
   This includes semantic `event` frames already covered by newer paint state.
3. Frames published BEFORE the snapshot's own state is read are not delivered at
   all: they are already inside the `snapshot` that follows, and the handshake
   drops them rather than let a cold engage's burst overflow a queue nothing has
   read yet. Frames published after that point are delivered after the snapshot,
   in order — the snapshot's `seq` is the watermark, and every delivered frame
   has a `seq` above it.
4. `snapshot` follows replay, with `{frontend:FrontendSync,history,cold,`
   `cold_reason,attaching,verified_at}`. `cold_reason` is the token that says WHICH cold
   (see "A read never needs an answering owner" above); `attaching` says an
   authenticated dial is retained and its state has not arrived yet.
   `verified_at` is the moment a round trip to the owner was last ANSWERED, and it
   appears ONLY on a live half: a frame with `cold:false` always carries it, and a
   `cold` frame never does. It is what stops `cold:false` being published off a
   resident facade's memory of an earlier bind — the state a SIGSTOPped owner
   used to produce. **No shipped client reads it yet**, so until the passive-frame
   aging budget lands (R10), a frame can still report a frozen owner as live; the
   reader's own budget is `LIVE_FRESHNESS_BUDGET_S`
   (`session/runtime/types.py`). Its
   history page is the transcript's durable tail — the newest ≤100 entries
   without `open_frame=1`, or the turn-aligned, paint-only page of §"The open
   frame" with it (`limit` then counts paintable rows; see that section for the
   strip, the `head_cut` flag and `runs`) — read once for this frame, which is
   the same read `/history` serves. `has_more` means *older rows exist below the
   page*, not that the page is partial or lossy: `before_id` paging reaches them, and this is also
   the flag that can now flip to `true` on a reopen where it previously read
   `false` with the older rows silently absent. `frontend.snapshot.history_cursor`
   / `live_cursor` are the DEDUPE watermark for the paired state, NEVER a
   visibility boundary for the page: truncating the page at them silently dropped
   durable rows whenever a turn was mid-flight (the steer-drain case) or the
   viewer's state predated the rows, with no `cursor_missing` to signal it.
   The initial read is cursorless, but the journal can advance or be replaced
   after that read and before the frontend sequence is captured. When an
   opted-in local open (`open_frame=1` or `condensed=1`) cannot confirm the
   page against the current plain journal or canonical archive, the frontend
   and sequence are still authoritative; history is `{entries: [], has_more:
   false, cursor_missing: true}`. The bounded metadata check runs off the
   serving loop after the atomic frontend capture. A change after that capture
   can conservatively request recovery without changing the sequence or
   discarding newer streamed events. Do not paint an incomplete page as the
   current end or use it to infer exhaustion. Use the existing cursorless
   `/history` recovery. A stable, proved open needs no extra history read.
   An empty unflagged snapshot also calls for reconciliation, for example when
   a live owner's state has no `history_cursor` yet.
   A COLD frame (`cold: true`) carries the filled page too — the same tail
   `/history` serves — so first paint of a conversation with no live runtime
   needs no second round trip. A non-empty page beside a `cold_reason` is how a
   renderer knows this backend fills it and may skip the duplicate `/history`.
   Key that on the PRESENCE of `cold_reason`, never on its value. The FIRST
   cold frame for a live-but-busy owner usually carries `cold_reason:
   "no-runtime"`, not `owner-silent`: the attempt that classifies the owner
   queues behind any control dial on the same facade (4/4 frames measured while
   a `/warm` or send was in flight), and the frame goes out before it records
   the classification. `no-runtime` beside `attaching: true` therefore means
   "not classified yet", not "no pid holds this conversation". The
   `frontend.replace` that follows carries the classified token or `cold:
   false`. A cold snapshot normally reports `cursor_missing: false` because
   it has no cursor to lose; the same incomplete-page recovery applies if a
   negotiated local snapshot's read raced its capture.
   A read waits at most `READ_FIRST_FRAME_GRACE_S` (50 ms) for its attach to an
   existing owner; a busy owner is painted cold with `attaching: true` and the
   attach carries on behind the frame, ending in a `frontend.replace` whose
   `cold` flag is the verdict (`false` once it lands, or the classified
   `cold_reason` if it does not).
5. New frames continue in receipt order: `frontend.update` is a canonical field
   delta, and `event` carries a typed canonical AgentEvent. Apply the snapshot
   after replay so an old cumulative record cannot repaint newer snapshot text.
   Preserve runtime sequence/epoch checks independently of semantic event dedupe.
   A roster tick is a MERGE, not a replacement: `frontend.update` carries
   `job_deltas: {upserted: [row, …], removed: [job_id, …]}` and the receiver
   merges those rows by `id` into the roster it holds (unchanged rows keep their
   position and identity). `job_deltas.order: [job_id, …]` is present ONLY on a
   tick whose order the merge cannot derive (a job re-added anywhere but the
   end); when present it is authoritative. `changes["jobs"]` remains the
   REPLACEMENT form and is what a snapshot/seed carries; a renderer that has
   never heard of `job_deltas` ignores it and keeps its last snapshot until the
   next sync, which is safe. Rows in both forms are the same bounded summaries,
   with one desktop-only difference: the SLIM ROW. On the desktop plane the
   roster in the `snapshot` frame, in `frontend.replace`, and in a
   `changes["jobs"]` replacement keeps only the fields the app renders —
   `id`, `type`, `status`, `label`, `agent_role`, `queued`, `start_time`,
   `settled_at`, `usage` (`context_tokens` and `input_tokens` only),
   `context_window`, `direct_cost`, `latest_details` (open rows and every
   `music` row; a settled row draws no activity line), `error_text`,
   `result_text`, `session_id`, `parent_job_id`, `model_label`, `prompt`,
   `launch_prompts`, `launch_message_id` — and omits any of them whose value is
   empty (`null`, `""`, `false`, `{}`, `[]`), which every reader treats as
   absent. Everything else (`descendant_usage`, `session_dir`,
   `trajectory_length`, `attempt_aliases`, the priced usage receipt, …) is
   left out: a 2,000-job roster went from ~6.6 MB to ~1.6 MB (the whole open
   record with an ordinary open-frame page: ~6.8 MB to ~1.8 MB), and a
   10,000-job open record measures ~8.15 MB, under the relay's 8 MiB record
   cap. That is the ceiling this slimming reaches: past ~10,000 jobs the
   remaining weight is the 200-char per-row text floor the rows render.
   `job_deltas.upserted` rows stay FULL bounded rows, and a merge REPLACES the
   row it names, so a row's first change restores every field; a settled row
   does not change again and renders nothing from the dropped fields. The
   runtime socket and the TUI followers still receive full rows
   (`sync_wire_payload`); the slim row is applied only by the desktop bridge
   (`slim_desktop_job_rows_in_place`). A field the app starts reading must be
   added to `DESKTOP_JOB_ROW_KEYS` in the same change.
   A DEGRADED frame says so rather than going silent: `frontend.update` with
   `degraded: true, paused: true` + `degraded_reason`, and an `event` whose
   type is `notice` with `paused: true, action: "reload"`. `paused` means the
   stream is no longer describing canonical state; CLEAR it on the next
   complete frame — a `frontend_sync`/`frontend.replace` snapshot or the next
   non-degraded `frontend.update` — and re-sync rather than painting the last
   delta. No new frame op is needed for the clear.
   `frontend.replace` is the desktop-only REPLACEMENT of that projection,
   published once per accepted move and ordered by the BRIDGE's outer `seq`
   rather than the owner's clock (see "The replacement frame" under the move
   route). It carries no `history` field and neither creates a gap nor
   invalidates a history cursor. Both `frontend.replace` and `frontend.update`
   carry the same `cold`/`cold_reason`/`attaching` triple the snapshot does,
   which is what lets a viewer that opened cold against a busy runtime learn from
   the rollover frame that it is live again.
6. `notification` carries one bridge-composed banner:
   `{contract,kind,title,status,body,body_is_snippet,body_is_failure,`
   `title_is_session_name,dedupe_key,completion_token,session_name,`
   `focus_policy}`. It is NOT an `AgentEvent` and must not be painted into the
   transcript; a renderer that does not know the type ignores it and still
   advances its receipt cursor.
7. `admission.accepted` carries `{request_id,mode}` and is published the instant
the host takes a `/messages` submit — BEFORE the session's bridge is acquired and
before any runtime is engaged (see "A submit is ACKNOWLEDGED on the stream"
above). It is NOT an `AgentEvent` and must not be painted into the transcript: it
is a notice about a request, not a turn, and a renderer that does not know the
type ignores it and still advances its receipt cursor. Never emitted by a daemon
that has latched against new work, and emitted at most once per `request_id` PER
ATTACHMENT (bounded memory on the bridge, cleared when the epoch rolls) — see the
qualifier under "A submit is ACKNOWLEDGED" for what that is worth.
8. `admission.failed` carries `{request_id,mode,status,detail}` when the INLINE
   `/messages` admission it acknowledged is refused, and
   `{request_id,command,status,detail}` for a `/commands` admission whose receipt
   answered `pending` and which then failed (see "Every action receipt..." and
   "An admission that fails is ANNOUNCED" above). The `request_id` is the one the
   acknowledgement carried, so a renderer resolves the pair rather than matching
   prose. It is published LIVE AND RETAINED for
   the life of the ATTACHMENT: a viewer already connected reads it, but a cold
   session — the case where nothing else holds it — is detached by that same
   admission's release, so the next attach starts a new epoch with an empty
   replay — a notice about this attachment, not a durable record of the failure
   (see "A `pending` admission that fails LATER" above for what a client
   reconciles against instead). Like `notification` it is NOT an `AgentEvent`
   and must not be painted into the transcript — it is a notice about a request,
   not a turn — and a renderer that does not know the type ignores it and still
   advances its receipt cursor.

### Harness-injected rows: `provider_payload.harness_injected`

Some user-role rows were NOT typed by a person. The harness itself queues them:
the goal judge's continuation prompt ("Continue working toward this goal: …"), the
goal loop's own prompt, the post-compaction auto-continuation, the connectivity
continuation that records why one answer arrived in two pieces across a network
interruption. They are persisted as `Message(role="user")` because the TRANSCRIPT
must record why the conversation continued — and painting one attributes the
harness's words to the user, which no human-facing surface may do.

Two fields answer "was this row minted by the harness?":

* `message_start.message.provider_payload.harness_injected` — the live event's
  copy. Structured marker, present only where the producer stamped the row.
* the durable row's `payload.provider_payload.harness_injected` — the same key on
  the journal entry a `snapshot`/`/history` page serves, because
  `encode_message_payload` keeps a non-`None` `provider_payload`.

Both mean, in the words of `harness/rows.py::is_harness_injection`'s docblock:
*a row carrying it was never typed by a person, so no human-facing surface may
paint it as their words.* A renderer that reads the marker on user rows paints
nothing for an injected row — the transcript's own copy is the record, and the
user's composer row is reserved for the user's own words.

Neither field is new, and no protocol version moves for this: `provider_payload`
has always been a `Message` field and has always ridden both wires. What changed
is that surfaces are expected to READ it for `role == "user"` (the desktop's
transcript reducer already reads the same key for tool rows), and that the
harness now honours the rule at the emit site as well: a row the shared
`is_harness_chrome` decision recognises is no longer announced as a
`message_start` event at all, so a viewer that has not been taught the marker
cannot paint chrome it was never sent. An owner on an older build still sends
these rows, which is why the marker (and the recogniser) remain the contract.

### Hub deliveries on user-role rows: `provider_payload.hub_receipt`

A comms delivery to a running child (a steer, a note, a question) is persisted
as a `Message(role="user")` whose text is the model-facing `<parent-message>`
envelope, because that is what the model must read. The envelope is NOT a
display body: a surface that re-parses it is guessing provenance from text, and
a surface that does not recognise it paints the XML as the user's own words.

The producer therefore stamps the typed facts a `hub_message` custom carries
onto the persisted row, under the same namespaced key both wires already
carry:

* `message_start.message.provider_payload.hub_receipt` — the live event's copy.
* the durable row's `payload.provider_payload.hub_receipt` — the same key on the
  journal entry a `snapshot`/`/history` page serves.

Shape: `{direction: "to_child" | "to_parent", expects_reply: bool, steer: bool,
body: str}` plus advisory `label`/`job_id` when the producer had them. `body`
is the edited bytes the reader must see; the row's own `text` remains the
envelope and is what providers receive — role, content, identity and
scheduling are unchanged by the marker, and unrelated `provider_payload`
bookkeeping on the row is merged around, never replaced.

The consumer rule is POSITIVE PROVENANCE, read BEFORE any human-row
classification: a valid marker means the row is the same hub receipt the
`hub_message` custom path paints (never a user bubble, never the envelope); a
malformed or body-less marker is not a receipt and the row keeps its ordinary
user handling; a row without the marker is untouched, so transcripts written
before the marker existed keep their legacy treatment. `hub_receipt_marker` in
`local_operator/harness/hub_receipts.py` is the one definition all surfaces
read (mobile projection, TUI main and child views; the desktop reducer mirrors
it byte-for-byte).

### The `notification` frame

Emitted **if and only if** the bridge observes a newly published, unseen
`completions` row whose kind is `complete` or `error`, on a bridge that has
already taken a baseline attention reading. No engine event triggers one —
in particular `turn_end` is ONE MODEL CALL and `agent_end` routinely arrives
while `task` children still run, so neither is the turn-over signal. The
authority is `Session._publish_attention_outcome`, which makes that decision
inside the process owning the job manager; the bridge observes it rather than
re-deriving it, which is why a frontend cannot disagree with the TUI.

`ask`/`approval` never travel as `notification`: they already reach the app as
`pending_gate` in the snapshot and update frames, and a second channel for the
same card would duplicate it. `interrupted` is suppressed (the user pressed the
key themselves).

The frame is **live-only, never replayed**. An edge whose whole value is
timeliness must not arrive hours after a reconnect, and a retained notification
would push a real transcript event out of the 256-frame budget. Its `seq` still
advances, which keeps `seq` monotonic across both publish paths; the gap
arithmetic is unaffected because `gap` is computed against the oldest RETAINED
frame. The durable signal for a missed completion is `attention` plus the
sidebar's unseen mark, both of which survive a reconnect.

`body` says what happened rather than that something happened. For `complete`
it is the last assistant line (`body_is_snippet:true`); for `error` it is the
session's own recorded failure text (`body_is_failure:true`), read from the
`session_incident` record's unrendered `raw` so the banner names a cause the
user can act on instead of only "Stopped with an error". Both degrade to the
house sentence when unavailable, and BOTH are suppressed entirely when
`display.notification_session_name` is off — one flag over every
session-derived fact, decided in the backend. The two flags are never both
true. An `interrupted` or `complete` body is never the failure text and an
`error` body is never the last assistant line: a failing turn's last sentence
routinely reads as a success.

Parked gates do **not** travel as `notification`. They keep using
`pending_gate` in the snapshot and `frontend.update` frames, which the app
already receives; a second channel for one question is how one gate becomes
two banners. `pending_gate` gained an **additive, optional** `session_name` so
a gate banner can be triaged — "Waiting for approval" with several sessions
open names none of them. It is `""` when
`display.notification_session_name` is off, and absent/empty on an older
backend, so it is additive in both skew directions and an unchanged renderer
keeps drawing the anonymous card it draws today.

`payload.contract` (`1` today) is advertised as `features.notification_contract`
in `/v1/capabilities`. Additive fields do not bump it. A renderer seeing the
capability owns every completion banner and must stop toasting on `agent_end`,
or one turn produces two banners; a renderer not seeing it is talking to a
backend that composes nothing.

`POST .../{id}/notified` claims the right to raise ONE banner for a completion,
through `AttentionStore.claim_delivery(..., backend="desktop")`. Exactly one
surface wins per `completion_token`, so a TUI observer and the desktop watching
the same idle session produce one toast between them. Claim-then-deliver means
the claimant must BE the deliverer: call it immediately before constructing the
OS notification and never before the focus gate, because a claim taken for a
banner that is then suppressed is delivered to nobody, permanently. It is cold
(no bridge acquire, no runtime spawn) and it **never** advances the read
watermark: `unseen` and the sidebar mark survive it untouched.

A cold reconnect, HTTP restart, detached interval, expired replay cursor or future
cursor requires a gap snapshot. One live shared bridge retains at most256frames
and8MiB; each subscriber has the same backlog bounds. A SINGLE frame larger than
8MiB (e.g. a recovery `history_delta` spanning a huge journal) is never queued,
retained for replay or used to close anyone: each opened subscriber instead
receives, in that frame's place and on the same connection, an in-band `gap`
followed by a fresh `snapshot` (frames behind it at or below the snapshot's `seq`
are superseded — journal-order corrections excepted, as at open — newer ones follow it), and a reconnect whose cursor predates it
gets `open{gap:true}`. Overflow emits `gap` and
closes instead of silently losing semantic events — and an OVERFLOW is only
reached by a subscriber that has already been served its snapshot. A subscriber
that has not opened yet is never disconnected for backlog: the frames it would
have held are the ones the snapshot supersedes (see item 3 under "Stream ordering
and lifecycle"), so they are dropped rather than closed over. Max32subscribers per
session, 64cached bridges; only idle bridges are evicted. Job trajectories stay out of
snapshots and deltas, through existing canonical serializers. Per-job trajectory
retrieval is not exposed by this HTTP checkpoint yet.

**A bridge outlives its last viewer's transport for a bounded dwell**
(`RECONNECT_DWELL_S`, 20 s, strictly inside the 45 s watch lease). The renderer's
own retry schedule runs 500 ms to 8 s, so a break inside that window is not a new
subscription: it is the same bridge, the same epoch, the same runtime, and a
replay that has been recording the whole time — which is what makes `gap:false` a
claim the bridge can keep. During the dwell the bridge asserts the viewer's
presence to the runtime as RESIDENCY ONLY (`can_notify`, never `visible`): the
runtime is not torn down under a returning viewer, and the notification ladder is
not told a person is reading a session they have walked away from. A dwell is
never armed by a subscription the bridge itself revoked, it is deliberately not a
term in the daemon's retirement drain, and it is cancelled outright — with the
subscription and the facade — by a session delete, by pool shutdown, and by a
dwell of zero (which is the detach-immediately behaviour).

Watch ownership belongs to an active SSE subscription, not an arbitrary window
ID. Visibility and native-notification delivery are aggregated independently
across its unexpired leases. Renew while the surface is genuinely alive; no
heartbeat automatically grants presence. Expiry clears runtime presence, and ASGI
disconnect cleanup is shielded from the cancelled request scope so lease revoke
and detach actually reach the runtime. A stream alone means neither visible nor
notification-capable. Electron must set can_notify=false until native delivery
really exists.

Notification CONTENT and cross-surface arbitration are now backend concerns: the
`notification` frame above carries composed `{title,status,body}` and
`/notified` arbitrates who may raise the banner. What remains outside these
routes is the renderer's own business — its local TTL dedupe map (keyed on the
backend-minted `dedupe_key`), its focus gate, and notification-click behaviour.
The backend still never DELIVERS an OS toast for a leased desktop surface; it
composes for a frontend that does.

### Turn supplements: the `supplement_v1` row and the `supplement_progress` event

"Highlights" (contract: `local_operator/supplements/contract.py`; design authority
`docs/design/turn-supplements.md` §2.4/§2.7) is the block an owner runtime may add
under a final answer — file callouts for what the turn produced, and (once the
generator lane ships) a small generated graphic. It is decided after the turn's
`agent_end` is emitted, and it never reaches the model's context.

**The gate is two halves, ANDed** (`supplements.contract.negotiated`): the owner
advertises `supplements-v1` only when it can honour the lazy read op
(`supplements_for(anchors[]) → {anchor: newest row}`), and the viewer declares
`supplements` on its auth frame (`auth["supplements"] = true`; the desktop live path
declares `?supplements=1` on its events route instead — the `entry_ts` shape; that
parameter is read by the events route: a subscriber that declares it is the only one
handed `supplement_progress` frames, live or from replay). Only then
may the runtime send `supplement_progress` events or project supplement rows; a viewer
that does not declare receives neither, so it never paints an unknown kind. Rows are
journaled either way, reach a desktop as ordinary history entries (raw `custom` rows)
and the other surfaces through the lazy read op.

**The row** — a durable custom entry:

```jsonc
{"id": "22130e9a88661cd6d09c59fa0f765b2d", "ts": 1791000002.0, "type": "custom",
 "payload": {"custom_type": "supplement_v1", "details": { /* below */ }}}
```

`payload.details` (`supplements.contract.SupplementDetails`); the required keys plus the
staged optionals (`files_more`, `more`, `images`, `decision`, `instruction`, `model`,
`turns`, `tokens_in`, `tokens_out`, `cost_usd`, `error`, `detail`, `cause`, `dismissed`):

```jsonc
{
  "anchor": "a1b2c3d4e5f60718293a4b5c6d7e8f90",  // the final assistant message id
  "job": "3f9c1a7e5b20",     // stable across versions of one anchor
  "version": 1,              // +1 per regeneration; readers take the NEWEST per anchor
  "state": "done",           // decided|queued|done|failed|cancelled|skipped
  "files": [{"path": "reports/latency.md", "name": "latency.md", "kind": "markdown",
             "size_bytes": 4120, "mtime": 1790999940.0, "why": "written by write"}],
  "components": [{"attachment": "<32-hex digest>", "title": "Latency by region (ms)",
                  "source": "bench.csv rows 1-4 (tool result of bash at 10:41)",
                  "mime": "text/html", "height_hint": 320}],
  "more": ["rel/path…"],     // ≤ 20; the "N more" paths; same denylist as files
  "at": 1791000002.0
}
```

Paths in `files`/`more` are session-relative (or `~/`-relative), never absolute. A row
carrying `error: "superseded"` (a newer turn moved past it) or `dismissed: true` renders
NOTHING on every surface, whatever its state.

**The stale-row rule, for every reader.** Read the newest version per `anchor`; when a
non-terminal row (`decided`/`queued`) has no live job in the answering runtime — a cold
read, or a cut job — render it as `cancelled · Retry`, never a spinner that cannot
finish. A terminal `done` row with nothing inside renders nothing either.

**The event** — `supplement_progress`, a new `AgentEvent` family (additive on the
tolerant frame; no `PROTOCOL_VERSION` bump), sent only to viewers that negotiated:

```jsonc
{"type": "supplement_progress", "anchor": "a1b2…", "job": "3f9c1a7e5b20", "version": 2,
 "state": "running",     // + running|cancelling, which are LIVE-ONLY, never journaled
 "stage": "generating",  // deciding|generating|validating|repairing; "" outside running
 "elapsed_s": 41.5,
 "files": [], "components": [],  // only on decided/done; done carries the components
 "error": "", "error_type": ""}
```

It arrives only AFTER the turn's `agent_end`, and it carries the `anchor`, so a late
event (the next turn already started) still lands on the right answer. `lop exec` never
produces one (its turns are outside the trigger), and SDK event streams are unchanged.
Under backpressure, supplement frames fold keep-newest — the family is
self-replacing by construction — and its fold key lives in `session/delta_merge.py`.

**Not in this release.** No image components (v1 documents carry HTML only); no mesh
transfer (a file or component a peer device holds reads as "on <peer>" with previews
disabled — `GET …/attachments/{digest}` already answers 409 `attachment_on_peer`); the
native (phone) WebView frame is pending its own lane; and the static preview routes
(`/v1/static/*`) are not yet token-ENFORCED -- Phase A accepts tokens and mints
short-lived signed URLs (see the static section), but refusing is a later phase
and the client change to present a credential is the recorded follow-up. Shipped since
this contract's head: two renderer lanes consume the wire today -- the TUI (the file
callouts, the `N more` disclosure and the state line; an HTML component is skipped
silently, no placeholder) and the desktop UI (the same callouts and state line, each
component in a sandboxed frame with its one `Source: ...` caption) -- while the relay
web renderer is in review (core PR #2222) and the native phone renderer is a separate
lane, not shipped.
The READ half is implemented (routes lane C2): the desktop document route serves the
assembled component as `{html}` by digest (`nosniff`, `Cache-Control: no-store`, 409
`attachment_on_peer` passed through for a peer-held blob, an unassemblable blob an
ordinary 404), keyed by `AttachmentDigest` so a caller-supplied path can never be part
of the request; the `?supplements=1` events-route reader gates `supplement_progress`
per subscriber on live AND replay; and the relay serves both the document (`{html}`,
the digest additionally reference-checked against that session's journal) and the
recorded file callout (`row["files"][i]`, suffix-allowlisted `Content-Type` — never
`text/html`, SVG or `+xml` — a 10 MB cap, and the §4.3 denylist re-applied per
request).

### The per-session file index (`session_files: 1`)

`GET /v1/desktop/sessions/{id}/files` answers *which files did this conversation, and the
subagents it launched, produce?* It exists because a transcript scan cannot answer it: a
generated image or video is a content-addressed DIGEST in the tool result and has no
filesystem path anywhere, subagent files are invisible from the parent's journal, and a scan
that stops after N messages or reads pruned content misses the rest. The index is derived from
the journal (`local_operator/session_files/`), cached outside the session directory
(`<config>/cache/session_files/<id>.json`, schema-versioned, safe to delete) and resumable.

**Authority and scope.** A backend advertising `session_files: 1` is authoritative: display
ONLY its index rows (writes/edits, command outputs, artifacts, screenshots/downloads,
Highlights and proven subagents). Do not merge client-scan prose/`read` mentions. The legacy
client scan is capability-absent fallback only.

**Query** (all optional): `scope=family|self` (default `family`: the conversation plus the
subagents its own roster names, depth <= 3, <= 64); `kind` and `origin` (comma lists; `origin`
is closed to `generated|written|screenshot|download|edited|command|highlight`, an unknown
value is `422 session_files_bad_filter`; `kind` is the backend vocabulary of
`supplements/candidates.kind_of`); `highlighted=0|1`; `q` (<= 256 chars, case-folded substring
over name and display path); `sort=recent|name|kind|modified|created|size` and
`order=asc|desc` (defaults: `recent`, and per-sort newest/biggest/A-Z first); `limit` 1..200
(100); `cursor`. A cursor is opaque and bound to the query that minted it: a cursor from a
DIFFERENT query or garbage is `422 session_files_bad_cursor`; a cursor from an older
`revision` (a turn settled between pages) restarts at the top with `cursor_reset: true`.

**Answer**: `state` is `ready`, `building` (a cold scan of a very large journal is still
running in the background: partial rows are real, poll again; `scan.covered_bytes` of
`scan.total_bytes` shows progress) or `unsupported` (a peer's conversation on a backend
without `remote_files`, or an owner that predates the peer index — then
`unsupported_reason: "peer_update_required"` and `device_name`; see §"Remote files"). `revision` is monotone per session while the
journal only grows and changes whenever the index changes. `total` counts rows matching every
filter; `counts` is the per-kind census BEFORE the `kind` filter so chips can show every
count. A draft id answers an empty `ready` page (not a 404); an unknown id is the shared 404; a
silent peer that might hold the id is the shared `409 session_unresolved`.

**Rows** carry `ref` (`{type:"path",path}` with an ABSOLUTE path, or `{type:"artifact",digest,
content_type}` with no path), `name`, `kind`, `size_bytes`, `created_at`, `modified_at`,
`width`/`height`/`duration_s`, `origin`, `tool`, `tool_call_id`, `intent`, the journal
`first_seq`/`last_seq`/`first_ts`/`last_ts`/`touches`, `highlighted`/`highlight_why`,
`session` (`{id,role:self|subagent,child_id,label}`) and `exists`. `id` is stable across
re-scans. `size_bytes`, `created_at`, `modified_at` and `exists` are a `stat` taken at
response time for PAGE rows (`created_at` is the filesystem birth time where the platform has
one); a file that is gone, and every artifact, falls back to the journal's recorded values.
Sorting by `modified`/`created`/`size` sorts by those displayed values and costs one `stat`
per candidate row, under a time budget: `stat_complete: false` says some rows sorted by their
recorded values. The revision does NOT move when a file changes on disk; re-request the page.

**Artifact bytes** stay on `…/attachments/{digest}` (parent) and
`…/children/{child_id}/attachments/{digest}` (`row.session.child_id` selects the child form).
`POST …/files/{file_id}/materialise` copies a digest-only artifact to
`<session scratchpad>/generated/<sanitised name>` (a COPY, never a link: the store is
content-addressed and shared) and returns its absolute path; idempotent (`created: false` for
an identical existing copy), never overwrites a different file, and writes only under the URL
session's scratchpad. Refusals: `404 session_files_file_not_found`, `409
session_files_not_an_artifact` (the row already has a path), `409
session_files_unsafe_destination` (hostile symlink/moved parent, or no safe directory
operations on this platform), `410
session_files_artifact_missing` (the store entry was pruned), `500 session_files_materialise_failed`.

**Privacy.** The desktop route returns absolute paths because the bearer-gated renderer
already holds them. The service takes `display=True` for any surface that leaves the machine
(mesh, phone): cwd-relative or `~/` paths only (memo S-R14). Sensitive paths
(`supplements/denylist`, with the session's own scratchpad un-denied) are never indexed.

**Durability.** `generate_image`, `generate_video` and `video_status` results now also write
`details.artifacts[]` (`digest`, `kind`, `name`, `content_type`, `size_bytes`, `width`,
`height`, `duration_s`) - additive, and `provider_payload.details` survives the prune pass
that blanks `content`. Older sessions backfill from the `AttachmentContent` blocks in
`content` while those are unpruned; an old row that was already pruned is the one thing the
index cannot recover.

### The user-attachment inventory (`session_attachments: 1`)

`GET /v1/desktop/sessions/{id}/user-attachments` answers *which files and pictures did the
person attach to this conversation?* A renderer cannot answer that from loaded history: pages
arrive newest-first on demand, so a PDF from the first turn of a long conversation is not in
memory when the canvas opens, and listing only the loaded rows would claim "nothing attached".
The route scans the whole journal (`local_operator/session/user_attachments.py`).

Each item: `{message_id, ts, index, kind: document|image, attachment, filename, mime_type,
bytes, path, exists, stored_path, stored, injection, materialisable}`. `index` is the block's position in its
message's `content`; `attachment` is the store digest (`null` when the row's inline bytes are
not in the store); `path` is the ORIGIN path and `exists` whether it is still a file (`null` with no origin),
`stored_path`/`stored` the retained
store copy and whether it is on disk now. `materialisable` is `false` when the sensitive-path
denylist (the file index's `make_deny`) refuses the origin path, the original filename or the
name a copy would get (`~/.ssh/id_rsa`, `.env`, `<config>/master.key`) — and for every row
sharing a refused digest. Such a row is still listed (the person attached it), but no
open/reveal/copy-path action may be offered for it. **Metadata only:** bytes stay on
`…/attachments/{digest}`; there is no second transport. User rows only, and never a
harness-injected row (`provider_payload.harness_injected`).

States: `ready` (complete), `unsupported` (a peer's conversation without `remote_files`, or
an owner that predates the peer index), `unavailable` (an archive
this host cannot decode). `truncated: true` past 2000 items. Admission is the file index's
(404 unknown id, 409 silent peer, empty `ready` for a draft). Absent key: the renderer
aggregates loaded rows and must not call the route.

`POST …/user-attachments/{digest}/materialise` copies a listed attachment's RETAINED bytes to
`<session scratchpad>/generated/<name>` (the file index's hardened copy: pinned no-follow
directories, sanitised name, MIME-derived extension, idempotent, never overwrites). The
digest must be one the person attached to this conversation (the store is shared, so a bare
digest proves nothing). Refusals reuse the file index's codes: `404
session_files_file_not_found` (also for a `materialisable: false` row — the file index
answers the same for a denied path, which it never lists — checked before any byte is read,
so nothing is written), `410 session_files_artifact_missing`, `409
session_files_unsafe_destination`.

### Remote files (`remote_files: 1`)

docs/design/remote-files-parity.md. A conversation another device holds answers the same
routes as a local one:

- **Transcript bytes** (`…/attachments/{digest}`, `…/waveform`, `…/supplements/{digest}/document`,
  and `…/children/{child_id}/attachments/{digest}` for a remote subagent) look in this device's
  store, then the session's replica, then the bounded remote cache
  (`<config>/cache/remote-files/`), and only then pull once from the owner (S1's
  `net_file_get`, so the owner's view-role confinement applies to every byte). A peer's bytes
  are streamed with `Accept-Ranges: bytes` (206 for a `Range`); a local conversation's answer
  is unchanged.
- **Statuses** (retryable and permanent differ by STATUS, which always reaches the renderer):

  | Status | `code` | Meaning |
  |---|---|---|
  | 200 / 206 | — | bytes |
  | 504 | `attachment_owner_unreachable` | the owner (or this device's relay) is not answering; retry |
  | 504 + `Retry-After: 2` | `attachment_fetch_pending` | still transferring after 20 s; the pull continues and a retry joins it |
  | 409 | `attachment_peer_outdated` | the owner predates mesh file transfer; `lop network update <device>` |
  | 409 | `attachment_on_peer` | the owner refused (not referenced, view revoked, …); permanent |

  Never 503 (reads as the desktop plane closing).
- **Files and user attachments** (`…/files`, `…/user-attachments`) are the OWNER's own index,
  paginated with its opaque cursors and revisions, paths in display form (`~/…` or
  cwd-relative). Each row/item adds `remote: true`, `origin_device: {id, name}` (from this
  device's catalogue, never the owner), and `remote_read: {kind: "attachment"|"path"} | null`
  or `remote_unreadable: "not_referenced"|"outside_session_files"|"missing"|"too_large"|"sensitive"`.
  The listing adds `remote: true`, `unsupported_reason` and `device_name`. Readability is
  advisory: every byte is re-checked by the owner. Workspace files are never readable from
  another device (`outside_session_files`); credential-shaped files are never listed. An
  unreachable owner is 504 `session_files_owner_unreachable`; a page over one link record is
  trimmed and `next_cursor` continues where it stopped.
- **`GET …/files/{file_id}/content`** (peer only) streams one readable row (statuses above;
  409 `session_files_remote_unreadable` with `params.reason` for an unreadable row). Passive
  types are served as themselves, anything else as `application/octet-stream`, with `nosniff`
  and `Content-Security-Policy: sandbox`.
- **`POST …/files/{file_id}/download`** (peer only) lands the row in `~/Downloads` (or
  `<config>/downloads` when that is not a folder): sanitised name, never overwrites (a
  same-bytes file is reused with `created: false`, else `name (1).ext` … `name (99).ext`, then
  409 `session_files_download_exhausted`), streamed copy verified against the content address
  before a no-replace publish (409 `session_files_download_mismatch` lands nothing), 409
  `session_files_sensitive_name` for a credential-shaped name.
- **Cache budget**: `desktop.remote_files_cache_bytes` (LIVE, default 1 GiB; `0` keeps
  nothing after serving and turns precache off), LRU by last use.
- **Library**: peer sessions' files enter the same index (metadata only, refreshed every
  5 min while this device is in a network, per session only when its catalogue `mtime`
  moved). A row whose every occurrence is a peer's carries `remote: {device_id,
  device_name}` and `ref.path: null` (a peer's path never resolves on this disk); a digest
  this device also holds is ONE local asset. List, detail and thumbnail never contact the
  owner (no bytes yet → the designed thumbnail 404); only `…/content` fetches, with the
  statuses above. A session gone from two answered catalogue reads is dropped; an
  unreachable device's rows are kept.
- **Precache**: the catalogue poll prepares the image/audio/video files (each at most
  32 MiB) of ACTIVE remote sessions — reachable, unarchived, moved within 2 h, plus the last
  8 opened here; at most 16 per pass, each re-listed at most once a minute and only when it
  moved. Opening a remote session's files prepares it at once. One precache pull per owner
  at a time, so an on-screen request is never queued behind it; a pass stops at the budget.

### Verification

`tests/e2e/test_desktop_sessions.py` drives real loopback HTTP and the production
Session/ServingSessionHandle/RuntimeServer/AttachClient with only the provider
stream scripted: same-session terminal controls, consumed team prompt, durable
single admission, actual runtime ask/approval futures, invalid/stale answers,
ordered replay, session isolation, disconnect/watch cleanup and reopen. Two of
its cases assert the `notification` contract on the ordered frame log, which is
the only shape in which a COUNT is checkable: a real multi-step turn (a tool
call, then an answer) emits several `turn_end` frames, one `agent_end` and
exactly one `notification`; and a turn that ends with a registered `task` child
still running emits none at all until the child settles and its re-entry turn
completes. `tests/unit/server/test_desktop_notifications.py` covers the frame's
gating, the replay exemption, the gap arithmetic and the `/notified` claim.
`tests/e2e/test_desktop_spawn.py` additionally executes the real detached process
launcher using the built-in test provider, then recreates the HTTP lifespan and
checks stable identity/title, persisted receipts, authoritative history and epoch
reset. The test-owned runtime exits through its own stop protocol. Neither test
uses operator credentials or connects to operator sessions. Unit tests exercise
receipt crash ambiguity, byte/count overflow, lease aggregation, cache isolation
and the inclusive history paging boundary.

## The Notifications inbox (`notifications: 1`)

The operator's machine-wide inbox: items agents post with the `notify` tool plus
the OPEN asks agents are blocked on (`docs/design/notifications-inbox.md`). Every
route is cold — none opens a session, dials or starts a runtime — because items
outlive the runtime that raised them. All need the desktop bearer (401 without).
Absent `features.notifications`, a renderer must offer no page, sidebar row,
slash destination or feed branch, and must strip the `notifications` sidebar id
on save (an older core refuses it).

| Route | Body / query | Answer (`result`) |
|---|---|---|
| `GET /v1/desktop/notifications` | `state=unread\|all\|dismissed` (default `unread`), `source=notify\|ask`, `priority=high\|normal\|low`, `session_id`, `cursor`, `through_seq` (freeze first-page boundary), `limit` 1..100 (default 50) | `{items, next_cursor, observed:[{id,revision}], unread_count, waiting_count, waiting_unread_count, high_water, waiting?}` — `waiting` (open asks, not paged) rides the first page only |
| `GET /v1/desktop/notifications/count` | — | `{unread_count, waiting_count, waiting_unread_count, high_water}` |
| `GET /v1/desktop/notifications/{id}` | `id` = `n_<16 base32>` or `ask:<session_id>:<ask_id>` | `{item, history, session, anchor, projects, asks}`; 404 `wire.errors.notifications.unknown_item`, 422 for a malformed id |
| `PATCH /v1/desktop/notifications` | `{op: read\|unread\|dismiss\|undismiss}` plus EXACTLY ONE target: `ids:[{id, revision}]` (1..500), or `session_id`+`through_seq`+`observed`, or `all:true`+`through_seq`+`observed` (0..500 tokens) | `{changed, skipped:[{id, reason}], unread_count, waiting_count, waiting_unread_count, high_water}` |
| `POST /v1/desktop/notifications/seen` | `{items:[{id, revision, anchor_id, visible_since_ms?}] (1..100), evidence:{surface, session_id, input_kind, input_at_ms, visible_since_ms}}` | same shape as PATCH |

**Item shape** (`notifications/items.py`, one shape for both sources): `id`,
`source` (`notify`/`ask`), `priority`, `title`, `excerpt`, `created_at`,
`updated_at`, `seq`, `revision`, `read`, `read_via`
(`explicit`/`in_view`/`null`; creation is always unread), `dismissed`, `repeat_count`, `key`,
`anchor_id`, `session{id, title, agent_id, live}`, `projects[{key, name,
status}]`, `ask` (the open ask's question/dismissibility, else `null`) and
`actions{dismiss, answer, read}`. An open ask always reports `high` and
`actions.dismiss=false`. `live_state` is core's own vocabulary
(`busy`/`idle`/`attached`/`wedged`, and `""` for a cold row); this path is a
cold reader, so it reports `idle` when the liveness marker shows a resident
runtime and `""` otherwise, with `live` as the boolean beside it. The detail
route's `session` adds `cwd`.

**Writes are token-bound (R10), never sweeps.** A by-id write names the
`revision` it rendered — a newer revision is `skipped: stale_revision` and stays
unread. A by-session or all-items write must carry `through_seq` AND the
`observed:[{id,revision}]` tokens the list returned. Tokens bound both source
stores and the rendered filters/page; the scalar bound alone cannot identify
asks. Missing observations are 422, not a legacy sweep. Session scope only
narrows that set. Concurrent new revisions are skipped, never silently cleared.

**Seen evidence is per item, and focus is not an edge.** `input_kind` is
`pointerdown`, `keydown` or `wheel`; a focus-only report is 422 (D12). When an
item supplies its own `visible_since_ms`, the server checks that stamp against
THAT row's current `updated_at`, then `visible_since <= input_at <= now` and the
120 s freshness/dwell rules. The batch field remains the fallback for clients
that have not added per-item stamps; a mixed batch is judged row by row (D13).

**Banners (`high` only) and the `update` feed branch.** `normal` and `low`
never raise a native notification; they are the badge and the page. A `high`
item is claimed at most once per revision by any banner producer
(`claim_delivery`), and only while the row is still unread AND still
UNDISMISSED — a dismissed row is never claimed, which is what keeps a keyed
update to something the operator put away out of view (contract §1.3). The
claim is released when a delivery attempt produces nothing
(`release_delivery`), so an owed banner is never lost, and a later content
change bumps `revision`, which makes the row claimable again.

EVERY RUNG HOLDS A REVISION FOR `delivery.BANNER_GRACE_MS` (2500 ms) from its
last content change before claiming it. The desktop's in-view receipt needs a
1 s dwell after a fresh input (`POST .../notifications/seen`), so a raise at the
write could never be cancelled by the operator already looking at the item;
the hold is bounded, it only ever suppresses a banner for a revision ALREADY
READ when it expires, and an unread revision always raises. An unchanged
or dismissed update (`action` `unchanged`/`absorbed`) never raises and so never
suppresses its run's completion banner.

The desktop leg raises it on the `notification` frame with `kind: "update"`
(`notification_contract` stays `1`; a renderer that does not know the kind
renders it as text):
`{kind, notification_id, item_revision, priority, title, body, session_id,
focus_policy, dedupe_key}`. It is published only while a live desktop lease
advertises `update` in `can_notify_kinds` — and only to the subscriptions of
THIS feed that advertised it, never to every subscriber on the machine.

The burst ceiling is a WINDOW, not a tick: at most `desktop_feed.BURST_LIMIT`
(3) individual banners per `ITEM_BURST_WINDOW_S` (10 s), then ONE digest frame
`{kind, overflow: true, count, notification_ids, priority, dedupe_key}` which
claims the WHOLE remainder of that window in the same pass. A per-tick ceiling
re-armed every 100 ms, so ten items became ten banners in a third of a second;
a window is what makes "one interruption that says ten" true. The same two
gates the completion leg applies — the `display.notifications` switch and the
identity guard — refuse before any claim, so a gated revise is neither published
nor stranded. A runtime run that raised (or handed off) an item banner does not also
raise its own completion banner; `error` ends always do.

**All means the entire explicitly requested scope, not the first 50 rows.**
With `notification_bulk_selection: 1`, use the server-side selection contract
below. The following enumeration protocol remains supported for legacy clients:
on an explicit mark-all/dismiss-session gesture, clients enumerate every page of
that state/source/priority/session scope with progress/count feedback, freeze
the FIRST response's `high_water`, pass it as `through_seq` on every later GET,
and union each page's `observed` tokens. Keep the first page's ask refs; do not
refresh them into a later ask set. Then PATCH batches of at most 500 tokens with
the same boundary. A filtered action must name its filtered scope; it never
silently widens to the whole inbox. Read/unread applies to observed live ask
marks as well as notify revisions, without touching ask logs.

#### Filtered bulk selection and guarded Undo (`notification_bulk_selection: 1`)

This additive desktop capability uses the **existing GET and PATCH routes**.
Legacy bodies and the relay's shared legacy validator retain their exact
behavior. The CLI has no new command family; its existing observed-id gestures
are unchanged. Without this capability, a client must not silently treat the
loaded page as the entire filtered selection.

Preview an entire scope (not just its loaded pages):

```http
GET /v1/desktop/notifications?preview=true&state=all&kind=all&bulk_priority=normal_up&count_session_ids=aaaaaaaaaaaa&count_session_ids=bbbbbbbbbbbb
```

Filters: `state=unread|all|dismissed` (default unread),
`kind=all|asks|updates` (default all),
`bulk_priority=any|high|normal_up` (default any; normal_up means high OR normal),
and optional `session_id` (one exact 12-hex session). `all` excludes dismissed
updates, just like the ordinary list. Open asks remain visible under unread
regardless of their read mark; they are always high priority. Preview refuses
legacy `source`/`priority`, cursor, and client `through_seq` rather than widening
or ambiguously merging the scope. `count_session_ids` is an optional repeated
query key, at most 50 session ids: it requests aggregates only, never broadens
the selection. All response examples use the existing CRUDResponse **`result`**
wrapper, not a new envelope:

```json
{"selection":{"token":"<43 URL-safe characters>","through_seq":725,
 "expires_at":1793200000000,"eligible_count":620,"eligible_unread_count":400,
 "skipped_ask_count":2,"session_counts":{
   "aaaaaaaaaaaa":{"eligible_count":300,"eligible_unread_count":200},
   "bbbbbbbbbbbb":{"eligible_count":0,"eligible_unread_count":0}}},
 "unread_count":700,"waiting_count":2,"waiting_unread_count":1,"high_water":725}
```

Preview does not change notification or ask state. It stores only bounded
selection metadata. Its update count and server watermark are captured in one
SQLite transaction. **Every content or state write advances `seq`**, including
read-state changes, so a later arrival, content revision or state ABA cycle
cannot enter the selected set at commit. Delivery claims deliberately do not
advance `seq`; that is safe because no bulk path, Undo included, reads or
writes the delivery fields. A bearer-hash binding plus the
store-local token namespace prevents reuse after auth rotation or in another
config/account store. Neither bearer nor notification bodies are stored in the
selection metadata.

Apply with one request, including any unchecked rows as subtractive exclusions:

```json
{"op":"dismiss","selection_token":"<token>","excluded_ids":["n_aaaaaaaaaaaaaaaa"]}
```

`op` is `read|unread|dismiss|undismiss`. `excluded_ids` is optional (0..500
validated item ids, canonicalized as a sorted set); it can only remove matches,
never grant access to another row/revision. The token is mutually exclusive
with all legacy targets. For partial selection, use
`{op,ids:[{id,revision}],through_seq:<list high_water>,receipt:true}`. This
opt-in path requires both the list watermark and each observed content revision;
it excludes asks even for read/unread. Legacy `ids` without `receipt:true`
keeps its earlier behavior.

Receipts are compact at every result size; they contain no full matching-id list:

```json
{"changed_count":618,"skipped_count":1,"excluded_count":1,
 "eligible_count":619,"skipped_ask_count":2,"unread_delta":-399,
 "session_counts":{"aaaaaaaaaaaa":{"changed_count":299,"unread_delta":-199},
                   "bbbbbbbbbbbb":{"changed_count":0,"unread_delta":0}},
 "operation_token":"<token>","through_seq":725,"expires_at":1793200000000,
 "replayed":false,"unread_count":301,"waiting_count":2,
 "waiting_unread_count":1,"high_water":1343}
```

`changed_count` counts actual state transitions only; `skipped_count` counts
updates that became stale/unavailable or already had the requested state.
`excluded_count` counts excluded rows still eligible under the frozen boundary
at commit (a subsequently changed excluded row is stale, not falsely counted
as changed). `eligible_count` is the original update count minus that exclusion
count. `unread_delta` is the actual change to the undismissed-update badge;
per-session deltas cover only the at-most-50 requested scopes. Global badge
counts are freshly queried after commit and can include concurrent arrivals.
Replay returns the saved receipt with `replayed:true` and fresh global badges:
**do not apply its deltas a second time**. The same selection token with a
different op or exclusion set returns 409 `selection_operation_conflict`.

An optional recount never broadens a frozen selection or extends its expiry.
Send exclusions in a body, with the read-only `preview` op on the same PATCH
route:

```json
{"op":"preview","selection_token":"<token>","excluded_ids":["n_aaaaaaaaaaaaaaaa"]}
```

`excluded_ids` is optional, at most 500, validated exactly as on a mutation.
`op:"preview"` changes no item, mints no receipt and is not a replay: the token
can still be applied afterwards. Its result is the same `{selection, ...counts}`
shape preview returns, with identical counts to the GET form below. The GET
recount remains for no or a few exclusions:

```http
GET /v1/desktop/notifications?preview=true&selection_token=<token>&excluded_ids=n_aaaaaaaaaaaaaaaa&excluded_ids=n_bbbbbbbbbbbbbbbb
```

**Clients must use the body form for exclusions.** 500 ids in a URL is 16-50 KB,
and uvicorn/h11 refuse a request head over 16 KiB with `400` whenever it arrives
in more than one read, before the route runs. No new filters are accepted with an
existing token. Counts reflect the still-eligible subset; the token, watermark,
expiry and original informational ask count remain unchanged. Recount after
commit returns 409 `selection_already_committed`.

Undo uses `PATCH {"op":"undo","operation_token":"<receipt token>"}`. Row
post-images and complete prior read/dismiss state are persisted **atomically
with the mutation**, and only actually changed rows are recorded. Undo restores
only rows whose post-write sequence AND content revision still match. It
restores read provenance too, never undismisses an entire current filter, never
rewinds the global sequence, and skips intervening content/state/delivery
writes. Undo itself is atomic and replayable; its response has the same compact
counts and deltas (no `excluded_count`). A selection replay after Undo remains
a replay of the original receipt, not permission to redo it.

**Asks are excluded unconditionally on every receipt-backed path.**
`skipped_ask_count` is informational: preview counts matching live asks, including
read asks in unread scope; partial selection counts the supplied ask refs. It
is not settlement authority, nor a durable enumeration of those asks. The UI
may offer the existing separately confirmed, reasoned per-ask `moot` settlement
flow, explicitly labelled irreversible. Neither generic notification dismissal
nor Undo settles/restores an ask. No `include_asks` flag exists.

Bounds: selection handles expire after 10 minutes; committing starts a 10-minute
Undo/replay lifetime. At most **128 live handles per store** and **100,000 retained
row snapshots across all receipts**. Preview matching over 100,000 updates
returns 413 `selection_too_large`, never a truncated success. Capacity exhaustion
returns 429 `selection_capacity` or `receipt_capacity` before any item mutation.
Expired metadata is reclaimed opportunistically by preview/apply; active
receipts are never evicted. An expired, foreign-scope, or unknown token returns
409 `selection_unavailable` (intentionally indistinguishable). Malformed or
mixed targets/filters are 422; ordinary desktop auth/origin gates still apply.

#### Frozen ask-notification reads (`notification_bulk_ask_read: 1`)

The v1 contract above remains update-only, including previously issued tokens
and receipts. A client that sees this **separate additive capability** may opt
into v2 at the **initial select-all gesture**, before choosing an operation:

```http
GET /v1/desktop/notifications?preview=true&include_ask_reads=true&state=all&kind=all
```

This captures bounded pending-ask identities and their notification read marks
alongside the update watermark. It does not mark, answer, settle or withdraw an
ask. There is no second snapshot when the user later chooses read/unread/dismiss:
the same token is used, and its first mutation binds op/exclusions as in v1.
Omitting `include_ask_reads` (or setting false) returns the exact v1 semantics.
Clients must gate combined counts on **both the capability and
`selection_version: 2`**, not reinterpret v1 update-only counts.

**V2 preview additions** (inside the existing `result.selection`):

```typescript
type AskReadSelectionCounts = {
  selection_version: 2;
  eligible_count: number;              // updates + asks; read/unread targets
  eligible_unread_count: number;       // unread updates + unread ask marks
  eligible_update_count: number;
  eligible_unread_update_count: number;
  eligible_ask_count: number;
  eligible_unread_ask_count: number;
  skipped_ask_count: 0;                // supported read targets, not permission to dismiss
  operation_counts: Record<"read" | "unread" | "dismiss" | "undismiss", {
    eligible_count: number;
    skipped_ask_count: number;
  }>;
};
```

`operation_counts.read` and `.unread` include both populations, with zero
excluded asks. `.dismiss` and `.undismiss` count updates only and report the
captured ask population as skipped. Counts are targets, not a prediction that
already-read/already-unread rows will change. The existing bounded
`session_counts` entries also gain the four update/ask subtotal fields above;
their `eligible_count` and `eligible_unread_count` become combined totals.
Pending asks remain selectable in Unread even after read acknowledgement, just
like the existing list. `kind=asks`, `kind=updates`, priority and From filters
retain their current list meaning; Dismissed has no live asks.

Recount uses the **same** body form as v1:
`PATCH {"op":"preview","selection_token":"<token>","excluded_ids":[...]}`.
V2 exclusions are mostly ask refs (up to 81 bytes each), so 500 of them in the
GET query is ~50 KB of URL that h11 refuses with `400`. The GET
`preview=true&selection_token=...` form answers identically for no or a few
exclusions. No `include_ask_reads` or other filters may be added to a recount,
and `reconcile_ids` is refused (`422`): a recount mints no receipt.
It revalidates only captured refs; new asks/updates never enter, and neither
watermark nor expiry advances. Exclusions subtract both kinds of identity.

**V2 mutation/Undo additions** (inside existing `result`):

```typescript
type AskReadMutationCounts = {
  selection_version: 2;
  changed_count: number;              // changed_update_count + changed_ask_count
  changed_update_count: number;
  changed_ask_count: number;
  unread_delta: number;               // UPDATE unread badge delta, unchanged meaning
  waiting_unread_delta: number;       // ASK notification unread badge delta
  counts_high_water: number;          // POST-OP transaction fence for operation + scope counts
  reconciliation?: {
    items: NotificationListItem[];    // existing list projection, real per-row seq
    absent_ids: string[];             // requested ids not present/readable in this store
    high_water: number;               // separate coherent notification read snapshot
  };
};
```

The at-most-50 requested session entries gain `changed_update_count`,
`changed_ask_count` and `waiting_unread_delta`; their existing `changed_count`
becomes combined, while `unread_delta` stays update-only. Each requested session
entry additionally carries authoritative **`unread_count`**, counting all
undismissed unread updates in that session (not only the selection filter),
queried inside the mutation/Undo transaction after all writes. Its fence is
`counts_high_water`. Replay returns the original operation's counts and fence;
a newer client count must not be overwritten by this older snapshot.
`eligible_count` in a
mutation is op-specific: combined for read/unread, updates only for dismissal.
`skipped_count` includes stale, settled or already-at-target acknowledgements.
`skipped_ask_count` means **asks excluded by the operation**, not failed read
marks: zero for read/unread and Undo, captured non-excluded asks for dismissal.
`waiting_count` remains actionable pending questions, unaffected by read state.
`waiting_unread_count` changes with acknowledgements. Fresh badge counts may
also reflect concurrent settlement/arrival; neither delta is an authority to
change actionable waiting count. Apply replay deltas at most once.

**Bounded visible-row reconciliation:** receipt-backed PATCH targets may also
include `reconcile_ids: ItemID[]` (0..500, validated like the existing id target).
This is read metadata, never a mutation target: it cannot expand frozen scope,
change exclusions, or give an ask settlement authority. It is intentionally
excluded from replay identity, so a replay may refresh a different bounded set
of cached rows. The optional `result.reconciliation` carries the existing list
row projection, not detail bodies or ask answers, and authoritative absent IDs.
**`reconciliation.items` combines notify rows and pending-ask rows**: ask entries
use the unchanged waiting-row `ask_item` projection (`source: "ask"`, same
id/read/seq/ask metadata); there is no separate reconciliation `waiting` array.
Only requested `reconcile_ids` appear. A settled requested ask is in
`absent_ids`, including when its local journal has settled before the derived
index catches up.
The desktop's existing read authorization is store-wide: a requested row outside
the selected filter may be read without being changed; unknown and other-store
IDs are uniformly absent. Receipt expiry/auth/scope checks finish before any
reconciliation read. Legacy requests without this opt-in keep their shape.

Watermark distinctions (no separate `operation_high_water` field exists):
- `through_seq`: the original **pre-operation selection** boundary.
- `counts_high_water`: **post-operation** notification transaction boundary,
  also fencing the authoritative requested-session counts. Saved on replay.
- `result.high_water`: the existing fresh global badge read, after commit.
- `reconciliation.high_water`: a **fresh read snapshot** for requested update
  rows/ask marks; may be newer than the saved operation/count fence on replay.
  Every row retains its actual `seq`; it is never relabelled with the operation
  watermark. Ask lifecycle projection follows the existing list's derived
  index, without claiming a cross-store atomic snapshot.

For example, selection `through_seq=100`, operation `counts_high_water=110`,
fresh global `high_water=112` and reconciliation `high_water=113` are compatible.
A reconciled row can legitimately carry `seq=113`. Consumers compare per-row
sequence before replacement and use the reconciliation fence for removals;
they must not overwrite a newer cached row/removal with an older response.
Session badge reconciliation uses `counts_high_water`, not either fresh read's
newer fence. No unbounded ID list or all-page invalidation is necessary.

**Receipt safety:** a v2 preview stores each ask ref, a lifecycle fingerprint
(created timestamp, deadline, questions), and its `ref_state` preimage/sequence
in the notification DB. Apply/Undo revalidate current open refs and mark seq.
The derived index is checked once; where local ask logs exist, each selected
session's journal is read/folded once too, so a committed settlement beats a
stale index. Missing local logs retain the existing mirrored/legacy index path;
an existing unreadable log fails closed. No per-ref journal scans are used.

Update state, ask **notification marks**, and their receipt post-images commit
atomically in one notification-DB transaction. **Ask-log reads are not atomic
with settlement in the separate store.** A settlement racing acknowledgement
may leave a harmless read mark, never reopen or notify an ask. No code on this
path writes `asks.jsonl`, queues a notification or changes ask lifecycle.
Undo restores only actually changed marks whose post-sequence still matches
and whose ask remains valid/open; settled, revised or subsequently marked refs
are skipped. A formerly absent mark is restored as an unread tombstone with a
new seq, preserving the ABA fence. Neither dismissal nor its Undo touches asks,
even when their refs were included in the initial v2 snapshot.

The existing 100,000-row store-wide receipt bound now covers **both** captured
ask refs and retained update post-images. Combined selections over100,000 are
413; retained-capacity exhaustion is429 before mutation. Same auth/store scope,
128-handle bound,10-minute selection/receipt TTL, expiry cleanup and replay
fencing. SQLite schema3 adds only `bulk_ask_refs`; v1 handles remain usable.
A rollback to a backend without the capability cannot promise v2 Undo support;
clients must not send an outstanding v2 token to a capability-absent server.
Partial explicit ask reads continue through the existing observed-id path;
this capability does not broaden v1 `ids+receipt:true`.

`waiting_count` is all pending asks (the group); `waiting_unread_count` is its
unread subset. The sidebar badge is `unread_count + waiting_unread_count`.
Reading an ask clears that badge half but never removes its pending group row.

An
ask id under `dismiss`/`undismiss` is `skipped: live_ask` and the ask log is not
written; under `read`/`unread` only its reel-side mark moves. Other skip
reasons: `unknown`, `already`. `seen` re-checks its evidence per item (see
`docs/ATTENTION.md`, "Inbox items") and adds `anchor_mismatch` and
`stale_evidence`. Undo reuses the original by-id revision tokens, not the
mutation receipt's newer high-water mark; an intervening content update makes
that Undo `stale_revision`, not permission to affect a new revision.

Consumers invalidate on EVERY `notifications` frame, not only a changed
payload `revision`: replacing an ask can keep both SQLite high-water and all
counts unchanged while the frame's envelope sequence advances.

**Refusals** go through the shared classifier (`session/store_failures.py`)
with this surface's own sentences (`wire.errors.notifications.*`, the
`receipts_refusal` precedent): contention answers the retryable `503`
`store_busy`, a full volume `507` `store_out_of_space`, and a store this process
cannot read or open `500` `store_unavailable`.

## Mesh pairing cards (`features.mesh_pairing`)

Pairing two mesh devices from the app's Mesh approvals instead of a terminal. Both
routes sit behind the desktop bearer (`require_desktop`) on their own router
(`server/routes/desktop_mesh_pairings.py`); the logic is
`server/utils/desktop_mesh_pairings.py`.

**`GET /v1/desktop/mesh/pairings`** → `{pairings: [row, …]}`, oldest first, read-only
(it never clears, quarantines or creates anything, and never asks the relay: inviter
rows are read from the relay's own files). One row per open ceremony on THIS device:

```json
{"id": "inviter:<invite_id>", "side": "inviter|joiner",
 "stage": "awaiting_joiner|awaiting_confirmation|waiting_for_other_device",
 "invite_id": "…", "network_id": "…", "network_name": "…",
 "peer_device_id": "…", "peer_name": "…", "role": "drive",
 "code": "481926", "fingerprint": "…",
 "offers": {"state": "listed|empty|absent|skipped_peer_unsupported|…", "items": [{"key","label","kind","share"}]},
 "expires_at": 1763500000.0, "seconds_left": 512, "attempts_left": 3,
 "nonce": "<hex>", "can_answer_here": false, "answer_unavailable": "unsupported_host"}
```

- `offers.state` is one vocabulary on both sides: `listed` (items to show) or `empty`
  (nothing offered); `absent`/`skipped_peer_unsupported` mean one build cannot carry a
  list. `peer_name` is the other device's name, `""` when an older token carried only
  its id; `role` is the invite's role on both sides (`""` from an older joiner record).
- `code` is THIS device's own derivation, shown for the person on the OTHER device to
  type there. It is not a secret (it is in the park JSON already); the boundary is the
  attestation below.
- Inviter stages: `awaiting_joiner` (show the code, nothing to answer — answers are
  refused `pairing_not_ready`), then `awaiting_confirmation` once the joiner's
  transcription arrived and matched. Joiner stages: `awaiting_confirmation`, then
  `waiting_for_other_device` after a local match. The card disappears when the
  ceremony ends (answer, expiry, abandonment).
- `attempts_left`: inviter = the invite's shared 3-attempt budget
  (`invite.attempts`, also spent by wire mismatches and reconnects); joiner = the
  card's own strike count (in-process, no security value).
- `can_answer_here` is true only on a host with the app-attestation listener AND a
  row in an answerable stage. `answer_unavailable`: `""`, `unsupported_host`
  (not macOS), or `no_app_attestation` (macOS, listener failed to bind).
- The window is `min(invite remaining, 600 s)` (`handshake.PAIR_PARK_CEILING_S`),
  fixed ONCE when the ceremony starts: both inviter stages carry the same `expires_at`,
  which also caps the attestation `deadline`. At
  most 4 inviter ceremonies park per relay; a 5th joiner is refused `pairing_busy`,
  which spends nothing.

**`POST /v1/desktop/mesh/pairings/{side}/{invite_id}/answer`**
body `{decision: "admit"|"decline", code, shares, nonce, deadline}` (strict). `shares`
is REQUIRED on an inviter admit — exactly the keys to serve, `[]` serves none; there is
no "absent = the whole offer" — and absent or `[]` on every other answer; anything else
is `400 bad_request` before the attestation is spent.
Order of checks — the order is the security property:

1. the card must be live (`404 no_pending_pairing`); its `nonce` must match
   (`409 pairing_expired`); an inviter card must be `awaiting_confirmation`
   (`409 pairing_not_ready`);
2. `deadline` (integer wall-clock seconds) must be in the future and no later than
   the ceremony's `expires_at`;
3. a matching **app attestation** must be consumed: key `("mesh-pairing",
   "<side>:<invite_id>:<nonce>", respond|decline)`, content `{code: [code], shares:
   sorted, deadline: [str]}`. None → `403 pairing_needs_app`, with NO attempt spent
   and NO decision written. Single use; a non-matching body consumes nothing.
4. inviter: the relay's `net_pair_confirm` with `code` — the RELAY compares against
   its own derivation (caller `matched` is ignored), spends one attempt on a mismatch
   inside the same lock as the stage check, and declines/consumes when the budget is
   spent. Once the ceremony has a decision, or its budget is spent, every later answer
   (card or terminal) is `409 pairing_answered` (outcome-neutral: the first answer
   may have admitted the device) or, once the budget is spent, `409 pairing_expired`,
   and nothing is overwritten. Only a decision stamped with the live ceremony
   answers it; the stage-2 flip clears every other one. An onboarding run's
   pre-approval is a separate one-shot record bound to the invite and the joiner's
   mesh id, consumed at the flip after the wire code compare; a brand-new host (no
   mesh id before its join) gets none and parks a normal card. Joiner: `network.pairing_answers.answer_card` (the CLI's own writer); it
   never blocks on the other device.

200 → `{status: "sent"|"waiting_for_other_device"|"refused", attempts_left}`.
`409 sas_mismatch` carries `attempts_left` and leaves the card open. `503
relay_unavailable` when the inviter relay cannot be asked. Messages are keyed
(`network.pairing`); key on `code`.

**Attestation (macOS only).** `lop serve` binds ONE listener at
`<config>/run/attest/mesh-pairing.sock` (`network.pairing_attest`, #4132's verifier
with a frame validator). The signed app's main process sends `{"op":
"mesh_pairing_attest", side, invite_id, nonce, act, code, shares, deadline}` after its
click-provenance gate, then forwards the POST. This is **desktop-API protection
only**: it means an agent holding only the desktop bearer cannot answer a pairing
through the app. It is not relay-level proof of a human — the same-user terminal
fallback (`lop network confirm`, `lop network join --confirm`) remains and the relay
cannot tell the two apart. Non-macOS hosts never downgrade: every answer is 403.

Feed: the `approvals` frame ORs open pairing cards into `pending` and adds
`pairing_id` (the oldest card's `id`, or `null`); the `open` frame adds
`approvals_pairing_id`.

## Inline charts and tables

When `GET /v1/capabilities` reports `features.inline_ui: 1`, a capable client may
send the exact JSON boolean `inline_ui: true` on `/messages` (including steer)
and query `inline_ui=1` on `/sessions/{id}`, `/history`, and `/events`.
A retry of the same send may change only this presentation declaration without
conflicting; the first receipt still owns its original authoring choice. These
fields negotiate presentation; they do not grant permission to read or send.

Local desktop prompts and steers record the original choice on the journal
entry, separately from the provider's per-request authoring hint. A matching
continuation can therefore present a verified passive widget even after a
worker restart. A new driver replaces that choice. Replay never restores live
provider intent or authorizes interactive controls. For older journals the
server requires original admission evidence, not the current reader's flag
alone. Historic answers often omit their surface: they can continue an
existing driver, never establish one. Newly queued non-desktop or unverified
answers and accepted direct answers from another surface end that continuity.
An ambiguous older peer delivery suspends inheritance; the original v1
same-run marker-and-answer proof remains valid only under its own rules,
never via a newer declaration. Without proof the original text stays literal.

Ordinary text is the same for both readers. A capable viewer may also receive
`inline_ui: {version: 1, messages: {<message id>: <row>}}`. Each row is
`{version: 1, text, widgets: [{offset, payload}]}`: `offset` is a UTF-16 offset
into that exact `text`, not into a delta. SSE carries the envelope in an
ordinary event's `payload.inline_ui`; live seed events are at
`payload.frontend.snapshot.live_events` in snapshot/replace frames. History
carries the same envelope at `result.inline_ui` (or `payload.history.inline_ui`
inside a snapshot). An update can carry a widget with an empty text delta; a
reconnect seed can carry `widgets: []` with authoritative cumulative text
before the first fence closes; an ordinary delta never uses that shape. A
`null` row retracts an earlier placement and restores the current base prose.
Unknown versions, absent overlays, and peers opened through the separate mesh
owner proxy are prose-only. Do not parse or expect widget source fences in any
wire text.

## The machine-wide event feed

`GET /v1/desktop/events` — authenticated SSE, the same bearer/Origin boundary as
every other route on this plane (503 when the backend was not started with a
token, 401 for a missing or wrong bearer, 403 for an unapproved `Origin`).

WHY A SECOND STREAM. Every notification channel before this one was per SESSION:
a `notification` frame rides the SSE stream of a session's bridge, and a bridge
exists only while a route holds one. The app holds exactly one — the session it
is displaying — so a completion in session B while the app showed session A
produced **no composed frame at all**, and on a machine with no TUI running a
finished turn was announced by nobody. This stream is one socket for the whole
process, and it composes for sessions that have no bridge.

**It acquires no bridge and spawns no runtime.** Its two dependencies —
`AttentionStore` and `compose()` over `sessions/<id>/` — are both
bridge-independent, and `tests/unit/server/test_desktop_feed.py` asserts the
absence directly (`DesktopSessions.bridges` stays empty across a feed cycle).
Reusing a bridge's composer instead would make watching a 200-row catalogue
build 200 cold facades and 200 SQLite poll loops, and would take the
`BRIDGE_COUNT` ceiling with it.

### Frames

The envelope's SHAPE is the session stream's (`epoch`, `seq`, `type`, `payload`,
plus `session_id` on the types that concern one session) so the relay needs no
new parser. `session_id` is absent on `open`, `catalogue` and `authoring`: the
feed is not a session, and a fabricated id would make
`observe(sessionId, frame)` look like it had one to attribute a catalogue event
to.

```jsonc
{"epoch":"…","seq":12,"type":"open",
 "payload":{"subscription_id":"…","heartbeat_seconds":15,"lease_seconds":45,
            "watch_ttl_seconds":45,"catalogue_revision":98123,
            "authoring_revision":7,
            "attention":{"session/<id>":{ /* AttentionState */ }},
            "attention_status":{"session/<id>":{"code":"complete","revision":3}},
            "notifications":{"revision":42,"unread_count":3,"waiting_count":1,"waiting_unread_count":0},
            "approvals_pending":false,"approvals_pair_request":null}}
{"epoch":"…","seq":13,"type":"attention","session_id":"<12 hex>","payload":{ /* AttentionState */ }}
{"epoch":"…","seq":14,"type":"notification","session_id":"<12 hex>","payload":{ /* per-session payload */ }}
{"epoch":"…","seq":15,"type":"catalogue","payload":{"revision":98124}}
{"epoch":"…","seq":16,"type":"authoring","payload":{"revision":7}}
{"epoch":"…","seq":17,"type":"session_status","session_id":"<12 hex>",
 "payload":{"code":"approval","label":"Approval needed","revision":3,
            "subagents_running":null,"subagents_queued":null,"jobs_running":null,
            "waiting_on":0,"background_work":false}}
{"epoch":"…","seq":18,"type":"notifications",
 "payload":{"revision":42,"unread_count":3,"waiting_count":1,"waiting_unread_count":0}}
{"epoch":"…","seq":19,"type":"approvals","payload":{"pending":true}}
{"epoch":"…","seq":20,"type":"heartbeat","payload":{"ts":1699999999.5}}
{"epoch":"…","seq":19,"type":"gap","payload":{"reason":"overflow","subscription_id":"…"}}
```

- **Startup attention levels are additive and optional for older backends.**
  `open.attention_status` maps the same `session/<id>` identities as `attention`
  to the already-derived status code and its per-session revision. A missing
  status is unknown: clients must not infer a terminal/acknowledgeable completion
  from an unseen receipt alone. `open.notifications` has the same level shape as
  the `notifications` frame below; `null` means the inbox authority could not be
  read, not a verified zero. `open.approvals_pending` is the existing local
  approval store's expiry-folded requested-state boolean, or `null` when that
  optional authority is unreadable. `open.approvals_pair_request` is the one live
  phone-pairing approval id from the same read (the `approvals` frame's
  `pair_request`), so a window that connects mid-request can raise the pairing
  card without waiting for a change frame; `null` when none is live or the read
  failed. Missing fields likewise mean unsupported or
  unknown, not empty. The open receipt cursor is reserved before snapshot reads,
  so level edges queued during those reads remain newer than the snapshot.
- **`approvals` is a device-local level, not a notification.** Its boolean
  `payload.pending` changes when requested approvals become present/absent,
  including expiry, using the same authority as `GET /v1/desktop/approvals`.
  The poller's baseline prevents replay on a quiet connection; a subscriber's
  open snapshot never consumes another subscriber's next edge. Checks share the
  one-second probe budget (two directory stats, records only on change/expiry),
  and failed reads back off without publishing a fabricated empty level. No peer,
  secret lookup, banner or consent mutation is performed by this projection.
- **`notification.payload` is the per-session payload**, built by the SAME
  function the bridge uses (`notifications.compose.notification_payload`), so
  `dedupe_key` is byte-identical and the app's local claim map collapses the pair
  into one banner. The ONE field the two derive differently is `focus_policy` —
  a ROUTING field, not content:

  | Where the completion is | `focus_policy` |
  |---|---|
  | the session a desktop window is displaying | **no feed frame at all** — rung 1 applied, the card is in band |
  | any other session | `always` |

  Reusing the bridge's `when_unfocused` here was a defect: the app suppresses
  that value whenever ANY window is focused, so in the commonest state of all —
  the user in the app on session A while B finishes — rung 2 had already
  silenced the runtime and the TUI and the frame was then suppressed by the
  app's own focus gate. The completion reached nobody. The window's focus says
  nothing about whether the user wants to hear that a DIFFERENT conversation
  finished, so the feed says `always`.
- **`attention` is live-only**, with the authoritative snapshot in `open`. It
  carries no `supported` key: only a live runtime can answer that, and the
  renderer's merge preserves the value it already holds rather than letting a
  catalogue-shaped frame clear it (otherwise a frame arriving for the session on
  screen disables its read receipt).
- **`session_status` patches ONE row without a refetch.** `payload.code` and
  `payload.label` are the backend's DERIVED status — the exact precedence
  `sessions.list` ships on `row.status`, from one implementation
  (`local_operator.session.catalog.status_of`) that both callers go through, so
  a client must NOT re-derive either from read state or live flags; `payload`
  deliberately carries no inputs to derive them from. `payload.revision` is a
  per-session counter that increments only when a frame is actually published.

  The emission rule is the whole of it: a frame is published iff the session is a
  user session AND its `(code, label)` pair differs from the last pair this
  process published for it. A runtime rewrites its discovery record every 15 s
  (heartbeat) and on every state edge, and only the edges move the pair — a
  heartbeat, a title change or any other no-op republish publishes NOTHING.
  `revision` is monotone per session within an `epoch`, and `epoch` changes when
  the backend restarts, which is the guard's reset term.

  **Background work rides the same frame.** The payload also carries the row's
  `subagents_running`, `subagents_queued`, `jobs_running` (each `null` = not
  reported, never zero), `waiting_on` (parked `wait` calls) and the derived
  `background_work` boolean — the same five fields `sessions.list` ships on every
  local AND remote row. `background_work` is true while any of those counts is
  positive, independent of `code`: `complete`, `attached` and a draining `idle`
  all outrank `delegating`, so a client filing its Running section must use
  `code ∈ Running codes OR background_work`. The dedupe key therefore includes
  the four counts, so a child finishing publishes a frame even when the pair is
  unchanged, and the final 1 → 0 arrives as ONE frame whose counts, flag and code
  change together. A frame from an older backend omits the keys; treat absence
  as "no claim" and keep the code-only rule. Remote rows have no feed frame:
  their fields arrive on the list read.

  It **is not a notification**: main's fan-out routes only `notification` frames
  to the banner path, and a `session_status` frame with `code: "approval"` paints
  a row and raises nothing (gate BANNERS remain out of scope for this feed).
  Like `attention` and `notification` it is live-only — a status that predates the
  connection is not announced; the `open` snapshot's list read is what the client
  sees it on.

  **ORDERING: the mark precedes the code.** For a completed turn the `attention`
  frame carrying the unseen mark is published in the SAME tick and BEFORE this
  frame, so a row never paints the label while its ring is still resting —
  `_emit_delta` publishes the tick's attention frames first and only then hands
  the same read to `_publish_status_changes`, which derives the pair from it. The
  order is structural rather than incidental, and
  `test_the_completion_mark_reaches_the_wire_before_the_status_that_names_it`
  asserts it on the wire. This matters because `complete`/`Unseen completion`
  cannot exist as a pair until the mark does: the pair is derived from the
  attention state, so a client that paints the code without the mark shows a
  resting ring labelled as unread for however long the gap lasts.

  **The guard for the other writer.** `GET /v1/desktop/sessions` rows carry
  `status_epoch` and `status_revision` when this backend's feed has published for
  that session, and NEITHER key when it has not (no feed has ever been opened on
  this backend, a session the feed has never published for, or an older backend).
  A client that already applied a frame for a row must keep the frame's `status`
  when the list's `status_epoch` equals the frame's `epoch` AND the list's
  `status_revision` is LOWER — the in-app marker effect triggers exactly the list
  refetch this frame speeds up, so without the guard that response clobbers the
  fresher frame. Differing epochs, or no stamp at all, means take the list's row.
- **A headline revision is not a workspace-rest receipt.** Only a desktop
  client that tracks unpinned workspace tabs requests that separate evidence.
  It batches their IDs as repeated `workspace_rest_id` on the existing
  `GET /v1/desktop/sessions` request (the same maximum as its 500-row page).
  This does not change the requested scope, cursor, or which rows are
  returned. Only requested local rows on the page itself can carry:

  ```json
  {"workspace_rest":{"version":1,"epoch":"<feed epoch>","revision":"<opaque equality token>"}}
  ```

  Version 1 is positive-only and cold-only: a settled, read completion;
  no runtime owner or recovery in progress; no unsettled or unverifiable ask
  journal. Unknown, remote or mesh-stamped rows, pins, archives and rows that
  would require reading beyond the batch budget have no receipt. Normal
  catalogue requests and the SSE stream do not run the probe, and no legacy
  status/count value is changed.

  Arm a tab's timer only from this opt-in response in the current connected
  feed epoch. Treat an omission, unknown version, different revision, feed
  gap/disconnect or epoch change as a reset. In-flight responses belong to the
  connection and candidate set that requested them; discard obsolete replies
  instead of merging these receipts into the normal rows. At expiry, coalesce
  eligible IDs into one fresh catalogue request and compare the same epoch and
  revision immediately before dropping a tab. Recheck local selection, pins,
  drafts and queued input. A revision is an observation fence, not a lock:
  even work that began and finished between samples can change it, and the
  server neither closes a tab nor modifies a conversation.
- **Neither `notification` nor `attention` is replayed.** The connection's first
  read is a BASELINE: it records the store's current revision and announces
  nothing that predates the connection. A reconnect therefore does not flood,
  and a completion missed while the app was away is recovered by the durable
  unseen mark in the `open` snapshot — never by a late banner.
- **The snapshot excludes the catalogue's rows.** Those carry a preview read per
  row; the client already has them, and putting that scan on the feed would move
  the sidebar's cost rather than remove it.
- **A `wedged` label carries a LIVE AGE, and the age is not an edge.**
  `CatalogEntry.status`'s wedged arm embeds `format_duration(heartbeat_age_s)`, so
  a wedged row's pair changes with the clock alone — about once a second for the
  45-59 s window after the beat crosses `HEARTBEAT_TIMEOUT_S`, then once a minute,
  per wedged session, with no write and no event behind it. The channel therefore
  dedupes on `catalog.status_dedupe_key` (the same derivation with its clock term
  removed, which is a no-op for every other arm) and still PUBLISHES the pair, age
  and all. The consequence a client can see: a wedged row keeps the sentence it
  was published with, and its age stops advancing until the row's next real edge
  or the 30 s safety poll refreshes it.
- **`catalogue`** is a cheap invalidation over the sessions directory — its
  `(inode, mtime_ns)` plus the directory-name set, on a 1 s cadence — so the
  sidebar stops polling `sessions.list` on a 5 s clock. The 30 s safety poll and
  a refetch on window focus remain as drift insurance. An in-place transcript
  append does not move the token — deliberately, since noticing that would mean
  walking the store on every tick, which is the cost the poll was retired for.

  **`revision` is a MONOTONE COUNTER, not that token.** Two causes invalidate the
  rows, and both bump it: the row SET moving (a session created or removed) and a
  row's derived ORDER KEY changing (`local_operator.session.catalog.order_key_of`,
  the key `rank_entries` sorts by) — i.e. WHERE the sidebar files the row, which
  is both the section it is in and the slot it holds inside one. A background
  session that finishes is the second case twice over: it leaves "Previous chats"
  for "Active chats", and a session that is already Active and finishes reorders
  4 -> 1 without leaving its section at all. The client's refetch effect re-runs on
  a dependency VALUE, so the revision it is given must be one it has never seen: a
  token that can repeat, or a number that only expresses one of the two causes,
  would leave a row in the wrong slot until the 30 s poll — measured at
  7.5-8.9 s on the paired UI PR before this, and with "Previous chats" collapsed
  by default the row was not visible at all for that time. The `open` snapshot's
  `catalogue_revision` is that same counter, so a connecting client's view is
  expressed in the currency the frames use.

  **At most ONE invalidation per tick.** A burst of simultaneous transitions — a
  fleet starting, a batch finishing — costs one refetch, not N: the causes
  collapse into a single bump per tick and anything arriving later in the same
  tick is carried by the next one (~100 ms).
- **`authoring`** is the same shape for the two AUTHORING registries —
  `agents/<id>/agent.yml` (the profiles and roles the `agent` tool writes) and
  `teams/<id>/team.yml` — on the same 1 s cadence, with the same monotone
  `revision` that `open` reports as `authoring_revision`. It exists because
  nothing in this feed used to mention either: a session could create a team or a
  profile and the sidebar's Teams/Agents lists kept showing the state they were
  mounted with until a refresh or a tab switch re-mounted them. As with
  `catalogue`, the frame says only "your lists are stale" — the client's existing
  fetch is the answer — and at most one frame is published per tick, so four
  profiles authored by one plan cost one refetch.

  **Its trigger is the CONTENT of the rows, projected onto the lines a user
  AUTHORED.** The token is the row name set of each registry plus a `crc32` of
  each row's authored lines; the per-turn keys an ordinary turn rewrites in place
  (`last_message`, `last_message_datetime`, `current_working_directory`) are
  dropped before the digest. That projection is load-bearing rather than tidy:
  `update_agent_state` dumps the whole row to `agent.yml` on every turn, so a
  digest of the raw bytes would publish on every turn of every chat and refetch
  the sidebar's two lists once a turn — the exact defect this channel removes.
  Pinned both ways in `tests/unit/server/test_desktop_feed.py`: a turn that
  rewrites `agent.yml`, and a `save_agent_state` that rewrites `system_prompt.md`
  with identical bytes, must publish NOTHING; an edit to what a row SAYS must
  publish exactly one frame. A profile's `system_prompt.md` — where the `agent`
  tool keeps its instructions — is deliberately not a term, since it is not what
  either list renders.

  **A same-size in-place edit whose `mtime_ns` does not move is missed** — the
  per-row term is guarded by a stat, exactly like the catalogue token, and the
  refetch on window focus and on mount is the backstop for both. What a row's
  file being READ costs is bounded the same way: a probe re-reads a row only when
  that row's stat moved.
- `notifications` (`features.notifications`) is the inbox's INVALIDATION frame:
  `{revision, unread_count, waiting_count}`, where `revision` is the store's
  `high_water`. No `session_id` (the inbox is machine-wide) and never item
  bodies — a client refetches `GET /v1/desktop/notifications` when `revision`
  moved past what it painted, and draws the badge from the counts. Two
  doorbells feed it: `notifications.db` and its sidecars on every tick (an item
  write lands within one tick), and the asks index directory on the 1 s probe
  (the badge also counts open asks). Published only when the triple changed, at
  most once per tick; the connection's first read is a baseline, so a
  reconnect replays nothing.
- One live subscriber backlog bound (256 frames / 8 MiB), 32 subscribers;
  overflow emits `gap` and closes. A single frame over 8 MiB resyncs in band
  instead (`gap` + fresh `snapshot`, connection kept).

### The polling cadence

One task per process, started with the first subscriber and stopped with the
last. Each tick is EIGHT `os.stat` calls — `attention.db` with its two journal
sidecars, `notifications.db` with the same two (the inbox doorbell), plus `run/mobile`, the discovery-record directory, which is where the
status channel's edges come from — the doorbell `config_watch` already uses for
`config.yml` — plus `config.yml` ITSELF, the settings doorbell: its movement
publishes a `config` frame naming the changed keys and the freshly resolved
`language` (the same value `GET /v1/capabilities` carries), so a language write
reaches the app live whichever process performed it — with a SQLite read only when the store actually moved, and a
record read only for a record whose own file moved. That is what takes background
detection from the 1 s poll's floor to a p50 of roughly one tick. A quiet tick
makes no SQL and no record read at all. The revision gate stays the
AUTHORITY and the delta read is only an optimisation: a heal moves neither
`MAX(sequence)` nor `SUM(acknowledged)`, only the `mutations` counter, so a tick
that trusted the delta alone would miss it.

The status channel adds reads on two conditions, neither of them per-tick. A
record write (a gate armed or answered, a turn started or finished, a 15 s
heartbeat) moves the record directory, and that tick re-stats the records it
already knows about and re-reads the ones that moved. And one 1 s probe covers
the transitions NO file write announces: `live -> wedged` is an age crossing, and
`scheduled`/`dormant` live in the wake index, outside `run/mobile`. The probe is
`registry.scan(..., reap=False)` — the same read `sessions.list` makes, minus the
sweep, because a reaper running once a second on the feed's own poller would move
another runtime's evidence aside behind its back. Its cost is O(live records) and
never O(store): the sessions directory is not walked by this path.

Two cost properties of that probe are worth stating, because both were measured
as defects first. It **forks at most once**, whatever the record population: the
zombie probe is per pid but `ps` answers for a pid LIST, and the derived policy
asks it for the whole quiet set in one call, so a population of quiet-but-alive
records costs one fork a probe rather than one fork per record per second (88
forks on every probe, a 1.7 s probe and a 0.5 Hz doorbell, before). A zombie
population costs one fork too: the batch's verdict travels as the ANSWER into the
classification rather than as a policy flag that would re-probe each corpse (200
zombie records cost 201 forks a probe and a 0.5 Hz doorbell while it did not),
and a batch that answers nothing falls back to the per-record probe — cost over
wrongness, since one failed `ps` covers the whole set. And it **creates
nothing**: `registry.scan` opens with `run_dir()`, which mkdirs and chmods, so
both the probe and the connection baseline decline to scan while `run/mobile` is
absent. Scope that claim precisely: **the FEED** creates nothing. A LIST read
does — `load_catalog` → `decorate_rows` → `registry.scan` → `run_dir()` — so the
app's first `GET /v1/desktop/sessions` creates `run/mobile` 0700 on a machine that
has never run a session. That is pre-existing at the base commit and unchanged
here, and it is why an absent run directory is not a statement that no runtime has
ever published.

### The cost of the authoring probe, stated rather than discovered

The `authoring` token is the one term on this feed whose cost is **O(profiles +
teams)**, and saying so here is deliberate: a reader who finds an O(n) probe
unstated will read it as a regression of the four-stat tick and "fix" it by
deleting the per-row term — re-opening the defect the channel closes.

The shape of the cost is one `readdir` per registry plus **one `os.stat` per
row**; a row's metadata file is READ only when that row's stat moved, so an idle
probe reads nothing at all (measured on this fleet: a warm probe over 34 profiles
is 36 `stat`/`scandir` calls and ZERO file reads, 0.31 ms; the same probe with
its stat memory cold is 1.16 ms). It runs on the catalogue probe's 1 s clock, not
on the 100 ms tick — a quiet tick still pays exactly the eight stats the doorbell
is budgeted for — and it is off the event loop (`asyncio.to_thread`), like every
other probe here. The projection is a line filter rather than a YAML parse for
the same reason: `yaml.safe_load` + re-dump of those 34 rows measures 56.95 ms,
which is not affordable once a second beside the doorbell.

### The burst ceiling

At most `desktop_feed.BURST_LIMIT` (3) individual banners per tick. The
remainder is not dropped: it is announced as ONE digest frame carrying

- `burst_count` — the whole remainder, an absolute number rather than one
  relative to the ceiling;
- `session_ids` — the members, so the click can land on the catalogue rather
  than on an arbitrary member of the set;
- `completion_token: null` — no single completion owns the frame, so a client's
  own claim step skips the digest itself;
- `member_tokens` — `[{session_id, completion_token}, ...]`, the field the
  members are arbitrated through and the marker that identifies a digest frame
  to a client. A member is claimed one level down, through the same
  `POST /v1/desktop/sessions/{session_id}/notified` a single banner uses,
  immediately before the digest is delivered — never when the frame is merely
  queued, because a client may suppress the banner by its own focus rule and a
  claim taken then would burn a completion nothing announced. A member another
  surface claimed first is simply not this digest's to announce, and the count
  stays the backend's statement of what happened.

A DIGEST IS EMITTED FOR ANY NON-EMPTY OVERFLOW, INCLUDING A SINGLE MEMBER: four
completions in one tick are three individual banners plus a digest with
`burst_count: 1` and one `member_tokens` entry. So "is this a digest?" is a
question about `member_tokens` (or `session_ids`) being PRESENT, not about a
count greater than one — a client that keys on the count reads the smallest
digest as a private banner, finds no `completion_token` to claim, and takes no
claim at all, leaving that member open for a second surface to banner a second
time. The boundary is the smallest overflow, not the largest.

The TUI's own per-tick cap is the same number, asserted equal by a test rather
than left to convention.

## Desktop delivery presence

`POST /v1/desktop/presence` — the machine-wide answer to *"can a desktop app on
this host attempt a banner, right now?"*

```jsonc
// request
{"subscription_id":"<from the open frame>","can_notify":true,
 "can_notify_kinds":["complete","error"],"session_id":"<12 hex or omitted>",
 "window":{"exists":true,"focused":true,"visible":true,"minimized":false}}
// response
{"result":{"lease_seconds":45}}
```

A ROUTE RATHER THAN A FILE THE APP WRITES. The app may be paired to a backend on
another host, so it cannot write to that host's filesystem; the SERVER aggregates
what its live feed subscriptions report and materialises it as ONE RECORD PER
SERVE PROCESS at `<config_dir>/run/desktop/delivery/<instance_id>.json` (0700
directory, 0600 staged write), which every sibling process reads and unions.
Local and remote apps then behave identically — which is the whole reason this is
server-side.

ONE FILE PER PUBLISHER, because presence is a per-PROCESS assertion (one serve
process owns one set of live feed subscriptions) and a single machine-wide file
got that wrong in both directions: while every publisher wrote
`run/desktop/delivery.json`, the last WRITER decided the whole machine's answer —
a second server advertising `can_notify:false` revoked a live one's lease on
every beat — and the first process to EXIT deleted the file out from under the
other. The single file is still READ when it is present, because a sibling
started before this change writes it and a reader that stopped looking would go
blind to that sibling for the life of its process; **nothing writes it any
more**, and the records directory is the contract.

- Reachability (`can_notify`) and `can_notify_kinds` are UNIONED across records:
a banner either live backend can raise does reach this machine, and intersecting
them would let the weaker sibling veto the stronger one.
- The window state is TAKEN, not unioned — "which conversation is on screen" has
exactly one answer, and it comes from the freshest record that has a window (a
windowless sibling never blanks a window that is genuinely on screen).
- A record is believed only while its `pid` is alive and its `heartbeat_at` is
inside `PRESENCE_TTL_S`. A reader reaps a stale record in its ANSWER and does not
unlink it — the file belongs to a process that may be starting up again — so a
PUBLISHER sweeps the siblings it can PROVE dead (a dead pid, or silence past
`DEAD_RECORD_AGE_S`, twice the TTL) during its own write, re-identifying each entry
first so it cannot unlink a record a live sibling replaced in that window.
Without the sweep every process that died without running its exit path left a
file behind for good, and readers paid a read for it on the announce path and on
every banner decision.

- **The lease is held against the SSE subscription.** An unknown
  `subscription_id` is a 404, and a dropped socket REVOKES its claim. A presence
  withdrawn only on a missed heartbeat would leave a 45 s window in which every
  runtime on the machine stays silent for a banner nobody can raise.
- **`PRESENCE_TTL_S` (45 s) and `PRESENCE_BEAT_S` (15 s)**, matching `WATCH_TTL`,
  `DESKTOP_WATCH_LEASE_S` and `VIEWER_HEARTBEAT_TIMEOUT_S`. Three missed beats
  expire a claim, and a dead pid is reaped on read — the same two reaping rules
  as `scan_viewers`.
- **`can_notify` means "can ATTEMPT delivery"**, nothing stronger.
  `Notification.isSupported()` knows nothing about macOS Focus/DND, Windows
  Focus Assist, or a permission the user denied. A suppression costs a banner,
  never the durable `unseen` mark — a claim never advances the read watermark
  (`docs/ATTENTION.md`).
- **`can_notify_kinds` narrows the claim.** The feed carries completions only
  (`complete`/`error`), so a machine-wide presence must NOT suppress a parked
  `ask`/`approval`: nothing machine-wide would carry it, and the gate would go
  silently unannounced. Gates keep the per-session lease and the per-session
  toast they have today. Carrying gates on the feed is a follow-up.
- **`window` is the app's REAL window state**, reported by Electron main. The
  renderer's `document.visibilityState`/`hasFocus()` cannot answer it (a window
  behind another app reports `visible`; a throttled window reports `hidden`),
  and the desktop backend reads this field as "somebody is looking at this
  window" for the visibility rung.
- **`window.exists:false` discards `session_id`.** Closing the last window on
  macOS leaves the app alive in the dock, and its record may still name the
  conversation it was showing; treating that as "on screen" would suppress the
  banner for the one conversation the user cannot see.

### The producer contract: which fields buy which rung

THIS IS A CROSS-REPO CONTRACT AND NEITHER SIDE'S OWN TEST SUITE CAN SEE IT BREAK.
The backend derives rung 1 and rung 2 from the beat, so a producer that sends
only `{subscription_id, can_notify}` gets no rung at all — not an error, not a
fallback, just a quiet machine. The app's first implementation did exactly that,
and the observable result was the one defect this whole feature exists to fix:
rung 2 never engaged, the RUNTIME's rung 4 fired early and claimed the delivery,
and the feed then composed nothing for it — so a completion in the conversation
the user was LOOKING AT raised a banner.

| Field | What it buys | If omitted or false |
|---|---|---|
| `subscription_id` | binds the lease to a live feed socket | 404; nothing is published at all |
| `can_notify` | the app can ATTEMPT a banner (rung 2's eligibility) | rung 2 ineligible, rung 4 speaks |
| `can_notify_kinds` containing the kind | rung 2 eligible **for that kind** | **claims NOTHING** — a missing or empty list is not "all kinds". The feed carries `complete`/`error`, so the app must send `["complete","error"]`; a kind it does not send stays with the runtime, which is what keeps a parked gate's per-session toast alive |
| `window.exists:true` | there is a window that could be displaying something | `session_id` is discarded, and no session reads as attended |
| `window.focused` AND `visible` AND NOT `minimized` | rung 1's desktop arm: somebody is actually looking at this window | the session is not "watching", so a completion for it still banners (correct for an occluded window) |
| `session_id` | WHICH session that window displays | the desktop contributes no visibility for any session |

The beat must be renewed (`FEED_PRESENCE_BEAT_S`, 15 s) and the socket kept
open: the lease is revoked on disconnect, so a beat that stops is a machine
that believes nobody can deliver.

## The notification eligibility ladder

First match wins. It is a decision, not a race; the loser is never eligible
rather than "suppressed", and `claim_delivery` remains the tie-break AMONG the
eligible.

1. **A surface is WATCHING the session** — a TUI attached to it, a phone, or a
   desktop window genuinely displaying it. The card is in band; no OS banner.
   The predicate is the VISIBILITY one (`RuntimeServer.watching_surfaces()` →
   `_visible_attach_surfaces()`), NEVER `notification_surfaces()`. The latter
   answers "could a banner reach this person somewhere", which is a different
   question, and using it to suppress meant "this machine can banner" read as "a
   human is reading X": with the panel on X and the window behind another app,
   every OS surface went quiet while nobody was looking.

   This rung reads ATTENTION ("a person is looking right now") and must keep
   reading it. The runtime also publishes `RuntimeServer.attached_surfaces()` —
   "an interface could PRESENT a question", with no focus in it and the desktop
   clause reduced to the LEASE ("a pane holds this conversation"), which is what
   keeps that answer from moving when a window is raised — and that is a
   different question serving
   different consumers: the model's `<interactivity>` block and the gate's park
   decision, never suppression. Routing on it here would silence the banner for
   a conversation nobody is looking at, which is what this rung exists to catch
   (see `docs/design/attached-interface-signal.md`).

   A record whose `session_id` is EMPTY is absence of evidence, not evidence
   against the session: the publisher blanks the field whenever it cannot vouch
   for which conversation the window shows, so `_desktop_visible` falls through
   to the connection's own per-session flag rather than denying.
2. **A notify-capable desktop app** on this host claims the completion kind —
   the feed above composes it, so the runtime and the TUI stay silent.
3. **A TUI is running anywhere on this machine** — its 1 s background announcer
   raises it. Its viewer record is the signal, so a crashed TUI does not keep
   every runtime silent forever.
4. **Nothing** — the SESSION RUNTIME raises it, through
   `tui.notify.detached_notify` and the shared composed vocabulary, claiming
   through `claim_delivery(..., backend="runtime")` and handing the claim back
   if the spawn reported nothing went out. Its banner carries `session_id`, so
   the click lands in the app via the ladder below.

Rung 4 is a GATE rather than a race, because the runtime learns about a
completion earlier than every other surface (at turn settle, against the feed's
100 ms poll and the TUI's 1 s tick): announcing unconditionally would win every
completion and make both richer paths dead.

### The click ladder

`lop resume-click <id>`, first rung that works. THE ORDER IS THE OPERATOR'S
STATED REQUIREMENT rather than a preference between measurable options: the
requested destination is the DESKTOP UI, and the terminal is the fallback.

1. **A running desktop viewer** — switch it and raise its window. A record
   reporting `has_window:false` is a rung-1 candidate TOO: the app is alive with
   its last window closed, and its `resume_session` recreates the window and then
   navigates, which is exactly the "app is alive, its window is closed" click.
   Within the chosen surface, a viewer already displaying the target is preferred
   (a no-op switch), then the most recently focused, then the lowest pid.
2. **The desktop app is installed but not running** — launch it with the session
   id. Discovery order: the `desktop.launch_command` setting when set (argv with
   `{session}` substituted), else `local-operator-ui` on `PATH`, else
   `open -b com.local-operator --args --open-session <id>` on macOS. Each
   candidate is tried and abandoned only on a NON-ZERO EXIT, and a launcher
   still alive after the probe counts as success: a missing bundle exits 1 after
   starting fine, so "a child started" is not evidence that anything ran.
   `pnpm dev` and a repository checkout are deliberately undiscoverable and fall
   through.
3. **A running TUI viewer** — switched in place.
4. **Nothing suitable is running** — open a terminal. It reports a LANDING, not
   a spawn: the backend the registry detected is tried, then on macOS the
   AppleScript Terminal backend, which LAUNCHES Terminal.app and needs no
   terminal around this process — detection is the wrong question on a rung
   that only ever runs where none is discoverable — and nothing else. THAT
   macOS CANDIDATE IS WITHHELD OVER SSH, where there is no window server for its
   `tell application` to reach: osascript would accept the script and the spawn
   would report a landing that never happened, so an ssh session reports failure
   instead. A rung that opened no window returns False.

   The failure is then REPORTED TWICE, because the two reports have different
   readers. `lop resume-click` prints the `lop --resume <id>` receipt to stderr
   — what a hand-run gets, and what makes the path debuggable from a terminal —
   and the ladder posts the same sentence through `tui.notify.detached_notify`
   as well. A real click has no terminal to print into: the notifier is spawned
   with all three streams on `/dev/null` and its `NSTask` inherits them, so an
   ssh session, a non-darwin host and a hand-edited `desktop.launch_command`
   typo were otherwise clicks that did nothing and said nothing.

Rung 3 is asked for "whatever is left" rather than for a named surface, which is
what keeps the fallback identical for viewer types this build does not have; the
desktop's own preference lives in rung 1, and the surface filter is what narrows
this rung when the launch is refused.

THE DESKTOP IS A RUNG, NOT A TIE-BREAK, AND IT IS THE FIRST ONE. As a tie-break
it only ever decided between two viewers the user had never focused, so a TUI
focused once — ever — outranked it for good, and a terminal that happened to be
open swallowed every click before discovery ran: the user asked for the app and
got their terminal, decided by nothing but incidental focus history. Focus
history is not a policy for a destination the user named.

`LOCAL_OPERATOR_NO_DESKTOP_LAUNCH=1` TAKES THE APP OUT OF THE LADDER, not only
out of the launch: rungs 1 and 2 are skipped AND rung 3 is narrowed to non-desktop
viewers, so a running app cannot become the destination of a click whose launch
the user forbade. With nothing else running, the click falls through to the
terminal — the same place it lands when the launch is allowed and the app is
absent.

### Making the click survive until it is made

A banner is often clicked long after it was posted. The case that shaped this
section is the daily check-in from Aida, the built-in assistant session
(`local_operator/aida/`): it is posted at 08:30 by a runtime that exits
immediately afterwards, and the person clicks it from the notification list
whenever they next sit down. For the click to land, each platform has to keep
something alive or ready until then.

- **macOS.** A click is delivered to the helper process that posted the banner,
  so that process has to still be running. It waits for the number of seconds
  given as its fifth argument after the program name (`argv[5]`), clamped to
  1 s – 24 h and defaulting to 30 s. Aida's banner passes 24 h
  (`notify.DURABLE_CLICK_WINDOW_S`); every other banner keeps 30 s. A 24 h wait
  is a ceiling, not a promise: a logout, reboot or crash ends the helper sooner,
  and a click after that does nothing (relaunching the program takes its
  no-arguments usage branch and exits). That is also what happens at the end of
  the window — the banner stays in the notification list and is inert, which is
  deliberate: removing it would make an unanswered check-in disappear from the
  one place the user can still find it. The click command is stored on the
  notification itself, so when several helpers of the same app are alive the
  click runs the command of the banner that was clicked. The sender app is
  pre-warmed when a TUI or the desktop daemon starts
  (`resume_click.prepare_for_clicks`) and built synchronously for a durable
  banner, because the fallback used on a cold machine (`osascript`) cannot be
  clicked at all. `BUILD_STAMP` is `"3"` so installs whose helper ignores the
  wait argument rebuild. **Not verified on a real Notification Centre:** the
  one real-banner click probe was skipped by the operator, so late-click
  delivery is read from the code and not measured.
- **Linux.** Whether `notify-send` understands `--action` is probed once and
  kept in `<config>/notifier/notify-send-actions.json`, per binary (path, mtime
  and size), so the first banner of a fresh runtime is already clickable. Only
  an answer the probe actually returned is kept; a timeout or error is retried
  by the next process. A banner that asks for a durable click probes
  synchronously when nothing is known. The waiter is still
  `notify-send --expire-time=5000 --action`: a click after the notification
  daemon has dropped the popup is not delivered by every desktop. **Not
  verified:** no Linux host or notification daemon was available.
- **Windows.** A runtime banner does not exist there (`detached_notify` has no
  Windows branch and `notify-send` is absent), so rungs 1–4 are never reached
  from one. What a Windows user gets is the desktop app's own toast, only while
  the app is running, and its click is handled inside the app. Raising a banner
  from the runtime with a click that opens the conversation needs a registered
  toast activator and a Windows host to test it on; neither exists here, so none
  is claimed. This is a recorded limitation (see also `docs/XPLATFORM.md`).
- **Rung 4's terminal.** A click's process sits in no terminal, so detection
  finds none. The rung therefore tries the terminal the user last ran the TUI
  in (`<config>/notifier/last-terminal.json`) before the macOS Terminal.app last
  resort. The memory is refreshed on each TUI start, cleared when a TUI starts
  somewhere that cannot be identified (or in cmux, which is never recorded
  because it opens unfocused), and ignored after 30 days. A remembered terminal
  that is no longer installed falls through to Terminal.app.

## Voice mode (`voice: 2`)

Hands-free talk with ONE conversation at a time. Every route is under the desktop
bearer token, and every refusal is the i18n envelope `{code, params, text}`: a
client classifies by `detail.code` and shows `detail.text`. The server never
answers a gate by voice (the operator approves on screen), and never speaks text a
client supplied: it re-resolves every source itself.

| Route | Body | 200 | Refusals (`detail.code`) |
|---|---|---|---|
| `GET /v1/desktop/voice` | | `{active: {session_id, enabled_at} \| null, settings: {max_spoken_chars}, provider, providers: {radient, elevenlabs: {ready, reason}}, byok, voice_lock_live_supported}` | |
| `POST /v1/desktop/voice` | `{op: "enable" \| "disable", session_id}` | `{active, replaced}`; a `disable` for a session that does not hold the slot changes nothing | 404 `unknown_session`; 409 `voice_store_busy` |
| `POST /v1/desktop/voice/utterance` | form: `session_id`, `request_id` (dashed UUID), EXACTLY ONE of `file` (a recording) or `text`; `text_origin?` (`qwen_s2s`, text door only) | `{text, path, admission}`; the words are admitted as a `dictated` prompt, or a steer while the turn is streaming | 402 `stt_unavailable` (an out-of-credit provider); 409 `voice_not_enabled`, `voice_provider_unset`, `approval_pending`, `session_syncing`, `stt_unavailable`; 413 `voice_upload_too_large`; 422 `invalid_voice_request`, `empty_transcript`; 429 `voice_rate_limited`; 502 `stt_unavailable` (every rung failed) |
| `WS /v1/desktop/voice/live?session_id=` | handshake `Authorization: Bearer <desktop token>`; then Hop 1 client frames: binary `[uint64 LE offset][PCM16]`, `audio.silence_gap`, `session.flush`, `ping` | `session.ready`, `status` (no words), `transcript.admitted` \| `transcript.refused`, `session.reconnecting`, `pong`, then `session.closed {reason, close_code, fallback}` | handshake refused (HTTP 403); close 4400, 4401, 4402, 4403, 4404, 4408, 4409, 4429, 4503 fail closed; 4501 is the ONLY Stage A fallback. Voice Lock Stage B; offered when `GET /v1/desktop/voice` answers `voice_lock_live_supported: true`. Full contract: `server/routes/desktop_voice.py` module docstring |
| `POST /v1/desktop/voice/text` | `{session_id, source}` where `source` is `{kind: "message", message_id}` or `{kind: "gate", request_id}` | `{text, spoken_chars, truncated, segments, full_text, spoken_source}` | 404 `unknown_source`; 409 `voice_not_enabled` |
| `POST /v1/desktop/voice/speech` | `{session_id, source, segment}`; `source` adds `{kind: "phrase", key}` (one fixed phrase, `segment` 0) | `audio/mpeg` or `audio/wav`; headers `X-Voice-Path`, `X-Voice-Spoken-Chars`, and `X-Voice-Cache: hit` for a cached phrase | 404 `unknown_source`, `unknown_segment`; 409 `voice_not_enabled`, `voice_provider_unset`, `voice_unavailable`; 402 `voice_credit_low`; 429 `voice_rate_limited`; 502 `voice_provider_rejected`, `voice_upstream_failed`; 503 `voice_temporarily_unavailable` |

- **The provider is the user's choice.** `speech.provider` is `radient` or
  `elevenlabs`; with none chosen every route that would hear or speak refuses
  `voice_provider_unset` before any credential is read, and the chosen provider is
  the only one tried: it never falls through to another.
- **A rejected provider key is 502, never 401.** `401` from a desktop route means
  the APP token was refused; a client must not read it as "sign in again".
  `voice_provider_rejected` is the provider refusing its own key.
- **`voice_rate_limited`** carries `{scope: "day" \| "minute" \| null,
  retry_after_s, remaining_requests, rung}` and a `Retry-After` header when a
  number is known. `scope` is `null` when the provider named no window, and the
  `text` then quotes the provider. Both numbers are finite and non-negative, or
  `null`.
- **`approval_pending`** is refused while the conversation has a pending approval
  or a blocking question, because a steer would cancel that card. When the app
  cannot yet tell whether one is waiting the answer is `session_syncing`: nothing
  was sent, retry in a moment.
- **Retries replay.** The utterance shares `/messages`'s receipt journal under
  `session_id:request_id`, and the steer-or-prompt choice is not part of what it
  compares, so a retry of the same `request_id` replays its outcome
  (`admission.replayed: true`) whatever the turn is doing now. The same id with
  different words is 409 "Request ID was already used with different input".
- **`segments`** are what `/voice/speech` addresses: each is one paid synthesis,
  capped at `settings.max_spoken_chars` for the whole-reply fallback (the cap
  includes the closing sentence when a reply is cut, `truncated: true`). A
  `Spoken:` summary is read whole: it is capped only at `MAX_MAX_SPOKEN_CHARS`
  (4000), the setting's upper bound. Code blocks and links are never spoken.
- **`full_text`** is the reply cleaned for DISPLAY, never capped, for a screen that
  shows the whole reply (the desktop History panel) while the audio stays capped.
  It is NOT the flat spoken string: the line structure is kept (single newlines
  stay, three or more become one blank line); a bullet keeps its marker as written
  (`-`, `*`, `+`, `1.`, `2)`); a table row is one line with its cells joined by
  ` · ` (empty cells are dropped, the `|---|` rule row vanishes, and so does a
  `---` rule line); an escaped `\|` stays a literal pipe in its cell; and a web
  address stays as written. As in `text`, a fenced code block (backticks, or `~~~`
  opening its own line) is the spoken placeholder, links keep their text, and
  emphasis, inline-code, heading and quote markers are removed. Identifiers survive:
  the text inside backticks is left exactly as written, and an `_` or `*` inside a
  word (`my_var_name`, `a*b*c`, `__init__`) is not emphasis. A line over 2,000
  characters is not emphasis-unwrapped. `full_text` never includes the spoken
  closing sentence, and it generally differs from `text` even when `truncated` is
  false (newlines, URLs). It is non-empty for any reply that has something to
  speak: a reply with nothing to speak is 404 `unknown_source`, as before.
  Additive and optional for a client: an older server omits it, so fall back to
  `text`. `text`, `spoken_chars`, `truncated`, `segments` and `/voice/speech` are
  unchanged, and the `voice` capability stays `2`.
- **`spoken_source`** is `"summary"` when `text` is the agent's own `Spoken:`
  paragraph and `"reply"` when it is the whole reply (today's behaviour, and the
  fallback). While the voice slot is held, the request for a dictated prompt carries
  a model-facing note (sent to the model, never stored in the row) asking the agent
  to end with a short paragraph opening with the label `Spoken:`; the server selects the LAST such paragraph of a MESSAGE source (case
  and `**bold**` tolerant, paragraph start only, never inside a code fence), with
  the label removed, then cleans it and reads it whole (ceiling
  `MAX_MAX_SPOKEN_CHARS`, 4000; the reply fallback keeps `max_spoken_chars`). No
  paragraph, an
  empty one or an unfinished streaming message falls back to the whole reply; a
  gate source is never narrowed. `truncated` then reports a cut of whichever was
  spoken. `full_text` is still the whole
  reply, label included. Additive: read a missing field as `"reply"`. Selection is
  a pure function of the message text, so every `/voice/speech` segment agrees
  with `/voice/text`. The per-message Speak button path is untouched. See
  `docs/design/voice-spoken-summary.md`.
- **The feed frame.** `GET /v1/desktop/events` publishes `{"type": "voice",
  "payload": {"active": {session_id, enabled_at} | null}}` whenever the slot
  moves, as a level (the slot as it is now, not an edge). The open snapshot's
  baseline is the slot at connect.


## Team Bridge held messages (`/v1/desktop/team-bridge/holds`)

`GET /v1/desktop/team-bridge/holds?expected_account_id=…` lists every held
conversation message on this machine, metadata only (no body, sender label or
screener reason: the renderer joins those itself). `{enabled, key_protection,
items: [...]}`, oldest hold first. `key_protection` is `hardware` (a signature
needs the device), `file_only` (any process running as this user can read the
key), or `unavailable` (no operator anchor is set up, so no Deliver or Discard
can be signed and verified until `lop operator init` runs). A refused signature
answers `409 release_signing_unavailable` and logs one closed-code line at
WARNING, `signing_unavailable word=<word> reason=<no_anchor|no_key|backend_unavailable>`;
`no_anchor` wins over a broken key backend, since no signature could verify.
Each item:

| Field | Type | Meaning |
|---|---|---|
| `message_id` | string (`bcmsg_…`) | The held message. |
| `conversation_id` | string | Its conversation (`bcv_…`); `""` when unknown. |
| `seq` | int \| null | Conversation sequence, when the hold ref carried one. |
| `thread_root_id` | string (`bcmsg_…`) \| null | The root a thread REPLY answers; `null` for a channel-level message or a ref that did not carry one (a damaged tag reads `null`). The hub's owner-audit messages page excludes replies, so a reply's sender/body must be read from its thread, never that page. |
| `held_at` / `first_held_at` | ISO-8601 UTC | Decision time (the Deliver window's start) / when the hold was first written. |
| `kind` | `owner_decision` \| `screening` \| `waiting` | Coarse class. |
| `hold_code` | closed code \| `unknown_hold` | The hold code. |
| `releasable` | bool | An eligible owner decision exists. |
| `can_deliver` / `can_discard` | bool | Which words the route accepts now. Every releasable hold has `can_discard`; `can_deliver` is false past `deliver_until`, for `screening_failed`, and for a `write_once_conflict` whose current screener pass rejected (Discard-only). |
| `actionable` | bool | THE count predicate: undecided, a word is open, and the decision is bound to this row (its `conversation_id` equals the row's; `decide` refuses otherwise). The badge, nav count and "Dismiss all" count exactly these. |
| `discard_receipt` | string (64 hex) \| null | Present exactly when a Discard is open, undecided and the decision is bound to this row (same `conversation_id`), so a `can_discard: true` row can still carry `null` here. POST it as `hold_receipt` (instead of `body_sha256`) to discard with no body on screen. Never accepted for Deliver. |
| `unscreened` | bool | A review hold no model read. |
| `deliver_until` | ISO-8601 UTC \| null | End of the Deliver window. |
| `decision` | `{word, decided_at, outcome, key_id}` \| null | The recorded answer; `outcome` is `pending`, `admitted`, `rejected`, `discarded_local_unconfirmed` or `refused`. |

`POST …/holds/{message_id}/deliver|discard` takes `{expected_account_id,
conversation_id}` plus exactly one of `body_sha256` (the body the person saw)
or `hold_receipt` (Discard only). A Discard never delivers. It is settled
LOCALLY (`outcome: discarded_local_unconfirmed`, an
`owner_release_local_terminals` audit row, no hub call, no connector pass)
when it is receipt-bound past `deliver_until`, or for ANY Discard of a
`write_once_conflict` hold (the connector could never commit a reject over the
committed allow); otherwise it is queued `pending` for the connector, which
bounces it. A row with `actionable: false` and no `decision` has no decision
row to sign (an infrastructure wait the connector re-drives itself): offer
no Discard for it, and never count it.

## Capability keys

| Key | Version | Advertises | Absent means |
|---|---|---|---|
| `desktop_feed` | 1 | `GET /v1/desktop/events`, `POST /v1/desktop/presence` and their frame/lease shapes | the app opens no feed, beats no presence, and keeps its 5 s catalogue poll and its per-session notification path verbatim |
| `desktop_presence` | 1 | the backend reads the per-publisher records under `run/desktop/delivery/` (plus the legacy `run/desktop/delivery.json` while an older sibling writes it) and defers its own completion banner to a notify-capable desktop | nothing is suppressed on the strength of a lease nobody publishes |
| `plugins` | 1 | `GET /v1/desktop/plugins` and `POST /v1/desktop/plugins/install`: curated Plugins shelf and approved global MCP configuration writes. Excluded from phone relay capabilities. | hide the shelf |
| `mcp_catalog` | 1 | `GET|POST /v1/desktop/mcp` and `POST /v1/desktop/mcp/credentials`: MCP list, add, remove, test, sign-in and credentials with NO session and NO configured model, in the catalog vocabulary (`connected`/`needs_sign_in`/`not_started`/`connecting`/`error`, per-row `actions`, bounded refusal codes) — see [DESKTOP_CONTROLS.md](DESKTOP_CONTROLS.md) | the app keeps the session-scoped `/v1/desktop/sessions/{id}/mcp` path verbatim; it must NOT show "update the backend", because that path still works |
| `skill_catalogue` | 1 | `GET /v1/desktop/skills` with `cwd` (home when omitted) — the folder's discoverable skills with NO session, for a composer that needs them before a conversation exists — and `version`, the skill tree's identity, on every answer (sessionless and session form alike) | the composer fires no sessionless skill query and says "update the backend" instead: an older backend REQUIRES `session_id` on that route, so a sessionless call is a 422 the client cannot classify. Nothing else is gated on this key — the session arm and the session-scoped `/skills` panel keep working |
| `radient_org` | 1 | the four organization reads on `POST /v1/desktop/radient` — `memberships.list`, `org_agents.list`, `org_teams.list`, `org_team.get` — and the frozen membership refusals they carry through under their own codes (`not_a_member`, `insufficient_role`, `team_plan_required`) | the org selector is not offered: a backend without these operations answers them with a masked 422 ("The request has invalid fields."), indistinguishable from a malformed call, so the app must not attempt them |
| `tunnel` | 1 | `GET /v1/desktop/tunnel`, and `radient_login`/`tunnel_remedy` on `GET /v1/auth/status` | the app shows no tunnel state and no sign-in callout, and the account section keeps its current wording — it must not read the absent key as "the tunnel is fine" |
| `tunnel_setup` | 1 | local-only setup GET; explicit fresh plan/run POST with owner/quote binding | no phone-setup block and no setup calls; existing health/sign-in behavior remains |
| `subagent_trajectory` | 1 | `POST`/`DELETE /v1/desktop/sessions/{id}/children/{job}/trajectory` and the per-job `job_trajectory_appends`/`job_trajectory_replacements` fields they turn on | the child reader keeps its durable pager, opens no watch, and its session's frames carry the empty pair they always have (the opt-in is per session, so an app that opens no reader for ANY child gets exactly today's frames) |
| `subagent_messaging` | 1 | `POST …/children/{child_id}/{messages,model,recall,pause}` and `GET …/children/{child_id}/status`, plus the roster row's `streaming`/`queued_steers`/`input_ready`/`paused` fields | the child reader shows no composer (read-only trajectory, as before); the roster rows carry the fields they always had |
| `session_draft_warm` | 1 | `POST /v1/desktop/sessions/draft`, the `draft_id` field on `POST /v1/desktop/sessions`, and the five-door resolution of a registered draft id (`snapshot`, `history`, `watch`, `warm`, `events`) | the app never mints a draft and sends every create exactly as today (`draft_id` omitted), paying the cold engage on a new chat's first send; it must NOT gate any existing surface on this key — the warm is an optimisation on a send path that already works |
| `session_catalogue_page` | 1 | `scope_kind`/`scope_name`/`cursor`/`with_counts` on `GET `/v1/desktop/sessions``, and `next_cursor`/`cursor_missing`/`scope`/`counts` in its answer | the app keeps today's exact behaviour: one unscoped `limit=500` request is the only shape it may send. It must NOT send a scope or a cursor to a daemon that does not advertise this key -- unknown query parameters are IGNORED rather than refused, so a scope would be answered with the unfiltered listing drawn under that group's name, and a cursor with page one again |
| `ask_dismiss` | 1 | the optional `dismiss:true` + `reason` on `POST .../{id}/answers` (`{ask_id,dismiss:true,reason?}`), for putting an OPEN ask away from its card — accepted while the agent runs and boots nothing (see the answers row). The key is a BUILD fact; whether the OWNER can settle the ask is the queue's own verdict, answered in words rather than stripped | the card draws no Dismiss door and the row behaves exactly as today. A renderer that sent `dismiss` to an old backend gets a `422` (`Answer` forbids unknown keys) — never a silent drop |
| `ask_attachments` | 1 | the optional `images` list on `POST .../{id}/answers` (and the identical `images` key of the `ask_respond` socket frame), and the `attachments` refs on a `PendingAsk` row. The key is a BUILD fact; whether the owner behind a given session can keep the pictures is a separate, per-owner `ask-attachments-v1` runtime capability, and its absence is refused in words rather than stripped | the answer card offers no attach affordance and sends text only. A new UI that sends `images` to an old backend gets a `422` (`Answer` forbids unknown keys) — never a silent drop |
| `entry_ts` | 1 | `entry_ts=1` on `GET .../{id}/history`, `GET .../{id}` and `GET .../{id}/events`, which turns on the per-row `ts_source` vocabulary for wire rows (`ts: null` + `"unstated"` where the owner shipped no true entry time) | the renderer sends no `entry_ts` and reads no `ts_source`, keeping today's serve-stamp ordering exactly. It must NOT gate any existing surface on this key: `ts_source` itself is additive and ignored by an older reader, so nothing breaks in either direction — the key only lets a NEW renderer tell whether asking is worthwhile |
| `open_frame` | 1 | `open_frame=1` on `GET .../{id}`, `GET .../{id}/history` and `GET .../{id}/events`: a page counted in PAINTABLE rows, cut back to the oldest included run's opening user row under a hard cap (with `head_cut` when the cap binds), with non-painted bytes stripped and `runs[]` / `runs_state` carry the per-run facts the bar needs — see [the open frame](#the-open-frame-a-turn-aligned-paint-only-page-open_frame-1) | the renderer sends no `open_frame` and receives today's page byte-for-byte: counts in journal entries, unstripped rows, no `runs`. It must NOT send the flag unless it reads `runs`/`head_cut`, because the unit of `limit` changes with it |
| `supplements` | 1 | `features.supplements: 1` — the turn-supplement ("Highlights") contract is in the build: the `supplement_progress` event family, the `supplement_v1` journal row, the `supplements-v1` attach capability and the document assembler. It is a BUILD fact, NOT the attach gate: live events and the history projection reach a viewer only under the two-half `supplements-v1` gate (the owner's own capability string ANDed with the viewer's declaration — `auth["supplements"] = true`, or `?supplements=1` on the desktop live path). See [Turn supplements](#turn-supplements-the-supplement_v1-row-and-the-supplement_progress-event) | the renderer draws nothing supplement-shaped and is never refused for it: a viewer that does not declare is not sent a `supplement_progress` event or a supplement projection, and rows are journaled either way. It must NOT gate any existing surface on this key |
| `profile_scope` | 1 | `scope: "global" \| "session"` on the rows of `GET /v1/desktop/profiles`, `GET /v1/desktop/profiles/{name}`, `GET /v1/desktop/teams`, `GET /v1/desktop/teams/{name}` and the `agent`/`team` rows of `GET /v1/desktop/sessions/{id}/command-entities` | the renderer paints no scope badge and sends no session id to a picker route; the fields are additive, so an older reader parses the same payload it did before |
| `profile_promote` | 1 | `POST /v1/desktop/sessions/{session_id}/promote` — copy one CONVERSATION-scoped role or team into the account. Body `{request_id, kind: "agent" \| "team", name, as_name?, confirm_replace?, dry_run?}`; a confirmed call answers the new ACCOUNT detail row (`GET /v1/desktop/profiles/{name}` / `/teams/{name}` shape) plus an additive `promoted` object naming what was created, expanded and replaced; a `dry_run` answers `{dry_run: true, promoted}` with the same plan and writes nothing | the renderer offers no "use in all conversations" action on conversation-scoped rows and calls nothing. On a backend that does not advertise the key the session rows are still rendered, only without that action — do not send a `session_id` to any profile route to approximate it |
| `remote_files` | 1 | a PEER's conversation answers like a local one: transcript bytes fetched on miss (504 retryable, 409 permanent), `…/files` and `…/user-attachments` listed by the owner with `remote`/`origin_device`/`remote_read`/`remote_unreadable`, plus the peer-only `…/files/{file_id}/content` and `POST …/files/{file_id}/download`; see §"Remote files" | a peer's Files panel is `state: "unsupported"` and transcript bytes of a peer answer 409 `attachment_on_peer`, as before |
| `voice` | 2 | per-session voice mode: the `/v1/desktop/voice*` routes and the `type: "voice"` feed frame; see §"Voice mode". `2` adds `segments` on `/voice/text` and `/voice/speech` (one audio segment by `(source, segment)`) and `voice_rate_limited` 429s | the renderer shows no voice affordance and calls no voice route. A backend on `1` has no `/voice/speech`: do not approximate it with the Speak button's routes |
| `session_files` | 1 | `GET /v1/desktop/sessions/{id}/files` and `POST …/files/{file_id}/materialise` — the authoritative per-session file inventory (written, edited, command outputs, screenshots, downloads, generated images/videos, subagent files, Highlights callouts), and the `details.artifacts` list the image/video tools now write | the Files view builds from its own transcript scan exactly as today, and the renderer MUST NOT call the route (an older backend answers 404). A 404 from a backend that DID advertise the key is a broken backend: treat it as definitive "unsupported" for the session |
| `receipt_surface` | 1 | the optional closed `surface` label (`desktop` \| `relay-web` \| `native`) on `POST /v1/desktop/interactions/receipt`, carried onto the `op:"receipt"` row in `desktop-interactions.log` | the renderer omits `surface` and sends today's byte-identical receipt body: the route model keeps `extra="forbid"`, so an older backend would 422 the whole receipt |
| `receipt_kind` | 1 | the optional closed `kind` (`open` \| `model` \| `effort` \| `answer`) plus its bounded `join_id` (settings-intent `request_id` UUID / answer intent id) and the `ack_ms`/`confirmed_ms` stamps on `POST /v1/desktop/interactions/receipt`, carried onto the `op:"receipt"` row; pick/answer receipts derive `e2e_ms` = click → confirmed | the renderer sends no pick/answer receipts and keeps today's open receipt body without `kind`: the route model keeps `extra="forbid"`, so an older backend would 422 the whole receipt |

`profile_scope` STATES A ROW'S STORE, not a caller's permission. `GET /v1/desktop/profiles`,
`GET /v1/desktop/profiles/{name}`, `GET /v1/desktop/teams` and `GET /v1/desktop/teams/{name}`
stay ACCOUNT-ONLY (they are built over the global registry): their rows carry
`scope: "global"` today, including packaged starters, which have no row yet and are
installed into one of the two stores. The session picker route,
`GET /v1/desktop/sessions/{id}/command-entities?command=agent|team`, reads the session's
composite and can therefore return `scope: "session"` rows: a role or team created for
THIS conversation, invisible to every other one and gone with it. Clients paint the badge
from the field, never from a name or description; the mobile sheet reads the same field
on the same route. On a backend that does not advertise the key, do not send `session_id`
for a badge and keep the current rendering: the rows are the same, only unlabelled.

PROMOTION IS SESSION-ADDRESSED FOR THE SAME REASON. `POST
/v1/desktop/sessions/{session_id}/promote` copies a conversation-scoped row into the
account; its SOURCE is the session's composite, which only the session bridge can
reach, so it is addressed by session and lives beside `/command-entities` rather than
in the account-only profile routes. It is a MUTATION, so it takes the control envelope
(an answering owner), a `request_id` (a retry replays the first answer), and it is the
desktop's own authorization origin. `kind` names which store the source is in; `name`
is the source definition; `as_name` copies under another name (`as` is a Python
keyword, so every surface spells it `as_name`); `confirm_replace` is the user's answer
to "overwrite what is already there". A team expands: every conversation-scoped role or
nested team its roster needs is copied in the same call, so the copy launches in
another conversation, and `promoted.expanded` names them. The origin conversation keeps
its own row — resolution is session-first, so it still launches its own copy, and the
answer says so. `dry_run` is the client's own rehearsal: it runs the same preflight and
answers the same `promoted` plan (`created` — only rows that would be CREATED — and
`replaced`) writing nothing, which is how a client can name every row a team
`confirm_replace` would overwrite before asking. It skips the `request_id` journal: no
write happened, so there is nothing to replay. Statuses: 404 unknown session or name,
409 any refusal (name already in the account without `confirm_replace`, an unusable
roster, a rollback that could not finish) and 409 `session_is_remote` for a
conversation that lives on a peer — its roles are on that device and this build cannot
write them there, so the family's 404 would be a lie about a row the user can see,
422 a malformed body.

Neither bumps `notification_contract`, which stays 1: the payload is unchanged
except for the derived `focus_policy` routing field, which the client already
special-cases, and a renderer that ignores the new frame types keeps working. In
both skew directions the new behaviour is a no-op: a new backend with an old UI
never sees a presence file (so rung 4 raises the banner), and an old backend
with a new UI advertises no keys (so the UI keeps the poll and the per-session
path).

`subagent_trajectory` bumps nothing either — no existing key's version moves, and
it is deliberately a NEW key rather than a bump of `subagent_transcript`, whose
reader gate asks with no minimum version: a bump would leave an older backend
passing that gate while the live half does not exist.


## Journal source order (opt-in `journal_order=1`)

`features.journal_order: 1` states that the build supports journal-index order,
not that every row or owner is ready. A viewer declares `journal_order=1` on
history, snapshot and events. Without that declaration the new keys/events are
absent (including JSON null defaults), preserving older strict DTOs. Older
backends omit the vocabulary: clients retain an explicit legacy fallback, not
a fabricated journal coordinate.

A verified page carries `journal_order_state: ready`, `journal_generation`,
and each entry's `journal_seq`. This is the 0-based complete-line ordinal from
the existing transcript index, including rows omitted from search/rail views.
It is **not** the bridge/frame publication `seq`, a message timestamp, or an
arrival counter. Times remain presentation data. The page payload and index
must share the reader's verified inode/size/mtime view; raced pages, cold or
stale indexes omit authority and say `building`/`unavailable`. A peer with no
owner-provided domain says `unsupported`; the receiver never assigns ordinals
from its own disk. Missing information does not erase previously proven facts.

**`ready` IS ANSWERED FROM THREE SOURCES, IN THIS ORDER, on the page doors.** The
resident parsed index is the derivation authority and costs two stats, so it
answers first. The persisted read-model companion beside it — the same
derivation's projection, read in the caller's worker hop — answers when no
resident index holds this journal's witness, which is what makes
`journal_order=1` without `open_frame=1` `ready` on a process that has just
started; the open-frame page already had this projection for its runs, and this
is the same door for the page that serves none. The background correction behind
`building` is unchanged, and is still what a genuine cold store answers. A
companion that is missing, stale, corrupt or built by an older schema is not an
error — it degrades to exactly the answer an absent companion gave before. The
ordinals and the opener closure are the resident join's own helpers, so the two
paths cannot disagree: measured on a 36.5 MB journal with the companion warm and
the process fresh, base answered `building` with 0 ordinals in 79.1 ms and the
projection answers `ready` with every served row carrying `journal_seq` in
12.2 ms.

**THE COMPANION IS BEHIND BOTH PAGE DOORS AND BEHIND NO OTHER READ — that seam,
not a plane, is where a warm owner's answers diverge.** The peer owner's own
frame door reaches the companion too (`_stored_frame_source` projects
`index_read_model.summary`/`frame_facts` and then `apply_order`), so a
companion-warm owner answers a peer's `?open_frame=1&journal_order=1` `ready`
exactly as it answers its own desktop. Two peer read doors still ask only the
resident index: journal-order **without** `open_frame=1` (`relay.py:9359`,
`_stored_journal_order`) and the typed source read (`_source_read_detail`, the
`metadata`/`payload` purposes). With a warm companion and no resident index those
answer without authority — `building` on both the page door and the typed one —
where this page has just answered `ready` (§"Complete peer-source contract").
The typed door's `unavailable` answers are not this case: one is the no-journal
branch, and the others (an expected-generation mismatch, a `payload` subset
that `project_indexed_source_subset` cannot prove servable) all need a resident
index to be reached.

**KNOWN LIMITATION, recorded not fixed: the open-frame door still reopens the
companion on every poll.** The renderer's own first paint and poll loop is
`?open_frame=1&journal_order=1`, and that route never arms the resident warm this
section describes. Measured against a warm companion: 25 frame polls opened it
**50 times (2 per poll)** and left **no resident index** (`refreshes started: 0`,
`resident present from poll: None`) — identical on that change's base and head,
so this is pre-existing (#3111), not a regression. It is structural rather than a
missed call site: `_frame_source → index_read_model.summary` predates the
companion answer, and those reads return from the caller's own `facts` inside
`_open_frame_history` (`local_operator/server/utils/desktop_sessions.py:4322`)
before `_journal_order_page` and its warm are ever reached. The answer stays
correct — `runs_state` and `journal_order_state` are both `ready` and the payload
is unchanged — so what remains is the per-poll cost the history door no longer
pays.

`order_ids` is an optional, bounded lookup on these existing requests: at most
512 entry IDs, each 1..128 characters. It has no effect without the declaration.
The same-session index returns `journal_ordinals` for found IDs and explicitly
names `journal_missing_ids`; it never truncates and pretends all were ranked.
This handles an already-loaded optimistic send whose durable row aged out of
the page before the viewer subscribed. Invalid query shapes return 422. The
lookup shares the page's verified source/generation; it is not another journal
scan or a global cross-session ID service.

Generation is opaque **equality only**. Appends retain it; a rewrite/full
rebuild/cache loss remints it and invalidates old ordinals. Clients capture a
conversation order revision at request dispatch and commit for all snapshot,
history, anchored and jump reads. An unmatched non-authoritative domain asks
for one coalesced authoritative snapshot rather than switching generations;
late old-revision responses cannot undo the installed domain. No UUID ordering
or timestamp comparison can replace that fence.

The owner advertises `journal-order-v1` only with an all-row post-fsync observer;
the attach viewer declares `journal_order: true`. After a successful durable
batch, background existing-index singleflight emits `journal_order_ready` with
`journal_generation` and bounded `rows` descriptors (`id`, `journal_seq`, role,
tool-call identity and supplement anchor where applicable). This corrects an
already-streamed row even if the history-delta filter excluded it, without a
later token/page. A streamed settle before fsync remains provisional. No scan
runs per token or synchronously in the bridge event relay. Desktop subscribers
also opt in, for live and replay alike. The mesh's closed owner-dial auth
allowlist forwards `journal_order`; it does not drop the declaration or borrow
receiver authority. The actual attach handshake omits it for older owners and
the runtime ANDs declaration with its own capability. New route flags use
Annotated query constraints with ordinary Python defaults (0/None), so direct
route callers retain legacy behavior as well as HTTP-bound callers.
Cold page indexes issue the same late
metadata correction; a raced/unavailable source requests authoritative reconcile.

Order metadata is NOT frontend state: a snapshot's sequence watermark cannot
supersede an off-page correction absent from its bounded page/ID lookup. The
pre-open drain preserves negotiated corrections after the snapshot unless the
same published frame was already delivered in initial replay. Rejected writer
provenance (including a real compaction while the index builds) or missing
mapping emits one coalesced reconcile per batch, never an old-file coordinate
labeled with the rebuilt domain. Safe old page-cache degradation after a
same-inode/same-size rewrite remains unchanged: it omits authority until a
fresh page is served; this contract does not refactor that cache.

Consumers use one transitive ordering policy: confirmed same-domain source
positions are distinct from explicit provisional admission/anchor blocks.
Do not compare by ordinal for one pair and by time for another (that creates
cycles). Tools/supplements retain their owning message/call and their own entry
ordinal separately; row identity owns attachments, sender and payload. Metadata
updates must change order even when payload bytes did not change, and omitted
metadata on a live update cannot clear a known coordinate.


## Complete peer-source contract (advertised; no consumer until the UI slice)

`peer-journal-source-v1` IS advertised by this build — on every relay link
(`network/wire.py`), on the runtime record (`session/runtime/serving.py` +
`runtime/server.py`) and as the `peer_journal_source` feature key
(`server/features.py`). ADVERTISING IS NOT ACTIVATION: every read still passes
the four-part gate — owner advertisement, viewer declaration, authenticated
session source, per-response acknowledgment — and absent any half the answer
stays the legacy bytes. A remote `journal_order` alone remains
byte-compatible unsupported, and local ordering and local mobile partial
negotiation are unchanged. The recovery envelope's source facts are
receiver-side implemented and inert until a UI slice consumes them. Every new
field is omitted for legacy viewers on live and replay paths.

The authority bootstrap uses the existing session GET but applies only source
metadata via `applyJournalOrderMetadata`: install the equality-only order domain
under session/view/read witnesses, never incidentally adopt page bodies, causal
call owners, tail/cursor coverage or frontend state. Explicit verified page/body
acceptance is a DIFFERENT typed path. Lookup coordinates do not reattest a loaded
old body or release a provisional/local user. Fresh body plus coordinates must
be admitted atomically; stale-domain loaded bodies remain payload-owed.
`JournalOrderRead` remains `{revision, demand}`; generation is separate. A raced
same-domain wake keeps its new reference-identity debt without blanket rejection
of still-valid old facts. Per-ID body-owed revisions fence body acceptance.

Proposed purposes on the existing view-authorized stored-history RPC:

| Purpose | Authority and bounds |
| --- | --- |
| page | Verified bounded page; explicit page acceptance only |
| metadata | Requested raw-ID facts only; no body/cursor/frontend effects |
| payload | Expected accepted generation REQUIRED; fresh projected bodies and same-read coordinates together |
| availability | One bounded deferred index refresh/join signal (4 s owner wait, inside the read-sized hop); no rows or generation authority. A build past the bound emits ONE explicit reconcile correction; further declared typed/page reads of that failed wave report `unavailable`, not a dead `building`. Explicit retry before readiness remains unavailable; an actual current-owner `ready` read clears the latch. No retry-per-render or longer wait is implied. Owner/attach-client changes invalidate the old wave; closed bridges, stale completions and refused grants cannot establish its failure on a new source. ACK, bodies, cursors and previously proven facts are preserved, and undeclared legacy responses are unchanged |

Requested IDs plus explicit dependency IDs are bounded at 512. Missing means
proven absent, unavailable means present but unsafe/unprojectable, remaining
means budget-deferred; these are not interchangeable. Exact encoded response
limits include every metadata map. Raw-ID lookup demand unions canonical,
quarantined and loaded-body-owed IDs BEFORE the no-debt/no-generation guard.
No alias, clock, wire sequence or receiver disk supplies source authority.

Proof prerequisites the advertisement was gated on (held before this slice shipped):

* Extend the SAME index with validated raw-ID byte ranges, retaining no bodies;
  FD-before/after, path identity and index source must agree for bounded reads.
* Prove actual settled projection equivalence including prune/injection/media
  dependencies. If closure cannot be bounded, report unavailable, not missing;
  a raw row converter is not a universal settled replay projector.
* Availability must defer at the dispatcher, not return None from an inline
  handler (which yields an empty ACK), and must not occupy the shared four slow
  workers or stall reader/prompt/live traffic. Recheck link/grant/session before
  one final answer. Cancellation cleanup must state actual protocol bounds.

The index witness inherits the existing inode/size/mtime assumption, not
cryptographic detection of externally preserved-stat rewrites. No new cache,
service, domain, payload queue, runtime lease, permission or view-grant expansion
is authorized. Complete-core review/QA precedes separate UI adoption. The UI
continuity amendment must separate metadata facts from rank/body/causal-owner
admission and retain later source demand while admitting valid earlier facts.


### Recovery-delta source facts (receiver side, unpublished)

A facade retains, per attachment, the last owner-attested ``{raw id:
journal_seq}`` observed on its own order wakes for one generation: merged within
a generation, atomically replaced on rotation, invalidated by ``reconcile``,
bounded at 4096 (overflow invalidates rather than growing a partial map), and
disposed on every rebind, go-cold and dispose. A recovery ``history_delta`` may
carry ``journal_generation``, ``journal_ordinals`` and the owner-stamped
``entry_times`` subset ONLY when the attachment declared the complete contract
and EVERY delta row was attested in the retained domain — all-or-nothing,
because a partial map under a packet-level claim would over-release rows the
owner never attested. Omission is the designed common case (rows committed
while disconnected were never observed on this attachment) and settles through
the fresh authority read and the payload-by-ID fallback, never through a wrong
display. The family is per-subscriber: a non-declaring subscriber's
``history_delta`` frame is byte-identical to the pre-contract event on the live
and replay paths alike. Retention is passive — it rewrites no event and
publishes no frame.


### Bounded structural source-body subset (unpublished implementation)

The same transcript-index cache schema now proposes version 7: raw ranges and
body-free structural facts share the existing full/suffix scanner. Facts are
extracted from already parsed JSON before hidden-row and assistant-call
classification loses identity. Inverse prune/call/compaction/duplicate views are
built once with the resident index or cache load, not by a payload request.
No notices, arguments, preserved text or message bodies enter the new table.
Suffix facts follow the existing window-row cut; last-ID ranges alone never
certify duplicate identities. The reader's segment row count is not a whole
journal count after incremental re-derivation.

The separate internal source-body getter discovers a complete ordinary
non-ask call unit and its last effective prune through the captured cut, reads
only those ranges on one source-coherent FD, and reuses the actual per-row
replay operation. It does not build an incomplete selected Transcript or infer
context/preserve graphs. Preserved candidates, ambiguous/ask/divert/hidden or
cross-cut units, opaque causal scope, unknown global scope, supplements and
unbounded legacy media expansion are terminal unavailable. Inline media and
artifact references retain their real typed body. A wholly historical ordinary
unit may have an audit-equivalent body; units crossing the governing cut cannot
be partially certified. A raw prune is named as a dependency, never leaked as
an unsolicited conversation row.

Each original raw ID has exactly one of present/missing/unavailable/remaining.
Missing requires proven source absence; unproven identity scope is envelope
unavailable. Intrinsic units over 512 unique IDs, 512 KiB raw bytes or an empty
encoded frame are unavailable. Aggregate budgets defer complete units as
remaining, with a smaller requested-ID retry batch that leaves room for explicit
dependencies. Huge units must not starve later small units. Encoded metadata is
never silently trimmed, and expanded media is never dropped to manufacture fit.
All body reads inherit the existing inode/size/mtime limitation, including
stat-preserving external rewrites. Publication still requires current view,
client, expected-domain and body-owed revision fences after awaits.

This implements no public DTO, complete capability, availability lane or UI
fallback/admission policy. Initial unprovable tails must decline optimization
before new-domain adoption. Later unavailable units retain known/provisional
records and require explicit source-unconfirmed reconcile; unavailable is not
missing, reset, or a reason to poll an old peer. Metadata bootstrap remains
lookup facts/domain only, never rank/causal-owner admission on an old body.

### Signed remote-server onboarding (`mesh_onboard: 1`)

This is **direct mesh / add remote server**, not phone access or a new tunnel.
It exposes the existing nine-step signed SSH runner with a **new restricted
network-enrollment-only authority**, not the legacy card's credential/tool
provisioning policy. Older `approvals: 1` list/approve/deny behavior stays intact.
Clients hide the new form and make **no new calls** when `mesh_onboard` is absent;
there is no fallback to a legacy provisioning request. Bearer/Origin checks are
the existing desktop boundary; the renderer never receives the bearer or keys.

| Method/path | Input | `result` / effect |
|---|---|---|
| `POST /v1/desktop/approvals/probe` | `{host,user?,port?}` | `{host,user,port,host_key_fp,banner,reachable,detail,identity:"observed_tofu"}`. Public banner/keyscan only, original 6s/8s bounds; no credential resolution/login. Returned `host` includes the observed port using the existing parser. Conflicting explicit ports refuse. |
| `POST /v1/desktop/approvals/request` | `{request_id,host,user?,name?,network_id,credential_ref,host_key_fp,unattended?,grant?}` | `{approval_id,state,device,what,expires_at}`. Only restricted kind; backend owns requester/root/window. `grant` is `[]` or `["approve"]` (default); explicit empty stays empty. Role is drive, never admin/broker. |
| `POST /v1/desktop/approvals/{apn_id}/approve-network-enrollment` | Exactly `{authority_version:1,scope:"network_only",request_digest:"sha256:<64hex>"}` | Existing decision response. Validate the displayed snapshot, kind/namespace/version/scope/state/original expiry and commitment BEFORE the SAME presence signer, then recheck under record lock at write. Strict integers, no boolean/string coercion/extras. Stale acknowledgment requires redisplay, not automatic re-signing. |
| `POST /v1/desktop/approvals/{id}/run` | No body | 202 after the existing signature/state/expiry/begin-run gate and shared target lease accept the owner. Full work continues beyond HTTP/window lifetime. Active/same-target conflict409, never a second worker. |
| `GET /v1/desktop/approvals/{id}` | None | Local-only `{approval_id,kind,state,authority_version,scope,request_digest,expires_at,run_id,run_active,receipts,next,replacement_id}`. Bounded sanitized fields only; no bootstrap reference/path, raw record, signature or arbitrary step data. |

Before signing, new clients render **Network enrollment only; account logins are
not shared**, target/observed SSH key, exact public operator-anchor trio,
network/drive role, control grants/unattended choice and original finite window.
Generic merged rows contain `can_approve_here:false`, an actionable remedy, and
`typed_approval:{action:"approve-network-enrollment",authority_version:1,
scope:"network_only",request_digest}`. Generic `/approve` rejects ANY `apn_`
prefix/restricted kind before presence regardless of body. Ignoring capability
or row metadata cannot turn an older UI's generic action into a new signature.
This acknowledgment is compatibility admission, not proof of rendered pixels or
resistance to arbitrary malicious same-UID code. Existing credential-inheritance
terminal-only approval safeguards and optional row fields remain unchanged.

`credential_ref` is an existing SSH bootstrap reference, NOT private key/password
text or a request to clone model/MCP logins. Stored/agent names reuse existing
name validation; key paths stay references. Obvious PEM/key-shaped or multiline
material refuses before card persistence; protected422 responses do not echo it.
This new format requires an explicit reference; legacy optional/default SSH
configuration behavior is unchanged. A probe observes **TOFU**, not independently
verified identity. No automatic operator-anchor bootstrap/approval occurs.

The closed internal authority uses kind `device_onboard_network_only`, ID
`apn_<existing Crockford identifier>`, and **only**
`network/enrollment-approvals/<id>.json`. The exact envelope is
`{format:"lop-network-enrollment",version:1,record:<logical record>}`, with no
legacy top-level ID/aliases/flat fallback. All existing lifecycle writers wrap;
lookup/index/locks/tombstones/retention use this namespace parametrically, not a
second engine. Legacy `ap_` records remain flat, with unchanged key/domains/policy.

New request commitment is `sha256:` + SHA256 of
`b"lop-network-enrollment-request-v1\0" + canonical_json({authority_version:1,
approval_id,request_id,request:legacy_immutable_request(record)})`.
It binds the original full scope/target/bootstrap reference/requester and finite
creation/expiry window, plus the explicit new ID/version/request ID. Lookup
FIRST under the namespace request lock returns the original ID/window/digest on
same intent; only a true miss mints. Reusing a changed/spent request conflicts;
retry never renews expiry. New decisions use `b"lop-network-enrollment-v1\0"`
plus the original length-prefixed fields, with no legacy-domain fallback.

An unchanged copied/renamed ENVELOPED pending card fails an old reader before
presence because it has no top-level ID. Deliberately unwrapping/transformation
loses that structural protection: old presence may run, but the new commitment
and decision domain prevent replay execution. A local owner fully rebuilding a
legacy request and obtaining fresh legacy approval creates different authority;
no same-UID arbitrary-code/key-compromise defense is claimed.

All nine runner stages remain. Restricted provision is a truthful **SKIPPED**
receipt before offers/placement/broker/definitions/MCP/git/model provisioning.
The existing pairing pre-answer selects `shares=[]`: no logins/access are
shared. This does not claim passive masked sealed offer metadata never exists in
the unchanged ceremony, and does not revoke earlier access on a trusted device.
The signed control grants remain directional: the remote node grants those
controls to this operator device; it does not silently become admin/broker.

Restricted verify requires fresh known-positive targeted identity, both-sided
membership in the signed network, reachability/build and operator-anchor proof.
Empty/unknown/malformed/foreign-target evidence fails closed. Git/model/MCP/tool
shortcomings remain equipment warnings, not repairs; normal `network ready`
verdict is unchanged. A restricted final receipt alone may add bounded data
`{enrollment_verified,ready_ok,task_ready:false,equipment_warnings:[{capability,code}]}`
associated with the current run. Raw `ready_ok:false` survives GET/reopen; no
file paths/diagnostics are in structured data. Legacy six-field400-character
receipts/calls remain unchanged. Membership/enrollment is NOT task completion.
No originating conversation ID is supplied to target readiness.

Changed target facts fail before install/admission and file a corrected unsigned
restricted card when possible. Its failed receipt carries only a safely validated
replacement ID. Durable GET returns `next:"review_replacement"` plus
`replacement_id`, or `next:"start_new_review"` if missing/unusable; do not blindly
retry the old facts, mint repeatedly, or autoapprove the replacement. Ordinary
eligible failures retry the same approval/new run ID and reuse active admission.

The backend owns admitted work across window close/response cancellation and
drains on shutdown. Process death uses existing stale-run rules. One shared
CLI/desktop per-network/host/user nonblocking target lease spans BOTH namespaces;
other targets are not globally serialized. Old0.73.1 has no such target lease,
so no cross-runtime serialization claim is made for independently issued legacy
cards. Do not automatically repeat run on409 or transport loss: reconcile GET.

404 is missing card;409 is an actionable state/authority/target/snapshot conflict;
422 is invalid strict input. A backend root different from `paths.config_dir()`
refuses BEFORE mutation, credential resolution, invite or SSH with
`onboard_root_mismatch`: restart with `LOCAL_OPERATOR_CONFIG_DIR` naming its
configured profile. Normal app startup resolves both from the same path; no
process-global environment switch or profile fallback occurs. Protocol/SAS/
expiry/step deadlines, trust keys and deny rules are unchanged. Normal Radient
tunnel/phone access remains separate and unchanged.

## Interaction open receipts (`POST /v1/desktop/interactions/receipt`)

The renderer posts one metadata-only timing receipt after a conversation open has
settled; it lands as a compact `op:"receipt"` row in
`desktop-interactions.log` (keys `stream_id`, stamps, `delivery`, optional
`surface`, plus derived diagnostics) joined to the `op:"switch"` row by
`stream_id`. All fields are numbers, ids or closed labels — there is no
free-text field.

`surface` is an **additive, optional** closed label naming which surface rendered
the open: one of `desktop`, `relay-web`, `native`. A client that omits it (an
older renderer, or a surface that does not send one yet) records exactly as
before: the field is absent from the row rather than defaulted, so an unlabelled
row is never mistaken for a measured surface. Any other value, or any unknown
key, is refused `422` by the route model (`extra="forbid"`).

Because that model refuses unknown keys, a renderer sends `surface` only when
`GET /v1/capabilities` advertises `features.receipt_surface >= 1`; absent that
key (an older core) the body stays byte-identical to the pre-surface receipt.

### Pick and answer receipts (`kind` `model` | `effort` | `answer`)

`kind` is an **additive, optional** closed label naming WHICH interaction the
receipt is for: one of `open`, `model`, `effort`, `answer`. Absent means `open`
— every existing client's body and recorded row are byte-identical (no `kind`
key), and the derivation below is unchanged. A client sends `kind` only when
`GET /v1/capabilities` advertises `features.receipt_kind >= 1`; absent that key
it sends no pick/answer receipt at all, because the route model keeps
`extra="forbid"` and an older backend would 422 (dropping) the whole body.

A pick/answer receipt describes a gesture with no conversation-open trace, so
it carries no `stream_id` (refused on these kinds) and instead carries its
bounded **`join_id`** — an id only, validated per kind:

| `kind` | `join_id` | the server record it joins |
| --- | --- | --- |
| `model`, `effort` | the settings-intent `request_id` UUID (`^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$`) | the settings-intent slot; the `op:"model"`/`op:"effort"` row of the POST carries the same value as `request_id` |
| `answer` | the answer intent id (`^[0-9a-f]{32}$`, `uuid4().hex`) — the `intent_id` of the 202 `AnswerReceipt` and the `answer_intent` feed frame's `intent.id` | the `op:"answer"` row of the POST carries the same value as `intent_id` |

Stamps: `click_ms` (the gesture), optional `ack_ms` (when the route's reply
arrived — the ACK, never an end) and `confirmed_ms` — the moment the applied
state was **actually observed**, never the ACK: the renderer's store applied the
settings-intent slot (`state: "applied"`, from the POST reply or the
`settings_intent` frame) or the `answer_intent` frame reached
`state: "applied"`. On a non-open row `e2e_ms` is derived as
`confirmed_ms - click_ms` (`paint_e2e_ms` stays an open-receipt derivation);
the row also carries `kind`, `join_id`, `session` and the same derived
`host_load`/`ncpu` diagnostics. A missing `join_id`, a wrong id shape for the
kind, a `stream_id` on a pick/answer receipt, a `join_id` on an open one, an
unknown `kind` or any unknown key is a `422` from the route model and writes
nothing.

The `answer_intent` frame the renderer observes is the existing live-only feed
frame the background answer applier publishes when an intent reaches a terminal
state (`{intent: {id, seq, kind, target, state, ...}}`, `state` `applied` or
`failed`); it adds no route and no log.

Two row keys are **derived diagnostics, never client-supplied**: `host_load`
(the host's 1-minute load average, `round(os.getloadavg()[0], 2)`) and `ncpu`
(`os.cpu_count()`), sampled once server-side when the row is recorded (beside
the derived `e2e_ms` / `paint_e2e_ms`). They carry the host-contention context
needed to tell "stolen CPU" — every leg ~1.5x slower with an unrelated process
stalled in the same second — from our own work when judging the end-to-end
budget. The request body schema is unchanged (`extra="forbid"` refuses both
keys from a client); when the platform lacks `getloadavg` or sampling raises
`OSError`, the key is omitted and the receipt records as before.

### Relay receipts (`POST /api/interactions/receipt`)

Relay-served clients (`local_operator/mobile/web` and the native app) are
renderers too, and their opens are timed by the phone-relay daemon rather than
the desktop server. Each client stamps its own client-clock epoch milliseconds —
click (the user gesture), routed (the session screen mounted / the store opened
the stream), parsed (first accepted snapshot applied) and painted (after the
frame that shows the snapshot rows) — and posts them once per open to
`POST /api/interactions/receipt` on the relay daemon, fire-and-forget: never
blocking paint, never retried, every failure swallowed. Both clients send the
same body shape and neither ever sends `surface` — the route derives it.

**Relay web** stamps click in `router.navigate` (consumed once by the session
screen's stream effect), routed when the store opened
`/api/sessions/{id}/events`, parsed when the first accepted snapshot is applied,
and painted two animation frames after the frame it triggers. The receipt is
opt-in from the conversation screen (`retainProjectionStream(id, { receipt:
true })`): cross-conversation retains (the asks sheet, a bare ask card) keep the
default off, so they neither post a `relay-web` row for an open the reader never
performed nor consume a pending click gesture from an unrelated navigation.

**Native** (`local-operator-mobile`, `src/features/session/open-receipt.ts`)
stamps click in the conversations-pane row gesture, routed when the session
route mounts (`app/(app)/session/[id].tsx`, which consumes the pending click
stamp in a 5 s window or falls back to its own routed time), parsed when the
session stream accepts its first snapshot (`use-session.ts`), and painted at the
first animation frame after the transcript `FlatList` commits a render carrying
the parsed rows (`transcript-list.tsx`). React Native has no cross-thread
browser-style paint callback, so "painted" is that earliest JS-observable commit
point after the snapshot rows are committed — stated plainly rather than
overclaimed. The open is cancelled when the route unmounts, a new open
supersedes an older one, and a reused/lingering stream (pool adoption) never
posts a receipt, matching the web client's opt-in rule. The post carries the
relay's device-custody credential (`X-Lop-Device` + `X-Lop-Device-Key`, the same
verified pair the location routes send); with no verified pair available the
client sends nothing rather than posting a credential-less open that would be
recorded as `relay-web`.

The route requires the relay's own signed cookie (`gate`), refuses bodies over
4 KiB before parsing, and validates with the same shape discipline as the
desktop `OpenReceipt`: `stream_id` (32 lowercase hex), `session_id` (12 or 32
lowercase hex) and the four bounded epoch-ms stamps only,
`extra="forbid"`, no free-text field. The closed `surface` label is **never
accepted from the body** — a body carrying `surface` (even a truthful label) is
a 422 — and is derived by the route from the authenticated request, from a
closed allowlist (`ROUTE_SURFACES` in
`local_operator/mobile/open_receipts.py`):

- `relay-web` — the browser path: a cookie-authenticated request with no device
  credential claim.
- `native` — only when the request also proves custody of a live device key
  against the relay's device registry (`push_devices.verify_device_key`, the
  same proof `POST /api/location-device/enroll` and the location routes use).
  A request that presents either device header without a verifiable pair
  (missing half, wrong key, unknown install, revoked/unpaired device) is a
  `403 {"error": "device_identity_unverified"}` and writes nothing.

Rows go through the same `interaction_timing.record_receipt` off-loop bounded
writer as desktop receipts, so they land in the **same**
`desktop-interactions.log` as `op:"receipt"` rows with `surface:"relay-web"` or
`surface:"native"` (plus the derived `paint_e2e_ms`, `host_load` and `ncpu`);
relay rows have no matching `op:"switch"` row because the relay daemon's own
request stream is not the desktop interaction log. Nothing awaits disk on the
request path: a slow disk or full queue drops the receipt, never the request
(the daemon drains the queue on shutdown).

The post is gated on the relay capability `capabilities.interaction_receipt`
(`{"available": true, "version": 2, "surfaces": ["relay-web", "native"]}` on
`GET /api/sessions`): an older relay omits the key and sends nothing, so no 404
probe is ever made; the web client gates on `available === true` and the native
client on `surfaces` containing `"native"`.

Group rows by surface (`n`, p50, p90, max, count ≥ 300 ms) with:

    .venv/bin/python -m scripts.bench_interactions --receipts --hours 24

which reads the same bounded tail of `desktop-interactions.log` that passive
mode reads and prints one block per `surface` (`desktop`, `relay-web`,
`native`; unlabelled older rows group under `unlabelled`).
