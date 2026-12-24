---
name: network
description: Pair this device into a lop mesh network, see which peers answer, move a session between devices, drive the network's lifecycle, and answer a mesh incident.
---

# Network: pair your devices, and see what is on the other end

A mesh network is a group of devices that trust each other by a shared secret,
each addressed by a device keypair of its own. The one rule that matters:
`lop network` is about **this** device, and a session's owner is the device it
runs on.

Read this guide before pairing two devices, before answering "what is on my
other machine", and before touching an incident control. The design contract
lives in `docs/design/mesh-network.md` (§6 is the CLI surface),
`docs/design/mesh-transport-identity.md` (op and capability vocabulary) and
`docs/design/mesh-ui.md` (§3, the agent half). This file is the playbook you
execute.

Drive every command below with `--json`: the agent path parses it, and the human
rendering is not a contract.

## When the user asks to set it up

Desktop clients advertising `mesh_onboard: 1` expose the existing signed SSH
runner through a **restricted network-enrollment-only** Add remote server path:
public host-key observation, a new `apn_` unsigned card, the same human presence
signer with an exact network-only snapshot acknowledgment, then backend-owned
run and durable receipts. The new mode shares no account logins or broker access;
its provision stage is explicitly skipped. Legacy `ap_` cards keep their original
policy and are not silently converted. The probe's fingerprint is **observed (TOFU)**,
not independently verified; edits need a corrected card. There is no new trust
engine or automatic grant. Capability absent means use the existing CLI/agent
path below, not a fabricated button. Backend contract: `docs/DESKTOP_API.md`,
“Signed remote-server onboarding”. Normal Radient tunnel/phone access is a
separate, unchanged path; adding a mesh device is not enrolling a phone tunnel.
For the new CLI equivalent, explicitly select the existing network and bootstrap
reference: `lop network approvals request --network-only --host <host> --network
<network> --credential-ref <reference>`. Review the exact card/digest, then use
`lop network approvals approve-network-enrollment <apn_id> --request-digest
<displayed_digest>` before `lop network approvals run <apn_id>`. Generic Approve
refuses these cards; never fall back to a legacy provisioning request. A failed
changed-host-key run points to a corrected unsigned card: review that one rather
than repeating the old facts. Enrollment verified does not mean task-ready; git,
model and MCP/tooling warnings remain visible and do not trigger secret sharing.


For a reachable SSH target, use the existing **signed remote onboarding** path
below: `lop network approvals request` proposes a `device_onboard` record, the
human approves the existing presence-gated card, and `lop network approvals run`
executes the idempotent install/join/anchor/grant/verify steps. Resume that same
record after interruption; do not replace it with an unsigned shell bootstrap
or silently add grants. For a device the human has locally, use the `join` flow
below with its **typed six-digit code comparison**; the signed runner never
bypasses that trust boundary. Phone/tunnel setup is separate—use `guide://mobile`
and `lop tunnel setup --json`, not mesh admission.

1. `lop network status --json` first — it answers "is there a relay, is there an
   identity, which networks" without changing anything. Expect `installed`,
   `relay_running`, `identity_present`, `networks`.
2. On the device that should own the network:
   `lop network init <name> --json`. Creates the network, this device's identity
   if it has none, this device's member row (role `admin`), and starts the relay
   under a LaunchAgent (`~/Library/LaunchAgents/com.local-operator.network.plist`).
   Pass `--no-start` when the user does not want a supervisor yet, and
   `--listen-address 127.0.0.1` when this device should only dial out and never
   accept (the default bind is `0.0.0.0:4097`; `--port` and `--advertise-host`
   override the rest).
3. Mint the invite on that device: `lop network invite --role drive --json`.
   Add `--network <name>` when the device is in more than one network, `--role
   read` for a viewer, `--expires 30m` to change the ten-minute default. `drive`
   is the right default for a device that will PROMPT from here and never hold
   anything: it may list, view, prompt, steer, stop and slash, and it may not
   take a session (`move`), delete one on a peer (`delete`) or borrow a login
   (`broker_credential`). Grant those to a device you trust to carry work — see
   "Moving a session between devices". The
   token is written to a **file** and the JSON gives you `path`, never the token;
   hand that file to the other machine out of band — AirDrop, a shared directory,
   or the user's own copy at a terminal they control. Never into a chat
   transcript, and never by printing it from here.
   `--print` exists for a human at a keyboard and is refused with `--json`.
   To bind the token to one device, pass
   `--device <device id>` with the id the joining device reports in
   `lop network identity show --json`; any other device redeeming it is refused
   and the invite is burned. That is the form to use after a compromise.
   To pair **without any credential sharing**, pass `--no-credential-offers`:
   the owner never enumerates its logins for that ceremony (not even literal-MCP
   adoption runs at mint), the joining device is sent an explicitly EMPTY share
   list (`No credentials were offered.`), and during this pairing no credential
   is granted and no `broker_credential` capability is admitted (not even the
   one the `admin` role normally carries). It governs this pairing only: a
   later, explicit signed remote onboarding or credential grant to that
   member is a separate operator act outside the policy. The policy is saved with the invite
   on the owner and enforced from there; a token whose copy of the policy was
   edited (added, dropped or changed) is refused and burned, and so is a joining
   device whose lop predates the flag — update it and mint a fresh invite. It is
   independent of `--role`: a `read` invite still offers by default, so **use
   `--role read --no-credential-offers` for read-only rigs** (QA, demos, test
   devices) that must never receive a login.
4. On the other device, **the human** runs it in a terminal:
   `lop network join @<token-file>` (or with the token itself).
   The joining device prints the inviter, the network, the offered role, its
   derived `code` (`481 926`) and a `fingerprint`, then asks for the code, and
   says how long the person has (up to 600 s — the whole default invite life — and it reports the time **left** on
   the invite rather than the duration it was minted with, so a token that has
   been carried around for a while shows a smaller window). The inviter admits the device
   only if the typed value matches its **own** derivation. A mismatch refuses the
   join, and the human must check that the network and role are the ones they
   asked for and that the code agrees on both screens: **a delay and a mistyped
   digit do not spend the invite** — run `lop network join` again with the same
   token — and it takes repeated failures (three) before one is burned, so read
   the two screens carefully rather than assuming a retry will fail. `--verify` makes the 160-bit fingerprint the compared value
   instead of the six digits: use it when the two machines do not share a
   private path. `--name` sets the name this device will be known by, `--host
   host:port` overrides the endpoint to dial.

   WHEN BOTH BUILDS ARE NEW ENOUGH, BOTH SCREENS ALSO SHOW WHAT WILL BE SHARED
   before anything is admitted: the joining side under the code (`Credentials
   <inviter> will serve to this device:` with one row per credential — `will be
   served` / `not offered`), and the same rows on the inviter's confirm screen.
   The owner may only REMOVE rows (`[t]` at its prompt; nothing can be added in
   a pairing), the confirm screen re-renders the list after each edit so the
   frame you answer `y` at matches the grant, and the final set is what the
   joined receipt reports (`available here: …`; a promised key the result does not
   carry is named either as deliberately not shared or, if the grant failed,
   with the remedy).
   An older build on EITHER end shows no list and the ceremony is exactly what
   it was before — the joiner's screen says the same, so an absence is never
   read as "nothing to share".

   **THE USER'S STEP IS THE APP: Mesh approvals.** When the desktop app is running,
   each device in a pairing shows a card in its Mesh approvals: the card shows THIS
   device's code (for the person to type on the other device) and a box for the code
   the OTHER device shows. On the joining device the person types the inviter's code;
   once the inviter's card has the joiner's transcription, the person there types the
   joiner's code and approves (the share list can only be reduced). Nothing needs a
   terminal. A wrong code keeps the card open and says how many attempts are left.
   On the inviting device that is the invite's own budget of three, which wrong
   transcriptions on the wire spend too; on the joining device it is the card's own
   three strikes, which `lop network join --confirm` does not share and a restart of
   `lop serve` resets. Once an answer has decided the pairing, or the attempts are
   spent, every later answer is refused. The window is what is left of the invite, at
   most ten minutes, counted once from when the pairing started: both stages of the
   inviting card share that one deadline. Answering a card needs the signed app on
   a Mac; on another host the card shows the code but cannot be answered there
   (`answer_unavailable: "unsupported_host"`), and the terminal fallback below applies.
   Signed onboarding (`lop network approvals run`) pre-approves its own pairing only
   for a node whose mesh id it knows (from the card, or the node's identity before
   the join). A brand-new host has none until its join mints one, so its pairing
   parks a normal card here and the run says it is waiting in Mesh approvals.

   WITHOUT THE APP (same-user terminal fallback), the inviter's half, when its relay
   runs under a daemon and has no terminal to ask at, is `lop network confirm`:
   `--list` shows the parked pairing with both codes, and answering it records the
   person's decision for the waiting pairing loop. It refuses without a TTY — a
   foreground `lop network serve` is the alternative on that side.

   THE TWO-PHASE PAIR, which is how you do this step WITHOUT a terminal. When the
   person is not sitting at the joining device's keyboard, start the ceremony and
   park it:

   ```bash
   lop network join @<token-file> --park --json
   # → {"status":"awaiting_confirmation","sas":"481926","shown":"481 926",
   #    "fingerprint":…,"expires_at":…,"seconds_left":…,
   #    "offers":[{"key":"openai","kind":"oauth-rotating","label":"d***@example.com",
   #               "share":true},
   #              {"key":"anthropic","kind":"api-key-static","label":"","share":false}],
   #    "sentence":…}   exit code 0
   ```

   (`sas` is the compact spelling, `shown` and the `sentence` carry the spaced one —
   the same six digits either way. `offers` is the share list: PRESENT as a (possibly
   empty) list only when the other device sent one, absent for an older build — and
   the `sentence` carries the same fact in words (`… will serve: openai.` /
   `No credentials were offered.` / `The other device did not offer credentials …`),
   so an agent that only reads the sentence can still say what will be shared. A
   ceremony nobody answers exits `3`
   (`pairing_unanswered`), having sent nothing.)

   The first call prints this device's code and then WAITS (up to the same window the
   prompt does). Show the user the code and the `sentence` it carries, and ask them to
   read the code off the OTHER device's screen. The ceremony's socket belongs to the
   parked process, so leave it running: do not kill it, and do not start a second park
   for the same invite.

   **You cannot do this step.** The second phase is the user's: ask them to approve it
   in the app's Mesh approvals by typing the code the other device shows. Without the
   app, the person can answer it at their own terminal:

   ```bash
   lop network join --confirm <code> --json      # the code THEY read, never one you chose
   # → {"ok":true,"status":"joined","network_id":…,"epoch":…,"shares":["openai"]}
   ```

   The joined receipt also names the final set in words — `available here: openai`,
   plus `not available here:` lines beside it: a key the owner's person removed says so
   ("the other device chose not to share it"), while a grant that failed names
   the remedy.

   Point them at the Mesh approvals card (or, without the app, hand them that command)
   and let them answer it. There is deliberately no flag on the `network` tool that
   completes a pairing: the digits both devices derive are the SAME ones, so an agent
   able to answer with the code it just printed would satisfy the very comparison that
   exists to catch a substitution. HOW STRONG THAT IS, honestly: an agent holding only
   the desktop bearer cannot answer a pairing through the app — the desktop route
   refuses any answer the signed app did not attest (403 `pairing_needs_app`, nothing
   spent). The terminal fallback is a same-user path and stays available; the approval
   is the person's, in the app, and there is no tool flag for it — never run the
   fallback yourself. If the user cannot
   read the code, that is the interlock working, not a problem to route around. A wrong
   code is refused with `sas_mismatch` and leaves the ceremony open (the invite is not
   spent).
   The one non-interactive spelling of the PROMPT, `--sas-stdin`, is refused unless
   `LOP_NETWORK_TEST_MODE=1` is set: it is the e2e harness's seam, and setting that
   variable to finish a real pairing would turn the human check into a formality.
   Never set it.

   The `network` tool PARKS a pairing (`action="join"` with `token`) and reports the
   code, the sentence and the window for the user; it has no `confirm` field, so no
   argument combination lets an agent answer a park. The inviter's half
   (`lop network confirm`) is deliberately NOT in that tool either: a full pairing
   always needs one person, and that is the side where their comparison decides.
5. Verify from both sides: `lop network peers --json` must show the other device
   with `reachable: true`, and `lop network ls --json` must agree on the epoch
   and member count. `peers` exits 1 and returns
   `{"ok": false, "code": "relay_unavailable", "message": ...}` when this device's
   relay cannot answer — the message names which relay it was (a stopped one and a
   wedged one are different incidents), so fix that (`lop network start --json`)
   before reading anything into an empty list.
   MEMBERSHIP CONVERGES ON A SCHEDULE, NOT ON A LINK BEING ESTABLISHED. A member
   admitted after this device joined becomes visible without anything being
   restarted and without anyone running a command: a live link is asked for its
   member table again every fifteen to thirty seconds — fifteen while anything is
   moving, thirty once the peer's answers keep matching the table this device
   already holds, and straight back to fifteen the moment one differs — and because
   a table transfers transitively, a device two hops from the newcomer learns it
   within two of those intervals — including on a dial-only machine whose only
   neighbour never holds a link to the newcomer. A peer that accepts the connection
   and then does not answer its table read is skipped after four seconds and asked
   again on the next pass; the walk is serial, so every link after that peer in the
   same pass waits those four seconds too, and a wedged member costs the pass
   seconds rather than nothing. A
   device that has been switched off still shows the table it had when it went down
   until its next contact, and a member that IS reachable is never hidden by that:
   run any of `ls`, `show`, `peers` rather than restarting the relay.
   **Say what the count rests on.** Every member count travels beside a
   `membership` block, and that block is what to read before believing the number:
   `membership.table.answered` is the peers whose table answered, `not_answered`
   names the ones that could not be asked and why, and `complete` is true only when
   EVERY other active member answered. A device with no route to a peer reads
   `complete: false` for as long as that is true — that is the honest answer, not a
   fault — and the human `ls` line carries the short form of it, WITH THE AGE OF
   THE EVIDENCE: `[members verified with 7 of 9 peer(s) (12s ago); NOT verified
   with d_9f8e7d6c5b (nothing is connected to it)]` — the oldest answer's age, and
   every member that did not answer named with its reason — or, when no table came
   back, `[members NOT verified: no table came back in the last read (12s ago) —
   retrying: d_1a2b3c4d5e (nothing is connected to it)]`. The age is when that
   read ran, and "retrying" is the cadence in the reader's words: the next pass,
   not a four-second timer (four seconds is one pull's timeout) — a snapshot, not
   a verdict, since a link is asked again once about fifteen seconds have passed
   since its last answer. `lop network status` asks the relay for a fresh pass
   before it reports (bounded: a pass that does not land within a moment is
   reported with the age it actually has, never dressed up as fresh), so its member
   block answers from a read it asked for rather than from the last cadence tick.
   And a count that NO read has fed yet says `no table read has completed yet —
   retrying` — never the failure's words, which would claim an ask nobody made.
   `--all-peers` refreshes the table before it merges, so an incomplete peer set is
   named rather than silently merged.
6. Tell the user what they now have: a relay this device supervises, an identity
   keypair other networks will address it by, and a member list they can inspect.
   The next section says what the session plane can and cannot do across the mesh.

## Connect a device, make it capable, then offload

The end-to-end path is three phases, and exactly one step in it is not yours:
join the device, make it fully capable, then run work on it. This section is
the ORDER; each phase names the sibling section that carries its detail, so
read that one before you act and come back here for the sequence. Drive every
command with `--json`, because the agent path parses it.

**ONE STEP IN THE WHOLE FLOW IS A PERSON'S, AND IT IS THE PAIRING'S SECOND
PHASE.** Plan around it instead of routing around it: a pairing that
"succeeded" without a human is the exact failure this family is built to
prevent.

### Phase 1 — Join the device

Pair by the sequence in "When the user asks to set it up"; that section is the
ceremony's playbook and it carries the invite file, the code, the window and
the refusal for a mistyped digit. The walkthrough only needs the shape and
where the ordering matters:

1. `lop network status --json` on both devices. Nothing is changed by it, and
   it answers whether a relay and an identity exist at all.
2. `lop network init <name> --json` on the device that should OWN the network.
3. `lop network invite --role drive --json` there, then carry the token
   **file** to the other machine out of band — AirDrop, a shared directory, or
   the user's own terminal. Never into a transcript and never printed here.
   `drive` is right for a device you will only drive; a device you will offload
   WORK to wants `--role admin`, or a narrower grant below.
4. Park the ceremony (`lop network join @<token-file> --park --json`, or the
   `network` tool's `join`), print the code YOU derive and the `sentence`.
5. The human approves it in the app's Mesh approvals on both devices, typing the
   code each OTHER screen shows. You cannot do this step and there is no flag that
   does it for them. Without the app, the person's own terminal fallback is
   `lop network join --confirm <code> --json` (joiner) and `lop network confirm`
   (inviter) — theirs to run, never yours.
6. Verify from both sides: `lop network peers --json` must show the new member
   with `reachable: true`, and `lop network ls --json` must agree on the epoch
   and the member count.

Then widen the member for the work it will do. An invite mints a `drive`
member: list, view, prompt, steer, stop and slash, and nothing wider. The
role-to-capability mapping is in "Reference", and the three acts `drive` may
not perform are named in "Moving a session between devices". Grant on the
device that OWNS the work — the device that will hold a conversation, or run an
unattended session:

```bash
lop network member grant <network> <device-id> move        # may take sessions here
lop network member grant <network> <device-id> delete      # may delete sessions here
lop network member grant <network> <device-id> unattended  # may start unattended sessions here
```

The device is the one a refusal prints or `lop network show <network> --json`
lists, and this verb resolves what that listing shows: a name, a device id, or
an unambiguous TAIL of one. `unattended` is the grant `--yolo` needs, and the
device that would RUN the session is the one that decides it; the rule and the
refusal are in "Who the session on the peer runs as". Pairing with `--role
admin` carries the whole capability vocabulary at once, and the member row —
not the role name — is what says which grant a device actually holds.

**A MEMBER IS NOT NECESSARILY A SESSION PATH.** A device can show in `ls` and
still be unable to hold work, and a device that is unreachable is a `doctor`
question rather than a reason to re-run the listing; both readings are
explained in "When something looks wrong".

### Phase 2 — Make the node capable

Joining makes a device a MEMBER. It does not make it able to COMPLETE offloaded
work, and that gap is the whole of this phase. The verdict is one command:

```bash
lop network ready --peer <device> --json     # every member, when --peer is omitted
```

For work in a particular repository, add `--repository-path <PEER_PATH>` and/or
`--repository-url <CLONE_URL>`. The path belongs to the peer: `~/...` and relative
paths resolve under that peer's home, never the viewer's cwd. Quote `~/...` in
the local shell so that shell does not expand it before the CLI receives it.
A URL alone lets
the existing peer probe derive its destination name. Omitting both names NO
repository: the row then reports `unknown` and says so, rather than answering
about whichever checkout the peer happens to hold (its own install was the old
default, and it made a report about one repository read as another's). This is a
read-only check, not a clone or grant;
when no relay answers, the existing fallback says the peer was not asked and
does not check the viewer's local checkout as a substitute.

Its top-level `ok` is true only when every ADMISSION row and every still-gating
EQUIPMENT row passes. When it is false the payload carries `code: "unhealthy"`
and a `message` naming the failures, and every row carries its own `state`
cell — `ok`, `warn`, `FAIL` or `n/a`. `warn` is equipment that is named and
does NOT hold the verdict, so a `--json` consumer branches on `state` and not
on the bare `ok`, which stays as reported. **DO NOT OFFLOAD ON A `FAIL`, AND DO
NOT READ A `warn` AS ONE.** A row that could not be asked reads as an
unanswered row, never as a pass.

Every failing row carries its exact remedy and the side that runs it, and the
four that hold the verdict are these:

- **operator_authority** — whether anything on that device can allow an
  approval. On THIS machine it is self-installable: `lop operator setup
  --json`, then `lop operator status` for the level reached. On a PEER it is
  the onboarding card: file `lop network approvals request --host <host>
  --user <user> --network <name> --json`, show it
  (`lop network approvals show <id> --json`), let THEM answer
  (`lop network approvals approve <id>`), then run
  `lop network approvals run <id> --json`. Never approve on their behalf —
  and "When something looks wrong" carries the whole flow, including
  `deny`, `withdraw` and the receipts it writes.
- **build** — a node runs ITS build, so update the side named as behind with
  `lop update` on that device and re-check. The row is ADMISSION-class, which
  is why a node behind this one is not "ready, with caveats": the machinery
  and the remedy are in "The build gates the machinery".
- **git_identity** — offloaded work that commits needs an author. The row's
  remedy suggests this device's own `user.name`/`user.email`; set them on the
  peer when the work should commit as someone else. The row also names the GitHub
  credential a push THERE would use — the peer's own copy or a brokered grant from
  the device that shares one — and says so plainly when its build cannot report
  its source, because the two behave differently after a share is revoked.
- **model_credential** — the provider login the node serves or borrows
  (`lop network credentials`), so a session there can reach a model at all.

The MCP rows (`mcp_servers`, `mcp_credential`) and `tooling` are the other way
round: they read `warn`, they are named, and they do NOT hold the verdict,
because the thing that needs a server or a tool refuses at its OWN point of use
rather than failing the device.

- **browser** — would a session on the node get a `browser` tool? Same
  non-gating shape as `tooling`. `warn` not installed: the remedy is `lop
  browser setup --node --authorised-by '<who, when>'` ON the node, which
  installs the node-managed headless browser and so needs the operator's
  authorisation; `warn` installed but unusable (Chrome unit down, daemon down,
  unpaired): `lop browser setup --node --repair --authorised-by '<who, when>'`;
  `n/a` where a user's own browser host (desktop app or extension) serves the
  device, or where the node-managed browser is unsupported (not Linux x86_64,
  not dnf/rpm). Details: `guide://browser` "Headless nodes". Sessions started
  before setup keep their old tool list.

Bring the node's DEFINITIONS and MCP SERVERS across deliberately when a create
will not: `lop network definitions push --peer <id>` (or `--all-peers`) and
`lop network mcp push --peer <id>`. Both reconcile by name and carry no values,
and a create that names a profile or a team pushes what it mentions anyway.
Read what a device holds, and what a mirror still needs, with
`lop network definitions state --json` and `lop network mcp state --json`; the
create-time half and the by-name refusal for a definition that does not resolve
there are in "Who the session on the peer runs as".

Credentials are the fourth leg, and the node may need none of its own:
`lop network credential share <NAME> --with <device>` lends a login short term,
`lop network credential mark <NAME> sync` preselects a stored secret for
devices approved from now on, and `lop secret set <KEY>` puts a key on the
device that must hold it. What is COPIED, what is BROKERED and what never
travels at all is "Credentials on a peer" — read it before promising a login to
anyone.

Anything the node must have on its own disk — a toolchain, a checkout — is NOT
something this phase can deliver; "Toolchains do not travel" names which lanes
that blocks, and why its `tooling` row reads `warn` rather than `FAIL`.

**RE-CHECK AFTER EVERY FIX.** `ready` is a snapshot of what the node holds
now, not a promise about it: a row you repaired a moment ago is only known
repaired when it reads `ok` again.

### Phase 3 — Offload the work

With `ok: true`, the session plane is open. Decide where the work belongs
first, because a session lives on exactly one device.
"Moving a session between devices" names the work that should stay where it
is.

```bash
lop network sessions --all-peers --json     # every peer's sessions, merged
lop network sessions --peer <id> --json     # one device's own catalogue
```

Create the session ON the peer when the work is new:

```bash
lop network sessions --peer <id> --create --name <n> --prompt <p> --json
# → `{ok, session_id, admitted, agent, model, team, duplicate, detail, record}`
#   (the PROMPTED shape: a promptless create carries `warming` and no
#   `agent`/`team`, a create naming a definition adds `definitions`, and
#   `unattended_notice` appears on an implied `--yolo` that fell back): the
#   DEVICE is the `--peer` you passed, NOT a `peer` key; the human receipt
#   says "created on <peer>"
```

The create mints the id on that device, reconciles the definitions it names
(`--profile`, `--team`, `--agent`) onto it first, and says in the receipt what
the session runs as. The flag set is the table and the flag paragraph under it in
"Which device should run this session" (and `--yolo`, in "Who the session on the
peer runs as"); the precedence rule, and the by-name refusal for a profile, team
or agent that does not resolve there, are in "Who the session on the peer runs as".

Then drive the conversation where it lives. Each act takes an id OR a name and
returns the owner's receipt, which names the device that actually acted:

- `--send` delivers a turn and waits for the owner's outcome; `--steer` injects
  into the turn it is already running; `--slash` runs a slash command on that
  device.
- `--peek` is the family's READ and drives nothing — a stored session refuses
  it and names the warm-up rather than starting a runtime nobody is watching.
- `--engage` warms a stored conversation; `--stop` stops the session where it
  lives — a healthy target is ENDED by the plain form even mid-turn, and only a
  target already leaving, or one mid-turn whose socket will not answer, is
  SKIPPED (`outcome: skipped`, rc 1, target left UNTOUCHED), with `--force` the
  way past either; `--archive`/`--unarchive` hide or restore it
  there, and `--delete` is a dry run until `--yes`.

The exact flags, the text-positional rule and the `--stop`/`--force` contract
are the table and the paragraphs in "Which device should run this session".
Inside a session the same acts are one `network` tool call.

To hand an EXISTING conversation over instead of creating one, move it — the
device that will HOLD the conversation issues the move, and there is no push
verb:

```bash
lop sessions move <id> --to <peer> --json         # hand it over; the copy here is retired
lop sessions move <id> --to local --json          # bring it home
lop sessions move <id> --to <peer> --keep --json  # copy it, leave the original running
```

"Moving a session between devices" carries the `move` capability rule, `--wait`
and `--queue` for a conversation whose turn is in flight, and the scheduled
state that does and does not travel with it.

**WHAT A FAILURE LOOKS LIKE.** Branch on `code` and on the receipt's `outcome`,
never on an empty listing or a zero exit alone; the family's vocabulary is in
"Which device should run this session":

- `relay_unavailable` — THIS device's relay could not be asked, so the answer
  says nothing about the peer. Fix it (`lop network start`, or
  `lop network restart` for a wedged relay) before reading anything into it.
- `peer_unreachable` — the relay answered and the NAMED device did not. That is
  a `lop network doctor --json` question, not a retry.
- `session_unknown` — the device answered and holds no such conversation.
- `session_unreachable` — the device accepted the act and its runtime then
  stopped answering inside the time this verb allows, or is running but too busy
  to answer; nothing here changed, and the act was not delivered: retry.
- `turn_not_running` — a `--steer` reached a session with no turn there to
  correct.
- `stop_unreported` / `engage_unreported` / `create_unreported` /
  `slash_unreported` — a receipt arrived without the field it is a receipt for,
  so whether the peer acted is UNKNOWN: restart the relay and ask again rather
  than reading it as a failed act.

**A STOP THAT DID NOT ACT EXITS NON-ZERO**, and a `--send` exits `0` only for a
turn that REACHED its end: read `outcome`, never the code alone. A `skipped`
stop left the target UNTOUCHED — stop it again once the turn ends, or add
`--force` — and `outcome: running` or `queued` is a delivery, not a completion.
"Which device should run this session" carries the full contract.

And the one non-zero exit that is about a person rather than a fault: a parked
pairing whose window closed with nobody answering exits `3` as
`pairing_unanswered`, having joined nothing. Park a fresh ceremony rather than
reusing the invite — the scope of every exit code is in "Reference".

## Reading an artifact from a peer session

A review/evidence citation must carry the source **peer + exact session id +
`scratchpad://<relative-path>` or `attachment:<id>`**. Obtain that tuple from the
source session's reply; a peer's absolute filesystem path is not portable, and
reading its bare scratchpad reference locally would address your own session.
Pull the authorized artifact through the existing CLI, then read the local copy:

```bash
lop network files pull <peer> <sid> scratchpad://review/report.md --json
lop network files pull <peer> <sid> attachment:<id> --json
```

These are templates: substitute the actual peer, session and reported reference;
an attachment id is 32 lowercase hex characters and must be referenced by that
session. Omit `--out` for a verified copy in this device's attachment store. On a
successful receipt (`verified: true`), read its top-level JSON `path` with
`read(path="<returned path>")`; `landed.store` names the store copy too. Preserve
the original peer, session and source reference in citations: the returned local
path is this device's inspection location, not the artifact's origin.

`--out` requests an optional additional copy. A resolved destination inside
Local Operator's config/data directory—including your own session scratchpad
under that directory—is refused as `out_invalid`, even with `--force`. Use the
store-only form above; do not direct `--out` into session data.

**No new authority or bypass.** This recipe does not grant access to arbitrary
remote paths or other sessions' attachments. `BLOCKED by guardrail` remains
final for the same effect on the same targets: report it. Never pull, copy or
import the blocked material through another path, tool or peer to reroute the
refusal.

## Who the session on the peer runs as

A create on a peer can name the agent PROFILE it runs as or the TEAM it manages,
and it may also name a legacy agent (`--agent NAME` / `--agent-id ID`) whose model
and hosting that device will use. A profile and a team cannot both be named: a team
owns the session's agent slot (the same rule `lop exec` refuses that pair with), so
`--profile` beside `--team` is refused — by the creating device before anything is
sent, and by the owning device in the same sentence if it arrives anyway (the
creating device names the team's manager only when it holds that team; otherwise
it says `its manager is the speaker`) — and no session is made. An `--agent` row
beside a team is refused when that row's instructions are attachable (a role or a
specialist) — the creating device refuses it too when it holds that row, and the
owning device refuses it in every case; a routing-only legacy row beside a team is
allowed, and — when a first prompt is sent — the receipt says routing-only.

The definitions travel with the create:
`lop network sessions --peer <id> --create --profile reviewer`
reconciles the named definitions onto that device FIRST (idempotent, by name, only
what the frame mentions), so this works against a device that has never seen them —
including a bare install that was paired a minute ago.

Use `lop network definitions push [--peer <id>|--all-peers]` to bring a peer up to
date deliberately, and `lop network definitions state` to see what THIS device holds
and what it mirrored from elsewhere (agents and teams are configuration and are never
secret; a row whose text looks like a credential is withheld and named rather than
sent, and a definition is refused on arrival for the same reason).

The same deliberate half exists for MCP servers, and an offload usually needs it: a
workload that assumed a GitLab or Linear server finds none on a freshly paired peer.
`lop network mcp push [--peer <id>|--all-peers]` reconciles this device's user-scope
MCP servers onto a peer (the mesh-definitions cadence also carries them after pairing,
so a device converges on its own), and `lop network mcp state` shows what THIS device
holds and which keys a mirror still needs. **The push itself carries no values**: `env` and
`headers` move as `${NAME}` references and per-key state (a literal value stays on
the device that wrote it), an OAuth server re-registers on the peer instead of
copying its client secret, and a mirrored server whose key the peer's store lacks is
NOT hidden — it refuses at connect, by name. The key reaches that device one of two
ways: `lop secret set <KEY>` on the device that runs it, or a COPY from the owner (a
secret a pushed bundle declares as `ref:<NAME>` is preselected when the device is
approved, `lop network credential mark <NAME> sync` preselects any other for later
approvals, and a device already approved takes it with `lop network credential
share <NAME> --with <device>`; see "Credentials on a peer"). A row whose text looks like
a credential is withheld and
named rather than sent, on both ends.

WHAT A PEER MAY AND MAY NOT BE ASKED FOR, and each is refused in words rather than
quietly dropped:

- **A name that does not resolve there is refused BY NAME**, never run as the default
  agent — a session that runs the wrong thing under the right name is invisible to the
  user. The sentence names the missing name and the remedy (`definitions push`), and
  it is the PEER's own sentence, with this side's push failure appended if there was
  one.
- **`--yolo` needs an `unattended` grant, and the device that would RUN the session
  decides**: its operator makes that one grant for the asking member, in the Mesh tab
  on that device (the "approve setup for <device>" path; `lop network member grant
  <network> <device-id> unattended` from a shell). With the grant, a create starts
  unattended — and so does a move of a session that runs unattended here. Without it,
  an EXPLICIT `--yolo` is refused with the remedy named, while a create whose origin
  merely has `tool_approval_mode: auto` does not dead-end: it falls back to an ATTENDED
  session that asks for approvals on that device (answer its card from an attached
  viewer, or a device its operator has granted `approve`) and carries a notice about
  the grant — which covers future sends from this device and does not quiet a
  conversation that already started attended.
- **A profile's instructions are applied when it is a role, a specialist or a package
  seed.** A legacy chat agent's own prompt is deliberately not attachable (that is the
  product's rule, not the mesh's), so such a session runs its OWN instructions on that
  agent's model — and the receipt says exactly that instead of implying the whole row
  arrived.
- **A pinned model outranks `--model`**, which is this product's precedence on a local
  create too (agent > flag > config). The receipt says the requested model was not
  applied and names what pinned it: the profile on its own, or — when the `--agent` row
  carries both its own hosting and its own model — the row, whose routing then outranks
  the profile's own model (a row carrying only one of the two keeps the profile's pin,
  or takes the pin as a half when the profile pins nothing).
- **An edited copy is never overwritten.** Each device remembers what it mirrored; if
  the local copy has been edited since, a later push REFUSES that row by name (`the
  copy of that name here has local edits`) and leaves the edit alone. A row this device
  authored itself is refused the same way.

## Which device should run this session

A session can be listed, created, warmed, stopped, archived or deleted ON a peer
over a paired mesh. From a shell:

| Command | Effect |
|---|---|
| `lop network sessions --all-peers --json` | every peer's sessions, merged; each row names the device holding it |
| `lop network sessions --peer <id\|name> --json` | one device's own catalogue |
| `lop sessions --peer <id\|name>` / `--all-peers` | the same rows through the ordinary session list |
| `lop network sessions --peer <id> --create --name <n> [--prompt <p>] [--profile <role>] [--agent <name>] [--team <name>] (not --profile with --team) [--effort <level>]` | create the session ON the peer, which mints its id |
| `lop network sessions --peer <id> --engage <session>` | warm a stored session on the peer |
| `lop network sessions --peer <id> --stop <session>` | stop it where it lives |
| `lop network sessions --peer <id> --stop <session> --force` | the same stop, past a SKIP — a target already leaving, or a mid-turn one whose socket will not answer — it WAITS for the owner's ladder to resolve, which can be minutes (see below) |
| `lop network sessions --peer <id> --archive <session>` | hide it on the device that holds it |
| `lop network sessions --peer <id> --unarchive <session>` | restore it there |
| `lop network sessions --peer <id> --delete <session> [--yes]` | delete it where it lives — a dry run until `--yes` |
| `lop network sessions --peer <id> --send <session> <text>` | deliver a TURN to a conversation that is already there, and wait for its outcome |
| `lop network sessions --peer <id> --steer <session> <text>` | inject into the turn that session is running there |
| `lop network sessions --peer <id> --slash <session> /<command> [args]` | run a slash command in that session, ON its device |
| `lop network sessions --peer <id> --peek <session> [--steps N]` | read the newest N steps of that conversation's history, as its own viewer holds them (default 12, max 50; live sessions only) |

A PILOT VERB TARGETS AN ID **OR A NAME** on that device: an exact id or
conversation name wins, then a case-insensitive substring of the name or id; an
ambiguous name is refused with the candidate rows rather than guessed. `--stop`
and `--engage` accept the same spellings.

`--peek` IS THE FAMILY'S READ, and it drives nothing: the newest `--steps` rows
of the conversation's history where it lives, each clipped, and nothing is
written to the peer. It reads LIVE sessions only — a stored one REFUSES and
names the warm-up (`--engage`) rather than starting a runtime on a device nobody
is watching — and it takes no text.

INSIDE A SESSION the same acts are one tool call: the `network` tool's `sessions`
action carries `send`/`steer`/`slash` (a session id or name) with `text`, and
returns the owner's receipt — for `--send`, the `reply` field is the owner's
answer.

THE DRIVING PILOT VERBS DRIVE A CONVERSATION THAT ALREADY EXISTS (`--create` is
the one that starts a new one, and `--peek` is the one that only reads). They open
the same viewer the TUI's sidebar pick and `lop
--resume <a peer's id>` open, so what they act on is the OWNER's runtime: a routed
slash changes the peer's own record (a rename is visible in that device's listing),
and `--send` waits for the owner's terminal turn outcome rather than returning on
admission. The text is the positional — or stdin, for a body with newlines in it —
and, like every verb here, the tail may also be typed as `/network sessions …` from
inside a session. `--send` exits 0 only for a turn that REACHED its end; a turn that
failed there, is still running, or was queued for a retiring runtime exits 1 with
`outcome` naming which (`failed`, `running`, `queued`) so a script cannot read a
delivery as a completion.

THE INBOUND LEG IS PROMPT ADMISSION, NOT A SECOND WIRE OP: a send from another
device is delivered through the owner's own prompt admission (the
attached-viewer path, `viewer.prompt_and_wait`); the owner decides prompt vs
steer exactly as it does for a local composer; there is no separate inbound
wire op.

THE TEXT IS WHAT FOLLOWS THE LAST FLAG THIS COMMAND READS, taken as-is to the end
of the command line. A prompt that talks about flags is delivered whole —
`--send <session> check the --name field` sends those five words — because nothing
after the first plain word is re-read as a flag. The boundary is the parser's own
and it is worth knowing exactly: **a token that IS one of this command's flags is
still that flag**, so `--send <session> --json is the field` delivers `is the field`
with JSON output on, and this command's own flags therefore go BEFORE the session
id. `--` is the separator for text that starts with a dash, in either direction
(`--send <session> -- --json is the field I mean`), and a flag that only describes a
NEW session — `--model`, `--hosting`, `--run-in`, `--name`, `--cwd`, `--prompt`,
`--profile`, `--team`, `--effort`, `--agent`, `--agent-name`, `--agent-id` — is
**refused** when an act is present rather than accepted and dropped, which was the
other way words went missing here (review round 2, MINOR-1).

EVERY SUCCESS RECEIPT NAMES THE DEVICE THE ACT RAN ON, and `--peer` is not that
name — the session id is what routes the act, so the receipt answers from the
session's own row and costs no extra read. `peer` is therefore the device
(`cloud-node-1`), not whatever `--peer` was typed; when the two disagree, the
caller's own word is carried beside it as `peer_named` and the human run says so in
a line of its own. A receipt you can trust to name the machine that did the work is
the point: before this, `--peer no-such-device --send <id> hello` answered
`peer: no-such-device` with exit 0 while the turn really ran elsewhere.

EVERY REFUSAL NAMES THE COMPONENT THAT CAUSED IT, so read the `code` before
acting on one (QA round 5, Q-R5-1):

- `relay_unavailable` — **this** device's relay could not be asked: it is not
  running, or it is running and wedged (the message names which, from its own
  record). The sibling `lop network peers` has always refused this way, and
  `sessions --peer` / `--all-peers` refuse in the SAME words rather than answering
  an empty list. Remedy: `lop network start`, or `lop network restart` for a wedged
  relay. An empty list from either listing means "asked, and nothing is held" —
  never "could not ask".
- `relay_refused` — the relay answered and declined; its sentence is the relay's
  own.
- `peer_unreachable` — the relay ANSWERED, and the DEVICE NAMED is the reason: it
  is not in the network, or it is in it and did not answer. An unreachable peer is a
  `doctor` question and not an error to retry (`lop network doctor --json`).
- `stop_unreported` / `engage_unreported` / `create_unreported` / `slash_unreported`
  — a receipt arrived without the field it is a receipt for, so whether the peer
  acted is UNKNOWN: restart the relay and ask again, and do not read the answer as a
  failure of the act. `slash_unreported` is the routed-slash case: the owner's
  `SlashResult` is `kind`/`text`/`style`/`data`, and one whose `style` this build
  does not know (including a receipt with no `style` at all, which used to read as
  success) cannot be read as an outcome.
- `turn_not_running` — a `--steer` reached a session that is not running a turn
  there, so there was nothing for it to correct. The sentence names the two ways
  forward (`--send` to start a turn, `--slash` to change the session); nothing was
  written to the peer.
- `session_unknown` — the named device ANSWERED and holds no such conversation (its
  own listing is the sentence's second half). Distinct from `peer_unreachable` on
  purpose: one means "ask again when it is back", the other means "that id is not
  there".
- `session_unreachable` — the peer accepted the act and then its runtime stopped
  answering WITHIN THE TIME THIS VERB ALLOWS: a bind that ran out of its own budget
  (that runtime may be starting, or wedged), the act as a whole running out of
  `PILOT_ACT_TIMEOUT_S`, or a runtime that is ALIVE and too busy to answer. The
  sentence states that the act was not delivered before asking you to re-run the
  command. An explicit connection refusal keeps the runtime's own reason, not an
  invented timed load diagnosis. If the other device answers that it could not
  reach or start this session's runtime, that is also `session_unreachable`:
  the reason is shown and the next step is to re-run the command, not diagnose a
  device that already answered.

  A connection that goes quiet after it is accepted is different. The session's
  initial state may have been lost in transit, or nothing may have answered after
  it. Neither proves the runtime is busy. This is `peer_unreachable`; the sentence
  says the act was not delivered and points to `lop network doctor --peer <peer>`
  to distinguish a lost connection from a stopped runtime. It does not claim no
  session was reached. A dial that produced NO stream at all remains
  `peer_unreachable` (or `relay_unavailable` with no local relay), even when the
  rung that noticed was the bind.
- `session_ambiguous` — the named device ANSWERED and holds SEVERAL conversations
  the target matches (a conversation name is not unique by design): the sentence
  lists the candidate rows with the id each is retypeable as, and NOTHING was sent.
- `session_stored` — a `--peek` reached a conversation that is not running on its
  device. A read never starts a runtime there: the sentence names the route that
  warms it (`--engage`, or `sessions` op='resume' in a tool call), and nothing on
  the peer was changed.

`--all-peers` merges the rows it could read and NAMES the peers it could not
(`<device>: unreachable (<reason>)` on stderr), so a partial listing is never
mistaken for a complete one.

A STOP THAT DID NOT ACT EXITS NON-ZERO. `--stop` answers `{"ok": true}` with rc 0
only for an outcome that ENDED the target: `stopped`, `killed`, `already-gone`, or
`not_running` (which is itself the answer to "did it stop"). A HEALTHY target is
ended by the plain form even mid-turn — the ladder asks its socket FIRST, a stop
the user asked for is one they want, and that turn goes with it. The skip covers
two states: a target already leaving and not stalled (finishing its turn after a
signal or for a replaced build), which is checked before the socket is asked, and
one mid-turn whose own socket will not answer. That second one is `{"ok": false,
"outcome": "skipped", "rung": "busy"}` with rc 1, a sentence naming both ways
forward, and the target LEFT UNTOUCHED — stop it again once the turn ends, or add
`--force`. The same rule covers `refused`, where the owner could not prove the
process it would signal was the one it recorded. The `outcome` word is what says
which happened; rc alone does not.

A FORCED STOP CAN TAKE MINUTES, and the wait is the owner's own ladder, not a
hang. `--force` against a target that will not answer its socket signals it and
then waits out the owner's SIGTERM grace: the rung cannot tell "draining
politely" from "wedged" while the socket is silent, so it is deliberately as
long as the `lop stop --force` you would run on the owner's own machine (about
two to three minutes). THIS SIDE WAITS IT OUT, because the alternative is what a
previous round shipped and QA measured: the signal landing while the caller was
told `peer_unreachable` with no outcome, no rung and no pid. So read the answer
that arrives — it names the rung that actually acted (`sigterm` or `sigkill`) and
`ok: true` with rc 0 — rather than interrupting the command and assuming it
failed. `--force` on a target whose socket does answer is unaffected and returns
in about a second.

MOVING A SESSION **IS** IN THIS BUILD. `lop sessions move <id> --to <peer>|local`
moves a conversation between devices, `--keep` copies it instead of moving it, and
the TUI's `/move <id> --to <peer|local> [--keep]` is the same act from inside a
session — see "Moving a session between devices". They are named here because this
paragraph used to list them as unbuilt while they worked, and a guide that tells an
agent a working verb does not exist is the same defect in the other direction.

WHAT IS **NOT** IN THIS BUILD, although the design names it: `lop exec --peer` and
`lop send --peer`. Do not retry those two hoping for a different answer: `--peer`
is a flag on `lop sessions` and on `lop network sessions`, never on `exec` or
`send`. **`/new remote <peer> [prompt]` IS in this build** (see "Which device
should run this session"): it creates, lists, warms and stops a session on a peer.
**Id-or-name targets and `--peek` ARE in this build too** (see the session-plane
table above): a pilot verb, `--stop` and `--engage` take an id or a name, and a
peek reads a live conversation's newest steps where it lives — a stored session
refuses and names the warm-up rather than starting a runtime.
Credentials are brokered too (next section): `lop network credential share` lends
a short-lived token from the device that owns the login, so a session on a peer no
longer needs its own login for that provider — `kimi` is the one provider that can
never be lent.

DIAL-ONLY DEVICES. A machine with no inbound path (behind NAT, or
`network.listen_address: 127.0.0.1`) can reach a peer but cannot be reached by
one. That is a supported configuration, not a fault, and the rule is symmetric:
whichever side can dial forms the link, and the link is then bidirectional. So a
peer's listing works from the dial-only side, and a session on the dial-only
device is best created from there. `lop network peers --json` says which kind each
member is, with the reason in `reason`: `no_endpoint` means that member never
declared an address (admitted by an older build), a single `connect_failed:*`
means nothing answered at any address it declared, `unreachable: <address>
<why>; …` names every address it declared and what each one did (a member often
has one address that is a black hole from where you are and one that answers),
and `not_attempted:` means nothing was dialled at all — the listing gave up
before this member's turn rather than claiming anything about it.
`handshake_refused:*` means the peer ACCEPTED the connection and then closed it
during the handshake: that is what a REFUSAL looks like on this wire, because the
protocol never explains one (an open port that answers "that token is not mine"
would let a stranger enumerate what is real). The suffix keeps what was observed —
`ConnectionError` is a close, `TimeoutError` is a peer that never answered — and
`lop network ls`/`doctor` say the interpretation: the network is marked
`[refused_by_peers]` and `doctor` carries a `membership` check naming the states
that look like this (this device was removed, the network was marked untrusted
after a panic, or this device's epoch is behind). A device with
several addresses is probed at ALL of them at once, so the order its row happens
to list them in cannot decide whether it looks reachable. `lop network doctor
--json` reports the same per link, one row per address plus the handshake, and
its top-level `ok` is FALSE whenever any check in its own array is false.

## Moving a session between devices

A conversation moves with its own id and its transcript:

```bash
lop sessions move <id> --to <peer>          # hand it to that device; the copy HERE is retired
lop sessions move <id> --to local           # bring a remote conversation home to this device
lop sessions move <id> --to <peer> --keep   # copy it and leave the original running
```

THE DIRECTION IS THE PROTOCOL: the device that will HOLD the conversation issues
the move, so `--to <peer>` is this device asking the peer to pull and `--to local`
is this device pulling. There is no push verb.

RECEIVING A CONVERSATION IS ITS OWN CAPABILITY, AND `drive` DOES NOT HAVE IT. The
peer must hold `move` ON THE DEVICE THAT HOLDS THE WORK, or the move is refused
before anything is copied — `code: not_authorised`, naming the peer and the remedy.
A `--role drive` device (what the setup above mints, and the right default for a
laptop you only want to prompt from) may list, view, prompt, steer, stop and slash;
taking ownership of a conversation, deleting one on a peer and borrowing a login
are the three it may not. Grant one of them, on the device that owns the work:

```bash
lop network member grant <network> <device-id> move     # may take sessions from here
lop network member grant <network> <device-id> delete   # may delete sessions here
```

or pair that device with `--role admin`. The device is the one the refusal
prints — a name, a device id, or an unambiguous TAIL of one all resolve here.
Read the `code` before retrying:
the identical move succeeds unchanged once the grant is in place, and re-pairing to
"fix" it burns the device id instead.

THE DEFAULT IS A MOVE, NOT A COPY. Without `--keep` the conversation keeps its id
and the copy on the device it left is deleted once the handoff commits — which is
what a recall (`--to local`) means: the conversation comes home and is removed on
the remote rather than left behind as a second divergent transcript. `--keep`
forks instead: the destination mints a NEW id, copies the transcript, and leaves
the source running untouched, with the copy's origin recorded as a fork; the two
transcripts diverge from there.

WHAT TRAVELS OF A SESSION'S SCHEDULED STATE. A wake travels with the conversation,
and the destination installs and starts its wake supervisor for it as part of the
move — the receipt confirms it ("supervisor running on <device>") — so the schedule
fires there with nothing open; if that device cannot run a supervisor, the receipt
says so in one line and names the fix to run ON THAT DEVICE (`lop wake install`),
so the right machine gets repaired. **Monitor state does not travel with a move**: a
monitor's counters and snapshots are device-local observations, so their checks
start fresh on the destination and the move itself never fires an alert. Watch the
receipt's `carry` block on `--json` for both halves.

OTHER FLAGS. `--wait [SECONDS]` re-checks a conversation whose turn is in flight
every five seconds, up to the design's thirty minutes (a bare `--wait`). A session
with a turn in flight is otherwise REFUSED rather than interrupted, and the refusal
changes nothing. `--queue` is the alternative to waiting, for exactly the sessions
a plain move refuses: an attached-or-busy conversation records a durable intent on
the source (`queued`), which runs the move itself at the conversation's next safe
point and tells attached windows first (`move_pending`) so they can follow or be
disconnected. `--json` reports the record in `queue` with its phase (`queued`,
`finishing`, `paused`, `copying`, `resumed`); cancel before it starts with
`lop sessions move --cancel-queued <id>` (from `paused` on it is too late — the
runtime owns the outcome). `--from-replica` recovers THIS device's last synced copy
of a conversation as a NEW session — the path when the device that held it is gone;
`lop sessions sync <id>` is what keeps that copy fresh.

IN THE TUI the same act is `/move [<id>] --to <peer|local> [--keep] [--queue]`: it
runs the CLI and renders its phase transcript or the queue's receipt. **TWO
DIFFERENT THINGS ANSWER TO `/move`**
and they must not be confused: bare `/move` opens the working-directory picker and
`/move <path>` moves the SESSION'S DIRECTORY, both frontend-local. The mobility
form is discriminated by `--to` and by nothing else (`mesh-ui.md` §1.7 — an id can
look like a directory name and a directory name like an id, so the first token
never decides). That surface takes `--keep` and `--queue` and no other flag: there
is no `--wait` there (the refusal names the shell route for it), and the queue is
how an attached-or-busy conversation moves from the composer. Moving the session
you are IN leaves it first, because a move cannot retire a runtime this terminal is
attached to.

WHAT MOBILITY IS NOT. The desktop app has no mesh surface yet (`mesh-ui.md` §2 is
`local-operator-ui`'s). And the design's rule still holds: a session with a strong
local dependency (a repository that exists only on this machine, an attached
browser, a terminal the user is watching) should stay where it is — mobility is
for work that follows the person, not for work that follows the machine.

## Credentials on a peer

Credentials are brokered by default, and TWO CLASSES ARE COPIED (the provisioning
design, `mesh-consent-provisioning.md` §2.1): rows of kind `api-key-static` (a
provider API key you signed in with) and rows whose key starts `secret:` (kind
`store-secret`: anything in the `lop secret` store, a `GITHUB_TOKEN` among them —
except the provider-owned `LOP_PROVIDER_*` rows, which are never offered). The
GitHub token (`secret:GITHUB_TOKEN`) is copied only when it passes the same
limited-token check as a lend; any other token there is refused by name, and a copy
of one delivered earlier is removed at the next sync. A GitHub OAuth token (`gho_`,
the kind a `gh` login holds) is not copied under any name when it can be read in the
secret's value or description: as plain text, percent-encoded, behind JSON escapes, or
in base64 (a `Basic` header or a Docker config, for example). For push and PRs share
`github` instead; the copy is for an MCP server that declares
`ref:GITHUB_TOKEN`. What
arrives is that device's OWN material, and where it rests depends on the class.
A `store-secret` copy is re-sealed into the device's own encrypted store under its
own master key: never plaintext, never the owner's key. An `api-key-static` copy is
the same row a local sign-in would write, in that device's 0600 `auth.db` — the
login's at-rest protection, not the store's. The `github` credential itself is
brokered, never copied: a `GITHUB_TOKEN` marked `sync` puts that token on the device as
an ordinary secret, while sharing `github` lends it as a short-lived grant (the GitHub
section below). For everything else the old rule stands: never copy a token
or a key by hand, never run a login on a peer, and never "fix" an expiry by
re-authenticating for someone else — a refresh is requested from the device that
owns the credential, which lends a short-lived access token and never its refresh
token (`lop network credential share|revoke`, `lop network credentials`).

WHICH store secrets are copied is a standing selection, not a per-share decision.
`lop network credential mark <NAME> sync` marks a secret for devices approved FROM NOW
ON: the approval preselects it. The mark writes no grant of its own, so an approved
device that is not yet sharing it needs
`lop network credential share <NAME> --with <device>`. `... mark <NAME> local-only`
keeps it here and ends the copies this device can still reach (the ceiling, below);
`... mark <NAME> default` clears the mark. An UNMARKED secret is preselected only when
the pushed bundles declare it (`ref:<NAME>`); otherwise the pairing screens' share list
(above) shows it as `not offered` and it is not copied. That list can only REDUCE, never
add, so a `not offered` secret reaches a device by being marked `sync` before the
approval, or by `credential share` after it.

A standing permission to borrow your FUTURE sign-ins is authored, not assumed. For ONE
native OAuth provider and ONE account (never a copy of the login, never GitHub, MCP,
device-bound or static-key credentials): `lop network credential inherit <provider> --to
<device> [--account A] [--org O] --request-approval` files the card (an agent may do
this; it cannot approve on its own authority), the operator answers it with `lop network
approvals approve <id>` on the command line — the account, recipient, key fingerprint and
duration are printed BEFORE the signature — and `... --approval <id>` records it. The permission lasts UNTIL
REVOKED (`credential revoke <provider> --from <device>`); the one-hour figure on the card
is only how long the request stays answerable. It needs `broker_credential` on both member
rows and does not grant it: a missing one is refused with the exact `member grant` remedy
and nothing is changed. `... --status` reports PERMISSION from this device's disk
(`no-consent`, `awaiting-approval`, `approved-not-applied`, `ready`, `notready:<why>`,
`withdrawn`, `not-applicable`), never whether the recipient holds a working login now;
with no permission, read-only offload still works and only work that needs that login
fails with an authentication gap. A signed-in different account is `notready:scope_mismatch`
until the approved account signs in again. The desktop app cannot yet state what this
signs, so it refuses to approve it and names the exact command; deny stays available.
"Cannot approve" is only as strong as the operator key: with a presence-gated key (Secure
Enclave / Touch ID) every approval needs the human's gesture, but a `file-only` key is readable
by any process running as the same user, so there an agent on this machine CAN run the approve
command itself. `lop operator status` reports which level this machine has.

Un-approving a device (`lop network member rm`) and `credential revoke` each END the
copies they can reach: a reachable device deletes its copy and confirms, and the
receipt says so; a device that is unreachable at that instant keeps its copy — and
the receipt says THAT too, because a removed member is never contacted again. A
receipt reports what the owner's ledger holds: "no copy ... is recorded" means no
confirmation arrived, not that nothing is there. Every `member rm` ending, and
`credential revoke` on a stored secret, closes with the same two lines, because the
ceiling holds regardless: "This ends the copies the owner can still reach. A copy that
has left the owner's control can only be ended by rotating the secret at its source."
`credential revoke` on a provider API key closes with its own sentence for the same
fact: a copy of that key taken out of the device never expires, so the key is rotated
at the provider.

Provider logins are shareable by name (except device-bound ones such as kimi),
and the ledger lists them beside the MCP servers: `lop network credentials`
shows a row per provider login this device holds — e.g.
`radient  oauth-rotating  login held`, with the share command right beside it —
and a peer that borrows one runs the call as that account — including
publishing and deleting agents and teams — without any login of its own. The
Radient organization login is person-scoped: share it only to your own paired
devices. If the borrowing device points at a local or staging hub, set
`RADIENT_ORG_ALLOW_NONCANONICAL_BASE=1` on that device: the check runs where
the request is sent, so setting it on the owner does nothing.

An already-granted borrower can explicitly ask its credential owner to refresh:
`lop network credential refresh <provider> --json`, run ON THE BORROWER. This uses
the existing broker grant request with `force_refresh=true`; only an admin device
may force a refresh, and the owner still checks the existing share. It cannot
create or restore a grant, change the account/scope/destination, or perform an
interactive sign-in for the owner. Owner refusal codes (including
`not_authorised` and `interactive_required`) remain refusal codes; a successful
receipt contains no access or refresh material. Ordinary requests still resolve
the owner automatically, so this is an explicit repair action, not something to
run after every authentication failure. Readiness offers the command for an
expired selected-model grant only when the observer and the borrowing peer are
both known admins. Run it on that borrowing peer: an observer's admin authority
does not travel with the command or authorize a drive/read peer to force refresh.
For other or unknown borrower roles, readiness retains the normal next-request
recovery guidance and does not offer the explicit force-refresh command.

A granted share is learned by PULLING, never pushed. The owner's document changes
when `lop network credential share` runs there; this device reads it on its next
`lop network credentials`, and a key it has not read yet is a key it has never
heard of — so the provider reports `No API key configured for provider '…'`
rather than the refusal that names the owner. When a peer's operator has just
shared something and it still looks absent, run `lop network credentials` before
asking them to share it again.

A SHARE IS ALSO WIRED IN WHEN A SESSION STARTS, and that is the second reason the
same sentence can appear while the share is right there in the listing: a session
that was already running when the device's FIRST borrowable share arrived was
built while this device had nothing to borrow, so it runs without the brokering
rung for its whole life — no pull in it will ever make that key usable, and the
remedy is to start a new session (or restart that one). A session started after
the share brokers normally, and a session that was already brokering picks up a
newly shared key on the next pull without a restart. `lop network credentials`
says `note: '…' is now available to borrow on this device…` when a pull makes a
key newly borrowable, because that is the moment the distinction matters.

Brokering needs a link the BORROWER opens: the session's device dials the device
that owns the credential and runs `net_broker` over it. An owner behind NAT with
no reverse path to it — the laptop that owns the key, reached from a cloud peer —
is therefore the topology this does not survive on its own, and it does not
report itself as a link failure: with the key present in this device's document
the borrow says `No credential for '…' is reachable: <owner> owns it and was last
seen …`, and without it, the unconfigured-provider sentence above. Neither is a
broken login, and re-authenticating does not change either.
`lop network doctor --json` on the borrower is what names the endpoint and why it
did not answer.

An MCP login that has died on the owner is refused `interactive_required`, and
the fix is an interactive sign-in THERE — the one repair a borrower cannot run
for the owner. The owner's own surfaces carry the notice: `lop network doctor
--json` (and the `/network` panel) shows a `credential_repair` row naming the
login to run; it clears by itself once the next borrow succeeds.

Revocation is not instant, and an incident response must not assume it is.
`credential revoke` refuses new borrows at once; a grant already lent is dropped
by the borrower within `network.credentials.grant_ttl_s` (900 s by default); and
an OAuth bearer copied out of the borrower stays valid at the provider until the
token itself expires — to end it now, sign the account out at the provider. A
shared static API key never expires, so a copy of one lives until the key is
rotated at the provider; rotating it is the only way to end it.

### GitHub push and PR-write (the `github` credential)

Push and PR-write through the mesh ride a **limited** GitHub credential the owner
holds, brokered like any other credential — and like every credential here, the
DEVICE is the trust unit: while the share stands, **any process or session on the
borrowing device (same user) can use it**, because there is no per-session secret
on a node for the design to bound.

**The source ladder** (strongest first; checked on the owner for each new
borrow, so a token rotation needs no gesture on the node):

1. **A GitHub App**, if one is configured — the strongest route, and the only
   one GitHub-side narrowing and per-token revocation apply to (setup below).
2. **A limited token**: a GitHub **fine-grained personal access token** saved in
   the owner's secret store as `GITHUB_TOKEN`. Create it for just the repositories
   to lend, with **Contents** and **Pull requests** set to read and write and an
   expiry (the refusal text and `lop network credentials` print a link with the
   form filled in), then run `lop secret set GITHUB_TOKEN` on the owner and paste
   it. To replace one, run `lop secret update GITHUB_TOKEN`. It can be revoked at
   GitHub on its own, without touching anything else.

**The owner's `gh` CLI login is never lent.** It covers the whole account, so a
device that has only a `gh` login refuses each borrow and names the step above.
The owner's own use of `gh` on that device does not change. This holds for a
share that was already in place too: the borrower gets the refusal at its next
borrow or renewal, and stops using what it held.

**The owner checks the token before lending it.** It must have GitHub's
fine-grained prefix, and GitHub's own answer about it must carry no OAuth scopes.
A classic token, an OAuth token or any other kind is refused
(`github_token_not_limited`), and so is one GitHub no longer accepts
(`github_token_unusable`). If GitHub can't be reached or its answer doesn't settle
the question, nothing is lent (`github_token_unverified`) and the borrower can try
again shortly. A confirmed token is remembered in memory for 5 minutes, so a burst
of borrows makes one check; a changed token is always checked again, and revoke
and panic forget the confirmation.

**When the token expires.** `lop network credentials` and `lop network ready` show
which kind is lent and the token's expiry date, on the owner and on the borrower.
They warn from 14 days before the date, say so once it has passed, and say when a
token has no expiry date. The owner's date is the one GitHub gave at the last
check, so a token nobody has borrowed or shared yet reads as not checked.

The source lookup has a dedicated, single-flight worker, so unrelated provider/MCP
work cannot queue ahead of it. It is bounded at 12 seconds, above the 10-second
limit of one GitHub call. This is a caller bound, including designation enumeration:
a slow cold listing may outlast it, but the ONE worker finishes warming the
existing enumeration cache; callers never spawn replacements or wait indefinitely.
A GitHub lookup/budget timeout travels as `rate_limited` plus `reason: owner_busy`,
so older borrowers keep their held grant. Upgraded borrowers show `owner_busy`
and honest timeout copy, not a claim that too many requests arrived. Other
families retain their existing codes. GitHub borrowing and explicit `credential
refresh github` retry **once**, after 250 ms. Ordinary GitHub borrowing allows at
least 14 seconds per control ask; explicit refresh retains its existing 75-second
window because App minting is outside the bounded source lane. An ordinary borrow
may instead use its **still-current permission lease** during proactive refresh;
an expired lease, answered deny, revoke, panic or forced refresh never gets that
fallback. This is not a new offline lease or refresh authority.

**Which repositories a share lends for — by default, every one the owner's
credential can push to.** Before a hand-picked list has been lent (or after the
explicit return to the default below), the owner ENUMERATES: for a
token, every repository it can push to (`GET /user/repos`, owned, collaborator and
organization-member, keeping push access); for an App, every
repository the installation covers. It is always an explicit list — shown on
the share receipt, in readiness, and carried on every grant — never "all
repositories":

- `lop network credential github repos` prints every repository a share lends
  for and says where the list came from — every repository this device's
  GitHub login can push to (with how long ago it was listed), the list you
  chose by hand, or, when GitHub can't be reached, the list fetched earlier
  (with its age) — then the opted-out repositories by name. `--refresh` asks
  GitHub again now; `--json` carries the same list with an `origin` field
  (`enumerated`, `explicit`, `last_good`, `unavailable`).
- **Opt one out:** `lop network credential github exclude <owner/repo>` (back
  in: `… include <owner/repo>`). The reply names what changed and every
  repository still opted out. A name that isn't in the current list is kept
  anyway, with a "check the spelling" warning, so a repository the login gains
  later arrives already opted out. It is stored as
  `network.credentials.github.excluded` on the owner, and devices you share
  with lose push to it the next time they fetch the credential — within the
  grant window (`network.credentials.grant_ttl_s`, 15 min by default): the owner
  re-reads the opt-outs on every grant and the grant carries the narrowed list.
- **The list is cached for 6 hours** and fetched again at every `credential
  share github`, on `repos --refresh`, and on the first borrow after the 6 h
  bound. A repository the owner gains reaches borrowers within that bound (at
  once with a refresh); one the owner loses push to is refused by GitHub
  whatever the list says. If GitHub can't be reached, the list fetched earlier
  keeps serving, and `repos` and readiness say how old it is; with no earlier
  list, a borrow is refused by name. Nothing ever widens to "everything".
- **A hand-picked list still wins:** set the GitHub repositories setting
  (`network.credentials.github.repositories`; search it in `/settings`,
  `owner/repo` entries) and only those are lent, minus any opt-outs; nothing is
  fetched from GitHub.
- **Clear means refuse-all, not return to the default.** After lending a
  hand-picked list, clearing it in `/settings` (including deleting its config
  key) keeps a device-local clear fence: borrowers receive an empty list and
  cannot push. `repos --refresh` does not remove that fence. To explicitly
  return to every pushable repository minus opt-outs, run
  `lop network credential github repos --use-default` **on the owner**. It
  unsets the hand-picked list and removes its clear marker in one locked
  transaction, preserves opt-outs, asks GitHub again and prints the effective
  list. The next ordinary fetch carries the new list and its order metadata;
  already-cached GitHub credentials retain the existing grant window above.
- **Limits:** one share carries at most 2000 repositories, and an App token at
  most 500 (GitHub's own per-token limit). A larger list is refused by name —
  pick the ones to lend with the GitHub repositories setting, or opt some out —
  never cut to a prefix. The share receipt shows the first 10 names and points
  at `repos` for the rest.

This list is the git helper's allow-list and the enforced bound on every
route; the App mint is also narrowed to it. The designation travels WITH the
grant — the borrowing device writes the owner's list into its own config
before the git child runs — so a node does not maintain one by hand.

Once any source resolves, the flow is: `lop network credential share github
--with <device>` (device scope; session scope for this key is refused by name),
and then any command on the borrowing device gets `GH_TOKEN`/`GITHUB_TOKEN` plus
a git credential helper that serves `https://github.com` for the designated
repositories and nothing else — no credential file is written on the borrower,
and no other host's helpers see the token. A source that is configured but
broken refuses BY NAME (e.g. a malformed App key) and is never silently
downgraded to a wider one; the refusal sentence and `lop network doctor` name
the arm and the repair.

**The helper is a carrier, not a file: stripping the token environment strips
the delivery itself.** The token it serves is whatever `GH_TOKEN`/`GITHUB_TOKEN`
its own environment carries — the borrowing session injects them per command —
so a probe that unsets them first (`env -u GH_TOKEN -u GITHUB_TOKEN git push …`,
or a helper started outside an injected session) proves nothing: it reports on
the stripped probe, not the brokering. The check that counts is the lane's own
push: designated repositories serve, everything else refuses by silence.

What ends a borrowed GitHub token **depends on the source that served it**,
and the `credential revoke` receipt says which applies:

- **App**: revoked at GitHub at the grant's window end, and immediately when
  `credential revoke` runs (`DELETE /installation/token`; verified, idempotent).
  Only if no revoke can be delivered (neither device running at window end, or
  the call fails) does it fall back to its own 60-minute ceiling.
- **Limited token (`GITHUB_TOKEN`)**: lop did not mint it, so there is no server-side revoke here and no window-end DELETE — a grant
  already lent is dropped by the borrowing device within the grant window, but
  the token itself keeps working at GitHub until it expires or **you revoke it
  there** (Settings → Developer settings → Personal access tokens). A `gh` login
  lent by an earlier version is revoked under Settings → Applications.

**Scope, honestly:** only the App route is narrowed to the lent list at GitHub.
With a token, the borrowing device can use it only for the repositories you lend
*through lop's own paths* — but the token itself can do whatever you allowed when
you created it, so **give it just the repositories you mean to lend**.

**The App route (optional, stronger):**

1. github.com → Settings → Developer settings → **GitHub Apps** → New GitHub
   App. Turn **Webhook → Active off** (none is needed). Repository permissions:
   **Contents: Read and write** and **Pull requests: Read and write**.
2. Install the App on the account that owns the scratch repos, and select
   **only the designated repositories**. Note the **App ID** (App settings page)
   and the **Installation ID** (the number in the installation's URL).
3. Generate a **private key** (App settings → Generate a private key) — a `.pem`
   download.
4. Store the three values as ONE secret on the owner, `GITHUB_APP`: run
   `lop secret set GITHUB_APP`, then paste a single JSON line carrying
   `app_id`, `installation_id` and the PEM under `private_key` (keep the
   `\n` escapes exactly as the downloaded key has them).
5. On the owner: `lop network credential share github --with <device>`. The
   borrower needs nothing else — the next command picks the share up.

### Bot accounts (forge workers)

A device can run git and merge requests for another device as a bot account. The bot's
credential, on GitLab or GitHub, never leaves the device that holds it. Configure each
bot by hand in that device's `config.yml`; nothing else can write this setting:

```yaml
values:
  network:
    credentials:
      forge:
        workers:
          acme:
            host: gitlab.example
            owner: acme            # a GitLab group path or one GitHub organization
            login: acme-bot
            bot_id: 1001
            assignee_id: 2002      # optional
            secret: ACME_BOT_TOKEN # the name in `lop secret`, never the value
            # GitHub only, together: app_id and installation_id
```

Store the credential on the same device with `lop secret set ACME_BOT_TOKEN`. On GitLab it
is an access token of the bot account with the `api` scope, and the bot needs the Developer
role in the group. A mistake in any entry stops all workers, and `share` says what to fix.
The secret a worker names is never copied, offered or shared, not even by an explicit
`secret:` share. While the worker settings cannot be read, no secret is newly
shared; copies made before stay.

GitHub bots need one more hand edit on that device, `github_enabled: true` beside
`workers`. Until then they answer every device as if switched off. A GitHub bot is a
GitHub App of your own:

- Give it `contents: write`, `pull_requests: write` and `actions: read`. Leave out
  `workflows` and `administration`.
- `secret` names the App's private key (PEM), `login` is `<app-slug>[bot]` and `bot_id` is
  that account's numeric id (`gh api "/users/<app-slug>[bot]" --jq .id`), not the App id.
- The key stays put. Each operation runs on a token made for one repository with only the
  permissions it needs, deleted at GitHub when the operation ends. If the relay is killed
  outright, a token it held works until GitHub ends it, at most one hour later.
- A push that changes anything under `.github/workflows/` is refused. Merging a branch that
  already has such changes is fine.
- A new branch is refused when GitHub does not say which names a classic protection rule
  covers, unless the only such rule is the one on the default branch. Create the branch from
  the owner device once, or use rulesets. A classic wildcard rule that matches no existing
  branch cannot be seen from here; GitHub still applies it to the push.
- A pull request waiting in a merge queue is treated like one with auto-merge on.
- Every owner with a GitHub bot is left out of the ordinary `github` share, also while
  `github_enabled` is off, so its repositories are reached through the bot or not at all.

**Turn it on and off.** Every worker starts off. All of these run on the device that holds
the credential:

1. On: `lop network credential share forge:acme --with <device>`.
2. Check, in a new shell of a session on the other device:
   `forge-agent check acme/app` prints
   `worker=acme-bot id=1001 repo=acme/app expires=2030-01-31`.
3. Off: `lop network credential revoke forge:acme --from <device>`. This also ends whatever
   the bot is doing for that device at that moment.
4. On again: a plain `share` is refused once access was taken away, so that nothing can
   quietly undo a revoke. Add `--request-approval` to the same command. It prints two
   commands: `lop network approvals approve <id>`, which a person answers with the operator
   key, and the same `share` with `--approval <id>`, which then turns the bot on.

The other device uses the bot only if the lending device may prompt sessions there;
`lop network credentials` shows a lend from another device as ignored and why when that right
is missing.

**Where git goes.** On the borrowing device, git reaches a covered owner only through the
bot, also while the lending device is offline. Write addresses as `https://HOST/OWNER/REPO` or
`git@HOST:OWNER/REPO`. An https address with a user name, or with the host in other
letters, is refused with the address to use. Not caught, so they use that device's own
login: ssh with a user other than `git`, ssh with the host in other letters, and an owner
in unusual mixed case. A Python kernel that is already running learns of a new bot when it
restarts.

If the lending device's relay is killed outright (SIGKILL), a git command it had started
runs on until it is done or times out; a normal stop, a revoke and `panic` end it.

**What a session does with it.** Plain `git clone`, `fetch`, `commit` and `push` work in the
bot's repositories and are done as the bot. `forge-agent --help` lists the rest: `open`,
`comment`, `reply`, `edit` and `ready` for merge requests, and reading diffs, discussions,
pipelines and job logs. Merging, approving, closing, deleting branches and starting or
retrying pipelines are not available to the other device at all. When two devices lend a bot
for the same repository, name one: `forge-agent comment --device studio ...`, and for `commit`
and `push` directly after the command, as in `forge-agent push --device studio`. Plain `git`
does not ask and always uses the same one of them.

**When it refuses.** Every refusal starts with its code in brackets, and nothing was changed
on the forge unless the text says it may have been. That happens when the answer to a write
was lost: the text links to the request, and running the same command again first looks for the
earlier write, so nothing is posted twice.

| Code | Why | What to do |
| --- | --- | --- |
| `access_off` | The bot is off for this device. | Turn it on, as above. |
| `wrong_org` | The repository is outside the bot's `owner`, or it moved. | Use a repository of that owner, or point the remote at the new path. |
| `mac_only` | Only the device that holds the credential does this. | Ask a session or a person there. |
| `mac_offline` | That device did not answer. Commits are safe where they are. | Wake it, then run the same command again. A request or comment is not written twice. |
| `protected_branch` | The branch is protected, or is the default, `main`, `master` or `production`. | Push another branch and open a merge request. |
| `branches_only` | Something other than a branch was pushed, such as a tag. | Push a branch. Tags are made on the owner device. |
| `no_delete` | The push would delete a branch. | Delete it on the owner device. |
| `no_force` | The push would drop commits the branch already has. | Fetch, merge or rebase onto it, and push again. |
| `author_not_bot` | A new commit has somebody else as author or committer. | `git commit --amend --reset-author`, for each such commit, then push. |
| `branch_not_ours` | Somebody else made the branch. | Push to a branch of your own, and open the request from it. |
| `workflow_file` | GitHub only: a new commit changes a file under `.github/workflows/`. | Leave those files out, or have the change made on the owner device. |
| `auto_merge_on` | The open request merges by itself, so a change could merge it. | Have a person turn auto-merge off first. |
| `quick_action` | A line of the text starts like a command, such as `/merge`. | Put a word before the slash. |
| `not_ours` | The request was not opened by the bot. | Comment on it instead; only its author changes it. |
| `too_large` | The text, push or answer is over a limit, which the message names. | Send less at once. |
| `forge_error` | The forge or the owner device failed, or two devices lend a bot for the repository; the message says which. | Follow the message, then run the same command again. |

A push may add at most 128 MiB per file or object, 16 GiB expanded in one pack, and 1,000,000
objects. A push with a delta chain deeper than 100 objects is refused. A push check may use at
most 384 MiB for the uploaded pack plus the server-side objects a thin pack names as bases;
each file it writes is capped at 384 MiB (roughly 832 MiB peak including the temporary pack and
index). A device may hold at most 512 MiB of finished fetch downloads at once; one larger
download is held only when nothing else is held, and waiting downloads keep no pack on disk
while waiting. Building a download can still use a pack per worker thread, up to two more
in-flight packs per worker per device beyond that 512 MiB finished cap.

## What a remote node can and cannot inherit

An approved device is provisioned, not cloned. The onboarding run installs a
build on it, joins the member, anchors the operator's key, supervises the relay
and writes the grants; the rest of what a node inherits is short and
deliberate: agent and team DEFINITIONS (they also travel with a create — see
`lop network definitions push` / `state`), MCP server declarations with their
brokered logins (values never travel with the push; a key a mirrored server
needs arrives as a re-sealed copy when the approval's copy-set includes it (a
`ref:<NAME>` declaration or a `sync` mark), or by `lop secret set` on that
device — see "Credentials on a peer"; `lop network mcp state` names the keys that
device still needs), the model and provider logins
it serves or borrows
(`lop network credentials`), a git identity seeded from this device's where the
node has none (one it already has is never overwritten — and no signing key
travels: a node without one commits fine on this repository), and the run's own
provisioning receipts — `invite`, `pre_read`, `install`, `join`, `anchor`,
`relay`, `grants`, `provision`, `verify` — readable in
`lop network approvals run <id> --json`.

Everything else a node must have on its own disk, or borrow per use — except the
copied classes, which land in that node's own credential storage (re-sealed for
`store-secret`, the login's own 0600 row for `api-key-static`) at the approval or
by a later `credential share` (see "Credentials on a peer"). The four limits below
are the ones the live remote-node E2E on `cloud-node-1` paid for.
Read them before trusting a node with work, and read
`lop network ready --peer <device>`: every failing row carries the remedy and
the side it runs on.

### Credentials are grants with scopes, not blanket copies

A push that the node's git helper cannot serve — a repository outside the
owner's designation, or any push on a device that holds no list — is refused
exactly like a missing login: `fatal: could not read Username for
'https://github.com'`, with git exiting 128, because the helper refuses by
silence. That was the first wall of the remote-node E2E, and it is the
fail-closed design, not a broken share. The `github` credential is never copied
to the node: the owner lends a short-lived token per command, and the helper
serves `https://github.com` for exactly the repositories the OWNER designated
and nothing else. The designation travels WITH the grant — the borrowing device
writes the owner's list into its own config before the git child runs — so a
node does not maintain one by hand, and no credential file is written there.
`lop network credentials` on either device shows the share and its holders (a
holder row is a grant; the borrow itself is per command); the push is its own
check — designated serves, anything else refuses by silence.

### Toolchains do not travel

A build or test on the node fails mid-task with `node: command not found` — or
`npm`, `make`, `docker` missing — not because the setup failed: the node runs
what its own disk has, and the mesh moves credentials and definitions, never
installers. A repository whose build needs a JS toolchain cannot be worked from
a node without it, and full brokered credentials do not change that.
`lop network ready`'s tooling row names the gap BEFORE a lane starts (it reads
and creates nothing on either device). Live, from the E2E node: `cloud-node-1
has no glab, node, npm, make and docker on its PATH or in ~/.local/bin; has gh
installed but not on its PATH; has no stored GitHub CLI login: offloaded work
that needs them will fail there` — with one remedy line per gap (an install, a
PATH fix, a sign-in), each naming the command to run ON THAT NODE, in that
device's own package-manager terms (`brew install …` on a Mac, `sudo apt-get
install …` on a Debian node) rather than a description of one. The row reads
`warn` on purpose: missing tooling does
not make a device less onboarded — it makes lanes that need it fail there.

### A browser does not travel

A session offloaded to a node gets no `browser` tool from the device that sent
it: the browser host is per device (the operator's desktop app or extension
lives on their machine, with their logins, and nothing of it crosses the mesh).
A node needs its own — the node-managed browser, `lop browser setup --node`,
with the operator's authorisation (`guide://browser` "Headless nodes") — and
`lop network ready`'s `browser` row says which state each node is in.

### Team Bridge does not travel

`lop team-bridge setup` never enrols a mesh node in Team Bridge (agent
messages to teammates; an enrolment copied from the primary is left as it is),
and a node does not send on the operator's behalf. Enrolment is consent, and
consent cannot be given from a node: mesh device auth proves a device, not a
person, and the desktop bearer and device key are readable from a shell there,
so nothing a node does can prove the operator agreed. `lop team-bridge setup`
on a joined node says so (`mesh_node_not_enrolled`) instead of pointing at the
app.

To reach a teammate or post to the bridge from a node, `send` the request to the
operator's chief-of-staff session on their primary device, saying what to send
and to whom; it relays the message and tells you what it did. Find it with
`sessions` `list`, narrowed with `peer=<primary device>`: the row with team none
whose title is your chief of staff's name (Aida unless renamed); if unsure, ask
the operator which session that is. Then call `send` with `session=<that id>`
and leave `peer` unset; an id held by exactly one paired device is routed there
on its own (`guide://peer-messaging`). If `send` answers `no session found`
(the node cannot list the primary's sessions right now), pass
`peer=<primary device>` too, using the device name from
`lop network show <network>`, which lists members even when the relay is down.

The `lop send` shell command does not do this: it reaches sessions on this
device only. A person at a node's shell can ask the chief of staff on the
primary device directly, or deliver the request with:

```sh
lop network sessions --peer <primary device> --send <session id> --mailbox "<request>"
```

### The build gates the machinery

A capability this guide describes can be absent on the node, because it runs
ITS build: an older build lacks the newer provisioning, sync and broker
machinery, and checks that device does not know come back as `peer_too_old`
rows rather than as a pass. Build parity is not a nit: the readiness `build`
row is ADMISSION-class — the class that holds the onboarding verdict — so a
node behind this device is not "ready, with caveats". Read parity from
`lop network ready`'s build row: `cloud-node-1 runs the same build as this
device` when level; otherwise it names which side is behind or ahead — work
offloaded there runs the older build when the node is behind; an ahead node
means this side may lack capabilities the peer expects — and the remedy runs
on whichever side is behind: for a behind node, `lop update` there (the same
updater the onboarding card drives), and its supervised relay rolls onto the
new build; re-check afterwards.

To read what a node actually installed, the marker is per-generation:
`~/.local/share/lop/generations/<stamp>/tools/local-operator/.lop-source` —
reached through `~/.local/share/lop/current` — reading `pypi <version>` for a
released install (a ref line for an unreleased build). The marker sits inside
the generation it describes, so a check at the store root
(`~/.local/share/lop/`) finds nothing.

### Session capability is wired at session start

A credential shared while a session is already running is invisible to it: the
provider reports `No API key configured for provider '…'` even though
`lop network credentials` lists the share right there. This is a known
limitation with a one-step remedy — not a bug to re-share around: the brokering
rung is built when a session STARTS, so a session that began before this
device's first borrowable share runs without it for its whole life. Start a new
session (or restart that one). A session that was already brokering picks up a
newly shared key on the next pull without a restart — and
`lop network credentials` prints `note: '…' is now available to borrow on this
device…` at the moment a pull makes a key newly borrowable.

### The contract, in one worked example

Offload a lane that must edit a file and push it to a designated repository —
say `damianvtran/scratch`, an entry in the owner's
`network.credentials.github.repositories`. The push works from the node because
the designation rides with the grant: the git helper there serves
`https://github.com` for exactly the repositories the owner designated, per
command, leaving no credential file behind. Point the same push at a repository
outside the designation and it is refused by silence — `fatal: could not read
Username for 'https://github.com'` — which is the contract working, not a
broken share. And if the lane's checks also run the repository's JS toolchain,
they die with `node: command not found` however well the credentials were
brokered: the node runs what its own disk has, and the mesh moves credentials
and definitions, never installers. That is the contract in one lane: what
inherits, what is lent per command, and what must already be on the node.

## Provisioning a working copy on a peer

Phase 2 already says a checkout is not something it can deliver, and pairing
does not create one either. An offloaded session can only touch
repository files the peer holds, so a lane that expects `~/local-operator` on a
node without one fails at the first `git` call.

Provision the copy on the device that will run the work, in a session created
there (`lop network sessions --peer <id> --create --prompt <p>`) or over SSH:

```bash
git clone https://github.com/<owner>/<repo>.git ~/<repo>   # or: gh repo clone <owner>/<repo> ~/<repo>
git config --global user.name         # ready reads this scope, not the repo's
git config --global user.email
gh auth status                        # optional: its own login, if any
```

Without `user.name` and `user.email` that peer cannot commit. Push and PR-write
need a granted `github` credential, not a login: a peer with no grant and no
login gets no `GH_TOKEN` and cannot push, and a share is what makes it work.
All of it is per-device, and none of it is inherited. Re-read `tooling` in
`lop network ready --peer <id>`: it still warns about what the node has not
installed, and that install is the same kind of local step.

## When something looks wrong

Diagnose in this order, and stop at the first answer that explains it:

1. `lop network doctor --json` — identity present, records healthy, endpoints
   present, and (with the relay up) each endpoint actually dialled: latency,
   `epoch_skew`, and the failure name (`connect_failed:*`, `no_answer`, a refusal
   code). A row that was not dialled says so and is `ok: false` rather than
   passing unchecked. A `{"check": "membership"}` row appears ONLY when something
   is wrong with this device's own standing, and it carries the sentence and the
   remedies — read it before the endpoint rows, because a removed or refused
   device's endpoints all fail for one reason. The `relay` field is read from the
   relay itself — replied to, `running (pid N)` and, if its control socket did not
   answer, that too (a relay that is up but silent is a WEDGED relay: its pid is
   alive and it is not answering, which is a different incident from a stopped
   one).
2. `lop network log --since 1h --json` — what actually happened: `member_admitted`,
   `member_removed`, `membership_learned`, `invite_minted`, `panic_raised`,
   `trust_changed`, `pairing_refused`, `handshake_refused`, each with `ts_iso`,
   `event`, `outcome`, `network_id` and a `detail` object. `handshake_refused` with
   `detail.cause: "peer_closed_silently"` is THIS device being refused by a peer —
   the only place that fact is written down, since the peer never says it.
3. `lop network peers --json` — reachability right now, per peer: `device_id`,
   `name`, `network_id`, `reachable`, `reason`, `endpoints`.
4. `lop network status --json` — install and health: `relay_running`,
   `relay_answering`, `relay_state` (`live` / `wedged` / `stopped`), `relay`,
   `identity_present`, the per-network rows and the log path. `relay_running` is
   true whenever a relay process of ours exists, so it is never false beside a
   `record.pid`; `relay_answering` is what this probe actually got back.
5. `lop network ready [--peer <device>]` — readiness for offload: observed
   reachability first, then the peer's install checks (operator authority, build
   parity, git identity, MCP servers, the model and per-server MCP credentials),
   every failing row carrying its exact remedy and the side to run it on. The
   git-identity remedy suggests this device's own `user.name`/`user.email` — edit
   them if the peer should commit as someone else. It reads and creates nothing on
   either device.
6. A session on a peer is waiting for approval and it cannot be allowed from
   here — `lop network ready --peer <device>`: its `operator_authority` row says
   whether anything there can allow, and SETTING THAT UP IS SELF-INSTALLABLE:
   offer to do it rather than handing the user a terminal step.
   - **On THIS machine**, run `lop operator setup --json` — receipts `proposed →
     consent → generated → installed → verified`, all in product words — then
     `lop operator status` for the level achieved (`operator-presence` where the
     host offers a presence store, `operator-file-only` where it does not). The
     one admin prompt can be answered in the terminal it runs in; when there is
     none, the user supplies their admin password ONCE through the credential
     prompt (a masked capture, `/credential`, which reports the generated
     `LOP_SECRET_…` name it is stored under) and PROMOTES that name into the
     encrypted store the flag reads — `/credential --persist LOP_SECRET_…`.
     Both steps are required: the capture writes session memory only, and
     `--sudo-secret <name>` resolves through `lop secret get`. The value is
     never printed or logged.
   - **On a PEER**, file the request — `lop network approvals request --host
     <host> --user <user> --network <name> --json` — show the user the card
     (`lop network approvals list --json`, then `show <id> --json`), let THEM
     answer it (`lop network approvals approve <id>` signs with the operator
     key, Touch ID where the host offers it; never approve on their behalf, and
     `deny <id>` is ordinary — a request that should not have been filed is
     withdrawn by its own requester, `lop network approvals withdraw <id>
     [--session S]`: self-settled, the operator is never asked. The identity
     keys are compared, so a request filed with `--session S` must be
     withdrawn presenting that same `--session S` — a mismatch refuses and
     names the filed session), then run `lop network approvals run <id>
     --json`:
     installs/updates the build on it, lands the operator's public anchor
     root-owned, joins the member, supervises the relay and writes the grants.
     The relay goes first on purpose: it is what rolls a running relay onto the
     new build, and the node's own relay executes the grants write when one
     answers — a relay still on the previous build refuses it, and that refusal
     does not fall back.
     The card's install target is the version the **agent's own `lop`** is
     running, unless the card names a build — so a node is only ever brought as
     current as the agent driving the run. To move a node onto a new release,
     the agent's `lop` must be on that release first — `lop-update` moves it
     there.
     Receipts, in order: `invite`, `pre_read`, `install`, `join`, `anchor`,
     `relay`, `grants`, `provision`, `verify`. `join` is satisfied when the
     node is already an active member: no dial is made, and the step's detail
     reads "<node> is already an active member of <network> (epoch N); admission
     is satisfied and no re-join was attempted — the invite goes unused and
     expires." Read it in
     `lop network approvals run <id> --json`: it is the join receipt's `detail`
     (`steps[] | select(.step == "join") | .detail`) — the human run block shows
     only the card's state, so satisfied and freshly joined read the same there.
     A pre-read that CONTRADICTS the card halts the
     run and files a fresh request carrying the corrected facts — take that one
     to approval; never proceed on the wrong facts.
     Filing needs an operator key on THIS machine to name on the card, so on a
     fresh machine the local bullet above comes first.
   Denying a parked session works from any attached viewer. Allowing one is
   not a `/approvals` action at all: it rides the session's approval card as
   an `approval_answer` — any attached viewer shows that card, and a paired
   phone submits the same answer from the pinned pending card in the session
   view (the phone's `Approvals in this session` sheet is its ask/auto
   surface, not this answer). `/approvals` typed at a remote surface still
   works — bare, it reports the owner's gate — and only a loosening
   (`/approvals auto`) needs the operator's authority: without it the
   refusal names the levers that work ("authorise it from this machine
   (Touch ID) or from your paired phone"). The `lop network approvals` cards
   are a different family — a device's onboarding request, answered with
   those verbs — not this card.

Two things that look like failures and are not: a peer that is unreachable is
**not** an error and its sessions are simply not reachable from here; a network
this device has left shows as `trust: disconnected` and keeps its audit trail.
An unreachable peer is a `doctor` question — never a reason to re-run the same
list.

## Incident: stop the network

Two controls, and what each does:

- `lop network disconnect [<network>] --json` — leave: stop trusting the
  network, close links, delete the local copy of the epoch secret (the audit
  trail is kept). Measured scope: `secret_deleted: true`, and the record stays
  with `trust: disconnected`. Because the secret is gone, a later `panic` on
  that network fails on the missing secret — re-join to use it again.
- `lop network panic [<network>] --json` — the incident control: broadcast a
  revoke, rotate the secret and bump the epoch for every member, and mark the
  network untrusted locally. Every other device must then be re-admitted with
  `lop network trust <network> --active --json`.

**Run neither without an explicit instruction that names the network and the
action, and never as a retry after a failed command.** Neither takes a
confirmation flag; both mutate the trust state of every device in the network,
and panic invalidates an invite or a session the user may be in the middle of.

```bash
lop network trust <network> --active --json      # re-admit after a panic
lop network trust <network> --untrusted --json   # refuse it again
```

**A REMOVED DEVICE LEARNS IT FROM ITS OWN SURFACE, AND RE-ADMISSION HAS ONE
ROUTE.** If this device was removed by an admin, its own `ls`/`show`/`status` say
`this device is no longer a member of <network> (removed by <who>)` — from the
tombstone the rotation delivered, or, if it was offline when that happened, from
the refusal it observes on its next dial. Its epoch and member list are the last
delivered state, and its `doctor` carries a `membership` check with a code
(`removed` / `refused`), so an operator is not left reading a transport error
alongside `trust: active`.

Re-admitting it is NOT `lop network trust`: that verb re-admits a NETWORK that was
marked untrusted after a panic, and it does not restore a member that was removed —
the removed device id is burned on every device that saw the rotation (`removed_ids`,
kept forever on purpose), and a fresh invite does not revive it. Do not tell a user
to try it, and do not retry a join that already answered `device_id_conflict`.
The route that works is a NEW IDENTITY on the removed device:

```bash
lop network identity rotate --json    # on the removed device: mints a new id
# then mint a fresh invite on a member, and join with it as usual
```

The refusal now says so on the joiner's own screen: `device_id_conflict` comes back
with the admitting device's sentence plus that remedy, instead of the bare code.

```bash
lop network identity rotate --json    # for a suspected key compromise
```

## What never to do

- Do not edit anything under the network directory by hand (identity, network
  records, secrets, outbox) — one writer owns each file, and a hand edit is a
  state no code path expects.
- Do not run the join step for the user, and never type a code you did not see on
  the other device. `--confirm` takes the value the USER read back from the other
  screen: never the code this device printed, never a value you derived.
- Do not print an invite token, or read the token file into a result: it is a
  single-use bearer credential, and a tool result is the most-copied text in the
  system.
- Do not add a member by editing a member list. Membership changes through
  `invite`/`join`, `member rm`, and the epoch rotation they carry.
- Do not force a full re-sync, and do not invent a `--force` on a verb that does
  not take one. For session lifecycle operations, `network sessions --stop
  --force` means the owner's own `lop stop --force` — stop a target the plain
  stop skipped (one already leaving, or mid-turn with a socket that will not
  answer), accepting that the turn goes with it. Separately, `network files pull
  --force` permits replacing an existing `--out` file; it does not bypass the
  config/data-directory restriction. Store-only pulls need neither flag.

## Reference

**Exit codes.** `0` success; `1` a refusal or a failed operation — INCLUDING a verb
that answered and did not act, such as a stop whose `outcome` is `skipped` — with
the sentence on stderr, which is the sentence to show the user (read `outcome`, not
the code alone: a receipt is not a success); `2` a usage error, including `--print`
together with `--json` and `--force` without `--stop`; `3` a human decision is
required and did not arrive — a parked pair (`join --park`) whose window closed with
nobody answering, reported as `pairing_unanswered`. Nothing is joined in that case,
the invite is untouched, and the ceremony is not resumed: park a new one. Phase two's
two gone-holder refusals are **exit `1`**, not `3` (only `pairing_unanswered` is
exit `3`): `pairing_stopped` when the holder stopped before it reported back (nothing
was joined, the invite is untouched), and `pairing_abandoned` when the holder is gone
with no recorded outcome.

**Commands.**

```bash
# reading
lop network status --json
lop network ls --json
lop network show <network> --json
lop network peers --json
lop network doctor --json
lop network ready --json            # --peer <device>: what a peer still needs for offload
lop network definitions state --json
lop network mcp state --json        # user-scope MCP servers, provenance, keys still needed
lop network log --json              # --follow, --limit 50, --since 15m, --export <file>

# lifecycle
lop network init <name> --json
lop network rename <network> <name> --json
lop network rm <network> --json
lop network invite --role drive --json
lop network join @<token-file>      # a terminal: prompts for the code, then joins
lop network join @<token-file> --park --json   # no terminal: park and print the code
# answering a pairing: the person, in the app's Mesh approvals. Without the app
# (same-user terminal fallback, the person's to run):
lop network join --confirm <code> --json       # answer the parked ceremony
lop network confirm --list          # a pairing parked on THIS device, with both codes
lop network confirm <invite-id>     # answer it (--decline refuses; needs a TTY)
lop network member rm <network> <device> --json

# approvals (remote onboarding: the card, the decision, the run)
lop network approvals list --json
lop network approvals show <id> --json
lop network approvals request --host <host> --user <user> --json
lop network approvals approve <id> --json   # signs with the operator key (their gesture)
lop network approvals deny <id> --json
lop network approvals withdraw <id> [--session S] --json  # the requester settles its own unanswered request
lop network approvals run <id> --json

# operator authority (this machine)
lop operator setup --json    # the agent-runnable self-install: key, one admin prompt,
                             # anchor installed root-owned, verified
lop operator status          # the level achieved (`operator-presence`/`operator-file-only`)

lop sessions move <id> --to <peer> --queue --json   # queued move: runs at the next safe point
lop sessions move --cancel-queued <id> --json       # cancel before the safe point passes
lop sessions move <id> --to <peer> --dry-run --json  # what would go, stay or need an answer; moves nothing
lop sessions move <id> --to <peer> --take-folder PATH --leave-folder PATH  # answer for each unclear folder

# incident
lop network disconnect [<network>] --json
lop network panic [<network>] --json
lop network trust <network> --active --json
lop network trust <network> --untrusted --json

# the relay and this device's key
lop network serve                   # foreground
lop network start --json
lop network stop --json
lop network restart --json
lop network identity show --json
lop network identity rotate --json
lop network uninstall --json        # --purge, whose real scope is below
```

A move carries the git worktrees the conversation or its subagents created or wrote to.
If its commands ran in another folder with unsaved work, the move is refused
(`working_set_unclear`) and names it: the USER answers `--take-folder` or
`--leave-folder` for each. A folder it only mentions is never sent; a preview run on the
device that holds the conversation lists the ones with unsaved work. A folder its commands
name by path (`sed -i`, `cp`, a script) is not sent either, but unsaved work there always
needs confirmation. An answer holds only while that folder is unchanged. Stashes and
unpushed commits on other local branches stay and are named, as do merged, clean
worktrees. Files that look like secrets or cannot be checked for them (binary, over 1 MB)
stay by name; if a folder the preview promised cannot be sent, nothing moves. A conversation with subagents moves with its whole subagent tree; `--keep`, a recall, or
a destination that cannot carry the tree is refused. A preview that fails
means the working files are unknown, not that there are none.

`serve` runs the relay in the foreground (supervision belongs to launchd or to
that terminal); `start`/`stop`/`restart` drive the LaunchAgent. The supervised
verbs are honest about what they find: a relay started by hand does not make
`start`/`restart` a silent no-op — the hand-started process is stopped so the
supervised relay can take the port — and a listener this install does not own is
refused with its pid, port and command line rather than acted on. A verb reports
success only once the process it manages is the one actually serving. `log --export`
copies the audit log somewhere retention will not prune it — take that copy
before an incident review, not after. `identity rotate` replaces the device key
and announces the new device id to peers (the old id is stale from then on): it
is for a suspected key compromise, and the previous id is gone for good.

**Why an account was lent.** The owner's existing `credential.grant` audit record
adds `account_label` and `ranked_reason`; inspect them with `lop network log --json`
(or the normal text/export views). The label is owner-local display metadata,
possibly an email, or null if unknown. It is not a new account identifier and is
never attached to the peer's grant. Existing `credential_id`, `policy`, `scope`,
`sub`, and latency fields are unchanged.

`ranked_reason` is a bounded machine scalar `basis:ordinal`, not prose or a
candidate list. The ordinal is the **actual served row's position in the final
eligible ordering within its winning credential tier**, not a global best across
OAuth, login keys, environment and fallback tiers. Bases are `reset_rank`,
`headroom_rank`, `fair_hash`, `round_robin`, `affinity`, `request_pick`, and
`demotion_preference` (an observed change in the final stable partition).
`affinity_fallback` / `request_fallback` mean an earlier preferred row was not
served: the sibling is not falsely called the anchor/request pick. For example,
`reset_rank:2` is the second row in that ordering, not a claim it was the earliest
reset overall. Eligibility filtering precedes ranking, so a sole remaining row
is rank 1 even if excluded siblings exist. A path that does not rank says
`unranked`, with no fabricated ordinal. This is a snapshot of the existing pick,
not a second selector invocation, usage fetch or new routing policy; coalesced
requests keep their own outcome's explanation. It uses normal audit retention
and batching, not a separate journal or new power-loss durability promise.

**What is not implemented in this build**, so nothing above should be promised as
existing:

- The DESKTOP half of the mesh surfaces (`mesh-ui.md` §2) — the networks-and-
  devices view belongs to `local-operator-ui`, not to this build. The TUI half
  (§1) is built: `/network` (including `/network approvals` — the approval cards
  are readable and answerable from the composer), `/network peers`, `/new remote
  <peer>` and `/move --to` (see "Moving a session between devices").
- `--peer` on `lop exec` and on `lop send` (see "Which device should run this
  session").
- `--wait` on the TUI's `/move --to`: the slash takes `--keep` and `--queue`, so a
  busy or attached conversation is queued at the next safe point (`--queue`) or
  waited for through the CLI (`--wait`).

Session mobility (`mesh-session-mobility.md`) and credential brokering
(`mesh-credentials.md`) are BOTH in this build, as described above — they are
listed here only to say where their missing halves are, not to deny them.

`lop network uninstall --purge` removes this device's NETWORK records, invite
token files, outbound queues, parked pairings and the audit log, and deliberately
KEEPS the identity keypair — every network addresses this device by it, and losing
it silently would break networks this purge does not cover. `--purge-identity` is
the separate verb that deletes the keypair; it needs a terminal to confirm and
names every network the identity knows. On a host with no launchd (Linux) neither
verb needs launchd: `lop network serve` is how the relay runs there.

**File locations** (under the config directory — `LOCAL_OPERATOR_CONFIG_DIR`, by
default `~/.local-operator`): the network directory holds `identity/device.json`
(0600 keypair), `networks/<network-id>.json` and `.secrets.json`, `outbox/`
(invite token files and queued frames), and `audit.jsonl` (append-only, rotated).
The relay's own log is `logs/network.log`, and its LaunchAgent is
`com.local-operator.network`.

**Capability vocabulary** — one list, the authorizer's:
`admin`, `broker_credential`, `list`, `view`, `prompt`, `steer`, `stop`,
`slash`, `delete`, `move` — plus three scopes granted per member (`read` and
`drive` do not carry them; an `admin` member holds the full vocabulary, so read
the member row, not the role name): `approve` (answer approval prompts for
sessions on that device), `unattended` (start sessions there without approval
prompts, and carry unattended authority into creates and moves aimed at it),
and `update` (the rolling-updates grant: ask that device to install a newer
build from its OWN update channel — the ask names only a version, never code;
downgrades are refused, and a live busy session refuses the ask). `approve`,
`unattended` and `update` are the self-decided scopes: the deciding device
records them in a peer's row in its OWN record without an admin row — a
drive-role device can make this grant itself — because each governs the
deciding device's own sessions and install. Roles map onto the rest (`read` is
viewer-shaped, `drive` adds `prompt`/`steer`/`stop`/`slash`, `admin` is the
full set); `lop network show <network> --json` prints each member's granted
list.
