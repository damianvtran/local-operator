"""Public feature negotiation, importable off the HTTP route.

The ``features`` map of ``GET /v1/capabilities`` lives here as a pure function
rather than inside the route body because it now has a reader that does not
speak HTTP: the mobile daemon negotiates attach capabilities with owner
runtimes and imports this function to answer the same question the desktop
renderer answers over the wire. ONE map for every reader -- a second copy
would drift the way every restated rule does.

The ``references`` import stays INSIDE :func:`live_feature_flags`, and that is
load-bearing rather than stylistic: ``local_operator.references`` reaches
``local_operator.tools.builtin`` (~160 ms), and a module-scope import here
would put that back on every ``lop serve`` startup before the first request --
the server-shape guard in ``tests/unit/test_import_graph.py`` fails outright
on it. Deferred, the cost is paid once per process, on the first caller, and
the surface it serves is cold negotiation, not a hot path. The build facts live
beside it in :func:`static_feature_flags`, which a caller may cache precisely
because it reads no switch.
"""

from __future__ import annotations

from typing import Any

from local_operator.supplements.contract import (
    SUPPLEMENTS_FEATURE_KEY,
    SUPPLEMENTS_FEATURE_VERSION,
)

#: Keys this map holds that ONLY the desktop routes serve. The phone relay
#: (``mobile/daemon.py``) republishes this map as its own capabilities, but it
#: validates notifications with the legacy ``NotificationsQuery`` (unknown keys
#: ignored) and ``NotificationsPatch``: a relay ``preview=true`` answers a plain
#: first page with no ``selection``, the silent first-page fallback the
#: ``notification_bulk_selection`` key exists to rule out. The relay drops these
#: keys rather than reshaping its validators, so its behaviour stays as it was.
#: ``notification_bulk_ask_read`` is listed on its own because the contract
#: calls it a SEPARATE additive capability a client may test without also
#: checking ``notification_bulk_selection``; the relay's ``extra="ignore"`` query
#: drops ``include_ask_reads`` and answers the same plain first page.
DESKTOP_ONLY_FEATURES = frozenset(
    {
        "guard_work_false_positive",
        "notification_bulk_selection",
        "notification_bulk_ask_read",
        "profile_proposals",
        "profile_proposal_batch",
        "session_answer_batch",
        "plugins",  # The curated shelf and install routes belong to the desktop owner.
        # The phone relay serves no `/v1/desktop/mobile/password`; a phone
        # client must not be told it can read the portal password it signs in
        # with (routes/desktop_mobile_password.py).
        "mobile_password_read",
        # Same class: the phone relay serves no `/v1/desktop/mobile/doctor`, so
        # advertising the key from the relay would point a phone client at a
        # route that 404s. The doctor is the DESKTOP's "Copy diagnostics" button
        # (routes/desktop_mobile_doctor.py); a phone reads `lop mobile doctor`
        # output through the operator, never through the relay.
        "mobile_doctor",
        "operator_setup",
        # Browser OAuth needs a local owner turn, which the phone relay cannot supply.
        "native_plugins",
        "gcloud_chat_setup",
        # Same class: the relay's `/api/projects*` surface has no per-session
        # reverse lookup (`GET /v1/desktop/sessions/{id}/projects` lives only in
        # routes/desktop_projects.py), so a phone told it may ask would 404.
        "projects_by_session",
        # The relay answers asks on its own route, whose reply says whether the answer
        # counted in its own block (`answer_proof`), not in a `consent_bearing` receipt.
        "ask_consent_bearing",
        # Same class: the relay serves no
        # `/v1/desktop/sessions/{id}/notification-avatar`; it is the desktop main
        # process's OS-banner image, and a phone told it may ask would 404.
        "desktop_session_notification_avatar",
        # The phone relay does not yet serve `condensed=1` or `/history/span`
        # (Phase 3); advertising it there would mislead mobile clients into
        # calling a desktop-only endpoint.
        "condensed_history",
        # Provider cards use Desktop's per-HTTP-subscriber read filters; the
        # phone relay must not advertise a surface it does not serve yet.
        "inline_ui_provider_login",
        # The phone relay does not expose `POST /v1/desktop/attachments`, so
        # digest-staged image uploads on `PromptImage` are desktop-only.
        "image_refs",
        # Team auto-import is a local preference on the desktop Radient route.
        "org_team_subscription",
        "org_auto_sync",
        # The phone relay serves no server update: the desktop app updates the server it
        # owns, so a phone told it could update a server would be offered an action the
        # relay cannot carry out.
        "update",
    }
)


def feature_flags() -> dict[str, Any]:
    """The versioned feature map, resolved per call.

    A pure function of PROCESS state -- no request, no session, no arguments --
    which is what lets a non-HTTP surface import it and read exactly what the
    route publishes.

    TWO HALVES, and the split is load-bearing: :func:`static_feature_flags` is
    every BUILD fact and may be memoised for the life of a process;
    :func:`live_feature_flags` is every key whose PRESENCE is a runtime fact and
    must be re-read on each call. A caller that memoised the MERGED map keeps
    advertising a switch that has since been turned off -- for
    ``remote_compute`` that switch is the consent gate for sending work off the
    device, so the stale direction is the dangerous one.
    """
    return {**static_feature_flags(), **live_feature_flags()}


def static_feature_flags() -> dict[str, Any]:
    """Every BUILD fact in the map: what this backend can do, not what it is set to.

    SAFE TO MEMOISE, and that is the contract its callers rely on (the mobile
    daemon caches this dict for the life of the process): nothing here reads
    config, the environment or a kill switch, so the answer cannot change
    without a restart. :func:`live_feature_flags` is the disjoint other half --
    no key appears in both -- and must never be memoised.
    """
    return {
        "auth": 1,
        # The desktop app may drive this core's update flow (check, run `lop update`,
        # restart its own server), including the managed Windows uv-tool path: there
        # the update swaps the environment in place and keeps the tree it replaced, so
        # `lop install rollback` can restore and verify that previous version. A
        # renderer gates the managed route on `update >= 1`; absent on older cores.
        "update": 1,
        "org_team_subscription": 1,
        "org_auto_sync": 1,
        # Multipart image staging via `POST /v1/desktop/attachments` (`kind="image"`)
        # paired with digest-only `PromptImage` references on `POST /messages`.
        "image_refs": 1,
        # Amazon Bedrock's AWS panel routes (``routes/auth.py``: context,
        # connection, sso-login, check; bedrock design §7). The desktop shows
        # the AWS panel only when this is present; older backends answer the
        # generic API-key path only.
        "bedrock_auth": 1,
        "settings": 1,
        # Native owner-turn setup and correlated browser handoff. Clients must
        # still check the session's local owner provenance before showing a CTA.
        "native_plugins": 1,
        # The editable Cloud CLI setup draft has its own local-owner guide pin.
        # A daemon that supports native mail alone must not advertise this CTA.
        "gcloud_chat_setup": 1,
        # 2 narrows the messages endpoint's slash policy: it now accepts a
        # message that merely BEGINS with a command word (`/mcp logout
        # seems to cause a crash` is prose), while a text that as a whole
        # IS a command is still refused so a control can never become
        # paid model chat. A BUMP rather than a new key, by the rule
        # `session_catalogue` states below: nothing is gated on it — no
        # surface is withheld — and its only consumer is the refusal
        # alert's remedy, which differs by whether the backend can reach
        # that refusal at all. A renderer on < 2 keeps the sentence and
        # offers the backend update; on >= 2 the refusal means a client
        # bug, so the sentence stands alone.
        "commands": 2,
        "catalogues": 1,
        # The catalogue route and the resolved `language` field beside this
        # map. Additive like every key here: a client that predates it ignores
        # it and reads exactly what it read before — which is why `i18n` is a
        # NEW key rather than a bump of an existing one (nothing is withheld)
        # and why no existing client changes behaviour while it is dark
        # (M0 state: en-only, RFC §9 P1).
        "i18n": 1,
        # The SESSIONLESS skill catalogue: `GET /v1/desktop/skills` answers
        # for an explicit `cwd` (home when omitted) with no session at all,
        # and every answer — sessionless or session form — carries `version`,
        # the skill tree's own identity (a digest of the runtime's
        # `roots_fingerprint`), so a composer can cache the vocabulary per
        # folder and refetch exactly when the tree changes.
        #
        # ITS OWN KEY rather than a bump of `catalogues`, by the rule
        # `session_catalogue_page` states below — a client must be able to ASK
        # whether the daemon understands the sessionless form BEFORE it sends
        # one — and the half `session_search` adds: gating a working surface on
        # the newer sibling would hide it. On a backend without this key the
        # route REQUIRES `session_id`, so a sessionless call is a 422, and a
        # client that does not see this key must say "update the backend"
        # instead of attempting an operation whose failure it cannot classify
        # (the shape `radient_org` states below). `catalogues` itself also has
        # other consumers whose behaviour must not version-split: they render
        # the model and command catalogues perfectly well against a backend
        # that cannot serve a sessionless skill read, and bumping would hide a
        # working surface because a newer one is missing.
        "skill_catalogue": 1,
        "profile_catalogue": 1,
        # THE SCOPE FACT ON PROFILE/TEAM ROWS (LOH-9 S2). Its own key, by the rule
        # stated below: nothing existing is withheld, and a renderer that reads it
        # knows it may send ``session_id`` to a picker route and paint a badge for
        # a conversation-scoped row. A client that predates it keeps the fields it
        # already parsed.
        "profile_scope": 1,
        # PROMOTION (LOH-9 S4): `POST /v1/desktop/sessions/{session_id}/promote`
        # copies one conversation-scoped role or team into the account. Its own key
        # beside `profile_scope`, by the rule below: a renderer that does not see
        # it keeps rendering conversation rows without an action, and a renderer
        # that does may offer "use in all conversations" on exactly those rows.
        "profile_promote": 1,
        "team_catalogue": 1,
        # Agent Hub update availability: GET /v1/desktop/hub/updates (a store read,
        # no network) plus check/apply/apply-all/retry. A renderer gates the
        # sidebar indicator on this so it never polls a backend that lacks it.
        "hub_updates": 1,
        # ADDRESSING ONE HUB ITEM BY ITS LOCAL ID: check/apply/retry under
        # `/v1/desktop/hub/updates/*` accept `local_id` (with `kind`) beside
        # `name`. Display names are not unique, and the name arm matches
        # case-insensitively, so `name: "coder"` reaches both `Coder` and
        # `coder`; a renderer that sees this key sends the `local_id` its
        # `/hub/links` row carries and touches exactly one item. Its OWN key
        # rather than a bump of `hub_updates`: older cores refuse the field as
        # an unknown key (422), so a renderer must keep sending `name` there.
        "hub_items_by_id": 1,
        # The full local-only LINKS inventory: GET /v1/desktop/hub/links plus
        # PATCH /v1/desktop/hub/links/{link_id} (independent subscribe/auto_push
        # with a policy-revision CAS). Its OWN key rather than a bump of
        # `hub_updates`: a renderer gated on `hub_updates` keeps its existing
        # pending-only sidebar and never polls this, while a renderer that sees
        # `hub_links` may show the healthy inventory with a direct source-scoped
        # toggle. The legacy `/hub/updates` projection keeps its SHAPE, but it
        # now also lists rows with `kind: "skill"` (the operator's brief: a
        # skill failure must be visible and retryable on the same channel as
        # agents and teams). A consumer of that projection must tolerate the
        # third kind; it was a deliberate contract change, not a silent one.
        "hub_links": 1,
        # THE COMPLETE INITIAL SKILLS ADAPTER: public/org remote reads, the
        # `org_skills.list`/`org_skill.get` credential proxy, local pull/install,
        # and initial publication (dry-run preview receipt + confirm) with the
        # baseline/policy link row it materializes. Its OWN key rather than a
        # bump of `hub_links`: a renderer gated on `hub_links` keeps its working
        # agents/teams inventory and never offers a Skills surface whose pull or
        # publish half would 404 on this backend. The key is a promise about the
        # WHOLE adapter, so it is advertised only while every route below exists;
        # the pin in tests/unit/server/test_desktop_hub_skill_publish.py fails if
        # one is removed without also removing this key.
        "hub_skills": 1,
        # HUB VERSION HISTORY + ROLLBACK: the desktop `agents|teams|skills.
        # revisions|rollback` relay operations (`GET/POST .../revisions`,
        # `POST .../rollback` with If-Match) and the CLI verbs. Its OWN key
        # rather than a bump of `hub_skills`/`hub_links`: a renderer that does
        # not see it keeps its current Hub screens while old cores refuse the
        # unknown relay operation at validation. Read-only history: archive is
        # the separate key below.
        "hub_revisions": 1,
        # HUB ARCHIVE LIFECYCLE: `agents|teams|skills.archive|restore|delete`,
        # the org-scoped twins, the `archived` list filter and the archive-first
        # delete. Its OWN key so a renderer never offers an archive control on a
        # backend that lacks the routes (a 404 after a click is a broken control).
        "hub_archive": 1,
        # THE SKILL LIBRARY ROWS: `GET /v1/desktop/skills` rows carry the
        # additive `source`/`link_id`/`editable`/`installed`/`fingerprint`/`form`
        # fields, the list also lists a subscribed-but-not-installed link, and the
        # `name` arm adds `skill_detail` (body, files, fingerprint, publish budget).
        # Its OWN key rather than a bump of `hub_skills` or `skill_catalogue`: a
        # renderer gated on those keeps the plain name/description list and never
        # draws a card from a field this backend does not send. Read-only: the
        # write routes advertise their own key, `skill_write`, below.
        "skill_library": 1,
        # THE SKILL LIBRARY WRITES: `POST /v1/desktop/skills` (create, or a copy
        # of a read-only skill via `copy_from`), `PUT /v1/desktop/skills/{name}`
        # (replace the whole file set, guarded by `expected_fingerprint`) and
        # `DELETE /v1/desktop/skills/{name}` (backup-move of a local skill, unpull
        # of a hub-linked one, with `discard_local_changes`). Every write carries
        # a `request_id` and is receipted. Its OWN key rather than a bump of
        # `skill_library`: v0.90.17 already shipped `skill_library: 1` as the READ
        # side, and those cores answer these routes with 405/404, so a renderer
        # that offered create/edit/remove on `skill_library >= 1` would draw
        # controls that fail on every released core. It implies nothing about
        # `skill_library`: a renderer that draws the editor needs BOTH (the rows
        # and fingerprints it edits come from the read side).
        "skill_write": 1,
        # 3 adds POST /v1/desktop/sessions/{id}/warm, which starts a
        # session's runtime without submitting work to it.
        #
        # A BUMP rather than a new key, and the rule is the one
        # `session_search` states below rather than "subsystems never
        # get a key per route" -- which that entry would contradict,
        # being a route in this very subsystem with its own key. The
        # real question is what a client must NOT be gated on: a
        # separate key exists so an EXISTING surface keeps working
        # against a backend that lacks the new route. Nothing here is
        # gated: warming is an optimisation on the send path a client
        # already has, so a renderer reading < 3 simply never calls it
        # and pays the cold engage on its first send, exactly as
        # before. Gating nothing, it needs no key of its own.
        "session_catalogue": 3,
        # Own key: release-skewed clients must fail closed without hiding the
        # catalogue itself when durable tags are unavailable.
        "session_tags": 1,
        # The OPTIONAL auto-tag half of a desktop fork: the `auto_tag` body key
        # on POST /v1/desktop/sessions/{id}/fork and the naming call's tag
        # contract behind it. Its own key rather than a bump of `session_tags`,
        # and it exists for the STRICTER direction of skew: `Fork` inherits
        # `extra="forbid"` (as the whole desktop plane does), so an OLDER
        # daemon answers 422 to a body carrying `auto_tag` — a refused fork,
        # not a degraded one. A client must therefore ask THIS key before it
        # sends the field; absent, it omits it and the fork is byte- and
        # behaviour-identical to today's. `session_tags` stays the gate for the
        # tag catalogue, so a backend with the catalogue and without
        # auto-tagging still shows tags and simply never tags a fork itself.
        "session_tags_auto_tag": 1,
        # A side snapshot must never degrade to an ordinary, visible fork.
        # Older clients can still use off-record asides unchanged.
        "side_conversations": 1,
        # A catalogue that can be asked for ONE scope at a time, resumed
        # by an opaque cursor, and counted per group: the
        # `scope_kind`/`scope_name`/`cursor`/`with_counts` parameters on
        # GET /v1/desktop/sessions, and `next_cursor`/`cursor_missing`/
        # `scope`/`counts` on its answer.
        #
        # ITS OWN KEY, not a bump of `session_catalogue`, by the rule
        # `session_pins` states below: a key exists so an EXISTING surface
        # keeps working against a backend that lacks the new one, and the
        # existing surface here is the whole chats list. The failure mode
        # a bump would not fix is why this is not cosmetic: FastAPI
        # SILENTLY IGNORES unknown query parameters, so an un-gated client
        # that sent `scope_kind=team&scope_name=lopdev` to an older daemon
        # would receive the UNSCOPED page and draw other teams'
        # conversations under that team, and an un-gated `cursor` would
        # receive page one again and duplicate it. The client must be able
        # to ASK whether the daemon understands the parameters, before it
        # sends them — which is the one thing a capability key can answer
        # and a version bump of a working surface cannot.
        #
        # ONE KEY FOR THREE PROMISES (scoping, paging, the census),
        # because they are one contract revision: a client that had the
        # counts without the scope could not draw a group's count
        # consistently with that group's paged rows.
        #
        # Absent ⇒ the client makes ONE unscoped request exactly as today
        # (`limit=500`, no scope, no cursor, no counts) and renders exactly
        # as today, with today's latency. `session_catalogue` and
        # `session_pins` are untouched: no row changes shape, and the
        # pin's own promise is unchanged.
        "session_catalogue_page": 1,
        # An ORDER the chats list can be read in, named by the `sort`
        # parameter on GET /v1/desktop/sessions: `sort=activity` is the
        # sidebar's own head order (running rows first, then everything
        # else newest-activity-first), which keeps a reader's recent
        # conversations inside the first page on a store whose cold
        # population a wake band would otherwise fill.
        #
        # v2: only RUNNING rows lead; unread completions and attached
        # terminals sort by their activity clock (v1 led with every
        # "active" row, so >limit unread completions filled page 1 and
        # today's idle chats arrived on page 2 ABOVE already-drawn rows --
        # local-operator-ui#2069 Q3). The wire shape is unchanged, so a
        # client gating on `>= 1` keeps working; the bump lets a client
        # that wants the chronological guarantee require `>= 2`. Stale
        # activity cursors from v1 daemons answer `cursor_missing`.
        #
        # ITS OWN KEY, the same rule `session_catalogue_page` states above:
        # a client that does not see it sends no `sort` and reads the rank
        # order byte-for-byte as today, and a backend that lacks it refuses
        # the parameter BY NAME (`sort must be one of activity.`) rather
        # than silently answering a different ordering.
        "session_catalogue_sort": 2,
        # Searching past conversations by their CONTENT (name, id, exact
        # body, bounded soft match) rather than by the page a client
        # already holds. Its own key rather than a bump of
        # `session_catalogue`: a client can render the catalogue
        # perfectly well against a backend whose search route does not
        # exist, and gating the list on the search version would hide a
        # working surface because a newer one is missing.
        "session_search": 1,
        # The readings a NEW-conversation pane may show, resolved by the
        # backend for a session that does not exist yet (a draft has no
        # session record, and the strip must be able to say what model
        # the first send will use). Its own key rather than a bump of
        # `session_catalogue`: a client renders the catalogue perfectly
        # well against a backend without this route, and gating the list
        # on it would hide a working surface because a newer one is
        # missing. The draft strip is the only thing that may not render
        # without it.
        "draft_preview": 1,
        # Whether a draft's model and effort chips can be made
        # ACTIONABLE. Its own key rather than a bump of `draft_preview`,
        # and it exists precisely because the two answer different
        # questions: `draft_preview` says the backend can REPORT the
        # readings a first turn will get, which a renderer shows inert;
        # this says it also accepts a `model` on create and preview, so
        # a client that does not see it must keep its chips inert rather
        # than let them dispatch into a 422 (an older backend ignores the
        # field, and a pick that silently did nothing would be worse than
        # a chip that never offered itself).
        "draft_selection": 1,
        # Whether a draft may be born on the FAST tier: `fast_mode` on
        # `DraftModel`, accepted by create and reported by preview
        # (ui#1265). Its own key rather than a bump of `draft_selection`,
        # by that entry's rule — and because the two gate different
        # controls: a renderer on a backend without this one keeps its
        # model and effort chips exactly as they are and holds the SPEED
        # toggle inert. The hazard it removes is the same one, one field
        # over: `DraftModel` is `extra="forbid"`, so an unknown field
        # refuses the WHOLE create body — a toggle that dispatched into it
        # would take the pair and level the user had just picked down with
        # it, where a toggle that never offered itself costs nothing.
        "draft_fast": 1,
        # The provider registry VIEW: `brand` / `capabilities` / `state` /
        # `identity` / `account_count` on the rows of
        # `GET /v1/auth/providers` (a.k.a. the census), AND the licence
        # for the composer's provider inline lists (`/login` and
        # `/logout` arguments). Its own key, not a bump of `auth`, by the
        # rule `session_search` states above: a renderer that does not
        # see it keeps rendering the census exactly as today (it already
        # ignores unknown row fields) and keeps opening the
        # LoginPicker/LogoutPicker dialogs on a pick — both are working
        # surfaces over a backend without this key, and gating them on
        # the newer LIST shape would hide them. With the key, the
        # optional row fields (`brand`, `capabilities`, `identity`) may
        # still be MISSING (an older backend that answers the census but
        # not the view) — every reader falls back to its local
        # derivation, so the key's presence never licenses a field that
        # is not on the row.
        "provider_catalogue": 1,
        # The new-chat pane's DRAFT PRE-ENGAGE: `POST
        # /v1/desktop/sessions/draft` mints an id the pane may subscribe,
        # watch and warm before any session exists, and `create` accepts
        # it back so the first send never pays the engage. Its own key
        # rather than a bump of `draft_selection`, by the rule that entry
        # states: this gates NOTHING a renderer already shows — warming
        # is an optimisation on a send path the client already has — so
        # a renderer that does not see it simply never mints and pays
        # the cold engage exactly as today (the same policy as
        # `session_catalogue`'s warm version). A renderer gated on this
        # key must also degrade silently on `sessions.draft` failure:
        # the warm is speculation, never a reason to block a send.
        "session_draft_warm": 1,
        "lifecycle": 1,
        # Watch leases route notification delivery; they never mark read.
        # Named for this map's convention (`<subsystem>: <version>`); the
        # runtime record's capability LIST is a different namespace and
        # keeps its versioned `completion-ack-v1` string.
        "completion_ack": 1,
        # The BULK read receipt: one request clearing the completions a
        # client RENDERED, token-bound (`POST /v1/desktop/attention/seen`).
        # Its OWN key rather than a bump of `completion_ack`, because the
        # per-session ack must keep working against a backend that lacks
        # the batch route -- the same rule `session_search` and
        # `draft_preview` above state. A renderer that does not see this
        # key must neither draw the control nor send the op (a 404 after
        # a click is a broken control), and nothing else is gated on
        # `completion_ack`'s version, so no other surface can be hidden
        # by the addition.
        "completion_ack_bulk": 1,
        # The `notification` frame's payload shape. A renderer that
        # sees this owns every completion banner and must stop toasting
        # on `agent_end`, or the user gets two for one turn; a renderer
        # that does not see it is talking to a backend that composes
        # nothing and keeps its legacy path. Absent is therefore a
        # meaningful answer, which is why this is a plain integer
        # rather than a boolean with a default.
        "notification_contract": 1,
        # Unlike the original observed-id writes, filtered selections cover
        # unloaded pages and carry server-side Undo receipts. Clients must not
        # silently fall back to a first-page action against an older backend.
        "notification_bulk_selection": 1,
        # V2 freezes ask notification read marks too, but never grants ask
        # settlement authority. Older selection tokens retain update-only counts.
        "notification_bulk_ask_read": 1,
        "mcp": 1,
        "mcp_auth": 1,
        # Sessionless MCP management: `GET/POST /v1/desktop/mcp` and
        # `POST /v1/desktop/mcp/credentials`, answering with no session
        # and no model configured, in the catalog vocabulary
        # (connected / needs_sign_in / not_started / connecting / error,
        # plus per-row `actions`). Its own key because a renderer that
        # does not see it must keep using the session route, which still
        # works — "update the backend" would be false there.
        #
        # 2 adds the document's `verbs` array (verb/description/
        # destructive/offers per `/mcp` subcommand) AND licences the
        # composer's MCP inline lists. A BUMP rather than a new key, by
        # the rule `commands` states above: the same route and the same
        # document gained a contract element, and a client reading >= 1
        # that ignores `verbs` loses nothing — Settings > Integrations
        # keeps working unchanged. Below 2 (an older backend) the
        # composer draws NO MCP list and the pick of `/mcp` runs the
        # existing McpPicker, which is today's path; it must not send a
        # `/mcp ` argument list against a document with no verbs, where
        # every row would be invented client-side.
        "mcp_catalog": 2,
        # Sessionless search credentials, including browser sign-in and cancellation.
        "search_providers": 1,
        # The curated desktop Plugins shelf and its fixed, local-only installs.
        "plugins": 1,
        "radient": 1,
        # Human profile writes carry a durable login receipt and bounded image
        # relay. Older daemons must not be mistaken for an editable account.
        "account_profile": 1,
        # The organization surfaces on the Radient proxy (design §4.7):
        # the four closed operations `memberships.list`, `org_agents.list`,
        # `org_teams.list` and `org_team.get`, and the three frozen
        # membership refusals they carry through under their own codes
        # (`not_a_member`, `insufficient_role`, `team_plan_required`).
        # Its OWN key rather than a bump of `radient`, by the rule
        # `completion_ack_bulk` states above: a renderer that does not
        # see it is talking to a backend that answers the unknown
        # operations with a MASKED 422 ("The request has invalid
        # fields."), indistinguishable from a malformed call -- so the
        # org surface must say "update the backend" instead of
        # attempting an operation whose failure it cannot classify,
        # while everything else keeps working and is not gated on this.
        "radient_org": 1,
        # Agent messages (Team Bridge, RFC §5.4): the desktop routes over
        # `/v1/desktop/team-bridge/...` -- status, settings read/write and the
        # allowlist. Its OWN key rather than a bump, by the rule `radient_org`
        # states above: a renderer that does not see it is talking to a
        # backend whose messaging routes do not exist, so the Inbox/settings
        # surfaces must say "update the backend" instead of mounting an
        # affordance whose every call 404s. NOTHING is gated on the number
        # itself: with the server dark (BRIDGE_ENABLED off) the routes answer
        # 503 `messaging_unavailable`, which the status route renders as a
        # state, not an error -- the capability advertises that the routes
        # EXIST, never that the deployment carries traffic.
        "team_bridge": 1,
        # The READ slice of agent messages (RFC §6.1 reads):
        # `GET /v1/desktop/team-bridge/inbox` -- what this machine may SHOW the
        # person it already received. Its own key rather than a bump of
        # `team_bridge`, by the same rule as its sibling above, and for one
        # more reason: this is the half that does not need the decision gate.
        # A renderer on >= 1 may mount the inbox read and its (metadata-only)
        # states; a renderer that does not see it keeps the surfaces it has and
        # says "update the backend" -- it must NOT probe decision operations to
        # find out, because the fact that reads exist says nothing about them.
        # The number is the READ SHAPE's version, not a gate: 1 is ids, states
        # and coarse codes with no message body.
        "team_bridge_read": 1,
        # The CONVERSATION domain (docs/TEAM-BRIDGE-CONVERSATIONS.md): DMs,
        # groups and channels with human and agent participants, over
        # `/v1/desktop/team-bridge/conversations` and `/unread`. Its own key by
        # the same rule: a renderer that does not see it must keep the surface
        # it has (settings/inbox) rather than mount a page whose every call
        # 404s. 1 is the shape version -- list/detail/messages/unread with a
        # live body read, never a cached one. The server dark gate still answers
        # 503, which the status route renders as a state.
        "team_bridge_conversations": 1,
        # Optional captured DATA-owner receipts on conversation create/send
        # (including retry), join/read+notify/consent/admit, archive/unarchive,
        # member add/remove and leave. New renderers require this capability AND
        # supply expected_account_id + explicit target tenant_id on every write.
        # Legacy omission remains compatible on THESE routes. The thread and
        # reaction routes are covered by their own keys below, where the receipt
        # is REQUIRED rather than optional.
        "team_bridge_conversation_owner_guard": 1,
        # THREADS: `GET .../conversations/{id}/messages/{message_id}/replies`
        # (read one thread) plus `thread_root_id` on the send above. BOTH halves
        # REQUIRE the captured-owner receipt (`expected_account_id` + explicit
        # `tenant_id`), compared atomically against the exact dispatch bearer,
        # and both answer `409 account_mismatch` when the machine has since
        # signed in as someone else: a thread read (or a delayed retry of one)
        # started as account A can never answer B's thread, and a reply composed
        # as A is never posted as B. The UI held threads closed until this guard
        # existed (`TEAM_BRIDGE_THREADS_SHIPPED_IN_THIS_BUILD`, the #1304
        # cache/retry isolation defects), so this key PROMISES the guard, not
        # only the route: never advertise it on a build whose replies read or
        # threaded send accepts a receipt-less call. An ordinary top-level send
        # keeps the legacy optional receipt under the owner-guard key above.
        # `test_conversation_owner_guard.py` pins the pair.
        # Its own key by the `radient_org` rule: a renderer that does not see it
        # mounts no thread affordance and sends no thread request.
        "team_bridge_threads": 1,
        # REACTIONS: `PUT`/`DELETE .../messages/{message_id}/reactions/{emoji}`,
        # the signed-in HUMAN's reaction only (no actor endpoint on this plane).
        # Both REQUIRE the captured-owner receipt (PUT in the body, DELETE in
        # the query) under the same atomic compare and the same coded refusal.
        # Same promise as threads: this key means "reaction routes exist AND
        # they refuse an unguarded or mismatched call", never route presence
        # alone, because the UI's reaction hold was lifted on exactly that
        # condition. A renderer that does not see it shows no reaction controls.
        "team_bridge_reactions": 1,
        # RENAME: `POST .../conversations/{id}/rename` with body `{name}` plus
        # the optional captured-owner receipt (`expected_account_id` +
        # `tenant_id`) in the BODY, under the same rules as create/send. It
        # gates the conversation menu's Rename item: a renderer that does not
        # see this key offers no Rename, because on an older daemon the call
        # would 404 (or 405) instead of renaming. The upstream decides authority
        # (the same as archive) and every rule, and its refusals
        # (`conversation_name_taken` with `details`, `conversation_archived`,
        # `invalid_transition` with `rule`, 403, 404, 503) pass through as-is.
        "team_bridge_conversation_rename": 1,
        # Atomic metadata PATCH, including explicit empty-topic clear. This is
        # a daemon-route capability, not upstream version negotiation: deploy
        # and verify the additive hub endpoint BEFORE releasing this runtime.
        "team_bridge_conversation_update": 1,
        # HUMAN MESSAGE EDIT: `PATCH .../conversations/{id}/messages/{mid}` with
        # body `{body, expected_revision, client_ref, expected_body_sha256?}` plus
        # the optional captured-owner receipt in the BODY. Route presence only:
        # the renderer ALSO needs the hub's `status.message_edit` block, which
        # stays absent (dark) until the hub ships. A daemon-route capability,
        # not upstream negotiation: deploy and verify the hub PATCH, revision
        # body/admit routes and opt-in feed BEFORE releasing a renderer on it.
        # Refusals (403 `edit_not_permitted`, 409 `edit_window_closed` /
        # `edit_conflict`) pass through as-is. No agent path exists.
        "team_bridge_message_edit": 1,
        # TYPING INDICATORS (typing-indicators design §5): `GET|PUT|DELETE
        # .../conversations/{id}/typing` for the signed-in HUMAN only (no actor
        # endpoint on this plane). Both writes REQUIRE the captured-owner
        # receipt (PUT in the body, DELETE in the query) under the same atomic
        # compare and coded refusal as reactions, and the PUT honours the local
        # `team_bridge.share_typing` opt-out without contacting the hub. Same
        # promise as reactions: this key means "the routes exist AND they are
        # owner-guarded", never "the hub serves typing" — a hub that predates
        # the routes answers `outdated_hub` and the renderer stops polling. A
        # renderer that does not see it mounts no emitter and no reader, so it
        # sends zero typing requests.
        "team_bridge_typing": 1,
        # SEND MENTIONS: `mentions: [{kind, account_id, endpoint_id?}]` on the
        # conversation send body (the @-mention autocomplete). Agents carry
        # their `bep_` endpoint id, humans none; at most 50 distinct rows. The
        # hub sets each named member's `mention` bit from it. The route's
        # `_Strict` body refused the key before this, so a renderer that does
        # not see this key must send none (it would be a 422). WRITE-only: the
        # hub's message read view does not return `mentions`, so this key
        # promises no readback highlight.
        "team_bridge_send_mentions": 1,
        # The owner's per-conversation wake level for THEIR agent (wake
        # contract, 2026-10-30): `PUT /v1/desktop/team-bridge/conversations/
        # {id}/agent-notify` with `notify` all|mention|mute plus the required
        # owner/tenant receipt. Agents now default to waking on every
        # message, so the UI offers "Every message / @-mentions and its threads /
        # Never (muted)" — `mention` means direct or channel @-mentions AND
        # replies in threads the agent follows, not mentions alone (wake
        # contract, Amendment A1). A renderer that does not see this flag shows
        # no such control.
        "team_bridge_agent_notify": 1,
        # The OWNER AUDIT ("{chief of staff}'s messages"): the read-only
        # `/v1/desktop/team-bridge/owner-audit/...` family over agent-server
        # #221, where the signed-in owner reads every conversation their own
        # agent is or was in, with full bodies and per-message
        # `agent_delivery_status`. Its own key by the `radient_org` rule: a
        # renderer that does not see it hides the section rather than mounting
        # one whose every call 404s. 1 is the shape version
        # (`server/models/desktop_team_bridge_owner_audit.py`). The renderer
        # keys the section's AVAILABILITY on this capability, never on a 404:
        # `conversation_not_found` is also what a non-owner or an out-of-window
        # conversation answers, so treating a 404 as "no audit here" would hide
        # the section over one conversation (#3022 R1-N2). A hub that predates
        # #221 is detected on the LIST route only (its 404 there).
        "team_bridge_owner_audit": 1,
        # B4b held messages (operator decision a-3f46): `GET
        # /v1/desktop/team-bridge/holds` and `POST …/holds/{id}/deliver|discard`.
        # The key says the ROUTES exist, never that the feature is on: the list
        # answers `enabled` from the live hold-release and review settings. 1
        # is the single-message route contract; no batch writer is available.
        "team_bridge_hold_release": 1,
        # The chief-of-staff read grant (agent-server §17): `PUT`/`DELETE
        # /v1/desktop/team-bridge/conversations/{id}/cos-read`, both guarded
        # (tenant_id + expected_account_id required). The renderer shows
        # "Share with my chief of staff" only when this key is present; a hub
        # that predates §17 answers the PUT 404/405, which the UI reports as
        # unsupported rather than hiding the conversation.
        "team_bridge_cos_read": 1,
        # The owner's agent-invitation surface over agent-server #227: the
        # `GET /v1/desktop/team-bridge/agents/owned/invitations` read (metadata
        # only, receipt required, `private, no-store`) and `decision=withdraw`
        # (no consent_version) plus an optional `endpoint_id` pin on the
        # consent route. Its own key by the `radient_org` rule: a renderer that
        # does not see it neither mounts the invitations list nor offers
        # "Remove my agent", because a build without this key would 404 the
        # read and 422 the decision. It promises the RUNTIME only; a hub that
        # predates #227 answers either with 409 `outdated_hub`, which the
        # renderer shows as "the server needs an update" rather than probing.
        "team_bridge_owner_invitations": 1,
        # `GET /v1/desktop/team-bridge/accounts/{id}/notification-avatar`: one
        # precomposed PNG (photo or initials, LO corner badge, agent marker)
        # for a Team Bridge OS notification's image slot. Own key so a desktop
        # facing an older core keeps today's app icon instead of 404-probing.
        "team_bridge_notification_avatar": 1,
        # `GET /v1/desktop/team-bridge/endpoints/{id}/avatar` (an agent's OWN
        # published picture, closed and hash-pinned like the account relay) and
        # `avatar_endpoint_id` on the notification-avatar route. Its own key: a
        # desktop facing an older core keeps drawing the agent glyph instead of
        # 404-probing a route that does not exist.
        "team_bridge_endpoint_avatar": 1,
        # `/v1/desktop/team-bridge/crossing/*` (RFC §5.1/§5.3): cross-tenant
        # shared channel requests, channels, per-org agent governance policies,
        # own-org member administration, disconnect, and human-only outbound /
        # inbound approval queues. Its own key so a desktop facing an older
        # core never 404-probes Crossing routes.
        "team_bridge_crossing": 1,
        # Session code memory: GET/POST/PATCH/DELETE on
        # `/v1/desktop/sessions/{id}/variables`, reading and writing a
        # session's LIVE eval-kernel namespace by session id. Its OWN key
        # rather than a bump of `session_catalogue`, by the same rule
        # `session_search` states above: a renderer that does not see it
        # is talking to a backend whose only variables surface is the
        # legacy agent-id route (which cannot resolve a session id at
        # all), and its panel says "update the backend" instead of
        # retrying a call that can never succeed. Everything else in the
        # renderer works against such a backend, so gating anything else
        # on this would hide a working surface.
        "session_variables": 1,
        # Reading a SUBAGENT's own transcript through its parent's
        # child route (design § 9.1) — the run sidebar's child reader.
        # Its own key rather than a bump of `session_catalogue`,
        # because the roster and the to-dos ship with the renderer and
        # work against any backend: only the reader is gated, and a
        # missing capability has to mean exactly "this backend cannot
        # serve a child transcript", not "this renderer cannot show a
        # roster".
        "subagent_transcript": 1,
        # The child reader's LIVE half, and a NEW KEY rather than a bump
        # of `subagent_transcript` above (design § 1, D3.4).
        #
        # The reader's admission gate asks for `subagent_transcript` with
        # no minimum version, so bumping it would leave an older backend
        # still passing that gate — the gate could not tell "the reader
        # may open" apart from "the live part exists" without asking a
        # second question of a key that already answered one. A separate
        # key keeps the reader's floor exactly where it is and makes the
        # live question its own: absent ⇒ the reader is today's pager,
        # issues no watch, and looks exactly as it does now. That is the
        # POST/DELETE pair on
        # `/v1/desktop/sessions/{id}/children/{job}/trajectory` plus the
        # `job_trajectory_appends`/`job_trajectory_replacements` field
        # pair those ops turn on for that job.
        "subagent_trajectory": 1,
        # The child reader's COMPOSER (docs/SUBAGENT_COMPOSER.md §3.4 item
        # 6): the `child_input`/`child_set_model`/`child_recall`/
        # `child_pause`/`child_status` control ops and their desktop routes
        # (`POST …/children/{job}/{messages,model,recall,pause}`,
        # `GET …/children/{job}/status`). A NEW KEY for the reason the two
        # above are: absent ⇒ the reader stays read-only and shows its
        # "unsupported" footer; present ⇒ it mounts the parent's composer
        # against the child. The mobile relay republishes this map through
        # `_feature_flags()`, so the phone keys on the same fact.
        "subagent_messaging": 1,
        # Moving a live session's working directory
        # (POST /v1/desktop/sessions/{id}/working-directory).
        #
        # ITS OWN KEY rather than a bump, and the rule is the one
        # `session_search` and `draft_preview` state above: an EXISTING
        # surface must keep working against a backend that lacks the new
        # route. Here the existing surface is the read-only
        # working-directory chip, which is exactly what a renderer that
        # sees no `session_move` keeps rendering. Bumping `commands`
        # would be the wrong lever twice over -- a client renders the
        # command palette perfectly well without this route, and
        # `/move`'s presentation already exists on older backends (it
        # answers its native_action today).
        #
        # BUMPED TO 2 for the exclusivity fence: a move now refuses
        # while another actual attach is registered (review R3), so a
        # renderer must not promise the old unconditional behaviour. The
        # bump is of THIS FEATURE CONTRACT, never the package version,
        # and `1` remains readable by a renderer that gates on presence.
        "session_move": 2,
        # Durable background settings intents
        # (POST/DELETE /v1/desktop/sessions/{id}/settings-intents[/{kind}],
        # GET /v1/desktop/settings-intents, and the `settings_intent` feed
        # frame). A model/effort/fast/cwd pick is recorded and answered at
        # once, then applied in the background with retries, surviving a
        # conversation switch and a backend restart.
        #
        # ITS OWN KEY for the `session_search` rule above: the renderer's
        # existing picker path (`/commands`, `/working-directory`) must keep
        # working byte for byte against a backend without these routes, so a
        # client gates the new path on this key's presence and falls back to
        # today's path when it is absent.
        "settings_intents": 1,
        # An explicit desktop-only `frontend.replace` frame on the event
        # stream, plus the additive `frontend_replace=1` subscription
        # flag that negotiates it (review R4).
        #
        # Its own key because the two are independently useful and must
        # gate independently: a renderer that cannot consume the
        # replacement must keep its move controls DISABLED even against
        # this backend (`session_move >= 2` AND `frontend_replace >= 1`),
        # because a move whose accepted directory no mounted viewer can
        # render is exactly the stale-paint defect the frame exists to
        # fix.
        "frontend_replace": 1,
        # THE ENTRY-TIME VOCABULARY. `entry_ts=1` on `GET .../{id}/history` (and
        # the snapshot route beside it, whose embedded page is served by the same
        # reader) declares that this renderer can consume the per-row `ts_source`
        # values `entry` / `unstated` / `served`, so a wire row with no provable
        # entry time arrives as `ts: null` + `unstated` rather than a fabricated
        # serve-stamp.
        #
        # Its own key for the rule `session_search` states above: an older
        # renderer sends nothing and keeps today's bytes, and gating any EXISTING
        # surface on this would hide a working panel from a backend that merely
        # cannot say where a stamp came from. `ts_source` itself is additive and
        # ignored by an older reader, so nothing breaks in either direction — the
        # key exists so the NEW renderer can tell whether asking is worthwhile
        # before it sends a flag the old backend ignores.
        "entry_ts": 1,
        # Viewer opt-in: journal-index ordinals/domain, not publication seq.
        "journal_order": 1,
        # Same v1 envelope on negotiated history, snapshots and live SSE.
        "inline_ui": 1,
        "inline_ui_image_grid": 1,
        # Additive reader opt-in; requires inline_ui AND authenticated owner
        # negotiation. Other surfaces and legacy requests remain base-only.
        "inline_ui_provider_login": 1,
        # THE COMPLETE PEER-SOURCE CONTRACT, and a NEW key rather than a bump of
        # `journal_order` for the rule this whole map is written to: a renderer
        # that only knows the LOCAL journal-order negotiation must keep working
        # against a backend whose PEER stored reads still answer today's
        # unsupported shape, and a renderer that sends the new
        # `peer_journal_source` query/read purposes must be able to tell whether
        # this backend can honour them at all before it relies on per-response
        # acknowledgment. Remote activation requires this feature AND the new
        # query AND new-viewer support AND the authenticated owner's per-response
        # ACK; any one missing keeps the legacy path. Nothing user-visible changes
        # on an old renderer, which sends no new query and sees today's bytes.
        "peer_journal_source": 1,
        # THE OPEN FRAME. `open_frame=1` on `GET .../{id}` (the snapshot),
        # `GET .../{id}/history` and `GET .../{id}/events` asks for the page in
        # the unit a surface PAINTS: `limit` counts paintable rows, the cut
        # extends back to a run's opening user row under a hard cap (with
        # `head_cut` when the cap binds), non-painted bytes are stripped, and
        # `runs`/`runs_state` carry the per-run facts a collapsed turn's bar
        # needs — settled runs only, so a live tail is never stated as settled.
        #
        # Its own key rather than a bump of anything: the shape is ADDITIVE (a
        # client that sends no flag receives today's page byte-for-byte), and the
        # clients gate on it before sending, because the UNIT of `limit` changes
        # with it — a renderer that sent the flag without reading `runs` would
        # simply get fewer rows than it asked for and no reason stated.
        #
        # LOCAL JOURNALS ONLY in this revision. A peer-owned id answers today's
        # shape with `runs_state: "unsupported"` (the owner-side read is where
        # the same strip belongs), so a renderer must treat `unsupported` and an
        # absent `runs` alike.
        "open_frame": 1,
        # Condensed transcript loading (`condensed=1`, `display_mode`,
        # `hide_cross_session`) on `/v1/desktop/sessions/{id}`, `/history`, and
        # `/events`, plus `GET /v1/desktop/sessions/{id}/history/span` for O(1)
        # lazy bar expansion. Additive: legacy clients sending `condensed=0`
        # (or omitting it) receive byte-identical responses with no new keys.
        "condensed_history": 1,
        # ``/info``'s host read and ``/session``'s one-snapshot ledger
        # report. A NEW key rather than a bump of `catalogues`, and the
        # rule is the one `session_search` states above: a renderer
        # renders `/analytics` and `/failovers` perfectly well against a
        # backend whose two diagnostic routes do not exist, and gating
        # those working panels on this version would hide them because a
        # newer one is missing. Only the two new ops read it, and a
        # renderer that does not see it shows the backend update action
        # instead of calling them.
        "diagnostics": 1,
        # The per-channel spend object: `FrontendSessionState.spend_channels`
        # (versioned, integer micro-USD — see docs/design/spend-channels.md)
        # and the `/session` "Spend by channel" section that renders it. A NEW
        # key on the `diagnostics` rule above: a renderer that does not see it
        # keeps its legacy inference-only cost strip unchanged, and a NEW
        # renderer against an old backend keeps that same legacy view rather
        # than inventing channel rows. The field itself is additive on an
        # `extra="allow"` model, so nothing breaks in either direction without
        # the key; the key exists so the new renderer can tell whether the
        # channel view is worthwhile before it renders one.
        "cost_channels": 1,
        # The machine-wide desktop event feed and its delivery-presence
        # lease. TWO keys rather than one, because each has a consumer
        # that can be absent independently:
        #
        # * `desktop_feed` gates `GET /v1/desktop/events` AND
        #   `POST /v1/desktop/presence`. Absent ⇒ the app opens no
        #   feed, beats no presence, and keeps its 5 s catalogue poll
        #   and its per-session notification path verbatim.
        # * `desktop_presence` gates the backend's READ of the
        #   presence: with it absent the backend composes no
        #   machine-wide expectation, so nothing is suppressed on the
        #   strength of a lease nobody publishes. An app that may not
        #   publish a viewer record should also not claim presence,
        #   which is why the two travel together from the client's
        #   side.
        #
        # NEITHER is a bump of `notification_contract`, which stays 1:
        # the `notification` payload is unchanged (modulo the derived
        # `focus_policy` routing field, which the client already
        # special-cases) and a renderer that ignores the new frame
        # types keeps working.
        #
        # NOR does the `session_status` frame on this same stream need a
        # key of its own, on the rule `session_search` states above: a
        # key exists so an EXISTING surface keeps working against a
        # backend that lacks the new one, and nothing here is gated. The
        # frame is a LATENCY OPTIMISATION on a path every client already
        # has — the list — and the two list keys it pairs with
        # (`status_epoch`/`status_revision`) are additive fields on a
        # model that is `extra="allow"` by design. A renderer that does
        # not branch on `session_status` ignores it and keeps its 30 s
        # safety poll; a renderer against an older backend sees a list
        # with no stamps, reads "no comparison available", and takes the
        # list's value, which is exactly what happens today. What WOULD
        # force a key is any client behaviour that depends on the
        # backend supporting the frame (relaxing a poll, dropping a
        # refetch, rendering an "unavailable" hint); the design that
        # added it does none of those, and this comment is where that
        # condition gets re-checked rather than rediscovered.
        "desktop_feed": 1,
        "desktop_presence": 1,
        # ADR 0008 desk presence (slice 1): `POST /v1/desktop/presence`
        # accepts the optional `idle_s`, `locked`, `idle_trusted` and
        # `away_after_s` fields, and the phone push worker holds/releases on
        # "a person is at this computer" rather than on window focus.
        #
        # A KEY, NOT "ADDITIVE OPTIONAL", and that is forced: `PresenceBeat`
        # is `extra="forbid"`, so a beat carrying a field an older core does
        # not declare is a 422. The app swallows that error, the lease then
        # lapses after 45 s, the banner gate stops suppressing the on-screen
        # conversation and the phone gets everything. So an app adds the
        # fields ONLY to a backend advertising this key (read on every feed
        # connect, local or remote), and sends today's beat byte-for-byte to
        # one without it. The `notifications.phone_away_after_s` setting and
        # its relay route ship under the same release.
        "desk_presence": 1,
        # Stopping a session's CURRENT WORK without ending the session:
        # POST /v1/desktop/sessions/{id}/interrupt.
        #
        # ITS OWN KEY, not a bump of `lifecycle`, and the reason is the
        # one this whole map is written to: a backend that can stop a
        # session but cannot interrupt a turn must keep `/stop` working
        # and must NOT be told it can interrupt. The two are different
        # promises: `lifecycle` is the kill switch (deny gates, dispose,
        # release the writer lease, unpublish, exit the runtime), and a
        # renderer that read a bumped `lifecycle` as "I may interrupt"
        # would send a press that a pre-interrupt backend answers with a
        # 404 — or worse, wire it to `/stop` and end the user's session
        # under a button promising it would not. Absent ⇒ the renderer
        # HIDES its Stop control and fires nothing; falling back to the
        # old silent no-op would keep exactly the lie this route exists
        # to remove. Nothing else in the renderer is gated on it, so
        # gating anything else here would hide a working surface.
        "session_interrupt": 1,
        # A CONFIGURATION RUN can be started from the Agents/Teams page: an
        # additive ``purpose: "agents-config"`` on ``POST
        # /v1/desktop/sessions`` (stamped with the hidden ``agent-config``
        # origin) plus the server-owned tool declaration and preamble that give
        # the run its reach.
        #
        # ITS OWN KEY, not a bump of an existing one, by the rule
        # ``interrupt-turn`` states for ``session_interrupt`` above: an older
        # backend answers an unknown field on ``CreateSession`` with a 422
        # (``Input`` is ``extra="forbid"``), so a renderer that sent the body
        # ungated would turn "this backend cannot do it" into a broken create.
        # The page reads this key and, without it, keeps the structured editor
        # as the only path — which is exactly the release-skew property the
        # sibling UI PR is built to rely on.
        #
        # The run ALSO needs ``session_interrupt`` (to stop a turn) and the two
        # catalogue keys (to show what a run changed). Those are existing keys
        # and are deliberately not re-declared here: a client requires the
        # conjunction, it does not get a second spelling of the same fact.
        "agents_config": 1,
        # The configuration run can also revise the operator's OWN skills: its
        # declaration names the opt-in `skill` tool (list/show/create/update,
        # through the same write path as `skill_write`). ITS OWN KEY for the
        # reason `agents_config` states: an older backend has `agents_config`
        # but builds no `skill` tool, so a run there would answer "I can't edit
        # skills" -- the Skills tab must not mount its composer against it.
        # The renderer requires it together with `agents_config` and
        # `skill_library` (its settle diff reads the skills list).
        "agents_config_skills": 1,
        # Durable conversation pins: the `pinned` flag on every catalogue
        # row, and POST /v1/desktop/sessions/{id}/pin.
        #
        # ITS OWN KEY, not a bump of `session_catalogue`, by the rule
        # `session_search` states above: an EXISTING surface must keep
        # working against a backend that lacks the new one, and here that
        # surface is the whole chats list. Bumping `session_catalogue` to
        # 4 would hide a working catalogue behind an update it does not
        # need, and no EXISTING key's shape changes — `sessions` gains
        # rows (see below) without gaining a field.
        #
        # STILL 1, AND THAT IS NOT AN OMISSION. `sessions` on this route
        # now also carries pinned conversations the page did not reach,
        # which a client MUST read to render a pin made on an older
        # conversation; that is a change to what the contract contains,
        # not to the contract's shape, and the number has never been
        # RELEASED — this key and the route that reads it are landing in
        # the same unreleased window, and #1200/#1214 are still open. A
        # bump to 2 would advertise a difference from a version no client
        # has ever talked to, which is a migration nobody can perform.
        # What the number gates is unchanged: absent ⇒ no affordance, no
        # slot, no handler; present ⇒ the row's `pinned` flag is readable
        # and settable, and `sessions` is complete for the pinned set.
        #
        # NOT gated on `desktop_feed` either, because the two answer
        # different questions: the pin is durable state the renderer has
        # to be able to READ, while the feed is only how fast it learns
        # that someone else changed it. A backend with the route and no
        # feed must still show pins — its ≤30 s safety poll picks them up.
        #
        # Absent ⇒ the renderer mounts NO affordance at all: no pin slot,
        # no hover reveal, no handler (`session_interrupt` above is the
        # precedent, and for the same reason). A DISABLED pin would be
        # worse than an absent one — the row's control slot exists, so the
        # user would read it as a feature they have not unlocked, and a
        # permanently reserved empty slot costs every row width to
        # advertise nothing.
        "session_pins": 1,
        # Whether a session can be ARCHIVED: hidden from every default
        # listing and from search, still resumable by id.
        #
        # ITS OWN KEY rather than a bump of `session_catalogue`, on the
        # rule that entry states: every catalogue key above publishes a
        # VERSION of a surface whose older form still works, while this
        # one is a capability that is either there or not. A renderer
        # reading it gets the archive control, the `archived` flag on
        # rows and the `include_archived` parameter; a renderer that does
        # not has an older backend, whose catalogue rows have no such
        # flag to merge and whose routes would 404 a control the user
        # could press. Absent => no affordance, no slot, no handler.
        #
        # A NEW KEY RATHER THAN A BUMP, and that is the fail-closed half:
        # the archive is not a shape change to the catalogue (the rows
        # are the same rows, one field richer, and that field is ADDITIVE
        # — an older renderer ignores it), so bumping would hide a
        # catalogue that works perfectly well from a client that predates
        # the feature.
        "session_archive": 1,
        # Whether a session can be PERMANENTLY DELETED.
        #
        # SEPARATE FROM `session_archive`, deliberately, even though
        # this change ships both: the two are not one capability wearing
        # two names. Archive is reversible and receipt-free; delete is
        # irreversible, carries a confirmation the client must render and
        # can be refused with a sentence (409) the client must be able to
        # SHOW. A client that could archive but not delete is a
        # representable product, and a single key would make that
        # impossible to express — the same argument `session_search`
        # makes for not riding `session_catalogue`.
        "session_delete": 1,
        # This machine's tunnel and Radient-login state:
        # `GET /v1/desktop/tunnel`, plus `radient_login` and
        # `tunnel_remedy` on `GET /v1/auth/status`.
        #
        # ITS OWN KEY, and it gates one narrow thing: whether the
        # account section may tell a user that their stored Radient
        # login is no longer accepted for remote access, and whether the
        # tunnel panel may show a connector state at all. The question
        # those answer is about THIS MACHINE, which the rest of the auth
        # surface cannot answer — a row can be `configured` with an
        # unexpired access token and still be refused by the identity
        # provider.
        #
        # Absent ⇒ the renderer shows no tunnel state and no sign-in
        # callout, and the account section keeps its current wording
        # (which is not wrong, only incomplete). It must NOT treat an
        # absent key as "the tunnel is fine": a backend that has never
        # heard of this route cannot be asked, and a green claim nobody
        # made is worse than the silence.
        #
        # NOT a bump of `auth`: nothing on that surface changes shape,
        # an old renderer ignores the extra fields, and bumping would
        # hide a working sign-in flow behind an update it does not need.
        "tunnel": 1,
        # Explicit setup is a separate capability. Older renderers/backends
        # retain health/sign-in behavior; only this key admits the new account-
        # pinned quote/run affordance, never an automatic poll-side mutation.
        "tunnel_setup": 1,
        # `GET /v1/desktop/mobile/password`: the desktop's "Show phone
        # password" under "Using your own tunnel?". Its own key because the
        # route is new and additive: an older backend has no way to answer,
        # so ABSENT ⇒ the renderer keeps pointing at `lop mobile password` in
        # a terminal rather than showing a button that 404s. The read is on
        # click only, never cached or prefetched (see the route's module doc
        # for why the desktop bearer may read this secret at all).
        "mobile_password_read": 1,
        # `GET /v1/desktop/mobile/doctor`: the read-only, redacted phone-access
        # diagnosis (`mobile/doctor.py`) behind the desktop's "Copy
        # diagnostics" button. ABSENT => the renderer hides the button; an older
        # backend has no route to call.
        "mobile_doctor": 1,
        # Turning on phone approvals (operator authority) without a terminal
        # (design v2 §6, C3): `GET/POST /v1/desktop/operator/setup`. Its own
        # key so a renderer shows [Turn on phone approvals] only against a
        # backend that has the gesture-only route; an older backend keeps the
        # renderer's existing copy. Desktop-only (DESKTOP_ONLY_FEATURES): the
        # phone relay serves no such route.
        "operator_setup": 1,
        # `remedy.kind` on `GET /v1/desktop/tunnel`, the setup route's new kinds
        # (`open_console`, `wait_network`, `wait_radient`) and the reconnect /
        # lapsed-billing steps, plus `kind` on the gateway's 503 body. ABSENT ⇒
        # the renderer keeps its command/url-only remedy handling: an older
        # backend sends no `kind` there, and a renderer that guessed one from a
        # sentence would offer a button the backend never promised.
        "tunnel_remedy_kinds": 1,
        # THE MESH, and both keys gate AFFORDANCES rather than shapes.
        #
        # `peers` is the peer catalogue's key (mesh-session-mobility.md
        # §9.3, `mesh-ui.md` §2.6): the `GET /v1/desktop/peers` route, the
        # `include_peers` parameter on the session list, the flat
        # `locality`/`owner_device*` fields on every row, the peer `peer`
        # on create, and the Networks tab's data. ABSENT ⇒ no peer
        # sections and no remote marks at all — and the `Peers` group must
        # be NOT MOUNTED rather than mounted-empty, because a reserved
        # empty section advertises a feature the user does not have (the
        # argument `session_pins` already makes).
        #
        # `session_transfer` is ITS OWN KEY, not a bump of `peers`, by
        # the rule `session_search`/`session_delete` state above: a
        # backend can show a peer's sessions and be unable to move one,
        # and on `peers` alone the renderer would draw its
        # `Move a chat here…` row against a route that 404s. Absent ⇒ the
        # control is not mounted and the list is not offered.
        #
        # ADVERTISED UNCONDITIONALLY, including on a machine in no
        # network, because the KEYS answer "what can this backend do"
        # rather than "is this machine in a mesh": a renderer that had to
        # ask a second question would gate its own controls on a
        # configuration read it cannot make. A device in no network
        # answers an empty catalogue, and an empty catalogue mounts
        # nothing.
        "peers": 1,
        "session_transfer": 1,
        # The move's WORKING-SET GATE (docs/design/move-working-set.md §11.1):
        # ``POST /v1/desktop/sessions/{id}/transfer/preflight`` and the
        # ``confirm_working_set``/``without_working_set`` transfer fields. Its own
        # key, per this file's rule: the old dialog keeps working byte for byte and
        # meets an honest ``working_set_unconfirmed`` refusal (with the manifest)
        # only for a session that has git worktrees to account for.
        "session_transfer_working_set": 1,
        # The preflight's DESTINATION PROBE (move-working-set.md §11.1): each
        # ``working_set.worktrees[]`` row carries the destination's own
        # ``clone_check`` answer (``ok``/``destination_cannot_fetch``/``_push``/
        # ``_clone``/``unknown_destination``/``no_remote``), optional
        # ``https_rewrite``/``remedy``/``missing_tools``, and the block carries
        # ``destination_probe``. Additive members of the same mapping; a renderer
        # without this key simply does not show them.
        "session_transfer_working_set_probe": 1,
        # The PROJECT primitive (`/v1/desktop/projects*`, the ``project``
        # tool and ``/project``). ONE key gating both the affordance and
        # the reads: the Projects tab, its CRUD dialogs and the
        # ``@project:`` picker section all hang off this surface, and an
        # older backend has no routes to answer any of them.
        #
        # Absent ⇒ no Projects destination and no project rows in the
        # ``@`` picker, which is the honest degradation: an older
        # backend does not know what a project is. Its own key rather
        # than a bump of anything above it, by the rule every neighbour
        # states — nothing on an existing surface changes shape here.
        #
        # 2 ADDS THE SERVER-SIDE SEARCH AND TIMELINE DOCS
        # (``GET .../projects/search``, ``GET .../projects/timeline``).
        # ADDITIVE by every rule above: every version-1 call keeps its
        # exact behaviour, so a client gates ONLY the two new calls on
        # ``>= 2`` — a version-1 client never asks them, and a version-1
        # backend answers nothing a version-2 client needs by leaving it
        # its local matcher and its per-row fan-out (the documented
        # degraded modes, never 404 loops).
        # AIDA (the built-in chief of staff): the sidebar row, the
        # `/aida` command handling, and the `/v1/desktop/aida` routes
        # — design §4's frozen pair (capability + route contract).
        #
        # ONE KEY GATES BOTH HALVES, by the rule `projects` states
        # above: a row that opened a route an older backend does not
        # serve is a dead end, and a served route with no row is an
        # orphan. Absent ⇒ no row, no command handling, and the UI
        # must not call the route at all; a client that typed `/aida`
        # at such a backend keeps today's behaviour (the word is
        # prose to it — its registry has no such entry).
        #
        # `1` IS THE FEATURE'S FIRST VERSION, not the contract's: the
        # route shape is frozen in the design, so a later change to
        # it bumps this key. NOT a bump of `commands`: nothing on the
        # command surface changes shape — an older renderer simply
        # never hears of this word.
        "aida": 1,
        # THE LIBRARIAN: the Library header's status/"Organize now" row and the
        # `/v1/desktop/librarian` pair. ONE key for both halves by the same rule
        # `projects` states — a row that opened a route an older backend does
        # not serve is a dead end, and a served route with no row is an orphan.
        # `1` is the feature's first version; the route shape is frozen.
        "librarian": 1,
        "projects": 2,
        # THE ONBOARDING APPROVAL SURFACE: GET /v1/desktop/approvals plus the two
        # decision posts (POST /v1/desktop/approvals/{id}/approve|deny). ONE key
        # for the family because it is one contract revision and one flow: a
        # renderer that can draw the card is the renderer that can answer it.
        #
        # WHY A KEY AT ALL: the routes are ADDITIVE (an old renderer never calls
        # one), so this gates nothing on an old client — it is how a renderer
        # learns the surface EXISTS before it builds a Mesh-tab affordance whose
        # POST would 404 on a backend without it. Absent, the tab simply has no
        # approval affordance, which is the pre-onboarding state.
        "approvals": 1,
        # RADIENT GUARD ON THE DESKTOP PLANE: `GET /v1/desktop/guard` and its writes
        # (`routes/desktop_guard.py`, contract `docs/design/guard-desktop-routes.md`).
        # ITS OWN KEY, not a bump of `approvals`: the pending `guard_consent` card
        # already rides `approvals`, and a renderer must be able to ask whether the
        # status/revoke/share-again routes exist before it draws a Guard panel whose
        # calls would 404 on an older backend. It says the ROUTES exist, not that
        # Guard applies to this account (that is the status route's `mode`).
        # ALSO REPUBLISHED BY THE PHONE RELAY (deliberately NOT in DESKTOP_ONLY_FEATURES): the
        # relay serves the same engine at `/api/guard*` (`mobile/guard_relay.py`, slice L2d), so
        # the same key tells a phone those routes exist. The relay still withholds it unless it
        # actually mounted them (`mobile/daemon._GUARD_TWIN_MOUNTED`), so a relay that failed to
        # load the twin never points a phone at a 404. The base path differs per plane
        # (`/v1/desktop/guard` vs `/api/guard`); the key means "this plane's Guard routes".
        "guard": 1,
        # The paired plane does not admit this device-local purpose.
        "guard_work_false_positive": 1,
        # Existing signed SSH onboarding, surfaced without a new trust engine.
        "mesh_onboard": 1,
        # TYPED CREDENTIAL APPROVAL: `POST /v1/desktop/approvals/{id}/approve-credential`
        # (review -> sign -> apply in one call, phase-by-phase answer) and
        # `.../apply-credential` (the retry of a signed card), plus the `typed_approval`
        # block on a credential row. ITS OWN KEY, not a bump of `approvals`: a renderer
        # without it keeps the CLI-remedy card (`can_approve_here: False`) and never
        # POSTs a body this backend would not understand.
        "credential_approvals": 1,
        # PHONE PAIRING BY APPROVAL (pairing design v2 §1-§2): the `pairing` block on a
        # `pair_phone` row, `POST /v1/desktop/approvals/{id}/pair-ack` (typed code or,
        # on an edge-attested request, "codes match"), `GET`/`DELETE
        # /v1/desktop/devices`, and the feed's `approvals.pair_request`. Its own key so
        # a renderer that lacks it never posts a pair-ack body an older backend 404s.
        "phone_pairing": 1,
        # MESH PAIRING FROM THE MESH APPROVALS (design mesh-pairing-approvals §3.3):
        # `GET /v1/desktop/mesh/pairings`, `POST .../{side}/{invite_id}/answer` (app
        # attestation required; 403 `pairing_needs_app` otherwise), and the feed's
        # `approvals.pairing_id`. Its own key so a renderer without it never shows a
        # card an older backend cannot serve.
        "mesh_pairing": 1,
        # Signed profile continuations disclose/apply through the same inbox.
        "profile_approvals": 1,
        "profile_proposals": 1,
        # Batch proposal accept/reject and batch gate answers: one HTTP round-trip
        # for N items; separate keys so older renderers never 404 an unseen route.
        "profile_proposal_batch": 1,
        "session_answer_batch": 1,
        # THE ONE DIAL on the projects surface: `POST
        # /v1/desktop/projects/{key}/request-update`, which asks the linked
        # sessions for a progress update through the same peer-send core the
        # `send` tool uses (mailbox drop + wake). ITS OWN KEY, not a bump of
        # `projects`, by the rule that entry states above: a renderer that
        # does not see it keeps working against a backend without the route —
        # the tab, its CRUD and its picker rows are untouched — it simply
        # shows no request-update action. Absent ⇒ no action anywhere; a
        # client that shows one against an older backend would be offering a
        # route that 404s.
        "projects_request_update": 1,
        # THE DELIBERATE FORCE-CLOSE DOOR on the projects surface: `force_done`
        # on `PATCH /v1/desktop/projects/{key}` (and the relay's `PATCH
        # /api/projects/{key}`), plus the `project_done_incomplete` refusal code
        # (with the `incomplete` names) and the `forced_done` flag on the PATCH
        # answer. Before it, the `done` gate's refusal told the caller to "pass
        # force_done=true" while `ProjectPatch` (`extra="forbid"`) 422'd that
        # very field, so no desktop or phone client could ever close a project
        # over open milestones. ITS OWN KEY, not a bump of `projects`, by the
        # rule above: an older renderer keeps working untouched, and a client
        # must NOT offer a force it cannot send — on a backend without this key
        # the body would be rejected as an unknown field. Absent ⇒ no
        # "close anyway" affordance anywhere.
        "projects_force_done": 1,
        # THE REVERSE LOOKUP on the projects surface: `GET
        # /v1/desktop/sessions/{id}/projects`, the projects one chat is linked
        # to (work OR coordination membership, `projects_for_session`), as
        # listing rows in the listing's order — what the chat view's "Linked
        # projects" canvas tab paints. ITS OWN KEY, not a bump of `projects`,
        # by the rule above: an older renderer is untouched, and a newer one
        # against an older backend sees the key absent and hides the tab
        # rather than calling a route that 404s. Desktop-only
        # (DESKTOP_ONLY_FEATURES): the phone relay serves no such route.
        "projects_by_session": 1,
        # TEMPORARY CHATS (``session/temporary.py``): `temporary` on
        # `POST /v1/desktop/sessions` and `POST /api/sessions/start`,
        # `include_temporary` on the session lists, the
        # `POST …/sessions/{id}/temporary` toggle, the `temporary` object on
        # every row and snapshot, and the `session_temporary(_deleted)` codes.
        # NOT desktop-only, so the relay republishes it. The
        # `projects_force_done` precedent: absent ⇒ no toggle, no pill, no
        # group, no ⌘⇧N and no palette entry, and the client never sends
        # `temporary` or `include_temporary` — `Input` models are
        # `extra="forbid"`, so an ungated send would 422.
        "temporary_chats": 1,
        # THE SILENT INPUT-METADATA CARRIAGE: `input_mode`/`input_path` on a
        # message body (`POST /v1/desktop/sessions/{id}/messages`) and onto the
        # durable user row. ONE key un-gates BOTH fields, because they landed
        # as ONE contract revision (the mode axis plus the reserved route
        # slot): a client that may send one may send the other, and a second
        # key would only create a state where half the contract is negotiable.
        #
        # WHY A KEY AT ALL: `Prompt` is `extra="forbid"`, so an ungated send to
        # an older backend would 422 the user's own message. Gated, the
        # composer omits the fields and behaves exactly as today — absence is
        # the legacy path, not a degraded one.
        #
        # THE ATTACH-WIRE HALF OF THE SAME NEGOTIATION is `input-mode-v1` in
        # the owner record (the mobile stream reads that string; the desktop
        # renderer reads this key). Two faces, deliberately separate: they
        # gate two different wires, and neither implies the other.
        "input_mode": 1,
        # THE BUSY-SEND DELIVERY MODES: the optional ``delivery`` enum on a
        # message body (`POST /v1/desktop/sessions/{id}/messages`,
        # ``Prompt.delivery``) -- ``steer`` (today's urgent behaviour),
        # ``queue`` (never cancels a running tool), ``both`` (``queue`` until it
        # has waited, then urgent). WHY A KEY -- the `input_mode` argument
        # verbatim: `Prompt` is `extra="forbid"`, so an ungated send to an older
        # backend would 422 the user's own message. Gated, the composer omits
        # the field and steers exactly as today; absence is the legacy path.
        #
        # THE ATTACH-WIRE HALF is `busy-delivery-v1` in the owner record (the
        # mobile stream reads that string; the desktop renderer reads this
        # key). Two faces, deliberately separate: they gate two different
        # wires, and neither implies the other.
        "busy_delivery": 1,
        # IMAGES ON A QUEUED-ASK ANSWER: the optional ``images`` list on
        # ``POST /v1/desktop/sessions/{id}/answers`` (``Answer.images``, the
        # Other door's attachments), plus the ``attachments`` refs the folded ask
        # rows then carry. WHY A KEY -- the ``input_mode`` argument verbatim:
        # ``Answer`` is ``extra="forbid"``, so an ungated send to an older backend
        # 422s the user's own answer. Gated, the answer card draws no attach
        # affordance and behaves exactly as today; absence is the legacy path.
        #
        # THE OWNER-SIDE HALF is a different negotiation on a different wire: the
        # runtime advertises ``ask-attachments-v1`` in its record and the sender
        # REFUSES, rather than strips, when it is missing (a runtime outlives the
        # daemon that serves this route, so this key being present does not prove
        # the owner behind a given session can keep the pictures).
        "ask_attachments": 1,
        # PUTTING A QUEUED ASK AWAY from the desktop: `dismiss` + `reason` on the
        # `POST /v1/desktop/sessions/{id}/answers` body, accepted on an OPEN ask
        # while the agent is running (SA-D5, design §15, 2026-10-23).
        #
        # WHY A KEY -- the `ask_attachments` argument verbatim: `Answer` is
        # `extra="forbid"`, so a renderer that offered Dismiss against an older
        # backend would 422 the user's own tap. Gated, the card draws no Dismiss
        # affordance and behaves exactly as today, which is also the pre-feature
        # state for an operator whose runtime predates the engine half.
        #
        # THE OWNER-SIDE HALF is not negotiated separately, and that is deliberate
        # rather than an omission: unlike an answer's attachments (which a runtime
        # must be able to keep, so `ask-attachments-v1` rides the owner record),
        # the dismissal is settled by whichever door answers -- the no-boot cold
        # door on this device, or the live op on the owner -- and an older owner
        # simply refuses in the queue's own words, which the card shows inline.
        "ask_dismiss": 1,
        # WHETHER A QUEUED-ASK ANSWER CAN AUTHORISE A DELETE: the boolean
        # ``consent_bearing`` on the answer receipt of
        # `POST /v1/desktop/sessions/{id}/answers` (answer, revise, decline).
        # True only when this backend holds the operator capability of the
        # runtime it answered (it started that runtime) and presented the proof;
        # False means the runtime stamped the answer `unverified`, which the
        # dangerous-delete guard never reads as consent (incident a-48e3,
        # 2026-11-16: a runtime started by the wake supervisor, answered from the
        # desktop card). WHY A KEY: the field is additive, so a renderer must
        # tell "older backend, unknown" (key absent) from "this answer is not
        # consent-bearing" (key present, field False) before it shows a caveat.
        # Computed server-side only; a hint for the card, never consent itself.
        "ask_consent_bearing": 1,
        # THE SPEECH SURFACE: `GET /v1/stt/paths` (the ordered cascade report)
        # and `POST /v1/stt/transcriptions` (the executor, with its 409
        # `stt_unavailable` structured refusal), plus the audio-accepting
        # message body the recording door rides (`Prompt.audio`, v1: at most
        # one block per send). ONE key for the family because they are one
        # contract revision: a client that can read the report is the client
        # that can send the recording, and half the contract is not a state
        # worth negotiating.
        #
        # WHY A KEY: `Prompt` is `extra="forbid"`, so an ungated audio send to
        # an older backend would 422 the user's own message; absent, the mic
        # stays off and the client keeps its text path. The LEGACY Radient
        # transcription route is untouched by all of this and remains the
        # ungated path for a client that has it.
        "stt": 1,
        # Opt-in composer takes can transfer opaque receipts via Prompt.
        # Do not bump stt: existing clients parse the generic rung list strictly.
        "stt_receipts": 1,
        # THE VOICING SURFACE: `GET /v1/tts/paths` (the synthesis availability
        # report) and the `voice_descriptor` block the speak-aloud route sends
        # to the hub. A SEPARATE key from `stt` rather than a bump of it: the
        # two directions ship independently (STT is merged and in use; voicing
        # lands after it), and a client that can read one report is not
        # necessarily the client that can send the other's payload. Both are
        # additive — an absent key means the surface is not there, which is the
        # pre-voicing behaviour rather than a degraded one.
        "tts": 1,
        # TURN SUPPLEMENTS ("Highlights"), the STATIC HTTP flag: the contract (event,
        # row, capability strings, document assembler) is in this build. The document
        # routes are 404 stubs until lane C2 fills them in, and nothing emits a
        # supplement until lane C1, so no renderer is yet answered. It is deliberately
        # NOT the attach gate --
        # live events and projected rows ride the ``supplements-v1`` capability on
        # the owner record ANDed with the viewer's own declaration (see
        # ``supplements.contract.negotiated``) -- so a renderer reads this key to decide
        # whether to ASK, and the capability decides whether it is ANSWERED. No
        # released renderer reads it; lane C1 puts it behind the ``LOP_SUPPLEMENTS``
        # kill switch the way ``references`` is.
        SUPPLEMENTS_FEATURE_KEY: SUPPLEMENTS_FEATURE_VERSION,
        # THE PER-SESSION CODE-REQUEST SURFACE: `GET
        # /v1/desktop/sessions/{id}/code-requests` (this conversation's PRs/MRs, from the
        # derived index) plus its `/refresh` child. ONE key for the family, because the
        # read and the refresh are one contract revision: a renderer that can draw the
        # list is the renderer that owns the Retry affordance.
        #
        # WHY A KEY AT ALL: the routes are ADDITIVE — an older renderer never calls one —
        # so this gates nothing for an old client. It is how a renderer learns the surface
        # EXISTS before it builds a rail item or a chip whose query would 404 on a backend
        # without it. Absent, the conversation shows no code-request affordance at all,
        # which is the pre-feature state rather than a degraded one.
        #
        # `1` IS THE FEATURE'S FIRST VERSION, not the contract's: this slice's rows are
        # link-only, and the adapter slice that adds remote state is expected to widen the
        # row (an additive field) rather than bump this key — a renderer that can read
        # link-only rows can read a fuller one.
        "code_requests": 1,
        # AGENT PROFILE PICTURES: `GET/PUT/DELETE /v1/agents/{id}/avatar`, the `avatar`
        # block on agent rows, `agent_id`/`avatar_sha256` on session rows and the
        # `agent.avatar.changed` desktop-feed frame (contract: `local_operator.agent_avatar`).
        # ADDITIVE; the key is how a renderer learns the editor's PUT exists before it
        # offers an upload that would 404/405 on an older backend. Absent: glyph only.
        "agent_avatar": 1,
        # `?size=64|128|256` on `GET /v1/agents/{id}/avatar` (core and the phone
        # relay): a LANCZOS-downscaled variant with an ETag of `"<sha>-<size>"`, so a
        # client asks for the smallest variant >= CSS px x devicePixelRatio instead of
        # the 512px original. Its own key, not a bump of `agent_avatar`: an older core
        # ignores an unknown query and would silently serve the original, which is
        # harmless, but a client must know to expect the sized ETag/body.
        "agent_avatar_sizes": 1,
        # `GET /v1/desktop/sessions/{id}/notification-avatar?size=64|256&theme=light|dark`:
        # the OS-banner image for a session bound to an agent with its own stored
        # picture (picture + LO corner badge, no agent marker). Own key so a
        # desktop facing an older core posts today's banner instead of 404-probing
        # every notification; a 404 from a newer core means "no picture" only.
        "desktop_session_notification_avatar": 1,
        # THE PER-SESSION FILE INDEX: `GET /v1/desktop/sessions/{id}/files` (the files this
        # conversation and its subagents produced: written, edited, command outputs,
        # screenshots, downloads, generated images/videos and Highlights callouts, derived
        # from the journal, paged, filtered and sorted) plus its
        # `POST …/files/{file_id}/materialise` child (copy a digest-only artifact out to a real
        # file under the session scratchpad). ONE key for the pair, as `code_requests` does:
        # a renderer that can list artifacts is the renderer that owns the "save/open" action.
        #
        # WHY A KEY: the routes are ADDITIVE, so this gates nothing for an old client. It is how
        # a renderer learns the surface EXISTS before it issues a query that would 404 on a
        # backend without it. ABSENT MEANS the Files view builds from its own transcript scan
        # exactly as before, and the renderer MUST NOT call the route (it would 404). A 404 from
        # a backend that advertised the key is a broken backend, not a slow one: treat it as
        # definitive "unsupported" for the session.
        #
        # `1` is the feature's first contract revision; new row fields are additive and do not
        # bump it.
        "session_files": 1,
        # REMOTE FILES PARITY (docs/design/remote-files-parity.md §6): a PEER's conversation
        # answers like a local one — transcript attachments/waveforms/supplements fetched on
        # miss (504 retryable, 409 permanent), `…/files` and `…/user-attachments` listed by the
        # owner with `remote`/`origin_device`/`remote_read`/`remote_unreadable` on each row, and
        # the peer-only `…/files/{id}/content` and `POST …/files/{id}/download` routes.
        # ABSENT MEANS a peer's Files panel is still `state: "unsupported"` and the renderer
        # keeps today's message. `1` is the first contract revision.
        "remote_files": 1,
        # THE USER-ATTACHMENT INVENTORY: `GET /v1/desktop/sessions/{id}/user-attachments`,
        # every document and picture the PERSON attached to the conversation, scanned from the
        # whole journal (`session/user_attachments.py`). Its OWN key rather than a bump of
        # `session_files`: that index is the agent's OUTPUT and its key promises nothing about
        # inputs, so a backend with `session_files` but not this route must be recognisable.
        # ADDITIVE: an older renderer never calls it. ABSENT MEANS the canvas builds its
        # Attachments section from the history rows it has loaded and must not call the route
        # (it would 404) - nor present that partial list as complete.
        # `1` is the first contract revision; item fields are additive and do not bump it.
        "session_attachments": 1,
        # The global, cross-conversation Library: list/detail/metadata/tags/
        # content. Its OWN key rather than a bump of `session_files`: the
        # surfaces (desktop sidebar, TUI /library, phone web, Expo) are new
        # destinations, so an older backend must be recognisable as "no
        # Library" and the renderer must not offer the destination at all.
        # Absent means the surface does not exist — not a degraded Files view.
        # `1` is the first contract revision; row/occurrence fields are
        # additive and do not bump it.
        "library": 1,
        # THE OPERATOR'S INBOX (`docs/design/notifications-inbox.md`): the
        # `/v1/desktop/notifications` routes (list, count, detail, PATCH, seen)
        # over the items agents raise with `notify` plus the open asks, and the
        # `notifications` invalidation frame on `GET /v1/desktop/events`. Its OWN
        # key: the page, the sidebar destination, the `/notifications` slash
        # destination and the feed branch are all NEW surfaces, so a renderer
        # must recognise an older backend as "no inbox" and offer none of them
        # (the sidebar strips the `notifications` id on save unless this key is
        # present, decision D10). `1` is the first contract revision; item and
        # answer fields are additive and do not bump it. Served to the relay
        # through `_feature_flags()` like every key here.
        "notifications": 1,
        # THE NATIVE SEEN DOOR (D11): this core's inbox accepts per-item
        # ``evidence.surface: "native"`` receipts — touch/press/scroll edges
        # re-checked exactly like the desktop's, recorded as ``in_view`` with
        # their surface. It exists as its own key because the CONSUMER is the
        # relay: the phone turns its receipt feed on only when this is present,
        # and a core that predates it must be recognisable as "no native
        # receipts" rather than silently refusing every one (the refusal native
        # #117 would retry every 500 ms). ``1`` is the first contract revision.
        "notifications_seen": 1,
        # THE DESKTOP SIDEBAR'S DESTINATION LAYOUT: the route pair
        # `GET`/`PUT /v1/desktop/sidebar-layout` over one stored preference (the
        # rows above the `More` fold and the rows below it). ADDITIVE — an older
        # renderer never calls either route — so it gates nothing for an old
        # client; it is how a renderer learns the surface EXISTS before it
        # offers drag handles or a row menu whose save would 404. Absent, the
        # client MUST NOT offer customisation at all and draws the fixed default
        # order: a drag the backend cannot persist is worse than no drag.
        # `1` is the first contract revision; a future stored field is additive
        # and does not bump it.
        "sidebar_layout": 1,
        # THE PRE-EMPTIVE QUOTA NOTICE: `GET /v1/desktop/quota-notice`, the
        # empty-session advisory that the selected account has no quota left
        # (design: "pre-emptive no-quota notice"). Its OWN key rather than a
        # bump of `catalogues`/`auth`, by the rule `code_requests` states
        # above: the route is ADDITIVE — an older renderer never calls it —
        # so this gates nothing for an old client. It is how a renderer
        # learns the surface EXISTS before it mounts the notice line and
        # starts a refetch cycle whose request an older backend answers with
        # a 404. Absent, the empty session renders exactly as today, with no
        # notice affordance and no request; that is the pre-feature state
        # rather than a degraded one. The renderer must also treat a 404 as
        # definitive (show nothing, do not retry), because a backend that
        # answers this key yet 404s the route is broken, not slow.
        "quota_notice": 1,
        # THE QUEUED ASIDE ADOPT (decision D4): `POST .../asides/{id}/adopt` made
        # while the conversation is mid-turn answers `status: "queued"` and the
        # pair lands at the turn's safe boundary as a `history_delta`, instead of
        # the plain-RuntimeError 503 an older backend gives; a state that cannot
        # defer is a typed 409 `aside_adopt_refused`. The renderer enables its
        # mid-turn adopt control only when this key is present, so an older
        # backend keeps today's disabled state.
        "aside_adopt_queue": 1,
        # NOTIFICATION SOUNDS (notification-sounds design §3.4):
        # `/v1/notification-sounds*`, the list of built-in and custom sounds,
        # the audio rendered at a volume, and add/rename/remove of the user's
        # own sounds. ADDITIVE, so it gates nothing for an older renderer;
        # absent, the desktop keeps today's behaviour (no sound picker, the
        # selection still editable through `settings.list`). Selection, volume
        # and on/off are NOT on these routes: they stay on `PATCH
        # /v1/settings/{key}`, the one write funnel.
        "notification_sounds": 1,
        # TEAM BRIDGE CARD BODIES (bridge-body design §4): `GET
        # /v1/desktop/sessions/{id}/bridge-cards/{entry_id}/body` and the relay's
        # `/api/sessions/{id}/bridge-cards/{entry_id}/body` answer the admitted
        # body (or held/refused/pending state) behind one inbound bridge card.
        # Shared by desktop and relay because both serve the route. Absent, a
        # client keeps today's "body unavailable" copy.
        "team_bridge_card_body": 1,
        # THE OPEN RECEIPT'S SURFACE LABEL: `POST
        # /v1/desktop/interactions/receipt` accepts the optional closed
        # `surface` label (`desktop` | `relay-web` | `native`, the one
        # vocabulary `interaction_timing.ReceiptSurface` owns) and the logger
        # carries it onto the recorded `op:"receipt"` row. ITS OWN key because
        # the route model keeps `extra="forbid"`: an older backend answers 422
        # to a body carrying `surface` and the whole receipt is dropped, so a
        # renderer adds the label only when this key is present and against an
        # older core sends today's exact, byte-identical body. ADDITIVE — a
        # client that predates the key ignores it and sends nothing new.
        "receipt_surface": 1,
        # THE PICK/ANSWER RECEIPT KIND: `POST /v1/desktop/interactions/receipt`
        # accepts the optional closed `kind` (`open` | `model` | `effort` |
        # `answer`) with its bounded `join_id` (the settings-intent `request_id`
        # UUID or the answer intent id) and the `ack_ms`/`confirmed_ms` stamps
        # on the recorded `op:"receipt"` row. ITS OWN key for the same reason
        # `receipt_surface` has one: the route model keeps `extra="forbid"`,
        # so an older backend answers 422 to a body carrying the new fields
        # and drops the receipt; the renderer therefore sends them only when
        # this key is present. ADDITIVE -- a client that predates the key sends
        # today's byte-identical open receipt and nothing for picks/answers.
        "receipt_kind": 1,
        # REMOTE COMPUTE (preview): the affordance that offers to run work on
        # Radient-hosted compute. CONDITIONAL, because unlike every build fact
        # above this one must not be advertised while it is switched off: the
        # bit is what a renderer gates its remote destination on, and a client
        # that saw it on an install whose owner has not opted in would offer to
        # send that owner's work off the device. It follows the LIVE setting
        # (``remote_compute.is_enabled`` reads ``config.yml`` per call, the way
        # ``references`` follows its kill switch), so disabling withdraws the
        # affordance at the next negotiation, not the next restart.
        # Absent ⇒ no remote destination and no request to build — the
    }


def live_feature_flags() -> dict[str, Any]:
    """The keys whose PRESENCE is a live runtime fact, resolved on EVERY call.

    The imports stay INSIDE this function, not at module scope -- see the
    module docstring: ``local_operator.references`` reaches ``tools.builtin``
    (~160 ms), and deferring it keeps that off ``lop serve`` startup. Each
    reader is the single owner of its switch and is CALLED rather than re-read,
    so this map and the behaviour of THIS process cannot disagree.

    Never memoise the result: a caller that pinned it would keep advertising a
    feature after its switch was turned off.
    """
    # IMPORTED HERE, NOT AT MODULE SCOPE -- see the module docstring. The
    # precedents the guard names are ``routes.desktop_profiles`` (imports
    # ``tools.agent_tool`` per profile write) and ``routes.auth`` (imports
    # ``tunnels.report`` per request).
    # Read from the pure-stdlib ``references_flag`` and lightweight
    # ``team_bridge.batch_ready`` leaves so cold ``GET /v1/capabilities`` never
    # pulls in ``tools.builtin``, ``references``, or ``team_bridge.hold_release``
    # (which transitively loads ``store`` / ``model_boundary`` / ``types``).
    import sys

    from local_operator.community import community_enabled
    from local_operator.references_flag import at_references_enabled
    from local_operator.remote_compute import is_enabled as remote_compute_enabled

    try:
        # Honor monkeypatches on ``hold_release.batch_writer_ready`` when that
        # module is already loaded without ever importing it on cold startup.
        hold_release_mod = sys.modules.get("local_operator.team_bridge.hold_release")
        if hold_release_mod is not None and hasattr(hold_release_mod, "batch_writer_ready"):
            batch_writer_ready = hold_release_mod.batch_writer_ready
        else:
            from local_operator.team_bridge.batch_ready import batch_writer_ready

        hold_batch_release = batch_writer_ready()
    except Exception:  # noqa: BLE001 — a capability probe must never break feature flags
        hold_batch_release = False

    return {
        # HELD-MESSAGE BATCH RELEASE: live runtime fact, deliberately a NEW
        # disjoint key rather than overriding static `team_bridge_hold_release`
        # (= 1), because static and live halves are disjoint by contract
        # (`test_remote_compute.py` pins disjointness). Present only while a
        # batch write can produce proofs a live connector (or a new connector
        # from this install) can verify — never cached, re-read per call.
        **({"team_bridge_hold_batch_release": 1} if hold_batch_release else {}),
        # LOCAL OPERATOR COMMUNITY (RFC v2.4 §7.2): the `/v1/desktop/community/*`
        # member door. CONDITIONAL, a live fact like ``remote_compute``: the
        # routes answer `community_disabled` while ``LOCAL_OPERATOR_COMMUNITY``
        # is off (``community.community_enabled`` is the one reader, called here
        # so this map and the routes cannot disagree), and a renderer that saw
        # the key on a dark install would paint a surface that only refuses.
        # Absent ⇒ no community surface, the pre-feature state.
        **({"community": 1} if community_enabled() else {}),
        # REMOTE COMPUTE (preview): the affordance that offers to run work on
        # Radient-hosted compute. CONDITIONAL, because unlike every build fact
        # above this one must not be advertised while it is switched off: the
        # bit is what a renderer gates its remote destination on, and a client
        # that saw it on an install whose owner has not opted in would offer to
        # send that owner's work off the device. It follows the LIVE setting
        # (``remote_compute.is_enabled`` reads ``config.yml`` per call, the way
        # ``references`` follows its kill switch), so disabling withdraws the
        # affordance at the next negotiation, not the next restart.
        # Absent ⇒ no remote destination and no request to build — the
        # pre-feature state, not a degraded one.
        **({"remote_compute": 1} if remote_compute_enabled() else {}),
        # PER-SESSION VOICE MODE (docs/design/qwen-voice.md): the three
        # `/v1/desktop/voice*` routes and the `type: "voice"` frame on
        # `/v1/desktop/events`. Its own key for the rule `code_requests` states:
        # the routes are additive, and this is how a renderer learns they exist
        # before it mounts the voice toggle. Absent, the renderer shows no
        # voice affordance and makes no voice request.
        # 2 (session-voice-groq D3): `/voice/text` returns `segments`, `/voice/speech`
        # returns one WAV segment by `(source, segment)`, and 429s carry
        # `voice_rate_limited`. A renderer on 1 has no speech route.
        "voice": 2,
        # ``@path`` in an ordinary submitted message, which
        # :meth:`Session.prompt` expands into an
        # ``<operator-references>`` block before the model sees the turn
        # (`references.expand_references`; `prompt` is the single
        # expansion site EVERY NON-ASIDE SURFACE reaches — the CLI,
        # headless runs, the server, the scheduler, the mobile service and
        # every subagent — and `references.py`'s docstring counts the
        # other expanding caller, the TUI's aside worker, beside it).
        #
        # WHAT THIS KEY DOES NOT COVER, stated because a client that
        # assumed otherwise would paint a chip over literal text: this
        # server's send route takes ``mode: "prompt" | "steer"``, and a
        # STEER bypasses `prompt` — :meth:`Session.steer` queues the
        # message and expands nothing. `session/session.py` lists the
        # three entry paths that predate the feature and leave an `@path`
        # as inert prose: `steer`, a wake delivery, and an aside FORK —
        # and that last one is true only of the adopted ROW, because the
        # TUI's own aside worker expands the text it hands the model
        # (`tui/app.py`'s `_expand_references` is that call, and
        # `references.py` names it as one of the TWO expanding callers).
        # So the key means "this backend expands a reference in a
        # PROMPT", never "in any text a client sends", and a composer
        # that can send either must withhold the affordance for the
        # steer — which is what the shipped one does, `!busy` beside
        # this gate.
        #
        # THIS IS THE WRITER THE RENDERER HAS BEEN WAITING FOR. The app
        # ships the `@` picker, the inline chips and the composer tip,
        # and withholds all three until a backend advertises this key —
        # so on every backend older than this line the affordance is
        # dark BY DESIGN, `@path` stays the plain text such a backend
        # sends, and the composer says why. The key is the whole switch;
        # nothing else about the app changed to light it up.
        #
        # CONDITIONAL, and — beside ``remote_compute`` above — one of the
        # two keys in this map whose PRESENCE is a runtime fact rather than
        # a build fact.
        # ``LOCAL_OPERATOR_AT_REFERENCES``
        # (:data:`local_operator.references.AT_REFERENCES_ENV`) is a kill
        # switch read per call, so a process told not to expand must not
        # advertise a picker that paints chips for an expansion it will
        # not perform: a client that believed the key would show the
        # user a reference the model never receives, which is the one
        # lie this gate exists to prevent. That variable has exactly ONE
        # reader, :func:`~local_operator.references.at_references_enabled`,
        # which is called here rather than re-read, so this payload and
        # the expansion THIS PROCESS performs cannot disagree.
        #
        # AND THAT LAST CLAUSE IS SCOPED TO THIS PROCESS, which is a real
        # boundary rather than a hedge: a turn is admitted over a socket
        # to whichever process OWNS the session, and a runtime's
        # environment is the snapshot it was spawned with. So a daemon
        # whose switch is on can advertise the key while an owner engaged
        # from a shell that exported the switch off sends the literal
        # `@path`. No value read here can fix that, and it needs no new
        # handling: the owner's behaviour is the same absent-key
        # behaviour a client already implements, and the case that
        # matters — every backend older than this line — is decided by
        # presence alone.
        #
        # ITS OWN KEY rather than a bump, by the rule `session_search`
        # states above: the composer renders perfectly well without it —
        # an unexpanded `@path` is prose the model reads as prose — so
        # gating that working composer on a newer version would take a
        # surface away to advertise nothing. A client that does not see
        # the key must send the draft as typed and offer no affordance.
        **({"references": 1} if at_references_enabled() else {}),
    }
