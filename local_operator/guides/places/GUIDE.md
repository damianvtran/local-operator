---
name: places
description: Find nearby places, routes, ETAs, address lookups and location-dependent local prices/availability/services via Radient Maps — saved location memory, consent vs explicit places.
requires: radient-maps
---

# Places and maps via Radient (`places` tool)

`places` queries Google Places (New), Routes, Geocoding and Static Maps through Radient's
Maps wrapper (`/v1/maps/*`) under Radient's Google billing, billed 1:1 against the user's
Radient balance (`lop login radient` token or `RADIENT_API_KEY`). Users never bring a Google
key. Always keep Google Maps attribution (`Google Maps` brand, `google_maps_url` / `maps_uri`
links, `data_providers` non-Google attributions) visible; never read place details, ratings,
addresses or travel times aloud on voice (`voice_hint` field on results: `Show visually with Google Maps attribution. Do not read place details or travel times aloud.`).

## 1. Explicit location first — touch device GPS only on current-position intent

- Prefer explicit origins for `nearby` (`near`), `search` (query text), `route` (`origin`,
  `destination`, `via`), `geocode`/`locate` when the user already named a place, address,
  intersection or `lat,lng`. Named places need no location consent and never prompt.
- Pass `near: "me"` (or `origin: "me"`, `destination: "me"`, `via: ["me"]`) ONLY when the user
  asks for their current position ("near me", "close to me", "around here", "from where I am",
  "how do I get home from here"). `near` is REQUIRED for `nearby` — omitting it is a local
  `invalid_input` (never a silent GPS prompt). For `route`, `origin` defaults to `"me"` only
  because "how do I get to X" naturally means from current location.
- Never call `places` with `near="me"` just to discover where the user is for an unrelated task,
  and never loop calling `places` after the user declined or ignored a prompt.

## 2. Real-time continuation and async consent (no second user message)

- `near="me"` resolves against the surface the human's latest prompt came from:
  - Phone (`input_surface="mobile"`): targets the originating phone's verified `install_id`
    (or the single known phone when unambiguous; if multiple phones and origin phone unknown,
    returns `location_unavailable` instead of prompting the wrong phone).
  - Browser (`input_surface` web with `browser_id`): targets that exact browser profile via
    `location_prompt` with `target_surface="web"` and `target_device_id=<browser_id>` (the
    browser's `browserId`). Web consent receipts are namespaced under `web:<browser_id>` so
    a web approval never creates or borrows this Mac's `device_gps` receipt. A web turn with
    no `browser_id` returns `location_unavailable` immediately with zero gate prompts.
  - Desktop/TUI: targets this Mac (`local_mac`), with Layer-1 approval plus macOS Location
    Services permission.
- Inline wait budgets: broker waits up to 45s for Layer-1 consent (`CONSENT_INLINE_TIMEOUT_S`)
  and then up to 20s from capture start for the fix (`CAPTURE_INLINE_TIMEOUT_S` — capture budget
  is NOT squeezed by time already spent waiting for consent). Once approved on that device,
  subsequent requests on the same device reuse its remembered receipt and skip Layer-1 (OS
  permission may still be required).
- The `places` tool coroutine stays parked on the broker's `fix_future` until a valid fix arrives.
  When the user approves and the phone/browser/Mac submits a fix, the SAME tool call resumes and
  returns places/routes automatically — the user never needs to send another message, and the
  model must never ask the user to type "approved" after tapping Allow.
- Live status updates go through `on_update` (`location_progress`): emit on every phase
  transition and heartbeat at most every 5s (`PROGRESS_SLICE_S = 5.0`) on steady phase.
  Phase strings: `waiting_consent`, `awaiting_os_permission`, `capturing_gps`,
  `querying_places`. Partial update content is a short human label (<=60 chars, no coordinates).
- If inline budget elapses while the prompt is STILL open in the background, `places` returns a
  non-error terminal `location_pending` card (`details.state = "location_pending"`,
  `details.status = "location_pending"`, `request_id` preserved for cancel; never `"pending"`
  so UI never spins at 1 Hz). Model text is calm and short: explain in one sentence that location
  approval is still awaited on `<target_label>` and that you will continue automatically as soon
  as it arrives; offer a named neighborhood or address if they prefer not to share; end the turn.
- Late fix after `location_pending` continuation: when the user later approves and submits the
  fix, broker delivers ONE `CustomMessage` with `custom_type="location_response"`,
  `details.status="ready"`, `details.handle`, `details.outcome_id` via `deliver_callback` into
  `Session.deliver_location_messages`, which prompts a model turn (`opener="location_grant"`).
  Model text in `details.text` begins `[location_response] Location ready — handle=handle:<id>.`
  and tells the model to call `places` with `near="handle:<id>"` (or `origin="handle:<id>"` for
  routes) to finish the user's earlier request. Non-`ready` bookkeeping rows are held via
  `_hold_deliveries_at_admission` (never wake the model, never release a user Stop).
- Deny / Not now declines ONLY this prompt and starts a short cooldown (up to 5 minutes on that
  device and within the same turn); a later user request can ask again. It is NEVER sticky
  permanent denial unless the user switches global Location access to `deny`. User Stop, session
  cancel or a new human user turn supersedes/cancels an open prompt and unblocks the parked call
  promptly with a non-error terminal `location_declined`/`cancelled` result.
- `network_approx` (coarse IP-derived city area via Radient's first-party network lookup) is a
  SEPARATE opt-in scope (`privacy.location_ip_fallback` and per-device `network_approx` scope).
  It describes THIS COMPUTER's network IP, never a remote phone's network. Fallback from GPS to
  network area happens ONLY when GPS capability is unavailable (`device_capability_unavailable`
  / `unsupported_capability`) and network_approx is enabled — NEVER on user denial, OS denial,
  or timeout.

## 3. Actions and local prevalidation (0 HTTP calls on local reject)

Actions (`params.PlacesParams`): `search`, `nearby`, `details`, `geocode`, `locate`, `route`.
- `nearby` needs `near` (explicit address/neighborhood/`lat,lng` or `"me"`/`handle:`). `radius_m`
  bounded. With `include_travel_times=True`, `limit` is forced to `<=5` to bound matrix cost and
  per-place `travel` is included.
- `search` uses text `query` (bias optional via `near`). `details` accepts `place_ids` (1..10,
  also accepts legacy `place_id` via param alias) and `detail` (`pro`/`rich`/`address`).
  Multi-ID details run with bounded concurrency: each leg records its cost immediately on
  success and failed legs fold into `warnings` — partial successes are never discarded.
- `geocode` forward-geocodes an address string: trimmed length `3..256` chars (longer is sliced
  to `256`, shorter than `3` returns local `invalid_input` with 0 client calls).
- `locate` accepts forward `address`/`query` or reverse coordinates / `"me"` / `handle:`. Reverse
  requests send `{"kind": "location", "lat": ..., "lng": ..., "limit": ...}` with `types`
  intersected to Go's geocode allowlist (`street_address`, `route`, `premise`, `subpremise`,
  `locality`, `postal_code`, `country`, `administrative_area_level_1`/`2` — never `reverse` kind
  and never `sublocality` unless backend allowlisted). Reverse `locate` results strip `lat`/`lng`/
  `location` so only human-readable addresses/localities reach the model.
- `route` sends `origin` and `destination` plus `intermediate_waypoints` (exact Go JSON key for
  `via` — never `via` or `waypoints` in wire body). `traffic=True` is valid ONLY when every mode
  in `modes` is `"DRIVE"` — mixed/non-DRIVE modes with `traffic=True` return local `invalid_input`
  before any HTTP call.
- `types` (Table A included types for `nearby`) is capped to Go's per-endpoint max count.

## 4. Result contract (`ToolResult.details` and model payload)

`details` ALWAYS has `state`, `status`, `action`, `count` (for place results), `cost_usd` /
`cost` (only when upstream reported a cost; never a fabricated `$0` `"billed"`), and `warnings`
(list). `state` values: `"ok"`, `"empty"`, `"location_pending"`, `"location_declined"`,
`"location_unavailable"`, `"device_capability_unavailable"`, `"network_area_unavailable"`,
`"error"`.

Real `status` values emitted by `tool.py` (use `details.status` for card copy):
- `ok` — results returned (`state` `"ok"`); `empty` — zero results (`state` `"empty"`).
- `location_pending` — inline budget expired with prompt still open (`state` `"location_pending"`,
  `is_error=False`, `request_id` present).
- `location_declined` — user declined/cancelled or cooldown active (`state` `"location_declined"`,
  `is_error=False`).
- `location_unavailable` — timeout, no target device, handle expired, or GPS unavailable
  (`state` `"location_unavailable"`, `is_error=False`).
- `device_capability_unavailable` — surface/OS lacks location capture (`is_error=False`).
- `network_area_unavailable` — network_approx disabled, refused (`network_area_first_party_only`
  403), too coarse for route start, or upstream uncertain (`state` `"network_area_unavailable"`,
  `is_error=False`; message: `"Approximate network location is only available from official
  Local Operator clients. Share precise location or name a neighborhood or city."` for
  first-party-only refusals — never retried in a loop).
- `invalid_input` — local or backend 400 validation failure (`state` `"error"`, `is_error=True`).
- `insufficient_credit` — Radient 402 / `insufficient_credit` (`state` `"error"`, `is_error=True`,
  message points to `console.radienthq.com` billing top-up).
- `permission_denied` — HTTP 403 OAuth scope errors (`maps_oauth_scope_required`, `insufficient_scope`,
  `invalid_scope`): `state` `"error"`, `is_error=True`, `details.error_code` keeps raw upstream
  code; message tells user to run `lop login radient` or use a Radient Pass API key.
- `os_permission_denied` — OS location permission denied / turned off for Local Operator in
  system settings (and local `os_denied` cancel reason; `permission_denied` above is the distinct
  Radient OAuth scope code). Both slugs can appear in `details.status`; handle both.
- `rate_limited` — HTTP 429 after at most one short cooldown retry (`is_error=True`).
- `upstream_error` — upstream 5xx, timeout, unreachable or unreadable response (`state` `"error"`,
  `is_error=True`).

Per-place cleaned fields (Google order preserved — never sort or filter by rating):
`place_id`, `name`, `address` (full `formatted_address` from wrapper), `short_address`, `lat`,
`lng` (public POI coords only), `rating`, `user_rating_count` / `reviews`, `price_level`,
`open_now`, `primary_type`, `types`, `maps_uri` / `google_maps_uri` (Google `https` allowlist
only), `map_image` / `data_providers` at card level; `phone` and `website` on `details`
pro/rich only. `travel` (when `include_travel_times=True`) carries duration/distance fields from
the wrapper (`travel` object or `travel_mode`/`travel_duration_seconds`/`travel_duration_human`
matching `MapsPlaceResult`).

Route model text summarizes each mode compactly (`Drive: 7 min (1.5 km, live traffic); Walk:
18 min`) with per-mode `duration_human`, `distance_km`/`distance_mi`, `traffic`, `condition`,
`maps_directions_url` (Google Maps dir URL with coordinate `origin=` param stripped whenever it
would reveal private user GPS — without `origin`, Google Maps directions opens from the viewer's
current location). Never `count: 0` place-count-only text for routes.

`data_providers` (top-level or per-result wrapper attributions) is mapped via `present.map_data_providers`
into `details["data_providers"]` (deduped `{"provider", "uri"}` list); non-Google provider names are
mentioned compactly in model text for mandatory attribution.

`map_image` (when `include_map` / safe geometry available): `size: "card"`, `maptype: "roadmap"`,
`aspect_w`, `aspect_h` computed from actual PNG IHDR bytes, plus geometry safe to show:
`center` + `zoom` (1..20) ONLY for public non-device origins or single-place `details` POI coords,
and/or `markers` (public POI `{lat,lng}` only — never `"me"` device GPS coords), optional `route`
(never containing private `"me"` GPS coords). NO `scale` or `format` keys (backend Go rejects
unknown fields via `DisallowUnknownFields`). When origin is private device GPS and only public POIs
exist, `map_image` carries public POI `markers` with `center` omitted so Google Static Maps
auto-fits and zero private GPS enters `details`.

Cost accounting: `client._post_raw` reads `X-Radient-Cost-Usd` (case-insensitive) on JSON and PNG
responses and/or body `cost` object. `cost.basis` is preserved verbatim from upstream; when
upstream reports NO cost header and NO cost body field, `cost` is omitted and spend total does
not advance (never fabricates `$0.00` billed).

## 5. Privacy, handles and revocation

- Device GPS coordinates live in broker RAM only (and local session metadata in memory). They
  NEVER appear in `ToolResult.content` model text or `json.dumps(ToolResult.details)`: `locate`
  items strip `lat`/`lng`/`location`; `nearby`/`route` strip private origin/destination coords and
  coordinate `origin=` params in directions URLs; `map_image` never embeds private GPS.
- Follow-ups use `place_id` or opaque `handle:<id>` (`handle_ttl_s = 900s`, RAM fix TTL `600s`).
  `broker.resolve_handle` checks live `effective_grant` on the handle's `consent_device_id`
  (`web:<id>` for web, `install_id` for phones, host id for Mac) on every call — revoking a
  device's consent, raising `privacy.location_access` to `deny`, or bumping consent epoch
  immediately drops its handles and RAM last-fix so they never resolve again.
- Canonical device identity on daemon HTTP is `X-Lop-Device: <install_id>` + `X-Lop-Device-Key:
  <device_key>` verified via `push_devices.verify_device_key` (pure read-only HMAC-constant-time
  check on live paired push-device rows). Portal cookie alone on daemon location mutations
  (`POST /api/location-provide`, `/api/location-consent`, `/api/location-consent/revoke`,
  `/api/location-cancel`) is `403 device_identity_unverified` (`device_id` in body forbidden
  with `422 invalid_fields` — target is ALWAYS the verified caller).
- SSE (`GET /api/sessions/{id}/events`) registers phone sensor capabilities only under verified
  `install_id` from `X-Lop-Device`+`X-Lop-Device-Key`; bare unverified `X-Lop-Device` headers
  never register, overwrite or disconnect a victim phone's sensor presence.

## 6. Settings and CLI revocation surface (`lop permissions location ...`)

- Desktop Settings UI: **Settings → Location privacy** section (mobile: **Settings → Location**;
  controls `privacy.location_access` `ask|allow|deny` on the `Location access` row,
  `privacy.location_precision` `coarse|balanced|precise`, and the `Approximate network area`
  toggle for `privacy.location_ip_fallback`). HTTP consent endpoint accepts
  `network_approx` only (`device_gps` via HTTP returns `person_only_required`).
- CLI (`lop permissions location ...`, implemented in `permissions_cli.py`):
  - `lop permissions location status` (and bare `lop permissions location`; non-interactive):
    prints `privacy.location_access`, `privacy.location_precision`, `privacy.location_ip_fallback`,
    `consent_epoch` and remembered devices (`device_id`, `device_label`, `granted_surface`,
    scopes, revoked state, `granted_at`, `revoked_at`, `last_denied_at`). Never prints coordinates.
  - `lop permissions location grant` (interactive TTY ONLY — exits 2 when `not sys.stdin.isatty()`):
    prompts `Type YES to remember location sharing on this device: ` via `getpass`; only exact
    `YES` writes the local host `device_gps` receipt (and lifts `privacy.location_access` `"deny"`
    to `"ask"`); any other input cancels with exit 1 and writes nothing.
  - `lop permissions location revoke` (non-interactive, NO confirmation prompt): mutually
    exclusive `--device <id>` (default: local host device id) and `--all`; `--block-all` revokes
    all device receipts and sets `privacy.location_access = "deny"` (works alone or with `--all`).
    Plain `--all` revokes all receipts without setting `"deny"`. Exit 0.
  - `lop permissions location network-approx on|off`: `on` requires interactive TTY and `y`/`yes`
    confirmation (exits 2 non-TTY with no change, exit 1 if declined) and enables the local
    `network_approx` scope and `privacy.location_ip_fallback`; `off` is non-interactive and
    disables both on this host (exit 0).

## 7. `places` availability and deferred tools

`places` is advertised ONLY when signed into Radient (`places_radient_available`: Radient login
token or `RADIENT_API_KEY` present) and held in session tools. `deferred_tool_names()` intersects
held/available tools so unauthenticated sessions neither advertise `places` nor list it in the
deferred line. Deferred purpose string (`tools/deferral.py`): `"nearby places routes and ETAs
via Radient Maps"` — zero commas by invariant.

## 8. Location-dependent questions and saved location memory

- Local service prices, tax, labour rates and availability vary by location, so a price, quote or
  availability question is location-dependent even without "near me" ("how expensive is the
  repair", "cost to fix an exhaust leak").
- First check global memory for a saved location fact (`memory` recall/suggestions). If a saved
  city/region exists, use it as an explicit `near`/address — no GPS prompt and no question to the
  user.
- If nothing is saved and the user named no place, use `places` with `near: "me"` (or `route`
  origin `"me"`): the existing one-time per-device consent asks. Never re-prompt after a decline;
  if declined, ask for a city or use a named area.
- Once you learn the area (user-stated city/country, or the locality from a location fix / reverse
  `locate`), save a **coarse area** fact to global memory — city, region, country only. Never save
  raw GPS coordinates or a street address unless the user explicitly asked to save an address;
  update/replace an existing location memory rather than duplicating it.
- This guide is read on demand only: none of it is an always-on prompt block.

