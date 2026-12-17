---
name: vpn
description: Opt-in VPN keep-alive for AWS VPN Client — diagnose disconnects, SAML/SSO timeouts, concurrent DNS shadowing, and enable supervision via chat approval card or /settings.
---

# Opt-in VPN keep-alive (`lop vpn`)

Local Operator's VPN keep-alive supervisor is **off by default** and strictly
opt-in. When enabled, a user-level background daemon
(`com.local-operator.vpn` on macOS, `local-operator-vpn.service` on Linux)
keeps selected split-tunnel VPN profiles connected while the device is awake
and running, defers browser SSO reconnects while the user is actively typing,
and opens a persistent circuit breaker (alerting once per incident) when
manual reconnection is needed. It **never** bypasses MFA, automates
browser logins, caches SAML assertions, or disconnects live human tunnels.

## Enabling VPN keep-alive from chat (recommended opt-in flow)

Do not hand non-technical users raw shell instructions when they ask to keep
their VPN connected for agents. Walk them through an interactive, clickable
opt-in right in chat:

1. **Discover installed profiles (read-only).** Run `lop vpn discover --json`
   to list installed AWS VPN Client profiles and their current status.
   AWS VPN Client 6.3.3 `list-profiles` does not expose split-tunnel vs
   full-tunnel configuration, so `lop vpn discover` reports
   `tunnel_mode: "unknown"` for AWS profiles (observe-only providers like
   Tailscale are reported separately under `observe_only_providers` and must
   not be mixed into AWS enrollment choices). **Always ask the user to confirm
   which discovered profiles are split-tunnel**, and avoid supervising a
   full-tunnel profile concurrently with another VPN unless the user explicitly
   wants that.
2. **Present a clickable approval card via `ask`.** Call the **`ask`** tool
   naming the exact discovered profile(s) so the user gets a one-click card in
   chat:
   - Question: e.g. *"Confirm these split-tunnel profiles and enable Local Operator VPN keep-alive for Corp Prod and Eng Staging?"*
   - Explain in one plain sentence what it does: keeps those split-tunnel
     profiles connected while this device is awake, waits until you pause
     typing before triggering a browser SSO reconnect, and pauses + alerts you
     once if MFA/login is required (never bypasses MFA). Mention that
     full-tunnel profiles should not be supervised concurrently with another
     VPN.
   - Clickable options:
     - `Yes — enable VPN keep-alive (Recommended)`
     - `Choose specific profiles`
     - `No — keep it off`
3. **Apply live via the `setting` tool once approved.**
   - Call `setting(op="set", key="vpn.profiles", value="Profile A, Profile B")`
     and then `setting(op="set", key="vpn.enabled", value=true)`.
   - Writing `vpn.*` through `setting` triggers Local Operator's write-approval
     card if write approvals are active, persists `config.yml`, and immediately
     installs and starts the supervised `com.local-operator.vpn` background
     daemon — no restart required.
   - If you also need per-profile CIDR route checks, private VPC DNS checks, or
     custom session timeout warnings (saved in `<config_dir>/vpn/profiles.json`),
     run `lop vpn enable <profiles...> --timeout-hours <N> --dns <IP> --cidr <CIDR>`.
4. **Tell the user how to turn it off anytime.** They can toggle **Keep VPN
   profiles connected** off in **Settings → VPN keep-alive** (`/settings` in
   the TUI or Desktop Settings) or run `lop vpn disable`. Turning it off stops
   the background supervisor cleanly without dropping any active VPN tunnel.

## Diagnostics, concurrent DNS shadowing, and operator controls

- **Deep check:** `lop vpn doctor` (or `lop vpn doctor --json`) inspects AWS
  VPN Client version (`>= 6.3.3` recommended; `6.0.3` is unsupported and lacks
  `6.1.1+` auto-update and `6.2.2+` post-network-change DNS fixes),
  screen lock & keyboard/mouse idle posture, vendor tunnel state, `utun` CIDR
  routes, direct VPC DNS reachability, and macOS concurrent DNS shadowing.
- **Concurrent DNS shadowing (macOS):** When two split-tunnel VPNs run
  concurrently, macOS `scutil --dns` primary `resolver #1` typically points at
  only one VPN's VPC DNS server, even though the second VPN's VPC DNS is
  directly reachable over its `utun` interface. `lop vpn doctor` flags this
  explicitly. Fix by adding a scoped resolver file at
  `/etc/resolver/<private-domain>` pointing `nameserver <vpc-dns-ip>` for the
  shadowed private zone.
- **Focus deferral (macOS):** On macOS, the supervisor checks keyboard/mouse
  idle time using a single-node `ioreg -r -c IOHIDSystem -d 1` probe and falls
  back to an in-process CoreGraphics `CGEventSourceSecondsSinceLastEventType`
  check if `ioreg` times out or returns no match under load. If macOS idle time
  still cannot be read, automatic reconnects fail closed and defer rather than
  risking browser focus theft (`--force` overrides).
  By default, the supervisor can reconnect on the first poll that sees at
  least 3s without keyboard or mouse input. Set `vpn.defer_while_active_s`
  to choose a different pause (0 disables focus deferral). After 120s of
  continuous deferral, the supervisor accepts a 3s pause even if you set a
  longer one. After 300s, it can reconnect regardless of activity or
  unreadable idle time. Sibling-profile busy deferral still wins over the cap.
  On escalation, the status/log detail starts with `Reconnecting after 300s
  focus deferral cap (...)` or `Reconnecting on <n>s input pause (...)`, and
  the `connect_requested` event records `focus_escalation=`. Episodes use
  the monotonic clock (sleep does not count) and reset once the profile
  connects or recovers, a reconnect is requested, or the idle threshold is met.
- **Persistent circuit breaker (`NeedsPerson`) & stale `WaitingForIdentity`
  cleanup:** If SAML/SSO times out or AWS VPN Client is still `Connecting` or
  `Reconnecting` about two minutes after the first observed native recovery,
  the coordinator pauses automatic attempts and raises one high-priority Local
  Operator inbox alert. The native timer is per profile and survives supervisor
  restarts. At the cutoff the coordinator rechecks the vendor and operator
  controls. If AWS later confirms `NotConnected` or `Disconnected`, a
  native-only breaker can release into the normal focus-guarded reconnect path.
- **Automatic cycle of a stalled native reconnect:** while the supervisor is
  running, a native-only stall does not alert straight away. Its status reads
  `AWS VPN Client recovery stalled; cycling the connection once automatically
  if it stays stuck`. If AWS VPN
  Client is still `Connecting` or `Reconnecting` 180 seconds later (awake
  time; sleep does not count, and a supervisor restart starts the wait again),
  the supervisor rechecks the vendor and operator controls and runs one guarded
  `aws-vpn-client disconnect`. Once AWS confirms `NotConnected`, the normal
  focus-guarded, sibling-serialized reconnect runs; the log line starts with
  `Cycled stalled AWS VPN Client recovery once (disconnect, then reconnect)`.
  A stall that recovers by itself, or that the cycle fixes, sends no alert.
  The alert is sent when the cycle fails (the client is back in `Connecting`
  or `Reconnecting`, the disconnect fails, or the reconnect is rejected or
  stalls again), or when it cannot run (paused, observe-only, or the client
  moved to an SSO prompt). A failed status read is not a failure: the
  supervisor tries again at the next poll, and alerts once only if AWS VPN
  Client stays unreadable for 360 seconds in a row while it waits to cycle or
  to reconnect. If the vendor leaves recovery just before the disconnect, no
  disconnect is sent and the cycle stays unused. At most one cycle runs per
  incident, across restarts, until the profile is `Connected` again;
  `lop vpn reset-breaker` or `ensure --force` start over. A one-shot
  `lop vpn ensure` (for example with the supervisor disabled) never cycles
  and alerts as soon as the stall trips, as before. Other breaker causes
  alert as soon as they trip.
  Likewise, if SAML/SSO timed out while the screen was locked, once the screen
  is unlocked and AWS confirms `NotConnected` or `Disconnected`, the
  coordinator allows one focus-guarded retry (if that retry also fails, the
  breaker remains open until manual recovery). While another profile on the
  same provider is `Connecting`, `Reconnecting`, or `WaitingForIdentity`,
  reconnects for sibling profiles defer cleanly without burning connect retries
  or tripping the breaker. An unreadable or unknown result neither ends the
  native timer nor permits a reconnect. If the client reaches
  `WaitingForIdentity` while a native-only breaker is open, it stays open for
  manual recovery even after a disconnect, just like an unlocked auth timeout.
  To prevent a wedged `WaitingForIdentity` daemon state from starving sibling
  profiles, the coordinator uses a strictly guarded cancellation path (which
  always re-verifies live status is still `WaitingForIdentity` before calling
  `disconnect`) in only three bounded cases: (1) an orphaned `WaitingForIdentity`
  left behind after a failed/timed-out CLI `connect` past the auth timeout
  (cancels once and allows one focus-guarded retry before tripping the
  breaker), (2) a sign-in that a system sleep interrupted (next item), and
  (3) an open identity breaker stuck in `WaitingForIdentity` for
  at least 180 seconds with no fresher manual login attempt (`updated_at`),
  cancelling once per episode to unblock sibling profiles while keeping the
  breaker open. The supervisor **never** disconnects a `Connected` tunnel,
  only disconnects a `Connecting` or `Reconnecting` one in the single bounded
  stalled-recovery cycle above, never interrupts a fresh manual login, and
  never spawns a second SAML transaction.
- **Sign-in interrupted by sleep:** AWS VPN Client can start its own sign-in
  during a short background wake, and the Mac can go back to sleep before the
  browser step runs. After the next wake that sign-in still shows
  `WaitingForIdentity`, but it will never finish, and it blocks every other
  profile's sign-in while it sits there. `lop vpn` treats a sign-in this way
  only when all of these hold: `lop vpn` did not start it, AWS VPN Client says
  it began before the Mac last woke (macOS `kern.waketime`), and it is still
  waiting after the normal auth wait (35 seconds). It then cancels that
  sign-in once without alerting, and the next poll reconnects through the
  normal focus-guarded, one-profile-at-a-time path; other profiles can sign in
  straight away. With a warm IdP session this reconnect needs no interaction.
  If it also times out, the breaker opens and you get one alert, as for any
  auth timeout. There is one such retry per incident, shared with case (1)
  and remembered across supervisor restarts, until the profile is `Connected`
  again or you run `lop vpn reset-breaker`, `lop vpn resume` or
  `ensure --force`. Nothing changes for a sign-in that began after the last
  wake (someone may be completing MFA in it): it opens the breaker at the
  auth timeout and is only cancelled by the 180-second rule. Nothing changes
  either when the evidence is missing: off macOS, when the wake time cannot
  be read, or when AWS VPN Client reports no start time for the attempt.
  Paused and observe-only profiles are never cancelled this way. A one-shot
  `lop vpn ensure` applies the same rule: it cancels once and reports
  `Cancelled WaitingForIdentity left over from before the last system wake;
  retrying automatically`; the reconnect itself is made by the next
  supervisor poll or the next `lop vpn ensure`.
- **Recovering manually:** Reconnect the profile once in AWS VPN Client; sign in
  or complete MFA only if prompted. The supervisor still checks the vendor at
  each poll and clears the breaker when it observes `Connected`. It does not
  start a new auth wait or send another alert for the same breaker. A later
  incident updates the same inbox item and makes it unread again unless it was
  explicitly dismissed. `lop vpn reset-breaker <profile>` clears the breaker
  and any pending native timer, without issuing a VPN command.
- **Kill-switch per profile:** `lop vpn pause <profile>` stops automation and
  clears the pending native timer for that profile, leaving its tunnel untouched.
  `lop vpn resume <profile>` re-enables automation and clears the breaker.
- **Manual one-shot check/reconnect:** `lop vpn ensure [profiles...] [--force]`
  honors the single-flight host lock, a short native settle window, and focus
  deferral. `--force` can clear a breaker and skip focus deferral when admitting
  a new reconnect; it does not override a pause or interrupt an in-flight
  transaction.

## Honest boundaries

- **AWS VPN Client 6.3.3+ recommended for reliable supervision.** Older `6.0.x`
  builds are unsupported and lack `6.1.1+` auto-update and `6.2.2+` macOS DNS
  recovery fixes; `lop vpn doctor` flags them. Tailscale is observe-only
  (`tailscale status --json`).
- **Warm IdP browser session vs MFA/passkey.** Silent browser SSO reconnect
  succeeds only while the user's browser still holds a warm IdP session cookie
  (including while awake with the screen locked on macOS when policy permits).
  When the IdP requires interactive MFA, passkey touch, or Keychain/MDM
  unlock, `lop vpn` trips the breaker and alerts the user once instead of
  looping.
- **Awake laptop vs guaranteed overnight runs.** Optional
  `vpn.prevent_idle_sleep` holds a process-scoped `caffeinate -i -w <pid>` on
  macOS to prevent idle sleep while plugged in, but it never overrides closing
  the laptop lid. For guaranteed unattended overnight runs independent of
  laptop sleep or VPN expiry, use Radient Cloud remote runners.
