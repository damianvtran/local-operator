import { BridgeCommandError } from "./driver/errors";
import { dropLogCapture } from "./log-capture";
import { CHROME_API_DEADLINE_MS, CDP_ATTACH_DEADLINE_MS, CDP_DEADLINE_MS, deadline } from "./settle";
import { getSurfaces, removeSurface, resolveSurfaceToken, type StoredSurface } from "./state";

// Re-exported so the many existing `import { BridgeCommandError } from
// "./cdp"` sites stay valid; see driver/errors.ts for why the value's home
// moved (and driver/ for why it is under that path).
export { BridgeCommandError } from "./driver/errors";

const attached = new Set<number>();

/**
 * Whether an error is one of OUR OWN per-call deadlines (`settle.deadline`)
 * rather than a refusal from Chrome.
 *
 * Every `catch` that reads a failure as "the tab is gone, prune the surface"
 * must discriminate on this first. A stall is a fact about this worker's event
 * loop, not about the tab: pruning a live surface because one `chrome.tabs.get`
 * was slow would tell the session its tab had been closed — the same class of
 * confident misdiagnosis that made the reported wedge expensive.
 */
export function isStalled(error: unknown): boolean {
  return error instanceof BridgeCommandError && Boolean(error.data.stalled);
}

export async function requireSurface(token: unknown): Promise<StoredSurface> {
  // Exact-token lookup in the surfaces map: the nonce is part of the key, so a
  // handle from another session (or a guessed tab id) resolves to nothing and
  // keeps the same tab_closed shape callers already handle. This is what lets
  // parallel sessions share the map without being able to drive each other's
  // tabs by accident.
  const surface = resolveSurfaceToken(token, await getSurfaces());
  if (!surface) {
    throw new BridgeCommandError("tab_closed", "the browser tab handle is stale");
  }
  try {
    await deadline(
      chrome.tabs.get(surface.tabId),
      CHROME_API_DEADLINE_MS,
      `chrome.tabs.get(${surface.tabId})`,
    );
  } catch (error) {
    // Our own deadline is not a missing tab (see isStalled).
    if (isStalled(error)) throw error;
    // The Chrome tab is gone: full prune, identical to the `tabs` prune site
    // (review finding m1) — dropping only the map entry leaked the log ring
    // buffer and left the dead tabId in the `attached` set for the worker's
    // lifetime.
    await pruneSurface(String(token), surface.tabId);
    throw new BridgeCommandError("tab_closed", "the browser tab was closed");
  }
  // Recency for the `tabs` listing is refreshed by the DISPATCH TAIL, after
  // this command has replied (`worker.ts`, `noteSurfaceUse`). It used to run
  // here, which put a whole-map `get(surfaces)` AND `set(surfaces)` in front of
  // every reply, on the one module-global store lane every other session's
  // mutation queues behind. This function is the wrong place for bookkeeping
  // that nothing branches on: the only reader is the `tabs` listing's sort, and
  // a stamp that is seconds old sorts identically. See `state.touchSurface`
  // for the measurement.
  return surface;
}

/**
 * The ONE dead-surface cleanup: map entry, log ring buffer, debugger session.
 * Every prune site (requireSurface, status, tabs) must go through this — the
 * three previously diverged and two of them leaked buffers/attachments
 * (finding m1).
 */
export async function pruneSurface(token: string, tabId: number): Promise<void> {
  dropLogCapture(tabId);
  await detach(tabId);
  await removeSurface(token);
}

/**
 * Prune every surface bound to one Chrome tab id.
 *
 * `attach` is addressed by numeric tab id (that is how CDP works) but a surface
 * can only be removed by its TOKEN, so a failure that has to retire the surface
 * must go through the map. Best-effort by construction: this runs on the way to
 * an error that has already been decided, and a storage failure here must not
 * replace it with a different one.
 */
async function pruneSurfaceByTabId(tabId: number): Promise<boolean> {
  try {
    const surfaces = await getSurfaces();
    const tokens = Object.keys(surfaces).filter((token) => surfaces[token]?.tabId === tabId);
    for (const token of tokens) await pruneSurface(token, tabId);
    // The harness can clear its local pin only on a positive receipt; a
    // storage error (or no matching entry here) is not that receipt.
    return tokens.length > 0;
  } catch (error) {
    console.warn(`could not prune surfaces for tab ${tabId}`, error);
    return false;
  }
}

/** Chrome's attach refusal can come from a pending navigation or a frame, not
 * necessarily the top-level document that `tabs.get` would report. */
const DIFFERENT_EXTENSION = "chrome-extension:// URL of different extension";

export async function attach(tabId: number): Promise<void> {
  if (attached.has(tabId)) return;
  try {
    await deadline(
      chrome.debugger.attach({ tabId }, "1.3"),
      CDP_ATTACH_DEADLINE_MS,
      `chrome.debugger.attach(${tabId})`,
    );
    // Reached only when the attach RESOLVED. A deadline rejection lands in the
    // catch below WITHOUT registering the tab here, and the abandoned attach can
    // still complete in Chrome afterwards — leaving a live debugger session (and
    // its "…is debugging this browser" infobar) that a later `detach()` skips
    // because `attached.has(tabId)` is false. That residue is deliberately
    // tolerated rather than tracked: it reconciles on the next `cdp()` for this
    // tab, where the re-attach is refused with "already attached" and
    // `ownAttachment` adopts the surviving session, and until then nothing can
    // drive the tab anyway (review R1-4). `onDetach` would not cover it even if
    // we wanted it to, because it does not fire for an attach that never
    // registered locally.
    attached.add(tabId);
  } catch (error) {
    // A deadline here is our own bound firing, not a refusal: rethrow it so the
    // `stalled` discriminator survives instead of being flattened into a
    // generic internal error by the fallback below.
    if (isStalled(error)) throw error;
    const message = String(error);
    if (message.includes("Another debugger") || message.includes("already attached")) {
      // The module-global `attached` set does not survive service-worker death,
      // so after MV3 churn a tab OUR debugger is still attached to throws here
      // on the first post-restart command. That is the exact reconnect path the
      // bridge claims to handle, and mapping it to debugger_conflict told the
      // user to "close DevTools" that was never open (finding A8). Reconcile:
      // if the still-attached debugger is ours, adopt it silently; only a
      // FOREIGN attachment (DevTools) is a real conflict.
      if (await ownAttachment(tabId)) {
        attached.add(tabId);
        return;
      }
      throw new BridgeCommandError("debugger_conflict", message);
    }
    if (message.includes(DIFFERENT_EXTENSION)) {
      // A committed HTTPS URL cannot rule out the protected entries Chrome
      // checked. Do not probe, retry or infer what page the user is looking at.
      // Retire the surface without closing the Chrome tab. Keep the legacy
      // discriminator as a wire classification, not a page diagnosis: older
      // daemons silently drop errors with a new enum code.
      const retired = await pruneSurfaceByTabId(tabId);
      throw new BridgeCommandError(
        "internal",
        "Chrome refused debugger attachment to this tab",
        { undrivable_tab: "different_extension", surface_retired: retired },
      );
    }
    throw new BridgeCommandError("internal", message);
  }
}

async function ownAttachment(tabId: number): Promise<boolean> {
  // A tab we can still drive answers a trivial CDP command; a tab held by a
  // foreign debugger rejects it. This distinguishes our surviving attachment
  // from DevTools without a fragile string match on Chrome's error text.
  //
  // Bounded, and deliberately still catch-all: a probe that does not answer is
  // a session we cannot drive, so `false` (⇒ debugger_conflict) is the answer
  // this function exists to give. A per-call deadline that turned a REAL
  // conflict into a generic stall would be the worse failure.
  try {
    await deadline(
      chrome.debugger.sendCommand({ tabId }, "Runtime.evaluate", { expression: "1" }),
      CDP_ATTACH_DEADLINE_MS,
      `chrome.debugger.sendCommand(Runtime.evaluate probe on ${tabId})`,
    );
    return true;
  } catch {
    return false;
  }
}

export async function detach(tabId: number): Promise<void> {
  if (!attached.has(tabId)) return;
  try {
    await deadline(
      chrome.debugger.detach({ tabId }),
      CDP_ATTACH_DEADLINE_MS,
      `chrome.debugger.detach(${tabId})`,
    );
  } catch {
    // Close is idempotent; a browser-initiated detach already achieved it. A
    // deadline lands here too, on purpose: a detach we cannot complete must not
    // park pruneSurface (and through it the store queue) forever.
  }
  attached.delete(tabId);
}

/**
 * Stand down from driving: release every debugger session and forget every
 * surface this install holds.
 *
 * Called when the daemon answers `role: "standby"` (or sends the live `role`
 * frame for it). A standby link receives no Request at all, so every handle in
 * this install's surface map has become undrivable: nothing can navigate,
 * read or CLOSE it. Keeping them would leave the user with "Local Operator is
 * debugging this browser" banners on tabs no command can ever reach, and a
 * `close` that silently never arrives — which is the failure the user would
 * report as "the agent left my tabs open" (design §2.3).
 *
 * Deliberately reuses `pruneSurface` (the ONE dead-surface cleanup) rather than
 * adding a second teardown path: three divergent prune sites are how log
 * buffers and debugger attachments leaked before (finding m1), and a standby
 * sweep that forgot `dropLogCapture` would leak every tab's ring buffer until
 * the worker dies.
 */
export async function releaseAllSurfaces(): Promise<void> {
  // Snapshot first: `pruneSurface` mutates the map while we iterate.
  const surfaces = await getSurfaces();
  for (const token of Object.keys(surfaces)) {
    const surface = surfaces[token];
    if (surface) await pruneSurface(token, surface.tabId);
  }
  // A tab we attached to but never minted a surface for is still ours to hand
  // back (an attach whose deadline fired can complete in Chrome afterwards —
  // see `attach`), and `pruneSurface` cannot reach it: it is pruned by TOKEN.
  for (const tabId of [...attached]) await detach(tabId);
}

export async function cdp<T>(
  tabId: number,
  method: string,
  params: Record<string, unknown> = {},
): Promise<T> {
  await attach(tabId);
  try {
    return (await deadline(
      chrome.debugger.sendCommand({ tabId }, method, params),
      CDP_DEADLINE_MS,
      `chrome.debugger.sendCommand(${method})`,
    )) as T;
  } catch (error) {
    if (isStalled(error)) throw error;
    throw new BridgeCommandError("internal", String(error));
  }
}

/**
 * Dispatch a batch of keyboard events as ONE pipelined CDP round trip.
 *
 * Every `Input.dispatchKeyEvent` call is issued SYNCHRONOUSLY in array order
 * before awaiting any reply, riding Chrome's ordered extension IPC channel, so
 * strict key order is preserved while N keys cost one IPC round trip instead of
 * N (measured on ProseMirror with history: serial await ~30.5 chars/s vs ~98.4
 * chars/s pipelined). One `deadline` bounds the whole batch — per-key deadlines
 * would each reset and never bound total batch time. `timeoutMs` defaults to
 * `CDP_DEADLINE_MS` and is capped by it; `typeText` passes a slice-budget-bounded
 * value so one stalled batch cannot push a wire slice past the daemon's 25 s
 * `type` timeout. A caller whose batch times out MUST stop sending and report
 * an interrupted partial: the abandoned batch's late keys can still land, so
 * only batches that resolved cleanly count as confirmed `chars_typed`.
 */
export async function cdpInputBatch(
  tabId: number,
  events: Record<string, unknown>[],
  timeoutMs: number = CDP_DEADLINE_MS,
): Promise<void> {
  if (events.length === 0) return;
  await attach(tabId);
  try {
    const pending = events.map((params) =>
      chrome.debugger.sendCommand({ tabId }, "Input.dispatchKeyEvent", params),
    );
    const ms = Math.max(500, Math.min(CDP_DEADLINE_MS, timeoutMs));
    await deadline(
      Promise.all(pending),
      ms,
      `chrome.debugger.sendCommand(Input.dispatchKeyEvent batch x${events.length})`,
    );
  } catch (error) {
    if (isStalled(error)) throw error;
    throw new BridgeCommandError("internal", String(error));
  }
}

chrome.debugger.onDetach.addListener((source) => {
  if (source.tabId !== undefined) attached.delete(source.tabId);
});
