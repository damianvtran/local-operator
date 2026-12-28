import { locatorSuggestions, parseLocator, resolveLocator } from "../driver/ax-locator";
import { describeRefusedKey, parsePressChord } from "../driver/press-chord";
import {
  DEFAULT_TYPE_BUDGET_S,
  EDITABLE_PROBE_FUNCTION,
  FOCUS_CARET_FUNCTION,
  FOCUS_RETAINED_FUNCTION,
  MAX_TYPE_BUDGET_S,
  buildKeyBatches,
  countCodePoints,
  normalizeTypeText,
} from "../driver/rich-text-keys";
import { BridgeCommandError, cdp, cdpInputBatch, requireSurface } from "../cdp";
import { withOriginGate } from "../origins";
import { CHROME_API_DEADLINE_MS, deadline, settle } from "../settle";
import { getRefs, surfaceToken, type StoredSurface } from "../state";
import { readAXTree } from "./ax-tree";

interface QueryResult { nodeId?: number }
interface PushResult { nodeIds: number[] }
interface DocumentResult { root: { nodeId: number } }
interface ResolvedNode { object: { objectId: string } }
interface CallResult { result: { value?: unknown } }
interface DescribedNode { node: { backendNodeId?: number } }

async function objectIdFor(tabId: number, nodeId: number): Promise<string> {
  const resolved = await cdp<ResolvedNode>(tabId, "DOM.resolveNode", { nodeId });
  return resolved.object.objectId;
}

async function callOnNode<T>(
  tabId: number,
  objectId: string,
  functionDeclaration: string,
  args: unknown[] = [],
): Promise<T> {
  const out = await cdp<CallResult>(tabId, "Runtime.callFunctionOn", {
    objectId,
    functionDeclaration,
    arguments: args.map((value) => ({ value })),
    returnByValue: true,
    awaitPromise: true,
  });
  return out.result?.value as T;
}

/* Exported because `upload` resolves its file input through it: a second copy of
 * the ref/selector resolution would be a second place for the
 * `pushNodesByBackendIdsToFrontend` document-request fixup to be forgotten. */
/** The closest real elements for a selector that matched nothing.
 *
 * The measured loop: nine CSS guesses, each a whole tool call, each answering
 * only "element not found". Reading the a11y tree on the FAILURE path (never a
 * success) lets the miss name the elements that DO exist with the locator that
 * targets each — one correction instead of the next guess.
 *
 * Best-effort by construction: a tree read that fails here must not replace the
 * caller's own error, so an empty list is the fallback.
 */
async function missCandidates(surface: StoredSurface, selector: string) {
  const nodes = await readAXTree(surface).catch(() => []);
  return locatorSuggestions(nodes, selector);
}

/** What resolved a click/type target, and which node it resolved to. */
export interface ResolvedTarget {
  nodeId: number;
  by: "ref" | "css" | "locator";
  role?: string;
  name?: string;
  /** How many AX nodes matched a locator; the first is the one returned. */
  matched?: number;
}

/* An accessibility locator resolved against the page's real a11y tree.
 *
 * The tree is read through `readAXTree`, i.e. under the SAME per-tab queue a
 * snapshot uses: the resolution is a second reader of one debuggee's a11y
 * engine, and interleaving it with a snapshot's enable/disable window is how a
 * page's tree comes back degraded for the other caller.
 *
 * A miss throws with the locator, the count, and up to five CANDIDATES (slice
 * 4's diagnostics live in `locatorSuggestions`): in the measured incident each
 * wrong guess cost a whole tool call and taught the agent nothing, so nine
 * guesses happened. Naming the nearest real elements turns the same failure
 * into one correction.
 */
async function resolveLocatorTarget(
  surface: StoredSurface,
  locator: NonNullable<ReturnType<typeof parseLocator>>,
  source: string,
): Promise<ResolvedTarget> {
  const nodes = await readAXTree(surface);
  const hit = resolveLocator(nodes, locator);
  if (!hit) {
    throw new BridgeCommandError("element_not_found", `no element matches ${source}`, {
      candidates: locatorSuggestions(nodes, source),
      matched: 0,
    });
  }
  await cdp<DocumentResult>(surface.tabId, "DOM.getDocument", { depth: 0 });
  const pushed = await cdp<PushResult>(surface.tabId, "DOM.pushNodesByBackendIdsToFrontend", {
    backendNodeIds: [hit.backendNodeId],
  });
  const nodeId = pushed.nodeIds[0];
  if (!nodeId) {
    throw new BridgeCommandError("element_not_found", `${source} is no longer in the document`);
  }
  return { nodeId, by: "locator", role: hit.role, name: hit.name, matched: hit.matched };
}

export async function resolveTarget(surface: StoredSurface, selector: unknown): Promise<ResolvedTarget> {
  const tabId = surface.tabId;
  if (typeof selector !== "string" || !selector) throw new BridgeCommandError("element_not_found", "selector is required");
  // A locator is tried BEFORE CSS: `role=…`/`label=…`/`text=…` are not valid
  // CSS, so parsing first cannot shadow a selector, and it keeps the
  // framework-generated-id case out of DOM.querySelector entirely.
  const locator = parseLocator(selector);
  if (locator) return resolveLocatorTarget(surface, locator, selector);
  // Refs are read from THIS surface's own map: a snapshot taken on another
  // concurrently-driven tab must never supply the click target here.
  const refs = await getRefs(surfaceToken(surface));
  const ref = /^e\d+$/.test(selector) ? refs[selector] : undefined;
  if (ref) {
    if (ref.epoch !== surface.epoch) throw new BridgeCommandError("element_not_found", "the page navigated since that snapshot");
    // DOM.pushNodesByBackendIdsToFrontend requires the DOM agent to hold the
    // document for this session first, or Chrome rejects with -32000
    // "Document needs to be requested first". The CSS-selector branch below
    // gets this for free from its own getDocument call; the ref branch must
    // request it explicitly. Found live: every ref-based click failed while
    // selector-based clicks worked (the pre-#319 snapshot bug meant refs were
    // never exercised before). depth:0 keeps the payload minimal.
    await cdp<DocumentResult>(tabId, "DOM.getDocument", { depth: 0 });
    const pushed = await cdp<PushResult>(tabId, "DOM.pushNodesByBackendIdsToFrontend", { backendNodeIds: [ref.backendNodeId] });
    const node = pushed.nodeIds[0];
    if (!node) throw new BridgeCommandError("element_not_found", "snapshot ref is stale");
    return { nodeId: node, by: "ref" };
  }
  const document = await cdp<DocumentResult>(tabId, "DOM.getDocument", { depth: 0 });
  const queried = await cdp<QueryResult>(tabId, "DOM.querySelector", { nodeId: document.root.nodeId, selector });
  if (!queried.nodeId) {
    throw new BridgeCommandError("element_not_found", `selector ${selector} matched nothing`, {
      candidates: await missCandidates(surface, selector),
      matched: 0,
    });
  }
  return { nodeId: queried.nodeId, by: "css" };
}

/* `nodeIdFor` is the narrow contract `upload` and the selector hops use; every
 * caller that wants to REPORT what it resolved (click/type) uses
 * `resolveTarget` directly. */
export async function nodeIdFor(surface: StoredSurface, selector: unknown): Promise<number> {
  return (await resolveTarget(surface, selector)).nodeId;
}

/* A CSS selector's element, named by the id the ACCESSIBILITY tree uses.
 *
 * `snapshot` scoping needs this rather than `nodeIdFor`: the AX tree indexes
 * nodes by `backendDOMNodeId`, while every other DOM command speaks frontend
 * node ids that belong to one session's document and change between them.
 * The describe hop is what translates the queried node into the stable id, and
 * `depth: 0` keeps it to the element itself. Exported from here (rather than a
 * second file) so the document-request dance and the typed miss stay in ONE
 * place; a snapshot that cannot find its scope must fail exactly like a click
 * that cannot find its target.
 */
export async function backendNodeIdForSelector(surface: StoredSurface, selector: string): Promise<number> {
  const tabId = surface.tabId;
  if (!selector) throw new BridgeCommandError("element_not_found", "selector is required");
  const document = await cdp<DocumentResult>(tabId, "DOM.getDocument", { depth: 0 });
  const queried = await cdp<QueryResult>(tabId, "DOM.querySelector", { nodeId: document.root.nodeId, selector });
  if (!queried.nodeId) {
    // Same diagnostics on the snapshot-scope path: `snapshot selector="#nope"`
    // is a miss the caller has to correct, and it is exactly where a section's
    // real name is least obvious.
    throw new BridgeCommandError("element_not_found", `selector ${selector} matched nothing`, {
      candidates: await missCandidates(surface, selector),
      matched: 0,
    });
  }
  const described = await cdp<DescribedNode>(tabId, "DOM.describeNode", { nodeId: queried.nodeId, depth: 0 });
  const backendNodeId = described.node?.backendNodeId;
  if (backendNodeId === undefined) {
    throw new BridgeCommandError("element_not_found", `selector ${selector} has no backend node id`);
  }
  return backendNodeId;
}

// The click path drives the resolved node directly rather than computing a
// viewport point for Input.dispatchMouseEvent: the agent tab is inactive, and
// current Chrome drops synthetic compositor mouse input on a hidden tab (finding
// A9). Keyboard input is different: CDP Input.dispatchKeyEvent is delivered to
// the focused DOM element, not hit-tested by the compositor, and reaches an
// inactive tab with transient focus emulation on (measured on Chrome 159 with
// ProseMirror). `press` and rich-text `type` therefore use trusted keyboard
// events and never activate the tab; only `hover` stays desktop-only.

export async function click(
  params: Record<string, unknown>,
  requestId: string,
): Promise<Record<string, unknown>> {
  const surface = await requireSurface(params.tab);
  const before = (
    await deadline(
      chrome.tabs.get(surface.tabId),
      CHROME_API_DEADLINE_MS,
      `chrome.tabs.get(${surface.tabId})`,
    )
  ).url ?? "";
  // `resolved` is what lets the tool say WHICH element it clicked — a locator
  // answer that reads back as the locator is verifiable by the caller, while
  // "clicked e57" sends it back to the snapshot to find out what e57 was.
  const target = await resolveTarget(surface, params.selector ?? params.ref);
  const nodeId = target.nodeId;
  await cdp(surface.tabId, "DOM.scrollIntoViewIfNeeded", { nodeId });
  const objectId = await objectIdFor(surface.tabId, nodeId);
  // Race a short grace window for a navigation the click may start. A click is
  // page-initiated and asynchronous, so hardcoding navigated:false mislabelled
  // real navigations even though the returned url updated (finding A7).
  let navigationSeen = false;
  const onBefore = (details: chrome.webNavigation.WebNavigationParentedCallbackDetails) => {
    if (details.tabId === surface.tabId && details.frameId === 0) navigationSeen = true;
  };
  const onHistory = (details: chrome.webNavigation.WebNavigationTransitionCallbackDetails) => {
    if (details.tabId === surface.tabId && details.frameId === 0) navigationSeen = true;
  };
  chrome.webNavigation.onBeforeNavigate.addListener(onBefore);
  chrome.webNavigation.onHistoryStateUpdated.addListener(onHistory);
  try {
    await withOriginGate(surface.tabId, requestId, async () => {
      // The agent tab is intentionally INACTIVE (background), and current
      // Chrome drops CDP Input.dispatchMouseEvent on a hidden tab entirely:
      // real-Chrome testing showed the compositor never delivered the press
      // and no handler fired (finding A9/A7). So the click is driven on the
      // resolved node through the debugger's own Runtime — a full mouse event
      // sequence dispatched at the element, which reliably fires handlers and
      // default actions (link navigation, form submit) on a background tab.
      // This runs in the page via OUR debugger session, not injected page
      // script, keeping it same-origin and agent-scoped. `hover` stays
      // desktop-only because synthetic mouse movement cannot set CSS :hover on
      // an inactive tab; `press` and rich-text `type` use CDP keyboard events
      // instead (see the file comment above).
      await callOnNode<void>(
        surface.tabId,
        objectId,
        `function(){
          const r=this.getBoundingClientRect();
          const cx=r.left+r.width/2, cy=r.top+r.height/2;
          const opts={bubbles:true,cancelable:true,view:window,clientX:cx,clientY:cy,button:0};
          for(const type of ['pointerover','pointerenter','pointerdown','mousedown','pointerup','mouseup','click']){
            const Ctor=type.startsWith('pointer')?PointerEvent:MouseEvent;
            this.dispatchEvent(new Ctor(type,opts));
          }
          if(typeof this.focus==='function') this.focus();
        }`,
      );
      await new Promise((resolve) => setTimeout(resolve, 1200));
    });
    if (navigationSeen) {
      // Let the started navigation settle so the returned url/title describe
      // the page that actually arrived, not the one being left.
      await settle(surface.tabId, 10_000).catch(() => undefined);
    }
  } finally {
    chrome.webNavigation.onBeforeNavigate.removeListener(onBefore);
    chrome.webNavigation.onHistoryStateUpdated.removeListener(onHistory);
  }
  const tab = await deadline(
    chrome.tabs.get(surface.tabId),
    CHROME_API_DEADLINE_MS,
    `chrome.tabs.get(${surface.tabId})`,
  );
  const navigated = navigationSeen || (tab.url ?? "") !== before;
  return { navigated, url: tab.url ?? "", title: tab.title ?? "", resolved: target };
}

interface FocusOutcome {
  ok: boolean;
  reason?: string;
  kind: "input" | "contenteditable" | "other";
  isMac: boolean;
}

/** Trusted select-all + Backspace sequence for `mode="replace"` on a
 * contenteditable host. DOM `textContent` writes are never used: replacing via
 * real key chords lets ProseMirror/TipTap run their own delete transaction and
 * keep a valid block structure (`doc.check()` clean). */
function selectAllDeleteEvents(isMac: boolean): Record<string, unknown>[] {
  const mod = isMac ? 4 : 2; // Meta on macOS, Control elsewhere (CDP modifier bits)
  return [
    { type: "keyDown", key: "a", code: "KeyA", windowsVirtualKeyCode: 65, modifiers: mod },
    { type: "keyUp", key: "a", code: "KeyA", windowsVirtualKeyCode: 65, modifiers: mod },
    { type: "keyDown", key: "Backspace", code: "Backspace", windowsVirtualKeyCode: 8, modifiers: 0 },
    { type: "keyUp", key: "Backspace", code: "Backspace", windowsVirtualKeyCode: 8, modifiers: 0 },
  ];
}

async function tabInfo(tabId: number): Promise<{ url: string; title: string }> {
  const tab = await deadline(
    chrome.tabs.get(tabId),
    CHROME_API_DEADLINE_MS,
    `chrome.tabs.get(${tabId})`,
  ).catch(() => null);
  return { url: tab?.url ?? "", title: tab?.title ?? "" };
}

export async function typeText(params: Record<string, unknown>): Promise<Record<string, unknown>> {
  const surface = await requireSurface(params.tab);
  const tabId = surface.tabId;
  const selector = params.selector ?? params.ref;
  const target = await resolveTarget(surface, selector);
  const nodeId = target.nodeId;
  await cdp(tabId, "DOM.scrollIntoViewIfNeeded", { nodeId });
  const objectId = await objectIdFor(tabId, nodeId);
  const mode = typeof params.mode === "string" ? params.mode : "";

  const probe = await callOnNode<{ kind?: string }>(tabId, objectId, EDITABLE_PROBE_FUNCTION);

  // Native <input>/<textarea> fill (mode "" or "replace"): KEEP the prototype
  // setter + input/change + exact value read-back. `builtin.py`'s legacy branch
  // compares `value == text` on this path (including `secret_ref`, which must
  // fill password inputs cleanly and never echo the value).
  if (probe?.kind === "input" && mode !== "insert") {
    const value = await callOnNode<string>(
      tabId,
      objectId,
      `function(text){
        if(typeof this.focus==='function') this.focus();
        if('value' in this){
          const setter=Object.getOwnPropertyDescriptor(Object.getPrototypeOf(this),'value');
          if(setter&&setter.set){setter.set.call(this,text);} else {this.value=text;}
          this.dispatchEvent(new Event('input',{bubbles:true}));
          this.dispatchEvent(new Event('change',{bubbles:true}));
          return this.value;
        }
        return '';
      }`,
      [String(params.text ?? "")],
    );
    const info = await tabInfo(tabId);
    return { value: value ?? "", url: info.url, title: info.title, resolved: target };
  }

  // Rich-text keys path: contenteditable in ANY mode, or input/textarea in
  // `mode="insert"`. NEVER selectAll (except the explicit trusted replace chord
  // below), NEVER write textContent, NEVER fall back to a DOM write: a rich
  // editor's model and DOM must change only through its own input pipeline.
  const text = normalizeTypeText(String(params.text ?? ""));
  const totalCodePoints = countCodePoints(text);
  const rawBudget = typeof params.budget_s === "number" && Number.isFinite(params.budget_s)
    ? params.budget_s
    : DEFAULT_TYPE_BUDGET_S;
  const budgetMs = Math.max(1, Math.min(MAX_TYPE_BUDGET_S, rawBudget)) * 1000;

  // Focus emulation MUST be enabled BEFORE this.focus() and the focus check:
  // on an intentionally inactive background tab Chrome suppresses focus()
  // without it, so checking focus before turning emulation on falsely refuses
  // real editable hosts (measured on Chrome 159 headless).
  await cdp(tabId, "Emulation.setFocusEmulationEnabled", { enabled: true });
  let charsTyped = 0;
  const startMs = performance.now();
  try {
    const focus = await callOnNode<FocusOutcome>(tabId, objectId, FOCUS_CARET_FUNCTION, ["insert"]);
    if (!focus?.ok) {
      const reason = focus?.reason === "not_focused" ? "not_focused" : "not_editable";
      throw new BridgeCommandError(
        "element_not_found",
        `${String(selector)} is ${reason === "not_focused" ? "unable to take or keep keyboard focus" : "not an editable input, textarea, or contenteditable editing host (interactive descendants of a rich editor cannot be typed into directly)"}; nothing was typed`,
        { reason },
      );
    }
    if (focus.kind === "contenteditable" && mode === "replace") {
      await cdpInputBatch(tabId, selectAllDeleteEvents(focus.isMac));
    }
    const batches = buildKeyBatches(text);
    for (let i = 0; i < batches.length; i++) {
      const elapsedMs = performance.now() - startMs;
      if (elapsedMs >= budgetMs) break;
      // Focus emulation is already holding DOM focus on this tab; re-checking
      // via Runtime.callFunctionOn before EVERY batch doubles renderer round
      // trips and queues behind pending input work. Check before the first
      // batch and periodically thereafter (plus truthful partial counts if a
      // batch stalls).
      if (i === 0 || i % 16 === 0) {
        const stillFocused = await callOnNode<boolean>(tabId, objectId, FOCUS_RETAINED_FUNCTION).catch(
          () => false,
        );
        if (!stillFocused) break;
      }
      await cdpInputBatch(tabId, batches[i]!.events);
      charsTyped += batches[i]!.codePoints;
    }
  } finally {
    await cdp(tabId, "Emulation.setFocusEmulationEnabled", { enabled: false }).catch(() => undefined);
  }

  // Bounded read-back tail only: rich editors transform smart quotes/markdown
  // and preserve surrounding document text by design, so whole-field equality
  // is meaningless here. Short 1.2 s bound so a busy renderer never loses the
  // chars_typed receipt or pushes the reply past the daemon's 25 s timeout.
  const value = await deadline(
    callOnNode<string>(
      tabId,
      objectId,
      `function(){
        const raw = this.isContentEditable ? (this.textContent || '') : ('value' in this ? String(this.value || '') : (this.textContent || ''));
        return raw.slice(-500);
      }`,
    ),
    1200,
    `type tail read-back on ${tabId}`,
  ).catch(() => "");
  const info = await tabInfo(tabId);
  return {
    via: "keys",
    chars_typed: charsTyped,
    complete: charsTyped === totalCodePoints,
    value: value ?? "",
    url: info.url,
    title: info.title,
    resolved: target,
  };
}

/** UI `press`'s target-focus function: focus ANY focusable element (shortcuts
 * often live on non-editable tabindex hosts) without selecting anything. */
const PRESS_FOCUS_FUNCTION = `function () {
  const focusFn = this.focus;
  if (typeof focusFn === 'function') focusFn.call(this, { preventScroll: true });
  return this.getRootNode().activeElement === this;
}`;

/**
 * `press`: ONE closed-grammar key chord via CDP `Input.dispatchKeyEvent` on an
 * intentionally inactive tab. The closed grammar in `driver/press-chord.ts` is
 * the ONLY source of key/code/vk/modifiers/text — caller `text` or `commands`
 * params are never read, so `press` cannot smuggle strings past `type`.
 */
export async function press(params: Record<string, unknown>): Promise<Record<string, unknown>> {
  // Parse before ANY page work: a refused chord must have touched nothing.
  const chord = parsePressChord(params.key);
  if (!chord) {
    throw new BridgeCommandError(
      "unsupported_key",
      `unsupported key: ${describeRefusedKey(params.key)}`,
      {
        key:
          typeof params.key === "string"
            ? describeRefusedKey(params.key)
            : ((params.key ?? null) as string | null),
      },
    );
  }
  const surface = await requireSurface(params.tab);
  const tabId = surface.tabId;
  const before = (await tabInfo(tabId)).url;
  let target: ResolvedTarget | undefined;
  const rawSelector = params.selector ?? params.ref;
  const selectorStr = typeof rawSelector === "string" ? rawSelector.trim() : "";
  let focusObjectId: string | undefined;
  if (selectorStr) {
    target = await resolveTarget(surface, selectorStr);
    await cdp(tabId, "DOM.scrollIntoViewIfNeeded", { nodeId: target.nodeId });
    focusObjectId = await objectIdFor(tabId, target.nodeId);
  }

  const event = {
    key: chord.key,
    code: chord.code,
    windowsVirtualKeyCode: chord.windowsVirtualKeyCode,
    modifiers: chord.modifiers,
  };

  let navigationSeen = false;
  let signalNav!: () => void;
  const navStarted = new Promise<void>((resolve) => {
    signalNav = resolve;
  });
  const noteNav = (details: { tabId: number; frameId: number }) => {
    if (details.tabId === tabId && details.frameId === 0) {
      navigationSeen = true;
      signalNav();
    }
  };
  const onBefore = (d: chrome.webNavigation.WebNavigationParentedCallbackDetails) => noteNav(d);
  const onHistory = (d: chrome.webNavigation.WebNavigationTransitionCallbackDetails) => noteNav(d);
  chrome.webNavigation.onBeforeNavigate.addListener(onBefore);
  chrome.webNavigation.onHistoryStateUpdated.addListener(onHistory);
  try {
    // Enable focus emulation BEFORE focusing selector (or before dispatch when
    // no selector is given) so the inactive tab's focused element holds focus.
    await cdp(tabId, "Emulation.setFocusEmulationEnabled", { enabled: true });
    try {
      if (focusObjectId) {
        const focused = await callOnNode<boolean>(tabId, focusObjectId, PRESS_FOCUS_FUNCTION);
        if (focused !== true) {
          throw new BridgeCommandError(
            "element_not_found",
            `${selectorStr} cannot take focus (it is not focusable, e.g. a non-interactive element with no tabindex), so nothing was pressed`,
            { reason: "not_focused" },
          );
        }
      }
      let keyDownFailed = true;
      try {
        await cdp(tabId, "Input.dispatchKeyEvent", {
          ...event,
          type: "keyDown",
          // Only plain character presses carry text (parser decides); a
          // shortcut with `text` would type into an editable and fire keypress.
          ...(chord.text !== undefined
            ? { text: chord.text, unmodifiedText: chord.unmodifiedText }
            : {}),
        });
        keyDownFailed = false;
      } finally {
        // Always release so a failed dispatch never strands a modifier bit.
        const release = cdp(tabId, "Input.dispatchKeyEvent", { ...event, type: "keyUp" });
        if (keyDownFailed) await release.catch(() => undefined);
        else await release;
      }
    } finally {
      await cdp(tabId, "Emulation.setFocusEmulationEnabled", { enabled: false }).catch(() => undefined);
    }
    // Bounded grace for an async navigation started by Enter/button activation:
    // return at once if navigation starts, otherwise never block on a blind 1.2 s
    // sleep for a simple character press.
    await Promise.race([navStarted, new Promise((resolve) => setTimeout(resolve, 150))]);
    if (navigationSeen) {
      await settle(tabId, 10_000).catch(() => undefined);
    }
  } finally {
    chrome.webNavigation.onBeforeNavigate.removeListener(onBefore);
    chrome.webNavigation.onHistoryStateUpdated.removeListener(onHistory);
  }
  const info = await tabInfo(tabId);
  return {
    key: chord.canonical,
    navigated: navigationSeen || info.url !== before,
    url: info.url,
    title: info.title,
    ...(target ? { resolved: target } : {}),
  };
}

/**
 * `paste`: insert `text` (and optional `html`) at the caret on the target.
 *
 * NEVER touches the OS clipboard and needs NO new manifest permissions
 * (`clipboardWrite`/`clipboardRead`/`offscreen` would trigger a Chrome
 * permission warning that disables auto-updated installs). On contenteditable
 * this dispatches a page-level cancelable `ClipboardEvent` with a `DataTransfer`
 * — ProseMirror/TipTap handle it synchronously and preserve formatting, but
 * `isTrusted` is false and pages checking `isTrusted` reject it (reported
 * honestly via `handled: false`, never as success). On native `<input>`/
 * `<textarea>` untrusted paste events have no default insertion, so insertion
 * goes through `setRangeText` + input/change.
 */
export async function paste(params: Record<string, unknown>): Promise<Record<string, unknown>> {
  const surface = await requireSurface(params.tab);
  const tabId = surface.tabId;
  const selector = params.selector ?? params.ref;
  const target = await resolveTarget(surface, selector);
  await cdp(tabId, "DOM.scrollIntoViewIfNeeded", { nodeId: target.nodeId });
  const objectId = await objectIdFor(tabId, target.nodeId);

  await cdp(tabId, "Emulation.setFocusEmulationEnabled", { enabled: true });
  try {
    const focus = await callOnNode<FocusOutcome>(tabId, objectId, FOCUS_CARET_FUNCTION, ["paste"]);
    if (!focus?.ok) {
      const reason = focus?.reason === "not_focused" ? "not_focused" : "not_editable";
      throw new BridgeCommandError(
        "element_not_found",
        `${String(selector)} ${reason === "not_focused" ? "cannot hold keyboard focus" : "is not an editable target"}, so nothing was pasted`,
        { reason },
      );
    }

    const text = String(params.text ?? "");
    const html = typeof params.html === "string" ? params.html : "";
    if (focus.kind === "contenteditable") {
      const out = await callOnNode<{
        defaultPrevented?: boolean;
        dispatchResult?: boolean;
        handled?: boolean;
        text?: string;
      }>(
        tabId,
        objectId,
        `async function(payload){
          const before = this.textContent || '';
          const dt = new DataTransfer();
          dt.setData('text/plain', payload.text);
          if (payload.html) dt.setData('text/html', payload.html);
          const ev = new ClipboardEvent('paste', { clipboardData: dt, bubbles: true, cancelable: true });
          const ok = this.dispatchEvent(ev);
          // defaultPrevented ALONE is not success: a rejecting handler calls
          // preventDefault() without inserting. Require actual text/DOM change at
          // the target (with a short grace only when defaultPrevented so an async
          // handler has one tick to land its transaction).
          let after = this.textContent || '';
          if (ev.defaultPrevented && after === before) {
            await new Promise((r) => setTimeout(r, 60));
            after = this.textContent || '';
          }
          return { defaultPrevented: ev.defaultPrevented, dispatchResult: ok, handled: after !== before, text: after.slice(-500) };
        }`,
        [{ text, html }],
      );
      const info = await tabInfo(tabId);
      return {
        via: "paste_event",
        trusted: false,
        handled: Boolean(out?.handled),
        value: out?.text ?? "",
        url: info.url,
        title: info.title,
        resolved: target,
      };
    }

    const out = await callOnNode<{ handled?: boolean; text?: string }>(
      tabId,
      objectId,
      `function(payload){
        const text = payload.text;
        const before = this.value || '';
        let inserted = false;
        try {
          const s = typeof this.selectionStart === 'number' ? this.selectionStart : before.length;
          const e = typeof this.selectionEnd === 'number' ? this.selectionEnd : s;
          this.setRangeText(text, s, e, 'end');
          inserted = true;
        } catch (_err) {
          const setter = Object.getOwnPropertyDescriptor(Object.getPrototypeOf(this), 'value');
          if (setter && setter.set) setter.set.call(this, text); else this.value = text;
          inserted = true;
        }
        this.dispatchEvent(new Event('input', { bubbles: true }));
        this.dispatchEvent(new Event('change', { bubbles: true }));
        const after = this.value || '';
        return { handled: inserted && (after !== before || text.length === 0), text: after.slice(-500) };
      }`,
      [{ text }],
    );
    const info = await tabInfo(tabId);
    return {
      via: "input_range",
      trusted: false,
      handled: Boolean(out?.handled),
      value: out?.text ?? "",
      url: info.url,
      title: info.title,
      resolved: target,
    };
  } finally {
    await cdp(tabId, "Emulation.setFocusEmulationEnabled", { enabled: false }).catch(() => undefined);
  }
}
