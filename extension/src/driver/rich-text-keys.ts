/**
 * Pure per-code-point keyboard event tables for rich-text `type`.
 *
 * Host-free on purpose (vendored by local-operator-ui via gen_ts): everything
 * here builds plain CDP `Input.dispatchKeyEvent` parameter dictionaries from
 * the caller's text and nothing else. No DOM calls, no chrome.* APIs.
 *
 * WHY PER-CODE-POINT EVENTS AND NOT `Input.insertText` OR `textContent`:
 * `Input.insertText` and DOM `textContent` writes fire no `keydown`/`keypress`/
 * `keyup`, so Enter keymaps, list continuation and markdown shortcuts in
 * ProseMirror/TipTap never run, and `textContent` flattens block structure.
 * A real `keyDown`/`keyUp` pair per code point produces trusted
 * `keydown → keypress → beforeinput(insertText) → input → keyup` sequences on an
 * intentionally inactive tab (with transient focus emulation enabled).
 *
 * CODE POINTS, NEVER UTF-16 INDICES: iterating with `for (const cp of text)`
 * keeps each code point's keyDown/keyUp pair intact, so surrogate-pair emoji
 * (👩‍💻 ZWJ sequences, 🇺🇸 regional-indicator flags) and combining marks
 * (`e\u0301`) reassemble in the editor's own composition/selection logic instead
 * of failing CDP validation (`-32602` on lone surrogates or multi-codepoint
 * clusters passed as one `text`).
 */

/** Code points per pipelined batch: large enough to amortize round trips
 * (measured ~3x throughput vs serial await), small enough to bound focus-loss
 * and budget checks to well under a second. */
export const KEY_BATCH_CODEPOINTS = 50;

/** Default and hard ceiling for one wire call's typing budget in seconds. The
 * daemon allows `type` 25 s and `paste` 25 s; a 20 s default (22 s ceiling) keeps
 * the whole batch loop inside the daemon timeout with margin to reply. */
export const DEFAULT_TYPE_BUDGET_S = 20;
export const MAX_TYPE_BUDGET_S = 22;

/** Mirror of desktop `CONTENTEDITABLE_SELECTOR` (actions/frames.ts): a target
 * must be the editing HOST itself, never an interactive/void descendant that
 * merely inherits `isContentEditable` from one. */
export const CONTENTEDITABLE_SELECTOR =
  '[contenteditable]:not([contenteditable="false"]):not([contenteditable="inherit"]):not(button):not(a):not(input):not(select):not(textarea):not(iframe):not(img):not(video):not(audio):not([disabled]):not([readonly])';

/** Self-contained expression usable inside any page-function string: takes an
 * element expression's value and returns true iff it is an editing host. */
export const CONTENTEDITABLE_CHECK_SOURCE = `(function(el){return Boolean(el && el.nodeType === 1 && typeof el.matches === 'function' && el.isContentEditable && el.matches(${JSON.stringify(CONTENTEDITABLE_SELECTOR)}));})`;

/** Normalize newlines once so batch substrings and `codePoints` agree with the
 * host's cursor slicing. */
export function normalizeTypeText(text: string): string {
  return text.replace(/\r\n/g, "\n").replace(/\r/g, "\n");
}

/** Number of code points (not UTF-16 code units); matches Python `len`. */
export function countCodePoints(text: string): number {
  let count = 0;
  for (const _cp of text) {
    void _cp;
    count += 1;
  }
  return count;
}

export interface KeyBatch {
  /** Original normalized code points in this batch (code-point count matches
   * `codePoints`). */
  text: string;
  codePoints: number;
  /** Flat CDP `Input.dispatchKeyEvent` params (keyDown then keyUp per code point). */
  events: Record<string, unknown>[];
}

const HIGH_SURROGATE_MIN = 0xd800;
const LOW_SURROGATE_MAX = 0xdfff;

function isLoneSurrogate(cp: string): boolean {
  if (cp.length !== 1) return false;
  const code = cp.charCodeAt(0);
  return code >= HIGH_SURROGATE_MIN && code <= LOW_SURROGATE_MAX;
}

function charCodeVk(cp: string): { code?: string; windowsVirtualKeyCode?: number } {
  if (/^[A-Za-z]$/.test(cp)) {
    const upper = cp.toUpperCase();
    return { code: `Key${upper}`, windowsVirtualKeyCode: upper.charCodeAt(0) };
  }
  if (/^[0-9]$/.test(cp)) {
    return { code: `Digit${cp}`, windowsVirtualKeyCode: cp.charCodeAt(0) };
  }
  if (cp === " ") {
    return { code: "Space", windowsVirtualKeyCode: 32 };
  }
  // Other punctuation and non-ASCII characters: `text` governs insertion and
  // `modifiers: 0` avoids Shift-corrupting layout-dependent symbols. Measured
  // exact on ProseMirror for é, ñ, ’, —, €, !, @, {, ?, ", ', emoji, CJK, etc.
  return {};
}

function keyEventsForCodePoint(
  rawCp: string,
): [Record<string, unknown>, Record<string, unknown>] {
  if (rawCp === "\n") {
    return [
      {
        type: "keyDown",
        key: "Enter",
        code: "Enter",
        windowsVirtualKeyCode: 13,
        nativeVirtualKeyCode: 13,
        // "\r" on Enter keyDown is what non-keymap plain textareas turn into a
        // newline, while ProseMirror's Enter keymap handles the key itself.
        text: "\r",
        unmodifiedText: "\r",
        modifiers: 0,
      },
      {
        type: "keyUp",
        key: "Enter",
        code: "Enter",
        windowsVirtualKeyCode: 13,
        nativeVirtualKeyCode: 13,
        modifiers: 0,
      },
    ];
  }
  // CDP cannot encode a lone surrogate in JSON/UTF-8; substitute U+FFFD for the
  // WIRE events while still consuming ONE code point so cursor advancement on
  // the caller's string stays 1:1 with `codePoints`.
  const cp = isLoneSurrogate(rawCp) ? "\uFFFD" : rawCp;
  const upperAscii = /^[A-Z]$/.test(cp);
  const modifiers = upperAscii ? 8 : 0;
  const unmodifiedText = upperAscii ? cp.toLowerCase() : cp;
  const vk = charCodeVk(cp);
  return [
    {
      type: "keyDown",
      key: cp,
      text: cp,
      unmodifiedText,
      ...vk,
      modifiers,
    },
    {
      type: "keyUp",
      key: cp,
      ...vk,
      modifiers,
    },
  ];
}

export function buildKeyBatches(
  text: string,
  batchCodePoints: number = KEY_BATCH_CODEPOINTS,
): KeyBatch[] {
  const normalized = normalizeTypeText(text);
  const size =
    Number.isFinite(batchCodePoints) && batchCodePoints >= 1
      ? Math.floor(batchCodePoints)
      : KEY_BATCH_CODEPOINTS;
  const batches: KeyBatch[] = [];
  let batchText = "";
  let batchEvents: Record<string, unknown>[] = [];
  let count = 0;
  for (const cp of normalized) {
    batchText += cp;
    const pair = keyEventsForCodePoint(cp);
    batchEvents.push(pair[0], pair[1]);
    count += 1;
    if (count >= size) {
      batches.push({ text: batchText, codePoints: count, events: batchEvents });
      batchText = "";
      batchEvents = [];
      count = 0;
    }
  }
  if (count > 0) {
    batches.push({ text: batchText, codePoints: count, events: batchEvents });
  }
  return batches;
}

/** Page-function source: classify a resolved node without mutating it.
 * `password` inputs are never read back here or anywhere on this path. */
export const EDITABLE_PROBE_FUNCTION = `function () {
  const ceSel = ${JSON.stringify(CONTENTEDITABLE_SELECTOR)};
  if ('value' in this && (this.tagName === 'INPUT' || this.tagName === 'TEXTAREA')) {
    return { kind: 'input', tag: this.tagName.toLowerCase() };
  }
  if (this.isContentEditable && typeof this.matches === 'function' && this.matches(ceSel)) {
    return { kind: 'contenteditable', tag: this.tagName.toLowerCase() };
  }
  return { kind: 'not_editable', tag: String(this.tagName || '').toLowerCase(), inheritedEditable: Boolean(this.isContentEditable) };
}`;

/** Page-function source: focus the node with caret-preserving semantics and
 * verify focus retention. Never selects all.
 *
 * Modes:
 * - "insert": input/textarea keep an existing selection when already focused
 *   (or collapse to end of value when unfocused); contenteditable keeps a
 *   selection already anchored inside the host, else collapses to end of host.
 * - "paste": same caret placement as "insert" (never selectAll).
 * - "press": focus any focusable element (not necessarily editable) and verify.
 *
 * Returns `{ ok, reason?, kind, isMac }` where `reason` is `"not_editable"` or
 * `"not_focused"`. */
export const FOCUS_CARET_FUNCTION = `function (mode) {
  const ceSel = ${JSON.stringify(CONTENTEDITABLE_SELECTOR)};
  const nav = typeof navigator !== 'undefined' ? navigator : {};
  const plat = (nav.userAgentData && nav.userAgentData.platform) || nav.platform || '';
  const isMac = /mac|iphone|ipad|ipod/i.test(plat) || (!plat && /Mac/.test(nav.userAgent || ''));
  const root = typeof this.getRootNode === 'function' ? this.getRootNode() : null;
  const doc = this.ownerDocument || (typeof document !== 'undefined' ? document : null);
  const getActive = () => (root && root.activeElement !== undefined ? root.activeElement : doc && doc.activeElement);
  let kind = 'other';
  if ('value' in this && (this.tagName === 'INPUT' || this.tagName === 'TEXTAREA')) {
    kind = 'input';
  } else if (this.isContentEditable && typeof this.matches === 'function' && this.matches(ceSel)) {
    kind = 'contenteditable';
  }
  const m = typeof mode === 'string' ? mode : 'insert';
  if (m !== 'press' && kind === 'other') {
    return { ok: false, reason: 'not_editable', kind, isMac };
  }
  if (m !== 'press' && (this.disabled || this.readOnly)) {
    return { ok: false, reason: 'not_editable', kind, isMac };
  }
  const wasFocused = getActive() === this;
  if (typeof this.focus === 'function') {
    try { this.focus({ preventScroll: true }); } catch (_e) { this.focus(); }
  }
  if (kind === 'input') {
    if (!wasFocused && typeof this.setSelectionRange === 'function') {
      try {
        const len = (this.value || '').length;
        this.setSelectionRange(len, len);
      } catch (_e) {}
    }
  } else if (kind === 'contenteditable') {
    const sel = (root && typeof root.getSelection === 'function' && root.getSelection()) || (doc && typeof doc.getSelection === 'function' && doc.getSelection());
    const anchor = sel && sel.anchorNode;
    const inside = Boolean(anchor && (anchor === this || this.contains(anchor)));
    if (!inside && sel && doc) {
      const range = doc.createRange();
      range.selectNodeContents(this);
      range.collapse(false);
      sel.removeAllRanges();
      sel.addRange(range);
    }
  }
  const ok = getActive() === this;
  return { ok, ...(ok ? {} : { reason: 'not_focused' }), kind, isMac };
}`;

/** Cheap per-batch focus retention check on a contenteditable or input. */
export const FOCUS_RETAINED_FUNCTION = `function () {
  const root = typeof this.getRootNode === 'function' ? this.getRootNode() : null;
  const doc = this.ownerDocument || (typeof document !== 'undefined' ? document : null);
  const active = root && root.activeElement !== undefined ? root.activeElement : doc && doc.activeElement;
  return active === this;
}`;
