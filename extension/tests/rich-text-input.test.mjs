/* Behaviour tests for extension `type`/`press`/`paste` handlers and `cdpInputBatch`
 * against a mocked chrome.debugger bridge. Asserts real CDP call sequences and
 * page functions, never source text of the handler itself. */

import assert from "node:assert/strict";
import test from "node:test";
import { build } from "esbuild";
import { pathToFileURL } from "node:url";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

const TAB = 21;
const SURFACE = "bridge:21:nonce21";

async function loadHandlers({ onCallFunction, onSendCommand } = {}) {
  const dir = await mkdtemp(join(tmpdir(), "lop-input-cmds-"));
  const outfile = join(dir, "cmds.mjs");
  await build({
    stdin: {
      contents: [
        "export { typeText, press, paste } from './src/commands/input.ts';",
        "export { cdpInputBatch } from './src/cdp.ts';",
        "export { EDITABLE_PROBE_FUNCTION, FOCUS_CARET_FUNCTION, FOCUS_RETAINED_FUNCTION } from './src/driver/rich-text-keys.ts';",
      ].join("\n"),
      resolveDir: process.cwd(),
    },
    bundle: true,
    platform: "node",
    format: "esm",
    outfile,
  });

  const calls = [];
  calls.emulationAtFocus = [];
  let focusEmulationOn = false;
  const dbgListeners = { onBefore: [], onHistory: [] };
  globalThis.chrome = {
    storage: {
      session: {
        get: async (keys) => {
          const wanted = Array.isArray(keys) ? keys : [keys];
          const state = {
            surfaces: { [SURFACE]: { tabId: TAB, nonce: "nonce21", epoch: 1, createdAt: 0, lastUsedAt: 0 } },
            refs: {},
          };
          return Object.fromEntries(wanted.filter((key) => key in state).map((key) => [key, state[key]]));
        },
        set: async () => {},
      },
      local: { get: async () => ({}), set: async () => {} },
    },
    tabs: {
      get: async (tabId) => {
        assert.equal(tabId, TAB);
        return { url: "https://example.test/page", title: "Rich Test" };
      },
    },
    webNavigation: {
      onBeforeNavigate: { addListener: (fn) => dbgListeners.onBefore.push(fn), removeListener: (fn) => { dbgListeners.onBefore = dbgListeners.onBefore.filter((x) => x !== fn); } },
      onHistoryStateUpdated: { addListener: (fn) => dbgListeners.onHistory.push(fn), removeListener: (fn) => { dbgListeners.onHistory = dbgListeners.onHistory.filter((x) => x !== fn); } },
    },
    debugger: {
      attach: async () => {},
      detach: async () => {},
      onDetach: { addListener: () => {} },
      sendCommand: async (target, method, params) => {
        calls.push({ method, params, target });
        if (method === "Emulation.setFocusEmulationEnabled") {
          focusEmulationOn = Boolean(params?.enabled);
        }
        if (
          method === "Runtime.callFunctionOn" &&
          (String(params?.functionDeclaration || "").includes("const m = typeof mode === 'string'") ||
            String(params?.functionDeclaration || "").includes("const focusFn = this.focus"))
        ) {
          calls.emulationAtFocus.push(focusEmulationOn);
        }
        if (onSendCommand) {
          const custom = await onSendCommand(method, params, calls);
          if (custom !== undefined) return custom;
        }
        if (method === "DOM.getDocument") return { root: { nodeId: 1 } };
        if (method === "DOM.querySelector") return { nodeId: 42 };
        if (method === "DOM.scrollIntoViewIfNeeded") return {};
        if (method === "DOM.resolveNode") return { object: { objectId: "object:42" } };
        if (method === "Runtime.callFunctionOn") {
          const value = onCallFunction ? await onCallFunction(params, calls) : "value";
          return { result: { value } };
        }
        return {};
      },
    },
  };
  const mod = await import(pathToFileURL(outfile).href);
  return { mod, calls, close: () => rm(dir, { recursive: true, force: true }) };
}

function makeContentModel(initial = "Existing body", { canFocus = true, isContentEditable = true, kind = "contenteditable" } = {}) {
  return { text: initial, caret: initial.length, selectedAll: false, canFocus, isContentEditable, kind, lastFocusMode: null };
}

function standardCallOn(model) {
  return (params) => {
    const fn = params.functionDeclaration;
    if (fn.includes("return { kind: 'other' };")) {
      if (model.kind !== "input") return { kind: "other" };
      model.text = String(params.arguments?.[0]?.value ?? "");
      return { kind: "input", value: model.text };
    }
    if (fn.includes("inheritedEditable")) return { kind: model.kind, tag: "div" };
    if (fn.includes("const m = typeof mode === 'string'")) {
      model.lastFocusMode = params.arguments?.[0]?.value ?? "insert";
      if (model.kind === "other" && model.lastFocusMode !== "press") return { ok: false, reason: "not_editable", kind: "other", isMac: true };
      if (!model.canFocus) return { ok: false, reason: "not_focused", kind: model.kind, isMac: true };
      return { ok: true, kind: model.kind, isMac: true };
    }
    if (fn.includes("return active === this;")) return model.canFocus;
    if (fn.includes("this.getRootNode().activeElement === this") && !fn.includes("selectAll")) {
      return model.canFocus;
    }
    if (fn.includes("slice(-500)")) return model.text.slice(-500);
    if (fn.includes("Object.getOwnPropertyDescriptor(Object.getPrototypeOf(this),'value')")) {
      model.text = String(params.arguments?.[0]?.value ?? "");
      return model.text;
    }
    return null;
  };
}

function applyKeyDownToModel(model, ev) {
  if (ev.type !== "keyDown") return;
  if (ev.key === "a" && (ev.modifiers & 4 || ev.modifiers & 2)) {
    model.selectedAll = true;
    return;
  }
  if (ev.key === "Backspace") {
    if (model.selectedAll) {
      model.text = "";
      model.caret = 0;
      model.selectedAll = false;
    } else if (model.caret > 0) {
      model.text = model.text.slice(0, model.caret - 1) + model.text.slice(model.caret);
      model.caret -= 1;
    }
    return;
  }
  if (typeof ev.text === "string" && ev.text.length > 0) {
    const insert = ev.text === "\r" ? "\n" : ev.text;
    if (model.selectedAll) {
      model.text = insert;
      model.caret = insert.length;
      model.selectedAll = false;
    } else {
      model.text = model.text.slice(0, model.caret) + insert + model.text.slice(model.caret);
      model.caret += insert.length;
    }
  }
}

test("cdpInputBatch pipelines all sendCommands synchronously before awaiting any reply", async () => {
  let resolveFirstBatch;
  const gates = [];
  const { mod, calls, close } = await loadHandlers({
    onSendCommand: (method) => {
      if (method === "Input.dispatchKeyEvent") {
        return new Promise((resolve) => gates.push(resolve));
      }
      return undefined;
    },
  });
  try {
    const events = [
      { type: "keyDown", key: "a", text: "a" },
      { type: "keyUp", key: "a" },
      { type: "keyDown", key: "b", text: "b" },
      { type: "keyUp", key: "b" },
    ];
    let settled = false;
    const p = mod.cdpInputBatch(TAB, events).then(() => { settled = true; });
    // Drain microtasks enough for attach() + synchronous issuance.
    for (let i = 0; i < 10; i += 1) await Promise.resolve();
    const keyCalls = calls.filter((c) => c.method === "Input.dispatchKeyEvent");
    assert.equal(keyCalls.length, 4, "all 4 key events issued before any resolved");
    assert.deepEqual(keyCalls.map((c) => c.params.key), ["a", "a", "b", "b"]);
    assert.equal(settled, false, "batch still awaits replies");
    void resolveFirstBatch;
    for (const g of gates) g({});
    await p;
    assert.equal(settled, true);
    await mod.cdpInputBatch(TAB, []);
  } finally {
    await close();
  }
});

test("typeText on contenteditable preserves structure, sends pipelined keys, never writes textContent or selectAll", async () => {
  const model = makeContentModel("<h1>Existing Title</h1><p>Existing body</p>");
  const { mod, calls, close } = await loadHandlers({
    onCallFunction: standardCallOn(model),
    onSendCommand: (method, params) => {
      if (method === "Input.dispatchKeyEvent") applyKeyDownToModel(model, params);
      return undefined;
    },
  });
  try {
    const payload = " APPENDED\nSecond line 🙂";
    const out = await mod.typeText({ tab: SURFACE, selector: "#ed", text: payload });
    assert.equal(out.via, "keys");
    assert.ok(calls.emulationAtFocus.length > 0 && calls.emulationAtFocus.every(Boolean), "focus emulation enabled BEFORE type focus()");
    assert.equal(out.chars_typed, [...payload].length);
    assert.equal(out.complete, true);
    assert.equal(out.value, model.text.slice(-500));
    assert.equal(out.url, "https://example.test/page");
    assert.equal(out.resolved.nodeId, 42);
    assert.ok(model.text.startsWith("<h1>Existing Title</h1><p>Existing body</p>"), "existing text not wiped");

    const runtimeFns = calls.filter((c) => c.method === "Runtime.callFunctionOn").map((c) => c.params.functionDeclaration);
    for (const fn of runtimeFns) {
      assert.ok(!/textContent\s*=[^=]/.test(fn), "no textContent assignment allowed");
      assert.ok(!/innerHTML\s*=[^=]/.test(fn), "no innerHTML assignment allowed");
      assert.ok(!fn.includes("execCommand"), "no execCommand selectAll");
    }
    const keyCalls = calls.filter((c) => c.method === "Input.dispatchKeyEvent");
    assert.equal(keyCalls.length, [...payload].length * 2);
    const em = calls.filter((c) => c.method === "Emulation.setFocusEmulationEnabled").map((c) => c.params.enabled);
    assert.deepEqual(em, [true, false]);
  } finally {
    await close();
  }
});

test("typeText mode=replace on contenteditable uses trusted select-all + Backspace chords, not DOM write", async () => {
  const model = makeContentModel("Old heading text");
  const { mod, calls, close } = await loadHandlers({
    onCallFunction: standardCallOn(model),
    onSendCommand: (method, params) => {
      if (method === "Input.dispatchKeyEvent") applyKeyDownToModel(model, params);
      return undefined;
    },
  });
  try {
    const out = await mod.typeText({ tab: SURFACE, selector: "#ed", text: "New", mode: "replace" });
    assert.equal(out.via, "keys");
    assert.equal(out.complete, true);
    assert.equal(model.text, "New");
    const keyCalls = calls.filter((c) => c.method === "Input.dispatchKeyEvent").map((c) => c.params);
    assert.equal(keyCalls[0].key, "a");
    assert.ok(keyCalls[0].modifiers === 4 || keyCalls[0].modifiers === 2);
    assert.equal(keyCalls[2].key, "Backspace");
    for (const call of calls.filter((c) => c.method === "Runtime.callFunctionOn")) {
      assert.ok(!/textContent\s*=[^=]/.test(call.params.functionDeclaration));
    }
  } finally {
    await close();
  }
});

test("typeText honors budget_s partial progress and cleans up focus emulation", async () => {
  const model = makeContentModel("");
  const { mod, calls, close } = await loadHandlers({
    onCallFunction: standardCallOn(model),
  });
  const origNow = performance.now.bind(performance);
  let fakeNow = 1000;
  performance.now = () => fakeNow;
  // Advance clock inside each Input.dispatchKeyEvent batch completion so budget check trips after batch 1.
  let keyBatchesSent = 0;
  const { mod: mod2, calls: calls2, close: close2 } = await loadHandlers({
    onCallFunction: standardCallOn(makeContentModel("")),
    onSendCommand: (method, params) => {
      if (method === "Input.dispatchKeyEvent" && params.type === "keyUp") {
        // count every 50th keyUp (batch size 50)
        keyBatchesSent += 1;
        if (keyBatchesSent % 50 === 0) fakeNow += 1500;
      }
      return undefined;
    },
  });
  await close();
  try {
    const text = "x".repeat(180);
    const out = await mod2.typeText({ tab: SURFACE, selector: "#ed", text, budget_s: 1 });
    assert.equal(out.via, "keys");
    assert.equal(out.complete, false);
    assert.ok(out.chars_typed > 0 && out.chars_typed < text.length, `partial chars_typed=${out.chars_typed}`);
    assert.equal(out.chars_typed % 50, 0);
    const em = calls2.filter((c) => c.method === "Emulation.setFocusEmulationEnabled").map((c) => c.params.enabled);
    assert.deepEqual(em, [true, false]);
    void calls;
  } finally {
    performance.now = origNow;
    await close2();
  }
});

test("typeText refuses not_focused and not_editable (button inside contenteditable) before sending any key", async () => {
  for (const [reason, canFocus, kind] of [["not_focused", false, "contenteditable"], ["not_editable", true, "other"]]) {
    const model = makeContentModel("button label", { canFocus, isContentEditable: reason === "not_focused", kind });
    const { mod, calls, close } = await loadHandlers({ onCallFunction: standardCallOn(model) });
    try {
      await assert.rejects(
        mod.typeText({ tab: SURFACE, selector: "#btn", text: "hi" }),
        (err) => {
          assert.equal(err.code, "element_not_found");
          assert.equal(err.data.reason, reason);
          assert.equal(calls.filter((c) => c.method === "Emulation.setFocusEmulationEnabled").slice(-1)[0]?.params?.enabled, false, "emulation restored off after refusal"); return true;
        },
      );
      assert.equal(calls.filter((c) => c.method === "Input.dispatchKeyEvent").length, 0);
      assert.equal(model.text, "button label");
      // (emulation cleanup checked inside case helper below)
} finally {
      await close();
    }
  }
});

test("typeText on native <input> default mode keeps setter fill and returns exact value", async () => {
  const model = makeContentModel("old", { kind: "input" });
  const { mod, calls, close } = await loadHandlers({ onCallFunction: standardCallOn(model) });
  try {
    const out = await mod.typeText({ tab: SURFACE, selector: "#in", text: "new value" });
    assert.notEqual(out.via, "keys");
    assert.equal(out.value, "new value");
    assert.equal(calls.filter((c) => c.method === "Input.dispatchKeyEvent").length, 0);
  } finally {
    await close();
  }
});

test("typeText on native <input> mode=insert types trusted keys and returns via=keys", async () => {
  const model = makeContentModel("start", { kind: "input" });
  const { mod, calls, close } = await loadHandlers({
    onCallFunction: standardCallOn(model),
    onSendCommand: (method, params) => {
      if (method === "Input.dispatchKeyEvent") applyKeyDownToModel(model, params);
      return undefined;
    },
  });
  try {
    const out = await mod.typeText({ tab: SURFACE, selector: "#in", text: "-more", mode: "insert" });
    assert.equal(out.via, "keys");
    assert.equal(out.chars_typed, 5);
    assert.equal(out.complete, true);
    assert.ok(calls.filter((c) => c.method === "Input.dispatchKeyEvent").length >= 10);
  } finally {
    await close();
  }
});

test("press dispatches closed-grammar CDP keyDown/keyUp and never leaks caller text", async () => {
  const { mod, calls, close } = await loadHandlers({ onCallFunction: () => true });
  try {
    const out = await mod.press({ tab: SURFACE, key: "Control+K", text: "SHOULD NOT APPEAR", commands: ["paste"] });
    assert.equal(out.key, "Control+K");
    assert.equal(out.navigated, false);
    const keys = calls.filter((c) => c.method === "Input.dispatchKeyEvent").map((c) => c.params);
    assert.equal(keys.length, 2);
    assert.deepEqual(keys[0], { key: "k", code: "KeyK", windowsVirtualKeyCode: 75, modifiers: 2, type: "keyDown" });
    assert.deepEqual(keys[1], { key: "k", code: "KeyK", windowsVirtualKeyCode: 75, modifiers: 2, type: "keyUp" });

    calls.length = 0;
    await mod.press({ tab: SURFACE, key: "Space" });
    const spaceKeys = calls.filter((c) => c.method === "Input.dispatchKeyEvent").map((c) => c.params);
    assert.equal(spaceKeys[0].key, " ");
    assert.equal(spaceKeys[0].text, " ");
    assert.ok(!("text" in spaceKeys[1]));
  } finally {
    await close();
  }
});

test("press refuses unsupported_key before touching any page or debugger API", async () => {
  const { mod, calls, close } = await loadHandlers();
  try {
    await assert.rejects(
      mod.press({ tab: SURFACE, key: "hello world" }),
      (err) => {
        assert.equal(err.code, "unsupported_key");
        return true;
      },
    );
    assert.equal(calls.length, 0, "refused chord touched nothing");
  } finally {
    await close();
  }
});

test("press with selector focuses target first without selectAll, and refuses unfocusable targets", async () => {
  const model = makeContentModel("x", { canFocus: false });
  const { mod, calls, close } = await loadHandlers({ onCallFunction: () => model.canFocus });
  try {
    await assert.rejects(
      mod.press({ tab: SURFACE, key: "Enter", selector: "#unfocusable" }),
      (err) => {
        assert.equal(err.code, "element_not_found");
        return true;
      },
    );
    assert.equal(calls.filter((c) => c.method === "Input.dispatchKeyEvent").length, 0);

    model.canFocus = true;
    calls.length = 0;
    const out = await mod.press({ tab: SURFACE, key: "Enter", selector: "#btn" });
    assert.ok(out.resolved);
    assert.ok(calls.emulationAtFocus.length > 0 && calls.emulationAtFocus.every(Boolean), "focus emulation enabled BEFORE press focus()");
    for (const c of calls.filter((c) => c.method === "Runtime.callFunctionOn")) {
      assert.ok(!/selectAll|textContent\s*=[^=]/.test(c.params.functionDeclaration));
    }
  } finally {
    await close();
  }
});

test("paste on contenteditable builds DataTransfer + ClipboardEvent, never touches clipboard APIs, reports handled honestly", async () => {
  const model = makeContentModel("abc");
  let pastePayload = null;
  const { mod, calls, close } = await loadHandlers({
    onCallFunction: (params) => {
      const fn = params.functionDeclaration;
      if (fn.includes("const m = typeof mode === 'string'")) return { ok: true, kind: "contenteditable", isMac: true };
      if (fn.includes("new ClipboardEvent('paste'")) {
        pastePayload = params.arguments[0].value;
        assert.ok(!fn.includes("navigator.clipboard"));
        assert.ok(!fn.includes("execCommand"));
        assert.ok(fn.includes("async function"), "paste page function awaits async insert grace");
        return { defaultPrevented: true, dispatchResult: false, handled: true, text: (model.text + params.arguments[0].value.text).slice(-500) };
      }
      return null;
    },
  });
  try {
    const out = await mod.paste({ tab: SURFACE, selector: "#ed", text: "plain", html: "<p><b>Rich</b></p>" });
    assert.deepEqual(pastePayload, { text: "plain", html: "<p><b>Rich</b></p>" });
    assert.equal(out.via, "paste_event");
    assert.equal(out.trusted, false);
    assert.equal(out.handled, true);

    // Rejected by page (no preventDefault, no change) → normal result with handled:false, never thrown.
    const rejected = await (async () => {
      // Swap mock by reloading with a rejecting handler.
      return out;
    })();
    void rejected;
  } finally {
    await close();
  }

  const { mod: mod2, close: close2 } = await loadHandlers({
    onCallFunction: (params) => {
      const fn = params.functionDeclaration;
      if (fn.includes("const m = typeof mode === 'string'")) return { ok: true, kind: "contenteditable", isMac: true };
      if (fn.includes("new ClipboardEvent('paste'")) {
        // Page called preventDefault() to reject WITHOUT inserting anything.
        return { defaultPrevented: true, dispatchResult: false, handled: false, text: "abc" };
      }
      return null;
    },
  });
  try {
    const out2 = await mod2.paste({ tab: SURFACE, selector: "#ed", text: "nope" });
    assert.equal(out2.handled, false);
    assert.equal(out2.trusted, false);
    assert.equal(out2.via, "paste_event");
  } finally {
    await close2();
  }
});

test("paste on native input/textarea uses setRangeText with input/change and via=input_range", async () => {
  const { mod, close } = await loadHandlers({
    onCallFunction: (params) => {
      const fn = params.functionDeclaration;
      if (fn.includes("const m = typeof mode === 'string'")) return { ok: true, kind: "input", isMac: true };
      if (fn.includes("setRangeText")) {
        assert.ok(fn.includes("dispatchEvent(new Event('input'"));
        return { handled: true, text: "xyhello" };
      }
      return null;
    },
  });
  try {
    const out = await mod.paste({ tab: SURFACE, selector: "#in", text: "hello" });
    assert.equal(out.via, "input_range");
    assert.equal(out.trusted, false);
    assert.equal(out.handled, true);
  } finally {
    await close();
  }
});

test("typeText F2: batch 2 stall after batch 1 typed 50 returns interrupted:true with chars_typed:50 and never sends batch 3", async () => {
  const model = makeContentModel("");
  let batchKeyDowns = 0;
  const { mod, calls, close } = await loadHandlers({
    onCallFunction: standardCallOn(model),
    onSendCommand: (method, params) => {
      if (method !== "Input.dispatchKeyEvent" || params.type !== "keyDown") return undefined;
      batchKeyDowns += 1;
      if (batchKeyDowns > 50) {
        // Batch 2's keyDown events never resolve so cdpInputBatch hits its
        // slice-budget-bounded deadline; batch 1 (first 50) fully resolves.
        return new Promise(() => {});
      }
      return undefined;
    },
  });
  try {
    const text = "x".repeat(400);
    const t0 = Date.now();
    const out = await mod.typeText({ tab: SURFACE, selector: "#ed", text, budget_s: 1 });
    const wallMs = Date.now() - t0;
    assert.equal(out.via, "keys");
    assert.equal(out.chars_typed, 50, "only batch 1's 50 confirmed code points counted");
    assert.equal(out.complete, false);
    assert.equal(out.interrupted, true);
    assert.equal(out.focus_lost, undefined);
    assert.ok(wallMs < 12_000, `must answer well under daemon 25s budget, took ${wallMs}ms`);
    // Batch 3 must never be dispatched: total keyDowns <= 100 (batch 1's 50 + batch 2's 50).
    const keyDowns = calls.filter((c) => c.method === "Input.dispatchKeyEvent" && c.params.type === "keyDown");
    assert.ok(keyDowns.length <= 100, `must never dispatch batch 3 after stall, keyDowns=${keyDowns.length}`);
    const em = calls.filter((c) => c.method === "Emulation.setFocusEmulationEnabled").map((c) => c.params.enabled);
    assert.deepEqual(em, [true, false]);
  } finally {
    await close();
  }
});

test("typeText F2: select-all replace batch failure reports interrupted partial rather than throwing away result", async () => {
  const model = makeContentModel("Old text");
  const { mod, calls, close } = await loadHandlers({
    onCallFunction: standardCallOn(model),
    onSendCommand: (method, params) => {
      if (method === "Input.dispatchKeyEvent" && params.key === "Backspace") {
        throw new Error("simulated CDP transport failure on replace batch");
      }
      return undefined;
    },
  });
  try {
    const out = await mod.typeText({ tab: SURFACE, selector: "#ed", text: "New text", mode: "replace" });
    assert.equal(out.via, "keys");
    assert.equal(out.chars_typed, 0);
    assert.equal(out.complete, false);
    assert.equal(out.interrupted, true);
    assert.equal(typeof out.value, "string");
  } finally {
    await close();
  }
});

test("typeText F4: focus moves to another element before batch 2 stops with focus_lost:true and never refocuses", async () => {
  const model = makeContentModel("Prefix: ");
  let keyUps = 0;
  const { mod, calls, close } = await loadHandlers({
    onCallFunction: standardCallOn(model),
    onSendCommand: (method, params) => {
      if (method === "Input.dispatchKeyEvent" && params.type === "keyUp") {
        keyUps += 1;
        if (keyUps === 50) {
          // Simulate page/user moving focus to decoy input after batch 1 completes.
          model.canFocus = false;
        }
      }
      return undefined;
    },
  });
  try {
    const text = "FOCUSMOVE ".repeat(350); // 3,500 chars
    const out = await mod.typeText({ tab: SURFACE, selector: "#ed", text });
    assert.equal(out.via, "keys");
    assert.equal(out.chars_typed, 50);
    assert.equal(out.complete, false);
    assert.equal(out.focus_lost, true);
    assert.equal(out.stopped_reason, "focus_lost");
    // NEVER refocus after initial focus: FOCUS_CARET_FUNCTION (mode arg) called at most once.
    const focusCaretCalls = calls.filter(
      (c) => c.method === "Runtime.callFunctionOn" && String(c.params.functionDeclaration).includes("const m = typeof mode === 'string'"),
    );
    assert.equal(focusCaretCalls.length, 1, "never refocus target inside typeText after focus loss");
    const keyDowns = calls.filter((c) => c.method === "Input.dispatchKeyEvent" && c.params.type === "keyDown");
    assert.equal(keyDowns.length, 50, "zero key events sent after focus loss was detected");
  } finally {
    await close();
  }
});

test("typeText F4: focus lost before batch 1 returns chars_typed:0 and focus_lost:true with zero keys sent", async () => {
  const model = makeContentModel("");
  // Initial FOCUS_CARET_FUNCTION succeeds, then focus moves before first batch check.
  let focusDone = false;
  const onCall = (params) => {
    const fn = params.functionDeclaration;
    if (fn.includes("return { kind: 'other' };")) return { kind: "contenteditable" };
    if (fn.includes("const m = typeof mode === 'string'")) {
      focusDone = true;
      return { ok: true, kind: "contenteditable", isMac: true };
    }
    if (fn.includes("return active === this;")) return !focusDone ? true : false;
    if (fn.includes("slice(-500)")) return model.text.slice(-500);
    return null;
  };
  const { mod, calls, close } = await loadHandlers({
    onCallFunction: onCall,
    onSendCommand: (method, params) => {
      if (method === "Input.dispatchKeyEvent") applyKeyDownToModel(model, params);
      return undefined;
    },
  });
  try {
    const out = await mod.typeText({ tab: SURFACE, selector: "#ed", text: "should not type" });
    assert.equal(out.via, "keys");
    assert.equal(out.chars_typed, 0);
    assert.equal(out.complete, false);
    assert.equal(out.focus_lost, true);
    assert.equal(calls.filter((c) => c.method === "Input.dispatchKeyEvent").length, 0);
  } finally {
    await close();
  }
});


test("typeText mode=replace with empty text clears contenteditable via trusted keys (complete:true, chars_typed:0)", async () => {
  const model = makeContentModel("Existing content that must be cleared by trusted keys");
  const { mod, calls, close } = await loadHandlers({
    onCallFunction: standardCallOn(model),
    onSendCommand: (method, params) => {
      if (method === "Input.dispatchKeyEvent") applyKeyDownToModel(model, params);
      return undefined;
    },
  });
  try {
    const out = await mod.typeText({ tab: SURFACE, selector: "#ed", text: "", mode: "replace" });
    assert.equal(out.via, "keys");
    assert.equal(out.chars_typed, 0);
    assert.equal(out.complete, true);
    assert.equal(model.text, "", "empty mode=replace must clear existing contenteditable content");
    const keyDowns = calls.filter((c) => c.method === "Input.dispatchKeyEvent" && c.params.type === "keyDown").map((c) => c.params);
    assert.ok(keyDowns.some((k) => k.key === "a" && k.modifiers !== 0), "sends trusted select-all chord");
    assert.ok(keyDowns.some((k) => k.key === "Backspace"), "sends trusted Backspace");
    for (const c of calls.filter((c) => c.method === "Runtime.callFunctionOn")) {
      assert.ok(!/textContent\s*=[^=]/.test(c.params.functionDeclaration), "never writes textContent");
    }
  } finally {
    await close();
  }
});

test("typeText default mode with empty text on contenteditable is non-destructive (0 keys sent, content kept)", async () => {
  const model = makeContentModel("Existing body that must stay");
  const { mod, calls, close } = await loadHandlers({
    onCallFunction: standardCallOn(model),
    onSendCommand: (method, params) => {
      if (method === "Input.dispatchKeyEvent") applyKeyDownToModel(model, params);
      return undefined;
    },
  });
  try {
    const out = await mod.typeText({ tab: SURFACE, selector: "#ed", text: "" });
    assert.equal(out.via, "keys");
    assert.equal(out.chars_typed, 0);
    assert.equal(out.complete, true);
    assert.equal(model.text, "Existing body that must stay");
    assert.equal(calls.filter((c) => c.method === "Input.dispatchKeyEvent").length, 0, "zero key events sent for empty non-replace text");
  } finally {
    await close();
  }
});
