/* Pure driver tests for rich-text keyboard batches and the press chord grammar. */

import assert from "node:assert/strict";
import test from "node:test";
import { build } from "esbuild";
import { pathToFileURL } from "node:url";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

async function loadDriver() {
  const dir = await mkdtemp(join(tmpdir(), "lop-rich-keys-"));
  const outfile = join(dir, "driver.mjs");
  await build({
    stdin: {
      contents:
        "export * from './src/driver/rich-text-keys';\nexport * as pressChord from './src/driver/press-chord';\n",
      resolveDir: process.cwd(),
    },
    bundle: true,
    platform: "node",
    format: "esm",
    outfile,
  });
  const mod = await import(pathToFileURL(outfile).href);
  return { mod, close: () => rm(dir, { recursive: true, force: true }) };
}

test("rich-text-keys budget constants and host-free focus helpers exist", async () => {
  const { mod, close } = await loadDriver();
  try {
    assert.equal(mod.KEY_BATCH_CODEPOINTS, 50);
    assert.equal(mod.DEFAULT_TYPE_BUDGET_S, 20);
    assert.equal(mod.MAX_TYPE_BUDGET_S, 22);
    assert.ok(mod.CONTENTEDITABLE_SELECTOR.includes('[contenteditable="false"]'));
    assert.ok(mod.CONTENTEDITABLE_SELECTOR.includes(":not(button)"));
    assert.ok(mod.CONTENTEDITABLE_SELECTOR.includes(":not(a)"));
    assert.ok(mod.CONTENTEDITABLE_CHECK_SOURCE.includes("el.matches("));
  } finally {
    await close();
  }
});

test("normalizeTypeText folds CRLF and CR to LF only", async () => {
  const { mod, close } = await loadDriver();
  try {
    assert.equal(mod.normalizeTypeText("a\r\nb\rc\nd"), "a\nb\nc\nd");
    assert.equal(mod.normalizeTypeText("plain"), "plain");
    assert.equal(mod.normalizeTypeText(""), "");
  } finally {
    await close();
  }
});

test("buildKeyBatches iterates code points and never splits a pair or code point across batches", async () => {
  const { mod, close } = await loadDriver();
  try {
    const text = "A🙂👩‍💻🇺🇸e\u0301\r\né’—€ !@?\"'"; // mix of ASCII, ZWJ, flag, combining mark, newline
    const batches = mod.buildKeyBatches(text, 4);
    const joined = batches.map((b) => b.text).join("");
    assert.equal(joined, mod.normalizeTypeText(text));
    const totalCp = batches.reduce((acc, b) => acc + b.codePoints, 0);
    assert.equal(totalCp, [...mod.normalizeTypeText(text)].length);
    assert.equal(mod.countCodePoints(mod.normalizeTypeText(text)), totalCp);

    for (const b of batches) {
      assert.ok(b.codePoints <= 4);
      assert.equal(b.codePoints, [...b.text].length);
      assert.equal(b.events.length, b.codePoints * 2);
      for (let i = 0; i < b.events.length; i += 2) {
        const down = b.events[i];
        const up = b.events[i + 1];
        assert.equal(down.type, "keyDown");
        assert.equal(up.type, "keyUp");
        assert.equal(down.key, up.key);
        assert.ok(!("text" in up), "keyUp must never carry text");
        assert.ok(!("unmodifiedText" in up), "keyUp must not carry unmodifiedText");
      }
    }
    assert.deepEqual(mod.buildKeyBatches("", 50), []);
  } finally {
    await close();
  }
});

test("keyDown recipe: uppercase Shift modifiers, ASCII code/vk, Enter text CR, symbols no code", async () => {
  const { mod, close } = await loadDriver();
  try {
    const [batch] = mod.buildKeyBatches("Abz19 \né🙂", 50);
    const events = batch.events;
    // "A"
    assert.deepEqual(events[0], {
      type: "keyDown",
      key: "A",
      text: "A",
      unmodifiedText: "a",
      code: "KeyA",
      windowsVirtualKeyCode: 65,
      modifiers: 8,
    });
    assert.equal(events[1].modifiers, 8);
    assert.equal(events[1].type, "keyUp");
    // "b"
    assert.equal(events[2].key, "b");
    assert.equal(events[2].code, "KeyB");
    assert.equal(events[2].windowsVirtualKeyCode, 66);
    assert.equal(events[2].modifiers, 0);
    assert.equal(events[2].unmodifiedText, "b");
    // "z", "1", "9", " "
    const byText = (t) => events.filter((e) => e.type === "keyDown" && e.text === t);
    assert.equal(byText("1")[0].code, "Digit1");
    assert.equal(byText("1")[0].windowsVirtualKeyCode, 49);
    assert.equal(byText("9")[0].code, "Digit9");
    assert.equal(byText(" ")[0].code, "Space");
    assert.equal(byText(" ")[0].windowsVirtualKeyCode, 32);
    // newline → Enter
    const enterDown = events.find((e) => e.key === "Enter" && e.type === "keyDown");
    const enterUp = events.find((e) => e.key === "Enter" && e.type === "keyUp");
    assert.equal(enterDown.code, "Enter");
    assert.equal(enterDown.windowsVirtualKeyCode, 13);
    assert.equal(enterDown.nativeVirtualKeyCode, 13);
    assert.equal(enterDown.text, "\r");
    assert.equal(enterDown.unmodifiedText, "\r");
    assert.equal(enterDown.modifiers, 0);
    assert.ok(!("text" in enterUp));
    // Non-ASCII punctuation and emoji: text governs, no code/vk, single pair for 🙂
    for (const ch of ["é", "🙂"]) {
      const downs = events.filter((e) => e.type === "keyDown" && e.key === ch);
      assert.equal(downs.length, 1, `expected exactly one keyDown for ${ch}`);
      assert.equal(downs[0].text, ch);
      assert.equal(downs[0].unmodifiedText, ch);
      assert.equal(downs[0].modifiers, 0);
      assert.ok(!("code" in downs[0]), `${ch} must not carry code`);
      assert.ok(!("windowsVirtualKeyCode" in downs[0]));
    }
  } finally {
    await close();
  }
});

test("lone surrogate never reaches CDP event strings yet still consumes one code point", async () => {
  const { mod, close } = await loadDriver();
  try {
    const [b] = mod.buildKeyBatches("a\uD800b", 50);
    assert.equal(b.codePoints, 3);
    assert.equal(b.events.length, 6);
    const hasLone = (s) => /[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/.test(s);
    for (const ev of b.events) {
      for (const v of Object.values(ev)) {
        if (typeof v === "string") assert.ok(!hasLone(v), `lone surrogate leaked into event ${JSON.stringify(ev)}`);
      }
    }
  } finally {
    await close();
  }
});

test("press-chord grammar matches desktop tables, canonical forms and refusals", async () => {
  const { mod, close } = await loadDriver();
  try {
    const { parsePressChord, describeRefusedKey } = mod.pressChord;
    const ck = parsePressChord("Control+K");
    assert.equal(ck.canonical, "Control+K");
    assert.equal(ck.key, "k");
    assert.equal(ck.code, "KeyK");
    assert.equal(ck.windowsVirtualKeyCode, 75);
    assert.equal(ck.modifiers, 2);
    assert.ok(!("text" in ck), "Control+K must not carry text");

    const tab = parsePressChord("Shift+Tab");
    assert.equal(tab.key, "Tab");
    assert.equal(tab.modifiers, 8);
    assert.ok(!("text" in tab));

    const enter = parsePressChord("Enter");
    assert.equal(enter.text, "\r");
    assert.equal(enter.windowsVirtualKeyCode, 13);

    const space = parsePressChord("Space");
    assert.equal(space.key, " ");
    assert.equal(space.code, "Space");
    assert.equal(space.text, " ");

    const plainE = parsePressChord("e");
    assert.equal(plainE.text, "e");
    assert.equal(plainE.unmodifiedText, "e");

    const metaV = parsePressChord("Cmd+V");
    assert.equal(metaV.canonical, "Meta+V");
    assert.equal(metaV.key, "v");
    assert.equal(metaV.modifiers, 4);
    assert.ok(!("text" in metaV));

    assert.equal(parsePressChord("+").text, "+");
    assert.equal(parsePressChord("Control++").key, "+");
    for (const bad of ["hello", "tab", "Control+K+L", "", "é", "😀", "Tab Tab", "+", null, 42]) {
      if (bad === "+") continue;
      assert.equal(parsePressChord(bad), null, `expected refusal for ${String(bad)}`);
    }
    assert.equal(parsePressChord("Ctrl"), null);
    assert.equal(describeRefusedKey("x".repeat(60)), `${"x".repeat(24)}...`);
  } finally {
    await close();
  }
});
