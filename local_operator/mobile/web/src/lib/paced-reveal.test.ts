import { describe, expect, it } from "vitest";
import { MARKUP_HOLD_MS, MAX_LAG_MS, PacedReveal, FRAME_MS, TABLE_HOLD_MS, unitEnd } from "./paced-reveal";

/** Drive a reveal the way the hook does: ticks every FRAME_MS until idle. */
function drain(reveal: PacedReveal, from: number, limitMs = 5000): { at: number; shown: string }[] {
	const steps: { at: number; shown: string }[] = [];
	for (let now = from + FRAME_MS; now <= from + limitMs && !reveal.idle(); now += FRAME_MS) {
		if (reveal.tick(now)) steps.push({ at: now, shown: reveal.shown() });
	}
	return steps;
}

describe("unitEnd", () => {
	it("ends a word only once the whitespace after it has arrived", () => {
		expect(unitEnd("hello", 0)).toBe(-1);
		expect(unitEnd("hello ", 0)).toBe(6);
		expect(unitEnd("hello  world", 0)).toBe(7);
		expect(unitEnd("hello world", 6)).toBe(-1);
	});

	it("merges markup-only units with the word they open", () => {
		// "## " alone renders an empty heading; it travels with its first word.
		expect(unitEnd("## Title more", 0)).toBe(9);
		expect(unitEnd("## ", 0)).toBe(-1);
		expect(unitEnd("## Ti", 0)).toBe(-1);
		expect(unitEnd("- item x", 0)).toBe(7);
		// A lone `|` or `---` cell is markup too (a table row is its own unit, below).
		expect(unitEnd("| ", 0)).toBe(-1);
	});

	it("treats each ideograph as its own unit", () => {
		expect(unitEnd("你好世界", 0)).toBe(1);
		expect(unitEnd("你好世界", 1)).toBe(2);
	});

	it("never ends a unit before a combining mark or joiner", () => {
		// "e" + U+0301 arriving as separate deltas must not split the grapheme.
		expect(unitEnd("e\u0301 x", 0)).toBe(3);
		expect(unitEnd("你\u0301", 0)).toBe(-1);
	});
});

describe("table rows (design D2)", () => {
	const header = "| name | qty |\n";
	const delimiter = "| --- | --- |\n";
	const table = `${header}${delimiter}| apples | 3 |\n| pears | 5 |\n\nAfter the table `;

	it("releases a header only together with its delimiter row and first body row", () => {
		const first = "| apples | 3 |\n";
		expect(unitEnd(table, 0)).toBe(header.length + delimiter.length + first.length);
		// Header alone, a delimiter fragment, or no body row yet: wait (no empty-bodied box).
		expect(unitEnd("| name | qty |", 0)).toBe(-1);
		expect(unitEnd(header, 0)).toBe(-1);
		expect(unitEnd(`${header}| --`, 0)).toBe(-1);
		expect(unitEnd(`${header}${delimiter}`, 0)).toBe(-1);
		expect(unitEnd(`${header}${delimiter}| apples | 3`, 0)).toBe(-1);
		// A first row that arrived closed but without its newline is a table row already.
		expect(unitEnd(`${header}${delimiter}| apples | 3 |`, 0)).toBe(`${header}${delimiter}| apples | 3 |`.length);
		// A table with no body at all is released once something else follows it.
		expect(unitEnd(`${header}${delimiter}\nAfter `, 0)).toBe(header.length + delimiter.length);
	});

	it("releases each body row whole, once it is closed by its pipe", () => {
		const at = header.length + delimiter.length + "| apples | 3 |\n".length;
		expect(unitEnd(table, at)).toBe(at + "| pears | 5 |\n".length);
		// Half a row (no closing pipe yet) is held, never released as raw pipes.
		expect(unitEnd(`${header}${delimiter}| apples | 3 |\n| pears`, at)).toBe(-1);
		expect(unitEnd(`${header}${delimiter}| apples | 3 |\n| pears | 5 |`, at)).toBe(at + "| pears | 5 |".length);
	});

	it("holds a body row closed after its first cell until it is whole (cells or newline)", () => {
		const body = `${header}${delimiter}| apples | 3 |\n`;
		// `| pears |` is closed by a pipe but has 1 of the header's 2 cells: still growing.
		expect(unitEnd(`${body}| pears |`, body.length)).toBe(-1);
		expect(unitEnd(`${body}| pears | 5 |`, body.length)).toBe(`${body}| pears | 5 |`.length);
		expect(unitEnd(`${body}| pears |\n`, body.length)).toBe(`${body}| pears |\n`.length);
		// A final row has no later cell: the end of the text ends the row.
		expect(unitEnd(`${body}| pears |`, body.length, true)).toBe(`${body}| pears |`.length);
	});

	it("leaves a pipe line that is not a table to the word rules", () => {
		expect(unitEnd("| just a quote\nnext ", 0)).toBe(0 + "| just ".length);
		expect(unitEnd(`${header}not a delimiter\n`, 0)).toBe(header.length);
	});

	it("never shows a literal pipe paragraph while a table streams in (drain)", () => {
		const reveal = new PacedReveal("Intro words here.\n\n", 0, true);
		reveal.push(`Intro words here.\n\n${table}`, 10);
		let sawTable = false;
		for (const { shown } of drain(reveal, 10)) {
			const rows = shown.slice("Intro words here.\n\n".length).split("\n").filter((line) => line.startsWith("|"));
			sawTable ||= rows.length > 0;
			// Every pipe line on screen is a CLOSED row: no dim `| apples | 3` fragment.
			for (const row of rows) expect(row.trimEnd().endsWith("|")).toBe(true);
			// And a header never shows without its delimiter AND a body row (no empty-bodied box).
			if (rows.length > 0) expect(rows.length).toBeGreaterThanOrEqual(3);
		}
		expect(sawTable).toBe(true);
		expect(reveal.shown()).toBe(`Intro words here.\n\n${table}`);
	});
});

describe("PacedReveal", () => {
	it("measures the first tick after an idle spell from the push, not from the last tick (m1)", () => {
		const words = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon ";
		const reveal = new PacedReveal("start ", 0, true);
		// Ten idle seconds, then a burst lands: the first tick one FRAME_MS later must
		// release one frame's share, not a share sized by the ten idle seconds.
		reveal.push(`start ${words}`, 10_000);
		reveal.tick(10_000 + FRAME_MS);
		const released = reveal.shown().length - "start ".length;
		// The control: the same burst after exactly the rate-sample cap of quiet (100 ms).
		const fresh = new PacedReveal("start ", 0, true);
		fresh.push(`start ${words}`, 100);
		fresh.tick(100 + FRAME_MS);
		expect(released).toBe(fresh.shown().length - "start ".length);
		// And it is a share of the burst (rate term plus a tau share of the backlog),
		// not the whole of it, and never sized by the idle spell.
		expect(released).toBeGreaterThan(0);
		expect(released).toBeLessThan(words.length / 2);
	});

	it("shows the first word immediately, and all of a partial first word", () => {
		const first = new PacedReveal("Hello world and more", 0, true);
		expect(first.shown()).toBe("Hello ");
		expect(new PacedReveal("Hel", 0, true).shown()).toBe("Hel");
	});

	it("shows a first word that includes the heading markup it opens", () => {
		expect(new PacedReveal("## Heading\n\nBody text ", 0, true).shown()).toBe("## Heading\n\n");
		// Markup with no word yet: show what arrived rather than nothing.
		expect(new PacedReveal("## ", 0, true).shown()).toBe("## ");
	});

	it("does not hold back a row that was already on screen", () => {
		const seed = new PacedReveal("already shown text", 0, false);
		expect(seed.shown()).toBe("already shown text");
		seed.push("already shown text and a burst of new words", 10);
		expect(seed.shown()).toBe("already shown text");
	});

	it("spreads a burst over several frames, in order, ending on exactly the received text", () => {
		const words = Array.from({ length: 60 }, (_, i) => `word${i}`).join(" ");
		const reveal = new PacedReveal("Intro ", 0, true);
		reveal.push(`Intro ${words} `, 0);
		const steps = drain(reveal, 0);
		expect(steps.length).toBeGreaterThan(3);
		// Every step is a strict prefix of the next: nothing reordered or dropped.
		steps.forEach(({ shown }, i) => {
			if (i > 0) expect(shown.startsWith(steps[i - 1].shown)).toBe(true);
		});
		expect(reveal.shown()).toBe(`Intro ${words} `);
		// ... and the whole lump is on screen inside the lag bound (plus a frame).
		expect(steps.at(-1)!.at).toBeLessThanOrEqual(MAX_LAG_MS + FRAME_MS);
	});

	it("releases the head of a delta on the very next frame, partial word and all", () => {
		const reveal = new PacedReveal("Hi ", 0, true);
		reveal.tick(100); // quiet
		reveal.push("Hi partia", 200);
		expect(reveal.tick(200 + FRAME_MS)).toBe(true);
		expect(reveal.shown().length).toBeGreaterThan("Hi ".length);
		expect("Hi partia".startsWith(reveal.shown())).toBe(true);
	});

	it("accelerates when it falls behind: a lump drains faster than its own arrival rate", () => {
		const reveal = new PacedReveal("", 0, true);
		let text = "";
		const shownAt: number[] = [];
		// A steady 20 chars per 100 ms, then one 200-char lump.
		for (let t = 0; t <= 400; t += 100) { text += "a".repeat(20); reveal.push(text, t); }
		text += "b".repeat(200);
		reveal.push(text, 500);
		for (let now = 500 + FRAME_MS; !reveal.idle() && now < 1000; now += FRAME_MS) {
			if (reveal.tick(now)) shownAt.push(now);
		}
		expect(reveal.idle()).toBe(true);
		// Arrival rate was 0.2 chars/ms; draining 200 chars at that rate would take
		// 1000 ms. The backlog term plus the lag bound must finish inside MAX_LAG_MS.
		expect(shownAt.at(-1)! - 500).toBeLessThanOrEqual(MAX_LAG_MS + FRAME_MS);
	});

	it("keeps display lag within the bound at 5k chars/s and tracks a 100 chars/s stream within ~2 frames", () => {
		for (const [cps, bound] of [[5000, MAX_LAG_MS + FRAME_MS], [100, 2 * FRAME_MS + 1]] as const) {
			const reveal = new PacedReveal("", 0, true);
			const arrivedAt: number[] = []; // arrival time of char i
			let text = "";
			let worst = 0;
			for (let now = 0, owed = 0; now <= 1000; now += FRAME_MS) {
				owed += (cps * FRAME_MS) / 1000;
				const add = Math.floor(owed);
				owed -= add;
				for (let i = 0; i < add; i++) { text += i % 7 === 6 ? " " : "x"; arrivedAt.push(now); }
				if (add > 0) reveal.push(text, now);
				reveal.tick(now);
				const unshown = reveal.shown().length;
				if (unshown < text.length) worst = Math.max(worst, now - arrivedAt[unshown]);
			}
			expect(worst).toBeLessThanOrEqual(bound);
		}
	});

	it("holds a markup-only prefix until its word arrives (bounded by the lag bound)", () => {
		const reveal = new PacedReveal("Intro ", 0, true);
		reveal.push("Intro ## ", 10);
		// A bare `##` would paint an empty heading.
		for (let now = 10 + FRAME_MS; now < 10 + MAX_LAG_MS - 1; now += FRAME_MS) reveal.tick(now);
		expect(reveal.shown()).toBe("Intro ");
		reveal.push("Intro ## Title more", 40);
		for (let now = 40 + FRAME_MS; !reveal.idle() && now < 300; now += FRAME_MS) reveal.tick(now);
		expect(reveal.shown()).toBe("Intro ## Title more");
	});

	it("holds an open inline-markup word only for MARKUP_HOLD_MS, then shows it as plain text", () => {
		const reveal = new PacedReveal("Hi ", 0, true);
		reveal.push("Hi **bo", 100);
		// Inside the hold nothing of the half-open bold word is shown ...
		expect(reveal.tick(100 + FRAME_MS)).toBe(false);
		expect(reveal.shown()).toBe("Hi ");
		// ... a closing mark inside it releases the whole word ...
		reveal.push("Hi **bold** ok", 110);
		for (let now = 110 + FRAME_MS; !reveal.idle() && now < 300; now += FRAME_MS) reveal.tick(now);
		expect(reveal.shown()).toBe("Hi **bold** ok");
		// ... and one that never closes (a long link) is not allowed to stall the line.
		const link = new PacedReveal("See ", 0, true);
		link.push("See [message](https://exa", 200);
		let shownAt = -1;
		for (let now = 200 + FRAME_MS; now < 200 + MAX_LAG_MS && shownAt < 0; now += FRAME_MS) {
			if (link.tick(now)) shownAt = now - 200;
		}
		expect(shownAt).toBeGreaterThanOrEqual(MARKUP_HOLD_MS);
		expect(shownAt).toBeLessThan(MARKUP_HOLD_MS + 2 * FRAME_MS + 1);
	});

	it("bounds every hold: text nobody completes is shown by the lag bound", () => {
		const reveal = new PacedReveal("Hi ", 0, true);
		reveal.push("Hi **partia", 100);
		expect(reveal.tick(100 + FRAME_MS)).toBe(false); // open markup word: held
		for (let now = 100 + 2 * FRAME_MS; !reveal.idle() && now < 100 + MAX_LAG_MS + FRAME_MS; now += FRAME_MS) reveal.tick(now);
		expect(reveal.shown()).toBe("Hi **partia");
	});

	it("gives a table row its own, longer bound: whole rows at a realistic model speed", () => {
		// 311 chars/s: a 35-char row takes ~115 ms to arrive, longer than MAX_LAG_MS.
		const head = "Intro words.\n\n";
		const rows = ["| Metric | Value | Note |\n", "| --- | --- | --- |\n", "| alpha | 12 ms | `gate` |\n", "| beta | 90 ms | `node` |\n", "| gamma | 7 ms | `span` |\n"];
		const reveal = new PacedReveal(head, 0, true);
		let text = head;
		const seen: string[] = [];
		let now = 0;
		for (const row of rows) {
			for (const ch of row) {
				text += ch;
				const arrival = now + 1000 / 311;
				reveal.push(text, arrival);
				for (; now + FRAME_MS / 2 <= arrival; now += FRAME_MS / 2) reveal.tick(now + FRAME_MS / 2);
				now = arrival;
				seen.push(reveal.shown());
			}
		}
		// No frame ever shows a half row (raw pipes): every pipe line on screen is complete.
		for (const shown of seen) {
			const lines = shown.slice(head.length).split("\n");
			for (const line of lines.slice(0, -1)) expect(line.trimEnd().endsWith("|")).toBe(true);
			const partial = lines.at(-1) ?? "";
			expect(partial === "" || !partial.startsWith("|")).toBe(true);
		}
		expect(TABLE_HOLD_MS).toBeGreaterThan(MAX_LAG_MS);
	});

	it("never cuts a surrogate pair or a joiner sequence", () => {
		const text = "Hi \u{1F469}\u200d\u{1F4BB} ok";
		const reveal = new PacedReveal("Hi ", 0, true);
		reveal.push(text, 0);
		for (let now = FRAME_MS; !reveal.idle() && now < 500; now += FRAME_MS) {
			reveal.tick(now);
			expect(reveal.shown()).not.toMatch(/[\ud800-\udbff]$/);
			expect(reveal.shown()).not.toMatch(/\u200d$/);
		}
		expect(reveal.shown()).toBe(text);
	});

	it("does not hold the last word of a final row for the lag bound", () => {
		const reveal = new PacedReveal("Done ", 0, true);
		reveal.finish();
		reveal.push("Done **now", 5);
		// No markup hold for a final row: only the per-frame rate paces it, so it is
		// complete well inside the lag bound (a held word would wait for MAX_LAG_MS).
		let now = 5;
		while (!reveal.idle() && now < 5 + MAX_LAG_MS) reveal.tick((now += FRAME_MS));
		expect(reveal.shown()).toBe("Done **now");
		expect(now - 5).toBeLessThan(MAX_LAG_MS);
		expect(unitEnd("last", 0, true)).toBe(4);
		expect(unitEnd("last", 0)).toBe(-1);
	});

	it("shows a rewrite at once instead of replaying it", () => {
		const reveal = new PacedReveal("The first draft ", 0, false);
		reveal.push("The first draft is long enough to pace ", 10);
		expect(reveal.shown()).toBe("The first draft ");
		reveal.push("A completely different answer that was corrected ", 20);
		expect(reveal.shown()).toBe("A completely different answer that was corrected ");
		expect(reveal.idle()).toBe(true);
	});

	it("ends on exactly the received text after flush", () => {
		const text = `${"alpha beta gamma ".repeat(40)}tail`;
		const reveal = new PacedReveal("alpha ", 0, true);
		reveal.push(text, 0);
		reveal.tick(FRAME_MS);
		expect(reveal.shown().length).toBeLessThan(text.length);
		reveal.flush();
		expect(reveal.shown()).toBe(text);
		expect(reveal.idle()).toBe(true);
	});

	it("is idempotent for equal text and never moves backwards", () => {
		const reveal = new PacedReveal("one two three four ", 0, true);
		reveal.push("one two three four ", 5);
		reveal.tick(FRAME_MS);
		const before = reveal.shown();
		reveal.push("one two three four ", 40);
		expect(reveal.shown()).toBe(before);
	});
});
