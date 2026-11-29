import { describe, expect, it } from "vitest";
import { MAX_LAG_MS, PacedReveal, FRAME_MS, unitEnd } from "./paced-reveal";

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
		// release one tick's share (dt = 34), not a share sized by the 100 ms cap.
		reveal.push(`start ${words}`, 10_000);
		reveal.tick(10_000 + FRAME_MS);
		const released = reveal.shown().length - "start ".length;
		const fresh = new PacedReveal("start ", 0, true);
		fresh.tick(1);
		fresh.push(`start ${words}`, 2);
		fresh.tick(2 + FRAME_MS);
		expect(released).toBe(fresh.shown().length - "start ".length);
		// And it is a small share of the burst, not half of it.
		expect(released).toBeLessThan(words.length / 4);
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

	it("spreads a burst over several ticks and never shows a partial word", () => {
		const words = Array.from({ length: 60 }, (_, i) => `word${i}`).join(" ");
		const reveal = new PacedReveal("Intro ", 0, true);
		reveal.push(`Intro ${words} `, 0);
		const steps = drain(reveal, 0);
		expect(steps.length).toBeGreaterThan(3);
		for (const { shown } of steps) expect(shown.endsWith(" ")).toBe(true);
		// Every step is a strict prefix of the next: nothing reordered or dropped.
		steps.forEach(({ shown }, i) => {
			if (i > 0) expect(shown.startsWith(steps[i - 1].shown)).toBe(true);
		});
		expect(reveal.shown()).toBe(`Intro ${words} `);
	});

	it("bounds the lag: a word stuck mid-token is shown MAX_LAG_MS after it arrived", () => {
		const reveal = new PacedReveal("Hi ", 0, true);
		reveal.push("Hi partia", 100);
		expect(reveal.tick(100 + MAX_LAG_MS - 1)).toBe(false);
		expect(reveal.tick(100 + MAX_LAG_MS)).toBe(true);
		expect(reveal.shown()).toBe("Hi partia");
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
