/**
 * Paced release of streamed answer text (relay web).
 *
 * WHY THIS EXISTS. The daemon sends the whole conversation in bursts (at most
 * every ~100 ms, and a throttled tab or stalled radio delivers several at once),
 * so a streamed answer reaches the store as lumps of 30-150 characters. Drawn as
 * received, each lump is one visible "chunk": the fade in `stream-reveal.ts`
 * can only soften a lump, not turn it into a flow. Measured on the relay's own
 * benchmark (`src/bench/streaming-bench.tsx`, before this module): median 28
 * characters per painted step, p95 74, max 139, and 31% of steps over 40
 * characters. This module owns the pacing the transport deliberately does not
 * do: it holds back what has been received and releases it a word or a few at a
 * time, so each tick adds a small suffix that `Markdown` fades in.
 *
 * It is the web twin of the mobile app's `paced-reveal.ts`
 * (damianvtran/local-operator-mobile#399) and keeps its contract; it is NOT a
 * copy (no per-character alpha runs here: the fade is a WAAPI opacity ramp on
 * the appended span, see `stream-reveal.ts`).
 *
 * CONSTRAINTS (each has a test in `paced-reveal.test.ts`):
 *  - NOTHING IS DROPPED, REORDERED OR DUPLICATED. `shown()` is always a prefix
 *    of the received text and `flush()` reveals the rest, so the text a row ends
 *    on is byte-for-byte the text it received.
 *  - BOUNDED LAG. Text is never held longer than `MAX_LAG_MS` after the snapshot
 *    that delivered it, however large a burst is.
 *  - WORD BOUNDARIES. A word is released once the whitespace after it has
 *    arrived, so a half-received "wor" never shows and then "ds" jumps in. The
 *    exceptions are the very first word (first-text latency must not regress),
 *    ideographic text (no spaces: each character is a unit), and the lag bound.
 *    A unit never ends before a combining mark, joiner or emoji modifier.
 *  - A REWRITE IS NOT PACED. If the new text is not an extension of the old (a
 *    correction), everything is shown at once: pacing text the reader has
 *    already seen would replay it.
 *
 * PURE: no timers, no React, no clock of its own; the caller passes `now`. The
 * scheduling (one ~30 Hz timer, only while something is held back) lives in
 * `use-paced-text.ts`.
 */

/** Tick period (ms): the cursor, hence the paragraph's re-render, moves no faster than ~30 Hz. */
export const TICK_MS = 34;
/** The backlog drains exponentially on this time constant: a burst is spread over a few ticks, not dropped in one. */
const DRAIN_MS = 200;
/** No text waits longer than this after the snapshot that delivered it. */
export const MAX_LAG_MS = 300;
/** Units scanned per tick when sizing the backlog; a first-open burst of thousands of words only needs to know it is "large". */
const SCAN_CAP = 400;

const WHITESPACE = /\s/u;
// Ideographs and kana carry no spaces: each character is its own unit, or the
// paragraph would be held until the lag bound and then dropped in one chunk.
const IDEOGRAPH = /[\u2e80-\u303f\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff00-\uffef]/u;
// A unit must not end before one of these, or a cluster would be cut in two.
const JOINING_START = /^(?:\p{M}|\p{Emoji_Modifier}|\u200c|\u200d|\ufe0f)/u;

const codePointAt = (text: string, at: number) => String.fromCodePoint(text.codePointAt(at) ?? 0);

const HAS_TEXT = /[\p{L}\p{N}]/u;

/** One word plus the whitespace after it; -1 while the word may still grow. */
function wordEnd(text: string, from: number): number {
	const length = text.length;
	let at = from;
	if (at >= length) return -1;
	const first = codePointAt(text, at);
	if (!WHITESPACE.test(first) && IDEOGRAPH.test(first)) {
		const end = at + first.length;
		return JOINING_START.test(text.slice(end, end + 2)) ? -1 : end;
	}
	while (at < length) {
		const ch = codePointAt(text, at);
		if (WHITESPACE.test(ch) || IDEOGRAPH.test(ch)) break;
		at += ch.length;
	}
	const stop = at;
	while (at < length) {
		const ch = codePointAt(text, at);
		if (!WHITESPACE.test(ch)) break;
		at += ch.length;
	}
	// No whitespace after the word yet = the word may still be growing.
	if (at === stop && stop === length) return -1;
	return JOINING_START.test(text.slice(at, at + 2)) ? -1 : at;
}

// The parser's own table-row and delimiter tests (`components/markdown.tsx`
// TABLE_ROW / TABLE_DELIM), kept in step on purpose: a row the pacer releases
// must be one the parser accepts, or the half row paints as a dim literal
// `| cell |` paragraph and then snaps into the grid.
const TABLE_ROW = /^\s*\|.*\|\s*$/;
const TABLE_DELIM = /^\s*\|?[\s:|-]+\|[\s:|-]*$/;
const TABLE_ROW_START = /^[ \t]*\|/;

/** The line starting at `from` and where it ends (-1 when its newline has not arrived). */
function lineAt(text: string, from: number): { line: string; end: number } {
	const nl = text.indexOf("\n", from);
	return { line: text.slice(from, nl < 0 ? text.length : nl), end: nl };
}

/**
 * A TABLE ROW TRAVELS AS ONE UNIT, like `## ` travels with its word. Released
 * word by word, a row is a paragraph of raw pipes until its closing `|` arrives
 * and a header is a paragraph until its delimiter row does: ~100-200 ms per row
 * of literal `| cell |` text that then reflows into the grid (design review D2).
 * So a row is released only once the parser would accept it (closed by `|`,
 * newline or end of text), and a header row (no table row above it) goes with
 * its delimiter row (the pair the parser needs to open a table at all) AND the
 * first body row (the pair alone draws a box with a header and an empty body).
 *
 * Returns undefined when `from` does not start a table row (the word rules
 * apply), -1 while the row (or its delimiter) is still incomplete: the
 * first-word fallback and the lag bound then show what has arrived, so a line
 * that only looks like a row is never held longer than `MAX_LAG_MS`.
 */
function tableRowEnd(text: string, from: number): number | undefined {
	if ((from > 0 && text[from - 1] !== "\n") || !TABLE_ROW_START.test(text.slice(from, from + 40))) return undefined;
	const head = lineAt(text, from);
	// Not closed by a pipe: a half row while its newline is missing, else a plain line.
	if (!TABLE_ROW.test(head.line)) return head.end < 0 ? -1 : undefined;
	const afterHead = head.end < 0 ? text.length : head.end + 1;
	const above = from > 0 ? text.lastIndexOf("\n", from - 2) + 1 : -1;
	if (above >= 0 && TABLE_ROW.test(text.slice(above, from - 1))) return afterHead;
	// A header row: it opens a table only together with its delimiter row.
	if (afterHead >= text.length) return -1;
	const next = lineAt(text, afterHead);
	if (!TABLE_DELIM.test(next.line)) return next.end < 0 ? -1 : afterHead;
	// The parser draws header + delimiter as a table with an EMPTY body (a box
	// with a header and no rows) until the first row arrives; take that row too.
	if (next.end < 0) return -1;
	const afterDelim = next.end + 1;
	if (afterDelim >= text.length) return -1;
	const first = lineAt(text, afterDelim);
	if (TABLE_ROW.test(first.line)) return first.end < 0 ? text.length : first.end + 1;
	return first.end < 0 ? -1 : afterDelim;
}

/**
 * The end of the unit starting at `from`, or -1 when no complete unit is there.
 * A unit is a word plus the whitespace after it (the space travels with the word
 * before it), or a single ideograph, or a bare whitespace run.
 *
 * MARKUP TRAVELS WITH THE WORD IT OPENS. The pacer sees the RAW markdown the
 * model wrote, not the rendered text. A unit with no letter or digit in it
 * (`##`, `-`, `>`, `|`, `---`) renders as nothing or as an empty heading/bullet
 * line, so releasing it alone would paint a blank block for a tick and then
 * grow it (a layout jump, and a first "text" that shows no text). It is merged
 * with the next unit; if that one is still incomplete the answer is -1 and the
 * caller's first-word fallback or the lag bound shows what has arrived.
 */
export function unitEnd(text: string, from: number): number {
	const row = tableRowEnd(text, from);
	if (row !== undefined) return row;
	let at = from;
	for (;;) {
		const end = wordEnd(text, at);
		if (end < 0) return -1;
		if (HAS_TEXT.test(text.slice(at, end))) return end;
		// Whitespace-only runs are units of their own; markup-only ones are not.
		if (!/\S/u.test(text.slice(at, end))) return end;
		at = end;
	}
}

type Arrival = { len: number; at: number };

export class PacedReveal {
	private text: string;
	private cursor: number;
	private arrivals: Arrival[] = [];
	private lastTick: number;

	/**
	 * @param hold false = the row was already on screen when pacing started (a
	 *   cell mounting mid-stream, a reconnect seed): show what is there and pace
	 *   only what arrives afterwards.
	 */
	constructor(text: string, now: number, hold: boolean) {
		this.text = text;
		this.cursor = hold ? 0 : text.length;
		this.lastTick = now;
		if (hold) {
			this.arrivals.push({ len: text.length, at: now });
			this.revealFirst();
		}
	}

	/** The text the reader should see now: a prefix of everything received. */
	shown(): string {
		return this.text.slice(0, this.cursor);
	}

	/** Everything received has been revealed: no timer is needed. */
	idle(): boolean {
		return this.cursor >= this.text.length;
	}

	/** Reveal everything now (settle, selection, hidden tab, reduced motion). */
	flush(): void {
		this.cursor = this.text.length;
		this.arrivals = [];
	}

	/** Record what the stream has delivered so far. Idempotent for equal text. */
	push(text: string, now: number): void {
		if (text === this.text) return;
		// An idle pacer has not ticked for as long as the stream was quiet: without
		// this the next tick would see a huge `dt` (capped at 100 ms) and release
		// ~40% of a fresh burst at once instead of one tick's share.
		if (this.idle()) this.lastTick = now;
		if (!text.startsWith(this.text)) {
			// A correction rewrote the answer: show it, do not replay it.
			this.text = text;
			this.flush();
			return;
		}
		this.text = text;
		this.arrivals.push({ len: text.length, at: now });
		if (this.cursor === 0) this.revealFirst();
	}

	/** Release the next words. Returns true when the visible text changed. */
	tick(now: number): boolean {
		const dt = Math.max(0, Math.min(now - this.lastTick, 100));
		this.lastTick = now;
		if (this.cursor >= this.text.length) return false;
		const ends: number[] = [];
		for (let at = this.cursor; ends.length < SCAN_CAP; ) {
			const end = unitEnd(this.text, at);
			if (end < 0) break;
			ends.push(end);
			at = end;
		}
		let next = this.cursor;
		if (ends.length > 0) {
			const count = Math.min(ends.length, Math.max(1, Math.ceil((ends.length * Math.max(dt, 1)) / DRAIN_MS)));
			next = ends[count - 1] ?? next;
		}
		// The lag bound: whatever a snapshot delivered MAX_LAG_MS ago is shown now,
		// even mid-word, so a stalled half-word cannot hold the answer back.
		for (const arrival of this.arrivals) {
			if (now - arrival.at >= MAX_LAG_MS && arrival.len > next) next = arrival.len;
		}
		return this.reveal(next);
	}

	private revealFirst(): void {
		// First text must not wait for a boundary: reveal the first word, or all
		// of what exists if no word is complete yet.
		const end = unitEnd(this.text, 0);
		this.reveal(end > 0 ? end : this.text.length);
	}

	private reveal(next: number): boolean {
		if (next <= this.cursor) return false;
		this.cursor = Math.min(next, this.text.length);
		this.arrivals = this.arrivals.filter((arrival) => arrival.len > this.cursor);
		return true;
	}
}
