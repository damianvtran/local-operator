/**
 * Release of streamed answer text (relay web), v3: NO ARTIFICIAL LAG.
 *
 * WHY THIS EXISTS. Streamed text reaches the store in steps that are not the
 * model's cadence (snapshots at most every ~100 ms; since v3 also the relay's
 * `stream_text` pieces between them, `local_operator/mobile/stream_text.py`,
 * merged by `stream-text.ts`). This module decides what part of what has been
 * received is drawn NOW.
 *
 * THE POLICY (operator requirement: never delay text to estimate or smooth the
 * model's rate): everything received is shown by the next available frame. There
 * is no rate estimate, no backlog tail and no "word complete" wait; the visual
 * smoothness comes from the opacity stagger in `stream-reveal.ts`, which is
 * cosmetic and never holds text. v2 (a 34 ms interval, whole words, a 200 ms
 * drain constant, a 300 ms cap) measured display lag p50 ~150 / p95 ~265 ms behind
 * receipt on `src/bench/streaming-bench.tsx`.
 *
 * THE ONLY HOLDS are correctness ones, each bounded, because releasing the cut
 * would draw something WRONG rather than something early:
 *  - a markup-only prefix (`##`, `-`, "```") renders an empty block: held until
 *    its word arrives (<= `MAX_LAG_MS`);
 *  - a table row renders as raw pipes until it is whole (header+delimiter+first
 *    body row travel as a unit): held (<= `TABLE_HOLD_MS`, a row is ~115 ms of
 *    arrival at 300 chars/s);
 *  - an open inline-markup word (`**bo`) renders literal asterisks until its mark
 *    closes: held <= `MARKUP_HOLD_MS`;
 *  - a code point or grapheme cluster is never cut in two.
 * `finish()` (the row is final) lifts the end-of-text holds: the last word or
 * table row is not waiting for text that cannot come.
 *
 * CONSTRAINTS (each has a test in `paced-reveal.test.ts`):
 *  - NOTHING IS DROPPED, REORDERED OR DUPLICATED. `shown()` is always a prefix
 *    of the received text and `flush()` reveals the rest, so the text a row ends
 *    on is byte-for-byte the text it received.
 *  - A REWRITE IS NOT PACED. If the new text is not an extension of the old (a
 *    correction), everything is shown at once.
 *
 * PURE: no timers, no React, no clock of its own; the caller passes `now`. The
 * hook (`use-paced-text.ts`) ticks it in the render that receives text and from
 * one rAF loop only while a hold is open.
 */

/** Nominal frame (ms) for tests and for the dt a frame is assumed to have; the real cadence is `requestAnimationFrame`. */
export const FRAME_MS = 1000 / 60;
/** No text waits longer than this after the delta/snapshot that delivered it. */
export const MAX_LAG_MS = 80;
/**
 * How long an open inline-markup word (`**bo`, `[text](ur`) is held for its closing
 * mark before its raw text is shown. Measured on the bench (a 14k-char synthetic
 * answer, 311 chars/s): holding such a word for the whole lag bound made the
 * display trail by up to 80 ms at every link and code span (a link is ~125 ms of
 * arrival), p95 lag ~97 ms; a bold word closes inside two frames. So the hold is
 * short: long enough for `**word**` and one-token spans, short enough that a link
 * or code span streams in (as plain text, restyled when it closes) instead of
 * stalling the line.
 */
export const MARKUP_HOLD_MS = 32;
/**
 * A table row is released whole, and a row is ~35 characters: at a realistic
 * 300 chars/s that is ~115 ms of arrival, longer than `MAX_LAG_MS`, so under the
 * general bound every row would be forced out half-written (raw pipes) before it
 * could complete, which is exactly what whole-row release exists to prevent. Rows
 * (and the header+delimiter+first row opening) therefore get their own, longer
 * bound; it only applies while the cursor sits on a table row unit.
 */
export const TABLE_HOLD_MS = 200;

const WHITESPACE = /\s/u;
// Ideographs and kana carry no spaces: each character is its own unit, or the
// paragraph would be held until the lag bound and then dropped in one chunk.
const IDEOGRAPH = /[\u2e80-\u303f\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff00-\uffef]/u;
// A unit must not end before one of these, or a cluster would be cut in two.
const JOINING_START = /^(?:\p{M}|\p{Emoji_Modifier}|\u200c|\u200d|\ufe0f)/u;

const codePointAt = (text: string, at: number) => String.fromCodePoint(text.codePointAt(at) ?? 0);

const HAS_TEXT = /[\p{L}\p{N}]/u;

/**
 * One word plus the whitespace after it; -1 while the word may still grow. With
 * `final` the end of the text ends a word (no later character can extend it).
 */
function wordEnd(text: string, from: number, final = false): number {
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
	// No whitespace after the word yet = the word may still be growing (unless
	// the row is final: nothing more is coming to grow it).
	if (at === stop && stop === length) return final ? length : -1;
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

/** Cells in a pipe row: `| a | b |` is 2, `| a |` is 1, `|  |  |` is 2 (empty cells count). */
function cellCount(line: string): number {
	const inner = line.trim().replace(/^\|/, "").replace(/\|$/, "");
	return inner.split(/(?<!\\)\|/).length;
}

/** Cells in the header of the table whose body row starts at `from` (the first row of the contiguous pipe-row block above it). */
function headerCells(text: string, from: number): number {
	let start = from;
	for (;;) {
		const above = text.lastIndexOf("\n", start - 2) + 1;
		if (start === 0 || above >= start || !TABLE_ROW.test(text.slice(above, start - 1))) break;
		start = above;
	}
	return start === from ? 0 : cellCount(text.slice(start, text.indexOf("\n", start)));
}

/**
 * A TABLE ROW TRAVELS AS ONE UNIT, like `## ` travels with its word. Released
 * word by word, a row is a paragraph of raw pipes until its closing `|` arrives
 * and a header is a paragraph until its delimiter row does: ~100-200 ms per row
 * of literal `| cell |` text that then reflows into the grid (design review D2).
 * So a row is released only once the parser would accept it AND it is whole
 * (its newline arrived, or it already has as many cells as the header: a row
 * closed by `|` after its first cell is not yet the row the model is writing),
 * and a header row (no table row above it) goes with its delimiter row (the
 * pair the parser needs to open a table at all) AND the first body row (the pair
 * alone draws a box with a header and an empty body). With `final` the end of
 * the text ends the row, so a last row without its newline is not held.
 *
 * Returns undefined when `from` does not start a table row (the word rules
 * apply), -1 while the row (or its delimiter) is still incomplete: the lag
 * bound then shows what has arrived, so a line that only looks like a row is
 * never held longer than `MAX_LAG_MS`.
 */
function tableRowEnd(text: string, from: number, final = false): number | undefined {
	if ((from > 0 && text[from - 1] !== "\n") || !TABLE_ROW_START.test(text.slice(from, from + 40))) return undefined;
	const hold = final ? text.length : -1;
	const head = lineAt(text, from);
	// Not closed by a pipe: a half row while its newline is missing, else a plain line.
	if (!TABLE_ROW.test(head.line)) return head.end < 0 ? hold : undefined;
	const afterHead = head.end < 0 ? text.length : head.end + 1;
	const above = from > 0 ? text.lastIndexOf("\n", from - 2) + 1 : -1;
	if (above >= 0 && TABLE_ROW.test(text.slice(above, from - 1))) {
		// A body row closed by `|` before its newline may still be growing: it is
		// whole once its newline arrives or it has the header's cell count.
		if (head.end < 0 && !final && cellCount(head.line) < headerCells(text, from)) return -1;
		return afterHead;
	}
	// A header row: it opens a table only together with its delimiter row.
	if (afterHead >= text.length) return hold;
	const next = lineAt(text, afterHead);
	if (!TABLE_DELIM.test(next.line)) return next.end < 0 ? hold : afterHead;
	// The parser draws header + delimiter as a table with an EMPTY body (a box
	// with a header and no rows) until the first row arrives; take that row too.
	if (next.end < 0) return hold;
	const afterDelim = next.end + 1;
	if (afterDelim >= text.length) return hold;
	const first = lineAt(text, afterDelim);
	if (TABLE_ROW.test(first.line)) {
		if (first.end >= 0) return first.end + 1;
		return final || cellCount(first.line) >= cellCount(head.line) ? text.length : -1;
	}
	return first.end < 0 ? hold : afterDelim;
}

/**
 * The end of the unit starting at `from`, or -1 when no complete unit is there.
 * A unit is a word plus the whitespace after it (the space travels with the word
 * before it), or a single ideograph, or a bare whitespace run. Since v3 this
 * sizes only the FIRST text of a row (its first word is shown at once); every
 * later cut is `safeEnd`'s.
 *
 * MARKUP TRAVELS WITH THE WORD IT OPENS. The pacer sees the RAW markdown the
 * model wrote, not the rendered text. A unit with no letter or digit in it
 * (`##`, `-`, `>`, `|`, `---`) renders as nothing or as an empty heading/bullet
 * line, so releasing it alone would paint a blank block for a tick and then
 * grow it (a layout jump, and a first "text" that shows no text). It is merged
 * with the next unit; if that one is still incomplete the answer is -1 and the
 * caller's first-word fallback or the lag bound shows what has arrived.
 */
export function unitEnd(text: string, from: number, final = false): number {
	const row = tableRowEnd(text, from, final);
	if (row !== undefined) return row;
	let at = from;
	for (;;) {
		const end = wordEnd(text, at, final);
		if (end < 0) return -1;
		if (HAS_TEXT.test(text.slice(at, end))) return end;
		// Whitespace-only runs are units of their own; markup-only ones are not.
		if (!/\S/u.test(text.slice(at, end))) return end;
		at = end;
	}
}

// Characters that open INLINE markup when they start a word: `**bold**`,
// `_em_`, `` `code` ``, `~~del~~`, `[text](url)`, `<tag>`. Released half-way the
// word paints its literal marks until the closing mark arrives and the span
// restyles; one word ahead of the lag bound is cheaper than that flash.
const INLINE_MARKUP_OPEN = /^[*_`~[<]/;
const HIGH_SURROGATE = /[\ud800-\udbff]/;

/** Move `end` off a cut that would split a code point or a grapheme cluster. */
function clusterSafe(text: string, from: number, end: number): number {
	let at = end;
	if (at > from && at < text.length && HIGH_SURROGATE.test(text[at - 1] ?? "")) at += 1;
	while (at < text.length) {
		const next = text.slice(at, at + 2);
		if (!JOINING_START.test(next)) break;
		at += codePointAt(text, at).length;
		// A joiner binds the character after it too (a ZWJ emoji sequence).
		if (next.startsWith("\u200d") && at < text.length) at += codePointAt(text, at).length;
	}
	return Math.min(at, text.length);
}

/**
 * Where a release aiming at `target` may actually end, between `from` and
 * `target` (or beyond it, for a whole unit). Returns `from` to hold.
 *
 * `forced` is the lag bound: everything already late is shown, wherever it
 * ends, except that a code point or cluster is never cut in two.
 */
function safeEnd(
	text: string, from: number, target: number, forced: boolean, final: boolean, holdMarkup = true,
): number {
	const length = text.length;
	let end = Math.min(target, length);
	if (!forced) {
		// A table row (or header+delimiter+first row) is one unit.
		const row = tableRowEnd(text, from, final);
		if (row !== undefined) return row < 0 ? from : row;
		// A table that starts inside the range is released at its own start, not
		// through it: its rows travel whole (above) on the frame that reaches them.
		for (let nl = text.indexOf("\n", from); nl >= 0 && nl + 1 < end; nl = text.indexOf("\n", nl + 1)) {
			if (tableRowEnd(text, nl + 1, final) !== undefined) {
				end = nl + 1;
				break;
			}
		}
		// An open inline-markup word is held until its end arrives.
		// (the cut is inside a word when text continues without whitespace, or the
		// text itself ends mid-word: with the whole text as target, that is the usual case)
		if (end > from && !WHITESPACE.test(text[end - 1] ?? " ") && (end >= length || !WHITESPACE.test(text[end] ?? " "))) {
			let wordStart = end;
			while (wordStart > from && !WHITESPACE.test(text[wordStart - 1] ?? " ")) wordStart--;
			if (holdMarkup && !final && INLINE_MARKUP_OPEN.test(text.slice(wordStart, wordStart + 1))) end = wordStart;
		}
		// A markup-only prefix (`##`, `- `, "```") draws an empty block: wait for its word.
		const slice = text.slice(from, end);
		if (!final && /\S/u.test(slice) && !HAS_TEXT.test(slice)) end = from;
		// The same for a LATER line that would end in markup only (`## `, "```"):
		// it waits for its first word instead of painting an empty block.
		const lineStart = text.lastIndexOf("\n", end - 1) + 1;
		if (!final && lineStart > from && end > lineStart) {
			const fragment = text.slice(lineStart, end);
			if (/\S/u.test(fragment) && !HAS_TEXT.test(fragment)) end = lineStart;
		}
	}
	return end > from ? clusterSafe(text, from, end) : from;
}

type Arrival = { len: number; at: number };

export class PacedReveal {
	private text: string;
	private cursor: number;
	private arrivals: Arrival[] = [];
	private final = false;

	/**
	 * @param hold false = the row was already on screen when pacing started (a
	 *   cell mounting mid-stream, a reconnect seed): show what is there and pace
	 *   only what arrives afterwards.
	 */
	constructor(text: string, now: number, hold: boolean) {
		this.text = text;
		this.cursor = hold ? 0 : text.length;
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

	/**
	 * The row is final: no later character exists, so the end of the text ends a
	 * word and a table row. Idempotent. Without it the last word of an answer
	 * that does not end in whitespace would wait for the lag bound.
	 */
	finish(): void {
		this.final = true;
	}

	/** Record what the stream has delivered so far. Idempotent for equal text. */
	push(text: string, now: number): void {
		if (text === this.text) return;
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

	/** Release what this frame owes. Returns true when the visible text changed. */
	tick(now: number): boolean {
		if (this.cursor >= this.text.length) return false;
		// EVERYTHING RECEIVED, by this frame: no rate estimate, no backlog tail.
		const target = this.text.length;
		// How long the oldest held text has waited, and which bound applies to it.
		const oldest = this.arrivals.find((arrival) => arrival.len > this.cursor);
		const waited = oldest ? now - oldest.at : 0;
		const bound = tableRowEnd(this.text, this.cursor, this.final) !== undefined ? TABLE_HOLD_MS : MAX_LAG_MS;
		let next = safeEnd(this.text, this.cursor, target, false, this.final, waited < MARKUP_HOLD_MS);
		// The lag bound: whatever arrived `bound` ago is shown now, wherever it ends
		// (a hold above, a half word, a half row), short of splitting a cluster.
		let late = this.cursor;
		for (const arrival of this.arrivals) {
			if (now - arrival.at >= bound && arrival.len > late) late = arrival.len;
		}
		if (late > next) next = safeEnd(this.text, this.cursor, late, true, this.final);
		return this.reveal(next);
	}

	private revealFirst(): void {
		// First text must not wait for a boundary: reveal the first word, or all
		// of what exists if no word is complete yet.
		const end = unitEnd(this.text, 0, this.final);
		this.reveal(end > 0 ? end : this.text.length);
	}

	private reveal(next: number): boolean {
		if (next <= this.cursor) return false;
		this.cursor = Math.min(next, this.text.length);
		this.arrivals = this.arrivals.filter((arrival) => arrival.len > this.cursor);
		return true;
	}
}
