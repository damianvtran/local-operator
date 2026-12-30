/**
 * The assistant-transcript inline Markdown tokenizer, shared by every surface
 * that paints it.
 *
 * `components/markdown.tsx` renders these tokens as React elements for prose
 * and for inline-UI HTML widgets; inline-UI chart labels render the same
 * tokens as SVG `<tspan>` runs and measure them per run. One tokenizer means a
 * widget's `**bold**` or `` `code` `` reads exactly the way the surrounding
 * assistant prose does — there is no second parser to drift.
 *
 * Inline spans only: code, links, images, strong, strikethrough, emphasis.
 * Block constructs (fenced code, headings, lists, quotes) are never laid out
 * here — in these compact positions their authored lines stay literal text
 * and no inline span is recognised inside them.
 */

/**
 * Inline parsing is a longest-match-first token walk. Order matters: code
 * spans first (nothing nests inside them), then links, then bold, then
 * strike, then italic. The image alternative sits last on purpose: it is the
 * only branch that can match at a leading `!`, so it wins `![alt](src)` at
 * that index without shifting the capture-group numbers of branches 1–8.
 *
 * Emphasis carries CommonMark-style flanking guards so literal text is
 * literal: a `*` delimiter run must be left-flanking to open and right-flanking
 * to close, and `_` may neither open nor close inside a word. That keeps
 * `2 * 3 * 4` and `snake_case_name` plain text while `*em*`, `_em_`,
 * `**strong**` and `__strong__` still paint. Guards only change the context
 * where a delimiter may appear; the body capture groups are the same.
 */
const BOUNDARY_BEFORE = String.raw`(?:^|(?<=[\s\p{P}\p{S}]))`;
const BOUNDARY_AFTER = String.raw`(?:$|(?=[\s\p{P}\p{S}]))`;
/** Left-flanking `*` opener: followed by non-space, and either followed by an
 * ordinary (non-punctuation) character or preceded by space/punctuation. */
const STAR_OPEN = String.raw`(?:${BOUNDARY_BEFORE}|(?=\*[^\s\p{P}\p{S}]))`;
const STAR_OPEN_STRONG = String.raw`(?:${BOUNDARY_BEFORE}|(?=\*\*[^\s\p{P}\p{S}]))`;
/** Right-flanking `*` closer: either the last body character is ordinary, or
 * the closer is followed by space/punctuation/end. */
const STAR_CLOSE = String.raw`(?:(?<=[^\s\p{P}\p{S}]\*)|${BOUNDARY_AFTER})`;
const STAR_CLOSE_STRONG = String.raw`(?:(?<=[^\s\p{P}\p{S}]\*\*)|${BOUNDARY_AFTER})`;
/** Body for `*` emphasis: no stars/newlines, non-whitespace at both edges. */
const STAR_BODY = String.raw`([^\s*](?:[^*\n]*[^\s*])?)`;
/** Body for `_` emphasis: no underscores/newlines, non-whitespace at both edges. */
const UNDER_BODY = String.raw`([^\s_](?:[^_\n]*[^\s_])?)`;

const INLINE_RE = new RegExp(
	[
		"(`[^`]+`)",
		String.raw`\[([^\]]+)\]\(([^)\s]+)\)`,
		String.raw`${STAR_OPEN_STRONG}\*\*${STAR_BODY}\*\*${STAR_CLOSE_STRONG}`,
		// `_` can open only at a word boundary (never inside `snake_case_name`).
		String.raw`${BOUNDARY_BEFORE}__${UNDER_BODY}__${BOUNDARY_AFTER}`,
		String.raw`~~([^~]+)~~`,
		String.raw`${STAR_OPEN}\*${STAR_BODY}\*${STAR_CLOSE}`,
		String.raw`${BOUNDARY_BEFORE}_${UNDER_BODY}_${BOUNDARY_AFTER}`,
		String.raw`!\[([^\]]*)\]\(([^)\s]+)\)`,
	].join("|"),
	"gu",
);

/** A fenced code line opens a literal region: 3+ backticks (info string with
 * no backticks) or 3+ tildes at up to 3 spaces of indent. */
const FENCE_OPEN = /^[ \t]{0,3}(`{3,}|~{3,})(.*)$/;
/** Block markers that are never inline spans, so their lines stay literal. */
const HEADING_LINE = /^[ \t]{0,3}#{1,6}(?:[ \t]|$)/;
const LIST_LINE = /^[ \t]*(?:[-*+]|\d{1,9}[.)])[ \t]+\S/;
const QUOTE_LINE = /^[ \t]{0,3}>/;

/**
 * UTF-16 ranges that stay literal text (never inline-tokenised): fenced code
 * blocks (through their closing fence, or end of string when unclosed) and
 * heading / list / quote lines. Block syntax is not laid out in an inline
 * label, and its delimiters must not be half-read as inline spans — a fence
 * would otherwise paint a stray code chip and visible backticks.
 */
function literalRegions(text: string): { start: number; end: number }[] {
	const spans: { start: number; end: number }[] = [];
	const lines = text.split("\n");
	const starts: number[] = [];
	let at = 0;
	for (const line of lines) {
		starts.push(at);
		at += line.length + 1;
	}
	let i = 0;
	while (i < lines.length) {
		const line = lines[i];
		const start = starts[i];
		const fence = FENCE_OPEN.exec(line);
		if (fence && !(fence[1][0] === "`" && fence[2].includes("`"))) {
			const marker = fence[1][0] === "`" ? "`" : "~";
			const close = new RegExp(`^[ \\t]{0,3}${marker}{${fence[1].length},}[ \\t]*$`);
			let j = i + 1;
			let end = text.length;
			while (j < lines.length) {
				if (close.test(lines[j])) {
					end = starts[j] + lines[j].length;
					break;
				}
				j++;
			}
			spans.push({ start, end });
			i = j + 1;
			continue;
		}
		if (HEADING_LINE.test(line) || LIST_LINE.test(line) || QUOTE_LINE.test(line)) {
			spans.push({ start, end: start + line.length });
		}
		i++;
	}
	return spans;
}

export type InlineToken =
	| { kind: "text"; text: string; start: number }
	/** Inner text of a `code` span (markers removed). */
	| { kind: "code"; text: string; start: number }
	/** Inner text of `**strong**` / `__strong__` (re-parsed recursively). */
	| { kind: "strong"; text: string; start: number }
	/** Inner text of `*em*` / `_em_` (raw, never re-parsed by the prose renderer). */
	| { kind: "em"; text: string; start: number }
	/** Inner text of `~~del~~` (raw). */
	| { kind: "del"; text: string; start: number }
	| { kind: "link"; text: string; href: string; start: number }
	| { kind: "image"; alt: string; src: string; start: number };

/** Split inline Markdown into source-ordered tokens; `start` is the UTF-16 offset of the token in `text`. */
export function inlineTokens(text: string): InlineToken[] {
	const out: InlineToken[] = [];
	const pushInline = (from: number, to: number) => {
		const slice = text.slice(from, to);
		let last = from;
		for (const m of slice.matchAll(INLINE_RE)) {
			const idx = from + (m.index ?? 0);
			if (idx > last) out.push({ kind: "text", text: text.slice(last, idx), start: last });
			const [full, code, linkText, href, bold1, bold2, strike, italic1, italic2, imgAlt, imgSrc] = m;
			if (code !== undefined) out.push({ kind: "code", text: code.slice(1, -1), start: idx });
			else if (imgSrc !== undefined) out.push({ kind: "image", alt: imgAlt ?? "", src: imgSrc, start: idx });
			else if (linkText !== undefined && href !== undefined) out.push({ kind: "link", text: linkText, href, start: idx });
			else if (bold1 !== undefined || bold2 !== undefined) out.push({ kind: "strong", text: bold1 ?? bold2 ?? "", start: idx });
			else if (strike !== undefined) out.push({ kind: "del", text: strike, start: idx });
			else if (italic1 !== undefined || italic2 !== undefined) out.push({ kind: "em", text: italic1 ?? italic2 ?? "", start: idx });
			else out.push({ kind: "text", text: full, start: idx });
			last = idx + full.length;
		}
		if (last < to) out.push({ kind: "text", text: text.slice(last, to), start: last });
	};
	let cursor = 0;
	for (const span of literalRegions(text)) {
		if (span.start > cursor) pushInline(cursor, span.start);
		if (span.end > span.start) out.push({ kind: "text", text: text.slice(span.start, span.end), start: span.start });
		cursor = Math.max(cursor, span.end);
	}
	if (cursor < text.length) pushInline(cursor, text.length);
	return out;
}

/**
 * One painted span of an inline-Markdown string, markers already stripped.
 * `bold`, `code`, `em` and `del` are the styling flags the renderer maps onto
 * the transcript's classes (`font-semibold`, `font-mono`, italic, line-through)
 * and the measurer maps onto canvas faces.
 */
export type InlineRun = { text: string; code?: boolean; bold?: boolean; em?: boolean; del?: boolean };

/**
 * Rendered runs of inline Markdown, in paint order. Recursion mirrors
 * `renderInline` exactly: strong bodies are parsed again, while em/del bodies
 * and link labels stay raw text (the prose renderer does not parse inside
 * them either). A link paints its visible label only — the token's href is
 * the HTML renderer's business. Images paint their alt text (or the remote
 * source the HTML renderer falls back to), and local-path images with no alt
 * paint nothing. Adjacent runs with identical styling are coalesced so a
 * label split by a literal block line measures as one span.
 */
export function inlineRuns(text: string, style: Omit<InlineRun, "text"> = {}): InlineRun[] {
	const runs: InlineRun[] = [];
	const push = (run: InlineRun) => {
		if (!run.text) return;
		const last = runs[runs.length - 1];
		if (last && last.code === run.code && last.bold === run.bold
			&& last.em === run.em && last.del === run.del) last.text += run.text;
		else runs.push({ ...run });
	};
	for (const token of inlineTokens(text)) {
		switch (token.kind) {
			case "text":
				push({ ...style, text: token.text });
				break;
			case "code":
				push({ ...style, text: token.text, code: true });
				break;
			case "strong":
				for (const run of inlineRuns(token.text, { ...style, bold: true })) push(run);
				break;
			case "em":
				push({ ...style, text: token.text, em: true });
				break;
			case "del":
				push({ ...style, text: token.text, del: true });
				break;
			case "link":
				push({ ...style, text: token.text });
				break;
			case "image": {
				const visible = token.alt || (/^https?:\/\//i.test(token.src) ? token.src || "image" : "");
				if (visible) push({ ...style, text: visible });
				break;
			}
		}
	}
	return runs;
}

/**
 * The visible text of inline Markdown — markers are syntax, not content.
 * Derived from `inlineRuns`, so it is exactly what the rendered surface paints.
 * For aria names, alt text, tooltips, announcements and measurement; never for
 * exports, which keep the author's raw source.
 */
export function inlinePlainText(text: string): string {
	return inlineRuns(text).map((run) => run.text).join("");
}
