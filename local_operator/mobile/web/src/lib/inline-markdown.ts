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
 * Block constructs (fences, headings, lists) are never recognised here: these
 * strings sit in compact positions (table cells, axis labels, captions), not
 * documents.
 */

/**
 * Inline parsing is a longest-match-first token walk. Order matters: code
 * spans first (nothing nests inside them), then links, then bold, then
 * strike, then italic. The image alternative sits last on purpose: it is the
 * only branch that can match at a leading `!`, so it wins `![alt](src)` at
 * that index without shifting the capture-group numbers of branches 1–8.
 */
const INLINE_RE =
	/(`[^`]+`)|\[([^\]]+)\]\(([^)\s]+)\)|\*\*([^*]+)\*\*|__([^_]+)__|~~([^~]+)~~|\*([^*\n]+)\*|_([^_\n]+)_|!\[([^\]]*)\]\(([^)\s]+)\)/g;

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
	let last = 0;
	for (const m of text.matchAll(INLINE_RE)) {
		const idx = m.index ?? 0;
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
	if (last < text.length) out.push({ kind: "text", text: text.slice(last), start: last });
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
 * paint nothing.
 */
export function inlineRuns(text: string, style: Omit<InlineRun, "text"> = {}): InlineRun[] {
	const runs: InlineRun[] = [];
	for (const token of inlineTokens(text)) {
		switch (token.kind) {
			case "text":
				runs.push({ ...style, text: token.text });
				break;
			case "code":
				runs.push({ ...style, text: token.text, code: true });
				break;
			case "strong":
				runs.push(...inlineRuns(token.text, { ...style, bold: true }));
				break;
			case "em":
				runs.push({ ...style, text: token.text, em: true });
				break;
			case "del":
				runs.push({ ...style, text: token.text, del: true });
				break;
			case "link":
				runs.push({ ...style, text: token.text });
				break;
			case "image": {
				const visible = token.alt || (/^https?:\/\//i.test(token.src) ? token.src || "image" : "");
				if (visible) runs.push({ ...style, text: visible });
				break;
			}
		}
	}
	return runs.filter((run) => run.text.length > 0);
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
