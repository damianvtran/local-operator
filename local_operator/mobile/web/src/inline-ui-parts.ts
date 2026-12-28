import { type InlineSeries, decodeInlineSeries } from "./inline-series";

export type CategoryChart = {
	type: "bar" | "line" | "pie" | "histogram";
	title: string;
	unit?: string;
	data: [string, number][];
	highlight?: string[];
};
type Table = {
	type: "table";
	title: string;
	columns: string[];
	rows: (string | number)[][];
	highlight?: string[];
};
export type Scatter = {
	type: "scatter";
	title: string;
	xLabel: string;
	yLabel: string;
	data: [number, number][];
	labels?: string[];
	highlight?: [number, number][];
};
export type Heatmap = {
	type: "heatmap";
	title: string;
	unit?: string;
	columns: string[];
	rowLabels: string[];
	rows: (number | null)[][];
	highlight?: string[];
	highlightColumns?: string[];
};
type Spreadsheet = {
	type: "spreadsheet";
	title: string;
	columns: string[];
	rows: (string | number | null)[][];
	highlight?: string[];
};
export type ReplyField = { id: string; label: string } & (
	| { kind: "text"; placeholder?: string; default?: string }
	| { kind: "single"; options: string[]; default?: string }
	| { kind: "multi"; options: string[]; default?: string[] }
);
export type ReplyAction = { label: string; description?: string } & (
	| { prompt: string } | { target: string }
);
export type ReplyCard = { title: string; description?: string } & (
	| { type: "actions"; items: ReplyAction[] }
	| { type: "preferences"; fields: ReplyField[]; submitLabel?: string }
);
export type ComputerSetupCard = {
	type: "computer_setup";
	title: string;
	description?: string;
	suggestedShortcut?: string;
	ctaLabel?: string;
};
export type ImageGrid = {
	type: "image_grid";
	title: string;
	columns: number;
	images: Array<{ src: string; label?: string }>;
};
export type TimelineEvent = { date: string; label: string; description?: string };
export type Timeline = {
	type: "timeline";
	title: string;
	events: TimelineEvent[];
	highlight?: string[];
};
export type InlineUi =
	| ReplyCard
	| ComputerSetupCard
	| ImageGrid
	| Timeline
	| CategoryChart
	| Scatter
	| Table
	| Spreadsheet
	| Heatmap
	| InlineSeries;
export type AssistantPart =
	| { kind: "markdown"; text: string }
	| { kind: "ui"; value: InlineUi };

const MAX_ROWS = 32;
const MAX_COLUMNS = 8;
const isText = (value: unknown): value is string =>
	typeof value === "string" && value.length <= 256;
const isLabel = (value: unknown): value is string =>
	isText(value) && value.trim().length > 0;
const isNumber = (value: unknown): value is number =>
	typeof value === "number" && Number.isFinite(value) &&
	Math.abs(value) <= Number.MAX_SAFE_INTEGER;

// Mirror the owner's closed v1 schema (session/inline_ui_text.py). Desktop
// destinations are descriptive only here, never routes, URLs or commands.
const desktopTargets = new Set([
	"agents", "agent-hub", "schedules", "projects", "browser", "library", "notifications", "team-bridge",
	"settings:general", "settings:models", "settings:integrations", "settings:imports", "settings:instructions",
	"settings:notifications", "settings:appearance", "settings:voice", "settings:shortcuts", "settings:account", "settings:privacy",
]);
const closed = (obj: Record<string, unknown>, keys: string[]) => Object.keys(obj).every(key => keys.includes(key));
const shortLabel = (value: unknown): value is string => isLabel(value) && value.length <= 64;
// Mirror the core's closed `highlight` schema: 1..8 exact data labels (or
// numeric scatter pairs), 1..4 highlighted series labels. Anything outside
// the shape rejects the whole widget rather than painting a partial emphasis.
const MAX_HIGHLIGHT = 8;
// Core `_highlight_labels` trims each entry and then applies the 64-char
// short-label cap (the same rule `labels` uses, not the 256-char text cap):
// mirroring `shortLabel` keeps every payload core accepts from being dropped
// on the phone.
const highlightLabels = (value: unknown): value is string[] =>
	Array.isArray(value) && value.length >= 1 && value.length <= MAX_HIGHLIGHT && value.every(shortLabel);
const highlightPairs = (value: unknown): value is [number, number][] =>
	Array.isArray(value) && value.length >= 1 && value.length <= MAX_HIGHLIGHT &&
	value.every((pair): pair is [number, number] =>
		Array.isArray(pair) && pair.length === 2 && pair.every(isNumber));
const shortcutChord = (value: unknown): value is string =>
	shortLabel(value) && /^[A-Za-z0-9]+(?:\+[A-Za-z0-9]+)*$/.test(value.trim());

function decodeComputerSetup(card: Record<string, unknown>): ComputerSetupCard | null {
	const { title, description, suggestedShortcut, ctaLabel } = card;
	if (
		!closed(card, ["type", "title", "description", "suggestedShortcut", "ctaLabel"]) ||
		!isLabel(title) ||
		("description" in card && !isText(description)) ||
		("suggestedShortcut" in card && !shortcutChord(suggestedShortcut)) ||
		("ctaLabel" in card && !shortLabel(ctaLabel))
	) return null;
	return {
		type: "computer_setup",
		title,
		...(isText(description) && { description }),
		...(typeof suggestedShortcut === "string" && { suggestedShortcut: suggestedShortcut.trim().toLowerCase() }),
		...(shortLabel(ctaLabel) && { ctaLabel }),
	};
}

function isAction(value: unknown): value is ReplyAction {
	const item = record(value);
	if (!item || !isLabel(item.label) || ("description" in item && !isText(item.description))) return false;
	return "prompt" in item
		? closed(item, ["label", "description", "prompt"]) && isLabel(item.prompt)
		: closed(item, ["label", "description", "target"]) && typeof item.target === "string" && desktopTargets.has(item.target);
}

function isField(value: unknown): value is ReplyField {
	const field = record(value);
	if (!field || !shortLabel(field.id) || !isLabel(field.label)) return false;
	const id = field.id.trim();
	if (Object.hasOwn(Object.prototype, id) || id === "prototype") return false;
	const { kind, options, default: initial } = field;
	if (kind === "text") {
		return closed(field, ["id", "label", "kind", "placeholder", "default"]) &&
			(!("placeholder" in field) || isText(field.placeholder)) && (!("default" in field) || isText(initial));
	}
	if ((kind !== "single" && kind !== "multi") || !closed(field, ["id", "label", "kind", "options", "default"]) ||
		!Array.isArray(options) || options.length < 2 || options.length > 10 || !options.every(isLabel) ||
		new Set(options.map(option => option.trim())).size !== options.length) return false;
	if (!("default" in field)) return true;
	return kind === "single" ? typeof initial === "string" && options.includes(initial)
		: Array.isArray(initial) && initial.length <= options.length && new Set(initial).size === initial.length &&
			initial.every(option => options.includes(option));
}

function decodeReply(card: Record<string, unknown>): ReplyCard | null {
	const { type, title, description, items, fields, submitLabel } = card;
	if (!isLabel(title) || ("description" in card && !isText(description))) return null;
	const heading = { title, ...(isText(description) && { description }) };
	if (type === "actions" && closed(card, ["type", "title", "description", "items"]) &&
		Array.isArray(items) && items.length > 0 && items.length <= 8 && items.every(isAction)) {
		return { ...heading, type, items };
	}
	if (type === "preferences" && closed(card, ["type", "title", "description", "fields", "submitLabel"]) &&
		(!("submitLabel" in card) || shortLabel(submitLabel)) && Array.isArray(fields) &&
		fields.length > 0 && fields.length <= 6 && fields.every(isField) &&
		new Set(fields.map(field => field.id.trim())).size === fields.length) {
		return { ...heading, type, fields, ...(isLabel(submitLabel) && { submitLabel }) };
	}
	return null;
}

// Match session/inline_ui_text.py::_plain_reply on the bounded, decoded card,
// not on arbitrary wire objects. In Unicode mode a valid surrogate pair is a
// single code point outside the surrogate range. Never rewrite what we'd send.
function plainReply(value: unknown): boolean {
	if (typeof value === "string") {
		return !/[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069\ud800-\udfff]/u.test(value);
	}
	return !value || typeof value !== "object" || Object.values(value).every(plainReply);
}

// Mirror session/inline_ui_text.py `_grid_src_text` and the cross-decoder fuzzed
// parity contract exactly: `\uFEFF` (BOM) must be checked on the RAW string BEFORE
// `.trim()` because JS trim strips BOM while Python's does not; JS `.length` is
// already UTF-16 code units. `\p{C}` + `\P{Assigned}` under `/u` matches Python's
// `unicodedata.category(ch).startswith("C")` per CODE POINT: lone surrogates (`Cs`)
// and unassigned code points (`Cn`) fail while valid surrogate pairs (emoji, astral
// CJK, category `So`/`Lo`) pass, and private use (`Co`, BMP or supplementary) fails.
function gridSrc(value: unknown): string | null {
	if (typeof value !== "string" || value.includes("\uFEFF")) return null;
	const s = value.trim();
	if (!s || s.length > 1024) return null;
	if (!((s.startsWith("/") && !s.startsWith("//")) || s.startsWith("~/"))) return null;
	if (s.split("/").includes("..")) return null;
	if (s.includes("<") || s.includes(">")) return null;
	if (/[\p{C}\P{Assigned}]/u.test(s)) return null;
	return s;
}

function gridLabel(value: unknown): string | null {
	if (typeof value !== "string") return null;
	const t = value.trim();
	if (!t || t.length > 128) return null;
	if (/[\x00-\x1f\x7f-\x9f]/.test(t)) return null;
	return t;
}

// Timeline `highlight` entries cap TRIMMED length at 64 UTF-16 units (mirroring
// Python `_highlight_label`, which differs from `highlightLabels` above that
// caps raw length on `bar`). Guard 1..8 explicitly so `[]` rejects the widget.
const timelineHighlight = (value: unknown): value is string[] =>
	Array.isArray(value) && value.length >= 1 && value.length <= MAX_HIGHLIGHT &&
	value.every(e => typeof e === "string" && e.trim().length > 0 && e.trim().length <= 64);

function decodeTimeline(card: Record<string, unknown>): Timeline | null {
	const { title, events, highlight } = card;
	if (
		!closed(card, ["type", "title", "events", "highlight"]) ||
		!isLabel(title) ||
		!Array.isArray(events) ||
		events.length < 1 ||
		events.length > MAX_ROWS ||
		("highlight" in card && !timelineHighlight(highlight))
	) return null;
	const cleanEvents: TimelineEvent[] = [];
	for (const raw of events) {
		const item = record(raw);
		// `shortLabel` checks RAW `.length <= 64` and non-blank `.trim()` — the
		// exact mirror of Python `_short_label` on the untrimmed string.
		if (!item || !closed(item, ["date", "label", "description"]) || !shortLabel(item.date) || !shortLabel(item.label)) return null;
		const event: TimelineEvent = { date: item.date.trim(), label: item.label.trim() };
		if ("description" in item) {
			if (!isText(item.description)) return null;
			const description = item.description.trim();
			// Omit blank-after-trim descriptions so payload objects are identical
			// to Python `_validate_timeline` output across the wire.
			if (description) event.description = description;
		}
		cleanEvents.push(event);
	}
	return {
		type: "timeline",
		title: title.trim(),
		events: cleanEvents,
		...("highlight" in card && timelineHighlight(highlight) ? { highlight: highlight.map(h => h.trim()) } : {}),
	};
}

function decodeImageGrid(value: Record<string, unknown>): ImageGrid | null {
	const { title, images } = value;
	// Core defaults `columns` to 2 only when absent; an explicit null/float/string fails.
	const columns = value.columns === undefined ? 2 : value.columns;
	if (
		!isLabel(title) ||
		typeof columns !== "number" ||
		!Number.isInteger(columns) ||
		columns < 1 ||
		columns > 4 ||
		!Array.isArray(images) ||
		images.length < 1 ||
		images.length > 16
	) return null;
	const cleanImages: Array<{ src: string; label?: string }> = [];
	for (const raw of images) {
		const item = record(raw);
		// Item keys are closed so a typo like `caption` fails closed rather than
		// silently dropping the model's label.
		if (!item || !closed(item, ["src", "label"]) || !("src" in item)) return null;
		const src = gridSrc(item.src);
		if (src === null) return null;
		if ("label" in item) {
			const label = gridLabel(item.label);
			if (label === null) return null;
			cleanImages.push({ src, label });
		} else {
			cleanImages.push({ src });
		}
	}
	return { type: "image_grid", title, columns, images: cleanImages };
}

function decodePayload(value: unknown): InlineUi | null {
	if (!value || typeof value !== "object" || Array.isArray(value)) return null;
	const record = value as Record<string, unknown>;
	const {
		type, title, unit, data, columns, rows, rowLabels, xLabel, yLabel, highlight,
		labels, highlightColumns,
	} = record;
	if (type === "series") return decodeInlineSeries(record);
	if (type === "image_grid") return decodeImageGrid(record);
	if (type === "timeline") return decodeTimeline(record);
	if (type === "actions" || type === "preferences") return decodeReply(record);
	if (type === "computer_setup") return decodeComputerSetup(record);
	if (!isLabel(title)) return null;
	if (
		type === "bar" ||
		type === "line" ||
		type === "pie" ||
		type === "histogram"
	) {
		if (
			(unit !== undefined && !isText(unit)) ||
			!Array.isArray(data) ||
			data.length === 0 ||
			data.length > MAX_ROWS ||
			!data.every(
				(point): point is [string, number] =>
					Array.isArray(point) &&
					point.length === 2 &&
					isLabel(point[0]) &&
					isNumber(point[1]) &&
					(type !== "pie" || point[1] > 0) &&
					(type !== "histogram" || point[1] >= 0),
			) ||
			(highlight !== undefined && !highlightLabels(highlight))
		)
			return null;
		return {
			type, title,
			...(unit === undefined ? {} : { unit }),
			data,
			...(highlight === undefined ? {} : { highlight }),
		};
	}
	if (type === "scatter") {
		const valueLabels = (
			input: unknown,
			n: number,
		): string[] | undefined | null => {
			if (input === undefined) return undefined;
			if (!Array.isArray(input) || input.length !== n) return null;
			if (!input.every((s) => isLabel(s) && s.length <= 64)) return null;
			return input as string[];
		};
		if (
			!isLabel(xLabel) ||
			!isLabel(yLabel) ||
			!Array.isArray(data) ||
			data.length === 0 ||
			data.length > MAX_ROWS ||
			!data.every(
				(point): point is [number, number] =>
					Array.isArray(point) && point.length === 2 && point.every(isNumber),
			) ||
			(highlight !== undefined && !highlightPairs(highlight))
		)
			return null;
		const pointLabels = valueLabels(labels, data.length);
		if (pointLabels === null) return null;
		return { type, title, xLabel, yLabel, data, ...(pointLabels === undefined ? {} : { labels: pointLabels }), ...(highlight === undefined ? {} : { highlight }) };
	}
	if (type === "table" || type === "spreadsheet" || type === "heatmap") {
		if (
			!Array.isArray(columns) ||
			columns.length === 0 ||
			columns.length > MAX_COLUMNS ||
			!columns.every(isLabel) ||
			!Array.isArray(rows) ||
			rows.length > MAX_ROWS ||
			!rows.every((row) => Array.isArray(row) && row.length === columns.length)
		)
			return null;
		if (type === "heatmap") {
			if (
				(unit !== undefined && !isText(unit)) ||
				!Array.isArray(rowLabels) ||
				rowLabels.length !== rows.length ||
				!rowLabels.every(isLabel) ||
				!rows.every((row): row is (number | null)[] =>
					row.every((cell: unknown) => cell === null || isNumber(cell)),
				) ||
				(highlight !== undefined && !highlightLabels(highlight)) ||
				(highlightColumns !== undefined && !highlightLabels(highlightColumns))
			)
				return null;
			return {
				type, title,
				...(unit === undefined ? {} : { unit }),
				columns, rowLabels, rows,
				...(highlight === undefined ? {} : { highlight }),
				...(highlightColumns === undefined ? {} : { highlightColumns }),
			};
		}
		if (highlight !== undefined && !highlightLabels(highlight)) return null;
		const tableHighlight = highlight === undefined ? {} : { highlight };
		const isValue = (cell: unknown): cell is string | number =>
			isText(cell) || isNumber(cell);
		if (type === "spreadsheet") {
			if (
				!rows.every((row): row is (string | number | null)[] =>
					row.every((cell: unknown) => cell === null || isValue(cell)),
				)
			)
				return null;
			return { type, title, columns, rows, ...tableHighlight };
		}
		if (!rows.every((row): row is (string | number)[] => row.every(isValue)))
			return null;
		return { type, title, columns, rows, ...tableHighlight };
	}
	return null;
}

export type InlineUiMessages = ReadonlyMap<string, readonly AssistantPart[]>;

function record(value: unknown): Record<string, unknown> | null {
	return value && typeof value === "object" && !Array.isArray(value)
		? value as Record<string, unknown> : null;
}

function splitsSurrogate(text: string, offset: number): boolean {
	const left = text.charCodeAt(offset - 1);
	const right = text.charCodeAt(offset);
	return left >= 0xd800 && left <= 0xdbff && right >= 0xdc00 && right <= 0xdfff;
}

function readOverlay(value: unknown): AssistantPart[] | undefined {
	const envelope = record(value);
	if (envelope?.version !== 1 || typeof envelope.text !== "string" ||
		!Array.isArray(envelope.widgets) || !envelope.widgets.length) return;
	const { text, widgets } = envelope;
	const parts: AssistantPart[] = [];
	let cursor = 0;
	let previousOffset = 0;
	for (const candidate of widgets) {
		const widget = record(candidate);
		if (!widget) return;
		const offset = widget.offset;
		// Slice the envelope's exact UTF-16 text, not the legacy row. A broken
		// placement invalidates this row's overlay, never the projection.
		if (typeof offset !== "number" || !Number.isInteger(offset) ||
			offset < previousOffset || offset < cursor || offset > text.length || splitsSurrogate(text, offset)) return;
		previousOffset = offset;
		// Optional `span` replaces fallback Markdown (`F`) in `[offset, offset+span)`.
		// Both ends must sit on line boundaries (or string bounds) so removing `F`
		// can never cut into neighbouring prose on a stale or forged span. Missing
		// `span` is 0, matching legacy zero-width widget placements.
		let span = 0;
		if (widget.span !== undefined) {
			if (typeof widget.span !== "number" || !Number.isInteger(widget.span) || widget.span < 0) return;
			span = widget.span;
		}
		const end = offset + span;
		if (end > text.length || (end > 0 && end < text.length && splitsSurrogate(text, end))) return;
		if (span > 0) {
			if (offset > 0 && text[offset - 1] !== "\n" && text[offset - 1] !== "\r") return;
			if (end < text.length && text[end] !== "\n" && text[end] !== "\r") return;
		}
		const rawPayload = record(widget?.payload);
		// Provider login is Desktop-only. Skip just this optional placement;
		// unrelated valid widgets and the deterministic prose remain usable.
		if (rawPayload?.type === "provider-login") continue;
		const payload = decodePayload(widget?.payload);
		if (!payload) return;
		// A well-formed but unsafe reply must not suppress sibling charts or
		// split a Markdown run. Still validate every placement in wire order.
		if ((payload.type === "actions" || payload.type === "preferences" || payload.type === "computer_setup") && !plainReply(payload)) continue;
		if (offset > cursor) parts.push({ kind: "markdown", text: text.slice(cursor, offset) });
		parts.push({ kind: "ui", value: payload });
		cursor = end;
	}
	if (!parts.length) return; // No usable widgets: retain the owner's fallback prose.
	if (cursor < text.length) parts.push({ kind: "markdown", text: text.slice(cursor) });
	return parts;
}

export function readInlineUiMessages(
	value: unknown,
	rows: readonly { id: string; kind: string }[],
): InlineUiMessages | undefined {
	const envelope = record(value);
	if (envelope?.version !== 1) return;
	const messages = record(envelope.messages);
	if (!messages) return;
	const decoded = new Map<string, readonly AssistantPart[]>();
	for (const row of rows) {
		// Only live assistant rows may consume a sidecar, never an older page
		// or inherited object keys such as "constructor".
		if (row?.kind !== "assistant" || typeof row.id !== "string" || !row.id ||
			!Object.hasOwn(messages, row.id)) continue;
		const parts = readOverlay(messages[row.id]);
		if (parts) decoded.set(row.id, parts);
	}
	return decoded.size ? decoded : undefined;
}
