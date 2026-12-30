/**
 * Pure geometry, scale and formatting rules for the inline `lop-ui` charts.
 *
 * Everything here implements the shared inline-chart design spec, which the
 * desktop app, this relay web client and the React Native app follow from the
 * same text so a chart reads the same on every surface:
 *   §1 sizing (plot height from the measured width, never a stretched viewBox),
 *   §2 axes (nice ticks, the zero rule, label thinning, number format, units),
 *   §3 the donut's fold into "Other (n)".
 * It is kept free of React and the DOM so each rule is unit-tested directly
 * (`chart-geometry.test.ts`) instead of through rendered SVG.
 */

import { inlineRuns, inlineTokens, type InlineRun } from "./inline-markdown";

/** Narrow/wide breakpoint on the chart's own content width (spec §1). */
export const NARROW_BELOW = 520;

/** Cartesian plot height: clamp(180, round(W × 0.34), 240). */
export function plotHeight(width: number): number {
	return Math.min(240, Math.max(180, Math.round(width * 0.34)));
}

/** Donut outer diameter: 200 wide; min(180, W − 32) narrow (spec §1/§3). */
export function donutDiameter(width: number): number {
	return width >= NARROW_BELOW ? 200 : Math.max(96, Math.min(180, width - 32));
}

/** Margins around the plot (spec §1). `left` is decided by the tick labels. */
export const MARGIN = { top: 12, right: 12, bottom: 24 } as const;

/** Decimals a number is written with, counting exponent notation. */
export function decimalsOf(value: number): number {
	if (!Number.isFinite(value) || Number.isInteger(value)) return 0;
	const [mantissa, exponent = "0"] = String(value).toLowerCase().split("e");
	const fraction = mantissa.split(".")[1]?.length ?? 0;
	return Math.max(0, Math.min(20, fraction - Number(exponent)));
}

export type Ticks = { min: number; max: number; step: number; values: number[]; decimals: number };

/**
 * Target tick count from the plot height: clamp(4, floor(h / 48), 6).
 *
 * The spec's floor was 3; the cross-surface remediation (X1) raised it to 4
 * because at the 180px phone plot a target of 3 forced step 50 on the
 * operator's 84–154 USD series (`50…200`), leaving the data in half the plot.
 * With 4 the same series gets `80…160` at 180px, as it does at 240.
 */
export function tickTarget(height: number): number {
	return Math.min(6, Math.max(4, Math.floor(height / 48)));
}

/**
 * Strip float noise from a tick (3 × 0.1 → 0.3) at ANY magnitude. Rounding
 * with toFixed(decimals) collapsed sub-1e-20 ticks to 0, since decimals cap
 * at 20 (R7). 15 significant digits, not 12 (R2-2 / C3): a tick is `i × step`
 * and `i` can itself need 13+ digits — epoch-ms or 1e12+1…1e12+4 collapsed to
 * one value at 12, drawing a point 540px off the plot. 15 is the most digits
 * every float64 round-trips, so it still strips 0.30000000000000004.
 */
const roundTick = (value: number) => Number(value.toPrecision(15));

const tickCount = (lo: number, hi: number, step: number) =>
	Math.ceil(hi / step - 1e-9) - Math.floor(lo / step + 1e-9) + 1;

/**
 * Nice ticks (spec §2): the smallest step of {1, 2, 2.5, 5} × 10^k giving at
 * most `target + 1` ticks, with the domain extended outward to whole steps.
 * Steps are rebuilt from integers so ticks never print as 0.30000000000000004.
 */
export function niceTicks(lo: number, hi: number, target: number): Ticks {
	if (!(hi > lo)) [lo, hi] = flatDomain(lo);
	const k0 = Math.floor(Math.log10((hi - lo) / (target + 1))) - 1;
	for (let k = k0; k < k0 + 6; k++) {
		for (const m of [1, 2, 2.5, 5]) {
			const step = Number((m * 10 ** k).toPrecision(12));
			if (tickCount(lo, hi, step) > target + 1) continue;
			const first = Math.floor(lo / step + 1e-9);
			const last = Math.ceil(hi / step - 1e-9);
			const decimals = decimalsOf(step);
			const values = [];
			for (let i = first; i <= last; i++) values.push(roundTick(i * step));
			return { min: values[0], max: values[values.length - 1], step, values, decimals };
		}
	}
	// Unreachable for finite input; a two-tick fallback keeps the render alive.
	return { min: lo, max: hi, step: hi - lo, values: [lo, hi], decimals: 0 };
}

/** Single-value / flat data: pad ±10% of |value|, or ±1 at zero. */
function flatDomain(value: number): [number, number] {
	const pad = value === 0 ? 1 : Math.abs(value) * 0.1;
	return [value - pad, value + pad];
}

/**
 * The value domain before nicening (spec §2 "Zero"). Bar-like marks always
 * include 0 (a bar's length IS its value); lines and scatter include 0 only
 * when it lies within a third of the range beyond the data, otherwise the
 * domain fits the data so a 84–154 series is not squashed against a 0 floor.
 */
export function valueDomain(values: readonly number[], kind: "bar" | "line"): [number, number] {
	let lo = Math.min(...values);
	let hi = Math.max(...values);
	if (kind === "bar") return lo === hi && lo === 0 ? [0, 1] : [Math.min(0, lo), Math.max(0, hi)];
	if (lo === hi) return flatDomain(lo);
	const reach = (hi - lo) / 3;
	if (lo - reach <= 0 && 0 <= hi + reach) {
		lo = Math.min(0, lo);
		hi = Math.max(0, hi);
	}
	return [lo, hi];
}

/** Percent mode: exactly 0–100% at 25% steps (spec §2). */
export const PERCENT_TICKS: Ticks = { min: 0, max: 100, step: 25, values: [0, 25, 50, 75, 100], decimals: 0 };

/**
 * Right-axis ticks for a dual chart: the same COUNT as the left axis so the
 * left axis's gridlines also land on every right tick (spec §2 "Dual axis").
 */
export function alignedTicks(lo: number, hi: number, count: number): Ticks {
	if (!(hi > lo)) [lo, hi] = flatDomain(lo);
	const intervals = Math.max(1, count - 1);
	const k0 = Math.floor(Math.log10((hi - lo) / intervals)) - 1;
	for (let k = k0; k < k0 + 8; k++) {
		for (const m of [1, 2, 2.5, 5]) {
			const step = Number((m * 10 ** k).toPrecision(12));
			const first = Math.floor(lo / step + 1e-9);
			if ((first + intervals) * step < hi - 1e-9) continue;
			const decimals = decimalsOf(step);
			const values = Array.from({ length: count }, (_, i) => roundTick((first + i) * step));
			return { min: values[0], max: values[count - 1], step, values, decimals };
		}
	}
	return niceTicks(lo, hi, count - 1);
}

/** Linear scale from a tick domain onto a pixel range (inverted for y). */
export function scale(ticks: Pick<Ticks, "min" | "max">, from: number, to: number) {
	const span = ticks.max - ticks.min || 1;
	return (value: number) => from + ((value - ticks.min) / span) * (to - from);
}

/** Crisp 1px lines: y = round(y) + 0.5 (spec §2 "Gridlines"). */
export const snap = (value: number) => Math.round(value) + 0.5;

// ---- number and unit format ------------------------------------------------

/** Steps below this print in scientific notation (R7): 1e-21 would otherwise
 * need 21 decimals, past Intl's 20-digit cap, and every tick read `0.000…`. */
const SCIENTIFIC_BELOW = 1e-6;

/**
 * Tick formatter: compact (12K, 1.5M) when the domain reaches |10 000|,
 * scientific for sub-micro steps, else standard with the step's decimals.
 *
 * Compact and scientific labels take the FEWEST decimals (0–3) that print
 * every tick EXACTLY (X3, then C1): one fixed decimal printed 10,050–10,300
 * as `10.1K` five times and 1,000,000–1,004,000 as `1M` five times. Merely
 * distinct was not enough (QA Q3): with step 2,500, 0 decimals gave six
 * distinct labels `0, 3K, 5K, 8K, 10K, 13K` that lie about evenly spaced
 * gridlines. Exactness is checked in the locale's own units (K, 万, लाख…)
 * without parsing: a tick is exact at `d` decimals when rounding to at most
 * `d` decimals prints the same as rounding to 20. When no `d` ≤ 3 is exact,
 * fall back to full grouped numbers, exact by construction of the nice step.
 */
export function tickFormatter(locale: string, ticks: Ticks, suffix = "") {
	const standard = new Intl.NumberFormat(locale, { minimumFractionDigits: ticks.decimals, maximumFractionDigits: ticks.decimals });
	const compact = Math.max(Math.abs(ticks.min), Math.abs(ticks.max)) >= 10_000;
	const scientific = !compact && ticks.step > 0 && ticks.step < SCIENTIFIC_BELOW;
	let format = standard;
	if (compact || scientific) {
		const notation = compact ? "compact" : "scientific";
		const full = new Intl.NumberFormat(locale, { notation, minimumFractionDigits: 0, maximumFractionDigits: 20 });
		for (let digits = 0; digits <= 3; digits++) {
			const atMost = new Intl.NumberFormat(locale, { notation, minimumFractionDigits: 0, maximumFractionDigits: digits });
			if (!ticks.values.every((v) => atMost.format(v) === full.format(v))) continue;
			const candidate = new Intl.NumberFormat(locale, { notation, minimumFractionDigits: digits, maximumFractionDigits: digits });
			const texts = ticks.values.map((v) => candidate.format(v));
			if (new Set(texts).size === texts.length) { format = candidate; break; }
		}
		// Sub-micro steps have no sane standard rendering (20+ zeros): keep
		// scientific, with as many decimals as each tick needs to stay exact.
		if (format === standard && scientific) format = full;
	}
	return (value: number) => `${format.format(value)}${suffix}`;
}

/** Tooltip/table value: full authored precision, grouping on, never compact. */
export function exactValue(locale: string, value: number): string {
	const digits = decimalsOf(value);
	return new Intl.NumberFormat(locale, { minimumFractionDigits: digits, maximumFractionDigits: digits }).format(value);
}

/**
 * Exact text of a SUM of authored values: rounded to the most decimals any
 * addend was written with, so 412.5 + 220.1 + … reads 910.8, not the binary
 * float 910.8000000000001 that decimalsOf would faithfully print.
 */
export function exactSum(locale: string, values: readonly number[]): string {
	const digits = Math.max(0, ...values.map(decimalsOf));
	const sum = Number(values.reduce((a, b) => a + b, 0).toFixed(digits));
	return new Intl.NumberFormat(locale, { minimumFractionDigits: digits, maximumFractionDigits: digits }).format(sum);
}

const TIGHT_UNITS = new Set(["%", "‰", "°", "°C", "°F"]);

/** Value + unit: no space before %, ‰, °, °C, °F; one space otherwise. */
export function withUnit(text: string, unit?: string): string {
	if (!unit) return text;
	return TIGHT_UNITS.has(unit) ? `${text}${unit}` : `${text} ${unit}`;
}

/** Share of a whole, one decimal (`38.2%`). */
export function shareText(locale: string, fraction: number): string {
	return new Intl.NumberFormat(locale, { style: "percent", minimumFractionDigits: 1, maximumFractionDigits: 1 }).format(fraction);
}

/**
 * Donut share (X9): whole percent everywhere a slice's share shows — ring,
 * outside labels, legend, "Also:" list, centre readout and tooltip — so the
 * three surfaces print the same number, and `<1%` for a share under 0.5%,
 * which whole-percent rounding would otherwise print as a misleading `0%`.
 */
export function pieShareText(locale: string, fraction: number): string {
	const format = new Intl.NumberFormat(locale, { style: "percent", maximumFractionDigits: 0 });
	return fraction > 0 && fraction < 0.005 ? `<${format.format(0.01)}` : format.format(fraction);
}

// ---- x labels ----------------------------------------------------------------

/** Width of rendered text at the chart label font. `style`, when passed, is
 * the inline-Markdown run the text paints in, so a measurer can pick the bold
 * or monospace face; a plain-text caller (tick numbers) omits it. */
export type Measure = (text: string, style?: InlineRun) => number;

/** Rendered width of styled label runs — the painted glyphs, never markers. */
export function runsWidth(runs: readonly InlineRun[], measure: Measure): number {
	return runs.reduce((total, run) => total + measure(run.text, run), 0);
}

/** Rendered plain text of runs (what the label paints, markers stripped). */
const runsText = (runs: readonly InlineRun[]) => runs.map((run) => run.text).join("");

/**
 * Axis text is the part before the first ` · ` (`Nov 24 · rollout` → `Nov 24`).
 * The separator is prose, so a ` · ` inside an inline span (`` `a · b` ``) is
 * content, not an annotation split.
 */
export function axisLabel(label: string): string {
	const cut = label.indexOf(" · ");
	if (cut === -1) return label;
	for (const token of inlineTokens(label)) {
		if (token.kind !== "text") continue;
		const at = token.text.indexOf(" · ");
		if (at !== -1) return label.slice(0, token.start + at);
	}
	return label;
}

/**
 * One drawn x label. `runs` are the painted runs (a truncated label ends in an
 * `…` run), `text` their rendered plain text. `x` is where the renderer puts
 * the label with `text-anchor = anchor`; `left`/`right` is its measured box at
 * that anchor.
 */
export type ShownLabel = {
	index: number;
	runs: readonly InlineRun[];
	text: string;
	anchor: "start" | "middle" | "end";
	x: number;
	left: number;
	right: number;
};

/** Minimum clear space between two shown x-label boxes (X2). */
export const LABEL_GAP = 4;

/**
 * Which x labels to draw, and where (spec §2 "X labels", tightened by X2).
 *
 * Every decision is made on each label's REAL box at its ACTUAL anchor:
 * start-anchored first label and end-anchored last label on line/scatter
 * (`edgeAnchored`), centred otherwise, centred boxes shifted inside `bounds`
 * so none hangs off the SVG. The round-1 version reasoned about the stride
 * with centred boxes only, so a start-anchored `Oct 25` ran into the next
 * label (QA Q1); this one checks every adjacent shown pair.
 *
 * Labels are inline-Markdown source: each is cut at the ` · ` annotation and
 * parsed into painted runs FIRST, and every width below is the rendered text
 * (markers stripped, run styles measured) — so `**Nov 24**` occupies exactly
 * the box its bold glyphs paint and a truncated label can never expose a
 * stray backtick (truncation drops painted glyphs, not source characters).
 *
 * - Stride: start at k = ceil((maxLabelW + 12) / slot); show 0, k, 2k… and
 *   always the last (dropping the one before it when they collide); if any
 *   adjacent pair is closer than LABEL_GAP, or a box leaves the bounds, try
 *   the next k. Middle labels therefore show whole or not at all.
 * - When no stride fits, only the first and last remain. The first keeps its
 *   full width (capped to the bounds) and the last is truncated with `…` to
 *   the space it actually has; if not even a one-glyph `X…` fits there, the
 *   first gives up that room. Labels never rotate.
 *
 * Guarantee: shown boxes are pairwise ≥ LABEL_GAP apart for any width, any
 * label length and n ≤ 32, provided the first and last anchors leave room for
 * two one-glyph truncations.
 *
 * @param labels    the payload's label source for each category (inline Markdown)
 * @param positions the x of each category's mark, in px
 * @param measure   text width in px at the label font — pass the renderer's
 *                  own measurer so the boxes here are the boxes on screen; it
 *                  receives each run's style so bold/code advance is real
 * @param bounds    the horizontal extent labels must stay inside (the SVG)
 */
export function thinLabels(
	labels: readonly string[],
	positions: readonly number[],
	slot: number,
	measure: Measure,
	edgeAnchored: boolean,
	bounds: readonly [number, number] = [-Infinity, Infinity],
): ShownLabel[] {
	const n = labels.length;
	if (n === 0) return [];
	const [lo, hi] = bounds;
	const runs = labels.map((label) => inlineRuns(axisLabel(label)));
	const widths = runs.map((labelRuns) => runsWidth(labelRuns, measure));
	const anchorOf = (i: number): ShownLabel["anchor"] =>
		!edgeAnchored || n === 1 ? "middle" : i === 0 ? "start" : i === n - 1 ? "end" : "middle";
	const place = (i: number, labelRuns: readonly InlineRun[], w: number): ShownLabel => {
		const anchor = anchorOf(i);
		let x = positions[i];
		let left = anchor === "start" ? x : anchor === "end" ? x - w : x - w / 2;
		if (anchor === "middle" && w <= hi - lo) {
			// Shift a centred box inside the bounds rather than clip it.
			const shift = Math.max(lo - left, Math.min(0, hi - (left + w)));
			left += shift;
			x += shift;
		}
		return { index: i, runs: labelRuns, text: runsText(labelRuns), anchor, x, left, right: left + w };
	};
	/** The label at `i`, truncated to at most `budget` px, placed at its anchor. */
	const fitTo = (i: number, budget: number): ShownLabel => {
		const cut = truncateRuns(runs[i], budget, measure);
		return place(i, cut, runsWidth(cut, measure));
	};
	const whole = (i: number) => place(i, runs[i], widths[i]);
	const clear = (a: ShownLabel, b: ShownLabel) => b.left - a.right >= LABEL_GAP - 1e-6;
	const inside = (label: ShownLabel) => label.left >= lo - 0.5 && label.right <= hi + 0.5;
	const withinBounds = (i: number) => (w: number) => inside(place(i, [], w));

	if (n === 1) return [fitTo(0, widthWhere(widths[0], withinBounds(0)))];

	const k0 = Math.max(1, Math.ceil((Math.max(...widths) + 12) / Math.max(slot, 1)));
	for (let k = k0; k < n - 1; k++) {
		const indices: number[] = [];
		for (let i = 0; i < n - 1; i += k) indices.push(i);
		const last = whole(n - 1);
		// The last always shows: drop the stride label just before it if they touch.
		if (indices.length > 1 && !clear(whole(indices[indices.length - 1]), last)) indices.pop();
		const shown = [...indices.map(whole), last];
		if (shown.every(inside) && shown.every((label, j) => j === 0 || clear(shown[j - 1], label))) return shown;
	}

	// Only the two ends are left. Keep the first whole (within the bounds) and
	// give the last whatever room remains: "the space it actually has".
	const lastMin = minimalWidth(runs[n - 1], widths[n - 1], measure);
	let first = fitTo(0, widthWhere(widths[0], withinBounds(0)));
	const lastFits = (w: number) => {
		const box = place(n - 1, [], w);
		return box.left - first.right >= LABEL_GAP && inside(box);
	};
	let room = widthWhere(widths[n - 1], lastFits);
	if (room < lastMin) {
		// Not even `X…` fits beside a whole first label: the first yields.
		const lastBox = place(n - 1, [], lastMin);
		first = fitTo(0, widthWhere(widths[0], (w) => withinBounds(0)(w) && lastBox.left - place(0, [], w).right >= LABEL_GAP));
		room = lastMin;
	}
	return [first, fitTo(n - 1, room)];
}

/** Widest w in [0, max] for which `ok(w)` holds (ok is monotone: true → false). */
function widthWhere(max: number, ok: (w: number) => boolean): number {
	if (ok(max)) return max;
	let a = 0;
	let b = max;
	for (let step = 0; step < 24; step++) {
		const mid = (a + b) / 2;
		if (ok(mid)) a = mid; else b = mid;
	}
	return a;
}

/** Narrowest truncation of a label: its first glyph and `…` (or itself). */
function minimalWidth(runs: readonly InlineRun[], width: number, measure: Measure): number {
	const first = runs[0];
	const chars = Array.from(runsText(runs));
	if (!first || chars.length <= 1) return width;
	return Math.min(width, measure(`${chars[0]}…`, first));
}

/**
 * Truncate styled label runs to `budget` px with a trailing ellipsis. Runs are
 * the RENDERED label (markers already stripped), so truncation drops painted
 * glyphs and can never split inline syntax or expose a stray backtick — and
 * each kept glyph carries its own bold/code style into the new `…`-terminated
 * run list. A budget too small for any glyph yields a bare `…`, never the
 * whole label: returning the full label there was how an over-long label
 * overlapped.
 */
export function truncateRuns(runs: readonly InlineRun[], budget: number, measure: Measure): InlineRun[] {
	if (runsWidth(runs, measure) <= budget) return [...runs];
	const glyphs: { ch: string; style: InlineRun }[] = [];
	for (const run of runs) {
		const style = { ...run };
		for (const ch of Array.from(run.text)) glyphs.push({ ch, style });
	}
	const prefix = (count: number): InlineRun[] => {
		const out: InlineRun[] = [];
		for (let i = 0; i < count; i++) {
			const { ch, style } = glyphs[i];
			const last = out[out.length - 1];
			const same = last && last.code === style.code && last.bold === style.bold
				&& last.em === style.em && last.del === style.del;
			if (same) last.text += ch;
			else out.push({ ...style, text: ch });
		}
		return out;
	};
	const ellipsis = measure("…");
	let lo = 0;
	let hi = glyphs.length;
	while (lo < hi) {
		const mid = Math.ceil((lo + hi) / 2);
		if (runsWidth(prefix(mid), measure) + ellipsis <= budget) lo = mid;
		else hi = mid - 1;
	}
	return lo > 0 ? [...prefix(lo), { text: "…" }] : [{ text: "…" }];
}

/** Fallback text width when no canvas is available: 6.6 px per 12px char,
 * with the semibold (+3%) and monospace (+9%) advance a styled run paints. */
export const estimateWidth = (text: string, style?: InlineRun) =>
	Array.from(text).length * 6.6 * (style?.bold ? 1.03 : 1) * (style?.code ? 1.09 : 1);

// ---- donut -------------------------------------------------------------------

export type Slice = {
	label: string;
	value: number;
	/** Position in the authored data, -1 for the folded "Other" slice. */
	source: number;
	/** Authored rows folded into "Other", largest first. */
	folded?: { label: string; value: number }[];
};

/**
 * Sort slices by value descending and, past 7, keep the largest 6 and fold
 * the rest into one "Other" slice, always last (spec §3 "Fold"). The data
 * table keeps every authored row; only the drawing folds.
 */
export function foldSlices(data: readonly (readonly [string, number])[]): Slice[] {
	const sorted = data
		.map(([label, value], source) => ({ label, value, source }))
		.sort((a, b) => b.value - a.value || a.source - b.source);
	if (sorted.length <= 7) return sorted;
	const kept = sorted.slice(0, 6);
	const rest = sorted.slice(6);
	return [...kept, {
		label: "",
		value: rest.reduce((sum, { value }) => sum + value, 0),
		source: -1,
		folded: rest.map(({ label, value }) => ({ label, value })),
	}];
}

/** Labels on one side of the donut, relaxed apart to ≥ `gap` px (spec §3). */
export function relaxLabels(ys: readonly number[], gap: number, top: number, bottom: number): number[] {
	const order = ys.map((y, i) => [y, i] as const).sort((a, b) => a[0] - b[0]);
	const placed = order.map(([y]) => y);
	for (let i = 1; i < placed.length; i++) placed[i] = Math.max(placed[i], placed[i - 1] + gap);
	const overflow = placed.length ? placed[placed.length - 1] - bottom : 0;
	if (overflow > 0) {
		placed[placed.length - 1] -= overflow;
		for (let i = placed.length - 2; i >= 0; i--) placed[i] = Math.min(placed[i], placed[i + 1] - gap);
	}
	for (let i = 0; i < placed.length; i++) placed[i] = Math.max(placed[i], top + i * gap);
	const out = new Array<number>(ys.length);
	order.forEach(([, index], i) => { out[index] = placed[i]; });
	return out;
}

/** WCAG contrast of black or white text on `#rrggbb`, whichever is higher. */
export function bestTextOn(hex: string): { color: "#000" | "#FFF"; ratio: number } | null {
	const match = /^#?([0-9a-f]{6})$/i.exec(hex.trim());
	if (!match) return null;
	const n = Number.parseInt(match[1], 16);
	const lum = [(n >> 16) & 255, (n >> 8) & 255, n & 255]
		.map((v) => v / 255)
		.map((c) => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4));
	const y = 0.2126 * lum[0] + 0.7152 * lum[1] + 0.0722 * lum[2];
	const black = (y + 0.05) / 0.05;
	const white = 1.05 / (y + 0.05);
	return black >= white ? { color: "#000", ratio: black } : { color: "#FFF", ratio: white };
}

/** Next index for ←/→/↑/↓/Home/End over `count` items, clamped (spec §5). */
export function stepIndex(key: string, index: number, count: number): number | null {
	switch (key) {
		case "ArrowRight": case "ArrowDown": return Math.min(count - 1, index + 1);
		case "ArrowLeft": case "ArrowUp": return Math.max(0, index - 1);
		case "Home": return 0;
		case "End": return count - 1;
		default: return null;
	}
}
