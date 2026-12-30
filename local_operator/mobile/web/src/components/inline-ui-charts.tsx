/**
 * Per-type geometry for the inline `lop-ui` charts on the relay page.
 *
 * Each chart computes its layout at the MEASURED width (inline-chart spec §1:
 * the SVG is drawn at its real pixel size, never a fixed viewBox stretched
 * with preserveAspectRatio) and hands four answers to `ChartSurface`: what is
 * under a point, what a mark says, where it sits and how it is drawn. The
 * shared interaction, tooltip and "Chart data" disclosure live in
 * `inline-chart-frame.tsx`; the scale/tick/label rules in
 * `lib/chart-geometry.ts`.
 *
 * Why this replaced the previous renderer: a 320×100 viewBox stretched to the
 * column made axes wrong and the plot squat, the pie was 96px with its values
 * in rows beside it, and slice colours were the accent plus semantic roles
 * that are near-identical hues on most themes. All three are what the
 * operator reported.
 */
import { useId, useLayoutEffect, useMemo, useRef, useState } from "react";
import type { CategoryChart, Heatmap, Scatter } from "../inline-ui-parts";
import type { InlineSeries } from "../inline-series";
import {
	MARGIN, NARROW_BELOW, PERCENT_TICKS, type Measure, type Ticks, alignedTicks, axisLabel, bestTextOn, donutDiameter,
	exactSum, exactValue, foldSlices, niceTicks, pieShareText, plotHeight, relaxLabels, runsWidth, scale, shareText, snap, thinLabels,
	tickFormatter, tickTarget, truncateRuns, valueDomain, withUnit,
} from "../lib/chart-geometry";
import { inlineRuns, type InlineRun } from "../lib/inline-markdown";
import { messageRuntime, useLocaleSnapshot } from "../store";
import { InlineMarkdown, InlineSvgRuns, inlinePlainText } from "./markdown";
import {
	type Anchor, ChartBlock, ChartSurface, type DataTable, FILL, HIGHLIGHT_FILL, HIGHLIGHT_LABEL, HIGHLIGHT_STROKE,
	HIGHLIGHT_SWATCH, HIGHLIGHT_WEIGHT, HeaderRow, LegendItem, type Mark, OTHER_FILL, OTHER_SWATCH, STROKE, SWATCH, type Tip, type TipRow,
	dim, useMeasure,
} from "./inline-chart-frame";

const t = messageRuntime.t;
const position = (index: number, count: number, locale: string) => {
	const f = new Intl.NumberFormat(locale);
	return t("relay.chart.position", { index: f.format(index + 1), count: f.format(count) });
};
const join = (...parts: (string | undefined)[]) => parts.filter(Boolean).join(", ");
/** Painted runs of an author label, after the ` · ` annotation cut: the chart
 * labels are inline Markdown (same tokenizer and styling as the transcript),
 * and every width, truncation and box below operates on these rendered runs —
 * markers are syntax, never glyphs. */
const labelRuns = (label: string): InlineRun[] => inlineRuns(axisLabel(label));
/** Plain rendered text (markers stripped) for live-region announcements. */
const plain = (text: string) => inlinePlainText(text);
/**
 * Hover preview for a mouse or pen only (U5). A finger's `pointerenter` fires
 * on touch-down, before the browser knows it is a tap or a scroll, so a press
 * that starts a scroll flashed the slice preview; the plot has followed the
 * same rule since X7. For touch the tap's `click` pins instead.
 */
const mouseOnly = (event: { pointerType: string }, run: () => void) => {
	if (event.pointerType !== "touch") run();
};

// ---- shared SVG pieces --------------------------------------------------------

/** A bar rect with radius-3 corners on the end AWAY from zero (spec §1). */
function barPath(x: number, w: number, from: number, to: number, horizontal = false, radius = 3): string {
	const length = Math.abs(to - from);
	const r = Math.min(radius, length, w / 2);
	if (horizontal) {
		// x axis is the value; `x`/`w` are the row's y and thickness.
		const [y, h] = [x, w];
		if (to >= from) return `M${from},${y}H${to - r}Q${to},${y} ${to},${y + r}V${y + h - r}Q${to},${y + h} ${to - r},${y + h}H${from}Z`;
		return `M${from},${y}H${to + r}Q${to},${y} ${to},${y + r}V${y + h - r}Q${to},${y + h} ${to + r},${y + h}H${from}Z`;
	}
	if (to <= from) return `M${x},${from}V${to + r}Q${x},${to} ${x + r},${to}H${x + w - r}Q${x + w},${to} ${x + w},${to + r}V${from}Z`;
	return `M${x},${from}V${to - r}Q${x},${to} ${x + r},${to}H${x + w - r}Q${x + w},${to} ${x + w},${to - r}V${from}Z`;
}

/** Horizontal gridlines and the y tick column (spec §2: no spine, no tick marks). */
function YAxis({ ticks, y, left, right, format, side = "left", grid = true }: {
	ticks: Ticks; y: (v: number) => number; left: number; right: number;
	format: (v: number) => string; side?: "left" | "right"; grid?: boolean;
}) {
	return <g>
		{/* Keyed by index (X11): sub-1e-20 or otherwise degenerate tick sets
			can repeat a value, and React drops duplicate keys' siblings. */}
		{ticks.values.map((v, i) => (
			<g key={i}>
				{grid && <line x1={left} x2={right} y1={snap(y(v))} y2={snap(y(v))} strokeWidth={1}
					className={v === 0 && ticks.min < 0 ? "stroke-hairline-strong" : "stroke-hairline"} />}
				<text x={side === "left" ? left - 8 : right + 8} y={y(v)} dominantBaseline="central"
					textAnchor={side === "left" ? "end" : "start"} className="fill-ink-muted text-meta tabular-nums">{format(v)}</text>
			</g>
		))}
	</g>;
}

/** Thinned category labels under the plot (spec §2 "X labels"). */
function XLabels({ labels, xs, slot, measure, edge, top, width, highlighted }: {
	labels: readonly string[]; xs: readonly number[]; slot: number; measure: Measure;
	edge: boolean; top: number; width: number; highlighted?: ReadonlySet<number>;
}) {
	// thinLabels places every label (x already shifted inside the SVG), from
	// the same measurer that sized it, so the drawn boxes are the checked ones.
	// `runs` are the painted runs (markers stripped, truncation run-safe).
	return <g>
		{thinLabels(labels, xs, slot, measure, edge, [0, width]).map(({ index, runs, anchor, x }) => (
			<text key={index} data-x-label={index} x={x} y={top + 18} textAnchor={anchor}
				data-highlighted={highlighted?.has(index) ? "" : undefined}
				className={`${highlighted?.has(index) ? `fill-ink ${HIGHLIGHT_LABEL}` : "fill-ink-muted"} text-meta`}>
				<InlineSvgRuns runs={runs} />
			</text>
		))}
	</g>;
}

/** Left margin = widest measured tick label + 8, minimum 28 (spec §1). */
const gutter = (widths: readonly number[]) =>
	Math.max(28, Math.ceil(Math.max(0, ...widths)) + 8);

// ---- cartesian: line, bar, histogram, series --------------------------------

type Series = { label: string; values: number[]; right?: boolean };
type Cartesian = {
	kind: string;
	title: string;
	unit?: string;
	rightUnit?: string;
	labels: string[];
	series: Series[];
	mode: "line" | "bar" | "grouped" | "stacked" | "percent" | "dual";
	tableId: string;
	width: number;
	highlight?: readonly string[];
	highlightSeries?: readonly string[];
};

function CartesianChart(props: Cartesian) {
	const { kind, title, unit, rightUnit, labels, series, mode, tableId, width, highlight, highlightSeries } = props;
	const { uiLocale: locale } = useLocaleSnapshot();
	const probe = useRef<HTMLDivElement>(null);
	const measure = useMeasure(probe, width);
	const n = labels.length;
	const lineLike = mode === "line" || mode === "dual";
	// Mode flags hoisted out of JSX: bar stacks share the gap/rounding rules.
	const stacks = mode === "stacked" || mode === "percent";
	const percent = mode === "percent";
	const plotH = plotHeight(width);
	const target = tickTarget(plotH);

	const [legendActive, setLegend] = useState<number | null>(null);
	const model = useMemo(() => {
		// Stack offsets (stacked/percent) or plain values (others), per category.
		const segments = labels.map((_, c) => {
			const total = series.reduce((sum, s) => sum + Math.abs(s.values[c]), 0) || 1;
			let pos = 0;
			let neg = 0;
			return series.map((s) => {
				const raw = s.values[c];
				const v = mode === "percent" ? (raw / total) * 100 : raw;
				if (mode !== "stacked" && mode !== "percent") return { from: 0, to: v };
				const from = v < 0 ? neg : pos;
				if (v < 0) neg += v; else pos += v;
				return { from, to: from + v };
			});
		});
		const left = series.filter((s) => !s.right);
		const right = series.filter((s) => s.right);
		const leftValues = mode === "stacked"
			? segments.flatMap((segs) => segs.flatMap(({ from, to }) => [from, to]))
			: left.flatMap((s) => s.values);
		const yTicks = mode === "percent" ? PERCENT_TICKS
			: niceTicks(...valueDomain(leftValues, lineLike ? "line" : "bar"), target);
		const rTicks = right.length
			? alignedTicks(...valueDomain(right.flatMap((s) => s.values), "line"), yTicks.values.length)
			: null;
		return { segments, yTicks, rTicks };
	}, [labels, series, mode, lineLike, target]);

	const { segments, yTicks, rTicks } = model;
	// Highlight emphasis: category labels select columns, `highlightSeries`
	// selects series; when both are present only their intersection lights up.
	const highlightLabels = useMemo(() => new Set(highlight ?? []), [highlight]);
	const highlightSeriesSet = useMemo(() => new Set(highlightSeries ?? []), [highlightSeries]);
	const hasHighlight = highlightLabels.size > 0 || highlightSeriesSet.size > 0;
	const markHighlighted = (c: number, s: number) => hasHighlight &&
		(highlightLabels.size === 0 || highlightLabels.has(labels[c])) &&
		(highlightSeriesSet.size === 0 || highlightSeriesSet.has(series[s].label));
	const categoryHighlighted = (c: number) => highlightLabels.size > 0 && highlightLabels.has(labels[c]);
	const seriesHighlighted = (s: number) => highlightSeriesSet.size > 0 && highlightSeriesSet.has(series[s].label);
	const yFormat = tickFormatter(locale, yTicks, mode === "percent" ? "%" : "");
	const rFormat = rTicks ? tickFormatter(locale, rTicks) : null;
	const left = gutter(yTicks.values.map((v) => measure(yFormat(v))));
	const right = rTicks && rFormat ? gutter(rTicks.values.map((v) => measure(rFormat(v)))) : MARGIN.right;
	const plotW = Math.max(40, width - left - right);
	const top = MARGIN.top;
	const bottom = top + plotH;
	const height = bottom + MARGIN.bottom;
	const y = scale(yTicks, bottom, top);
	const yR = rTicks ? scale(rTicks, bottom, top) : y;
	const yOf = (s: number) => (series[s].right ? yR : y);

	// Lines span the plot edge to edge; bars sit in equal slots (spec §5 hit model).
	const slot = lineLike ? (n > 1 ? plotW / (n - 1) : plotW) : plotW / n;
	const xs = labels.map((_, c) => (lineLike ? (n > 1 ? left + c * slot : left + plotW / 2) : left + slot * (c + 0.5)));
	const band = slot * 0.7;
	const grouped = mode === "grouped";
	const m = series.length;
	const barW = grouped ? Math.min(48, (band - 2 * (m - 1)) / m) : Math.min(48, band);
	const groupW = grouped ? barW * m + 2 * (m - 1) : barW;
	const barX = (c: number, s: number) => xs[c] - groupW / 2 + (grouped ? s * (barW + 2) : 0);

	const column = (x: number) => {
		if (n === 1) return 0;
		const c = lineLike ? Math.round((x - left) / slot) : Math.floor((x - left) / slot);
		return Math.max(0, Math.min(n - 1, c));
	};
	const hit = (x: number, py: number): Mark | null => {
		const c = column(x);
		if (lineLike) {
			// The column picks the category; the series is the line nearest the
			// pointer, so hover and ↑/↓ address the same (c, s) (review R1).
			let best = 0;
			for (let s = 1; s < m; s++) {
				if (Math.abs(yOf(s)(series[s].values[c]) - py) < Math.abs(yOf(best)(series[best].values[c]) - py)) best = s;
			}
			return { c, s: best };
		}
		if (grouped) {
			let best = 0;
			for (let s = 1; s < m; s++) if (Math.abs(barX(c, s) + barW / 2 - x) < Math.abs(barX(c, best) + barW / 2 - x)) best = s;
			return { c, s: best };
		}
		if (m === 1) return { c, s: 0 };
		// Stacked: the segment under the pointer, else the nearest one.
		let best = 0;
		let distance = Infinity;
		segments[c].forEach(({ from, to }, s) => {
			const [a, b] = [y(from), y(to)].sort((p, q) => p - q);
			const d = py < a ? a - py : py > b ? py - b : 0;
			if (d < distance) { distance = d; best = s; }
		});
		return { c, s: best };
	};

	const valueText = (s: number, c: number) => {
		const u = series[s].right ? rightUnit : unit;
		return withUnit(exactValue(locale, series[s].values[c]), u);
	};
	const tip = (mark: Mark): { tip: Tip; anchor: Anchor } => {
		const { c, s } = mark;
		const single = m === 1;
		const rows: TipRow[] = series.map((_, i) => ({
			swatch: SWATCH[i], label: single ? undefined : seriesName(i),
			value: valueText(i, c),
			highlight: markHighlighted(c, i),
		}));
		const notes: string[] = [];
		// A share of a stack that mixes signs is a share of nothing: Refunds
		// −18 next to a Total of 52 read "20.5% of total" over the gross sum
		// (X6, design D2). Stacked keeps Total and drops the share then; a
		// same-sign stack keeps both.
		const mixed = series.some((ser) => ser.values[c] > 0) && series.some((ser) => ser.values[c] < 0);
		if (mode === "percent" || (mode === "stacked" && !mixed)) {
			const sum = series.reduce((acc, ser) => acc + Math.abs(ser.values[c]), 0) || 1;
			notes.push(t("relay.chart.share", { share: shareText(locale, Math.abs(series[s].values[c]) / sum) }));
		}
		if (mode === "stacked") rows.push({ label: t("relay.chart.total"), value: withUnit(exactSum(locale, series.map((ser) => ser.values[c])), unit) });
		let anchor: Anchor;
		if (lineLike) {
			const ys = series.map((_, i) => yOf(i)(series[i].values[c]));
			anchor = { x: xs[c], y: Math.min(...ys), below: Math.max(...ys) };
		} else if (mode === "stacked" || mode === "percent") {
			// Anchor at the HOVERED segment, not the stack (X4): a percent column
			// always reaches the plot top, so the stack anchor always flipped the
			// tooltip below the plot, over the x labels (QA Q2).
			const { from, to } = segments[c][s];
			anchor = { x: xs[c], y: Math.min(y(from), y(to)), below: Math.max(y(from), y(to)) };
		} else {
			const { to } = segments[c][s];
			anchor = { x: barX(c, s) + barW / 2, y: Math.min(y(0), y(to)), below: Math.max(y(0), y(to)) };
		}
		return { tip: { heading: labels[c], rows, notes }, anchor };
	};
	const seriesName = (s: number) => (series[s].right ? t("relay.chart.right_axis", { label: series[s].label }) : series[s].label);
	// The visible label renders markdown; the live-region announcement is a
	// plain-text a11y name, so its markers are stripped.
	const announce = ({ c, s }: Mark) => join(
		plain(labels[c]),
		m > 1 ? (series[s].right ? t("relay.chart.right_axis", { label: plain(series[s].label) }) : plain(series[s].label)) : undefined,
		plain(valueText(s, c)), position(c, n, locale),
	);

	const legend = m > 1 && <>{series.map((ser, i) => {
		const on = seriesHighlighted(i);
		return (
			<LegendItem key={i} swatch={on ? HIGHLIGHT_SWATCH : SWATCH[i]} stroke={on ? HIGHLIGHT_STROKE : STROKE[i]} dashed={ser.right}
				highlighted={on}
				label={seriesName(i)}
				onEnter={() => setLegend(i)} onLeave={() => setLegend(null)} active={legendActive === null ? undefined : legendActive === i} />
		);
	})}</>;
	return (
		<div ref={probe} className="text-meta">
			<ChartSurface title={title} tableId={tableId} width={width} height={height} kind={kind}
				columns={n} rows={m} scrub={lineLike} plotBottom={bottom}
				hit={hit} tip={tip} announce={announce}
				header={<HeaderRow start={percent ? undefined : unit} end={rightUnit}>{legend}</HeaderRow>}>
				{(active) => {
					const focusSeries = legendActive ?? (active && !lineLike ? active.s : null);
					return <>
						<YAxis ticks={yTicks} y={y} left={left} right={left + plotW} format={yFormat} />
						{rTicks && rFormat && <YAxis ticks={rTicks} y={yR} left={left} right={left + plotW} format={rFormat} side="right" grid={false} />}
						{lineLike && active && <line x1={snap(xs[active.c])} x2={snap(xs[active.c])} y1={top} y2={bottom} strokeWidth={1} className="stroke-hairline-strong" />}
						{lineLike ? series.map((ser, s) => {
							const yy = yOf(s);
							const points = ser.values.map((v, c) => `${xs[c]},${yy(v)}`).join(" ");
							const seriesOn = seriesHighlighted(s);
							const faded = (legendActive !== null && legendActive !== s) || (highlightSeriesSet.size > 0 && !seriesOn);
							return <g key={s} className={dim(faded)} data-highlighted={seriesOn ? "" : undefined}>
								{n > 1 && <polyline points={points} strokeWidth={2} strokeLinejoin="round" strokeLinecap="round"
									strokeDasharray={ser.right ? "6 4" : undefined}
									className={`fill-none ${seriesOn ? HIGHLIGHT_STROKE : STROKE[s]}`} />}
								{(n <= 12 || n === 1) && ser.values.map((v, c) => {
									const hl = markHighlighted(c, s);
									return <circle key={c} cx={xs[c]} cy={yy(v)} r={n === 1 ? 4 : hl ? 3.5 : 2.5}
										data-highlighted={hl ? "" : undefined}
										className={`${hl ? HIGHLIGHT_FILL : FILL[s]} ${dim(hasHighlight && !hl)}`} />;
								})}
								{/* Every series gets the r4 hover dot; the active series (↑/↓) a larger ring. */}
								{active && <circle cx={xs[active.c]} cy={yy(ser.values[active.c])} r={m > 1 && active.s === s ? 5.5 : 4} strokeWidth={2}
									data-active-series={m > 1 && active.s === s ? "" : undefined}
									data-highlighted={markHighlighted(active.c, s) ? "" : undefined}
									className={`${markHighlighted(active.c, s) ? HIGHLIGHT_FILL : FILL[s]} stroke-canvas`} />}
							</g>;
						}) : segments.map((segs, c) => segs.map(({ from, to }, s) => {
							if (from === to) return null;
							// Stacked segments: a real 1px gap in geometry, never a ground-coloured
							// stroke (spec §1 — a canvas stroke would show as a line on glass).
							let a = y(from);
							const b = y(to);
							if (stacks && from !== 0) a += b < a ? -1 : 1;
							const hl = markHighlighted(c, s);
							const faded = (focusSeries !== null && (legendActive !== null ? focusSeries !== s : !(active && active.c === c && active.s === s)))
								|| (hasHighlight && !hl);
							// Only a stack's outermost segment carries the rounded end; inner
							// joins stay square so the stack reads as one bar.
							const outer = !stacks
								|| segs.slice(s + 1).every((next) => next.from === next.to || Math.sign(next.to - next.from) !== Math.sign(to - from));
							return <path key={`${c}-${s}`} d={barPath(barX(c, s), barW, a, b, false, outer ? 3 : 0)}
								data-highlighted={hl ? "" : undefined}
								className={`${hl ? HIGHLIGHT_FILL : FILL[s]} ${dim(faded)}`} />;
						}))}
						<XLabels labels={labels} xs={xs} slot={slot} measure={measure} edge={lineLike} top={bottom} width={width}
							highlighted={new Set(labels.flatMap((_, c) => (categoryHighlighted(c) ? [c] : [])))} />
					</>;
				}}
			</ChartSurface>
		</div>
	);
}

// ---- horizontal bars ------------------------------------------------------------

/**
 * Spec §1: horizontal when n > 12, any label > 12 chars, or on a narrow column
 * with n > 6 — long category names stay readable instead of thinned away.
 */
export function useHorizontal(data: readonly (readonly [string, number])[], width: number) {
	const n = data.length;
	// Rendered length: markup is syntax, not category text.
	return n > 12 || data.some(([label]) => Array.from(inlinePlainText(axisLabel(label))).length > 12) || (width < NARROW_BELOW && n > 6);
}

function HorizontalBars({ value, tableId, width }: { value: CategoryChart; tableId: string; width: number }) {
	const { uiLocale: locale } = useLocaleSnapshot();
	const probe = useRef<HTMLDivElement>(null);
	const measure = useMeasure(probe, width);
	const { data, unit, title, highlight } = value;
	const n = data.length;
	const highlightLabels = new Set(highlight ?? []);
	const hasHighlight = highlightLabels.size > 0;
	const labelW = Math.min(Math.round(width * 0.4), Math.max(28, ...data.map(([l]) => Math.ceil(runsWidth(labelRuns(l), measure)))) + 8);
	const plotW = Math.max(40, width - labelW - MARGIN.right);
	// Value ticks: the §2 rule with the target taken from the plot WIDTH, one
	// tick per ~96px, 3–6 — the spec gives no horizontal target, and this is
	// the desktop's density, so both surfaces agree at one width (design D5).
	const ticks = niceTicks(...valueDomain(data.map(([, v]) => v), "bar"), Math.min(6, Math.max(3, Math.floor(plotW / 96))));
	const format = tickFormatter(locale, ticks);
	const x = scale(ticks, labelW, labelW + plotW);
	const rowsH = n * 28;
	const height = rowsH + MARGIN.bottom;
	const rowY = (c: number) => c * 28 + 6;
	const hit = (_: number, py: number): Mark | null => ({ c: Math.max(0, Math.min(n - 1, Math.floor(py / 28))), s: 0 });
	const valueText = (c: number) => withUnit(exactValue(locale, data[c][1]), unit);
	const rowHighlighted = (c: number) => hasHighlight && highlightLabels.has(data[c][0]);
	const tip = ({ c }: Mark) => ({
		tip: { heading: data[c][0], rows: [{ value: valueText(c), highlight: rowHighlighted(c) }] },
		anchor: { x: Math.max(x(0), x(data[c][1])), y: rowY(c), below: rowY(c) + 16 },
	});
	return (
		<div ref={probe} className="text-meta">
			<ChartSurface title={title} tableId={tableId} width={width} height={height} plotBottom={rowsH} kind="bar" columns={n} rows={1}
				hit={hit} tip={tip} announce={({ c }) => join(plain(data[c][0]), plain(valueText(c)), position(c, n, locale))}
				header={<HeaderRow end={unit} />}>
				{(active) => <>
					{ticks.values.map((v, i) => <g key={i}>
						<line y1={0} y2={rowsH} x1={snap(x(v))} x2={snap(x(v))} strokeWidth={1} className={v === 0 && ticks.min < 0 ? "stroke-hairline-strong" : "stroke-hairline"} />
						<text x={x(v)} y={rowsH + 18} textAnchor="middle" className="fill-ink-muted text-meta tabular-nums">{format(v)}</text>
					</g>)}
					{data.map(([label, v], c) => {
						const hl = rowHighlighted(c);
						return <g key={c} data-highlighted={hl ? "" : undefined}>
							<text x={labelW - 8} y={rowY(c) + 8} dominantBaseline="central" textAnchor="end"
								data-highlighted={hl ? "" : undefined}
								className={`fill-ink-muted text-meta${hl ? ` ${HIGHLIGHT_LABEL}` : ""}`}>
								<InlineSvgRuns runs={truncateRuns(labelRuns(label), labelW - 8, measure)} />
							</text>
							{v !== 0 && <path d={barPath(rowY(c), 16, x(0), x(v), true)}
								data-highlighted={hl ? "" : undefined}
								className={`${hl ? HIGHLIGHT_FILL : "fill-chart-1"} ${dim((Boolean(active) && active?.c !== c) || (hasHighlight && !hl))}`} />}
						</g>;
					})}
				</>}
			</ChartSurface>
		</div>
	);
}

// ---- scatter --------------------------------------------------------------------

function ScatterChart({ value, tableId, width }: { value: Scatter; tableId: string; width: number }) {
	const { uiLocale: locale } = useLocaleSnapshot();
	const probe = useRef<HTMLDivElement>(null);
	const measure = useMeasure(probe, width);
	// Callouts paint HIGHLIGHT_LABEL (HIGHLIGHT_WEIGHT) while the probe is
	// regular weight: a semibold name is ~2–4% wider, so placement boxes must
	// be sized from the semibold measure or the glyphs overrun them.
	const calloutMeasure = useMeasure(probe, width, HIGHLIGHT_WEIGHT);
	const { data, xLabel, yLabel, title, highlight } = value;
	const highlightPairs = highlight ?? [];
	const hasHighlight = highlightPairs.length > 0;
	const pointHighlighted = (i: number) => highlightPairs.some(([hx, hy]) => hx === data[i][0] && hy === data[i][1]);
	// Keyboard order is left-to-right; the table keeps the authored order.
	const order = useMemo(() => data.map((_, i) => i).sort((a, b) => data[a][0] - data[b][0] || data[a][1] - data[b][1]), [data]);
	const plotH = plotHeight(width);
	const yTicks = niceTicks(...valueDomain(data.map(([, v]) => v), "line"), tickTarget(plotH));
	const yFormat = tickFormatter(locale, yTicks);
	const left = gutter(yTicks.values.map((v) => measure(yFormat(v))));
	const plotW = Math.max(40, width - left - MARGIN.right);
	const xTicks = niceTicks(...valueDomain(data.map(([v]) => v), "line"), tickTarget(plotW));
	const xFormat = tickFormatter(locale, xTicks);
	const top = MARGIN.top;
	const bottom = top + plotH;
	const x = scale(xTicks, left, left + plotW);
	const y = scale(yTicks, bottom, top);
	const hit = (px: number, py: number): Mark | null => {
		let best: Mark | null = null;
		let distance = 24; // spec §5: nearest point within 24px
		order.forEach((i, c) => {
			const d = Math.hypot(x(data[i][0]) - px, y(data[i][1]) - py);
			if (d <= distance) { distance = d; best = { c, s: 0 }; }
		});
		return best;
	};
	const pointName = (i: number) => value.labels?.[i];
	const axisLine = (label: string, value: number) =>
		t("relay.chart.axis_value", { label, value: exactValue(locale, value) });
	const lines = (i: number) => [
		{ value: axisLine(xLabel, data[i][0]), highlight: pointHighlighted(i) },
		{ value: axisLine(yLabel, data[i][1]), highlight: pointHighlighted(i) },
	];
	const tip = ({ c }: Mark) => {
		const i = order[c];
		return { tip: { heading: pointName(i), rows: lines(i) }, anchor: { x: x(data[i][0]), y: y(data[i][1]) - 6, below: y(data[i][1]) + 6 } };
	};
	const xs = xTicks.values.map(x);
	// On-plot names for highlighted points (Pareto frontier, outliers): ink
	// emphasis + bold, never colour alone. Plain text only: an HTML <bdi>
	// inside an SVG <text> paints nothing.
	//
	// Placement (design D1): every candidate baseline is clamped inside the
	// plot BEFORE it is compared with earlier callouts, so two names at the
	// top/bottom edge can never clamp onto the same overprinted line. When a
	// clamp blocks movement the search continues the opposite direction, and
	// when a side runs out of free rows it flips to the other side of the
	// point; every box stays inside the plot horizontally too.
	const plotRight = left + plotW;
	const CALLOUT_STEP = 15; // one 12px label row plus a 1px gap
	const minY = top + 11; // baseline floor: the ascender stays inside the plot
	const maxY = bottom - 4; // baseline ceiling: the descender stays inside the plot
	const clampY = (v: number) => Math.max(minY, Math.min(maxY, v));
	const rows = Math.max(1, Math.ceil((maxY - minY) / CALLOUT_STEP));
	const placed: { x0: number; x1: number; y: number }[] = [];
	const callouts: { i: number; text: string; runs: InlineRun[]; x: number; y: number; anchor: "start" | "end" }[] = [];
	order.forEach((i) => {
		const name = pointName(i);
		if (!name || !pointHighlighted(i)) return;
		let runs = inlineRuns(name);
		const px = x(data[i][0]);
		// A highlighted name wider than the whole plot cannot fit anywhere inside
		// the SVG: truncate its painted runs to the plot width first, so the box
		// below always clamps inside [left, plotRight] and glyphs never clip off
		// the right edge (D2, 390px phone).
		if (runsWidth(runs, calloutMeasure) > plotW) runs = truncateRuns(runs, plotW, calloutMeasure);
		const w = runsWidth(runs, calloutMeasure);
		// Right of the point unless the name would leave the plot (the
		// desktop's right-edge flip); the other side is the fallback when the
		// preferred side has no free row.
		const sides: ("start" | "end")[] = px + 9 + w > plotRight ? ["end", "start"] : ["start", "end"];
		const boxOf = (anchor: "start" | "end") => {
			const raw = anchor === "end" ? px - 8 - w : px + 8;
			// Clamp the box inside [left, plotRight] so no name leaves the SVG.
			const x0 = Math.max(left, Math.min(raw, Math.max(left, plotRight - w)));
			return { x0, x1: x0 + w, tx: anchor === "end" ? x0 + w : x0 };
		};
		// Candidate baselines: the clamped anchor row first, then rows below
		// and above it, each clamped BEFORE the collision test. Walking both
		// directions means an edge clamp never traps a label on an occupied
		// row (no room below → try above, and the reverse).
		const y0 = clampY(y(data[i][1]) - 9);
		const candidates: number[] = [y0];
		for (let k = 1; k <= rows; k++) {
			for (const c of [clampY(y0 + k * CALLOUT_STEP), clampY(y0 - k * CALLOUT_STEP)]) {
				if (!candidates.includes(c)) candidates.push(c);
			}
		}
		let spot: { anchor: "start" | "end"; x0: number; x1: number; tx: number; y: number } | null = null;
		for (const anchor of sides) {
			const box = boxOf(anchor);
			const y = candidates.find((cy) => !placed.some((p) => Math.abs(p.y - cy) < 14 && box.x0 < p.x1 && box.x1 > p.x0));
			if (y !== undefined) { spot = { anchor, ...box, y }; break; }
		}
		// Every highlighted point fits (≤ 8 labels, ≥ 11 rows per side at the
		// 180px phone plot); this fallback only keeps the name inside the plot.
		const chosen = spot ?? { anchor: sides[0], ...boxOf(sides[0]), y: y0 };
		placed.push({ x0: chosen.x0, x1: chosen.x1, y: chosen.y });
		callouts.push({ i, text: runs.map((run) => run.text).join(""), runs, x: chosen.tx, y: chosen.y, anchor: chosen.anchor });
	});
	return (
		<div ref={probe} className="text-meta">
			<ChartSurface title={title} tableId={tableId} width={width} height={bottom + MARGIN.bottom} plotBottom={bottom} kind="scatter"
				columns={data.length} rows={1} hit={hit} tip={tip}
				announce={({ c }) => {
					const i = order[c];
					return join(
						plain(pointName(i) ?? ""),
						plain(axisLine(xLabel, data[i][0])), plain(axisLine(yLabel, data[i][1])),
						position(c, data.length, locale),
					);
				}}
				header={<HeaderRow start={yLabel} end={xLabel} />}>
				{(active) => <>
					<YAxis ticks={yTicks} y={y} left={left} right={left + plotW} format={yFormat} />
					{xs.map((px, i) => <line key={i} x1={snap(px)} x2={snap(px)} y1={top} y2={bottom} strokeWidth={1} className="stroke-hairline" />)}
					<XLabels labels={xTicks.values.map(xFormat)} xs={xs} slot={plotW / Math.max(1, xs.length - 1)} measure={measure} edge top={bottom} width={width} />
					{order.map((i, c) => {
						const on = active?.c === c;
						const hl = pointHighlighted(i);
						return <g key={i}>
							<circle cx={x(data[i][0])} cy={y(data[i][1])} r={on ? 6 : hl ? 5 : 4} fillOpacity={0.85}
								data-highlighted={hl ? "" : undefined}
								className={`${hl ? HIGHLIGHT_FILL : "fill-chart-1"} ${dim((Boolean(active) && !on) || (hasHighlight && !hl))}`} />
						</g>;
					})}
					{callouts.map((callout) => (
						<text key={`callout-${callout.i}`} data-scatter-callout={callout.text} x={callout.x} y={callout.y} textAnchor={callout.anchor}
							className={`fill-ink text-meta ${HIGHLIGHT_LABEL} pointer-events-none`}><InlineSvgRuns runs={callout.runs} /></text>
					))}
				</>}
			</ChartSurface>
		</div>
	);
}

// ---- donut ----------------------------------------------------------------------

/** Resolved slot colours, re-read when the theme attribute changes. */
function useSlotColors(ref: React.RefObject<HTMLElement | null>) {
	const [colors, setColors] = useState<string[]>([]);
	useLayoutEffect(() => {
		const read = () => {
			const node = ref.current;
			if (!node) return;
			const style = getComputedStyle(node);
			const next = FILL.map((_, i) => style.getPropertyValue(`--lo-chart-${i + 1}`).trim());
			setColors((prev) => (prev.join() === next.join() ? prev : next));
		};
		read();
		if (typeof MutationObserver === "undefined") return;
		const observer = new MutationObserver(read);
		observer.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme", "class"] });
		return () => observer.disconnect();
	}, [ref]);
	return colors;
}

/** A ring sector with a constant 1.5px angular gap (geometry, not a stroke). */
function sector(cx: number, cy: number, R: number, r: number, a0: number, a1: number, whole: boolean): string {
	const point = (radius: number, angle: number) => `${cx + radius * Math.sin(angle)},${cy - radius * Math.cos(angle)}`;
	if (whole) {
		return `M${point(R, 0)}A${R},${R} 0 1 1 ${point(R, Math.PI)}A${R},${R} 0 1 1 ${point(R, 0)}Z`
			+ `M${point(r, 0)}A${r},${r} 0 1 0 ${point(r, Math.PI)}A${r},${r} 0 1 0 ${point(r, 0)}Z`;
	}
	const gapR = 0.75 / R;
	const gapr = 0.75 / r;
	const [o0, o1] = [a0 + gapR, Math.max(a0 + gapR, a1 - gapR)];
	const [i0, i1] = [a0 + gapr, Math.max(a0 + gapr, a1 - gapr)];
	const large = (end: number, start: number) => (end - start > Math.PI ? 1 : 0);
	return `M${point(R, o0)}A${R},${R} 0 ${large(o1, o0)} 1 ${point(R, o1)}L${point(r, i1)}A${r},${r} 0 ${large(i1, i0)} 0 ${point(r, i0)}Z`;
}

function DonutChart({ value, tableId, width }: { value: CategoryChart; tableId: string; width: number }) {
	const { uiLocale: locale } = useLocaleSnapshot();
	const probe = useRef<HTMLDivElement>(null);
	const measure = useMeasure(probe, width);
	const colors = useSlotColors(probe);
	const { data, unit, title, highlight } = value;
	const slices = useMemo(() => foldSlices(data), [data]);
	const highlightLabels = useMemo(() => new Set(highlight ?? []), [highlight]);
	const hasHighlight = highlightLabels.size > 0;
	const sliceHighlighted = (i: number) => {
		if (!hasHighlight) return false;
		const slice = slices[i];
		return slice.source === -1
			? Boolean(slice.folded?.some(({ label }) => highlightLabels.has(label)))
			: highlightLabels.has(slice.label);
	};
	const total = data.reduce((sum, [, v]) => sum + v, 0);
	const wide = width >= NARROW_BELOW;
	const D = donutDiameter(width);
	const R = D / 2;
	const r = R * 0.6;
	const height = D + 24;
	const cx = width / 2;
	const cy = height / 2;
	const labelOf = (i: number) => (slices[i].source === -1
		? t("relay.chart.other", { count: new Intl.NumberFormat(locale).format(slices[i].folded!.length) })
		: slices[i].label);
	// Painted runs of a slice label: author labels are inline Markdown, the
	// folded "Other (n)" is localized chrome and stays plain text.
	const labelRunsOf = (i: number): InlineRun[] =>
		slices[i].source === -1 ? [{ text: labelOf(i) }] : inlineRuns(labelOf(i));
	const fill = (i: number) => (sliceHighlighted(i) ? HIGHLIGHT_FILL : slices[i].source === -1 ? OTHER_FILL : FILL[i]);
	const swatch = (i: number) => (sliceHighlighted(i) ? HIGHLIGHT_SWATCH : slices[i].source === -1 ? OTHER_SWATCH : SWATCH[i]);
	const fraction = (i: number) => slices[i].value / total;
	// One share text everywhere on the donut (X9): ring, labels, legend,
	// "Also:", centre readout, tooltip and announcement.
	const pct = (i: number) => pieShareText(locale, fraction(i));
	const valueText = (i: number) => withUnit(slices[i].folded
		? exactSum(locale, slices[i].folded!.map(({ value: v }) => v))
		: exactValue(locale, slices[i].value), unit);

	const angles = useMemo(() => {
		let at = 0;
		return slices.map((s) => {
			const from = at;
			at += (s.value / total) * 2 * Math.PI;
			return [from, at] as const;
		});
	}, [slices, total]);
	const mid = (i: number) => (angles[i][0] + angles[i][1]) / 2;

	const hit = (px: number, py: number): Mark | null => {
		const dx = px - cx;
		const dy = py - cy;
		const dist = Math.hypot(dx, dy);
		if (dist < r - 4 || dist > R + 8) return null;
		const angle = (Math.atan2(dx, -dy) + 2 * Math.PI) % (2 * Math.PI);
		const c = angles.findIndex(([a, b]) => angle >= a && angle < b);
		return c === -1 ? null : { c, s: 0 };
	};
	const tipFor = (i: number): Tip => {
		const folded = slices[i].folded;
		const notes = [t("relay.chart.share", { share: pct(i) })];
		const rows: TipRow[] = [{ swatch: swatch(i), value: valueText(i), highlight: sliceHighlighted(i) }];
		if (folded) {
			// "Other" lists what it folded (≤ 8, then "+n more"; spec §3 "Fold").
			for (const item of folded.slice(0, 8)) rows.push({ label: item.label, value: withUnit(exactValue(locale, item.value), unit), highlight: highlightLabels.has(item.label) });
			if (folded.length > 8) notes.push(t("relay.chart.more", { count: new Intl.NumberFormat(locale).format(folded.length - 8) }));
		}
		return { heading: labelOf(i), rows, notes };
	};
	// Narrow/touch: no floating tooltip — the centre readout IS the tooltip,
	// so a finger never covers it (spec §3/§5).
	// Wide: beside the ring on the slice's side, centred on the slice's height
	// (X5). Round 1 anchored above the slice and flipped DOWN at the top edge,
	// so a top-half slice's tooltip covered the ring and the centre readout
	// (design D1). The side edge is R + 8 from the centre, outside the ring.
	const tip = ({ c }: Mark) => {
		if (!wide) return null;
		const a = mid(c);
		const right = Math.sin(a) >= 0;
		const anchor: Anchor = { x: cx + (right ? R + 8 : -(R + 8)), y: cy - R * Math.cos(a), side: right ? "right" : "left" };
		return { tip: tipFor(c), anchor };
	};

	// Outside labels on wide columns for slices ≥ 3% (spec §3), relaxed apart.
	const outside = useMemo(() => {
		if (!wide) return [];
		const items = slices.map((_, i) => i).filter((i) => fraction(i) >= 0.03);
		const placed: { i: number; y: number; right: boolean }[] = [];
		for (const right of [false, true]) {
			const list = items.filter((i) => (Math.sin(mid(i)) >= 0) === right);
			const ys = relaxLabels(list.map((i) => cy - (R + 16) * Math.cos(mid(i))), 18, 8, height - 8);
			list.forEach((i, k) => placed.push({ i, y: ys[k], right }));
		}
		return placed;
	}, [wide, slices, angles, R, cy, height]);
	const small = wide ? slices.map((_, i) => i).filter((i) => fraction(i) < 0.03) : [];
	// "Also: {items}" with each item hoverable: split the translated sentence
	// at a sentinel so the locale decides where the list sits in it.
	const alsoParts = t("relay.chart.also", { items: "\u0000" }).split("\u0000");

	const readout = (active: Mark | null) => {
		// The composed value carries the authored unit (`100 \`kg\``), so it is
		// parsed into painted runs like every other label; only the localized
		// chrome ("Total") and the percent stay plain text runs.
		const lines: InlineRun[][] = active
			? [labelRunsOf(active.c), inlineRuns(valueText(active.c)), [{ text: pct(active.c) }]]
			: [[{ text: t("relay.chart.total") }], inlineRuns(withUnit(exactSum(locale, data.map(([, v]) => v)), unit))];
		const maxW = r * 1.6;
		const start = cy - ((lines.length - 1) * 16) / 2;
		const activeHighlighted = active ? sliceHighlighted(active.c) : false;
		return lines.map((line, k) => (
			<text key={k} x={cx} y={start + k * 16} textAnchor="middle" dominantBaseline="central"
				className={`text-meta tabular-nums ${k === 1 ? "fill-ink font-semibold" : k === 0 && activeHighlighted ? `fill-ink ${HIGHLIGHT_LABEL}` : "fill-ink-muted"}`}>
				<InlineSvgRuns runs={truncateRuns(line, maxW, measure)} />
			</text>
		));
	};
	const announce = ({ c }: Mark) => join(plain(labelOf(c)), plain(valueText(c)), pct(c), position(c, slices.length, locale));

	return (
		<div ref={probe} className="text-meta">
			<ChartSurface title={title} tableId={tableId} width={width} height={height} kind="pie" columns={slices.length} rows={1}
				hit={hit} tip={tip} announce={announce}
				after={(active, { hover, toggle }) => <>
					{!wide && (
						// Narrow legend: 2-column grid, rows interactive (spec §3 "Narrow").
						// A tap (click) pins the slice into the centre readout (U2): at
						// 180px a 1% slice is a ~5px arc, so on a phone the legend is the
						// only way to reach it; hover alone never fires for a finger.
						<div className="mt-1 grid grid-cols-2 gap-x-4">
							{slices.map((_, i) => {
								const hl = sliceHighlighted(i);
								return (
									<div key={i} data-pie-legend={i} data-highlighted={hl ? "" : undefined}
										className={`flex min-w-0 cursor-pointer items-center gap-1.5 py-1 ${dim((Boolean(active) && active?.c !== i) || (hasHighlight && !hl))}`}
										onPointerEnter={(e) => mouseOnly(e, () => hover({ c: i, s: 0 }))} onPointerLeave={() => hover(null)} onClick={() => toggle({ c: i, s: 0 })}>
										<span aria-hidden="true" className={`size-2.5 shrink-0 rounded-[2px] ${swatch(i)}`} />
										<span className={`min-w-0 truncate text-ink${hl ? ` ${HIGHLIGHT_LABEL}` : ""}`}><bdi>{slices[i].source === -1 ? labelOf(i) : <InlineMarkdown text={labelOf(i)} />}</bdi></span>
										<span className="ms-auto text-ink-muted tabular-nums">{pct(i)}</span>
									</div>
								);
							})}
						</div>
					)}
					{small.length > 0 && (
						<div className="mt-2 text-ink-muted">
							{alsoParts[0]}
							{small.map((i, k) => (
								<span key={i} data-pie-also={i} data-highlighted={sliceHighlighted(i) ? "" : undefined}
									className={`cursor-pointer py-[5px]${sliceHighlighted(i) ? ` ${HIGHLIGHT_LABEL}` : ""}`}
									onPointerEnter={(e) => mouseOnly(e, () => hover({ c: i, s: 0 }))} onPointerLeave={() => hover(null)}
									onClick={() => toggle({ c: i, s: 0 })}>
									<bdi>{slices[i].source === -1 ? labelOf(i) : <InlineMarkdown text={labelOf(i)} />}</bdi> {pct(i)}{k < small.length - 1 ? ", " : ""}
								</span>
							))}
							{alsoParts[1]}
						</div>
					)}
				</>}>
				{(active, { hover }) => <>
					{slices.map((_, i) => (
						<path key={i} d={sector(cx, cy, R, r, angles[i][0], angles[i][1], slices.length === 1)} fillRule="evenodd"
							data-highlighted={sliceHighlighted(i) ? "" : undefined}
							className={`${fill(i)} ${dim((Boolean(active) && active?.c !== i) || (hasHighlight && !sliceHighlighted(i)))}`} />
					))}
					{!wide && slices.map((_, i) => {
						// In-ring % only where black or white text reaches 4.5:1 on the slot.
						if (fraction(i) < 0.08 || slices[i].source === -1) return null;
						const hl = sliceHighlighted(i);
						const best = bestTextOn(colors[i] ?? "");
						if (!hl && (!best || best.ratio < 4.5)) return null;
						const a = mid(i);
						const rr = (R + r) / 2;
						return <text key={`p${i}`} x={cx + rr * Math.sin(a)} y={cy - rr * Math.cos(a)} textAnchor="middle" dominantBaseline="central"
							fill={hl ? undefined : best!.color}
							className={`text-meta font-semibold tabular-nums ${hl ? "fill-canvas" : ""} ${dim((Boolean(active) && active?.c !== i) || (hasHighlight && !hl))}`}>
							{pct(i)}
						</text>;
					})}
					{outside.map(({ i, y: ly, right }) => {
						const a = mid(i);
						const sx = cx + (R + 4) * Math.sin(a);
						const sy = cy - (R + 4) * Math.cos(a);
						const ex = cx + (R + 16) * Math.sin(a);
						const tx = ex + (right ? 12 : -12);
						const room = right ? width - tx - 4 : tx - 4;
						const pctText = pct(i);
						const label = truncateRuns(labelRunsOf(i), room - measure(pctText) - 8, measure);
						const hl = sliceHighlighted(i);
						return <g key={`l${i}`} data-highlighted={hl ? "" : undefined}
							className={dim((Boolean(active) && active?.c !== i) || (hasHighlight && !hl))}
							onPointerEnter={() => hover({ c: i, s: 0 })}>
							<polyline points={`${sx},${sy} ${ex},${ly} ${tx},${ly}`} strokeWidth={1} strokeOpacity={0.6} className="fill-none stroke-ink-muted" />
							<text x={tx + (right ? 4 : -4)} y={ly} dominantBaseline="central" textAnchor={right ? "start" : "end"} className="text-meta">
								<tspan className={`fill-ink${hl ? ` ${HIGHLIGHT_LABEL}` : ""}`}><InlineSvgRuns runs={label} /></tspan><tspan className="fill-ink-muted" dx={6}>{pctText}</tspan>
							</text>
						</g>;
					})}
					{readout(active)}
				</>}
			</ChartSurface>
		</div>
	);
}

// ---- heatmap ----------------------------------------------------------------------

function HeatmapChart({ value, tableId, width }: { value: Heatmap; tableId: string; width: number }) {
	const { uiLocale: locale } = useLocaleSnapshot();
	const probe = useRef<HTMLDivElement>(null);
	const measure = useMeasure(probe, width);
	// Highlighted rows paint font-semibold (HIGHLIGHT_LABEL), so their gutter and
	// truncation measure in that same 600 face — otherwise a highlighted row
	// that owns the gutter overruns the SVG edge by the semibold extra advance.
	const highlightMeasure = useMeasure(probe, width, HIGHLIGHT_WEIGHT);
	const hatch = `lo-hatch-${useId().replace(/[^a-zA-Z0-9]/g, "")}`;
	const { columns, rowLabels, rows, unit, title, highlight } = value;
	const highlightLabels = new Set(highlight ?? []);
	const highlightCols = new Set(value.highlightColumns ?? []);
	const hasHighlight = highlightLabels.size > 0 || highlightCols.size > 0;
	const rowHighlighted = (s: number) => hasHighlight && highlightLabels.size > 0 && highlightLabels.has(rowLabels[s]);
	const colHighlighted = (c: number) => highlightCols.has(columns[c]);
	const numbers = rows.flat().filter((v): v is number => v !== null);
	const lo = numbers.length ? Math.min(...numbers) : 0;
	const hi = numbers.length ? Math.max(...numbers) : 0;
	const rowH = width >= NARROW_BELOW ? 28 : 24;
	const rowRuns = rowLabels.map(labelRuns);
	const rowMeasure = (s: number) => (rowHighlighted(s) ? highlightMeasure : measure);
	const left = Math.min(Math.round(width * 0.4), gutter(rowRuns.map((runs, s) => runsWidth(runs, rowMeasure(s)))));
	const cellW = Math.max(4, (width - left) / columns.length);
	const gridH = rows.length * rowH;
	const height = gridH + MARGIN.bottom;
	// Sequential fill (spec §4): color-mix(in oklab, accent t%, surface),
	// t = FLOOR + (100 − FLOOR) × fraction. The spec's floor of 12 left the
	// lowest cell at 1.08:1 against the ground (oneLight), indistinguishable
	// from empty ground and from the no-data hatch (X10). 28 is the floor the
	// desktop (#2137) and native apps use, so a heatmap reads the same on every
	// surface. Over the relay's 31 themes the lowest cell's minimum is 1.35:1
	// against canvas (oneLight: #B4CCF7 on #EAEAEA, measured from the computed
	// fill in QA round 2) and ≥ 1.44:1 against surface; the top end is unchanged.
	const FLOOR = 28;
	const mix = (tt: number) => `color-mix(in oklab, var(--lo-accent) ${tt}%, var(--lo-surface))`;
	const fraction = (v: number) => (hi === lo ? 1 : (v - lo) / (hi - lo));
	const hit = (px: number, py: number): Mark | null => {
		if (px < left) return null;
		const c = Math.min(columns.length - 1, Math.floor((px - left) / cellW));
		const s = Math.min(rows.length - 1, Math.floor(py / rowH));
		return s < 0 ? null : { c, s };
	};
	const cellText = (c: number, s: number) => {
		const v = rows[s][c];
		return v === null ? t("relay.chart.no_data") : withUnit(exactValue(locale, v), unit);
	};
	const tip = ({ c, s }: Mark) => ({
		tip: { heading: columns[c], rows: [{ label: rowLabels[s], value: cellText(c, s), highlight: rowHighlighted(s) || colHighlighted(c) }] },
		anchor: { x: left + cellW * (c + 0.5), y: s * rowH, below: (s + 1) * rowH },
	});
	const legend = numbers.length > 0 && (
		<span className="ms-auto inline-flex items-center gap-2 tabular-nums">
			<bdi><InlineMarkdown text={withUnit(exactValue(locale, lo), unit)} /></bdi>
			<span aria-hidden="true" className="inline-block h-2 w-30 rounded-full" style={{ backgroundImage: `linear-gradient(to right, ${mix(FLOOR)}, ${mix(100)})` }} />
			<bdi><InlineMarkdown text={withUnit(exactValue(locale, hi), unit)} /></bdi>
		</span>
	);
	const xs = columns.map((_, c) => left + cellW * (c + 0.5));
	return (
		<div ref={probe} className="text-meta">
			<ChartSurface title={title} tableId={tableId} width={width} height={height} plotBottom={gridH} kind="heatmap" columns={columns.length} rows={rows.length}
				hit={hit} tip={tip}
				announce={({ c, s }) => join(plain(rowLabels[s]), plain(columns[c]), plain(cellText(c, s)), position(s * columns.length + c, rows.length * columns.length, locale))}
				header={<HeaderRow>{legend}</HeaderRow>}>
				{(active) => <>
					<defs>
						<pattern id={hatch} width={4} height={4} patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
							<line x1={0} y1={0} x2={0} y2={4} strokeWidth={1} className="stroke-hairline-strong" />
						</pattern>
					</defs>
					{rowLabels.map((_, s) => {
						const hl = rowHighlighted(s);
						return (
							<text key={s} x={left - 8} y={s * rowH + rowH / 2} textAnchor="end" dominantBaseline="central"
								data-highlighted={hl ? "" : undefined}
								className={`${hl ? "fill-ink" : "fill-ink-muted"} text-meta${hl ? ` ${HIGHLIGHT_LABEL}` : ""}`}>
								<InlineSvgRuns runs={truncateRuns(rowRuns[s], left - 8, rowMeasure(s))} />
							</text>
						);
					})}
					{rows.map((row, s) => {
						const rHl = rowHighlighted(s);
						return row.map((v, c) => {
							const hl = rHl || colHighlighted(c);
							return (
								<rect key={`${s}-${c}`} x={left + c * cellW + 1} y={s * rowH + 1} width={cellW - 2} height={rowH - 2} rx={3}
									fill={v === null ? `url(#${hatch})` : undefined} style={v === null ? undefined : { fill: mix(FLOOR + (100 - FLOOR) * fraction(v)) }}
									data-highlighted={hl ? "" : undefined}
									className={`${hl ? "stroke-ink stroke-2" : ""} ${dim((Boolean(active) && !(active?.c === c && active?.s === s)) || (hasHighlight && !hl))}`} />
							);
						});
					})}
					<XLabels labels={columns} xs={xs} slot={cellW} measure={measure} edge={false} top={gridH - 0} width={width} highlighted={new Set(columns.map((_, c) => (colHighlighted(c) ? c : -1)).filter((c) => c >= 0))} />
				</>}
			</ChartSurface>
		</div>
	);
}

// ---- entry points -------------------------------------------------------------------

const header = (unit?: string) => unit ?? "";

/** Category charts: line, bar (vertical or horizontal), histogram, pie. */
export function CategoryPlot({ value }: { value: CategoryChart }) {
	const { uiLocale: locale } = useLocaleSnapshot();
	const highlightLabels = new Set(value.highlight ?? []);
	const table: DataTable = {
		columns: [header(value.unit)],
		rows: value.data.map(([label, v]) => ({
			label, cells: [exactValue(locale, v)],
			...(highlightLabels.has(label) ? { highlight: true } : {}),
		})),
	};
	return <ChartBlock title={value.title} table={table}>
		{({ width, tableId }) => <CategoryBody value={value} width={width} tableId={tableId} />}
	</ChartBlock>;
}

function CategoryBody({ value, width, tableId }: { value: CategoryChart; width: number; tableId: string }) {
	const horizontal = useHorizontal(value.data, width);
	const labels = useMemo(() => value.data.map(([label]) => label), [value.data]);
	const series = useMemo(() => [{ label: value.title, values: value.data.map(([, v]) => v) }], [value]);
	if (value.type === "pie") return <DonutChart value={value} tableId={tableId} width={width} />;
	if (value.type === "bar" && horizontal) return <HorizontalBars value={value} tableId={tableId} width={width} />;
	return <CartesianChart kind={value.type} title={value.title} unit={value.unit} labels={labels} series={series}
		mode={value.type === "line" ? "line" : "bar"} tableId={tableId} width={width}
		highlight={value.highlight} />;
}

export function ScatterPlot({ value }: { value: Scatter }) {
	const { uiLocale: locale } = useLocaleSnapshot();
	const highlightPairs = value.highlight ?? [];
	const table: DataTable = {
		...(value.labels ? { corner: value.title } : {}),
		columns: [value.xLabel, value.yLabel],
		rows: value.data.map(([a, b], i) => ({
			...(value.labels ? { label: value.labels[i] } : {}),
			cells: [exactValue(locale, a), exactValue(locale, b)],
			...(highlightPairs.some(([hx, hy]) => hx === a && hy === b) ? { highlight: true } : {}),
		})),
	};
	return <ChartBlock title={value.title} table={table}>
		{({ width, tableId }) => <ScatterChart value={value} tableId={tableId} width={width} />}
	</ChartBlock>;
}

export function HeatmapPlot({ value }: { value: Heatmap }) {
	const { uiLocale: locale } = useLocaleSnapshot();
	const highlightLabels = new Set(value.highlight ?? []);
	const highlightCols = new Set(value.highlightColumns ?? []);
	const table: DataTable = {
		corner: value.unit,
		columns: value.columns,
		highlightColumns: value.columns.map((c) => highlightCols.has(c)),
		// An empty cell is "no value", not zero: left blank in the table.
		rows: value.rows.map((row, i) => ({
			label: value.rowLabels[i], cells: row.map((v) => (v === null ? "" : exactValue(locale, v))),
			...(highlightLabels.has(value.rowLabels[i]) || row.some((_, c) => highlightCols.has(value.columns[c])) ? { highlight: true } : {}),
		})),
	};
	return <ChartBlock title={value.title} table={table}>
		{({ width, tableId }) => <HeatmapChart value={value} tableId={tableId} width={width} />}
	</ChartBlock>;
}

export function SeriesPlot({ value }: { value: InlineSeries }) {
	const { uiLocale: locale } = useLocaleSnapshot();
	const dual = value.mode === "dual";
	const highlightLabels = new Set(value.highlight ?? []);
	const highlightSeries = new Set(value.highlightSeries ?? []);
	const table: DataTable = {
		columns: value.series.map(({ label, axis }) => {
			const u = dual ? (axis === "right" ? value.rightUnit : value.unit) : value.unit;
			return u ? `${label} (${u})` : label;
		}),
		highlightColumns: value.series.map(({ label }) => highlightSeries.has(label)),
		rows: value.labels.map((label, c) => ({
			label, cells: value.series.map(({ values }) => exactValue(locale, values[c])),
			...(highlightLabels.has(label) ? { highlight: true } : {}),
		})),
	};
	const series = useMemo(() => value.series.map(({ label, values, axis }) => ({ label, values, right: axis === "right" })), [value.series]);
	return <ChartBlock title={value.title} table={table}>
		{({ width, tableId }) => <CartesianChart kind={value.mode} title={value.title} unit={value.unit}
			rightUnit={dual ? value.rightUnit : undefined} labels={value.labels} series={series} mode={value.mode}
			highlight={value.highlight} highlightSeries={value.highlightSeries}
			tableId={tableId} width={width} />}
	</ChartBlock>;
}

