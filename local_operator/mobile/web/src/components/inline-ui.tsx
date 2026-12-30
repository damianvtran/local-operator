import { useContext, useEffect, useId, useMemo, useState } from "react";
import { ChecklistContext, checklistMarkers, type ChecklistMarker } from "../checklist";
import type { AssistantPart, ComputerSetupCard, InlineUi } from "../inline-ui-parts";
import { messageRuntime } from "../store";
import { CategoryPlot, HeatmapPlot, ScatterPlot, SeriesPlot } from "./inline-ui-charts";
import { InlineMarkdown, Markdown } from "./markdown";
import { InlineImageGrid } from "./inline-image-grid";
import { InlineTimeline } from "./inline-timeline";
import { ReplyPanel, replyKey } from "./inline-replies";

type Cell = string | number | null;

/** Sort affordance for a column header: always drawn (aria-hidden), accent ink
 * only on the active column. Three states mirror the button's cycle. */
function SortGlyph({ state }: { state: "asc" | "desc" | "none" }) {
	const d = state === "asc" ? "M6 9.5V3M6 3 3 6M6 3l3 3"
		: state === "desc" ? "M6 2.5V9M6 9 3 6M6 9l3-3"
			: "M4 3 1.75 5.25M4 3l2.25 2.25M4 3v6.5M8 9l-2.25-2.25M8 9l2.25-2.25M8 9V2.5";
	return (
		<svg aria-hidden="true" viewBox="0 0 12 12" className={`mt-[0.2em] size-3 shrink-0 ${state === "none" ? "text-ink-dim" : ""}`}>
			<path d={d} className="fill-none stroke-current" strokeWidth={1.5} strokeLinecap="round" strokeLinejoin="round" />
		</svg>
	);
}

/** Search icon for the toggle and the borderless search row. */
function SearchGlyph({ className }: { className: string }) {
	return (
		<svg aria-hidden="true" viewBox="0 0 12 12" className={className}>
			<circle cx={5} cy={5} r={3.25} className="fill-none stroke-current" strokeWidth={1.5} />
			<path d="m7.5 7.5 2.5 2.5" className="fill-none stroke-current" strokeWidth={1.5} strokeLinecap="round" />
		</svg>
	);
}

/** Plain data grids (`table`, `spreadsheet`); charts have their own block. */
function Preview({ title, columns, rows, highlight }: {
	title: string;
	columns: string[];
	rows: Cell[][];
	highlight?: string[];
}) {
	const captionId = useId();
	const searchId = useId();
	const wide = columns.length > 3;
	const [query, setQuery] = useState("");
	const [sort, setSort] = useState<{ col: number; desc: boolean } | null>(null);
	const [searchOpen, setSearchOpen] = useState(false);
	const [copyState, setCopyState] = useState<"idle" | "copied" | "failed">("idle");
	const cellClass = "px-2 py-1 align-top wrap-anywhere";
	const hlSet = new Set(highlight ?? []);
	const numeric = useMemo(
		() => columns.map((_, j) => rows.every((row) => row[j] === null || typeof row[j] === "number")),
		[columns, rows],
	);
	const shown = useMemo(() => {
		const q = query.trim().toLowerCase();
		const out = rows
			.map((row, original) => ({ row, original }))
			.filter(({ row }) => !q || row.some((cell) => cell !== null && String(cell).toLowerCase().includes(q)));
		if (sort) {
			const { col, desc } = sort;
			out.sort((a, b) => {
				const va = a.row[col];
				const vb = b.row[col];
				if (va === vb) return a.original - b.original;
				if (va === null) return 1;
				if (vb === null) return -1;
				const cmp = numeric[col] ? Number(va) - Number(vb) : String(va).localeCompare(String(vb), undefined, { numeric: true });
				return desc ? -cmp : cmp;
			});
		}
		return out.map(({ row }) => row);
	}, [rows, query, sort, numeric]);
	const searching = query.trim().length > 0;
	const closeSearch = () => {
		setSearchOpen(false);
		setQuery("");
	};
	// GFM table of the CURRENT visible rows (sorted/filtered order, authored
	// order when neither is active), with escaped pipes and numeric-column
	// alignment — the desktop export's exact shape.
	const copyMarkdown = async () => {
		const md = [
			`| ${columns.map((c) => c.replace(/\|/g, "\\|")).join(" | ")} |`,
			`| ${numeric.map((right) => (right ? "---:" : "---")).join(" | ")} |`,
			...shown.map((row) => `| ${row.map((cell) => String(cell ?? "").replace(/\|/g, "\\|")).join(" | ")} |`),
		].join("\n");
		try {
			await navigator.clipboard.writeText(md);
			setCopyState("copied");
		} catch {
			setCopyState("failed");
		}
		setTimeout(() => setCopyState("idle"), 2000);
	};
	const copyLabel = copyState === "copied"
		? messageRuntime.t("relay.diagram.copied")
		: copyState === "failed"
			? messageRuntime.t("relay.diagram.copy_failed")
			: messageRuntime.t("relay.asks.card.command.copy");
	return (
		<div className="min-w-0 rounded-md bg-surface text-body-sm text-ink" data-inline-grid="">
			<div className="flex items-center gap-1 px-2 pt-1">
				<span id={captionId} className="min-w-0 text-start font-medium wrap-anywhere">
					<bdi><InlineMarkdown text={title} /></bdi>
				</span>
				<span className="ms-auto flex shrink-0 items-center">
					{/* "Clear search" appears only while a query is active and
					    clears only the query (design D3): the sort owns its own
					    reset through the header's three-state cycle. */}
					{searching && (
						<button
							type="button"
							onClick={() => setQuery("")}
							className="min-h-11 shrink-0 rounded-sm px-1.5 text-ink-muted text-meta hover:text-ink focus-visible:outline-accent"
						>
							{messageRuntime.t("relay.chrome.list.clear_search")}
						</button>
					)}
					<button
						type="button"
						aria-expanded={searchOpen}
						aria-controls={searchId}
						aria-label={messageRuntime.t(searchOpen ? "relay.chrome.list.search_close" : "relay.chrome.list.search_open")}
						onClick={() => (searchOpen ? closeSearch() : setSearchOpen(true))}
						className="inline-flex min-h-11 min-w-11 shrink-0 items-center justify-center rounded-sm text-ink-muted hover:text-ink focus-visible:outline-accent"
					>
						<SearchGlyph className="size-4" />
					</button>
					<button
						type="button"
						onClick={() => void copyMarkdown()}
						aria-live="polite"
						className="min-h-11 shrink-0 rounded-sm px-2 text-ink-muted text-meta hover:text-ink focus-visible:outline-accent"
					>
						{copyLabel}
					</button>
				</span>
			</div>
			{/* Borderless search row: opens under the title and pushes the table
			    down, so the field never overlays a value. The ring sits on the
			    wrapper; the input itself is chrome-free (desktop pattern). */}
			{searchOpen && (
				<div id={searchId} className="flex min-w-0 items-center gap-2 px-3 py-1">
					<div className="flex min-h-11 min-w-0 flex-1 items-center gap-2 rounded-sm has-[:focus-visible]:outline-2 has-[:focus-visible]:outline-offset-2 has-[:focus-visible]:outline-accent">
						<SearchGlyph className="size-3.5 shrink-0 text-ink-dim" />
						<input
							autoFocus
							type="search"
							value={query}
							onChange={(e) => setQuery(e.target.value)}
							onKeyDown={(e) => {
								if (e.key === "Escape") {
									e.preventDefault();
									closeSearch();
								}
							}}
							aria-label={messageRuntime.t("relay.chrome.list.search_open")}
							placeholder={messageRuntime.t("relay.chrome.list.search_open")}
							className="min-h-11 min-w-0 flex-1 border-0 bg-transparent p-0 text-ink text-meta outline-none placeholder:text-ink-dim"
						/>
					</div>
					{searching && (
						<span aria-live="polite" className="shrink-0 text-ink-muted text-meta tabular-nums">
							{messageRuntime.t("relay.chart.position", { index: String(shown.length), count: String(rows.length) })}
						</span>
					)}
				</div>
			)}
			{/* Wide data grids scroll inside the transcript, including by keyboard. */}
			<div className={wide ? "overflow-x-auto rounded-md focus-visible:outline-accent" : undefined} {...(wide ? {
				role: "region", "aria-labelledby": captionId, tabIndex: 0,
			} : {})}>
				<table aria-labelledby={captionId} className="w-full table-fixed border-collapse" style={wide ? { minWidth: `${columns.length * 5}rem` } : undefined}>
					{columns.some(Boolean) && (
						<thead className="text-ink-muted">
							<tr>
								{columns.map((label, i) => (
									<th key={i} scope="col" aria-sort={sort?.col === i ? (sort.desc ? "descending" : "ascending") : "none"} className={`${cellClass} font-medium ${numeric[i] ? "text-end" : "text-start"}`}>
										<button
											type="button"
											className={`flex min-h-11 w-full items-center font-medium hover:text-ink focus-visible:outline-accent ${numeric[i] ? "justify-end" : "justify-start"}`}
											onClick={() => setSort((prev) => (prev?.col === i ? (prev.desc ? null : { col: i, desc: true }) : { col: i, desc: false }))}
										>
											{/* The glyph aligns to the FIRST line of a wrapped header (D5), and the
											    label sits inside a button, so link syntax paints as styled text
											    instead of a nested anchor (D3). */}
											<span className="inline-flex min-w-0 max-w-full items-start gap-1">
												<bdi className="min-w-0"><InlineMarkdown text={label} links={false} /></bdi>
												<SortGlyph state={sort?.col === i ? (sort.desc ? "desc" : "asc") : "none"} />
											</span>
										</button>
									</th>
								))}
							</tr>
						</thead>
					)}
					<tbody>
						{shown.length === 0 && searching ? (
							<tr className="border-t border-hairline">
								<td colSpan={columns.length} className="px-2 py-3 text-center text-ink-muted">
									{messageRuntime.t("relay.chart.no_data")}
								</td>
							</tr>
						) : shown.map((row, i) => {
							// Desktop coerces the first column to text, so a numeric
							// key ("1", 1) highlights the same row it does there.
							const hl = row[0] !== null && hlSet.has(String(row[0]));
							return (
								<tr key={i} data-highlighted={hl ? "" : undefined} className={`border-t border-hairline ${hl ? "bg-accent-wash font-semibold text-ink" : ""}`}>
									{row.map((cell, j) => (
										<td key={j} className={`${cellClass} ${numeric[j] ? "text-end tabular-nums" : "text-start"} ${j === 0 ? (hl ? "font-semibold text-ink" : "font-medium") : ""}`}>
											{/* Row cells are inline Markdown like transcript table cells; the
											    sort, filter, highlight and copy paths above/below keep the
											    author's raw strings. */}
											<bdi>{cell === null ? null : <InlineMarkdown text={String(cell)} />}</bdi>
										</td>
									))}
								</tr>
							);
						})}
					</tbody>
				</table>
			</div>
		</div>
	);
}

/** Desktop-only Local Operator Computer setup notice on mobile web. */
function ComputerSetupNotice({ value }: { value: ComputerSetupCard }) {
	const titleId = useId();
	const [collapsed, setCollapsed] = useState(false);
	return (
		<section
			data-inline-card="computer_setup"
			aria-labelledby={titleId}
			className={`flex min-w-0 flex-col gap-1.5 rounded-md border border-hairline px-2.5 ${collapsed ? "" : "pb-2.5 "}text-start text-body-sm wrap-anywhere text-ink`}
		>
			<button
				type="button"
				className="flex min-h-11 items-center gap-2 text-start focus-visible:outline-accent"
				aria-expanded={!collapsed}
				onClick={() => setCollapsed(!collapsed)}
			>
				{/* Inherit section direction with explicit bidi isolation so an RTL heading
				    beginning with the Latin product name stays right-aligned and in RTL word order. */}
				<span
					id={titleId}
					className="min-w-0 flex-1 text-body font-medium [unicode-bidi:isolate]"
				>
					<InlineMarkdown text={value.title} links={false} />
				</span>
				<span aria-hidden className="text-ink-muted">{collapsed ? "▾" : "▴"}</span>
			</button>
			{!collapsed && (
				<>
					{value.description?.trim() && (
						<span className="text-ink-muted [unicode-bidi:isolate]">
							<InlineMarkdown text={value.description.trim()} />
						</span>
					)}
					<div className="flex flex-wrap items-center gap-2 text-meta text-ink-muted">
						{value.suggestedShortcut && (
							<kbd
								dir="ltr"
								className="rounded-xs border border-hairline px-1.5 py-0.5 font-mono text-ink"
							>
								{value.suggestedShortcut}
							</kbd>
						)}
						<span>{messageRuntime.t("relay.composer.inline_reply.desktop")}</span>
					</div>
				</>
			)}
		</section>
	);
}

function InlineUiPreview({ value, rowId, slot, sessionId }: { value: InlineUi; rowId: string; slot: number; sessionId?: string }) {
	const { title } = value;
	switch (value.type) {
		case "image_grid":
			return <InlineImageGrid value={value} sessionId={sessionId ?? ""} />;
		case "timeline":
			return <InlineTimeline value={value} />;
		case "actions":
		case "preferences": {
			const source = replyKey(rowId, slot, value);
			return <ReplyPanel key={source} source={source} card={value} />;
		}
		case "computer_setup":
			return <ComputerSetupNotice value={value} />;
		// Charts render through the interactive chart block (inline-chart spec):
		// hover/tap/keyboard give each mark's exact value and the full value
		// grid sits behind the collapsed "Chart data" disclosure.
		case "bar":
		case "line":
		case "pie":
		case "histogram":
			return <CategoryPlot value={value} />;
		case "scatter":
			return <ScatterPlot value={value} />;
		case "heatmap":
			return <HeatmapPlot value={value} />;
		case "series":
			return <SeriesPlot value={value} />;
		case "table":
		case "spreadsheet":
			return <Preview title={title} columns={value.columns} rows={value.rows} highlight={value.highlight} />;
	}
}

export function AssistantContent({ text, messageId, rowId = messageId, overlay, live = false, streaming = false, askChips = false, sessionChips = false, sessionId }: {
	messageId?: string;
	/** Identity for streamed sidecars; checklist toggles flush once settled. */
	rowId?: string;
	text: string;
	overlay?: readonly AssistantPart[];
	live?: boolean;
	/** True while the assistant message is still streaming; live task taps persist at settle. */
	streaming?: boolean;
	/** Chip ask ids in prose (`Markdown askChips`). Passed to EVERY prose
	 *  segment, so a reply that carries widgets chips its ask ids exactly like
	 *  a prose-only reply; widgets themselves never chip. */
	askChips?: boolean;
	/** Render `[Name](session://<id>)` mentions as interactive pills in prose. */
	sessionChips?: boolean;
	/** Session id for session-scoped lazy media routes (`image_grid` tiles). */
	sessionId?: string;
}) {
	// Widgets split the render, not the identity. Use the envelope's own prose
	// rather than the legacy fallback and retain one offset space across parts.
	const built = useMemo(() => {
		if (!messageId) return;
		const source = overlay?.length ? overlay.map(p => p.kind === "markdown" ? p.text : "").join("") : text;
		const markers = checklistMarkers(messageId, source, streaming);
		if (!markers.size) return;
		const positions = new Map<number, ChecklistMarker>();
		const list: ChecklistMarker[] = [];
		let start = 0;
		for (const [i, line] of source.split("\n").entries()) {
			const marker = markers.get(i);
			if (marker) {
				positions.set(start + line.indexOf("["), marker);
				list.push(marker);
			}
			start += line.length + 1;
		}
		return { positions, list };
	}, [text, messageId, overlay, streaming]);
	const tasks = built?.positions;
	const checklistStore = useContext(ChecklistContext);
	useEffect(() => {
		if (!messageId || !checklistStore || !built) return;
		checklistStore.setMarkers(messageId, built.list, streaming);
	}, [checklistStore, messageId, built, streaming]);
	// Only the authenticated renderer contract can create widgets. In its
	// absence the row is prose, including literal fences in older journals.
	if (!overlay?.length) return <Markdown tasks={tasks} text={text} live={live} askChips={askChips} sessionChips={sessionChips} />;
	let cursor = 0;
	const starts = overlay.map(part => {
		const start = cursor;
		if (part.kind === "markdown") cursor += part.text.length;
		return start;
	});
	let slot = 0;
	const lastProse = overlay.reduce((last, part, i) => (part.kind === "markdown" ? i : last), -1);
	return (
		<div className="flex min-w-0 flex-col gap-2">
			{/* Keep each prose segment's own append boundary; a widget is never a Markdown fade span. */}
			{overlay.map((part, i) => part.kind === "markdown"
				/* Only the last prose segment is still growing; pacing an earlier one
				   would reveal it in parallel with the segment being written. */
				? <Markdown key={`prose-${i}`} tasks={tasks} start={starts[i]} text={part.text} live={live && i === lastProse} askChips={askChips} sessionChips={sessionChips} />
				: <InlineUiPreview key={`preview-${i}`} rowId={rowId ?? ""} slot={slot++} value={part.value} sessionId={sessionId} />)}
		</div>
	);
}
