import { useId, useMemo, useState } from "react";
import { checklistMarkers, type ChecklistMarker } from "../checklist";
import type { AssistantPart, ComputerSetupCard, InlineUi } from "../inline-ui-parts";
import { messageRuntime } from "../store";
import { CategoryPlot, HeatmapPlot, ScatterPlot, SeriesPlot } from "./inline-ui-charts";
import { Markdown } from "./markdown";
import { ReplyPanel, replyKey } from "./inline-replies";

type Cell = string | number | null;

/** Plain data grids (`table`, `spreadsheet`); charts have their own block. */
function Preview({ title, columns, rows, highlight }: {
	title: string;
	columns: string[];
	rows: Cell[][];
	highlight?: string[];
}) {
	const captionId = useId();
	const wide = columns.length > 3;
	const [query, setQuery] = useState("");
	const [sort, setSort] = useState<{ col: number; desc: boolean } | null>(null);
	const [copied, setCopied] = useState(false);
	const cellClass = "px-2 py-1 text-start align-top wrap-anywhere";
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
	const copyMarkdown = async () => {
		const md = [
			`| ${columns.map((c) => c.replace(/\\|/g, "\\\\|")).join(" | ")} |`,
			`| ${columns.map(() => "---").join(" | ")} |`,
			...shown.map((row) => `| ${row.map((cell) => String(cell ?? "").replace(/\\|/g, "\\\\|")).join(" | ")} |`),
		].join("\\n");
		try {
			await navigator.clipboard.writeText(md);
			setCopied(true);
			setTimeout(() => setCopied(false), 2000);
		} catch {
			setCopied(false);
		}
	};
	return (
		<div className="min-w-0 rounded-md bg-surface text-body-sm text-ink" data-inline-grid="">
			<div className="flex flex-wrap items-center justify-between gap-2 px-2 pt-2 pb-1">
				<span id={captionId} className="text-start font-medium wrap-anywhere">
					<bdi>{title}</bdi>
				</span>
				<span className="ms-auto flex items-center gap-2">
					<input
						type="search"
						value={query}
						onChange={(e) => setQuery(e.target.value)}
						aria-label={messageRuntime.t("relay.chrome.list.search_open")}
						placeholder={messageRuntime.t("relay.chrome.list.search_open")}
						className="h-8 min-w-0 max-w-36 rounded-sm border border-hairline bg-canvas px-2 text-ink text-meta focus-visible:outline-accent"
					/>
					<button type="button" onClick={() => void copyMarkdown()} className="h-8 shrink-0 rounded-sm px-2 text-ink-muted text-meta hover:text-ink focus-visible:outline-accent">
						{copied ? messageRuntime.t("relay.diagram.copied") : messageRuntime.t("relay.asks.card.command.copy")}
					</button>
				</span>
			</div>
			{/* Wide data grids scroll inside the transcript, including by keyboard. */}
			<div className={wide ? "overflow-x-auto rounded-md focus-visible:outline-accent" : undefined} {...(wide ? {
				role: "region", "aria-labelledby": captionId, tabIndex: 0,
			} : {})}>
				<table aria-labelledby={captionId} className="w-full table-fixed border-collapse" style={wide ? { minWidth: `${columns.length * 5}rem` } : undefined}>
					{columns.some(Boolean) && (
						<thead className="text-ink-muted">
							<tr>
								{columns.map((label, i) => (
									<th key={i} scope="col" aria-sort={sort?.col === i ? (sort.desc ? "descending" : "ascending") : "none"} className={`${cellClass} font-medium`}>
										<button
											type="button"
											className={`min-h-8 w-full text-start ${numeric[i] ? "text-end" : "text-start"} hover:text-ink`}
											onClick={() => setSort((prev) => (prev?.col === i ? (prev.desc ? null : { col: i, desc: true }) : { col: i, desc: false }))}
										>
											<bdi>{label}</bdi>
											{sort?.col === i ? (sort.desc ? " ↓" : " ↑") : ""}
										</button>
									</th>
								))}
							</tr>
						</thead>
					)}
					<tbody>
						{shown.map((row, i) => {
							const hl = typeof row[0] === "string" && hlSet.has(row[0]);
							return (
								<tr key={i} data-highlighted={hl ? "" : undefined} className={`border-t border-hairline ${hl ? "font-semibold" : ""}`}>
									{row.map((cell, j) => (
										<td key={j} className={`${cellClass} ${j === 0 ? "font-medium" : "tabular-nums"} ${hl && j === 0 ? "text-ink" : ""}`}>
											<bdi>{cell}</bdi>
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
					{value.title}
				</span>
				<span aria-hidden className="text-ink-muted">{collapsed ? "▾" : "▴"}</span>
			</button>
			{!collapsed && (
				<>
					{value.description?.trim() && (
						<span className="text-ink-muted [unicode-bidi:isolate]">
							{value.description.trim()}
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

function InlineUiPreview({ value, rowId, slot }: { value: InlineUi; rowId: string; slot: number }) {
	const { title } = value;
	switch (value.type) {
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

export function AssistantContent({ text, messageId, rowId = messageId, overlay, live = false, askChips = false, sessionChips = false }: {
	messageId?: string;
	/** Identity for streamed sidecars; task markers still require a finalized message. */
	rowId?: string;
	text: string;
	overlay?: readonly AssistantPart[];
	live?: boolean;
	/** Chip ask ids in prose (`Markdown askChips`). Passed to EVERY prose
	 *  segment, so a reply that carries widgets chips its ask ids exactly like
	 *  a prose-only reply; widgets themselves never chip. */
	askChips?: boolean;
	/** Render `[Name](session://<id>)` mentions as interactive pills in prose. */
	sessionChips?: boolean;
}) {
	// Widgets split the render, not the identity. Use the envelope's own prose
	// rather than the legacy fallback and retain one offset space across parts.
	const tasks = useMemo(() => {
		if (!messageId) return;
		const source = overlay?.length ? overlay.map(p => p.kind === "markdown" ? p.text : "").join("") : text;
		const markers = checklistMarkers(messageId, source);
		if (!markers.size) return;
		const positions = new Map<number, ChecklistMarker>();
		let start = 0;
		for (const [i, line] of source.split("\n").entries()) {
			const marker = markers.get(i);
			if (marker) positions.set(start + line.indexOf("["), marker);
			start += line.length + 1;
		}
		return positions;
	}, [text, messageId, overlay]);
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
				: <InlineUiPreview key={`preview-${i}`} rowId={rowId ?? ""} slot={slot++} value={part.value} />)}
		</div>
	);
}
