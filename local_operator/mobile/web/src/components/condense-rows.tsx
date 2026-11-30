/**
 * Unified single-tier condensed tool-group bar.
 *
 * Visual contract:
 * - Full-width generous hit/hover/active button (`min-h-11 w-full px-2 py-2
 *   rounded-md hover:bg-surface active:bg-surface`).
 * - Zero leading chevron, zero ✓/✗/⟳ status glyphs, zero failure count badge,
 *   zero wall-clock timestamp (failed rows remain clearly visible inside the
 *   expanded flat list).
 * - Inline trailing chevron directly beside the label + optional live elapsed
 *   duration (`>= 10s`), rotating cleanly to point downward when expanded
 *   (and mirroring cleanly in RTL via `.lo-directional`).
 * - Active bars sweep with `<IntentShimmer>` and track true segment working
 *   duration; earlier settled bars inside an active turn dim without shimmer
 *   and keep their present-tense intent; finished turns always use clear past
 *   tense (`Worked for <duration>`, single-family past tense, or `Worked · N steps`).
 * - Expanded body renders flat tool/receipt rows inside a quiet inline-start
 *   rail (`mt-1 ms-1 flex flex-col gap-1 border-s border-hairline ps-3`).
 */
import { type ReactNode, useEffect, useRef, useState } from "react";
import { imageUrl } from "../api";
import { cn } from "../lib/cn";
import { messageRuntime, useLocaleSnapshot } from "../store";
import { segmentLabel } from "../lib/condense-copy";
import {
	buildToolGroupHeader,
	formatCompactDuration,
} from "../lib/tool-group-header";
import type { CondenseEntry } from "../lib/condense-view";
import { IntentShimmer } from "./intent-shimmer";

/** Elapsed working time threshold (seconds) before showing the live timer. */
export const LIVE_ELAPSED_THRESHOLD_S = 10;

/** Maximum compact thumbnails shown under a collapsed tool-group bar before `+N`. */
const MAX_COLLAPSED_THUMBS = 6;

type CollapsedToolThumb = {
	entryId: string;
	index: number;
	label: string;
};

function collectCollapsedToolThumbs(
	children: readonly CondenseEntry[],
): CollapsedToolThumb[] {
	const thumbs: CollapsedToolThumb[] = [];
	for (const child of children) {
		if (child.kind !== "row") continue;
		const rec = child.entry;
		if (rec.kind !== "tool" || !rec.images?.length) continue;
		const label = rec.summary || rec.tool_name || "image";
		for (const img of rec.images) {
			thumbs.push({ entryId: rec.id, index: img.index, label });
		}
	}
	return thumbs;
}

function CollapsedThumbTile({
	pid,
	thumb,
	onReveal,
}: {
	pid: string;
	thumb: CollapsedToolThumb;
	onReveal: () => void;
}) {
	const [failed, setFailed] = useState(false);
	return (
		<button
			type="button"
			onClick={onReveal}
			aria-label={thumb.label}
			title={thumb.label}
			className="flex h-11 w-11 shrink-0 items-center justify-center overflow-hidden rounded-sm border border-hairline bg-sunken"
		>
			{failed ? (
				<span aria-hidden className="text-meta text-ink-dim">
					⊘
				</span>
			) : (
				<img
					src={imageUrl(pid, thumb.entryId, thumb.index)}
					alt={thumb.label}
					onError={() => setFailed(true)}
					className="h-full w-full object-cover"
				/>
			)}
		</button>
	);
}

function InlineChevron({ open }: { open: boolean }) {
	return (
		<span
			aria-hidden
			data-tool-group-chevron=""
			className="lo-directional inline-flex shrink-0 items-center justify-center text-ink-dim"
		>
			<svg
				viewBox="0 0 16 16"
				fill="none"
				stroke="currentColor"
				strokeWidth="1.75"
				strokeLinecap="round"
				strokeLinejoin="round"
				className={cn(
					"size-3.5 transition-transform duration-fast",
					open && "rotate-90",
				)}
			>
				<path d="M6 4l4 4-4 4" />
			</svg>
		</span>
	);
}

export function TurnBar({
	entry,
	pid,
	open,
	onToggle,
	activeFallbackElapsedS = null,
	children,
}: {
	entry: Extract<CondenseEntry, { kind: "turn" }>;
	pid: string;
	open: boolean;
	onToggle: () => void;
	/** Optional live activity age (seconds) from the projection for rejoin seeding. */
	activeFallbackElapsedS?: number | null;
	children: ReactNode;
}) {
	const { segment } = entry;
	const { uiLocale } = useLocaleSnapshot();
	const expanded = open || segment.focusHeld === true;

	// Anchor the live elapsed clock once when this segment first becomes active,
	// incorporating any already-reported tool duration (or projection age on
	// rejoin) and never resetting forward between tool calls in the same group.
	const startMsRef = useRef<number | null>(null);
	const [, setTick] = useState(0);

	if (segment.active) {
		const now = Date.now();
		const reportedStart = segment.facts.activeStartedAtMs;
		const reportedWorkedS = segment.facts.rawWorkedS ?? 0;
		const fallbackS =
			!segment.facts.partial &&
			activeFallbackElapsedS !== null &&
			Number.isFinite(activeFallbackElapsedS) &&
			activeFallbackElapsedS > 0
				? activeFallbackElapsedS
				: 0;
		const seedS = Math.max(reportedWorkedS, fallbackS);
		const candidateStart =
			reportedStart !== null
				? Math.min(reportedStart, now - Math.round(seedS * 1000))
				: now - Math.round(seedS * 1000);
		if (startMsRef.current === null) {
			startMsRef.current = candidateStart;
		} else if (reportedStart !== null && reportedStart < startMsRef.current) {
			startMsRef.current = reportedStart;
		} else if (reportedWorkedS > 0) {
			const workedStart = now - Math.round(reportedWorkedS * 1000);
			if (workedStart < startMsRef.current) {
				startMsRef.current = workedStart;
			}
		}
	} else if (startMsRef.current !== null) {
		startMsRef.current = null;
	}

	useEffect(() => {
		if (!segment.active) return;
		const timer = window.setInterval(() => setTick((n) => n + 1), 1000);
		return () => window.clearInterval(timer);
	}, [segment.active]);

	const liveElapsedS =
		segment.active && startMsRef.current !== null
			? Math.floor(Math.max(0, Date.now() - startMsRef.current) / 1000)
			: 0;
	const showElapsed = segment.active && liveElapsedS >= LIVE_ELAPSED_THRESHOLD_S;
	const elapsedText = showElapsed ? formatCompactDuration(liveElapsedS) : "";

	const group = segment.facts.group;
	const groupSpanS =
		group !== null && group.firstTs !== null && group.lastTs !== null
			? Math.max(0, (group.lastTs - group.firstTs) / 1000)
			: null;
	const label = segmentLabel(segment.labelKind);

	const header = buildToolGroupHeader({
		active: segment.active,
		turnActive: segment.turnActive,
		intents: segment.facts.intents,
		activeTool: segment.facts.activeTool,
		actionCount: segment.facts.actions,
		partial: segment.facts.partial,
		durationS: segment.facts.durationS,
		singleFamily: segment.facts.singleFamily,
		label,
		group: group ? { count: group.count, spanS: groupSpanS } : null,
		receiptCount: segment.internal?.receipts ?? group?.count ?? null,
		receiptSender: segment.facts.receiptSender,
		locale: uiLocale,
	});

	const collapsedThumbs = expanded ? [] : collectCollapsedToolThumbs(entry.children);
	const visibleThumbs = collapsedThumbs.slice(0, MAX_COLLAPSED_THUMBS);
	const hiddenThumbCount = Math.max(0, collapsedThumbs.length - visibleThumbs.length);

	return (
		<div
			data-condensed-turn={entry.run.key}
			data-condense-segment={segment.key}
			data-tool-group-active={segment.active ? "true" : undefined}
		>
			<button
				type="button"
				data-condense-header={entry.key}
				aria-expanded={expanded}
				aria-controls={`${entry.key}:body`}
				title={header.tooltip ?? undefined}
				onClick={onToggle}
				className="lo-tool-group-trigger flex min-h-11 w-full items-center gap-1.5 rounded-md px-2 py-2 text-start text-body-sm font-normal select-none hover:bg-surface active:bg-surface"
			>
				<IntentShimmer
					text={header.text}
					active={segment.active}
					thinkingGap={header.kind === "thinking-gap"}
					detectContentDir={header.kind === "intent"}
					className="min-w-0"
				/>
				{showElapsed ? (
					<span
						data-tool-group-elapsed=""
						className="lo-tool-group-elapsed shrink-0 text-meta text-ink-dim tabular-nums"
					>
						{elapsedText}
					</span>
				) : null}
				<InlineChevron open={expanded} />
				{segment.completed ? (
					<span className="sr-only">
						{messageRuntime.t("relay.transcript.turn.completed")}
					</span>
				) : null}
			</button>
			{!expanded && visibleThumbs.length > 0 ? (
				<div
					data-tool-group-thumbs=""
					className="flex flex-wrap items-center gap-1.5 px-2 pt-1 pb-0.5"
				>
					{visibleThumbs.map((thumb) => (
						<CollapsedThumbTile
							key={`${thumb.entryId}:${thumb.index}`}
							pid={pid}
							thumb={thumb}
							onReveal={onToggle}
						/>
					))}
					{hiddenThumbCount > 0 ? (
						<span className="text-meta text-ink-dim tabular-nums">
							+{hiddenThumbCount}
						</span>
					) : null}
				</div>
			) : null}
			{expanded ? (
				<div
					id={`${entry.key}:body`}
					data-tool-group-rail=""
					className="mt-1 ms-1 flex flex-col gap-1 border-s border-hairline ps-3"
				>
					{children}
				</div>
			) : null}
		</div>
	);
}
