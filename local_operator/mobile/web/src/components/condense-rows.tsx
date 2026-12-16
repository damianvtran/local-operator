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
import { type ReactNode, useEffect, useId, useLayoutEffect, useState } from "react";
import { imageUrl } from "../api";
import { cn } from "../lib/cn";
import { messageRuntime, useLocaleSnapshot } from "../store";
import { segmentLabel } from "../lib/condense-copy";
import {
	buildThinkingHeader,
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

export function InlineChevron({
	open,
	className = "text-ink-dim",
}: {
	open: boolean;
	className?: string;
}) {
	return (
		<span
			aria-hidden
			data-tool-group-chevron=""
			className={cn(
				"lo-directional inline-flex shrink-0 items-center justify-center",
				className,
			)}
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

/**
 * Calm standalone disclosure bar for ungrouped receipts, matching `<TurnBar>`'s
 * quiet trigger geometry (full-width 44px
 * touch target, dimmed sans copy stepping to `text-ink` on hover/focus,
 * inline trailing chevron stepping to `text-ink-muted` on hover/focus, zero
 * card box or leading glyphs, one-click expand into an indented left-railed body).
 */
export function CalmReceiptBar({
	label,
	labelDetail,
	title,
	dataKind,
	children,
}: {
	label: string;
	/** User-supplied prose is isolated without changing the UI label's direction. */
	labelDetail?: string;
	title?: string;
	dataKind?: string;
	children?: ReactNode;
}) {
	const [open, setOpen] = useState(false);
	const bodyId = useId();
	const tooltip = title ?? (labelDetail ? `${label} · \u2068${labelDetail}\u2069` : label);
	const caption = labelDetail ? <>{label} · <bdi dir="auto">{labelDetail}</bdi></> : label;
	if (children == null) {
		return (
			<div
				data-calm-receipt={dataKind ?? ""}
				title={tooltip}
				className="flex min-h-11 w-full items-center rounded-md px-2 py-2 text-start text-body-sm font-normal text-ink-dim"
			>
				<span className="min-w-0 truncate">{caption}</span>
			</div>
		);
	}
	return (
		<div data-calm-receipt={dataKind ?? ""}>
			<button
				type="button"
				aria-expanded={open}
				aria-controls={bodyId}
				title={tooltip}
				onClick={() => setOpen((was) => !was)}
				className="group lo-tool-group-trigger flex min-h-11 w-full items-center gap-1.5 rounded-md px-2 py-2 text-start text-body-sm font-normal text-ink-dim transition-colors select-none hover:bg-surface hover:text-ink active:bg-surface focus-visible:text-ink"
			>
				{/* Deliberately omit `dir="auto"`: localized strings like Urdu
				    `"{name} کی طرف سے پیغام"` must inherit the active UI locale
				    direction so a leading Latin sender name does not invert them. */}
				<span className="min-w-0 truncate">{caption}</span>
				<InlineChevron
					open={open}
					className="text-ink-dim group-hover:text-ink-muted group-focus-visible:text-ink-muted"
				/>
			</button>
			{open ? (
				<div
					id={bodyId}
					data-calm-receipt-body=""
					className="mt-1 ms-1 flex flex-col gap-1 border-s border-hairline ps-3 py-1"
				>
					{children}
				</div>
			) : null}
		</div>
	);
}

/**
 * The live elapsed clock shared by every bar that says "this is running now":
 * the grouped `TurnBar` and the pre-first-row `PendingTurnBar`. ONE clock rule
 * (anchor once, only ever move the start earlier, tick locally each second) so
 * the two can never disagree about how long the same turn has been working.
 */
function useLiveElapsed({
	trackElapsed,
	reportedStart,
	reportedWorkedS,
	baseElapsedS = 0,
	fallbackS,
}: {
	trackElapsed: boolean;
	reportedStart: number | null;
	reportedWorkedS: number;
	/** Prior worked seconds from earlier close invocations lumped into this bar. */
	baseElapsedS?: number;
	fallbackS: number;
}): number {
	const [clock, setClock] = useState<{
		startMs: number;
		nowMs: number;
		baseElapsedS: number;
	} | null>(null);

	useLayoutEffect(() => {
		if (!trackElapsed) {
			setClock((prev) => (prev === null ? prev : null));
			return;
		}
		const now = Date.now();
		// `reportedWorkedS` covers the whole bar (prior + tail); subtract
		// `baseElapsedS` so tail elapsed time never double-counts prior lumped
		// invocations or counts the idle gap between them.
		const tailWorkedS = Math.max(0, reportedWorkedS - baseElapsedS);
		const candidateStart =
			reportedStart !== null
				? tailWorkedS > 0
					? Math.min(reportedStart, now - Math.round(tailWorkedS * 1000))
					: reportedStart
				: now - Math.round(Math.max(tailWorkedS, fallbackS) * 1000);
		setClock((prev) => {
			if (prev === null || prev.baseElapsedS !== baseElapsedS) {
				return { startMs: candidateStart, nowMs: now, baseElapsedS };
			}
			let nextStart = prev.startMs;
			if (reportedStart !== null && reportedStart < nextStart) {
				nextStart = reportedStart;
			}
			if (tailWorkedS > 0) {
				const workedStart = now - Math.round(tailWorkedS * 1000);
				if (workedStart < nextStart) {
					nextStart = workedStart;
				}
			}
			if (nextStart === prev.startMs && prev.nowMs === now) return prev;
			return { startMs: nextStart, nowMs: now, baseElapsedS };
		});
	}, [trackElapsed, reportedStart, reportedWorkedS, baseElapsedS, fallbackS]);

	useEffect(() => {
		if (!trackElapsed) return;
		const timer = window.setInterval(() => {
			const now = Date.now();
			setClock((prev) =>
				prev === null
					? prev
					: { startMs: prev.startMs, nowMs: now, baseElapsedS: prev.baseElapsedS },
			);
		}, 1000);
		return () => window.clearInterval(timer);
	}, [trackElapsed]);

	const liveElapsedS =
		trackElapsed && clock !== null
			? Math.floor(clock.baseElapsedS + Math.max(0, clock.nowMs - clock.startMs) / 1000)
			: 0;

	return liveElapsedS;
}

/**
 * The turn bar BEFORE the turn has any row that can carry it.
 *
 * Between submit and the first tool/text row a live turn has nothing in the
 * transcript to say "the agent is working": the grouped `TurnBar` only exists
 * once a tool row does. Since the standalone working line left the main
 * session (#4805) that window read as a dead screen, and putting a second,
 * differently-styled line back would be the duplicate that PR removed. This is
 * the SAME bar in its first state instead: the same box (`min-h-11 px-2 py-2`
 * and the same type), the same `IntentShimmer` sweep and `Thinking` copy the
 * grouped bar already uses between tool calls (`buildThinkingHeader`), and the
 * same live clock (`useLiveElapsed`, withheld under the same 10 s threshold).
 *
 * It is a `div`, not a button: there is nothing to expand yet, so no chevron
 * and no hover/press ground. The chevron is the only part that appears when the
 * real bar takes over - it trails the label and the clock, so nothing that is
 * already on screen moves at the handoff. The transcript mounts at most one of
 * the two (`probeNewestTurn`), never both.
 *
 * `stilled` (an outage, or a pending approval/ask) is the grouped bar's own
 * blocked state: the shimmer stops and the clock is hidden, but the bar STAYS
 * MOUNTED in the same box. Unmounting it pulled 52 px out of the column and put
 * them back on reconnect, which moved the user's bubble twice and left nothing on
 * screen to say the turn was still there. The clock keeps counting underneath so
 * it resumes on the true age rather than restarting.
 *
 * The region is a polite live region so `Thinking` is announced once, and the
 * ticking clock is `aria-hidden`: a once-a-second value inside a live region is
 * read out every tick. (The grouped bar is a plain button with no live region,
 * so its clock never had this problem.)
 */
export function PendingTurnBar({
	startedAtMs,
	stilled = false,
}: {
	startedAtMs: number;
	stilled?: boolean;
}) {
	const liveElapsedS = useLiveElapsed({
		trackElapsed: true,
		reportedStart: startedAtMs,
		reportedWorkedS: 0,
		fallbackS: 0,
	});
	const header = buildThinkingHeader();
	const showElapsed = !stilled && liveElapsedS >= LIVE_ELAPSED_THRESHOLD_S;
	return (
		<div
			role="status"
			data-pending-turn-bar=""
			data-pending-turn-stilled={stilled ? "true" : undefined}
			className="flex min-h-11 w-full items-center gap-1.5 rounded-md px-2 py-2 text-start text-body-sm font-normal select-none"
		>
			<IntentShimmer text={header.text} active={!stilled} thinkingGap className="min-w-0" />
			{showElapsed ? (
				<span
					aria-hidden="true"
					data-tool-group-elapsed=""
					className="lo-tool-group-elapsed shrink-0 text-meta text-ink-dim tabular-nums"
				>
					{formatCompactDuration(liveElapsedS)}
				</span>
			) : null}
		</div>
	);
}

export function TurnBar({
	entry,
	pid,
	open,
	onToggle,
	activeFallbackElapsedS = null,
	inheritsPendingClock = false,
	progress,
	children,
}: {
	entry: Extract<CondenseEntry, { kind: "turn" }>;
	pid: string;
	open: boolean;
	onToggle: () => void;
	/** Optional live activity age (seconds) from the projection for rejoin seeding. */
	activeFallbackElapsedS?: number | null;
	/**
	 * This bar replaced the `PendingTurnBar` in place and was seeded with its
	 * clock (`stepPendingClock`). Read once at mount: the clock was already on
	 * screen, so it must not replay the 180 ms fade-in a first-appearing clock
	 * gets.
	 */
	inheritsPendingClock?: boolean;
	/** Sibling control, never nested inside the trace's hit target. */
	progress?: ReactNode;
	children: ReactNode;
}) {
	const { segment } = entry;
	const { uiLocale } = useLocaleSnapshot();
	const expanded = open || segment.focusHeld === true;

	// Anchor the live elapsed clock once when this segment first becomes active,
	// incorporating any already-reported tool duration (or projection age on
	// rejoin) and never resetting forward between tool calls in the same group.
	// Head-cut (`partial: true`) segments intentionally withhold elapsed time
	// because earlier work above the loaded window is unknown.
	const trackElapsed = segment.active && !segment.facts.partial;
	const reportedStart = segment.facts.activeStartedAtMs;
	const reportedWorkedS = segment.facts.rawWorkedS ?? 0;
	const baseElapsedS = segment.facts.activeElapsedBaseS ?? 0;
	const fallbackS =
		activeFallbackElapsedS !== null &&
		Number.isFinite(activeFallbackElapsedS) &&
		activeFallbackElapsedS > 0
			? activeFallbackElapsedS
			: 0;

	const liveElapsedS = useLiveElapsed({
		trackElapsed,
		reportedStart,
		reportedWorkedS,
		baseElapsedS,
		fallbackS,
	});
	const showElapsed = trackElapsed && liveElapsedS >= LIVE_ELAPSED_THRESHOLD_S;
	// Decided at mount and never revisited: toggling the animation class on a span
	// that is already visible would restart the fade. Only a clock that arrives
	// already past the threshold was on screen before this bar existed.
	const [elapsedAlreadyShown] = useState(
		() => inheritsPendingClock && fallbackS >= LIVE_ELAPSED_THRESHOLD_S,
	);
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
		latestIntent: segment.facts.latestIntent,
		activeTool: segment.facts.activeTool,
		actionCount: segment.facts.actions,
		partial: segment.facts.partial,
		durationS: segment.facts.durationS,
		singleFamily: segment.facts.singleFamily,
		label,
		labelKind: segment.labelKind?.kind ?? null,
		group: group ? { count: group.count, spanS: groupSpanS, family: group.family } : null,
		receiptCount: segment.internal?.receipts ?? group?.count ?? null,
		receiptSender: segment.facts.receiptSender,
		locale: uiLocale,
	});

	const collapsedThumbs = expanded ? [] : collectCollapsedToolThumbs(entry.children);
	const visibleThumbs = collapsedThumbs.slice(0, MAX_COLLAPSED_THUMBS);
	const hiddenThumbCount = Math.max(0, collapsedThumbs.length - visibleThumbs.length);

	return (
		<div
			className={progress ? "grid grid-cols-[minmax(0,1fr)_fit-content(50%)] items-center" : undefined}
			data-condensed-turn={entry.run.key}
			data-condense-segment={segment.key}
			data-tool-group-active={segment.active ? "true" : undefined}
		>
			<button
				type="button"
				data-condense-header={entry.key}
				aria-expanded={expanded}
				aria-controls={`${entry.key}:body`}
				title={header.tooltip ?? (header.text || undefined)}
				onClick={onToggle}
				className="group lo-tool-group-trigger flex min-h-11 w-full items-center gap-1.5 rounded-md px-2 py-2 text-start text-body-sm font-normal select-none hover:bg-surface active:bg-surface"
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
						className={cn(
							"shrink-0 text-meta text-ink-dim tabular-nums",
							!elapsedAlreadyShown && "lo-tool-group-elapsed",
						)}
					>
						{elapsedText}
					</span>
				) : null}
				<InlineChevron
					open={expanded}
					className="text-ink-dim group-hover:text-ink-muted group-focus-visible:text-ink-muted"
				/>
				{segment.completed ? (
					<span className="sr-only">
						{messageRuntime.t("relay.transcript.turn.completed")}
					</span>
				) : null}
			</button>
			{progress}
			{!expanded && visibleThumbs.length > 0 ? (
				<div
					data-tool-group-thumbs=""
					className="col-span-full -mt-1 flex flex-wrap items-center gap-1.5 px-2 pb-2"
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
					className="col-span-full mt-1 ms-1 flex flex-col gap-1 border-s border-hairline ps-3"
				>
					{children}
				</div>
			) : null}
		</div>
	);
}
