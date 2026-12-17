/**
 * Single-tier render composition for the relay's condensed transcript.
 *
 * The C1 modules own every condensation decision (`condense-plan.ts`,
 * `condense-segments.ts`, `condense-rows.ts`). This module maps each planned
 * run into paintable entries with ZERO nested `FoldBar` tier: expanding a
 * condensed tool-group bar renders flat tool/receipt rows directly inside a
 * quiet inline-start rail. A solitary Ask can be its own disclosure instead
 * of putting the same interaction behind a second bar.
 */
import type { TranscriptEntry } from "../types";
import { isInternalTranscriptNotice, rowKey, toCondenseRecords } from "./condense-records";
import { buildRows, type Row } from "./condense-rows";
import { contextualQuietGroupsOf } from "./peer-cycles";
import type { QuietGroup } from "./quiet-groups";
import {
	collapsePlan,
	ownsMaterialArtifact,
	runIsCondensed,
	type RunCollapsePlan,
	type SegmentPlan,
} from "./condense-plan";

/**
 * Quiet grouping speaks wire IDs, but tool-group planning speaks canonical
 * `rowKey` identities (`call:<tool_call_id>`). Normalize once so the fold
 * exclusions and the separate quiet disclosure own exactly the same rows.
 */
export function canonicalQuietGroupsOf(
	entries: readonly TranscriptEntry[],
	pid: string,
	peerCycles: boolean,
): { groups: QuietGroup[]; quietRowIds: ReadonlySet<string> } {
	// Keep wire rows available for paging, but out of both display folds.
	const visible = entries.filter((entry) => !isInternalTranscriptNotice(entry));
	const canonicalIds = new Map(visible.map((entry) => [entry.id, rowKey(entry)]));
	const groups = contextualQuietGroupsOf(visible, pid, peerCycles).map((group) => ({
		...group,
		rowIds: group.rowIds.map((id) => canonicalIds.get(id) ?? id),
	}));
	return {
		groups,
		quietRowIds: new Set(groups.flatMap((group) => group.rowIds)),
	};
}

/** Shared by the adapter's singleton decision and the flat row renderer. */
export function isCalmAskTool(entry: TranscriptEntry | undefined): boolean {
	return entry?.kind === "tool" &&
		typeof entry.tool_name === "string" && entry.tool_name.toLowerCase() === "ask" &&
		entry.tool_state !== "failed" &&
		entry.tool_state !== "interrupted" &&
		!entry.error;
}

export type CondenseEntry =
	| { kind: "row"; key: string; entry: TranscriptEntry; condensed: boolean }
	| {
			kind: "turn";
			key: string;
			run: RunCollapsePlan;
			segment: SegmentPlan;
			children: CondenseEntry[];
	  };

export type CondenseView = {
	entries: CondenseEntry[];
	rows: Row[];
	runs: RunCollapsePlan[];
	watchedRunId: string | null;
	/** True when at least one rendered tool-group bar is actively pulsing. */
	hasActiveToolGroup: boolean;
	/**
	 * True when a rendered tool-group bar IS the live indicator of the running
	 * turn, whether it is pulsing or held still by `activeBlocked` (an outage, a
	 * pending approval/ask). `hasActiveToolGroup` cannot say this: the plan clears
	 * `segment.active` while blocked, so it reads false exactly when a stilled bar
	 * is still the one thing marking the turn as live. The pending Thinking bar
	 * keys its yield on this, so a second indicator never mounts beside that bar.
	 */
	hasLiveToolGroup: boolean;
};

export type ComposeCondensedOptions = {
	live: boolean;
	activeTurn?: boolean;
	activeBlocked?: boolean;
	activeTurnStartedAtMs?: number | null;
	openRuns?: ReadonlySet<string>;
	focusHold?: string | null;
	watchedRunId?: string | null;
	olderRowsExist?: boolean;
	previousRows?: Row[];
	/** Legacy quiet-group ids: these spans stay on `QuietGroupRow`. */
	quietRowIds?: ReadonlySet<string>;
	/** Legacy quiet groups (whole-group membership) so split/active invocations never
	    yield to a coarser legacy group that spans across distinct invocations. */
	quietGroups?: readonly QuietGroup[];
};

/**
 * Compose planned runs into flat top-level rows and single-tier tool-group
 * bars. Every row in a collapsed segment becomes a direct flat child of its
 * single bar (never nested inside a second fold tier).
 */
export function composeCondensedEntries(
	entries: readonly TranscriptEntry[],
	options: ComposeCondensedOptions,
): CondenseView {
	const records = toCondenseRecords(entries);
	const rows = buildRows(records, options.previousRows ?? []);
	const byId = new Map(entries.map((entry) => [rowKey(entry), entry]));
	const openRuns = new Set(options.openRuns ?? []);
	const quietRowIds = options.quietRowIds ?? new Set<string>();
	const plan = collapsePlan(rows, {
		live: options.live,
		activeTurn: options.activeTurn ?? options.live,
		activeBlocked: options.activeBlocked === true,
		activeTurnStartedAtMs: options.activeTurnStartedAtMs ?? null,
		focusHold: options.focusHold ?? null,
		watchedRunId: options.watchedRunId ?? null,
		olderRowsExist: options.olderRowsExist === true,
		openRuns,
		/* Mobile Relay Web carries no FoldMedia thumbnail strip, so media-generating
		   cards (`generate_image`/`generate_video`/attached media) stay pinned inline
		   beside any tool groups. Bang-mode (`! cmd`, `details.user_run`) calls also
		   stay inline so the user's own command output opens immediately. */
		pinExtra: (record) =>
			ownsMaterialArtifact(record) ||
			(record.kind === "tool" && record.details?.user_run === true),
	});
	const rowIdSet = new Set(rows.map((row) => row.record.id));
	const legacyQuietSpans: string[][] | null = options.quietGroups
		? options.quietGroups
				.map((group) => group.rowIds.filter((id) => rowIdSet.has(id)))
				.filter((ids) => ids.length > 0)
		: null;
	// A legacy `QuietGroupRow` only owns a planned span when no non-quiet tool
	// work in that span is either live (`active`/`turnActive`) or split across
	// distinct invocations (`splitSpansForInvocations`). Receipt-only / quiet-call-
	// only tails (`actions === 0`) still yield as a unit so the working line never
	// yields to a quiet group (R-MAJOR-3).
	const eligibleQuietRowIds = new Set<string>();
	if (legacyQuietSpans !== null) {
		const allSegments = plan.runs.flatMap((run) =>
			run.segments.filter((seg) => seg.collapsed),
		);
		for (const spanIds of legacyQuietSpans) {
			const spanSet = new Set(spanIds);
			const overlapping = allSegments.filter((seg) =>
				seg.rows.some((row) => spanSet.has(row.record.id)),
			);
			const blockedByWorkBar = overlapping.some((seg) => {
				if (seg.facts.actions <= 0) return false;
				if (seg.active || seg.turnActive) return true;
				return !(
					seg.rows.length === spanIds.length &&
					seg.rows.every((row, idx) => row.record.id === spanIds[idx])
				);
			});
			if (!blockedByWorkBar) {
				for (const id of spanIds) eligibleQuietRowIds.add(id);
			}
		}
	}
	const matchesLegacyQuietGroup = (segment: SegmentPlan): boolean => {
		const activeSet = legacyQuietSpans !== null ? eligibleQuietRowIds : quietRowIds;
		return (
			activeSet.size > 0 &&
			segment.rows.every((row) => activeSet.has(row.record.id))
		);
	};

	const rowFor = (row: Row, condensed = false): CondenseEntry => ({
		kind: "row",
		key: `row:${row.record.id}`,
		entry: byId.get(row.record.id) as TranscriptEntry,
		condensed,
	});
	const output: CondenseEntry[] = [];
	let hasActiveToolGroup = false;
	let hasLiveToolGroup = false;

	for (const [runIndex, run] of plan.runs.entries()) {
		const runRows = rows.slice(run.run.openingIndex, run.run.endIndex + 1);
		if (!run.collapses) {
			for (const row of runRows) {
				if (!byId.has(row.record.id)) continue;
				output.push(rowFor(row, false));
			}
			continue;
		}

		const segmentOf = new Map<string, number>();
		run.segments.forEach((segment, index) => {
			for (const id of segment.segmentIds) segmentOf.set(id, index);
		});
		const renderRun = {
			...run,
			segments: run.segments.map((segment) => {
				if (!segment.collapsed) return segment;
				// A legacy quiet bar still owns its whole span. Separately, Relay
				// needs no work bar around a complete segment containing only an
				// eligible Ask: that row already opens its details in one tap.
				// Use the plan's membership, not raw neighbours or a tool count,
				// so partial pages and genuine groups retain their disclosure.
				const quiet = matchesLegacyQuietGroup(segment);
				const loneAsk = segment.rows.length === 1 && !segment.facts.partial &&
					segment.facts.group === null && !segment.internal && isCalmAskTool(byId.get(segment.firstId));
				return quiet || loneAsk ? { ...segment, collapsed: false, active: false } : segment;
			}),
		};
		const bars = new Map<number, Extract<CondenseEntry, { kind: "turn" }>>();
		const condensed = runIsCondensed(renderRun, openRuns);
		// Never fold the user's own prompt while the tail turn is actively streaming.
		const foldUserPrompt =
			condensed && !(options.live && runIndex === plan.runs.length - 1);

		for (const row of runRows) {
			if (!byId.has(row.record.id)) continue;
			const segmentIndex = segmentOf.get(row.record.id);
			const segment =
				segmentIndex === undefined ? null : renderRun.segments[segmentIndex];
			if (segment && segmentIndex !== undefined && segment.collapsed) {
				let bar = bars.get(segmentIndex);
				if (!bar) {
					/* Key the rendered bar on its stable first member ID (`firstId`) rather
					   than `segment.key`: when an appendable live bar (`qg:<firstId>`) settles
					   to `seg:<nextId>`, keeping the same React key preserves the mounted
					   `TurnBar`/`IntentShimmer` node so the 200ms exit cross-fade runs smoothly
					   and click-anchor scroll restoration stays attached across the settle. */
					bar = {
						kind: "turn",
						key: `turn:${segment.firstId}`,
						run: renderRun,
						segment,
						children: [],
					};
					bars.set(segmentIndex, bar);
					output.push(bar);
					if (segment.active) hasActiveToolGroup = true;
					/* `active` is the plan's decision AFTER the `activeBlocked` gate, so a
					   bar stilled by an outage or an approval reads `active: false`. Rebuild
					   the same decision from facts the gate cannot touch: the turn is in
					   flight (`turnActive`) and a tool in this span is (`activeTool`) -
					   which is what `activeHere` tests, minus the gate. `turnActive` alone
					   is not enough: it is also true of a settled bar in a running turn,
					   and that bar leaves a steer under it with nothing moving. */
					if (segment.active || (segment.turnActive && segment.facts.activeTool !== null)) {
						hasLiveToolGroup = true;
					}
				}
				bar.children.push(rowFor(row, true));
				continue;
			}
			output.push(rowFor(row, foldUserPrompt && row.record.kind === "user"));
		}
	}

	const newest = plan.runs.at(-1);
	const watchedRunId =
		options.live && newest
			? (rows[newest.run.openingIndex]?.record.id ?? null)
			: (options.watchedRunId ?? null);
	return {
		entries: output,
		rows,
		runs: plan.runs,
		watchedRunId,
		hasActiveToolGroup,
		hasLiveToolGroup,
	};
}

/**
 * Where the newest turn stands, for the one bar that must exist before any tool
 * row does (`PendingTurnBar`).
 *
 * `turnKey` is the newest `user` row (the turn's opener); `hasCarrier` is whether
 * anything after it can already say "working" on its own: a grouped bar, a tool
 * row, or an assistant row that paints text. Everything else is NOT a carrier -
 * the opener itself, a notice or a receipt, and above all a transient reasoning
 * row, which projects to an assistant record with no text and is dropped from
 * `entries` by `paintsSomething`. Reasoning-only streaming therefore reads as
 * "no carrier", which is the point: the reader sees nothing moving.
 *
 * `firstBarKey` is the key of the EARLIEST carrier when that carrier is a
 * grouped bar, else `null` (text or a bare tool row came first). It names the
 * one bar that replaces the pending bar in place, so the pending clock is
 * handed to that bar and to no other (`stepPendingClock`).
 *
 * Reads top-level `entries` only. The tail run's opener is never folded into a
 * bar while the turn is live (`foldUserPrompt`), so the opener is a top-level
 * row exactly when a live turn needs this answer. `null` when there is no
 * opener to attach a bar to (an empty or head-cut window): the transcript's own
 * skeleton owns that state.
 */
export function probeNewestTurn(
	entries: readonly CondenseEntry[],
): { turnKey: string; hasCarrier: boolean; firstBarKey: string | null } | null {
	let hasCarrier = false;
	let firstBarKey: string | null = null;
	for (let index = entries.length - 1; index >= 0; index--) {
		const item = entries[index];
		if (item.kind === "turn") {
			hasCarrier = true;
			// Walking backwards, the last carrier visited is the earliest one.
			firstBarKey = item.key;
			continue;
		}
		const entry = item.entry;
		if (entry.kind === "user") return { turnKey: rowKey(entry), hasCarrier, firstBarKey };
		if (entry.kind === "tool" || (entry.kind === "assistant" && entry.text.trim() !== "")) {
			hasCarrier = true;
			firstBarKey = null;
		}
	}
	return null;
}

/**
 * The pending bar's clock for one turn opener, and the one-shot hand-off of its
 * elapsed to the grouped bar that replaces it.
 *
 * The grouped bar seeds its own clock from the projection's PHASE age, which
 * restarts at the first tool, so without a hand-off a bar that read 18 s would
 * become one reading 2 s. The hand-off is therefore a LATCH, not a standing
 * input: it is taken once, at the render where the first carrier appears after
 * a pending bar was shown, it names that one bar (`seedKey`), and it is spent
 * the moment that bar settles, the turn stops streaming, or the first carrier
 * was not a bar at all. Feeding it to every bar for the rest of the turn key
 * made a later group, or a wake-opened turn that shares the old opener, mount
 * with the old first-token wait on its clock.
 */
export type PendingTurnClock = {
	turn: string;
	startMs: number;
	handoffS: number | null;
	seedKey: string | null;
	spent: boolean;
};

export function stepPendingClock(
	prev: PendingTurnClock | null,
	input: {
		newest: { turnKey: string; hasCarrier: boolean; firstBarKey: string | null } | null;
		showBar: boolean;
		streaming: boolean;
		blocked: boolean;
		phaseAgeS: number;
		nowMs: number;
		entries: readonly CondenseEntry[];
	},
): { clock: PendingTurnClock | null; seed: { key: string; elapsedS: number } | null } {
	const { newest } = input;
	if (newest === null) return { clock: prev, seed: null };
	let clock = prev;
	// A pending bar for an opener we have not clocked yet, or whose clock was
	// spent by an earlier stretch (an aborted turn re-streaming under the same
	// opener): anchor its start once. An outage or approval that stills the bar
	// mid-wait keeps this start.
	if (input.showBar && (clock === null || clock.turn !== newest.turnKey || clock.spent)) {
		clock = {
			turn: newest.turnKey,
			startMs: input.nowMs - Math.round(Math.max(0, input.phaseAgeS) * 1000),
			handoffS: null,
			seedKey: null,
			spent: false,
		};
	}
	if (clock === null || clock.turn !== newest.turnKey || clock.spent) {
		return { clock, seed: null };
	}
	// The turn is over (or aborted before any row): nothing may inherit this wait.
	// A wake-/peer-opened turn keeps the SAME newest opener, so this is the only
	// thing that keeps its first bar from reading the previous turn's wait.
	if (!input.streaming) return { clock: { ...clock, spent: true }, seed: null };
	if (!newest.hasCarrier) return { clock, seed: null };
	if (clock.handoffS === null) {
		clock = {
			...clock,
			handoffS: Math.max(0, Math.floor((input.nowMs - clock.startMs) / 1000)),
			seedKey: newest.firstBarKey,
		};
	}
	const seedKey = clock.seedKey;
	const bar = seedKey === null
		? undefined
		: input.entries.find(
				(item): item is Extract<CondenseEntry, { kind: "turn" }> =>
					item.kind === "turn" && item.key === seedKey,
			);
	// While blocked a grouped bar is stilled (`active: false`) without being
	// settled, so only an unblocked inactive bar spends the latch.
	if (bar === undefined || (!bar.segment.active && !input.blocked)) {
		return { clock: { ...clock, spent: true }, seed: null };
	}
	return { clock, seed: { key: bar.key, elapsedS: clock.handoffS ?? 0 } };
}
