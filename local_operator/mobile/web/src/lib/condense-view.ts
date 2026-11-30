/**
 * Single-tier render composition for the relay's condensed transcript.
 *
 * The C1 modules own every condensation decision (`condense-plan.ts`,
 * `condense-segments.ts`, `condense-rows.ts`). This module maps each planned
 * run into paintable entries with ZERO nested `FoldBar` tier: expanding a
 * condensed tool-group bar renders flat tool/receipt rows directly inside a
 * quiet inline-start rail. Tool #1 condenses immediately without flip-flopping.
 */
import type { TranscriptEntry } from "../types";
import { rowKey, toCondenseRecords } from "./condense-records";
import { buildRows, type Row } from "./condense-rows";
import {
	collapsePlan,
	ownsMaterialArtifact,
	runIsCondensed,
	type RunCollapsePlan,
	type SegmentPlan,
} from "./condense-plan";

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
};

export type ComposeCondensedOptions = {
	live: boolean;
	activeTurn?: boolean;
	activeBlocked?: boolean;
	openRuns?: ReadonlySet<string>;
	focusHold?: string | null;
	watchedRunId?: string | null;
	olderRowsExist?: boolean;
	previousRows?: Row[];
	/** Legacy quiet-group ids: these spans stay on `QuietGroupRow`. */
	quietRowIds?: ReadonlySet<string>;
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

	const rowFor = (row: Row, condensed = false): CondenseEntry => ({
		kind: "row",
		key: `row:${row.record.id}`,
		entry: byId.get(row.record.id) as TranscriptEntry,
		condensed,
	});
	const output: CondenseEntry[] = [];
	let hasActiveToolGroup = false;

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
		/* A legacy quiet group owns its whole span. Exempt that span here,
		   not through openRuns: `collapsed` is reader-independent by design,
		   so an open key alone would still paint a turn bar around the Q bar. */
		const renderRun =
			quietRowIds.size === 0
				? run
				: {
						...run,
						segments: run.segments.map((segment) =>
							segment.rows.length > 0 &&
							segment.rows.every((row) => quietRowIds.has(row.record.id))
								? { ...segment, collapsed: false, active: false }
								: segment,
						),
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
					bar = {
						kind: "turn",
						key: `turn:${segment.key}`,
						run: renderRun,
						segment,
						children: [],
					};
					bars.set(segmentIndex, bar);
					output.push(bar);
					if (segment.active) hasActiveToolGroup = true;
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
	};
}

/**
 * Pure check for whether the transcript currently paints an active pulsing
 * tool-group bar, used by session/agent screens to yield duplicate bottom
 * `WorkingLine` activity without extra render cycles.
 */
export function hasActiveToolGroup(
	entries: readonly TranscriptEntry[],
	options: {
		live: boolean;
		activeTurn?: boolean;
		activeBlocked?: boolean;
		quietRowIds?: ReadonlySet<string>;
	},
): boolean {
	if (!options.live || options.activeBlocked) return false;
	return composeCondensedEntries(entries, {
		live: options.live,
		activeTurn: options.activeTurn ?? options.live,
		activeBlocked: options.activeBlocked,
		quietRowIds: options.quietRowIds,
	}).hasActiveToolGroup;
}
