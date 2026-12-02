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
import { rowKey, toCondenseRecords } from "./condense-records";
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
	const canonicalIds = new Map(entries.map((entry) => [entry.id, rowKey(entry)]));
	const groups = contextualQuietGroupsOf(entries, pid, peerCycles).map((group) => ({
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
		const renderRun = {
			...run,
			segments: run.segments.map((segment) => {
				if (!segment.collapsed) return segment;
				// A legacy quiet bar still owns its whole span. Separately, Relay
				// needs no work bar around a complete segment containing only an
				// eligible Ask: that row already opens its details in one tap.
				// Use the plan's membership, not raw neighbours or a tool count,
				// so partial pages and genuine groups retain their disclosure.
				const quiet = quietRowIds.size > 0 &&
					segment.rows.every((row) => quietRowIds.has(row.record.id));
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
