/**
 * Pure header model for the unified single-tier condensed tool-group bar.
 *
 * Three distinct tense states keep live and finished work unambiguous:
 * 1. `active === true` (this bar is the live pulsing tail):
 *    Shows the active tool's normalized intent (or `"Working"` when intent is
 *    absent), transitioning to `"Thinking"` (`kind: "thinking-gap"`) during
 *    inter-tool gaps so `IntentShimmer` holds the prior intent for 400ms.
 * 2. `active === false && turnActive === true` (a paused or earlier tool group
 *    inside a still-open turn): dimmed (no shimmer, no live timer). A parked
 *    tool keeps its live label; earlier groups keep their latest intent.
 * 3. `turnActive !== true` (finished turn — closing answer settled, stopped,
 *    or historical): strictly past tense — never present-participle `-ing`:
 *      a) Quiet group -> `<Group label> · <count[+]>`
 *      b) Single peer/bridge receipt (`actionCount === 0`) -> `Message from <name>`
 *         (or `label` when sender is absent)
 *      c) Duration known (`!partial && durationS >= 1`) -> `Worked for <duration>`
 *      d) Single-family actions (`!partial && singleFamily`) -> localized past-
 *         tense prose (`Explored 4 files`, `Ran 3 commands`, `Edited 2 files`,
 *         `Searched the web`, `Ran 2 searches`, `Ran 2 tasks`)
 *      e) Fallback -> `Worked · N steps` (`Worked · N+ steps` when `partial`)
 *
 * Full chronological intents remain accessible via `title` tooltip and the
 * expanded flat rows. Collapsed headers never show failure counts.
 */
import { messageRuntime } from "../store";
import {
	dedupeIntents,
	latestToolIntent,
	normalizeIntent,
	type ActiveToolFacts,
} from "./condense-plan";
import type { QuietGroupFamily, SegmentLabelKind } from "./condense-segments";

export { dedupeIntents, normalizeIntent };

const UNIT_SEP = " · ";

/** Maximum chronological unique intents listed in the native hover tooltip. */
export const TOOLTIP_MAX_INTENTS = 8;

export type ToolFamily =
	| "files"
	| "searches"
	| "commands"
	| "edits"
	| "web"
	| "delegated";

export type ToolGroupHeaderInput = {
	/** True when this specific bar is the live pulsing tail (`segment.active`). */
	active: boolean;
	/**
	 * True while the enclosing turn/task is still in-flight (`segment.turnActive`).
	 * Earlier settled tool groups inside an active turn keep their dimmed latest
	 * intent; once the turn completes (`false`), every tool group switches cleanly
	 * to strictly past tense.
	 */
	turnActive?: boolean;
	intents: readonly string[];
	/**
	 * Explicit latest intent override (e.g. `null` when a close live wake is
	 * thinking before its first tool so `intents` from a prior lumped wake are
	 * not resurrected). Omitted (`undefined`) falls back to `latestToolIntent(intents)`.
	 */
	latestIntent?: string | null;
	activeTool?: ActiveToolFacts | null;
	actionCount: number;
	partial?: boolean;
	durationS?: number | null;
	singleFamily?: { family: ToolFamily; count: number } | null;
	label?: string | null;
	labelKind?: SegmentLabelKind["kind"] | null;
	group?: { count: number; spanS: number | null; family?: QuietGroupFamily } | null;
	receiptCount?: number | null;
	receiptSender?: string | null;
	locale?: string;
};

export type ToolGroupHeaderKind =
	| "intent"
	| "active-tool"
	| "thinking-gap"
	| "summary"
	| "receipt";

export type ToolGroupHeaderResult = {
	/** Primary single-line header text rendered inside `IntentShimmer`. */
	text: string;
	/** Semantic kind; `"thinking-gap"` arms `IntentShimmer`'s 400ms grace. */
	kind: ToolGroupHeaderKind;
	/** Multi-line native tooltip (`title`), or null when nothing extra to add. */
	tooltip: string | null;
};

/**
 * The `Thinking` header: the live bar's label while the model is between tool
 * calls, and (via `PendingTurnBar`) before the turn has any row at all. One
 * builder so the two states can never drift apart in copy or kind.
 */
export function buildThinkingHeader(): ToolGroupHeaderResult {
	return {
		text: messageRuntime.t("relay.transcript.tool_group.thinking"),
		kind: "thinking-gap",
		tooltip: null,
	};
}

/**
 * Compact spaced duration for tool-group bars (`10s`, `45s`, `1m 9s`, `2m`,
 * `1h 5m`). Sub-second positive settled totals clamp to `1s` via
 * `formatWorkedDuration` so `"Worked for 0s"` never renders.
 */
export function formatCompactDuration(seconds: number): string {
	if (!Number.isFinite(seconds) || seconds < 0) return "";
	const total = Math.trunc(seconds);
	if (total < 60) return `${total}s`;
	if (total < 3600) {
		const minutes = Math.floor(total / 60);
		const secs = total % 60;
		return secs ? `${minutes}m ${secs}s` : `${minutes}m`;
	}
	if (total < 86400) {
		const hours = Math.floor(total / 3600);
		const minutes = Math.floor((total % 3600) / 60);
		return minutes ? `${hours}h ${minutes}m` : `${hours}h`;
	}
	const days = Math.floor(total / 86400);
	if (days > 99) return "100d+";
	const hours = Math.floor((total % 86400) / 3600);
	return hours ? `${days}d ${hours}h` : `${days}d`;
}

function formatWorkedDuration(durationS: number): string {
	const clamped = durationS < 1 ? 1 : Math.round(durationS);
	return formatCompactDuration(clamped);
}

function formatPastFamily(family: ToolFamily, count: number): string {
	switch (family) {
		case "files":
			return messageRuntime.t("relay.transcript.tool_group.past_files", { count });
		case "commands":
			return messageRuntime.t("relay.transcript.tool_group.past_commands", { count });
		case "edits":
			return messageRuntime.t("relay.transcript.tool_group.past_edits", { count });
		case "web":
			return messageRuntime.t("relay.transcript.tool_group.past_web", { count });
		case "searches":
			return messageRuntime.t("relay.transcript.tool_group.past_searches", { count });
		case "delegated":
			return messageRuntime.t("relay.transcript.tool_group.past_tasks", { count });
	}
}

function formatWorkedSteps(actionCount: number, partial: boolean): string {
	return partial
		? messageRuntime.t("relay.transcript.tool_group.worked_steps_partial", { count: actionCount })
		: messageRuntime.t("relay.transcript.tool_group.worked_steps", { count: actionCount });
}

function withOptionalPrefix(prefix: string | null | undefined, body: string): string {
	return prefix ? `${prefix}${UNIT_SEP}${body}` : body;
}

function buildTooltip(
	input: ToolGroupHeaderInput,
	uniqueIntents: readonly string[],
	primaryText: string,
): string | null {
	const partial = input.partial === true;

	if (uniqueIntents.length > 0) {
		const lines = uniqueIntents.slice(0, TOOLTIP_MAX_INTENTS);
		const metaParts: string[] = [];
		if (input.actionCount > 1 || partial) {
			metaParts.push(formatWorkedSteps(input.actionCount, partial));
		}
		if (!partial && input.durationS != null && input.durationS >= 1) {
			metaParts.push(formatWorkedDuration(input.durationS));
		}
		if (metaParts.length > 0) {
			lines.push(metaParts.join(UNIT_SEP));
		}
		const joined = lines.join("\n");
		return joined === primaryText ? null : joined;
	}

	if (partial && input.actionCount > 0) {
		const partialLabel = messageRuntime.t("relay.transcript.fold.partial_label", {
			count: input.actionCount,
		});
		return partialLabel === primaryText ? null : partialLabel;
	}

	if (input.actionCount > 0 && !partial) {
		const parts: string[] = [];
		if (input.singleFamily) {
			parts.push(formatPastFamily(input.singleFamily.family, input.singleFamily.count));
		} else {
			parts.push(formatWorkedSteps(input.actionCount, false));
		}
		if (input.durationS != null && input.durationS >= 1) {
			parts.push(formatWorkedDuration(input.durationS));
		}
		const joined = parts.join(UNIT_SEP);
		return joined && joined !== primaryText ? joined : null;
	}

	return null;
}

export function buildToolGroupHeader(
	input: ToolGroupHeaderInput,
): ToolGroupHeaderResult {
	const partial = input.partial === true;
	const uniqueIntents = dedupeIntents(input.intents);
	// Respect explicit `null` (e.g. a close live wake thinking before its first
	// tool while `intents` retains the prior lumped wake's intents for tooltips),
	// falling back to `intents` only when `latestIntent` is omitted (`undefined`).
	const latestIntent =
		input.latestIntent !== undefined
			? normalizeIntent(input.latestIntent)
			: latestToolIntent(input.intents);
	const activeTool = input.activeTool ?? null;

	let text = "";
	let kind: ToolGroupHeaderKind = "summary";

	if (activeTool !== null && (input.active || (input.turnActive === true && input.group == null))) {
		// Approval/disconnect suppress motion, not the fact that the tool has yet to finish.
		const activeIntent = normalizeIntent(activeTool.intent);
		if (activeIntent !== null) {
			text = activeIntent;
			kind = "intent";
		} else if (activeTool.toolName.trim().toLowerCase() === "wait") {
			text = messageRuntime.t("relay.transcript.tool_group.waiting_for_jobs");
			kind = "active-tool";
		} else {
			text = messageRuntime.t("relay.transcript.tool_group.working");
			kind = "active-tool";
		}
	} else if (input.active) {
		if (input.actionCount > 0) {
			({ text, kind } = buildThinkingHeader());
		} else if (input.receiptSender && input.group == null) {
			text = messageRuntime.t("relay.transcript.tool_group.message_from", {
				name: input.receiptSender,
			});
			kind = "receipt";
		} else {
			text = input.label ?? messageRuntime.t("relay.transcript.tool_group.working");
			kind = "receipt";
		}
	} else if (
		input.turnActive === true &&
		input.actionCount > 0 &&
		input.group == null &&
		latestIntent !== null
	) {
		// Earlier settled bar inside a STILL-RUNNING turn: dimmed (no shimmer,
		// no live timer), keeps its latest present-tense intent until the turn ends.
		text = latestIntent;
		kind = "intent";
	} else if (input.group != null) {
		const receipts = input.receiptCount ?? input.group.count;
		const lead = input.label ?? messageRuntime.t("relay.transcript.label.messages");
		const countText = partial ? `${receipts}+` : `${receipts}`;
		const parts = [lead, countText];
		if (input.group.family === "wake") {
			// Wake groups display honest cumulative worked duration (never wall-
			// clock idle span across periodic wakes). Reuses existing localized
			// keys so all locale catalogues stay aligned.
			if (!partial && input.actionCount > 0 && input.durationS != null && input.durationS >= 1) {
				parts.push(
					messageRuntime.t("relay.transcript.tool_group.worked_for", {
						duration: formatWorkedDuration(input.durationS),
					}),
				);
			} else if (!partial && input.actionCount > 0) {
				parts.push(formatWorkedSteps(input.actionCount, false));
			}
		} else if (!partial && input.group.spanS != null && input.group.spanS >= 1) {
			parts.push(formatCompactDuration(input.group.spanS));
		}
		text = parts.join(UNIT_SEP);
		kind = "receipt";
	} else if (input.labelKind === "wake" && input.actionCount > 0) {
		const wakeLead = input.label ?? messageRuntime.t("relay.transcript.label.wake");
		if (!partial && input.durationS != null && input.durationS >= 1) {
			text = withOptionalPrefix(
				wakeLead,
				messageRuntime.t("relay.transcript.tool_group.worked_for", {
					duration: formatWorkedDuration(input.durationS),
				}),
			);
		} else {
			text = withOptionalPrefix(wakeLead, formatWorkedSteps(input.actionCount, partial));
		}
		kind = "summary";
	} else if (input.actionCount === 0) {
		if (input.receiptSender) {
			text = messageRuntime.t("relay.transcript.tool_group.message_from", {
				name: input.receiptSender,
			});
			kind = "receipt";
		} else if (input.label) {
			text = input.label;
			kind = "receipt";
		} else if (!partial && input.durationS != null && input.durationS >= 1) {
			text = messageRuntime.t("relay.transcript.tool_group.worked_for", {
				duration: formatWorkedDuration(input.durationS),
			});
			kind = "summary";
		} else {
			text = messageRuntime.t("relay.transcript.turn.condensed");
			kind = "summary";
		}
	} else if (!partial && input.durationS != null && input.durationS >= 1) {
		const worked = messageRuntime.t("relay.transcript.tool_group.worked_for", {
			duration: formatWorkedDuration(input.durationS),
		});
		text = withOptionalPrefix(input.label, worked);
		kind = "summary";
	} else if (!partial && input.singleFamily != null) {
		text = withOptionalPrefix(
			input.label,
			formatPastFamily(input.singleFamily.family, input.singleFamily.count),
		);
		kind = "summary";
	} else {
		text = withOptionalPrefix(input.label, formatWorkedSteps(input.actionCount, partial));
		kind = "summary";
	}

	const tooltip = buildTooltip(input, uniqueIntents, text);
	return { text, kind, tooltip };
}
