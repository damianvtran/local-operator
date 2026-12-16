import type { SessionSummary } from "../types";

/** A newer background turn can change mtime and the badge without delivering
 * a reply. Never use either as evidence for this mark or its position. */
export function unreadReply(row: SessionSummary): boolean {
	return Boolean(row.unseen && row.human_unread?.completion_token) || (row.agent_unread_at_ms ?? 0) > 0;
}

/** True when a session is parked on a blocking approval or legacy ask gate. */
export function isSessionBlockingGate(row: SessionSummary): boolean {
	if (row.locality === "remote" && row.reachable === false) return false;
	if (isSessionWedged(row)) return false;
	// A modern queued ask mirrors the old pending card without blocking work.
	return Boolean(row.needs_attention && !(row.pending_kind === "ask" && row.asks_open !== undefined));
}

/** True when a session has active work in flight (turn, background work, or subagents). */
export function isSessionBusy(row: SessionSummary): boolean {
	if (isSessionWedged(row)) return false;
	return Boolean(
		row.running ||
			row.streaming ||
			row.background_work ||
			(row.subagents_running ?? 0) > 0 ||
			(row.subagents_queued ?? 0) > 0,
	);
}

/** True when a session has an open queued ask (local count or peer attestation). */
export function isSessionAsking(row: SessionSummary): boolean {
	if (row.locality === "remote" && row.reachable === false) return false;
	// Peers attest to a queue without sharing a tally. Never sort by the
	// count: a partial answer leaves the conversation in the same tier.
	return row.asks_open === undefined ? row.pending_queued === true : row.asks_open > 0;
}

/** True when a local session carries an unread high-priority explicit agent notify item. */
export function isSessionUrgentNotice(row: SessionSummary): boolean {
	return row.locality !== "remote" && (row.agent_urgent_at_ms ?? 0) > 0;
}

/** True when a reachable session's owner heartbeat has gone stale (wedged). */
export function isSessionWedged(row: SessionSummary): boolean {
	return (row.locality !== "remote" || row.reachable !== false) && row.live_state === "wedged";
}

/** True when a session has a direct unread error completion (or legacy error unseen). */
export function isDirectUnreadError(row: SessionSummary): boolean {
	if (!row.unseen) return false;
	if (row.human_unread !== undefined) return row.human_unread?.kind === "error";
	return row.completion_kind === "error";
}

/** Lane 0–3 when this row belongs in `Needs you`, or `null` otherwise.
 *  Lane 0: blocking gate (approval / legacy blocking question)
 *  Lane 1: open queued ask
 *  Lane 2: unread `notify(priority="high")`
 *  Lane 3: direct unread error while not actively busy or wedged.
 *  Wedged runtimes (stale health check) stay in `Running` or `Pinned` rather
 *  than elevating into `Needs you` unless an independent ask or urgent notice
 *  puts them there. */
export function needsYouLane(row: SessionSummary): 0 | 1 | 2 | 3 | null {
	if (isSessionBlockingGate(row)) return 0;
	if (isSessionAsking(row)) return 1;
	if (isSessionUrgentNotice(row)) return 2;
	if (isDirectUnreadError(row) && !isSessionBusy(row) && !isSessionWedged(row)) return 3;
	return null;
}

/** True when a session belongs in the top `Needs you` section. */
export function isSessionNeedsYou(row: SessionSummary): boolean {
	return needsYouLane(row) !== null;
}

/** Lane-specific event clock (epoch ms) used to order rows inside `Needs you`. */
export function needsYouOrderMs(row: SessionSummary, lane: 0 | 1 | 2 | 3): number {
	const fallback = (row.last_user_at || row.created_at || 0) * 1000;
	if (lane === 1) return row.ask_opened_at_ms || fallback;
	if (lane === 2) return row.agent_urgent_at_ms || fallback;
	if (lane === 3) return row.human_unread?.at_ms || fallback;
	return fallback;
}

/** Sort rows inside `Needs you` by `(lane, -eventMs, session_id)`. */
export function sortNeedsYouRows(rows: SessionSummary[]): SessionSummary[] {
	return [...rows].sort((a, b) => {
		const laneA = needsYouLane(a) ?? 99;
		const laneB = needsYouLane(b) ?? 99;
		if (laneA !== laneB) return laneA - laneB;
		const timeA = laneA <= 3 ? needsYouOrderMs(a, laneA as 0 | 1 | 2 | 3) : 0;
		const timeB = laneB <= 3 ? needsYouOrderMs(b, laneB as 0 | 1 | 2 | 3) : 0;
		return timeB - timeA || a.session_id.localeCompare(b.session_id);
	});
}

/** True when a session has a passive unread completion (direct non-error, or legacy non-error). */
export function hasPassiveUnreadCompletion(row: SessionSummary): boolean {
	if (!row.unseen || isDirectUnreadError(row)) return false;
	if (row.human_unread !== undefined) {
		return Boolean(row.human_unread?.completion_token && row.human_unread.kind !== "error");
	}
	return row.completion_kind !== "error";
}

/** True when a session belongs in passive `Unread` (non-error completion or normal notify, never `Needs you`). */
export function isPassiveUnread(row: SessionSummary): boolean {
	if (isSessionNeedsYou(row)) return false;
	return hasPassiveUnreadCompletion(row) || (row.agent_unread_at_ms ?? 0) > 0;
}

/** True when bulk `Mark all read` may acknowledge this row (passive unseen completion only). */
export function isAckablePassiveUnread(row: SessionSummary): boolean {
	return !isSessionNeedsYou(row) && hasPassiveUnreadCompletion(row);
}

const sections = [
	["needs_you", "relay.chrome.list.section.needs_you"],
	["unread", "relay.chrome.list.section.unread"],
	["running", "relay.chrome.list.section.running"],
	["today", "relay.notifications.section.today"],
	["yesterday", "relay.notifications.section.yesterday"],
	["week", "relay.chrome.list.section.week"],
	["older", "relay.chrome.list.section.older"],
] as const;
type Section = (typeof sections)[number][0];

// Compare local calendar dates on a fixed-length axis. Real local midnights
// can be 23 or 25 hours apart; This week is seven dates including today.
function day(date: Date): number {
	return Date.UTC(date.getFullYear(), date.getMonth(), date.getDate()) / 86_400_000;
}

function position(row: SessionSummary, today: number): [Section, number, number] {
	const lane = needsYouLane(row);
	if (lane !== null) {
		return ["needs_you", needsYouOrderMs(row, lane), lane];
	}
	if (isSessionBusy(row) || isSessionWedged(row)) {
		return ["running", row.last_user_at || row.created_at || 0, 0];
	}
	if (isPassiveUnread(row)) {
		const at = Math.max(row.human_unread?.at_ms ?? 0, row.agent_unread_at_ms ?? 0);
		return ["unread", at || (row.last_user_at || row.created_at || 0) * 1000, 0];
	}
	const age = row.mtime > 0 ? today - day(new Date(row.mtime * 1000)) : Infinity;
	return [age <= 0 ? "today" : age === 1 ? "yesterday" : age < 7 ? "week" : "older", row.mtime, 0];
}

/** Tag and search filtering are upstream. Keep tag mode's original row order,
 * and preserve the relay's order on equal clocks except for needs_you/unread: a
 * change of broad rank after an unattended completion must not break those ties. */
export function sessionSections(rows: SessionSummary[], now = new Date()) {
	const today = day(now);
	const buckets = new Map<Section, { row: SessionSummary; time: number; lane: number }[]>();
	for (const row of rows) {
		const [key, time, lane] = position(row, today);
		const bucket = buckets.get(key) ?? [];
		bucket.push({ row, time, lane });
		buckets.set(key, bucket);
	}
	return sections.flatMap(([key, label]) => {
		const bucket = buckets.get(key);
		if (!bucket) return [];
		bucket.sort(
			(a, b) =>
				(key === "needs_you" ? a.lane - b.lane : 0) ||
				b.time - a.time ||
				(key === "needs_you" || key === "unread" ? a.row.session_id.localeCompare(b.row.session_id) : 0),
		);
		return [{ key, label, rows: bucket.map(({ row }) => row) }];
	});
}
