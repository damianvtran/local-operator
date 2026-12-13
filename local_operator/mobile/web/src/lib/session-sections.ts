import type { SessionSummary } from "../types";

/** A newer background turn can change mtime and the badge without delivering
 * a reply. Never use either as evidence for this mark or its position. */
export function unreadReply(row: SessionSummary): boolean {
	return Boolean(row.unseen && row.human_unread?.completion_token) || (row.agent_unread_at_ms ?? 0) > 0;
}

/** True when a session is parked on a blocking approval or legacy ask gate. */
export function isSessionBlockingGate(row: SessionSummary): boolean {
	// A modern queued ask mirrors the old pending card without blocking work.
	return Boolean(row.needs_attention && !(row.pending_kind === "ask" && row.asks_open !== undefined));
}

/** True when a session has active work in flight (turn, background work, or subagents). */
export function isSessionBusy(row: SessionSummary): boolean {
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
	// Peers attest to a queue without sharing a tally. Never sort by the
	// count: a partial answer leaves the conversation in the same tier.
	return row.asks_open === undefined ? row.pending_queued === true : row.asks_open > 0;
}

const sections = [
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

function position(row: SessionSummary, today: number, asking: boolean): [Section, number] {
	// Only open questions lift work into Unread. A retained reply alone does
	// not, and neither signal changes the card's independent activity marks.
	if (!asking && (isSessionBusy(row) || isSessionBlockingGate(row))) {
		return ["running", row.last_user_at || row.created_at || 0];
	}
	if (asking || unreadReply(row)) {
		const at = Math.max(row.human_unread?.at_ms ?? 0, row.agent_unread_at_ms ?? 0, row.ask_opened_at_ms ?? 0);
		return ["unread", at || (row.last_user_at || row.created_at || 0) * 1000];
	}
	const age = row.mtime > 0 ? today - day(new Date(row.mtime * 1000)) : Infinity;
	return [age <= 0 ? "today" : age === 1 ? "yesterday" : age < 7 ? "week" : "older", row.mtime];
}

/** Tag and search filtering are upstream. Keep tag mode's original row order,
 * and preserve the relay's order on equal clocks except for unread: a change
 * of broad rank after an unattended completion must not break those ties. */
export function sessionSections(rows: SessionSummary[], now = new Date()) {
	const today = day(now);
	const buckets = new Map<Section, { row: SessionSummary; time: number; asking: boolean }[]>();
	for (const row of rows) {
		const asking = isSessionAsking(row);
		const [key, time] = position(row, today, asking);
		const bucket = buckets.get(key) ?? [];
		bucket.push({ row, time, asking });
		buckets.set(key, bucket);
	}
	return sections.flatMap(([key, label]) => {
		const bucket = buckets.get(key);
		if (!bucket) return [];
		bucket.sort((a, b) => Number(b.asking) - Number(a.asking) || b.time - a.time ||
			(key === "unread" ? a.row.session_id.localeCompare(b.row.session_id) : 0));
		return [{ key, label, rows: bucket.map(({ row }) => row) }];
	});
}
