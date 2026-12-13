import type { AttentionUnreadConversation, CompletionAttention, HumanUnread, SessionSummary } from "../types";

function validRevision(revision: unknown): revision is [number, number] {
	return Array.isArray(revision) && revision.length === 2 && revision.every(Number.isSafeInteger) &&
		revision[0] > 0 && revision[1] >= 0 && revision[1] <= revision[0];
}

/** The badge enumerates broad activity at press time. Where a row rendered
 * a specific answer we can only ever ask about THAT token. A competing
 * human reply will supersede it under the owner's write transaction. */
export function listReceipt(row: SessionSummary, head: AttentionUnreadConversation, supported: boolean) {
	const reply = row.human_unread;
	// A broad-only row has no token of its own. Refuse a badge that has
	// moved since paint (e.g. the first reply arrived during the gesture).
	// Older relays have no list clock; keep their explicit broad action.
	const rendered = row.completion_revision;
	if (!reply && rendered !== undefined && (!validRevision(rendered) || !validRevision(head.revision) ||
		rendered[0] !== head.revision[0] || rendered[1] !== head.revision[1])) return null;
	const completion_token = reply ? reply.completion_token : head.completion_token;
	if (!completion_token) return null;
	const item = { session_id: row.session_id, completion_token };
	if (!reply || completion_token === head.completion_token) return item;
	if (!supported || !validRevision(head.revision) || !Number.isSafeInteger(reply.sequence) ||
		reply.sequence <= head.revision[1] || reply.sequence >= head.revision[0]) return null;
	return { ...item, target: "human_unread" as const };
}

/** Match the rendered token's sequence exactly. A later, independent read
 * may be real, but it does not prove this receipt landed as requested. */
export function confirmsRead(
	sessionId: string,
	head: { completion_token: string | null; revision: [number, number] },
	reply: HumanUnread | null | undefined,
	settled: CompletionAttention | undefined,
): boolean {
	if (!settled || settled.conversation_id !== `session/${sessionId}` ||
		!validRevision(settled.revision) || !validRevision(head.revision)) return false;
	const [latest, through] = settled.revision;
	const requested = reply?.sequence ?? head.revision[0];
	if (through !== requested || requested > head.revision[0] || through < head.revision[1] ||
		latest < head.revision[0] || settled.human_unread != null) return false;
	if (reply && reply.completion_token !== head.completion_token) {
		return requested < head.revision[0] && settled.human_unread === null && settled.unseen === true &&
			typeof settled.completion_token === "string" && settled.completion_token.length > 0 &&
			settled.completion_token !== reply.completion_token;
	}
	return latest === requested && settled.unseen === false && settled.completion_token === head.completion_token;
}
