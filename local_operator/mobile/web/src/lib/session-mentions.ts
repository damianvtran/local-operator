/**
 * Shared inline session-mention contract (`[Name](session://<session_id>)`).
 *
 * Matches `local_operator/session/mentions.py` byte-for-byte so malformed or
 * hostile targets (`session://../escape`, query/fragment, whitespace, control
 * chars) degrade cleanly to plain label text instead of navigating.
 */
import type { SessionSummary } from "../types";
import {
	isSessionAsking,
	isSessionBlockingGate,
	isSessionBusy,
	unreadReply,
} from "./session-sections";

/** 1–64 ASCII alphanumerics/hyphen/underscore, starting with an alphanumeric. */
export const SESSION_ID_RE = /^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$/;

/** Valid `session://<session_id>` href (case-insensitive scheme, strict id). */
export const SESSION_HREF_RE = /^session:\/\/([A-Za-z0-9][A-Za-z0-9_-]{0,63})$/i;

const SESSION_SCHEME_RE = /^\s*session:/i;

/** Return `session_id` for a valid `session://<id>` href, or `null`. */
export function parseSessionHref(href: string): string | null {
	const match = SESSION_HREF_RE.exec(href);
	return match ? match[1] : null;
}

/** True for any `session:` href (valid or malformed), used to strip unsafe links. */
export function isSessionScheme(href: string): boolean {
	return SESSION_SCHEME_RE.test(href);
}

/**
 * Display label precedence:
 *   1. live `conversation_name` (trimmed, non-empty)
 *   2. markdown `[Label]` (trimmed, non-empty)
 *   3. `session_id.slice(0, 8)`
 */
export function sessionMentionLabel(
	sessionId: string,
	fallbackLabel: string,
	liveName?: string | null,
): string {
	const live = typeof liveName === "string" ? liveName.trim() : "";
	if (live) return live;
	const fallback = fallbackLabel.trim();
	if (fallback) return fallback;
	return sessionId.slice(0, 8);
}

export type SessionMentionStatus =
	| "running"
	| "attention"
	| "degraded"
	| "error"
	| "unread"
	| "ended"
	| "idle"
	| "unknown";

/** Derive one compact status bucket for both the inline pill glyph and hover card. */
export function sessionMentionStatus(row: SessionSummary | undefined): SessionMentionStatus {
	if (!row) return "unknown";
	if (row.degraded || row.reachable === false) return "degraded";
	if (row.unseen && (row.human_unread?.kind ?? row.completion_kind) === "error") return "error";
	if (isSessionBlockingGate(row)) return "attention";
	if (!row.ended && !row.leaving && isSessionBusy(row)) return "running";
	// Resting sessions with an open queued ask still wait on the operator
	// ("Waiting for you"), while busy sessions keep their running spinner above.
	if (isSessionAsking(row)) return "attention";
	if (unreadReply(row)) return "unread";
	if (row.ended) return "ended";
	return "idle";
}

/** Compact path display for hover cards (`/Users/alice/work/app` -> `~/work/app`). */
export function shortenMentionPath(cwd: string): string {
	const trimmed = cwd.trim();
	if (!trimmed) return "";
	const homeShort = trimmed.replace(/^\/(?:Users|home)\/[^/]+(?=\/|$)/, "~");
	const parts = homeShort.split("/").filter(Boolean);
	if (parts.length <= 3) return homeShort;
	const prefix = homeShort.startsWith("~") ? "~/" : "/";
	return `${prefix}…/${parts.slice(-2).join("/")}`;
}
