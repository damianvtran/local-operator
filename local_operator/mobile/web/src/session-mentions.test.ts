import { describe, expect, it } from "vitest";
import {
	isSessionScheme,
	parseSessionHref,
	sessionMentionLabel,
	sessionMentionStatus,
	shortenMentionPath,
} from "./lib/session-mentions";
import { reuseSessions } from "./store";
import type { SessionSummary } from "./types";

function summary(over: Partial<SessionSummary>): SessionSummary {
	return {
		session_id: "a1b2c3d4e5f6",
		section: "active",
		conversation_name: "Build fix",
		cwd: "/Users/damian/work/local-operator",
		model_label: "claude-sonnet-4",
		streaming: false,
		needs_attention: false,
		unseen: false,
		pending_kind: "",
		subagents_running: 0,
		subagents_queued: 0,
		todos_open: 0,
		mtime: 1_700_000_000,
		...over,
	};
}

describe("parseSessionHref", () => {
	it.each([
		["session://a", "a"],
		["session://a1b2c3d4e5f6", "a1b2c3d4e5f6"],
		["SESSION://Rel_01-abc", "Rel_01-abc"],
		["Session://0_9-aZ", "0_9-aZ"],
		[`session://${"a".repeat(64)}`, "a".repeat(64)],
	])("accepts valid href %s", (href, expected) => {
		expect(parseSessionHref(href)).toBe(expected);
		expect(isSessionScheme(href)).toBe(true);
	});

	it.each([
		"",
		"session://",
		"session://-dash",
		"session://_under",
		`session://${"a".repeat(65)}`,
		"session://../escape",
		"session://a/b",
		"session://a.b",
		"session://..",
		"session://abc?q=1",
		"session://abc#frag",
		"session://abc%20def",
		"session://abc def",
		"session://abc\tdef",
		"session://abc\n",
		"session://abc\r",
		"session://abc\x00",
		" session://abc",
		"session://abc ",
		"session:abc",
		"session:///abc",
		"session://café",
		"https://example.com",
		"javascript:alert(1)",
		"conversation://abc",
	])("rejects invalid or hostile href %j", (href) => {
		expect(parseSessionHref(href)).toBeNull();
	});

	it("identifies session: scheme even when malformed", () => {
		expect(isSessionScheme("SESSION://../bad")).toBe(true);
		expect(isSessionScheme("  session:bad")).toBe(true);
		expect(isSessionScheme("https://session.example.com")).toBe(false);
		expect(isSessionScheme("conversation://abc")).toBe(false);
	});
});

describe("sessionMentionLabel", () => {
	it("prefers trimmed live conversation_name over markdown label over short id", () => {
		expect(sessionMentionLabel("a1b2c3d4e5f6", "Old name", "  Live name  ")).toBe("Live name");
		expect(sessionMentionLabel("a1b2c3d4e5f6", "  Fallback  ", "   ")).toBe("Fallback");
		expect(sessionMentionLabel("a1b2c3d4e5f6", "   ", undefined)).toBe("a1b2c3d4");
	});
});

describe("sessionMentionStatus", () => {
	it("maps every live session state accurately", () => {
		expect(sessionMentionStatus(undefined)).toBe("unknown");
		expect(sessionMentionStatus(summary({ degraded: true, running: true }))).toBe("degraded");
		expect(sessionMentionStatus(summary({ locality: "remote", reachable: false }))).toBe("degraded");
		expect(
			sessionMentionStatus(summary({ unseen: true, completion_kind: "error" })),
		).toBe("error");
		expect(
			sessionMentionStatus(summary({ needs_attention: true, pending_kind: "approval" })),
		).toBe("attention");
		// Modern queued ask is non-blocking, so a running session stays running.
		expect(
			sessionMentionStatus(
				summary({
					streaming: true,
					needs_attention: true,
					pending_kind: "ask",
					asks_open: 1,
				}),
			),
		).toBe("running");
		expect(sessionMentionStatus(summary({ background_work: true }))).toBe("running");
		expect(sessionMentionStatus(summary({ subagents_running: 2 }))).toBe("running");
		expect(sessionMentionStatus(summary({ subagents_queued: 1 }))).toBe("running");
		// Resting session with an open queued ask needs operator attention ("Waiting for you").
		expect(sessionMentionStatus(summary({ asks_open: 1 }))).toBe("attention");
		expect(sessionMentionStatus(summary({ pending_queued: true }))).toBe("attention");
		// Explicit local zero count overrides a stale peer pending_queued flag (PR #5212 parity).
		expect(
			sessionMentionStatus(summary({ asks_open: 0, pending_queued: true })),
		).toBe("idle");
		expect(sessionMentionStatus(summary({ agent_unread_at_ms: 1234 }))).toBe("unread");
		expect(sessionMentionStatus(summary({ ended: true }))).toBe("ended");
		expect(sessionMentionStatus(summary({}))).toBe("idle");
	});
});

describe("shortenMentionPath", () => {
	it("shortens home paths and deeply nested folders cleanly", () => {
		expect(shortenMentionPath("")).toBe("");
		expect(shortenMentionPath("/Users/damian/local-operator")).toBe("~/local-operator");
		expect(shortenMentionPath("/Users/damian/a/b/c/repo")).toBe("~/…/c/repo");
		expect(shortenMentionPath("/var/log/app/sub/deep")).toBe("/…/sub/deep");
	});
});

describe("reuseSessions", () => {
	it("preserves exact object references for unchanged rows and replaces mutated rows", () => {
		const rowA = summary({ session_id: "sess_a", conversation_name: "Alpha", streaming: false });
		const rowB = summary({
			session_id: "sess_b",
			conversation_name: "Beta",
			tags: [{ id: "t1", name: "Ops" }],
		});
		const first = reuseSessions([rowA, rowB], new Map());

		// Next frame: sess_a starts streaming; sess_b is freshly parsed JSON with identical values.
		const nextA = summary({ session_id: "sess_a", conversation_name: "Alpha", streaming: true });
		const nextB = summary({
			session_id: "sess_b",
			conversation_name: "Beta",
			tags: [{ id: "t1", name: "Ops" }],
		});
		const second = reuseSessions([nextA, nextB], first.byId);

		expect(second.byId.get("sess_a")).toBe(nextA);
		expect(second.byId.get("sess_a")).not.toBe(rowA);
		// Unchanged row keeps exact identity across frames.
		expect(second.byId.get("sess_b")).toBe(rowB);
		expect(second.list[1]).toBe(rowB);

		// Nested field mutation replaces the row reference.
		const nextBTagged = summary({
			session_id: "sess_b",
			conversation_name: "Beta",
			tags: [{ id: "t2", name: "Urgent" }],
		});
		const third = reuseSessions([nextA, nextBTagged], second.byId);
		expect(third.byId.get("sess_b")).toBe(nextBTagged);
		expect(third.byId.get("sess_b")).not.toBe(rowB);
	});
});
