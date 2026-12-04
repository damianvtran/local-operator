// @vitest-environment happy-dom
//
// Regression: a multi-part ask (several questions, one request_id) must
// present tappable options on EVERY question. The card's transient state
// (busy/error/remember/draft) lives in component-local useState, and the
// daemon keeps `pending` non-null across questions (same request_id,
// question_index advanced), so unless the render site keys the card on
// request_id+question_index React reuses the instance and `busy` — set while
// answering question 1 — leaks into question 2, disabling every option.
// This test renders the REAL SessionScreen (the render site that owns the
// key), not PendingCard in isolation, so a reverted key fails here.
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { SessionScreen } from "./screens/session-view";
import type { PendingRequest, SessionProjection, TranscriptEntry } from "./types";

vi.mock("./api", () => ({
	getHistory: vi.fn(async () => ({ entries: [], has_more: false })),
	getSubagentHistory: vi.fn(async () => ({ entries: [], has_more: false })),
	getSubagentDetail: vi.fn(async () => null),
	imageUrl: vi.fn(() => ""),
	getCommands: vi.fn(async () => ({ commands: [] })),
	getSkills: vi.fn(async () => ({ skills: [] })),
	getModels: vi.fn(async () => ({ models: [] })),
	// THE CHIP'S TWO CALLS (the composer's working-directory cluster). Stubbed
	// like every other api function here rather than spread from the real module,
	// which would hand the unlisted callers a live fetch.
	getDirectories: vi.fn(async () => ({ home: "/Users/tester", recent: [], tmp: "" })),
	changeDirectory: vi.fn(async () => ({ ok: true, pid: 1, session_id: "s1" })),
	sendCommand: vi.fn(async () => ({ ok: true, detail: "answer accepted" })),
	markSessionSeen: vi.fn(async () => ({ ok: true })),
}));

/* SessionScreen subscribes to the projection store; the test is the store.
   Only the hooks the screen tree reads are faked — the rest of the module
   (drafts, stream plumbing) stays real so the render path is production. */
let slot: { projection: SessionProjection | null; connected: boolean } = {
	projection: null,
	connected: true,
};
vi.mock("./store", async (importOriginal) => {
	const actual = await importOriginal<typeof import("./store")>();
	return {
		...actual,
		useProjection: vi.fn(() => slot),
		retainProjectionStream: vi.fn(() => () => {}),
		/* Returns the refcount unsubscribe, as the real one does, so a test that
		   unmounts exercises the effect's cleanup path rather than a no-op
		   (review round 2, N2-1). */
		retainSessionListStream: vi.fn(() => () => {}),
	};
});

function pendingQuestion(index: number, total: number): PendingRequest {
	return {
		request_id: "req-multi",
		kind: "ask",
		title: `Question ${index + 1}`,
		detail: "",
		options: [
			{ label: `opt-${index}-a`, description: "" },
			{ label: `opt-${index}-b`, description: "" },
		],
		secret: false,
		question_index: index,
		question_total: total,
	};
}

function projection(pending: PendingRequest | null): SessionProjection {
	return {
		session_id: "s1",
		pid: 1,
		kind: "tui",
		conversation_name: "Multi",
		cwd: "",
		model_label: "",
		model_selector: "",
		effort: "",
		effort_ladder: [],
		streaming: false,
		activity: "",
		activity_started_s: 0,
		stop_reason: "",
		queued_count: 0,
		ended: false,
		degraded: false,
		transcript: [],
		todos: [],
		subagents: [],
		pending,
		// pending_count is the parallel-approval queue length (len of the
		// daemon's pending queue), NOT the question count — an ask always
		// fronts exactly one pending question, so it stays 1 here regardless
		// of question_total. It drives the card's "1 of N" approvals badge,
		// not the "Question N of M" counter.
		pending_count: 1,
		usage: {},
		version: 1,
	} satisfies SessionProjection;
}

const { sendCommand } = await import("./api");
const { getDraft } = await import("./store");

it("keeps one composer Stop and preserves inline intent through approvals and outages", async () => {
	const prompt: TranscriptEntry = {
		id: "prompt", kind: "user", text: "Build", final: true,
		tool_call_id: "", tool_name: "", tool_state: "done", summary: "", intent: "",
		diff_added: 0, diff_removed: 0, elapsed_s: 0, error: "", details: {},
	};
	const call: TranscriptEntry = {
		...prompt, id: "call", kind: "tool", text: "", tool_call_id: "c1",
		tool_name: "bash", tool_state: "running", summary: "pnpm build", intent: "Building bundle",
	};
	const live = { ...projection(null), streaming: true, activity: "Building bundle", transcript: [prompt, call] };
	slot = { projection: { ...live, transcript: [prompt] }, connected: true };
	const { container, rerender } = render(<SessionScreen sessionId="s1" />);
	const active = () => container.querySelector("[data-tool-group-active]");
	const label = () => container.querySelector(".lo-intent-shimmer-base")?.textContent;
	const stops = () => screen.queryAllByRole("button", { name: /^stop/i });
	// Until the first tool arrives, the header still reports the turn as running.
	expect(active()).toBeNull();
	expect(screen.getByRole("button", { name: /live · working/i })).toBeTruthy();

	slot.projection = live;
	rerender(<SessionScreen sessionId="s1" />);
	expect(active()).not.toBeNull();
	expect(label()).toBe("Building bundle");
	// The only Stop belongs to the composer and stays reachable while reading history.
	expect(stops()).toHaveLength(1);
	const [stop] = stops();
	expect(stop.getAttribute("data-role")).toBe("stop");
	expect(stop.closest(".lo-scroll")).toBeNull();
	expect(container.querySelector("[data-working-stop]")).toBeNull();

	const approval: PendingRequest = { ...pendingQuestion(0, 1), kind: "approval" };
	slot.projection = { ...live, pending: approval, transcript: [prompt, { ...call, intent: "" }] };
	rerender(<SessionScreen sessionId="s1" />);
	expect(active()).toBeNull();
	expect(label()).toBe("Working");
	expect(screen.getByRole("button", { name: /^approve$/i }).hasAttribute("disabled")).toBe(false);
	expect(screen.getByRole("button", { name: /^deny$/i }).hasAttribute("disabled")).toBe(false);
	expect(stops()).toEqual([stop]);
	expect(container.querySelector("[data-working-stop]")).toBeNull();

	// The last accepted frame can be in a gap between calls when transport drops.
	const completedCall = { ...call, tool_state: "done" as const };
	slot = { projection: { ...live, transcript: [prompt, completedCall] }, connected: false };
	rerender(<SessionScreen sessionId="s1" />);
	expect(active()).toBeNull();
	expect(label()).toBe("Building bundle");

	const answer: TranscriptEntry = { ...prompt, id: "answer", kind: "assistant", text: "Built." };
	slot = { projection: { ...live, streaming: false, transcript: [prompt, completedCall, answer] }, connected: true };
	rerender(<SessionScreen sessionId="s1" />);
	expect(label()).toBe("Ran 1 command");
	expect(stops()).toHaveLength(0);
	expect(container.querySelector("[data-working-stop]")).toBeNull();

	const followUp = { ...prompt, id: "follow-up", text: "Build again" };
	slot.projection = { ...live, transcript: [prompt, completedCall, answer, followUp] };
	rerender(<SessionScreen sessionId="s1" />);
	const field = screen.getByRole<HTMLTextAreaElement>("textbox");
	fireEvent.change(field, { target: { value: "Keep this draft" } });
	expect(stops()).toHaveLength(1);
	const [secondary] = stops();
	const steer = screen.getByRole("button", { name: /^steer$/i });
	expect(secondary.parentElement).toBe(steer.parentElement);
	expect(container.querySelector("[data-working-stop]")).toBeNull();
	fireEvent.click(secondary);
	await waitFor(() => expect(sendCommand).toHaveBeenCalledExactlyOnceWith("s1", { op: "abort" }));
	expect(screen.getByRole("button", { name: /^stopping$/i }).getAttribute("aria-busy")).toBe("true");
	expect(field.value).toBe("Keep this draft");
	expect(getDraft("s1")).toBe("Keep this draft");
});

afterEach(() => {
	cleanup();
	localStorage.clear();
	vi.clearAllMocks();
	slot = { projection: null, connected: true };
});

describe("SessionScreen multi-part ask", () => {
	it("keeps question 2 options tappable after answering question 1", async () => {
		const { rerender } = render(
			<SessionScreen sessionId="s1" />,
		);
		slot = { projection: projection(pendingQuestion(0, 2)), connected: true };
		rerender(<SessionScreen sessionId="s1" />);
		expect(screen.getByText("Question 1 of 2")).toBeTruthy();

		// Answer question 1. sendCommand resolves, the daemon advances the
		// picker, and the projection repaints to question 2 — same
		// request_id, question_index 1. `pending` never goes null.
		fireEvent.click(screen.getByRole("button", { name: /opt-0-a/ }));
		await waitFor(() =>
			expect(sendCommand).toHaveBeenCalledWith("s1", {
				op: "ask_answer",
				request_id: "req-multi",
				value: "opt-0-a",
				question_index: 0,
			}),
		);

		slot = { projection: projection(pendingQuestion(1, 2)), connected: true };
		rerender(<SessionScreen sessionId="s1" />);
		expect(screen.getByText("Question 2 of 2")).toBeTruthy();

		// The bug: the card instance was reused, busy stayed true, and every
		// option rendered disabled. A remount (render-site key) resets it.
		const q2 = screen.getByRole("button", { name: /opt-1-a/ });
		expect(q2.hasAttribute("disabled")).toBe(false);

		fireEvent.click(q2);
		await waitFor(() =>
			expect(sendCommand).toHaveBeenLastCalledWith("s1", {
				op: "ask_answer",
				request_id: "req-multi",
				value: "opt-1-a",
				question_index: 1,
			}),
		);
	});
});
