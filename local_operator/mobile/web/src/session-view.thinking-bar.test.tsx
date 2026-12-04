// @vitest-environment happy-dom
//
// ONE LIVE INDICATOR PER MAIN-SESSION TURN, from submit to settle.
//
// PR #4805 removed the standalone working row above the composer, which left a
// window with NOTHING moving: from the user's message until the first tool row,
// the grouped turn bar does not exist yet. The fix paints the turn bar's own
// first state (`PendingTurnBar`: the same shimmering `Thinking` and live clock,
// no chevron because nothing can expand) and hands the slot to the real grouped
// bar when a row can carry it. These tests drive the REAL SessionScreen so the
// opt-in (`liveThinkingBar`), the gate (`activeBlocked`) and the handoff are
// exercised through the path production uses, not through a bare Transcript.
import { act, cleanup, render } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { Transcript } from "./components/transcript";
import { composeCondensedEntries, probeNewestTurn } from "./lib/condense-view";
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
	getDirectories: vi.fn(async () => ({ home: "/Users/tester", recent: [], tmp: "" })),
	changeDirectory: vi.fn(async () => ({ ok: true, pid: 1, session_id: "s1" })),
	sendCommand: vi.fn(async () => ({ ok: true, detail: "answer accepted" })),
	markSessionSeen: vi.fn(async () => ({ ok: true })),
}));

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
		retainSessionListStream: vi.fn(() => () => {}),
	};
});

const row = (over: Partial<TranscriptEntry>): TranscriptEntry => ({
	id: "x", kind: "assistant", text: "", final: true,
	tool_call_id: "", tool_name: "", tool_state: "done", summary: "", intent: "",
	diff_added: 0, diff_removed: 0, elapsed_s: 0, error: "", details: {},
	...over,
});
const prompt = row({ id: "prompt", kind: "user", text: "Look up the PQC advisories" });
const reasoning = row({ id: "rz1", kind: "reasoning", text: "Check NIST first.", final: false });
const lead = row({ id: "lead", kind: "assistant", text: "", stop_reason: "toolUse", calls_tools: true });
const tool = (state: TranscriptEntry["tool_state"], intent = "Search advisories") =>
	row({ id: "call", kind: "tool", tool_call_id: "c1", tool_name: "web_search", tool_state: state, intent, summary: "NIST" });

function projection(over: Partial<SessionProjection>): SessionProjection {
	return {
		session_id: "s1", pid: 1, kind: "daemon", conversation_name: "Thinking", cwd: "/tmp/project",
		model_label: "mock-model", model_selector: "mock", effort: "", effort_ladder: [],
		streaming: true, activity: "thinking", activity_started_s: 0, stop_reason: "", queued_count: 0,
		ended: false, degraded: false, transcript: [prompt], todos: [], subagents: [],
		pending: null, pending_count: 0, usage: {}, version: 1,
		...over,
	} satisfies SessionProjection;
}

function approval(): PendingRequest {
	return {
		request_id: "req-1", kind: "approval", title: "Run a command", detail: "", options: [],
		secret: false, question_index: 0, question_total: 1,
	};
}

function mount(over: Partial<SessionProjection>, connected = true) {
	slot = { projection: projection(over), connected };
	const view = render(<SessionScreen sessionId="s1" />);
	const next = (more: Partial<SessionProjection>, nextConnected = connected) => {
		slot = { projection: projection(more), connected: nextConnected };
		view.rerender(<SessionScreen sessionId="s1" />);
	};
	const root = view.container;
	return {
		...view,
		next,
		pendingBar: () => root.querySelectorAll("[data-pending-turn-bar]"),
		groupedBars: () => root.querySelectorAll("[data-condense-header]"),
		/** Every element that says "Thinking" in the transcript column. */
		thinkingLabels: () =>
			Array.from(root.querySelectorAll(".lo-intent-shimmer-base")).filter((el) => el.textContent === "Thinking"),
		/** The working line this PR must not bring back, anywhere in the screen. */
		strayWorkingLine: () => root.querySelector("[data-working-stop], [role=progressbar]"),
	};
}

beforeEach(() => {
	vi.useFakeTimers({ toFake: ["Date", "setInterval", "clearInterval", "setTimeout", "clearTimeout"] });
});
afterEach(() => {
	cleanup();
	vi.useRealTimers();
	localStorage.clear();
	vi.clearAllMocks();
	slot = { projection: null, connected: true };
});

describe("the main session's one live indicator", () => {
	it("paints the shimmering Thinking bar between submit and the first row", () => {
		const view = mount({});
		expect(view.pendingBar()).toHaveLength(1);
		const bar = view.pendingBar()[0] as HTMLElement;
		expect(bar.querySelector(".lo-intent-shimmer-base")?.textContent).toBe("Thinking");
		expect(bar.querySelector(".lo-intent-shimmer")?.getAttribute("data-active")).toBe("true");
		// Nothing can expand yet: no button, no chevron, no second element.
		expect(bar.querySelector("button, svg")).toBeNull();
		expect(view.groupedBars()).toHaveLength(0);
		expect(view.strayWorkingLine()).toBeNull();
	});

	it("keeps the bar through reasoning-only streaming (an empty assistant row is no carrier)", () => {
		const view = mount({ transcript: [prompt, reasoning] });
		expect(view.pendingBar()).toHaveLength(1);
		expect(view.thinkingLabels()).toHaveLength(1);
	});

	it("shows the live clock from the projection's age, withheld under 10 s like the grouped bar", () => {
		const view = mount({ activity_started_s: 4 });
		expect(view.pendingBar()[0].querySelector("[data-tool-group-elapsed]")).toBeNull();
		act(() => { vi.advanceTimersByTime(7000); });
		expect(view.pendingBar()[0].querySelector("[data-tool-group-elapsed]")?.textContent).toBe("11s");
		act(() => { vi.advanceTimersByTime(3000); });
		expect(view.pendingBar()[0].querySelector("[data-tool-group-elapsed]")?.textContent).toBe("14s");
	});

	it("hands off to the ONE grouped bar when a tool row arrives, with no duplicate and a continuous clock", () => {
		const view = mount({ activity_started_s: 15 });
		act(() => { vi.advanceTimersByTime(3000); });
		expect(view.pendingBar()[0].querySelector("[data-tool-group-elapsed]")?.textContent).toBe("18s");

		// The first tool starts a NEW phase: the projection's phase age restarts at 0.
		view.next({ transcript: [prompt, lead, tool("running")], activity: "Search advisories", activity_started_s: 0 });
		expect(view.pendingBar()).toHaveLength(0);
		expect(view.groupedBars()).toHaveLength(1);
		expect(view.thinkingLabels()).toHaveLength(0);
		const bar = view.groupedBars()[0].closest("[data-condensed-turn]") as HTMLElement;
		expect(bar.querySelector(".lo-intent-shimmer-base")?.textContent).toBe("Search advisories");
		// It reads 18s, not 0s: the bar settles into the grouped style, it does not restart.
		expect(bar.querySelector("[data-tool-group-elapsed]")?.textContent).toBe("18s");
		expect(view.strayWorkingLine()).toBeNull();

		// Between calls the grouped bar itself says Thinking: still exactly one element.
		view.next({ transcript: [prompt, lead, tool("done")], activity: "thinking", activity_started_s: 1 });
		// `IntentShimmer` holds the previous intent for its 400 ms thinking-gap grace.
		act(() => { vi.advanceTimersByTime(450); });
		expect(view.pendingBar()).toHaveLength(0);
		expect(view.groupedBars()).toHaveLength(1);
		expect(view.thinkingLabels()).toHaveLength(1);
	});

	it("hands off to streamed text without leaving the bar behind", () => {
		const view = mount({});
		expect(view.pendingBar()).toHaveLength(1);
		view.next({ transcript: [prompt, row({ id: "a1", kind: "assistant", text: "NIST finalised", final: false })] });
		expect(view.pendingBar()).toHaveLength(0);
		expect(view.thinkingLabels()).toHaveLength(0);
	});

	it("vanishes when the turn ends, aborts or errors", () => {
		const view = mount({});
		expect(view.pendingBar()).toHaveLength(1);
		view.next({ streaming: false, activity: "", stop_reason: "aborted" });
		expect(view.pendingBar()).toHaveLength(0);
		view.next({ streaming: false, activity: "", stop_reason: "completed", cut_off: true });
		expect(view.pendingBar()).toHaveLength(0);
	});

	it("yields to a pending approval and to an outage, then resumes with the same clock", () => {
		const view = mount({ activity_started_s: 12 });
		expect(view.pendingBar()).toHaveLength(1);
		view.next({ pending: approval(), pending_count: 1 });
		expect(view.pendingBar()).toHaveLength(0);
		view.next({}, false);
		expect(view.pendingBar()).toHaveLength(0);
		act(() => { vi.advanceTimersByTime(5000); });
		view.next({ activity_started_s: 0 });
		expect(view.pendingBar()).toHaveLength(1);
		// The wait kept counting while the bar was hidden: 12 s + 5 s, not a restart.
		expect(view.pendingBar()[0].querySelector("[data-tool-group-elapsed]")?.textContent).toBe("17s");
	});

	it("is not painted for a settled turn or an idle session", () => {
		const view = mount({ streaming: false, activity: "", stop_reason: "completed" });
		expect(view.pendingBar()).toHaveLength(0);
		expect(view.thinkingLabels()).toHaveLength(0);
	});

	it("starts a fresh clock for the next turn", () => {
		const view = mount({ activity_started_s: 20 });
		view.next({ transcript: [prompt, lead, tool("done"), row({ id: "a1", text: "Done." })], streaming: false });
		const second = row({ id: "prompt-2", kind: "user", text: "And Firebase?" });
		view.next({ transcript: [prompt, lead, tool("done"), row({ id: "a1", text: "Done." }), second], activity_started_s: 1 });
		expect(view.pendingBar()).toHaveLength(1);
		expect(view.pendingBar()[0].querySelector("[data-tool-group-elapsed]")).toBeNull();
	});
});

describe("the bar stays out of the surfaces that already have a working line", () => {
	it("a subagent's read-only conversation (Transcript without the opt-in) never gets it", () => {
		// `AgentScreen` mounts Transcript without `liveThinkingBar` and keeps its own
		// `WorkingLine` in the tail, so a bar here would be the stacked duplicate.
		const { container } = render(<Transcript pid="s1" jobId="job-1" entries={[prompt]} streaming />);
		expect(container.querySelector("[data-pending-turn-bar]")).toBeNull();
	});
});

describe("probeNewestTurn", () => {
	const probe = (entries: TranscriptEntry[]) =>
		probeNewestTurn(composeCondensedEntries(entries, { live: true }).entries);
	it("reads an opener with nothing after it, or only notices/reasoning, as no carrier", () => {
		const notice = row({ id: "n1", kind: "notice", text: "[session warning] MCP server unavailable" });
		expect(probe([prompt])).toEqual({ turnKey: "prompt", hasCarrier: false });
		expect(probe([prompt, notice, reasoning])).toEqual({ turnKey: "prompt", hasCarrier: false });
	});
	it("reads a tool row, a grouped bar or painted text as a carrier", () => {
		expect(probe([prompt, lead, tool("running")])?.hasCarrier).toBe(true);
		expect(probe([prompt, row({ id: "a1", text: "Hello", final: false })])?.hasCarrier).toBe(true);
	});
	it("has nothing to attach to without an opener", () => {
		expect(probe([])).toBeNull();
		expect(probe([row({ id: "a1", text: "orphan" })])).toBeNull();
	});
});
