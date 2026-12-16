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

/** A tool row with its own id, for turns that need more than one group. */
const toolOf = (id: string, state: TranscriptEntry["tool_state"], intent: string) =>
	row({ id, kind: "tool", tool_call_id: `${id}-call`, tool_name: "web_search", tool_state: state, intent, summary: intent });
const leadOf = (id: string) => row({ id, kind: "assistant", text: "", stop_reason: "toolUse", calls_tools: true });

/** What a screen reader would read from `el`: text nodes outside `aria-hidden` subtrees. */
function accessibleText(el: Element): string {
	let out = "";
	for (const child of Array.from(el.childNodes)) {
		if (child.nodeType === 3) out += child.textContent ?? "";
		else if (child.nodeType === 1 && (child as Element).getAttribute("aria-hidden") !== "true") {
			out += accessibleText(child as Element);
		}
	}
	return out.replace(/\s+/g, " ").trim();
}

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
	it("keeps the active plan inside the transcript above work, stilled through disconnect", () => {
		const plan = row({ id: "init", kind: "tool", tool_call_id: "init", tool_name: "todo",
			details: { args: { op: "init" } } }); // Lazy projection has no item list.
		const prose = row({ id: "update", text: "The initial results are in." });
		const frame = projection({ transcript: [prompt, plan, prose, tool("running")],
			todos: [{ name: "Todos", items: [{ text: "Check sources", status: "pending", reason: "", active: true }] }] });
		const view = mount(frame);
		const list = () => view.container.querySelector('[data-inline-todos="live"]');
		expect(list()?.textContent).toContain("Check sources");
		expect(list()?.closest(".lo-scroll")).toBeTruthy();
		expect(list()?.querySelectorAll(".lo-spinner")).toHaveLength(1);
		const order = view.container.querySelectorAll('[data-completion-anchor="update"], [data-inline-todos], [data-tool-group-active]');
		expect(order).toHaveLength(3);
		expect(order[1]).toBe(list());
		view.next(frame, false);
		expect(list()?.querySelector(".lo-spinner")).toBeNull();
		view.next(frame);
		expect(list()?.querySelectorAll(".lo-spinner")).toHaveLength(1);
	});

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

	it("stays mounted and stilled through an outage or an approval, then resumes on the same clock", () => {
		const view = mount({ activity_started_s: 12 });
		const bar = view.pendingBar()[0];
		expect(bar.querySelector("[data-tool-group-elapsed]")?.textContent).toBe("12s");
		expect(bar.querySelector(".lo-intent-shimmer")?.getAttribute("data-active")).toBe("true");

		// An outage must not take the bar out of the column: the user's bubble sits
		// above it, so unmounting it moves the bubble down and back (52 px at 320).
		view.next({}, false);
		expect(view.pendingBar()).toHaveLength(1);
		expect(view.pendingBar()[0]).toBe(bar);
		expect(bar.getAttribute("data-pending-turn-stilled")).toBe("true");
		expect(bar.querySelector(".lo-intent-shimmer")?.getAttribute("data-active")).toBeNull();
		expect(bar.querySelector("[data-tool-group-elapsed]")).toBeNull();
		expect(view.thinkingLabels()).toHaveLength(1);
		expect(view.groupedBars()).toHaveLength(0);

		act(() => { vi.advanceTimersByTime(5000); });
		view.next({ activity_started_s: 0 });
		expect(view.pendingBar()[0]).toBe(bar);
		expect(bar.getAttribute("data-pending-turn-stilled")).toBeNull();
		expect(bar.querySelector(".lo-intent-shimmer")?.getAttribute("data-active")).toBe("true");
		// The wait kept counting while the bar was stilled: 12 s + 5 s, not a restart.
		expect(bar.querySelector("[data-tool-group-elapsed]")?.textContent).toBe("17s");

		// A pending approval/ask is the same blocked state as the grouped bar's.
		view.next({ pending: approval(), pending_count: 1 });
		expect(view.pendingBar()[0]).toBe(bar);
		expect(bar.getAttribute("data-pending-turn-stilled")).toBe("true");
		expect(bar.querySelector("[data-tool-group-elapsed]")).toBeNull();
		view.next({});
		expect(bar.getAttribute("data-pending-turn-stilled")).toBeNull();
		expect(bar.querySelector("[data-tool-group-elapsed]")?.textContent).toBe("17s");
	});

	it("announces Thinking once: the ticking clock is out of the live region", () => {
		const view = mount({ activity_started_s: 12 });
		const bar = view.pendingBar()[0];
		const clock = bar.querySelector("[data-tool-group-elapsed]") as HTMLElement;
		expect(bar.getAttribute("role")).toBe("status");
		expect(clock.getAttribute("aria-hidden")).toBe("true");
		expect(accessibleText(bar)).toBe("Thinking");
		act(() => { vi.advanceTimersByTime(3000); });
		// The clock moved on screen...
		expect(bar.querySelector("[data-tool-group-elapsed]")?.textContent).toBe("15s");
		// ...and the region's accessible text did not, so nothing is re-announced.
		expect(accessibleText(bar)).toBe("Thinking");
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

describe("the pending clock is handed to the ONE bar that replaced it", () => {
	const answer = row({ id: "a1", text: "Done." });
	const elapsedOf = (view: ReturnType<typeof mount>) =>
		Array.from(view.container.querySelectorAll("[data-condensed-turn]")).map(
			(bar) => bar.querySelector("[data-tool-group-elapsed]")?.textContent ?? null,
		);

	it("does not feed a later group in the same turn the first-token wait", () => {
		const view = mount({ activity_started_s: 13 });
		act(() => { vi.advanceTimersByTime(2000); });
		view.next({ transcript: [prompt, lead, toolOf("t1", "running", "Search advisories")], activity: "Search advisories", activity_started_s: 0 });
		expect(elapsedOf(view)).toEqual(["15s"]);

		// The first group settles into text, then a second group starts: its true
		// age is ~1 s, not the 15 s the first token took.
		act(() => { vi.advanceTimersByTime(1000); });
		view.next({
			transcript: [prompt, lead, toolOf("t1", "done", "Search advisories"), row({ id: "mid", text: "Found NIST.", final: false }), leadOf("lead2"), toolOf("t2", "running", "Read providers")],
			activity: "Read providers", activity_started_s: 1,
		});
		const bars = view.container.querySelectorAll("[data-condensed-turn]");
		expect(bars).toHaveLength(2);
		expect(bars[1].querySelector("[data-tool-group-elapsed]")).toBeNull();
		// A third group mounted much later is just as clean.
		act(() => { vi.advanceTimersByTime(4000); });
		view.next({
			transcript: [prompt, lead, toolOf("t1", "done", "Search advisories"), row({ id: "mid", text: "Found NIST.", final: false }), leadOf("lead2"), toolOf("t2", "done", "Read providers"), row({ id: "mid2", text: "Providers read.", final: false }), leadOf("lead3"), toolOf("t3", "running", "Compare")],
			activity: "Compare", activity_started_s: 1,
		});
		const later = view.container.querySelectorAll("[data-condensed-turn]");
		expect(later).toHaveLength(3);
		expect(later[2].querySelector("[data-tool-group-elapsed]")).toBeNull();
	});

	it("does not feed a wake-opened turn's first bar the previous turn's first-token wait", () => {
		const view = mount({ activity_started_s: 13 });
		act(() => { vi.advanceTimersByTime(1000); });
		view.next({ transcript: [prompt, lead, toolOf("t1", "running", "Search advisories")], activity: "Search advisories", activity_started_s: 0 });
		expect(elapsedOf(view)).toEqual(["14s"]);
		view.next({ transcript: [prompt, lead, toolOf("t1", "done", "Search advisories"), answer], streaming: false, activity: "", stop_reason: "completed" });
		act(() => { vi.advanceTimersByTime(60_000); });

		// A scheduled check wakes the session: no `user` row, so the newest opener
		// is still the old prompt. Its first bar is ~1 s old.
		view.next({
			transcript: [prompt, lead, toolOf("t1", "done", "Search advisories"), answer, leadOf("wake-lead"), toolOf("w1", "running", "Scheduled check")],
			activity: "Scheduled check", activity_started_s: 1, streaming: true,
		});
		const wake = Array.from(view.container.querySelectorAll("[data-condensed-turn]")).at(-1) as HTMLElement;
		expect(wake.querySelector(".lo-intent-shimmer-base")?.textContent).toBe("Scheduled check");
		expect(wake.querySelector("[data-tool-group-elapsed]")).toBeNull();
	});

	it("still hands the clock to the replacing bar, without replaying its fade-in", () => {
		const view = mount({ activity_started_s: 15 });
		const pendingClock = view.pendingBar()[0].querySelector("[data-tool-group-elapsed]");
		expect(pendingClock?.className).toContain("lo-tool-group-elapsed");
		view.next({ transcript: [prompt, lead, tool("running")], activity: "Search advisories", activity_started_s: 0 });
		const clock = view.container.querySelector("[data-condensed-turn] [data-tool-group-elapsed]");
		expect(clock?.textContent).toBe("15s");
		// It was already on screen in the pending bar: no opacity 1 -> 0 -> 1 blink.
		expect(clock?.className).not.toContain("lo-tool-group-elapsed");
	});

	it("keeps the fade-in for a clock that first appears on a grouped bar", () => {
		const view = mount({});
		view.next({ transcript: [prompt, lead, tool("running")], activity: "Search advisories", activity_started_s: 4 });
		expect(view.container.querySelector("[data-condensed-turn] [data-tool-group-elapsed]")).toBeNull();
		act(() => { vi.advanceTimersByTime(7000); });
		expect(view.container.querySelector("[data-condensed-turn] [data-tool-group-elapsed]")?.className).toContain("lo-tool-group-elapsed");
	});

	it("hands nothing over when text, not a bar, replaced the pending bar", () => {
		const view = mount({ activity_started_s: 15 });
		view.next({ transcript: [prompt, row({ id: "a0", text: "On it.", final: false })] });
		view.next({
			transcript: [prompt, row({ id: "a0", text: "On it.", final: false }), leadOf("l2"), toolOf("t2", "running", "Search advisories")],
			activity: "Search advisories", activity_started_s: 1,
		});
		expect(elapsedOf(view)).toEqual([null]);
	});
});

describe("a steer delivered over an active grouped bar", () => {
	// The steer is a top-level `user` row with nothing after it, so the newest
	// turn reads as "no carrier" even though the grouped bar above it is the live
	// indicator. Connected, the bar is `active` and the pending bar yields. During
	// an outage or an approval the plan stills the bar (`active: false`), which
	// used to switch the yield off and mount a SECOND indicator under the steer,
	// pushing the grouped bar up by the pending bar's height.
	const steer = row({ id: "steer", kind: "user", text: "Also check Firebase" });
	const transcript = [prompt, lead, tool("running"), steer];
	const barOf = (view: ReturnType<typeof mount>) => view.groupedBars()[0].closest("[data-condensed-turn]") as HTMLElement;
	const oneIndicator = (view: ReturnType<typeof mount>) => {
		expect(view.pendingBar()).toHaveLength(0);
		expect(view.groupedBars()).toHaveLength(1);
		// The grouped bar's own `Thinking`/intent line is the only moving label.
		expect(view.container.querySelectorAll("[data-condense-header]")).toHaveLength(1);
	};

	it("keeps ONE indicator through an outage, with the grouped bar in the same box", () => {
		const view = mount({ transcript, activity: "Search advisories", activity_started_s: 3 });
		oneIndicator(view);
		const bar = barOf(view);
		expect(bar.querySelector(".lo-intent-shimmer")?.getAttribute("data-active")).toBe("true");

		view.next({ transcript, activity: "Search advisories", activity_started_s: 3 }, false);
		oneIndicator(view);
		// Same node (no remount) and stilled by the plan, not replaced.
		expect(barOf(view)).toBe(bar);
		expect(bar.querySelector(".lo-intent-shimmer")?.getAttribute("data-active")).toBeNull();

		// Recovery is the connected state again, still one indicator.
		view.next({ transcript, activity: "Search advisories", activity_started_s: 3 }, true);
		oneIndicator(view);
		expect(barOf(view)).toBe(bar);
		expect(bar.querySelector(".lo-intent-shimmer")?.getAttribute("data-active")).toBe("true");
	});

	it("keeps ONE indicator while an approval is pending over the bar", () => {
		const view = mount({ transcript, activity: "Search advisories", activity_started_s: 3 });
		const bar = barOf(view);
		view.next({ transcript, activity: "Search advisories", activity_started_s: 3, pending: approval(), pending_count: 1 });
		oneIndicator(view);
		expect(barOf(view)).toBe(bar);
		expect(bar.querySelector(".lo-intent-shimmer")?.getAttribute("data-active")).toBeNull();
		view.next({ transcript, activity: "Search advisories", activity_started_s: 3 });
		oneIndicator(view);
		expect(bar.querySelector(".lo-intent-shimmer")?.getAttribute("data-active")).toBe("true");
	});

	it("reads the same for a steer the live fold echoes as kind `steer`", () => {
		// The echo keeps `kind: "steer"` (not a turn opener to the probe), a cold
		// open of the same turn replays it as `user`: both must leave one indicator.
		const echoed = [prompt, lead, tool("running"), row({ id: "steer", kind: "steer", text: "Also check Firebase" })];
		const view = mount({ transcript: echoed, activity: "Search advisories", activity_started_s: 3 });
		oneIndicator(view);
		view.next({ transcript: echoed, activity: "Search advisories", activity_started_s: 3 }, false);
		oneIndicator(view);
		view.next({ transcript: echoed, activity: "Search advisories", activity_started_s: 3, pending: approval(), pending_count: 1 });
		oneIndicator(view);
	});

	it("still shows the pending bar under a steer once the bar above has settled (connected)", () => {
		// No tool is running and no phase is open: nothing is moving, so the steer
		// needs its own first-token indicator. Not stilled, not blocked.
		const view = mount({ transcript: [prompt, lead, tool("done"), steer], activity: "thinking", activity_started_s: 1 });
		expect(view.groupedBars()).toHaveLength(1);
		expect(view.pendingBar()).toHaveLength(1);
	});

	it("keeps that pending bar mounted and stilled through an outage (a settled bar is not a live one)", () => {
		// `turnActive` is true of this settled bar too, so it cannot be what makes
		// the pending bar yield: nothing in the column would be marking the turn live.
		const settled = [prompt, lead, tool("done"), steer];
		const view = mount({ transcript: settled, activity: "thinking", activity_started_s: 1 });
		const pending = view.pendingBar()[0];
		view.next({ transcript: settled, activity: "thinking", activity_started_s: 1 }, false);
		expect(view.groupedBars()).toHaveLength(1);
		expect(view.pendingBar()).toHaveLength(1);
		expect(view.pendingBar()[0]).toBe(pending);
		expect(pending.getAttribute("data-pending-turn-stilled")).toBe("true");
		view.next({ transcript: settled, activity: "thinking", activity_started_s: 1 }, true);
		expect(view.pendingBar()[0]).toBe(pending);
		expect(pending.getAttribute("data-pending-turn-stilled")).toBeNull();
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
		expect(probe([prompt])).toEqual({ turnKey: "prompt", hasCarrier: false, firstBarKey: null });
		expect(probe([prompt, notice, reasoning])).toEqual({ turnKey: "prompt", hasCarrier: false, firstBarKey: null });
	});
	it("reads a tool row, a grouped bar or painted text as a carrier", () => {
		expect(probe([prompt, lead, tool("running")])?.hasCarrier).toBe(true);
		expect(probe([prompt, row({ id: "a1", text: "Hello", final: false })])?.hasCarrier).toBe(true);
	});
	it("names the earliest carrier's bar, and nothing when text or a bare row came first", () => {
		const first = probe([prompt, lead, toolOf("t1", "done", "A"), row({ id: "a1", text: "Found it.", final: false }), leadOf("lead2"), toolOf("t2", "running", "B")]);
		expect(first?.firstBarKey).toMatch(/^turn:/);
		const textFirst = probe([prompt, row({ id: "a0", text: "On it.", final: false }), leadOf("lead2"), toolOf("t2", "running", "B")]);
		expect(textFirst).toMatchObject({ hasCarrier: true, firstBarKey: null });
	});
	it("has nothing to attach to without an opener", () => {
		expect(probe([])).toBeNull();
		expect(probe([row({ id: "a1", text: "orphan" })])).toBeNull();
	});
});
