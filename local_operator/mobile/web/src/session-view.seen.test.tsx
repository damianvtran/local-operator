// @vitest-environment happy-dom
//
// Only an uncovered final result in the focused selected conversation is read.
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { SessionScreen } from "./screens/session-view";
import { retainSessionListStream } from "./store";
import type { SessionProjection } from "./types";

vi.mock("./api", () => ({
	getHistory: vi.fn(async () => ({ entries: [], has_more: false })),
	getSubagentHistory: vi.fn(async () => ({ entries: [], has_more: false })),
	/* Never resolves: keeps AgentScreen on its loading branch so the test
	   exercises the mount path without needing a full detail fixture. */
	getSubagentDetail: vi.fn(() => new Promise(() => undefined)),
	imageUrl: vi.fn(() => ""),
	getCommands: vi.fn(async () => ({ commands: [] })),
	getSkills: vi.fn(async () => ({ skills: [] })),
	getModels: vi.fn(async () => ({ models: [] })),
	// THE CHIP'S TWO CALLS (the composer's working-directory cluster). Stubbed
	// like every other api function here rather than spread from the real module,
	// which would hand the unlisted callers a live fetch.
	getDirectories: vi.fn(async () => ({ home: "/Users/tester", recent: [], tmp: "" })),
	changeDirectory: vi.fn(async () => ({ ok: true, pid: 1, session_id: "s1" })),
	sendCommand: vi.fn(async () => ({ ok: true, detail: "" })),
	/* Settled by default, and HONEST about it: `pinned` is the state the route read
	   back, so the truthful default echoes the request. The test for a 200 whose
	   read-back disagrees stages its own answer. */
	setSessionPin: vi.fn(async (_id: string, pinned: boolean) => ({ ok: true, pinned })),
	/* Settled by default: the answer the handshake is defined by. Tests that need
	   the UNREAD answer (a superseded token, or an older daemon) stage their own. */
	markSessionSeen: vi.fn(async () => ({
		ok: true,
		attention: {
			conversation_id: "session/s1",
			completion_token: "token-a",
			anchor_id: "result-a",
			kind: "complete",
			unseen: false,
			revision: [1, 1],
		},
	})),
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
		/* Returns the refcount unsubscribe, as the real one does, so a test that
		   unmounts exercises the effect's cleanup path rather than a no-op
		   (review round 2, N2-1). */
		retainSessionListStream: vi.fn(() => () => {}),
		useDraft: vi.fn(() => ["", () => {}]),
		clearSessionUnseen: vi.fn(actual.clearSessionUnseen),
	};
});

function projection(): SessionProjection {
	return {
		session_id: "s1",
		pid: 1,
		kind: "tui",
		conversation_name: "Seen",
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
		pending: null,
		pending_count: 0,
		usage: {},
		version: 1,
	} satisfies SessionProjection;
}

const { markSessionSeen, setSessionPin } = await import("./api");
const { clearSessionUnseen } = await import("./store");

afterEach(() => {
	cleanup();
	vi.clearAllMocks();
	vi.restoreAllMocks();
	vi.useRealTimers();
	slot = { projection: null, connected: true };
});

function focusedResult() {
	vi.useFakeTimers();
	const p = projection();
	p.transcript = [{ id: "result-a", kind: "assistant", text: "Finished result", final: true, text_complete: true,
		tool_call_id: "", tool_name: "", tool_state: "done", summary: "", intent: "",
		diff_added: 0, diff_removed: 0, elapsed_s: 0, error: "", details: {} }];
	p.attention = { conversation_id: "session/s1", completion_token: "token-a", anchor_id: "result-a", kind: "complete", unseen: true, revision: [1, 0] };
	slot = { projection: p, connected: true };
	vi.spyOn(document, "hasFocus").mockReturnValue(true);
	vi.spyOn(document, "visibilityState", "get").mockReturnValue("visible");
	vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockReturnValue(new DOMRect(0, 0, 200, 100));
	vi.spyOn(document, "elementFromPoint").mockImplementation(() => document.querySelector("[data-completion-anchor]"));
	return p;
}

async function sample() {
	await act(async () => { vi.advanceTimersByTime(600); });
}

describe("SessionScreen seen handshake", () => {
	it("retains the LIST stream, so the header pin reflects the shared store", () => {
		// Review round 1, MINOR 1. The header's ☆/★ reads its state from the list
		// store, and the session route is reachable directly by URL — so without
		// this stream the header could never receive the authoritative repaint
		// that corrects an optimistic pin (or one cleared on another surface).
		// Asserted through the SAME spy the component calls, so a removed effect
		// fails here.
		focusedResult();
		render(<SessionScreen sessionId="s1" />);
		expect(retainSessionListStream).toHaveBeenCalled();
	});

	it("clears the session menu's pin state when the 200's read-back disagrees (round 10, MINOR 1)", async () => {
		// The pin route answers with the state it READ BACK, so a body reporting the
		// old value is the daemon saying the row is not pinned — and the store's
		// confirmation sweep retires a mark only when a later frame AGREES with it.
		// Without the guard in the header's toggle, this mark would never settle and
		// the ★ would stay on a row the daemon never pinned.
		slot = { projection: projection(), connected: true };
		vi.mocked(setSessionPin).mockResolvedValueOnce({ ok: true, pinned: false });		render(<SessionScreen sessionId="s1" />);

		fireEvent.click(await screen.findByRole("button", { name: "session menu" }));
		fireEvent.click(screen.getByRole("button", { name: "Pin session" }));
		// The optimistic half: the menu row's state is on in the commit that handled
		// the press, which is the whole reason the handshake is split.
		expect(
			screen.getByRole("button", { name: "Unpin session" }).getAttribute("aria-pressed"),
		).toBe("true");

		// And the POST's own read-back takes it back, with no frame needed.
		await waitFor(() =>
			expect(
				screen.getByRole("button", { name: "Pin session" }).getAttribute("aria-pressed"),
			).toBe("false"),
		);
	});

	it("requires a capable owner and a visible retained reply, not its ambient successor", async () => {
		const p = focusedResult();
		const reply = { sequence: 1, completion_token: "token-a", anchor_id: "result-a", kind: "complete" as const, at_ms: 50 };
		p.attention = { ...p.attention!, completion_token: "wake", anchor_id: "later", revision: [2, 0], human_unread: reply };
		const view = render(<SessionScreen sessionId="s1" />);
		await sample();
		expect(markSessionSeen).not.toHaveBeenCalled();
		const capable = { ...p.attention, human_unread_supported: true };
		slot = { ...slot, projection: { ...p, attention: { ...capable, human_unread: { ...reply, anchor_id: "not-rendered" } } } };
		view.rerender(<SessionScreen sessionId="s1" />);
		await sample();
		expect(markSessionSeen).not.toHaveBeenCalled();
		const seen = vi.mocked(markSessionSeen);
		seen.mockResolvedValueOnce({ ok: true, attention: { ...capable, unseen: false } });
		seen.mockResolvedValueOnce({ ok: true, attention: { ...capable, human_unread: null, revision: [2, 1] } });
		slot = { ...slot, projection: { ...p, attention: capable } };
		view.rerender(<SessionScreen sessionId="s1" />);
		await sample();
		expect(seen).toHaveBeenCalledWith("s1", "token-a", "human_unread");
		await sample();
		await sample();
		expect(seen).toHaveBeenCalledTimes(2);
		expect(clearSessionUnseen).not.toHaveBeenCalled();
	});

	it("never re-arms the visible wake after a retained failure is read", async () => {
		const p = focusedResult();
		const reply = { sequence: 4, completion_token: "failed", anchor_id: "completion-failed", kind: "error" as const, at_ms: 50 };
		p.transcript.unshift({ ...p.transcript[0], id: reply.anchor_id, kind: "notice", text: "Earlier · turn failed", details: { severity: "error" } });
		p.attention = { ...p.attention!, revision: [5, 0], human_unread: reply, human_unread_supported: true };
		const settled = { ...p.attention, human_unread: null, revision: [5, 4] as [number, number] };
		vi.mocked(markSessionSeen).mockResolvedValueOnce({ ok: true, attention: settled });
		const view = render(<SessionScreen sessionId="s1" />);
		await sample();
		expect(markSessionSeen).toHaveBeenCalledWith("s1", "failed", "human_unread");
		slot = { ...slot, projection: { ...p, attention: settled, transcript: p.transcript.slice(1) } };
		view.rerender(<SessionScreen sessionId="s1" />);
		await sample();
		await sample();
		expect(document.querySelector('[data-completion-anchor="result-a"]')).toBeTruthy();
		expect(markSessionSeen).toHaveBeenCalledTimes(1);
	});

	it("acknowledges the rendered token once without optimistic clearing", async () => {
		focusedResult();
		render(<SessionScreen sessionId="s1" />);
		await sample();
		expect(markSessionSeen).toHaveBeenCalledWith("s1", "token-a");
		await sample();
		expect(markSessionSeen).toHaveBeenCalledTimes(1);
		expect(clearSessionUnseen).not.toHaveBeenCalled();
	});

	it("keeps polling while the answer does not say the conversation is read", async () => {
		// The shipped daemon answered a SUPERSEDED token with a 200 whose body
		// still said `unseen` (see the findings file). Latched on the resolved
		// call, the "new" mark never cleared, because nothing ever acknowledged
		// the completion the projection had moved on to. `unseen` is the verdict;
		// anything else keeps the poll running.
		const p = focusedResult();
		const seen = vi.mocked(markSessionSeen);
		seen.mockResolvedValue({
			ok: true,
			attention: { ...p.attention!, unseen: true },
		});
		render(<SessionScreen sessionId="s1" />);
		await sample();
		expect(seen).toHaveBeenCalledTimes(1);
		await sample();
		expect(seen).toHaveBeenCalledTimes(2);
		expect(clearSessionUnseen).not.toHaveBeenCalled();

		// The answer catches up: the receipt belongs to this conversation and the
		// daemon confirms it. Now -- and only now -- the attempt settles.
		seen.mockResolvedValue({
			ok: true,
			attention: { ...p.attention!, unseen: false, revision: [1, 1] },
		});
		await sample();
		const settledCalls = seen.mock.calls.length;
		await sample();
		expect(seen.mock.calls.length).toBe(settledCalls);
		expect(seen).toHaveBeenLastCalledWith("s1", "token-a");
	});

	it("keeps polling when the daemon refuses the receipt", async () => {
		// A refusal is not a read. An older daemon refuses nothing, but the
		// current one answers a superseded token with 409, and the honest
		// response to that is to wait for the token the projection names next --
		// never to stop, and never to clear the mark optimistically.
		focusedResult();
		const seen = vi.mocked(markSessionSeen);
		seen.mockRejectedValue(
			Object.assign(new Error("completion token superseded by a newer completion"), {
				status: 409,
				code: "superseded_completion_token",
			}),
		);
		render(<SessionScreen sessionId="s1" />);
		await sample();
		await sample();
		expect(seen.mock.calls.length).toBeGreaterThan(1);
		expect(clearSessionUnseen).not.toHaveBeenCalled();
	});

	it("bounds a refusal storm instead of retrying it forever", async () => {
		// The other half of "keep polling": a refusal that cannot resolve on its
		// own (a projection stuck on a superseded token) must not be re-attempted
		// at the flat cadence for as long as the tab is open, in silence. Three
		// consecutive refusals back the cadence off and one line explains why; a
		// fresh token re-runs the effect with the counter at zero.
		focusedResult();
		const seen = vi.mocked(markSessionSeen);
		seen.mockRejectedValue(
			Object.assign(new Error("completion token superseded by a newer completion"), {
				status: 409,
				code: "superseded_completion_token",
			}),
		);
		const warned = vi.spyOn(console, "warn").mockImplementation(() => undefined);
		render(<SessionScreen sessionId="s1" />);
		await sample();
		await sample();
		await sample();
		expect(warned).toHaveBeenCalledTimes(1);
		const attempts = seen.mock.calls.length;
		await sample();
		expect(seen.mock.calls.length).toBe(attempts);
		expect(clearSessionUnseen).not.toHaveBeenCalled();
	});

	it.each(["hidden", "blurred", "covered", "scrollback", "streaming", "disconnected", "truncated", "unknown completeness"])("does not acknowledge %s results", async (reason) => {
		const p = focusedResult();
		if (reason === "hidden") vi.spyOn(document, "visibilityState", "get").mockReturnValue("hidden");
		if (reason === "blurred") vi.spyOn(document, "hasFocus").mockReturnValue(false);
		if (reason === "covered") vi.spyOn(document, "elementFromPoint").mockReturnValue(document.body);
		if (reason === "scrollback") vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockReturnValue(new DOMRect(0, 0, 200, innerHeight + 100));
		if (reason === "streaming") p.streaming = true;
		if (reason === "truncated") p.transcript[0].text_complete = false;
		if (reason === "unknown completeness") delete p.transcript[0].text_complete;
		if (reason === "disconnected") slot.connected = false;
		render(<SessionScreen sessionId="s1" />);
		await sample();
		expect(markSessionSeen).not.toHaveBeenCalled();
	});

	it("does not acknowledge an empty mounted root route", async () => {
		slot = { projection: projection(), connected: true };
		render(<SessionScreen sessionId="s1" />);
		expect(markSessionSeen).not.toHaveBeenCalled();
		expect(clearSessionUnseen).not.toHaveBeenCalled();
	});

	it("never acknowledges the parent while a child route is loading", async () => {
		slot = { projection: projection(), connected: true };
		render(<SessionScreen sessionId="s1" jobId="job-1" />);
		expect(markSessionSeen).not.toHaveBeenCalled();
		expect(clearSessionUnseen).not.toHaveBeenCalled();
	});
});


describe("unresolved receipt budget", () => {
 for (const outcome of ["unread", "wrong-token", "alternating"] as const) {
  it(`bounds ${outcome} replies and resets only for a new token`, async () => {
   const p = focusedResult();
   const seen = vi.mocked(markSessionSeen);
   const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
   let calls = 0;
   seen.mockImplementation(async () => {
    calls += 1;
    if (outcome === "alternating" && calls % 2) throw new Error("refused");
    return { ok:true, attention: { ...p.attention!, unseen:outcome !== "wrong-token", completion_token:outcome === "wrong-token" ? "other" : "token-a" } };
   });
   const view = render(<SessionScreen sessionId="s1" />);
   for (let tick = 0; tick < 240; tick++) await act(async () => { vi.advanceTimersByTime(500); });
   expect(calls).toBeLessThanOrEqual(10);
   expect(warn).toHaveBeenCalledTimes(1);
   const previous = calls;
   slot = { ...slot, projection: { ...p, attention:{...p.attention!,completion_token:"token-b"} } };
   view.rerender(<SessionScreen sessionId="s1" />);
   await sample();
   expect(calls).toBe(previous + 1);
  });
 }
});
