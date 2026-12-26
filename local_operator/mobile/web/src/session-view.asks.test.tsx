// @vitest-environment happy-dom
//
// R7 ON THE PHONE (design §5.0), plus the §4 client rule N3.
//
// The claims this pins, and why each is a real failure rather than a style
// preference:
//
//  * With a queued ask published, the MIRRORED single-slot card must not also
//    render. The mirror exists for old clients; a new client that drew both
//    would show one ask twice, and the second card's answer is a refusal.
//  * The header must not read "needs you" for it — a queued ask is not a run
//    held hostage, and the gate control's word is what teaches a user which
//    states need them.
//  * With the ask surface MINIMIZED (the sheet closed), the composer is an
//    ordinary conversation composer: Enter sends `prompt`, never an answer.
//    This is the leak the design's routing rule exists to prevent — the blocked
//    path's composer swallow is exactly the behaviour being replaced.
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { requestAskOpen } from "./lib/ask-open-request";
import { SessionScreen } from "./screens/session-view";
import type { PendingAsk, PendingRequest, SessionProjection } from "./types";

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
	getAsks: vi.fn(async () => ({ asks: [] })),
	sendCommand: vi.fn(async () => ({ ok: true, detail: "accepted" })),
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

const { sendCommand } = await import("./api");

function ask(patch: Partial<PendingAsk> = {}): PendingAsk {
	return {
		ask_id: "ask-7",
		created_at: 1,
		expires_at: Date.now() + 900_000,
		timeout_s: 900,
		urgent: false,
		status: "open",
		delivered: false,
		questions: [
			{
				id: "q1",
				question: "queue behind the flag?",
				options: [{ label: "yes", description: "" }],
				multi: false,
				secret: false,
				persist: false,
			},
		],
		...patch,
	};
}

function mirror(): PendingRequest {
	return {
		request_id: "ask-7.0",
		kind: "ask",
		title: "queue behind the flag?",
		detail: "",
		options: [{ label: "yes", description: "" }],
		secret: false,
		question_index: 0,
		question_total: 1,
	};
}

function projection(patch: Partial<SessionProjection> = {}): SessionProjection {
	return {
		session_id: "s1",
		pid: 1,
		kind: "tui",
		conversation_name: "Asks",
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
		...patch,
	} satisfies SessionProjection;
}

afterEach(() => {
	cleanup();
	localStorage.clear();
	vi.clearAllMocks();
	slot = { projection: null, connected: true };
});

describe("SessionScreen and queued asks", () => {
	it("shows the minimized bar once the runtime publishes asks", () => {
		render(<SessionScreen sessionId="s1" />);
		slot = { projection: projection({ asks: [ask()], asks_open: 1 }), connected: true };
		render(<SessionScreen sessionId="s1" />);
		expect(screen.getByTestId("ask-dock")).toBeTruthy();
		expect(screen.queryByTestId("pending-card")).toBeNull();
		/* The header no longer duplicates the ask door: the dock is the labelled
		   entry, and a queued ask is not a gate, so no approvals control either. */
		expect(screen.queryByRole("button", { name: /queued asks in this session/ })).toBeNull();
		expect(screen.queryByRole("button", { name: /approvals in this session/ })).toBeNull();
		expect(screen.queryByText("needs you")).toBeNull();
		expect(screen.getByRole("button", { name: "session menu" })).toBeTruthy();
	});

	it("still renders the mirrored card when the runtime predates asks (the skew window)", () => {
		render(<SessionScreen sessionId="s1" />);
		slot = { projection: projection({ pending: mirror(), pending_count: 1 }), connected: true };
		render(<SessionScreen sessionId="s1" />);
		expect(screen.getByTestId("pending-card")).toBeTruthy();
		expect(screen.queryByTestId("ask-dock")).toBeNull();
	});

	it("renders the mirror ONLY through the queued surface once asks are published", () => {
		render(<SessionScreen sessionId="s1" />);
		slot = {
			projection: projection({ pending: mirror(), pending_count: 1, asks: [ask()], asks_open: 1 }),
			connected: true,
		};
		render(<SessionScreen sessionId="s1" />);
		expect(screen.queryByTestId("pending-card")).toBeNull();
		expect(screen.getByTestId("ask-dock")).toBeTruthy();
	});

	it("keeps the composer a CONVERSATION composer while the ask bar is showing (R7)", async () => {
		render(<SessionScreen sessionId="s1" />);
		slot = { projection: projection({ asks: [ask()], asks_open: 1 }), connected: true };
		render(<SessionScreen sessionId="s1" />);
		/* The reserved frame carries the same placeholder by design (design round
		   1, D1) and is `aria-hidden` + disabled, so the ACTIONABLE field is the
		   one without the marker. */
		const field = screen
			.getAllByPlaceholderText("Ask anything…")
			.find((el) => !el.hasAttribute("aria-hidden")) as HTMLElement;
		fireEvent.change(field, { target: { value: "an ordinary message" } });
		fireEvent.keyDown(field, { key: "Enter" });
		await waitFor(() => expect(sendCommand).toHaveBeenCalled());
		for (const call of (sendCommand as ReturnType<typeof vi.fn>).mock.calls) {
			const op = (call[1] as { op?: string }).op;
			expect(op).not.toBe("ask_respond");
			expect(op).not.toBe("ask_answer");
		}
		expect(sendCommand).toHaveBeenCalledWith(
			"s1",
			expect.objectContaining({ op: "prompt", text: "an ordinary message" }),
			expect.any(Function), // The session-bound replay guard, never an ask answer.
		);
	});

	it("NEVER opens the sheet by itself on entry, with one ask or two (operator ruling 2026-12-17)", () => {
		slot = { projection: projection({ asks: [ask(), ask({ ask_id: "a-9a2c" })], asks_open: 2 }), connected: true };
		render(<SessionScreen sessionId="s1" />);
		expect(screen.getByTestId("ask-dock").getAttribute("data-ask-count")).toBe("2");
		expect(screen.queryByRole("dialog")).toBeNull();
	});

	it("opens the sheet on the banner's request, once, for this conversation only", async () => {
		slot = { projection: projection({ asks: [ask()], asks_open: 1 }), connected: true };
		requestAskOpen("s1", "a1");
		render(<SessionScreen sessionId="s1" />);
		await waitFor(() => expect(screen.getByRole("dialog")).toBeTruthy());
		cleanup();
		requestAskOpen("s-other", "a1");
		render(<SessionScreen sessionId="s1" />);
		expect(screen.queryByRole("dialog")).toBeNull();
	});

	it("opens the answer surface from the dock, the screen's only ask door", async () => {
		render(<SessionScreen sessionId="s1" />);
		slot = { projection: projection({ asks: [ask()], asks_open: 1 }), connected: true };
		render(<SessionScreen sessionId="s1" />);
		/* The `? N` header entry is gone; the dock above the composer was already
		   the labelled door ("1 question waiting · <question>") and remains it. */
		expect(screen.queryByRole("button", { name: /queued asks in this session/ })).toBeNull();
		fireEvent.click(screen.getByTestId("ask-dock"));
		await waitFor(() => expect(screen.getByRole("dialog")).toBeTruthy());
	});

	it("lists only this conversation's asks when its sheet is opened", async () => {
		/* Ben's report (2026-10-15): opening one session's questions showed every
		   session's asks. The aggregate read returns all of them; the sheet opened
		   from a conversation must show that conversation's rows and no other. */
		const { getAsks } = await import("./api");
		(getAsks as ReturnType<typeof vi.fn>).mockResolvedValue({
			asks: [
				ask({ ask_id: "mine-1", session_id: "mine" }),
				ask({
					ask_id: "other-1",
					session_id: "other",
					questions: [
						{
							id: "q1",
							question: "rename the other workspace?",
							options: [{ label: "rename", description: "" }],
							multi: false,
							secret: false,
							persist: false,
						},
					],
				}),
			],
		});
		window.location.hash = "#/s/mine";
		render(<SessionScreen sessionId="mine" />);
		slot = {
			projection: projection({
				session_id: "mine",
				asks: [ask({ ask_id: "mine-1", session_id: "mine" })],
				asks_open: 1,
			}),
			connected: true,
		};
		render(<SessionScreen sessionId="mine" />);
		fireEvent.click(screen.getByTestId("ask-dock"));
		const dialog = await screen.findByRole("dialog");
		await waitFor(() => expect(dialog.querySelectorAll("[data-ask-status]").length).toBeGreaterThan(0));
		expect(dialog.textContent).toContain("queue behind the flag?");
		expect(dialog.textContent).not.toContain("rename the other workspace?");
		expect(dialog.querySelectorAll("[data-ask-status]").length).toBe(1);
		expect(dialog.querySelector('[data-ask-id="mine-1"]')).not.toBeNull();
	});

	it("keeps a lapsed-only queue on the quiet dock, not in the header", () => {
		render(<SessionScreen sessionId="s1" />);
		slot = {
			/* #2388: the runtime counts a timed-out ask settled, so the tally is 0 while
			   the row rides; the dock is gated on the ROWS, so the Dismiss door stays. */
			projection: projection({ asks: [ask({ status: "timed_out" })], asks_open: 0 }),
			connected: true,
		};
		render(<SessionScreen sessionId="s1" />);
		const dock = screen.getByTestId("ask-dock");
		expect(dock.textContent).toContain("1 question timed out");
		/* The quiet register is the dock's own: no accent border for a queue with
		   nothing to answer. */
		expect(dock.className).toContain("bg-surface");
		expect(screen.queryByRole("button", { name: /queued asks in this session/ })).toBeNull();
		expect(screen.queryByText("? 1")).toBeNull();
	});

	it("counts only the offered questions on the dock when lapsed ones sit beside them", () => {
		render(<SessionScreen sessionId="s1" />);
		slot = {
			projection: projection({
				asks: [ask(), ask({ ask_id: "ask-8", status: "timed_out" })],
				asks_open: 1,
			}),
			connected: true,
		};
		render(<SessionScreen sessionId="s1" />);
		/* The tray's pill is the COMPACT form (operator finding B: the long
		   sentence pushed the tray past one line). Both forms still count only
		   the OFFERED question: the visible `1 question`, and the accessible
		   name, which keeps the full existing sentence. */
		const dock = screen.getByTestId("ask-dock");
		expect(dock.getAttribute("aria-label")).toBe("1 question waiting");
		expect(dock.textContent).toContain("1 question");
		expect(dock.textContent).not.toContain("2 question");
		expect(screen.queryByRole("button", { name: /queued asks in this session/ })).toBeNull();
	});

	it("collapses the sheet on Back instead of leaving the conversation", async () => {
		/* U2 (UX round 1): the phone's back gesture popped the ROUTE and took the
		   draft with it; the sheet claims one history entry while it is open, so a
		   back collapses the sheet first. */
		const back = vi.spyOn(window.history, "back");
		render(<SessionScreen sessionId="s1" />);
		slot = { projection: projection({ asks: [ask()], asks_open: 1 }), connected: true };
		render(<SessionScreen sessionId="s1" />);
		fireEvent.click(screen.getByTestId("ask-dock"));
		await waitFor(() => expect(screen.getByRole("dialog")).toBeTruthy());
		window.dispatchEvent(new PopStateEvent("popstate"));
		await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
		back.mockRestore();
	});

});

describe("SessionScreen header", () => {
	it("is back, title and the menu — nothing else at rest", () => {
		slot = { projection: projection(), connected: true };
		render(<SessionScreen sessionId="s1" />);
		const header = document.querySelector("header") as HTMLElement;
		expect(header.textContent).toContain("Asks");
		/* The title block itself is the third button — the status dot's control,
		   named by its visible words (no `aria-label`), which opens the health
		   sheet. It adds no control to the row: it IS the title. */
		expect(
			Array.from(header.querySelectorAll("button")).map((button) =>
				button.getAttribute("aria-label") ?? `health:${button.getAttribute("data-health")}`,
			),
		).toEqual(["Back to conversations", "health:live", "session menu"]);
		/* The removed controls stay removed: the star pinned, `? N` duplicated the
		   dock, and `[wide]` was an unlabelled bordered toggle. */
		expect(screen.queryByRole("button", { name: "wide view" })).toBeNull();
		expect(screen.queryByText("needs you")).toBeNull();
	});

	it("shows `needs you` only while a gate actually blocks", () => {
		const blocking = {
			request_id: "req-1",
			kind: "approval" as const,
			title: "bash",
			detail: "rm -rf build",
			options: [],
			secret: false,
			question_index: 0,
			question_total: 1,
		};
		slot = {
			projection: projection({ pending: blocking, pending_count: 1 }),
			connected: true,
		};
		render(<SessionScreen sessionId="s1" />);
		const needs = screen.getByRole("button", {
			name: "Approve — a request is waiting for you",
		});
		expect(needs.textContent).toBe("Approve");
	});
});
