// @vitest-environment happy-dom
//
// Exercise the same card under a retained reply, a blocking gate, and a
// concurrent stream. The outcome and the state slot are separate signals.
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { isSessionBlockingGate, needsYouLane } from "./lib/session-sections";
import { SessionListScreen } from "./screens/session-list";
import type { SessionSummary } from "./types";

let sessionList: SessionSummary[] = [];
vi.mock("./store", async (importOriginal) => {
	const actual = await importOriginal<typeof import("./store")>();
	return {
		...actual,
		useSessions: () => ({ sessions: sessionList, connected: true, revision: 0 }),
		retainSessionListStream: () => () => {},
	};
});
vi.mock("./api", () => ({
	getDirectories: vi.fn(async () => ({ home: "", recent: [] })),
}));

function summary(over: Partial<SessionSummary>): SessionSummary {
	return {
		session_id: "s",
		section: "active",
		conversation_name: "Session",
		cwd: "",
		model_label: "",
		streaming: false,
		needs_attention: false,
		unseen: false,
		pending_kind: "",
		subagents_running: 0,
		todos_open: 0,
		mtime: 0,
		...over,
	};
}

function sectionNames(key: string) {
	return Array.from(document.querySelectorAll(`[data-section="${key}"] button[aria-haspopup] span.flex-1`), s => s.textContent);
}

function cardByName(name: string): HTMLButtonElement {
	const row = screen.getAllByRole("button").find(button => button.hasAttribute("aria-haspopup") && button.querySelector("span.flex-1")?.textContent === name);
	if (!row) throw new Error(`No conversation row titled ${name}`);
	return row as HTMLButtonElement;
}

/* The ONE reserved indicator slot: first child of the card's title row. It is
   sized to the largest occupant (the spinner) and holds either the spinner or
   the centred dot, so every title starts at the same x in all four states. */
function slot(card: HTMLButtonElement): HTMLElement {
	const row = card.querySelector("div")!;
	/* Selected by its own geometry class rather than by position: a
	   decision+streaming row also carries an sr-only status node in this row,
	   so "first child" is no longer the slot. */
	return row.querySelector(".size-3") as HTMLElement;
}

/* The dot inside the slot. Streaming rows have a spinner there instead. */
function dot(card: HTMLButtonElement): HTMLElement {
	return slot(card).firstElementChild as HTMLElement;
}

afterEach(() => {
	cleanup();
	sessionList = [];
});

describe("SessionCard attention ladder", () => {
	const reply = { sequence: 1, completion_token: "human", anchor_id: "result", kind: "complete" as const, at_ms: 50 };
	it("renders one static accent dot with a localized accessible name", () => {
		sessionList = [
			summary({ session_id: "u1", conversation_name: "Alpha", unseen: true, human_unread: reply }),
		];
		render(<SessionListScreen />);
		const card = cardByName("Alpha");
		expect(card.textContent).toContain("Unread");
		expect(card.querySelectorAll("[data-unread-dot]")).toHaveLength(1);
		const marker = dot(card);
		expect(marker.className).toContain("bg-accent");
		/* Motion is reserved for danger: the unread dot never pulses. */
		expect(marker.className).not.toContain("lo-pulse");
	});

	it("shows a peer's queued question without inventing a gate or count", () => {
		sessionList = [
			summary({ session_id: "q", conversation_name: "Peer", pending_queued: true, running: false }),
			summary({ session_id: "w", conversation_name: "Busy", pending_queued: true, running: true }),
		];
		render(<SessionListScreen />);
		for (const name of ["Peer", "Busy"]) {
			const card = cardByName(name);
			expect(card.closest("[data-section]")?.getAttribute("data-section")).toBe("needs_you");
			expect(card.querySelector('[role="img"][aria-label="question"]')?.textContent).toBe("?");
			expect(card.querySelector(".lo-pulse")).toBeNull();
		}
		expect(cardByName("Busy").querySelector(".lo-spinner")).toBeTruthy();
	});

	it("moves live asks ahead of newer replies until the last answer, preserving independent marks", async () => {
		const rows = (asks_open: number) => [
			summary({ session_id: "direct", conversation_name: "Direct", unseen: true, human_unread: reply }),
			summary({ session_id: "busy", conversation_name: "Busy", streaming: true, asks_open, ask_opened_at_ms: 10 }),
			summary({ session_id: "gate", conversation_name: "Gate", needs_attention: true, pending_kind: "approval",
				unseen: true, human_unread: reply, asks_open: asks_open ? 1 : 0, ask_opened_at_ms: 20 }),
		];
		sessionList = rows(0);
		const view = render(<SessionListScreen />);
		cardByName("Busy").focus();
		for (const count of [0, 2, 1, 0]) {
			sessionList = rows(count);
			view.rerender(<SessionListScreen />);
			// The list buffers updates until the next paint. Check the chip too:
			// the partial answer must be observed even though no row moves.
			await waitFor(() => expect(cardByName("Busy").querySelector('[role="img"]')?.textContent)
				.toBe(count ? `${count}?` : undefined));
			expect(sectionNames("needs_you")).toEqual(count ? ["Gate", "Busy"] : ["Gate"]);
			expect(sectionNames("unread")).toEqual(["Direct"]);
			expect(sectionNames("running")).toEqual(count ? [] : ["Busy"]);
			expect(document.activeElement).toBe(cardByName("Busy"));
			expect(cardByName("Busy").querySelector(".lo-spinner")).toBeTruthy();
			expect(cardByName("Busy").querySelector("[data-unread-dot]")).toBeNull();
			expect(cardByName("Gate").querySelector(".lo-pulse")).toBeTruthy();
			expect(cardByName("Gate").querySelectorAll("[data-unread-dot]")).toHaveLength(1);
		}
	});

	it("lets needs-decision outrank unread", () => {
		sessionList = [
			summary({
				session_id: "d1",
				conversation_name: "Beta",
				running: true,
				unseen: true,
				human_unread: reply,
				needs_attention: true,
				pending_kind: "approval",
			}),
		];
		render(<SessionListScreen />);
		const card = cardByName("Beta");
		expect(card.textContent).toContain("Approval");
		expect(card.querySelectorAll("[data-unread-dot]")).toHaveLength(1);

		const marker = dot(card);
		expect(marker.className).toContain("bg-danger");
		expect(marker.className).toContain("lo-pulse");
	});

	it("lets streaming outrank unread", () => {
		sessionList = [
			summary({
				session_id: "w1",
				conversation_name: "Gamma",
				unseen: true,
				streaming: true,
			}),
		];
		render(<SessionListScreen />);
		const card = cardByName("Gamma");
		expect(card.textContent).not.toContain("new");
		/* In-flight work keeps the spinner and shimmer, not the accent mark. */
		expect(card.querySelector(".lo-spinner")).toBeTruthy();
		/* D2/U1: the spinner renders INSIDE the reserved slot, not beside it.
		   Rendered alongside, a streaming row paid slot + gap + spinner and its
		   title sat ~19.5px right of every other row's. */
		expect(slot(card).querySelector(".lo-spinner")).toBeTruthy();
		expect(slot(card).className).toContain("size-3");
	});

	it("keeps the danger dot when a decision row is ALSO streaming", () => {
		/* D6: the approval gate runs INSIDE a turn — the harness blocks in
		   _execute_tool_calls between agent_start and agent_end — so an
		   ordinary "may I run this?" carries streaming AND pending at once.
		   An earlier slot tested `streaming` first and replaced the red pulse
		   with a neutral spinner on the loudest state in the ladder. */
		sessionList = [
			summary({
				session_id: "ds",
				conversation_name: "Blocked while streaming",
				needs_attention: true,
				pending_kind: "approval",
				streaming: true,
			}),
		];
		render(<SessionListScreen />);
		const card = cardByName("Blocked while streaming");

		const marker = dot(card);
		expect(marker.className).toContain("bg-danger");
		expect(marker.className).toContain("lo-pulse");
		/* The spinner must NOT have taken the slot. */
		expect(slot(card).querySelector(".lo-spinner")).toBeNull();
		/* The decision word still renders on the right. */
		expect(card.textContent).toContain("Approval");
		/* "Working" is still conveyed — by the title shimmer, which costs no
		   geometry — so the row does not read as idle-but-blocked. */
		let title = slot(card).nextElementSibling as HTMLElement;
		if (title.className.includes("sr-only")) {
			title = title.nextElementSibling as HTMLElement;
		}
		expect(title.className).toContain("lo-shimmer");
		/* And the slot geometry is unchanged, so the title does not shift. */
		expect(slot(card).className).toContain("size-3");
	});

	it("announces `working` to assistive tech on every streaming row", () => {
		/* D7: the spinner carries the only role="status" aria-label="working",
		   and on a decision+streaming row the ladder gives the slot to the
		   danger dot and hides the slot — so AT heard the pending word and
		   nothing about the turn being in flight. The shimmer is a pure CSS
		   paint and conveys nothing. Restored as TEXT so it costs no geometry. */
		sessionList = [
			summary({
				session_id: "ds",
				conversation_name: "Deciding while streaming",
				needs_attention: true,
				pending_kind: "approval",
				streaming: true,
			}),
			summary({ session_id: "st", conversation_name: "Just streaming", streaming: true }),
			summary({ session_id: "id", conversation_name: "Idle here" }),
		];
		render(<SessionListScreen />);

		/* The decision+streaming row: danger dot in the slot AND a working
		   announcement in the accessibility tree. */
		const decisionCard = cardByName("Deciding while streaming");
		expect(dot(decisionCard).className).toContain("bg-danger");
		const status = decisionCard.querySelector('[role="status"]') as HTMLElement;
		expect(status).toBeTruthy();
		expect(status.textContent).toBe("Working");
		/* sr-only keeps it out of the layout, so it cannot revive D2's shift. */
		expect(status.className).toContain("sr-only");

		/* A plain streaming row still announces working exactly once — the
		   spinner already carries it there, so the sr-only node is rendered
		   only for the decision row that lost it. */
		const streamingCard = cardByName("Just streaming");
		const announced = Array.from(
			streamingCard.querySelectorAll('[role="status"], [aria-label="working"]'),
		);
		expect(announced.length).toBe(1);
		expect(streamingCard.querySelector(".sr-only")).toBeNull();
		/* And the decision row announces it exactly once too. */
		expect(
			decisionCard.querySelectorAll('[role="status"], [aria-label="working"]').length,
		).toBe(1);

		/* An idle row says nothing about working. */
		expect(cardByName("Idle here").querySelector('[role="status"]')).toBeNull();
	});

	it("gives every state the SAME indicator slot, so titles never shift", () => {
		/* D2/U1: the reserved-slot promise held for three states and broke on
		   streaming, which rendered the spinner IN ADDITION to the slot. One
		   slot, one size, all four states. */
		sessionList = [
			summary({ session_id: "a", conversation_name: "Decide", needs_attention: true, pending_kind: "approval" }),
			summary({ session_id: "b", conversation_name: "Working", streaming: true }),
			summary({ session_id: "c", conversation_name: "Unread", unseen: true }),
			summary({ session_id: "d", conversation_name: "Idle" }),
			summary({ session_id: "e", conversation_name: "Deciding", needs_attention: true, pending_kind: "ask", streaming: true }),
		];
		render(<SessionListScreen />);
		const names = ["Decide", "Working", "Unread", "Idle", "Deciding"];
		const slots = names.map((name) => slot(cardByName(name)));
		/* Identical slot geometry across all four; only the contents differ. */
		for (const s of slots) {
			expect(s.className).toContain("size-3");
			expect(s.className).toContain("shrink-0");
		}
		/* And the title is the slot's next sibling in every state — nothing is
		   inserted between the slot and the name. */
		for (const name of names) {
			const card = cardByName(name);
			/* The title is the first element after the slot that is not the
			   sr-only status node, so nothing VISIBLE separates them. */
			let title = slot(card).nextElementSibling as HTMLElement;
			if (title.className.includes("sr-only")) {
				title = title.nextElementSibling as HTMLElement;
			}
			expect(title.textContent).toBe(name);
		}
	});

	it("retains card identity, focus and tap destination across activity refreshes", () => {
		sessionList = [
			summary({ session_id: "a", conversation_name: "Alpha", streaming: true, created_at: 100 }),
			summary({ session_id: "b", conversation_name: "Beta", streaming: true, created_at: 100 }),
		];
		const { rerender } = render(<SessionListScreen />);
		const beta = cardByName("Beta");
		beta.focus();
		for (let tick = 0; tick < 8; tick++) {
			// The server owns category/birth/id order; activity fields must never
			// cause a client-side sort or replace the focused DOM target.
			sessionList = sessionList.map((s, i) => ({ ...s, mtime: tick * 100 + i, todos_open: tick }));
			rerender(<SessionListScreen />);
			expect(cardByName("Beta")).toBe(beta);
			expect(document.activeElement).toBe(beta);
			expect(beta.parentElement?.previousElementSibling?.textContent).toContain("Alpha");
		}
		fireEvent.click(beta);
		expect(window.location.hash).toBe("#/s/b");
	});

	it("keeps keyboard focus on the same conversation across a section move", () => {
		sessionList = [summary({ session_id: "alpha", conversation_name: "Alpha", streaming: true })];
		const view = render(<SessionListScreen />);
		cardByName("Alpha").focus();
		sessionList = [summary({ session_id: "alpha", conversation_name: "Alpha", unseen: true, human_unread: reply })];
		view.rerender(<SessionListScreen />);
		expect(document.activeElement).toBe(cardByName("Alpha"));
	});

	it("orders pins and separates direct replies, decisions, ask mirrors and ambient activity", () => {
		const now = new Date();
		const daysAgo = (n: number) => new Date(now.getFullYear(), now.getMonth(), now.getDate() - n, 12).getTime() / 1000;
		sessionList = [
			summary({ session_id: "pin1", conversation_name: "First", pinned: true, pin_order: 1 }),
			summary({ session_id: "pin2", conversation_name: "Second", pinned: true, pin_order: 0, streaming: true, unseen: true, human_unread: reply, asks_open: 1 }),
			summary({ session_id: "ambient", conversation_name: "Wake", mtime: daysAgo(0), unseen: true, human_unread: null }),
			summary({ session_id: "yesterday", mtime: daysAgo(1) }),
			summary({ session_id: "week", mtime: daysAgo(6) }),
			summary({ session_id: "older", mtime: daysAgo(7) }),
			summary({ session_id: "asks", conversation_name: "Ask", needs_attention: true, pending_kind: "ask", asks_open: 3, ask_opened_at_ms: 10 }),
			summary({ session_id: "reply", conversation_name: "Direct", unseen: true, human_unread: reply, mtime: daysAgo(0) }),
			summary({ session_id: "notify", conversation_name: "Notify", agent_unread_at_ms: 80 }),
			summary({ session_id: "gate", conversation_name: "Decision", needs_attention: true, pending_kind: "approval" }),
			summary({ session_id: "child", conversation_name: "Job", background_work: true, unseen: true, human_unread: reply }),
		];
		render(<SessionListScreen />);
		const sectionHeadings = screen.getAllByRole("heading", { level: 2 });
		expect(sectionHeadings.map(h => h.textContent)).toEqual([
			"Needs you", "Pinned", "Unread", "Running", "Today", "Yesterday", "This week", "Older",
		]);
		// `Needs you` section header matches the muted styling of other section headings (no count).
		expect(sectionHeadings[0].className).toBe(sectionHeadings[2].className);
		expect(sectionNames("needs_you")).toEqual(["Decision", "Ask", "Second"]);
		expect(sectionNames("pinned")).toEqual(["First"]);
		expect(sectionNames("unread")).toEqual(["Notify", "Direct"]);
		expect(sectionNames("running")).toEqual(["Job"]);
		expect(sectionNames("today")).toEqual(["Wake"]);
		expect(cardByName("Wake").querySelector("[data-unread-dot]")).toBeNull();
		expect(cardByName("Second").querySelector(".lo-spinner")).toBeTruthy();
		expect(cardByName("Second").querySelectorAll("[data-unread-dot]")).toHaveLength(1);
		expect(cardByName("Second").textContent).toContain("★");
		expect(screen.getAllByText("Second")).toHaveLength(1);
		expect(cardByName("Second").compareDocumentPosition(cardByName("First")) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
	});

	it("renders all 4 Needs-you lanes in order with distinct marks and unified filter chips", () => {
		sessionList = [
			summary({ session_id: "gate", conversation_name: "Approve me", needs_attention: true, pending_kind: "approval", last_user_at: 100 }),
			summary({ session_id: "ask", conversation_name: "Answer me", asks_open: 2, ask_opened_at_ms: 200 }),
			summary({ session_id: "urgent", conversation_name: "Alert me", agent_unread_at_ms: 300, agent_urgent_at_ms: 300, pinned: true }),
			summary({ session_id: "wedged", conversation_name: "Stuck", live_state: "wedged", running: true, last_user_at: 400 }),
			summary({ session_id: "err", conversation_name: "Failed", unseen: true, human_unread: { sequence: 1, completion_token: "e", anchor_id: "a", kind: "error", at_ms: 150 } }),
			summary({ session_id: "err-busy", conversation_name: "Retrying", streaming: true, unseen: true, human_unread: { sequence: 1, completion_token: "eb", anchor_id: "a", kind: "error", at_ms: 500 } }),
			summary({ session_id: "passive-pin", conversation_name: "Pinned Unread", pinned: true, unseen: true, human_unread: reply }),
			summary({ session_id: "passive", conversation_name: "Passive", unseen: true, human_unread: reply }),
		];
		render(<SessionListScreen />);
		expect(sectionNames("needs_you")).toEqual(["Approve me", "Answer me", "Alert me", "Failed"]);
		expect(sectionNames("pinned")).toEqual(["Pinned Unread"]);
		expect(sectionNames("unread")).toEqual(["Passive"]);
		expect(sectionNames("running")).toEqual(["Stuck", "Retrying"]);

		// Distinct Needs-you and wedged marks
		expect(cardByName("Approve me").textContent).toContain("Approval");
		expect(cardByName("Answer me").querySelector('[role="img"]')?.className).toContain("text-warning");
		expect(cardByName("Alert me").querySelector("svg")).toBeTruthy();
		expect(cardByName("Alert me").textContent).toContain("Urgent");
		expect(cardByName("Alert me").textContent).toContain("★");
		expect(cardByName("Stuck").textContent).toContain("Not answering");
		expect(cardByName("Stuck").querySelector(".lo-spinner")).toBeNull();
		expect(cardByName("Failed").textContent).toContain("Error");
		expect(cardByName("Failed").querySelector(".text-danger")?.textContent).toBe("×");

		// Unified filter chips
		expect(screen.getByRole("button", { name: "Needs you · 4" })).toBeTruthy();
		expect(screen.getByRole("button", { name: "Unread · 2" })).toBeTruthy();
	});

	it("keeps the reserved dot slot on an idle card", () => {
		sessionList = [
			summary({ session_id: "i1", conversation_name: "Delta" }),
		];
		render(<SessionListScreen />);
		const card = cardByName("Delta");
		expect(card.textContent).not.toContain("new");

		/* The slot is always rendered — indicators change colour, never
		   geometry — so an idle card still carries the transparent dot. */
		const marker = dot(card);
		expect(marker).toBeTruthy();
		expect(marker.className).toContain("size-1.5");
		expect(marker.className).toContain("bg-transparent");
		expect(slot(card).getAttribute("aria-hidden")).toBe("true");
	});

	it("keeps a blank on an empty second line so the card height cannot collapse", () => {
		/* Round-1 design review D1: a row whose second line has NOTHING on it
		   rendered 44.00px against its neighbours' 50.89px — a 6.89px density
		   break for every card below it. The line now always carries at least
		   one blank; the fix is structural (a blank's line box is whatever the
		   reader's type scale makes it), not a magic min-height. */
		sessionList = [
			summary({ session_id: "e1", conversation_name: "Echo" }),
			summary({ session_id: "b1", conversation_name: "Beta", cwd: "~" }),
		];
		render(<SessionListScreen />);
		const echoLine = cardByName("Echo").children[1] as HTMLElement;
		expect(echoLine.textContent).toBe("\u00a0");
		/* A row with content is untouched: no phantom blank after it. */
		const betaLine = cardByName("Beta").children[1] as HTMLElement;
		expect(betaLine.textContent).toBe("~");
	});

	it("keeps wedged sessions in Running or Pinned (even with stale gate or unread error) while independent open asks still enter Needs you", () => {
		const unpinnedWedged = summary({
			session_id: "wedged-run",
			conversation_name: "Wedged running",
			live_state: "wedged",
			last_user_at: 600,
		});
		const pinnedWedged = summary({
			session_id: "wedged-pin",
			conversation_name: "Wedged pinned",
			live_state: "wedged",
			pinned: true,
			pin_order: 0,
			last_user_at: 550,
		});
		const wedgedWithStaleGate = summary({
			session_id: "wedged-gate",
			conversation_name: "Wedged gate",
			live_state: "wedged",
			needs_attention: true,
			pending_kind: "approval",
			last_user_at: 500,
		});
		const wedgedWithError = summary({
			session_id: "wedged-err",
			conversation_name: "Wedged error",
			live_state: "wedged",
			unseen: true,
			human_unread: { sequence: 1, completion_token: "we", anchor_id: "a", kind: "error", at_ms: 450 },
			last_user_at: 400,
		});
		const wedgedWithAsk = summary({
			session_id: "wedged-ask",
			conversation_name: "Wedged ask",
			live_state: "wedged",
			asks_open: 2,
			ask_opened_at_ms: 350,
			last_user_at: 300,
		});
		expect(isSessionBlockingGate(wedgedWithStaleGate)).toBe(false);
		expect(needsYouLane(unpinnedWedged)).toBeNull();
		expect(needsYouLane(pinnedWedged)).toBeNull();
		expect(needsYouLane(wedgedWithStaleGate)).toBeNull();
		expect(needsYouLane(wedgedWithError)).toBeNull();
		expect(needsYouLane(wedgedWithAsk)).toBe(1);

		sessionList = [
			unpinnedWedged,
			pinnedWedged,
			wedgedWithStaleGate,
			wedgedWithError,
			wedgedWithAsk,
		];
		render(<SessionListScreen />);
		expect(sectionNames("needs_you")).toEqual(["Wedged ask"]);
		expect(sectionNames("pinned")).toEqual(["Wedged pinned"]);
		expect(sectionNames("running")).toEqual(["Wedged running", "Wedged gate", "Wedged error"]);
		expect(screen.getByRole("button", { name: "Needs you · 1" })).toBeTruthy();

		// Wedged cards preserve amber warning dot + "Not answering" (no spinner, no stale Approval/Error).
		for (const name of ["Wedged running", "Wedged pinned", "Wedged gate", "Wedged error"]) {
			const card = cardByName(name);
			expect(card.textContent).toContain("Not answering");
			expect(card.textContent).not.toContain("Approval");
			expect(card.textContent).not.toContain("Error");
			expect(card.querySelector(".lo-spinner")).toBeNull();
			expect(card.querySelector(".bg-warning")).toBeTruthy();
			expect(card.querySelector(".text-danger")).toBeNull();
		}
		expect(cardByName("Wedged ask").textContent).toContain("Not answering");
		expect(cardByName("Wedged ask").textContent).toContain("2?");
	});
});
