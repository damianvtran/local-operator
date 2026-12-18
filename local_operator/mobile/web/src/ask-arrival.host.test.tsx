// @vitest-environment happy-dom
//
// The host and the bell, through their real wiring: the watcher's baseline and
// arrival, Answer's navigation and one-shot request, the pairing screen's silence,
// and the bell's rule for when it draws.
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { PendingAsk, SessionSummary } from "./types";

const getAsks = vi.fn(async () => ({ asks: [] as PendingAsk[] }));
vi.mock("./api", () => ({ getAsks: (...args: unknown[]) => getAsks(...(args as [])) }));

const state: { sessions: SessionSummary[]; connected: boolean; waiting: number; inbox: boolean } = {
	sessions: [], connected: true, waiting: 0, inbox: true,
};
vi.mock("./store", async (importOriginal) => {
	const actual = await importOriginal<typeof import("./store")>();
	return {
		...actual,
		useSessions: () => ({ sessions: state.sessions, connected: state.connected, revision: 0 }),
		retainSessionListStream: vi.fn(() => () => {}),
		listStreamHealth: () => ({ lastFrameAt: Date.now(), connected: state.connected }),
		sessionNameOf: (id: string) => (id === "s-71c4" ? "Release notes" : undefined),
		useWaitingTotal: () => state.waiting,
		useCapabilities: () => (state.inbox ? { features: { notifications: true, notifications_seen: true } } : null),
		useNotificationsBlock: () => (state.inbox ? {} : undefined),
	};
});

const { AskArrivalHost } = await import("./components/ask-arrival-host");
const { askWatch } = await import("./ask-watch-live");
const { AskBell } = await import("./components/ask-bell");
const { consumeAskOpen, clearAskOpenRequest } = await import("./lib/ask-open-request");
const presence = await import("./lib/ask-sheet-presence");

const row = (id: string, session: string): PendingAsk =>
	({ ask_id: id, session_id: session, created_at: 1, expires_at: 0, timeout_s: 900, urgent: false, status: "open",
		questions: [{ id: "q", question: "Which sequencing do you want?" }] }) as unknown as PendingAsk;
const summary = (id: string, asks: number): SessionSummary =>
	({ session_id: id, conversation_name: id, asks_open: asks }) as unknown as SessionSummary;

beforeEach(() => {
	state.sessions = [summary("s-71c4", 0)];
	state.connected = true; state.waiting = 0; state.inbox = true;
	getAsks.mockReset();
	getAsks.mockResolvedValue({ asks: [] });
	askWatch.reset();
	clearAskOpenRequest();
	window.location.hash = "#/";
});
afterEach(() => {
	cleanup();
	vi.useRealTimers();
	presence.resetAskSheetPresence();
	document.documentElement.style.removeProperty("font-size");
});

describe("AskArrivalHost", () => {
	it("takes a baseline first (no cue), then banners the ask that arrives, and Answer navigates once", async () => {
		const { rerender } = render(<AskArrivalHost />);
		await waitFor(() => expect(getAsks).toHaveBeenCalledTimes(1));
		await act(async () => { await Promise.resolve(); });
		expect(screen.queryByTestId("ask-arrival")).toBeNull();

		getAsks.mockResolvedValue({ asks: [row("a-3f07", "s-71c4")] });
		state.sessions = [summary("s-71c4", 1)];
		rerender(<AskArrivalHost />);
		const banner = await screen.findByTestId("ask-arrival");
		expect(banner.textContent).toContain("New question from Release notes");
		expect(screen.getByTestId("ask-live-polite").textContent).toBe("New question from Release notes. Which sequencing do you want?");
		expect(screen.getByTestId("ask-live-assertive").textContent).toBe("");

		fireEvent.click(screen.getByRole("button", { name: "Answer" }));
		expect(window.location.hash).toBe("#/s/s-71c4");
		expect(screen.queryByTestId("ask-arrival")).toBeNull();
		expect(consumeAskOpen("s-71c4")).toBe("a-3f07");
		expect(consumeAskOpen("s-71c4")).toBeNull();
	});

	it("Answer from an agent sub-screen of that conversation goes BACK to it, not a second push", async () => {
		window.location.hash = "#/s/s-71c4/a/job-1";
		const back = vi.spyOn(history, "back").mockImplementation(() => {});
		history.replaceState({ ...history.state, loMobileHasInAppPredecessor: true }, "");
		const { rerender } = render(<AskArrivalHost />);
		await waitFor(() => expect(getAsks).toHaveBeenCalledTimes(1));
		await act(async () => { await Promise.resolve(); });
		getAsks.mockResolvedValue({ asks: [row("a-3f07", "s-71c4")] });
		state.sessions = [summary("s-71c4", 1)];
		rerender(<AskArrivalHost />);
		fireEvent.click(await screen.findByRole("button", { name: "Answer" }));
		expect(back).toHaveBeenCalledTimes(1);
		expect(consumeAskOpen("s-71c4")).toBe("a-3f07");
		back.mockRestore();
	});

	it("an urgent arrival is announced assertively and stays until acted on", async () => {
		const { rerender } = render(<AskArrivalHost />);
		await waitFor(() => expect(getAsks).toHaveBeenCalledTimes(1));
		await act(async () => { await Promise.resolve(); });
		getAsks.mockResolvedValue({ asks: [{ ...row("a-3f07", "s-71c4"), urgent: true }] });
		state.sessions = [summary("s-71c4", 1)];
		rerender(<AskArrivalHost />);
		await screen.findByTestId("ask-arrival");
		expect(screen.getByTestId("ask-live-assertive").textContent).toMatch(/^Urgent\. New question/);
		expect(screen.getByTestId("ask-live-polite").textContent).toBe("");
		expect(askWatch.getSnapshot().cue?.autoHideMs).toBeNull();
	});

	it("reads nothing and builds no cue on the pairing screen", async () => {
		window.location.hash = "#/pair";
		const { rerender } = render(<AskArrivalHost />);
		state.sessions = [summary("s-71c4", 1)];
		rerender(<AskArrivalHost />);
		document.dispatchEvent(new Event("visibilitychange"));
		window.dispatchEvent(new Event("online"));
		await act(async () => { await new Promise((resolve) => setTimeout(resolve, 20)); });
		expect(getAsks).not.toHaveBeenCalled();
		expect(screen.queryByTestId("ask-arrival")).toBeNull();
	});
});

describe("AskArrivalHost under an open asks sheet", () => {
	/* The banner is z-40 under the Sheet's z-50 with its siblings inert: a cue that
	   lands there is covered. Its auto-hide must not run unseen, and on close only a
	   banner for asks the sheet already showed is dropped. */
	const arrive = async (rerender: (ui: React.ReactElement) => void) => {
		getAsks.mockResolvedValue({ asks: [row("a-3f07", "s-71c4")] });
		state.sessions = [summary("s-71c4", 1)];
		rerender(<AskArrivalHost />);
		await screen.findByTestId("ask-arrival");
	};
	const baseline = async () => {
		const view = render(<AskArrivalHost />);
		await waitFor(() => expect(getAsks).toHaveBeenCalledTimes(1));
		await act(async () => { await Promise.resolve(); });
		return view;
	};

	it("reports the cue's asks to the sheet and does not run the 8 s timer while it covers the banner", async () => {
		/* FAKE TIMERS FIRST: the banner's 8 s timer is armed when the cue lands, so a clock
		   installed after it would leave the real timer running and the pause untested. */
		vi.useFakeTimers({ shouldAdvanceTime: true });
		const { rerender } = await baseline();
		const closeSheet = presence.registerOpenAskSheet("t");
		await arrive(rerender.bind(null));
		expect(presence.askSheetPresence.getState().arrived).toEqual(["a-3f07"]);
		expect(presence.askSheetPresence.getState().sessionOf["a-3f07"]).toBe("s-71c4");
		await act(async () => { vi.advanceTimersByTime(20_000); });
		expect(screen.getByTestId("ask-arrival")).toBeTruthy();
		/* Closed without having shown it: the banner is still owed, with a FRESH timer. */
		act(() => closeSheet());
		await act(async () => { vi.advanceTimersByTime(7_000); });
		expect(screen.getByTestId("ask-arrival")).toBeTruthy();
		await act(async () => { vi.advanceTimersByTime(2_000); });
		expect(screen.queryByTestId("ask-arrival")).toBeNull();
	});

	it("drops, on close, the banner for an ask the sheet already showed", async () => {
		const { rerender } = await baseline();
		const closeSheet = presence.registerOpenAskSheet("t");
		await arrive(rerender.bind(null));
		act(() => presence.acknowledgeAskArrivals(["a-3f07"]));
		act(() => closeSheet());
		await waitFor(() => expect(screen.queryByTestId("ask-arrival")).toBeNull());
	});
});

describe("AskBell", () => {
	it("draws only while something is waiting, carrying the one count", () => {
		const { container, rerender } = render(<AskBell />);
		expect(container.firstChild).toBeNull();
		state.waiting = 2;
		rerender(<AskBell />);
		expect(screen.getByRole("button", { name: "Inbox, 2 questions waiting" })).toBeTruthy();
		expect(screen.getByTestId("ask-bell").textContent).toBe("2");
	});

	it("is absent at large text (the dock, banner and drawer carry the count) and when no inbox is served", () => {
		state.waiting = 2;
		document.documentElement.style.fontSize = "32px";
		const { container, rerender } = render(<AskBell />);
		expect(container.firstChild).toBeNull();
		document.documentElement.style.removeProperty("font-size");
		state.inbox = false;
		rerender(<AskBell />);
		expect(container.firstChild).toBeNull();
	});
});
