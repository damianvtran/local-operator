// @vitest-environment happy-dom
//
// The answer card INSIDE the sheet (ask revamp PR 3c): a late answer on a timed-out ask,
// a draft kept when the ask ends under the reader, and a refusal read by what is true now.
// The card's own rules are in `ask-card.test.tsx` and `lib/ask-answer.test.ts`.
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AsksSheet } from "./components/asks-sheet";
import { resetAskSheetPresence } from "./lib/ask-sheet-presence";
import type { PendingAsk } from "./types";

vi.mock("./api", async (importOriginal) => {
	const actual = await importOriginal<typeof import("./api")>();
	return {
		...actual,
		getAsks: vi.fn(async () => ({ asks: [] })),
		sendCommand: vi.fn(async () => ({ ok: true, detail: "answered" })),
	};
});
let revision = 0;
vi.mock("./store", async (importOriginal) => {
	const actual = await importOriginal<typeof import("./store")>();
	return {
		...actual,
		useSessions: () => ({ sessions: [], connected: true, revision: 0 }),
		useProjection: () => ({ projection: null, connected: true }),
		useAsksRevision: () => revision,
	};
});
const { getAsks, sendCommand, HttpError } = await import("./api");
const reads = getAsks as ReturnType<typeof vi.fn>;
const sends = sendCommand as ReturnType<typeof vi.fn>;

function ask(id: string, patch: Partial<PendingAsk> = {}): PendingAsk {
	return {
		ask_id: id,
		session_id: "mine",
		cwd: "/tmp/w",
		created_at: Number(id.replace(/\D/g, "")) || 1,
		expires_at: Date.now() + 900_000,
		timeout_s: 900,
		urgent: false,
		status: "open",
		delivered: false,
		questions: [
			{ id: "q1", question: `question ${id}?`, options: [{ label: "yes", description: "" }, { label: "no", description: "" }], multi: false, secret: false, persist: false },
		],
		...patch,
	} as PendingAsk;
}
const cardId = () => screen.getByTestId("ask-card").getAttribute("data-ask-id");
const sheet = () => <AsksSheet open onClose={() => {}} currentSessionId="mine" />;

beforeEach(() => {
	revision = 0;
	localStorage.clear();
	reads.mockResolvedValue({ asks: [] });
	sends.mockResolvedValue({ ok: true, detail: "answered" });
});
afterEach(() => {
	cleanup();
	vi.useRealTimers();
	resetAskSheetPresence();
	vi.clearAllMocks();
});

describe("a late answer", () => {
	it("is sent from a timed-out ask, keeps the card in front, and reads 'Answered late' (never Sent, never a count)", async () => {
		reads.mockResolvedValue({ asks: [ask("a-1", { status: "timed_out" })] });
		render(sheet());
		/* A queue of only timed-out asks opens in List; the reader taps the row. */
		fireEvent.click(await screen.findByTestId("ask-row"));
		await screen.findByTestId("ask-card");
		/* A late card keeps the neutral title: "All caught up" would contradict Send late. */
		expect(screen.getByRole("dialog").textContent).toContain("Questions");
		expect(screen.queryByText("All caught up")).toBeNull();
		fireEvent.click(screen.getByRole("radio", { name: /^yes$/ }));
		expect(screen.getByTestId("ask-send").textContent).toBe("Send late");
		/* The re-read that follows the send says `late`, with this page's answer. */
		reads.mockResolvedValue({ asks: [ask("a-1", { status: "late", delivered: true, answers: { q1: ["yes"] } })] });
		fireEvent.click(screen.getByTestId("ask-send"));
		await waitFor(() =>
			expect(sends).toHaveBeenCalledWith("mine", { op: "ask_respond", ask_id: "a-1", answers: { q1: ["yes"] } }),
		);
		await waitFor(() => expect(screen.getByText("Answered late — the agent was told")).toBeTruthy());
		expect(cardId()).toBe("a-1");
		expect(screen.queryByTestId("ask-sheet-after")).toBeNull();
		expect(screen.queryByTestId("ask-send")).toBeNull();
	});

	it("reads late at once, before the re-read lands, and does not offer Send late a second time", async () => {
		reads.mockResolvedValue({ asks: [ask("a-1", { status: "timed_out" })] });
		render(sheet());
		/* A queue of only timed-out asks opens in List; the reader taps the row. */
		fireEvent.click(await screen.findByTestId("ask-row"));
		await screen.findByTestId("ask-card");
		fireEvent.click(screen.getByRole("radio", { name: /^yes$/ }));
		/* The re-read still says timed_out: the sheet's own fact (it sent the answer) wins. */
		fireEvent.click(screen.getByTestId("ask-send"));
		await waitFor(() => expect(screen.getByText("Answered late — the agent was told")).toBeTruthy());
		expect(screen.queryByTestId("ask-send")).toBeNull();
		expect(cardId()).toBe("a-1");
	});
});

describe("an ask that ends under the reader", () => {
	it("keeps the typed draft read-only with the kept note and Copy my answer when it is withdrawn", async () => {
		reads.mockResolvedValue({ asks: [ask("a-1")] });
		const view = render(sheet());
		await screen.findByTestId("ask-card");
		fireEvent.click(screen.getByRole("radio", { name: /^yes$/ }));
		reads.mockResolvedValue({ asks: [ask("a-1", { status: "withdrawn" })] });
		revision = 1;
		view.rerender(sheet());
		await waitFor(() => expect(screen.getByText("Withdrawn — the agent no longer needs an answer")).toBeTruthy());
		expect(screen.getByText("Your answer was not sent. It is kept below.")).toBeTruthy();
		expect(screen.getByRole("radio", { name: /^yes$/ }).getAttribute("aria-checked")).toBe("true");
		expect(screen.queryByTestId("ask-send")).toBeNull();
		expect(screen.getByRole("button", { name: "Copy my answer" })).toBeTruthy();
	});
});

describe("a refused answer", () => {
	it("is read by what is true now: 'Answered on your desktop' once, the draft kept, no server sentence", async () => {
		reads.mockResolvedValue({ asks: [ask("a-1")] });
		render(sheet());
		await screen.findByTestId("ask-card");
		fireEvent.click(screen.getByRole("radio", { name: /^yes$/ }));
		sends.mockRejectedValueOnce(new HttpError(409, "already answered by desktop."));
		reads.mockResolvedValue({
			asks: [ask("a-1", { status: "answered", delivered: true, answered_by: { surface: "desktop" }, answers: { q1: ["no"] } })],
		});
		fireEvent.click(screen.getByTestId("ask-send"));
		await waitFor(() => expect(screen.getByText("Answered on your desktop")).toBeTruthy());
		expect(screen.getByText("Your answer was not sent. It is kept below.")).toBeTruthy();
		expect(screen.queryByText("already answered by desktop.")).toBeNull();
		expect(screen.queryByTestId("ask-refused")).toBeNull();
		/* The card did not walk away from the reader. */
		expect(cardId()).toBe("a-1");
	});

	it("says 'Not sent — you're offline' when nothing reached the computer, and keeps the controls", async () => {
		reads.mockResolvedValue({ asks: [ask("a-1")] });
		render(sheet());
		await screen.findByTestId("ask-card");
		fireEvent.click(screen.getByRole("radio", { name: /^yes$/ }));
		sends.mockRejectedValueOnce(new TypeError("Failed to fetch"));
		fireEvent.click(screen.getByTestId("ask-send"));
		expect((await screen.findByTestId("ask-refused")).textContent).toBe("Not sent — you're offline. Retry");
		expect((screen.getByTestId("ask-send") as HTMLButtonElement).disabled).toBe(false);
		await act(async () => {});
	});
});
