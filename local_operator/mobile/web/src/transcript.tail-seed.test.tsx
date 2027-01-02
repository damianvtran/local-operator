// @vitest-environment happy-dom
//
// A RELAY-WEB SWITCH IS ONE REQUEST WHEN THE SEED FILLS THE VIEW.
// `mobile/web/src/store.ts` opens a conversation with `?tail=20&details=lazy`
// (PR #6304): the newest 20 rows of one continuous transcript, `tail_slice_frame`
// stating `transcript_has_older: true` and dropping `transcript_head_pinned`.
// That seed has NO hole — its oldest row is the chronological neighbour of the
// page behind it — so the transcript must not fetch history on mount (neither
// the pinned-head mount fetch nor the head-completion auto-fill): the reader
// reaches the page by scrolling near the top or tapping the top slot, exactly
// as they page any other transcript. Only a PINNED head (opener above a disjoint
// tail) still fills its middle without a gesture.
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { Transcript } from "./components/transcript";
import { getHistory } from "./api";
import type { TranscriptEntry } from "./types";

vi.mock("./api", () => ({
	getHistory: vi.fn(async () => ({ entries: [], has_more: false })),
	getSubagentHistory: vi.fn(async () => ({ entries: [], has_more: false })),
	imageUrl: vi.fn(() => ""),
}));

afterEach(() => {
	cleanup();
	vi.clearAllMocks();
});

function entry(id: string, kind: TranscriptEntry["kind"], text = "", extra: Partial<TranscriptEntry> = {}): TranscriptEntry {
	return {
		id, kind, text, tool_call_id: "", tool_name: "", tool_state: "done",
		summary: "", intent: "", diff_added: 0, diff_removed: 0, elapsed_s: 0,
		error: "", details: {}, final: true, text_complete: true, ...extra,
	};
}
const tool = (id: string) => entry(id, "tool", "", {
	tool_name: "bash", tool_call_id: id, summary: `run ${id}`, elapsed_s: 2,
});

/** A `?tail=20` seed that lands mid-turn: the newest rows of a tool-heavy
 *  session, starting inside a turn's tool run and ending on its answer. The top
 *  run is head-cut and collapsible (the shape the auto-fill used to chase). */
const midTurnSeed = (): TranscriptEntry[] => [
	...Array.from({ length: 17 }, (_, i) => tool(`old-${i}`)),
	entry("u-9", "user", "next request"),
	tool("t-9"),
	entry("answer-9", "assistant", "finished"),
];

/** A page of older rows the daemon answers from /history (newest last). */
const page = (prefix: string, count: number): TranscriptEntry[] =>
	Array.from({ length: count }, (_, i) => tool(`${prefix}-${i}`));

const scrollerOf = (container: HTMLElement) =>
	container.querySelector<HTMLElement>(".lo-scroll") as HTMLElement;

describe("a contiguous tail-sliced seed (transcript_has_older, unpinned)", () => {
	it("opens on the newest rows with NO history request at all — not the mount fetch, not the head-completion auto-fill", async () => {
		vi.mocked(getHistory).mockImplementation(async () => ({ entries: page("p", 120), has_more: true }));
		const { container } = render(<Transcript pid="tail-switch" entries={midTurnSeed()} hasOlder />);
		await act(async () => { await new Promise((r) => setTimeout(r, 120)); });
		expect(getHistory).not.toHaveBeenCalled();
		// The seed's own rows are what the reader sees: the newest answer and the
		// turn that produced it, not a hole.
		expect(screen.getByText("finished")).toBeTruthy();
		expect(container.textContent).toContain("next request");
		// `transcript_has_older` stays truthful: the top slot says earlier history
		// exists and is one tap away.
		expect(container.querySelector("[data-history-slot=idle]")).toBeTruthy();
		expect(container.querySelector("[data-history-seam]")).toBeNull();
	});

	it("scrolls up near the top to page history from the oldest seeded row, one page per gesture", async () => {
		vi.mocked(getHistory)
			.mockResolvedValueOnce({ entries: page("p1", 120), has_more: true })
			.mockResolvedValueOnce({ entries: page("p2", 60), has_more: false });
		const { container } = render(<Transcript pid="tail-scroll" entries={midTurnSeed()} hasOlder />);
		await act(async () => { await new Promise((r) => setTimeout(r, 60)); });
		expect(getHistory).not.toHaveBeenCalled();

		const scroller = scrollerOf(container);
		await act(async () => { fireEvent.scroll(scroller); });
		await waitFor(() => expect(getHistory).toHaveBeenCalledTimes(1));
		// Cursor = the seed's oldest journal row, page size = the mounted PAGE.
		expect(vi.mocked(getHistory).mock.calls[0][1]).toBe("old-0");
		expect(vi.mocked(getHistory).mock.calls[0][2]).toBe(120);
		// The page is held and mounted; more remains, so the offer stands. The
		// prepended tool rows condense into a top bar anchored on the page's oldest
		// row, and the bar states it is still cut (hasMore).
		await waitFor(() => expect(container.querySelector('[data-condense-header*="p1-0"]')).toBeTruthy());
		const topBar = container.querySelector('[data-condensed-turn]') as HTMLElement;
		expect(topBar.getAttribute("title") ?? topBar.textContent ?? "").toMatch(/earlier messages|steps/i);
		expect(container.querySelector("[data-history-slot=idle]")).toBeTruthy();

		await act(async () => { fireEvent.scroll(scroller); });
		await waitFor(() => expect(getHistory).toHaveBeenCalledTimes(2));
		expect(vi.mocked(getHistory).mock.calls[1][1]).toBe("p1-0");
		// The daemon said there is nothing older: the slot states the start and
		// stops offering a fetch.
		await waitFor(() => expect(container.querySelector("[data-history-slot=start]")).toBeTruthy());
		expect(container.querySelector("[data-history-slot=idle]")).toBeNull();
	});

	it("offers the top slot as the gesture when the seed is shorter than the view", async () => {
		vi.mocked(getHistory).mockResolvedValueOnce({ entries: page("p1", 60), has_more: true });
		const { container } = render(<Transcript pid="tail-slot" entries={midTurnSeed()} hasOlder />);
		await act(async () => { await new Promise((r) => setTimeout(r, 60)); });
		expect(getHistory).not.toHaveBeenCalled();
		fireEvent.click(screen.getByRole("button", { name: "Load earlier messages" }));
		await waitFor(() => expect(getHistory).toHaveBeenCalledTimes(1));
		expect(vi.mocked(getHistory).mock.calls[0][1]).toBe("old-0");
		// The tapped page lands above the seed (the prepended rows' top bar is
		// anchored on the page's oldest row) and the reader can still page on.
		await waitFor(() => expect(container.querySelector('[data-condense-header*="p1-0"]')).toBeTruthy());
		expect(container.querySelector("[data-history-slot=idle]")).toBeTruthy();
	});

	it("a pinned head still fills its middle without a gesture (the pin IS the hole)", async () => {
		const pinned = [entry("opener", "user", "opener"), ...Array.from({ length: 30 }, (_, i) => tool(`tail-${i}`))];
		vi.mocked(getHistory).mockResolvedValue({ entries: page("mid", 10), has_more: true });
		render(<Transcript pid="pinned-control" entries={pinned} headPinned />);
		await waitFor(() => expect(getHistory).toHaveBeenCalledTimes(1));
		// Cursor skips the pinned opener: the tail's oldest row.
		expect(vi.mocked(getHistory).mock.calls[0][1]).toBe("tail-0");
	});
});
