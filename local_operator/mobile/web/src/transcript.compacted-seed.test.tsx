// @vitest-environment happy-dom
//
// PR #4521 QA Q3: a compacted session's render opens at the compaction marker
// and pins no opener, so a short kept window reaches the client as a handful of
// rows with `transcript_head_pinned` absent. Read as uncapped, the relay SPA
// painted no load-earlier slot, made no mount fetch, and had nothing to scroll,
// so every turn the compaction summarised was unreachable. The daemon now says
// `transcript_has_older`; these tests pin that the client pages on it WITHOUT
// treating `entries[0]` as a pinned opener (QA Q1's false opener) — and that the
// seed itself is a contiguous tail, so the slot is the offer and the switch does
// not read history on its own (a compact seed is one request).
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

function row(id: string, kind: TranscriptEntry["kind"], text: string): TranscriptEntry {
	return {
		id, kind, text, tool_call_id: "", tool_name: "", tool_state: "done",
		summary: "", intent: "", diff_added: 0, diff_removed: 0, elapsed_s: 0,
		error: "", details: {}, final: true, text_complete: true,
	};
}

/** The QA shape: the newest compaction's marker, then a 3-turn kept window. */
const compactedSeed = (): TranscriptEntry[] => [
	{ ...row("cmp-2", "notice", "summary c2"), custom_type: "compaction" },
	...[120, 121, 122].flatMap((i) => [row(`req-${i}`, "user", `req ${i}`), row(`final-${i}`, "assistant", `final ${i}`)]),
];

describe("short compacted seed (transcript_has_older)", () => {
	it("Q3: offers load-earlier with no request on mount, and the tap pages history", async () => {
		vi.mocked(getHistory).mockResolvedValue({
			entries: [row("req-119", "user", "req 119"), row("final-119", "assistant", "final 119")],
			has_more: true,
		});
		const { container } = render(<Transcript pid="s" entries={compactedSeed()} hasOlder />);
		// The kept window is contiguous with the history behind it: opening it
		// never fetches (the mount fetch belongs to a pinned head only).
		await act(async () => { await new Promise((r) => setTimeout(r, 50)); });
		expect(getHistory).not.toHaveBeenCalled();
		// The offer is there and tappable even though there is nothing to scroll.
		const slot = container.querySelector("[data-history-slot=idle]");
		expect(slot).toBeTruthy();
		fireEvent.click(screen.getByRole("button", { name: "Load earlier messages" }));
		await waitFor(() => expect(getHistory).toHaveBeenCalledTimes(1));
		// Paged from the render's own oldest row: nothing is skipped as an opener.
		expect(vi.mocked(getHistory).mock.calls[0][1]).toBe("cmp-2");
		await waitFor(() => expect(screen.getByText("final 119")).toBeTruthy());
		// More remains, so the reader still has the load-earlier control.
		await waitFor(() => expect(container.querySelector("[data-history-slot=idle]")).toBeTruthy());
	});

	it("Q1 guard: a user row at the head is paged from, never detached as the opener", async () => {
		const seed = compactedSeed().slice(1); // the marker trimmed: req-120 heads it
		const { container } = render(<Transcript pid="s" entries={seed} hasOlder />);
		await act(async () => { await new Promise((r) => setTimeout(r, 50)); });
		expect(getHistory).not.toHaveBeenCalled();
		fireEvent.click(container.querySelector<HTMLButtonElement>("[data-history-slot=idle] button")!);
		await waitFor(() => expect(getHistory).toHaveBeenCalledTimes(1));
		expect(vi.mocked(getHistory).mock.calls[0][1]).toBe("req-120");
	});

	it("control: the same seed from an older daemon (no field) stays uncapped", async () => {
		const { container } = render(<Transcript pid="s" entries={compactedSeed()} />);
		await new Promise((r) => setTimeout(r, 50));
		expect(getHistory).not.toHaveBeenCalled();
		expect(container.querySelector("[data-history-slot]")).toBeNull();
	});
});
