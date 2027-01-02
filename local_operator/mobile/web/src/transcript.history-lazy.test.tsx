// @vitest-environment happy-dom
//
// History pages request `?details=lazy` only when the relay advertises
// `capabilities.lazy_tool_details`. The same reducer and expand route the
// compact seed uses then apply to scroll-back pages; an older relay (no
// capability) receives today's request and today's full page.
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { Transcript } from "./components/transcript";
import { getHistory } from "./api";
import type { Capabilities, TranscriptEntry } from "./types";

vi.mock("./api", () => ({
	getHistory: vi.fn(async () => ({ entries: [], has_more: false })),
	getSubagentHistory: vi.fn(async () => ({ entries: [], has_more: false })),
	imageUrl: vi.fn(() => ""),
}));

let capabilities: Capabilities | null = null;
vi.mock("./store", async (importOriginal) => {
	const actual = await importOriginal<typeof import("./store")>();
	return { ...actual, useCapabilities: () => capabilities };
});

afterEach(() => {
	cleanup();
	vi.clearAllMocks();
	capabilities = null;
});

function entry(id: string, kind: TranscriptEntry["kind"], text = "", extra: Partial<TranscriptEntry> = {}): TranscriptEntry {
	return {
		id, kind, text, tool_call_id: "", tool_name: "", tool_state: "done",
		summary: "", intent: "", diff_added: 0, diff_removed: 0, elapsed_s: 0,
		error: "", details: {}, final: true, text_complete: true, ...extra,
	};
}

const tool = (id: string) => entry(id, "tool", "", {
	tool_name: "bash", tool_call_id: id, summary: `run ${id}`,
});

/** The newest rows of a tool-heavy session (the compact seed). */
const seed = (): TranscriptEntry[] => [
	...Array.from({ length: 17 }, (_, i) => tool(`old-${i}`)),
	entry("u-9", "user", "next request"),
	tool("t-9"),
	entry("answer-9", "assistant", "finished"),
];

async function pageOnce() {
	render(<Transcript pid="hist-lazy" entries={seed()} hasOlder />);
	await act(async () => { await new Promise((r) => setTimeout(r, 60)); });
	fireEvent.click(screen.getByRole("button", { name: "Load earlier messages" }));
	await waitFor(() => expect(getHistory).toHaveBeenCalledTimes(1));
	return vi.mocked(getHistory).mock.calls[0];
}

describe("lazy history paging", () => {
	it("asks for details=lazy when the relay advertises lazy_tool_details", async () => {
		capabilities = { lazy_tool_details: { available: true, version: 1 } };
		const call = await pageOnce();
		expect(call[1]).toBe("old-0");
		expect(call[2]).toBe(120);
		expect(call[3]).toEqual({ detailsLazy: true });
	});

	it("keeps today's request when the relay advertises no capability", async () => {
		capabilities = { human_unread: 1 };
		const call = await pageOnce();
		expect(call[3]).toEqual({ detailsLazy: false });
	});

	it("keeps today's request when capabilities are unknown (older relay)", async () => {
		capabilities = null;
		const call = await pageOnce();
		expect(call[3]).toEqual({ detailsLazy: false });
	});
});
