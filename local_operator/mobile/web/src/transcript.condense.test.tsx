// @vitest-environment happy-dom
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { Transcript } from "./components/transcript";
import { toCondenseRecord } from "./lib/condense-records";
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
const tool = (id: string, extra: Partial<TranscriptEntry> = {}) => entry(id, "tool", "", {
	tool_name: "bash", tool_call_id: id, summary: `run ${id}`, elapsed_s: 2, ...extra,
});

function settledTurn(prefix = "t") {
	return [
		entry(`${prefix}-u`, "user", "First question line\nThe rest of the prompt"),
		tool(`${prefix}-1`), tool(`${prefix}-2`), tool(`${prefix}-3`),
		entry(`${prefix}-a`, "assistant", "The answer"),
	];
}

describe("condensed transcript rendering", () => {
	it("condenses a settled turn on first paint and restores every flat row on one tap with zero nested folds", () => {
		const rows = settledTurn();
		const view = render(<Transcript pid="s" entries={rows} />);
		/* The prompt keeps ALL its text while the turn is condensed, instead of
		   dropping everything after the first line as it used to. A short prompt
		   like this one is not clamped; only a VERY long one is (`UserText`; see
		   transcript.user-fold.test.tsx). */
		const prompt = view.container.querySelector<HTMLElement>("[data-user-text]")!;
		expect(prompt.textContent).toBe("First question line\nThe rest of the prompt");
		expect(prompt.style.overflow).toBe("");
		expect(screen.queryByText("run t-1")).toBeNull();
		expect(screen.getByText("The answer")).toBeTruthy();
		expect(view.container.querySelectorAll("[data-condense-header]").length).toBe(1);
		expect(view.container.querySelector("[data-condense-fold]")).toBeNull();
		expect(getHistory).not.toHaveBeenCalled();

		// Single-tier: ONE click expands all tool rows directly inside the quiet rail.
		fireEvent.click(view.container.querySelector("[data-condense-header]")!);
		expect(view.container.querySelector<HTMLElement>("[data-user-text]")!.style.overflow).toBe("");
		expect(view.container.querySelector("[data-condense-fold]")).toBeNull();
		expect(view.container.querySelector("[data-tool-group-rail]")).not.toBeNull();
		expect(screen.getByText("run t-1")).toBeTruthy();
		expect(screen.getByText("run t-2")).toBeTruthy();
		expect(screen.getByText("run t-3")).toBeTruthy();
		expect(getHistory).not.toHaveBeenCalled();
	});

	it("condenses tool #1 immediately while streaming and never flip-flops across settle", () => {
		const runningRows = [
			entry("u", "user", "Check build"),
			tool("t-1", { tool_state: "running", intent: "Checking build status", elapsed_s: 0 }),
		];
		const view = render(<Transcript pid="s" entries={runningRows} streaming />);
		const activeBar = view.container.querySelector("[data-condensed-turn]");
		expect(activeBar).not.toBeNull();
		expect(activeBar?.getAttribute("data-tool-group-active")).toBe("true");
		expect(activeBar?.textContent).toContain("Checking build status");
		expect(view.container.querySelector("[data-condense-fold]")).toBeNull();
		expect(screen.queryByText("run t-1")).toBeNull();

		// Settling transitions the same tool-group bar cleanly to past tense without uncondensing.
		const settledRows = [
			entry("u", "user", "Check build"),
			tool("t-1", { tool_state: "done", intent: "Checking build status", elapsed_s: 6 }),
			entry("a", "assistant", "Build is green."),
		];
		view.rerender(<Transcript pid="s" entries={settledRows} streaming={false} />);
		const settledBar = view.container.querySelector("[data-condensed-turn]");
		expect(settledBar).not.toBeNull();
		expect(settledBar?.getAttribute("data-tool-group-active")).toBeNull();
		expect(settledBar?.textContent).toContain("Worked for 6s");
		expect(settledBar?.textContent).not.toContain("Checking build status");
	});

	it("shows zero failure badges on collapsed tool-group headers and surfaces failed rows on expand", () => {
		const view = render(<Transcript pid="s" entries={[
			entry("u", "user", "Run suite"),
			tool("a", { intent: "Running tests", elapsed_s: 2 }),
			tool("b", { tool_state: "failed", error: "exit 1", intent: "Running tests", elapsed_s: 3 }),
			tool("c", { intent: "Checking results", elapsed_s: 1 }),
			entry("answer", "assistant", "Found a failing test."),
		]} />);
		const bar = view.container.querySelector("[data-condensed-turn]");
		expect(bar).not.toBeNull();
		// Operator ruling: zero failure tallies, zero status glyphs on collapsed header.
		expect(bar?.querySelector("[data-failed-count]")).toBeNull();
		expect(bar?.textContent).not.toContain("✗");
		expect(bar?.textContent).not.toContain("Includes a failed action");
		// Expanding reveals the failed tool row clearly inside the flat rail.
		fireEvent.click(bar!.querySelector("[data-condense-header]")!);
		fireEvent.click(screen.getByText("run b").closest("button")!);
		expect(screen.getByText("exit 1")).toBeTruthy();
	});

	it("retains corrected row coordinates on the render after a disclosure click", () => {
		const rows = settledTurn();
		const view = render(<Transcript pid="follow-up-render" entries={rows} />);
		const scroller = view.container.querySelector<HTMLElement>(".lo-scroll")!;
		const header = view.container.querySelector<HTMLElement>("[data-condense-header]")!;
		Object.defineProperty(scroller, "scrollHeight", { value: 3000, configurable: true });
		Object.defineProperty(scroller, "clientHeight", { value: 500, configurable: true });
		scroller.scrollTop = 200;
		vi.spyOn(scroller, "getBoundingClientRect").mockReturnValue({ top: 100 } as DOMRect);
		vi.spyOn(header, "getBoundingClientRect").mockImplementation(() => ({
			top: (header.getAttribute("aria-expanded") === "true" ? 700 : 600) - scroller.scrollTop,
		}) as DOMRect);
		const geometry = vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockImplementation(function (this: HTMLElement) {
			return { top: this.hasAttribute("data-completion-anchor") ? 900 - scroller.scrollTop : 0 } as DOMRect;
		});
		try {
			fireEvent.click(header);
			expect(scroller.scrollTop).toBe(300);
			view.rerender(<Transcript pid="follow-up-render" entries={[...rows]} />);
			expect(scroller.scrollTop).toBe(300);
		} finally {
			geometry.mockRestore();
		}
	});

	it("anchors a toggled bar in the scroller's coordinate frame", () => {
		const { container } = render(<Transcript pid="s" entries={settledTurn()} />);
		const scroller = container.querySelector<HTMLElement>(".lo-scroll")!;
		const header = container.querySelector<HTMLElement>("[data-condense-header]")!;
		Object.defineProperty(scroller, "scrollHeight", { value: 2000, configurable: true });
		Object.defineProperty(scroller, "clientHeight", { value: 500, configurable: true });
		scroller.scrollTop = 200;
		vi.spyOn(scroller, "getBoundingClientRect").mockReturnValue({ top: 100 } as DOMRect);
		/* The tap reads 400; expansion moves the bar to 500. Relative to the
		   scroller that is 300 → 400, so follow must add 100. Comparing the
		   second viewport-relative top to the first one would add nothing. */
		vi.spyOn(header, "getBoundingClientRect")
			.mockReturnValueOnce({ top: 400 } as DOMRect)
			.mockReturnValue({ top: 500 } as DOMRect);
		fireEvent.click(header);
		expect(scroller.scrollTop).toBe(300);
	});

	it("does not paint a blank notice with an empty custom type", () => {
		const blank = entry("blank", "notice", "", { custom_type: "" });
		expect(toCondenseRecord(blank)).toBeNull();
		const { container } = render(<Transcript pid="s" entries={[blank]} />);
		expect(container.querySelectorAll("[data-completion-anchor]").length).toBe(0);
	});

	it("completes a head-cut settled run through bounded history pages, not a full read", async () => {
		const older = Array.from({ length: 120 }, (_, i) => tool(`old-${i}`));
		vi.mocked(getHistory).mockResolvedValue({ entries: older, has_more: false });
		const tail = [...Array.from({ length: 79 }, (_, i) => tool(`tail-${i}`)), entry("answer", "assistant", "settled")];
		render(<Transcript pid="s" entries={tail} />);
		await waitFor(() => expect(getHistory).toHaveBeenCalled());
		expect(vi.mocked(getHistory).mock.calls.length).toBeLessThanOrEqual(3);
		expect(vi.mocked(getHistory).mock.calls[0][2]).toBe(120);
	});
});
