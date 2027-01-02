// @vitest-environment happy-dom
//
// The phone's on-demand tool details for the compact seed (`?details=lazy`).
//
// The seed frame posts settled tool rows WITHOUT their expand payload
// (output/diff/bulky args) and stamps `details_lazy`; the row fetches the full
// payload the first time it is expanded (`GET /api/sessions/{id}/entries/{id}
// /details`, `lib/entry-details.ts`). This pins the renderer's half: the row
// stays expandable, the expansion shows a spinner (never an empty block) while
// the read is in flight, the fetched output renders, a failed read keeps the
// seed copy and offers a retry that asks again, the payload is cached so a
// re-expand asks once, and a row the seed kept whole never fetches at all.
import { cleanup, fireEvent, render, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { getEntryDetails } from "./api";
import { ToolRow } from "./components/tool-row";
import { clearEntryDetailsCache } from "./lib/entry-details";
import type { TranscriptEntry } from "./types";

vi.mock("./api", () => ({
	getEntryDetails: vi.fn(),
}));

const getDetails = vi.mocked(getEntryDetails);

afterEach(() => {
	cleanup();
	getDetails.mockReset();
	clearEntryDetailsCache();
});

function toolRow(over: Partial<TranscriptEntry> = {}): TranscriptEntry {
	return {
		id: "tc-call_1",
		kind: "tool",
		text: "",
		tool_call_id: "call_1",
		tool_name: "bash",
		tool_state: "done",
		summary: "pytest -q",
		intent: "",
		diff_added: 0,
		diff_removed: 0,
		elapsed_s: 0,
		error: "",
		details: { args: { command: "pytest -q" } },
		final: false,
		...over,
	};
}

/** A settled row as the `?details=lazy` seed posts it: output gone, flag set. */
const strippedRow = (): TranscriptEntry =>
	toolRow({ details: { args: { command: "pytest -q" } }, details_lazy: true });

const FULL_DETAILS = { args: { command: "pytest -q" }, output: "3 passed in 0.41s" };

function deferred<T>() {
	let resolve!: (value: T) => void;
	let reject!: (reason: unknown) => void;
	const promise = new Promise<T>((res, rej) => {
		resolve = res;
		reject = rej;
	});
	return { promise, resolve, reject };
}

describe("lazy tool details on the phone row", () => {
	it("stays expandable and fetches the stripped payload on first expand", async () => {
		getDetails.mockResolvedValue({ entry_id: "tc-call_1", details: FULL_DETAILS });
		const { container } = render(<ToolRow entry={strippedRow()} sessionId="s1" />);
		expect(getDetails).not.toHaveBeenCalled();
		const header = container.querySelector("button")!;
		expect(container.textContent).toContain("pytest -q");
		expect(container.textContent).toContain("▸");

		fireEvent.click(header);
		await waitFor(() => expect(container.textContent).toContain("3 passed in 0.41s"));
		expect(getDetails).toHaveBeenCalledTimes(1);
		expect(getDetails).toHaveBeenCalledWith("s1", "tc-call_1");
	});

	it("shows a spinner, not an empty block, while the read is in flight", async () => {
		const pending = deferred<{ entry_id: string; details: typeof FULL_DETAILS }>();
		getDetails.mockReturnValue(pending.promise);
		const { container } = render(<ToolRow entry={strippedRow()} sessionId="s1" />);
		fireEvent.click(container.querySelector("button")!);
		expect(container.querySelector(".lo-spinner")).toBeTruthy();
		expect(container.textContent).not.toContain("3 passed");

		pending.resolve({ entry_id: "tc-call_1", details: FULL_DETAILS });
		await waitFor(() => expect(container.textContent).toContain("3 passed in 0.41s"));
		expect(container.querySelector(".lo-spinner")).toBeNull();
	});

	it("offers a retry after a failed read, and the retry loads the payload", async () => {
		getDetails.mockRejectedValueOnce(new Error("network"));
		const { container } = render(<ToolRow entry={strippedRow()} sessionId="s1" />);
		fireEvent.click(container.querySelector("button")!);
		await waitFor(() => expect(container.querySelectorAll("button").length).toBe(2));
		const retry = container.querySelectorAll("button")[1];
		expect(retry.textContent).not.toBe("");

		getDetails.mockResolvedValueOnce({ entry_id: "tc-call_1", details: FULL_DETAILS });
		fireEvent.click(retry);
		await waitFor(() => expect(container.textContent).toContain("3 passed in 0.41s"));
		expect(getDetails).toHaveBeenCalledTimes(2);
	});

	it("caches the payload so a collapse and re-expand asks once", async () => {
		getDetails.mockResolvedValue({ entry_id: "tc-call_1", details: FULL_DETAILS });
		const { container } = render(<ToolRow entry={strippedRow()} sessionId="s1" />);
		const header = container.querySelector("button")!;
		fireEvent.click(header);
		await waitFor(() => expect(container.textContent).toContain("3 passed in 0.41s"));
		fireEvent.click(header);
		expect(container.textContent).not.toContain("3 passed in 0.41s");
		fireEvent.click(header);
		expect(container.textContent).toContain("3 passed in 0.41s");
		expect(getDetails).toHaveBeenCalledTimes(1);
	});

	it("never fetches for a row the seed kept whole", async () => {
		const whole = toolRow({ details: { args: { command: "pytest -q" }, output: "3 passed in 0.41s" } });
		const { container } = render(<ToolRow entry={whole} sessionId="s1" />);
		fireEvent.click(container.querySelector("button")!);
		expect(container.textContent).toContain("3 passed in 0.41s");
		expect(getDetails).not.toHaveBeenCalled();
	});
});
