// @vitest-environment happy-dom
import { act, cleanup, render } from "@testing-library/react";
import { useEffect } from "react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { FetchStreamFixture as Stream, settleStream } from "./sse-test-fixture";
import { retainProjectionStream, useProjection } from "./store";

/* The streamed-text lane end to end through the store (`lib/stream-text.ts`,
   `store.ts`): pieces extend the streaming row between snapshots, a snapshot
   supersedes them, and the stream asks for the lane with `stream_text=1`. */

const SID = "stream-text-fixture";
const entry = (text: string, final = false) => ({
	id: "answer", kind: "assistant", text, final, text_complete: final,
});

function Probe() {
	const { projection } = useProjection(SID);
	useEffect(() => retainProjectionStream(SID), []);
	return <div data-testid="row">{projection?.transcript.find((row) => row.id === "answer")?.text ?? "∅"}</div>;
}
const shown = () => document.querySelector("[data-testid=row]")?.textContent;

async function snapshot(source: Stream, version: number, text: string, final = false) {
	await act(async () => {
		source.emit("projection", { session_id: SID, pid: 42, version, streaming: !final, transcript: [entry(text, final)], subagents: [], todos: [] });
		await settleStream();
	});
}
async function pieceFrame(source: Stream, offset: number, text: string, extra: object = {}) {
	await act(async () => {
		source.emit("stream_text", { id: "answer", offset, text, ...extra });
		await settleStream();
	});
}

beforeEach(() => { vi.useFakeTimers(); Stream.install(); });
afterEach(async () => {
	cleanup();
	await vi.advanceTimersByTimeAsync(10001);
	vi.useRealTimers(); vi.unstubAllGlobals(); vi.restoreAllMocks();
});

it("asks the relay for the streamed-text lane", async () => {
	render(<Probe />);
	await settleStream();
	expect(Stream.instances[0].url).toContain("stream_text=1");
});

it("shows a piece before the next snapshot, never goes backwards on a lagging snapshot, and ends on the final one", async () => {
	render(<Probe />);
	await settleStream();
	const source = Stream.instances[0];
	await snapshot(source, 1, "Hello");
	expect(shown()).toBe("Hello");
	// Pieces land between snapshots: the row grows with no snapshot at all.
	await pieceFrame(source, 5, " wor");
	expect(shown()).toBe("Hello wor");
	await pieceFrame(source, 9, "ld and");
	expect(shown()).toBe("Hello world and");
	// A duplicate and an overlapping piece change nothing / only extend.
	await pieceFrame(source, 5, " wor");
	await pieceFrame(source, 9, "ld and more");
	expect(shown()).toBe("Hello world and more");
	// The snapshot that was built before those pieces arrives late: no step back.
	await snapshot(source, 2, "Hello world");
	expect(shown()).toBe("Hello world and more");
	// A newer snapshot catches up; text is the snapshot's.
	await snapshot(source, 3, "Hello world and more words");
	expect(shown()).toBe("Hello world and more words");
	// The final snapshot IS the row, byte for byte, whatever the pieces said.
	await pieceFrame(source, 26, " extra");
	await snapshot(source, 4, "Hello world and more words.", true);
	expect(shown()).toBe("Hello world and more words.");
	await pieceFrame(source, 27, " late piece after final");
	expect(shown()).toBe("Hello world and more words.");
});

it("keeps a piece that ran ahead of its snapshot (a viewer that joined mid-row)", async () => {
	render(<Probe />);
	await settleStream();
	const source = Stream.instances[0];
	await snapshot(source, 1, "Hello");
	await pieceFrame(source, 11, "ahead");
	expect(shown()).toBe("Hello"); // a gap: nothing wrong is shown
	await snapshot(source, 2, "Hello world");
	expect(shown()).toBe("Hello worldahead");
});

it("forgets pieces when the stream reconnects: the new leg's first snapshot is authoritative", async () => {
	render(<Probe />);
	await settleStream();
	await snapshot(Stream.instances[0], 1, "Hello");
	await pieceFrame(Stream.instances[0], 5, " old leg text");
	expect(shown()).toBe("Hello old leg text");
	await act(async () => { Stream.instances[0].end(); await vi.advanceTimersByTimeAsync(10_000); });
	const next = Stream.instances.at(-1)!;
	expect(next).not.toBe(Stream.instances[0]);
	await snapshot(next, 1, "Hello again");
	expect(shown()).toBe("Hello again");
});
