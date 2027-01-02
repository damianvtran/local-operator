// @vitest-environment happy-dom
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { clearSessionOpenClick, noteSessionOpenClick, takeSessionOpenClick } from "./open-receipt";
import { navigate } from "./router";
import { prefetchProjection, retainProjectionStream, retainSessionListStream } from "./store";
import { FetchStreamFixture as Stream, settleStream } from "./sse-test-fixture";

const SESSION = "abcdef123456";
const T0 = 1_700_000_000_000;

let releases: Array<() => void> = [];
let frames: FrameRequestCallback[] = [];

/** Run every animation-frame callback queued so far (one frame wave). */
function nextFrame(time: number) {
	const wave = frames.splice(0);
	for (const callback of wave) callback(time);
}

async function listWithCapabilities(capabilities: unknown) {
	const release = retainSessionListStream();
	releases.push(release);
	const payload: Record<string, unknown> = { sessions: [] };
	if (capabilities !== undefined) payload.capabilities = capabilities;
	Stream.instances.at(-1)!.emit("sessions", payload);
	await settleStream();
}

function emitSnapshot(stream: Stream, sessionId: string, version = 1) {
	stream.emit("projection", {
		session_id: sessionId, version, pid: 42,
		transcript: [{ id: "m1", kind: "assistant", text: "hello", final: true, text_complete: true }],
		subagents: [], todos: [],
	});
}

function receiptCalls() {
	return Stream.fetch.mock.calls.filter(([url]) => url === "/api/interactions/receipt");
}

beforeEach(() => {
	vi.useFakeTimers();
	vi.setSystemTime(T0);
	Stream.install();
	frames = [];
	vi.stubGlobal("requestAnimationFrame", (callback: FrameRequestCallback) => {
		frames.push(callback);
		return frames.length;
	});
});

afterEach(async () => {
	clearSessionOpenClick();
	for (const release of releases.splice(0)) release();
	await vi.advanceTimersByTimeAsync(10001);
	vi.useRealTimers();
	vi.unstubAllGlobals();
	vi.restoreAllMocks();
});

describe("relay-web open receipts from the store", () => {
	it("posts one receipt per open: gesture click -> routed -> parsed -> painted after the frame", async () => {
		await listWithCapabilities({ interaction_receipt: { available: true, version: 1 } });
		vi.setSystemTime(T0); // the session-list tap
		noteSessionOpenClick();
		vi.setSystemTime(T0 + 20);
		const release = retainProjectionStream(SESSION, { receipt: true });
		releases.push(release);
		const projection = Stream.instances.at(-1)!;
		vi.setSystemTime(T0 + 95);
		emitSnapshot(projection, SESSION);
		await settleStream();
		expect(receiptCalls()).toHaveLength(0); // never before the frame paints
		// First frame wave: the store's own emit flush and our before-paint rAF.
		nextFrame(T0 + 100);
		expect(receiptCalls()).toHaveLength(0);
		vi.setSystemTime(T0 + 101);
		nextFrame(T0 + 101); // the after-paint frame
		expect(receiptCalls()).toHaveLength(1);
		const [, init] = receiptCalls()[0] as unknown as [string, RequestInit];
		expect(init.method).toBe("POST");
		expect(JSON.parse(String(init.body))).toEqual({
			stream_id: expect.stringMatching(/^[0-9a-f]{32}$/),
			session_id: SESSION,
			click_ms: T0,
			routed_ms: T0 + 20,
			parsed_ms: T0 + 95,
			painted_ms: T0 + 101,
		});
		// Later snapshots on the SAME open (or its reconnects) never re-post.
		emitSnapshot(projection, SESSION, 2);
		await settleStream();
		while (frames.length) nextFrame(T0 + 200);
		expect(receiptCalls()).toHaveLength(1);
	});

	it("uses the routed time as click when the open did not come from an in-app click", async () => {
		await listWithCapabilities({ interaction_receipt: { available: true, version: 1 } });
		vi.setSystemTime(T0 + 400);
		const release = retainProjectionStream(SESSION, { receipt: true });
		releases.push(release);
		const projection = Stream.instances.at(-1)!;
		vi.setSystemTime(T0 + 450);
		emitSnapshot(projection, SESSION);
		await settleStream();
		while (frames.length) nextFrame(T0 + 470);
		const calls = receiptCalls();
		expect(calls).toHaveLength(1);
		const body = JSON.parse(String((calls[0] as unknown as [string, RequestInit])[1].body));
		expect(body.click_ms).toBe(T0 + 400);
		expect(body.routed_ms).toBe(T0 + 400);
		expect(body.parsed_ms).toBe(T0 + 450);
		expect(body.painted_ms).toBeGreaterThanOrEqual(T0 + 450);
	});

	it.each([
		["no capability key (older relay)", {}],
		["explicitly unavailable", { interaction_receipt: { available: false } }],
		["capabilities omitted entirely", undefined],
	])("skips the post when %s", async (_label, capabilities) => {
		await listWithCapabilities(capabilities);
		const sessionId = `abcdef12345${releases.length}`;
		noteSessionOpenClick();
		const release = retainProjectionStream(sessionId, { receipt: true });
		releases.push(release);
		const projection = Stream.instances.at(-1)!;
		emitSnapshot(projection, sessionId);
		await settleStream();
		while (frames.length) nextFrame(T0 + 10);
		expect(receiptCalls()).toHaveLength(0);
	});

	it("stamps the receipt when the real open is confirmed `unchanged` from a prefetched copy", async () => {
		const warmed = "abcdef999999";
		await listWithCapabilities({ interaction_receipt: { available: true, version: 1 } });
		Stream.instances.at(-1)!.emit("sessions", {
			sessions: [{ session_id: warmed }],
			capabilities: { interaction_receipt: { available: true, version: 1 } },
		});
		await settleStream();
		const pending = prefetchProjection(warmed);
		await settleStream();
		Stream.instances.at(-1)!.emit("projection", {
			session_id: warmed, pid: 0, version: 1, transcript: [], todos: [], subagents: [], usage: {}, digest: "digest-w",
		});
		await settleStream();
		expect(await pending).toBe(true);
		vi.setSystemTime(T0);
		noteSessionOpenClick();
		vi.setSystemTime(T0 + 30);
		const release = retainProjectionStream(warmed, { receipt: true });
		releases.push(release);
		const stream = Stream.instances.at(-1)!;
		vi.setSystemTime(T0 + 60);
		stream.emit("unchanged", { digest: "digest-w", version: 2 });
		await settleStream();
		expect(receiptCalls()).toHaveLength(0); // never before the frame paints
		while (frames.length) nextFrame(T0 + 70);
		expect(receiptCalls()).toHaveLength(1);
		const [, init] = receiptCalls()[0] as unknown as [string, RequestInit];
		expect(JSON.parse(String(init.body))).toMatchObject({
			session_id: warmed, click_ms: T0, routed_ms: T0 + 30, parsed_ms: T0 + 60,
		});
		// A reconnect confirmation on the same open never re-posts.
		stream.emit("unchanged", { digest: "digest-w", version: 3 });
		await settleStream();
		while (frames.length) nextFrame(T0 + 80);
		expect(receiptCalls()).toHaveLength(1);
	}, 10000);

	it("posts nothing for a cross-conversation retain (asks sheet / bare ask card) and keeps a pending click", async () => {
		await listWithCapabilities({ interaction_receipt: { available: true, version: 1 } });
		vi.setSystemTime(T0);
		noteSessionOpenClick(); // an unrelated navigation's gesture is still pending
		vi.setSystemTime(T0 + 10);
		// The asks sheet / bare AskCard retain another conversation's stream with
		// the default (no receipt opt-in): not a conversation open.
		const release = retainProjectionStream("other1234567");
		releases.push(release);
		const projection = Stream.instances.at(-1)!;
		vi.setSystemTime(T0 + 40);
		emitSnapshot(projection, "other1234567");
		await settleStream();
		while (frames.length) nextFrame(T0 + 60);
		expect(receiptCalls()).toHaveLength(0);
		// ...and it never consumed the pending gesture stamp: the real open gets it.
		expect(takeSessionOpenClick(T0 + 70)).toBe(T0);
	});

	it("stamps the user gesture when the router navigates to a session and clears it elsewhere", () => {
		vi.setSystemTime(T0 + 500);
		navigate(`/s/${SESSION}`);
		expect(takeSessionOpenClick(T0 + 505)).toBe(T0 + 500);
		noteSessionOpenClick(T0 + 600);
		navigate("/");
		expect(takeSessionOpenClick(T0 + 601)).toBeNull();
	});
});
