// @vitest-environment happy-dom
import { afterEach, describe, expect, it, vi } from "vitest";
import {
	afterPaint,
	clearSessionOpenClick,
	newStreamId,
	noteSessionOpenClick,
	postOpenReceipt,
	receiptEnabled,
	takeSessionOpenClick,
} from "./open-receipt";

const STREAM = "0123456789abcdef0123456789abcdef";
const SESSION = "abcdef123456";
const STAMPS = {
	streamId: STREAM,
	sessionId: SESSION,
	clickMs: 1_700_000_000_000,
	routedMs: 1_700_000_000_012,
	parsedMs: 1_700_000_000_080,
	paintedMs: 1_700_000_000_090,
};

afterEach(() => {
	clearSessionOpenClick();
	vi.restoreAllMocks();
	vi.unstubAllGlobals();
	vi.useRealTimers();
});

describe("relay-web open receipt stamping", () => {
	it("mints 32 lowercase hex stream ids, fresh per call", () => {
		const first = newStreamId();
		const second = newStreamId();
		expect(first).toMatch(/^[0-9a-f]{32}$/);
		expect(second).toMatch(/^[0-9a-f]{32}$/);
		expect(first).not.toBe(second);
	});

	it("consumes a fresh gesture click once and drops stale or cleared stamps", () => {
		noteSessionOpenClick(1000);
		expect(takeSessionOpenClick(1012)).toBe(1000);
		expect(takeSessionOpenClick(1013)).toBeNull(); // consumed exactly once
		noteSessionOpenClick(2000);
		expect(takeSessionOpenClick(2000 + 5001)).toBeNull(); // stale gesture expires
		noteSessionOpenClick(3000);
		clearSessionOpenClick();
		expect(takeSessionOpenClick(3001)).toBeNull();
		expect(takeSessionOpenClick(4000)).toBeNull(); // no gesture at all
	});

	it("gates the post on the daemon capability flag", () => {
		expect(receiptEnabled(null)).toBe(false);
		expect(receiptEnabled(undefined)).toBe(false);
		expect(receiptEnabled({})).toBe(false);
		expect(receiptEnabled({ interaction_receipt: {} })).toBe(false);
		expect(receiptEnabled({ interaction_receipt: { available: false } })).toBe(false);
		expect(receiptEnabled({ interaction_receipt: { available: true } })).toBe(true);
		expect(receiptEnabled({ interaction_receipt: { available: true, version: 1 } })).toBe(true);
	});

	it("runs afterPaint only after the painted frame, with a macrotask fallback", () => {
		const frames: FrameRequestCallback[] = [];
		vi.stubGlobal("requestAnimationFrame", (cb: FrameRequestCallback) => {
			frames.push(cb);
			return frames.length;
		});
		const painted = vi.fn();
		afterPaint(painted);
		expect(frames).toHaveLength(1); // first frame: before paint
		frames.shift()!(0);
		expect(painted).not.toHaveBeenCalled();
		expect(frames).toHaveLength(1); // second frame: after paint
		frames.shift()!(0);
		expect(painted).toHaveBeenCalledTimes(1);

		vi.useFakeTimers();
		vi.stubGlobal("requestAnimationFrame", undefined);
		const fallback = vi.fn();
		afterPaint(fallback);
		expect(fallback).not.toHaveBeenCalled();
		vi.advanceTimersByTime(0);
		expect(fallback).toHaveBeenCalledTimes(1);
	});

	it("posts one metadata-only body, fire-and-forget, never retrying failures", async () => {
		const fetchMock = vi.fn(async () => new Response("{}", { status: 200 }));
		vi.stubGlobal("fetch", fetchMock);
		postOpenReceipt(STAMPS);
		expect(fetchMock).toHaveBeenCalledTimes(1);
		const [url, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
		expect(url).toBe("/api/interactions/receipt");
		expect(init.method).toBe("POST");
		expect(init.credentials).toBe("same-origin");
		expect(init.keepalive).toBe(true);
		const body = JSON.parse(String(init.body)) as Record<string, unknown>;
		expect(body).toEqual({
			stream_id: STREAM,
			session_id: SESSION,
			click_ms: STAMPS.clickMs,
			routed_ms: STAMPS.routedMs,
			parsed_ms: STAMPS.parsedMs,
			painted_ms: STAMPS.paintedMs,
		});
		// surface is fixed by the daemon route, never sent (extra="forbid").
		expect("surface" in body).toBe(false);

		const failing = vi.fn(async () => {
			throw new Error("offline");
		});
		vi.stubGlobal("fetch", failing);
		expect(() => postOpenReceipt(STAMPS)).not.toThrow();
		await Promise.resolve();
		expect(failing).toHaveBeenCalledTimes(1); // no retry

		const throwing = vi.fn(() => {
			throw new Error("sync");
		});
		vi.stubGlobal("fetch", throwing);
		expect(() => postOpenReceipt(STAMPS)).not.toThrow();
	});
});
