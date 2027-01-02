// @vitest-environment happy-dom
// The list's idle warm: the store's bounded prefetch (same seed URL as the real
// open, first projection frame kept, digest stored, stream closed) and the
// hook's row limit / intent / cancellation bookkeeping.
import { act, cleanup, renderHook } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { FetchStreamFixture as Stream, settleStream } from "./sse-test-fixture";
import { LIST_PREFETCH_IDLE_MS, LIST_PREFETCH_ROWS, useListPrefetch } from "./lib/session-prefetch";
import {
	canPrefetchProjection,
	clearCachedProjections,
	prefetchProjection,
	retainProjectionStream,
	retainSessionListStream,
	useProjection,
} from "./store";
import type { SessionSummary } from "./types";

const SEED_QUERY = "steer_journal_order=1&inline_ui=1&inline_ui_image_grid=1&tail=20&details=lazy";
let closeList: (() => void) | undefined;

beforeEach(() => {
	vi.useFakeTimers();
	Stream.install();
});

afterEach(async () => {
	cleanup();
	closeList?.();
	closeList = undefined;
	clearCachedProjections(true);
	await vi.advanceTimersByTimeAsync(10001);
	vi.useRealTimers();
	vi.restoreAllMocks();
	vi.unstubAllGlobals();
});

function snapshot(sessionId: string, version = 1, digest?: string) {
	return {
		session_id: sessionId, pid: 0, version, conversation_name: "Test chat",
		transcript: [], todos: [], subagents: [], usage: {}, effort_ladder: [],
		...(digest ? { digest } : {}),
	};
}

function seedUrl(sessionId: string, have = "") {
	return `/api/sessions/${sessionId}/events?${SEED_QUERY}&have=${have}`;
}

/** A connected list frame carrying `ids`, so `canPrefetchProjection` sees them. */
async function connectList(ids: string[]) {
	closeList = retainSessionListStream();
	await settleStream();
	await act(async () => {
		Stream.instances[0].emit("sessions", { sessions: ids.map(session_id => ({ session_id })) });
		await settleStream();
	});
	expect(Stream.instances).toHaveLength(1);
}

const streamsFor = (sessionId: string) =>
	Stream.instances.filter(instance => instance.url.startsWith(`/api/sessions/${sessionId}/events`));

describe("prefetchProjection", () => {
	it("fetches the real seed URL, keeps the first frame, stores the digest and closes", async () => {
		await connectList(["pf-a"]);
		const pending = prefetchProjection("pf-a");
		await settleStream();
		expect(streamsFor("pf-a")).toHaveLength(1);
		expect(streamsFor("pf-a")[0].url).toBe(seedUrl("pf-a"));
		const { result } = renderHook(() => useProjection("pf-a"));
		expect(result.current.projection).toBeNull();
		streamsFor("pf-a")[0].emit("projection", snapshot("pf-a", 1, "d1"));
		await settleStream();
		await expect(pending).resolves.toBe(true);
		expect(result.current.projection?.version).toBe(1);
		expect(result.current.connected).toBe(false);
		expect(streamsFor("pf-a")[0].closed).toBe(true);
		/* No receipt from a prefetch: the receipt path is the real open's. */
		expect(vi.mocked(fetch).mock.calls.some(([url]) => String(url).includes("/api/interactions/receipt"))).toBe(false);
		/* The warm is remembered and answers from cache: no second request. */
		expect(canPrefetchProjection("pf-a")).toBe(false);
		await expect(prefetchProjection("pf-a")).resolves.toBe(false);
		expect(streamsFor("pf-a")).toHaveLength(1);
	}, 10000);

	it("leaves the real open a tiny `unchanged` answer carrying the prefetched digest", async () => {
		await connectList(["pf-b"]);
		const pending = prefetchProjection("pf-b");
		await settleStream();
		streamsFor("pf-b")[0].emit("projection", snapshot("pf-b", 1, "d-b"));
		await settleStream();
		await expect(pending).resolves.toBe(true);
		const { result } = renderHook(() => useProjection("pf-b"));
		const release = retainProjectionStream("pf-b", { receipt: true });
		await settleStream();
		const opened = streamsFor("pf-b");
		expect(opened).toHaveLength(2);
		expect(opened[1].url).toBe(seedUrl("pf-b", "d-b"));
		await act(async () => {
			opened[1].emit("unchanged", { digest: "d-b", version: 2 });
			await settleStream();
		});
		expect(result.current.projection?.version).toBe(2);
		expect(result.current.connected).toBe(true);
		expect(vi.mocked(fetch).mock.calls.some(([url]) => String(url).includes("/api/interactions/receipt"))).toBe(false);
		release();
	}, 10000);

	it("never requests a session that already has a stream or is unknown", async () => {
		await connectList(["pf-c"]);
		const release = retainProjectionStream("pf-c");
		await settleStream();
		expect(canPrefetchProjection("pf-c")).toBe(false);
		await expect(prefetchProjection("pf-c")).resolves.toBe(false);
		expect(canPrefetchProjection("pf-unknown")).toBe(false);
		await expect(prefetchProjection("pf-unknown")).resolves.toBe(false);
		expect(streamsFor("pf-c")).toHaveLength(1);
		expect(streamsFor("pf-unknown")).toHaveLength(0);
		release();
	}, 10000);

	it("aborts on the caller's signal and forgets the attempt so it can run again", async () => {
		await connectList(["pf-d"]);
		const controller = new AbortController();
		const pending = prefetchProjection("pf-d", controller.signal);
		await settleStream();
		expect(streamsFor("pf-d")).toHaveLength(1);
		controller.abort();
		await expect(pending).resolves.toBe(false);
		expect(streamsFor("pf-d")[0].closed).toBe(true);
		const { result } = renderHook(() => useProjection("pf-d"));
		expect(result.current.projection).toBeNull();
		expect(canPrefetchProjection("pf-d")).toBe(true);
	}, 10000);

	it("aborts when a real open starts while the seed is in flight and keeps nothing", async () => {
		await connectList(["pf-e"]);
		const pending = prefetchProjection("pf-e");
		await settleStream();
		const prefetched = streamsFor("pf-e")[0];
		const release = retainProjectionStream("pf-e", { receipt: true });
		await settleStream();
		expect(prefetched.closed).toBe(true);
		await expect(pending).resolves.toBe(false);
		const { result } = renderHook(() => useProjection("pf-e"));
		expect(result.current.projection).toBeNull();
		release();
	}, 10000);
});

describe("useListPrefetch", () => {
	const row = (session_id: string) => ({ session_id }) as SessionSummary;

	it("warms at most the first N rows when idle, and hover adds only the reached row", async () => {
		await connectList(["l1", "l2", "l3", "l4", "l5"]);
		const { result } = renderHook(() => useListPrefetch([row("l1"), row("l2"), row("l3"), row("l4"), row("l5")]));
		await vi.advanceTimersByTimeAsync(LIST_PREFETCH_IDLE_MS - 1);
		expect(Stream.instances).toHaveLength(1);
		await vi.advanceTimersByTimeAsync(1);
		await settleStream();
		for (const id of ["l1", "l2", "l3"]) expect(streamsFor(id)).toHaveLength(1);
		for (const id of ["l4", "l5"]) expect(streamsFor(id)).toHaveLength(0);
		expect(LIST_PREFETCH_ROWS).toBe(3);
		act(() => result.current("l4"));
		await settleStream();
		expect(streamsFor("l4")).toHaveLength(1);
		/* Intent on an already-warmed row is a no-op. */
		act(() => result.current("l1"));
		await settleStream();
		expect(streamsFor("l1")).toHaveLength(1);
	}, 10000);

	it("aborts in-flight warms on hide and schedules nothing while hidden", async () => {
		await connectList(["h1", "h2"]);
		const hidden = vi.spyOn(document, "hidden", "get").mockReturnValue(false);
		const state = vi.spyOn(document, "visibilityState", "get").mockReturnValue("visible");
		const { unmount } = renderHook(() => useListPrefetch([row("h1"), row("h2")]));
		await vi.advanceTimersByTimeAsync(LIST_PREFETCH_IDLE_MS);
		await settleStream();
		expect(streamsFor("h1")).toHaveLength(1);
		hidden.mockReturnValue(true);
		state.mockReturnValue("hidden");
		act(() => document.dispatchEvent(new Event("visibilitychange")));
		expect(streamsFor("h1")[0].closed).toBe(true);
		hidden.mockReturnValue(false);
		state.mockReturnValue("visible");
		act(() => document.dispatchEvent(new Event("visibilitychange")));
		await vi.advanceTimersByTimeAsync(LIST_PREFETCH_IDLE_MS);
		await settleStream();
		/* Both aborted attempts may run once more on return; nothing beyond. */
		expect(streamsFor("h1")).toHaveLength(2);
		expect(streamsFor("h2")).toHaveLength(2);
		await vi.advanceTimersByTimeAsync(LIST_PREFETCH_IDLE_MS * 4);
		expect(streamsFor("h1")).toHaveLength(2);
		expect(streamsFor("h2")).toHaveLength(2);
		unmount();
	}, 10000);

	it("aborts in-flight warms on unmount (navigation)", async () => {
		await connectList(["u1"]);
		const { unmount } = renderHook(() => useListPrefetch([row("u1")]));
		await vi.advanceTimersByTimeAsync(LIST_PREFETCH_IDLE_MS);
		await settleStream();
		expect(streamsFor("u1")).toHaveLength(1);
		unmount();
		expect(streamsFor("u1")[0].closed).toBe(true);
	}, 10000);
});
