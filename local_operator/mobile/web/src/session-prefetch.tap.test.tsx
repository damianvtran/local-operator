// @vitest-environment happy-dom
// Real App routes, list screen, SSE store and HTTP client (only the relay is a
// fixture). Proves the end-to-end payoff: after the list idles, tapping a
// warmed row paints its transcript rows WITHOUT waiting for the real open's
// seed frame, the real open sends the prefetched digest as `have=`, and the
// prefetch itself posts no receipt.
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { App } from "./app";
import { clearPrivateSessionStorage } from "./private-storage";
import { FetchStreamFixture as Stream, settleStream } from "./sse-test-fixture";
import { clearCachedProjections } from "./store";
import { LIST_PREFETCH_IDLE_MS } from "./lib/session-prefetch";

const ids = ["prefetch-a1", "prefetch-b2", "prefetch-c3", "prefetch-d4"];
const tick = async (ms: number) => act(async () => { await vi.advanceTimersByTimeAsync(ms); });

function summary(session_id: string, conversation_name: string) {
	return {
		session_id, section: "previous", conversation_name, cwd: "", model_label: "",
		streaming: false, needs_attention: false, unseen: false, pending_kind: "",
		subagents_running: 0, todos_open: 0, mtime: 100, live_state: "",
	};
}

function projection(session_id: string, text: string, digest: string) {
	return {
		session_id, pid: 0, version: 1, conversation_name: `Warmed ${session_id}`,
		transcript: [{ id: `m-${session_id}`, kind: "assistant", text, final: true, text_complete: true }],
		todos: [], subagents: [], usage: {}, effort_ladder: [], digest,
	};
}

const seedStreams = (id: string) =>
	Stream.instances.filter(instance => instance.url.startsWith(`/api/sessions/${id}/events`));

beforeEach(() => {
	vi.useFakeTimers();
	Stream.instances = [];
	history.replaceState(null, "", "#/");
	vi.stubGlobal("fetch", vi.fn(async (url: string, init?: RequestInit) => {
		if (url.split("?")[0]!.endsWith("/events")) return new Stream(url, init?.signal).response;
		return Response.json({ ok: true, commands: [], models: [], skills: [], entries: [], has_more: false });
	}));
});

afterEach(async () => {
	cleanup();
	clearCachedProjections(true);
	await vi.advanceTimersByTimeAsync(10001);
	clearPrivateSessionStorage();
	vi.useRealTimers();
	vi.unstubAllGlobals();
	vi.restoreAllMocks();
});

it("a warmed tap paints rows from cache while the real open's seed is still on the wire", async () => {
	render(<App />);
	await act(settleStream);
	const list = Stream.instances.find(instance => instance.url.startsWith("/api/sessions/events"))!;
	expect(list).toBeDefined();
	await act(async () => {
		list.emit("sessions", {
			sessions: ids.map((id, index) => summary(id, `Row ${index}`)),
			capabilities: { interaction_receipt: { available: true, version: 2, surfaces: ["relay-web"] } },
		});
		await settleStream();
	});
	/* Idle: at most the first three rows are warmed, each with the real seed URL. */
	await tick(LIST_PREFETCH_IDLE_MS);
	await act(settleStream);
	expect(seedStreams(ids[0])).toHaveLength(1);
	expect(seedStreams(ids[1])).toHaveLength(1);
	expect(seedStreams(ids[2])).toHaveLength(1);
	expect(seedStreams(ids[3])).toHaveLength(0);
	expect(seedStreams(ids[0])[0].url).toBe(
		`/api/sessions/${ids[0]}/events?steer_journal_order=1&inline_ui=1&inline_ui_image_grid=1&tail=20&details=lazy&have=`,
	);
	/* The relay answers the prefetch with the compact seed: one frame is kept. */
	await act(async () => {
		seedStreams(ids[0])[0].emit("projection", projection(ids[0], "cached row text", "digest-a1"));
		await settleStream();
	});
	expect(seedStreams(ids[0])[0].closed).toBe(true);
	const callsAfterWarm = vi.mocked(fetch).mock.calls.length;
	const receipts = () => vi.mocked(fetch).mock.calls.filter(([url]) => String(url).includes("/api/interactions/receipt"));
	expect(receipts()).toHaveLength(0);

	/* Tap the warmed row. The real open's seed is never answered here. */
	await act(async () => {
		fireEvent.click(screen.getByText("Row 0"));
		await settleStream();
	});
	expect(screen.getByText("Warmed prefetch-a1")).toBeTruthy();
	expect(screen.getByText("cached row text")).toBeTruthy();
	expect(screen.queryByText(/Waiting for|Connecting/)).toBeNull();
	/* Exactly one new seed request for the tap: the real open, carrying the
	   digest the prefetch stored, so an unchanged session answers a tiny
	   `unchanged`. The only other tap request is the seen POST, never a receipt. */
	const tapUrls = vi.mocked(fetch).mock.calls.slice(callsAfterWarm).map(([url]) => String(url));
	expect(tapUrls.filter(url => url.includes("/events?"))).toEqual([
		`/api/sessions/${ids[0]}/events?steer_journal_order=1&inline_ui=1&inline_ui_image_grid=1&tail=20&details=lazy&have=digest-a1`,
	]);
	expect(tapUrls.filter(url => url.includes("/interactions/receipt"))).toEqual([]);
	/* The unwarmed prefetches in flight were aborted by navigation. */
	expect(seedStreams(ids[1])[0].closed).toBe(true);
	expect(seedStreams(ids[2])[0].closed).toBe(true);
	const opened = seedStreams(ids[0]);
	expect(opened).toHaveLength(2);
	expect(opened[1].closed).toBe(false);
	/* And no receipt was posted by the prefetch — the receipt window is the
	   real open's (its `parsedMs` stamps when its own frame lands). */
	expect(receipts().length).toBe(0);
	await act(settleStream);
});
