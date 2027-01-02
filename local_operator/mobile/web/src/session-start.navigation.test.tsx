// @vitest-environment happy-dom
// Exercise the rendered form, real HTTP wrapper, router and SSE store together.
// A PID is a process generation, never the identity consumed by session routes.
//
// THE ONE-TAP START IS THE POINT OF THE FIRST CASE. Starting a session used to
// be a route (`#/new`) that asked for a working directory first; the operator's
// ask is that it costs one tap on the list, lands in the conversation, and puts
// the cursor in the composer — with the directory resolved by the daemon rather
// than asked of the user. The three assertions that make that real are all here:
// the POST carries NO `cwd`, the hash lands on the session, and the composer's
// textarea is the active element (the last one matters because it is the whole
// reason `lib/pending-focus.ts` exists — the composer mounts a route later than
// the tap).
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { App } from "./app";

import { FetchStreamFixture as Stream } from "./sse-test-fixture";

const sessionId = "abcd1234ef56";
const pid = 4242;

let startBodies: string[] = [];

beforeEach(() => {
	Stream.instances = [];
	startBodies = [];

	vi.stubGlobal("fetch", vi.fn(async (input: string, init?: RequestInit) => {
		if (input.split("?")[0]!.endsWith("/events")) return new Stream(input, init?.signal).response;
		let body: unknown;
		if (input === "/api/directories") body = { home: "/tmp/fixture", recent: [], default: "/tmp/fixture" };
		else if (input === "/api/models") body = { models: [] };
		else if (input.startsWith("/api/sessions/search?")) body = {
			sessions: [{ id: sessionId, name: "Saved conversation", mtime: 1 }], query: "",
		};
		else if (input === "/api/sessions/start") {
			// Recorded, not asserted-on-later: the body is the contract under test
			// (no `cwd` may be sent), and it is gone once the request object is.
			startBodies.push(String(init?.body ?? ""));
			body = { ok: true, pid, session_id: sessionId };
		} else if (input === "/api/sessions/resume") {
			body = { ok: true, pid, session_id: sessionId };
		} else if (input.endsWith("/seen")) body = { ok: true };
		else if (input.includes("/history")) body = { entries: [], has_more: false };
		else throw new Error(`Unexpected request: ${input}`);
		return new Response(JSON.stringify(body), { status: 200 });
	}));
});

afterEach(async () => {
	vi.useFakeTimers(); cleanup();
	await vi.advanceTimersByTimeAsync(10001);
	vi.useRealTimers(); vi.unstubAllGlobals();
});

/** Publish the projection a mounted session stream is waiting for. */
async function publishProjection(conversationName = "Ready conversation") {
	const stream = await waitFor(() => {
		const source = Stream.instances.find((candidate) =>
			candidate.url === `/api/sessions/${sessionId}/events?steer_journal_order=1&inline_ui=1&inline_ui_image_grid=1&tail=20&details=lazy&have=`);
		expect(source).toBeTruthy();
		return source!;
	});
	expect(Stream.instances.some((source) =>
		source.url.includes(`/${pid}/`))).toBe(false);
	await act(async () => {
		stream.emit("projection", {
			session_id: sessionId, pid, version: 1, conversation_name: conversationName,
			transcript: [], todos: [], subagents: [], usage: {}, effort_ladder: [],
		});
	});
	await screen.findByText(conversationName);
}

describe("session creation routes", () => {
	it("one tap on the list starts a session with no cwd and focuses the composer", async () => {
		history.replaceState(null, "", "#/");
		render(<App />);
		const button = await screen.findByRole("button", { name: "New session" });
		fireEvent.click(button);
		await waitFor(() => expect(location.hash).toBe(`#/s/${sessionId}`));
		// NO cwd: the daemon owns the default (GET /api/directories publishes the
		// same answer as `default`), which is what makes the tap a single step.
		expect(startBodies).toEqual(["{}"]);
		await publishProjection();
		// The focus intent crossed the route boundary: the composer mounted after
		// the projection, and the textarea is where the next keystroke lands.
		expect(document.activeElement).toBe(screen.getByPlaceholderText("Ask anything…"));
	});

	it("negotiates early Start and never takes focus back from another route", async () => {
		history.replaceState(null, "", "#/");
		render(<App />);
		const button = await screen.findByRole("button", { name: "New session" });
		const list = Stream.instances.find(source => source.url.startsWith("/api/sessions/events"))!;
		await act(async () => list.emit("sessions", { sessions: [], capabilities: {
			session_start: { version: 1, durable_idempotency: true, accept_starting: true },
		} }));
		let finish!: (response: Response) => void;
		vi.mocked(fetch).mockImplementationOnce(async (_, init) => {
			startBodies.push(String(init?.body));
			return new Promise<Response>(resolve => { finish = resolve; });
		});
		fireEvent.click(button);
		expect(JSON.parse(startBodies[0]!)).toEqual({ create_request_id: expect.any(String), accept_starting: true });
		history.replaceState(null, "", "#/s/other");
		await act(async () => finish(Response.json({ ok: true, starting: true, session_id: sessionId })));
		expect(location.hash).toBe("#/s/other");
	});

	it("keeps the same creation key when the user retries an expired request", async () => {
		history.replaceState(null, "", "#/");
		render(<App />);
		const button = await screen.findByRole("button", { name: "New session" });
		const list = Stream.instances.find(source => source.url.startsWith("/api/sessions/events"))!;
		await act(async () => list.emit("sessions", { sessions: [], capabilities: {
			session_start: { version: 1, durable_idempotency: true, accept_starting: true },
		} }));
		vi.mocked(fetch).mockImplementationOnce(async (_, init) => {
			startBodies.push(String(init?.body));
			throw new DOMException("timeout", "AbortError");
		});
		fireEvent.click(button);
		await screen.findByText(/Check the connection and try again/);
		fireEvent.click(button);
		await waitFor(() => expect(location.hash).toBe(`#/s/${sessionId}`));
		expect(startBodies).toHaveLength(2);
		expect(startBodies[1]).toBe(startBodies[0]);
	});

	it("retains a typed hold after ack loss and opens its authoritative SID only on explicit recovery", async () => {
		history.replaceState(null, "", "#/");
		render(<App />);
		const button = await screen.findByRole("button", { name: "New session" });
		const list = Stream.instances.find(source => source.url.startsWith("/api/sessions/events"))!;
		await act(async () => list.emit("sessions", { sessions: [], capabilities: {
			session_start: { version: 1, durable_idempotency: true, accept_starting: true },
		} }));
		vi.mocked(fetch).mockImplementationOnce(async (_, init) => {
			startBodies.push(String(init?.body));
			throw new TypeError("lost ack");
		}).mockImplementationOnce(async (_, init) => {
			startBodies.push(String(init?.body));
			return Response.json({ code: "create_indeterminate", session_id: sessionId }, { status: 409 });
		});
		fireEvent.click(button);
		await waitFor(() => expect(startBodies).toHaveLength(2));
		expect(location.hash).toBe("#/");
		expect(screen.queryByRole("button", { name: "New session" })).toBeNull();
		fireEvent.click(screen.getByRole("button", { name: `Open session ${sessionId}` }));
		await waitFor(() => expect(location.hash).toBe(`#/s/${sessionId}`));
		expect(startBodies).toEqual([startBodies[0], startBodies[0]]);
	});

	it("resuming a past session opens the durable session stream and paints its welcome", async () => {
		history.replaceState(null, "", "#/past");
		render(<App />);
		const button = await screen.findByRole("button", { name: /resume/i });
		await waitFor(() => expect((button as HTMLButtonElement).disabled).toBe(false));
		fireEvent.click(button);
		await waitFor(() => expect(location.hash).toBe(`#/s/${sessionId}`));
		await publishProjection();
		// An ordinary navigation does NOT steal focus — the intent is a one-shot
		// and this route never carried one.
		expect(document.activeElement).not.toBe(screen.getByPlaceholderText("Ask anything…"));
	});

	it("a deep link to an existing session does not autofocus the composer", async () => {
		history.replaceState(null, "", `#/s/${sessionId}`);
		render(<App />);
		await publishProjection("Existing conversation");
		expect(document.activeElement).not.toBe(screen.getByPlaceholderText("Ask anything…"));
	});
});

describe("the retired new-session route", () => {
	it("resolves #/new to the session list and canonicalises the hash", async () => {
		history.replaceState(null, "", "#/new");
		render(<App />);
		// The list's own control, not a directory picker: the hash is kept
		// working for bookmarks and stale links, and it lands somewhere sensible.
		expect(await screen.findByRole("button", { name: "New session" })).toBeTruthy();
		expect(screen.queryByPlaceholderText("or type another path…")).toBeNull();
		// AND THE ADDRESS BAR AGREES (UX round 1, U5). Rendering the list under a
		// hash that names a screen we no longer have leaves a bookmark — and a
		// history entry — misreporting where the reader is, so the route effect
		// replaces it with the list's own spelling instead of tolerating it.
		await waitFor(() => expect(location.hash).toBe("#/"));
	});
});
