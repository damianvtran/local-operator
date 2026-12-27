// @vitest-environment happy-dom
// Real routes, composers, SSE store and HTTP client. Only the relay and mic are fixtures.
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { App } from "./app";
import { clearPrivateSessionStorage } from "./private-storage";
import { FetchStreamFixture as Stream, settleStream } from "./sse-test-fixture";
import { setDraft } from "./store";

const sid = "ab12cd34ef56";
const assetId = "la_0123456789abcdef";
const warm = "/api/sessions/warm";
const start = "/api/sessions/start";
const command = `/api/sessions/${sid}/command`;
const requests = (path: string) => vi.mocked(fetch).mock.calls.filter(([url]) => url === path).map(([, init]) => init!);
const tick = async (ms = 40) => act(async () => { await vi.advanceTimersByTimeAsync(ms); });
const edit = (field: HTMLElement, value: string) => fireEvent.input(field, { target: { value } });
let list: Stream;
let linked = false;
let reply: (signal: AbortSignal) => Promise<Response>;

beforeEach(() => {
	vi.useFakeTimers();
	Stream.instances = [];
	linked = false;
	reply = async () => Response.json({ ok: true });
	vi.stubGlobal("fetch", vi.fn(async (url: string, init?: RequestInit) => {
		if (url.split("?")[0]!.endsWith("/events")) return new Stream(url, init?.signal).response;
		if (url === warm) return reply(init!.signal!);
		if (url === `/api/library/assets/${assetId}`) return Response.json({
			id: assetId, name: "test notes", ref: { display_path: "notes.pdf" }, kind: "pdf", exists: true,
			occurrences: [], tags: [], chat: linked ? { session_id: sid, title: "linked" } : null,
		});
		if (url === start) return Response.json({ ok: true, session_id: sid, pid: 73 });
		if (url.includes("/history")) return Response.json({ entries: [], has_more: false });
		return Response.json({ ok: true, commands: [], models: [] });
	}));
});

afterEach(async () => {
	cleanup();
	await vi.advanceTimersByTimeAsync(10001);
	clearPrivateSessionStorage();
	vi.useRealTimers();
	vi.unstubAllGlobals();
	vi.restoreAllMocks();
	Reflect.deleteProperty(navigator, "mediaDevices");
});

function publish(prewarm: boolean | null = true, row = {}) {
	list.emit("sessions", {
		sessions: [{ session_id: sid, section: "previous", live_state: "", ...row }],
		capabilities: {
			session_start: { version: 1, durable_idempotency: true, ...(prewarm !== null && { prewarm }) },
			stt: { available: true, path: "provider_stt_radient", reason: "" },
		},
	});
}

async function mount(route: "cold" | "live" | "asset" = "cold", flag: boolean | null = true, row = {}) {
	history.replaceState(null, "", route === "asset" ? `#/library/a/${assetId}` : `#/s/${sid}`);
	render(<App />);
	await act(settleStream);
	list = Stream.instances.find(s => s.url.startsWith("/api/sessions/events"))!;
	await act(async () => {
		publish(flag, row);
		Stream.instances.find(s => s.url.startsWith(`/api/sessions/${sid}/events`))?.emit("projection", {
			session_id: sid, pid: route === "live" ? 73 : 0, version: 1, conversation_name: "Test chat",
			transcript: [], todos: [], subagents: [], usage: {}, effort_ladder: [],
		});
		await settleStream();
	});
	return screen.getByRole("textbox", { name: route === "asset" ? "ask about this asset" : "Message" });
}

it("coalesces continuous edits after paint, posts no content and never blocks Send", async () => {
	setDraft(sid, "restored");
	const field = await mount();
	edit(field, "   ");
	await tick();
	expect(requests(warm)).toHaveLength(0);
	reply = signal => new Promise((_, reject) => signal.addEventListener("abort", () => reject(signal.reason)));
	edit(field, "first");
	expect(requests(warm)).toHaveLength(0);
	let beforePaint = -1;
	requestAnimationFrame(() => { beforePaint = requests(warm).length; });
	for (let i = 1; i <= 10; i++) {
		await tick(5);
		edit(field, `private ${i}`);
	}
	expect(beforePaint).toBe(0);
	expect(requests(warm)).toEqual([expect.objectContaining({
		method: "POST", body: "{}", credentials: "same-origin", referrerPolicy: "origin",
		headers: { "content-type": "application/json" },
	})]);
	expect(requests(start)).toHaveLength(0);
	expect(requests(command)).toHaveLength(0);
	fireEvent.click(screen.getByRole("button", { name: "send" }));
	await tick();
	expect(requests(warm)[0]!.signal?.aborted).toBe(true);
	expect(JSON.parse(String(requests(command)[0]!.body))).toMatchObject({ op: "prompt", text: "private 10" });
});

it("starts warming at recording, not permission, cancellation or transcription", async () => {
	vi.stubGlobal("isSecureContext", true);
	vi.stubGlobal("MediaRecorder", class {
		static isTypeSupported() { return true; }
		state = "inactive";
		start() { this.state = "recording"; }
		stop() { this.state = "inactive"; }
	});
	let grant!: () => void;
	Object.defineProperty(navigator, "mediaDevices", { configurable: true, value: {
		getUserMedia: () => new Promise(resolve => {
			grant = () => resolve({ getTracks: () => [{ stop() {} }] });
		}),
	} });
	await mount();
	for (const discard of [true, false]) {
		fireEvent.click(screen.getByRole("button", { name: "start voice input" }));
		await tick();
		expect(requests(warm)).toHaveLength(0);
		await act(async () => { grant(); });
		const cancel = screen.getByRole("button", { name: "cancel recording" });
		expect(requests(warm)).toHaveLength(0);
		if (discard) fireEvent.click(cancel);
		await tick();
		expect(requests(warm)).toHaveLength(discard ? 0 : 1);
	}
	expect(requests(command)).toHaveLength(0);
});

it("warms on image paste while decoding and bounds a hung hint without retry", async () => {
	const field = await mount();
	vi.stubGlobal("createImageBitmap", () => new Promise(() => {}));
	reply = signal => new Promise((_, reject) => signal.addEventListener("abort", () => reject(signal.reason)));
	fireEvent.paste(field, { clipboardData: { files: [new File(["bytes"], "private.png", { type: "image/png" })] } });
	await tick(3100);
	expect(requests(warm)[0]!.signal?.aborted).toBe(true);
	edit(field, "follow-up");
	await tick();
	expect(requests(warm)).toHaveLength(1);
});

it("a pasted Library question warms a fresh chat without starting it; a refusal is silent", async () => {
	const field = await mount("asset");
	reply = async () => new Response(null, { status: 404 });
	fireEvent.input(field, { target: { value: "pasted" }, inputType: "insertFromPaste" });
	await tick();
	expect(requests(warm)).toHaveLength(1);
	expect(requests(start)).toHaveLength(0);
	edit(field, "pasted more");
	await tick();
	expect(requests(warm)).toHaveLength(1);
	fireEvent.click(screen.getByRole("button", { name: "ask" }));
	await tick();
	expect(requests(start)).toHaveLength(1);
	expect(requests(command)).toHaveLength(1);
});

it("warms a dormant linked asset without starting a replacement", async () => {
	linked = true;
	const field = await mount("asset");
	edit(field, "explain this");
	await tick();
	expect(requests(warm)).toHaveLength(1);
	expect(requests(start)).toHaveLength(0);
});

it.each(["old", "disabled", "live", "remote", "linked-live", "owner-arrived", "withdrawn", "navigated", "signed-out", "offline", "erased", "immediate-send"])("skips %s intent", async mode => {
	linked = mode === "linked-live";
	const field = await mount(linked ? "asset" : mode === "live" ? "live" : "cold",
		mode === "old" ? null : mode !== "disabled", linked ? { live_state: "idle" } : mode === "remote" ? { locality: "remote" } : {});
	edit(field, "hello");
	if (mode === "withdrawn") await act(async () => { publish(false); });
	if (mode === "owner-arrived") await act(async () => { publish(true, { live_state: "attached" }); });
	if (mode === "navigated") history.replaceState(null, "", "#/");
	if (mode === "signed-out") clearPrivateSessionStorage();
	if (mode === "offline") vi.spyOn(navigator, "onLine", "get").mockReturnValue(false);
	if (mode === "erased") edit(field, "");
	if (mode === "immediate-send") fireEvent.click(screen.getByRole("button", { name: "send" }));
	await tick();
	expect(requests(warm)).toHaveLength(0);
});
