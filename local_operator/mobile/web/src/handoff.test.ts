// @vitest-environment happy-dom
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { sendCommand, startSession } from "./api";
import { clearPendingContinuation, getPendingContinuation, submitContinuation } from "./continuation-command";
import { clearPrivateSessionStorage } from "./private-storage";

const capability = { version: 1, durable_idempotency: true, receipt_capacity: 100, accept_starting: true };
const post = vi.fn<typeof fetch>();
const bodies = () => post.mock.calls.map(([, init]) => String(init?.body));
const queued = () => Response.json({ ok: true, detail: "queued" });

beforeEach(() => {
	vi.useFakeTimers();
	vi.stubGlobal("fetch", post.mockReset());
});
afterEach(() => {
	clearPrivateSessionStorage();
	vi.useRealTimers();
	vi.unstubAllGlobals();
});

it("replays the creation key after ack loss and accepts a durable SID without a PID", async () => {
	post.mockRejectedValueOnce(new TypeError("offline"))
		.mockResolvedValueOnce(Response.json({ ok: true, session_id: "abc", starting: true }));
	const start = startSession({ temporary: true }, capability);
	await vi.advanceTimersByTimeAsync(500);
	expect(await start).toEqual({ ok: true, session_id: "abc", starting: true });
	expect(bodies()).toEqual([bodies()[0], bodies()[0]]);
	expect(JSON.parse(bodies()[0]!)).toEqual({ temporary: true, create_request_id: expect.any(String), accept_starting: true });
});

it("never repeats unkeyed starts or control writes", async () => {
	post.mockRejectedValue(new TypeError("offline"));
	await expect(startSession()).rejects.toThrow("offline");
	await expect(sendCommand("abc", { op: "abort" })).rejects.toThrow("offline");
	expect(bodies()).toEqual(["{}", '{"op":"abort"}']);
});

it("sends identical media, provenance and delivery to the original session after navigation", async () => {
	post.mockResolvedValueOnce(new Response("", { status: 502 })).mockResolvedValueOnce(queued());
	const images = [{ mime_type: "image/png", data_b64: "AAAA" }];
	const sent = submitContinuation("original", "prompt", "$skill", images,
		{ input_mode: "mixed", input_path: "dictation", delivery: "both" }, undefined, true);
	images[0]!.data_b64 = "BBBB";
	history.replaceState(null, "", "#/s/other");
	await vi.advanceTimersByTimeAsync(500);
	const receipt = await sent;
	expect(receipt.detail).toBe("queued");
	expect(post.mock.calls.map(([url]) => url)).toEqual(Array(2).fill("/api/sessions/original/command"));
	expect(bodies()[1]).toBe(bodies()[0]);
	expect(JSON.parse(bodies()[1]!)).toMatchObject({ command_id: receipt.envelope.command_id,
		images: [{ data_b64: "AAAA" }], delivery: "both", expand_skills: true, input_mode: "mixed", input_path: "dictation" });
	expect(getPendingContinuation("original")).toBeNull();
});

it.each(["logout", "login sweep", "discard"])("stops replay after %s", async action => {
	post.mockRejectedValue(new TypeError("offline"));
	const failed = expect(submitContinuation("abc", "steer", "old")).rejects.toThrow("offline");
	await vi.advanceTimersByTimeAsync(100);
	if (action === "logout") clearPrivateSessionStorage();
	else if (action === "login sweep") localStorage.clear();
	else clearPendingContinuation("abc");
	await vi.advanceTimersByTimeAsync(60_000);
	await failed;
	expect(post).toHaveBeenCalledOnce();
});

it("allows the first memory-only send but never automatically replays without a scope marker", async () => {
	const write = vi.spyOn(localStorage, "setItem").mockImplementation(() => { throw new DOMException("full", "QuotaExceededError"); });
	post.mockRejectedValueOnce(new TypeError("offline")).mockResolvedValueOnce(queued());
	try {
		const result = submitContinuation("abc", "prompt", "private").catch(error => error);
		await vi.advanceTimersByTimeAsync(100);
		localStorage.clear(); // login page in another tab, no marker to remove
		await vi.advanceTimersByTimeAsync(180_000);
		expect(post).toHaveBeenCalledOnce();
		expect(await result).toBeInstanceOf(TypeError);
		expect(getPendingContinuation("abc")?.text).toBe("private");
	} finally { write.mockRestore(); }
});

it("a disconnected replay cannot disprove earlier admission", async () => {
	post.mockResolvedValueOnce(new Response("", { status: 504 }))
		.mockResolvedValueOnce(new Response("", { status: 409 }))
		.mockResolvedValueOnce(queued());
	const result = submitContinuation("abc", "prompt", "original").catch(error => error);
	await vi.advanceTimersByTimeAsync(500);
	expect(await result).toBeInstanceOf(Error);
	expect(getPendingContinuation("abc")?.text).toBe("original");
	await submitContinuation("abc", "prompt", "new");
	expect(bodies()).toEqual(Array(3).fill(bodies()[0]));
});

it("never clears a replacement's envelope on a stale ack", async () => {
	let finish!: (response: Response) => void;
	post.mockImplementationOnce(() => new Promise(resolve => { finish = resolve; }));
	const old = submitContinuation("abc", "prompt", "old");
	clearPendingContinuation("abc");
	post.mockRejectedValueOnce(new Error("uncertain"));
	await expect(submitContinuation("abc", "prompt", "new")).rejects.toThrow("uncertain");
	finish(queued());
	await old;
	expect(getPendingContinuation("abc")?.text).toBe("new");
});

it("aborts a hanging upload at 60s, then retries with a fresh signal and identical bytes", async () => {
	post.mockImplementationOnce((_, init) => new Promise((_, reject) => {
		init!.signal!.addEventListener("abort", () => reject(init!.signal!.reason));
	})).mockResolvedValueOnce(queued());
	const sent = submitContinuation("abc", "prompt", "original");
	await vi.advanceTimersByTimeAsync(60_000);
	expect(post).toHaveBeenCalledOnce();
	expect(post.mock.calls[0]![1]!.signal!.aborted).toBe(true);
	await vi.advanceTimersByTimeAsync(500);
	expect((await sent).detail).toBe("queued");
	expect(post.mock.calls[1]![1]!.signal!.aborted).toBe(false);
	expect(bodies()[1]).toBe(bodies()[0]);
});

it.each([429, 503])("honors Retry-After on temporary %i but stops on a typed refusal", async status => {
	post.mockResolvedValueOnce(Response.json({ code: "busy" }, { status, headers: { "Retry-After": "5" } }))
		.mockResolvedValueOnce(Response.json({ code: "create_capacity" }, { status: 503 }));
	const failed = expect(startSession({}, capability)).rejects.toMatchObject({ code: "create_capacity" });
	await vi.advanceTimersByTimeAsync(4999);
	expect(post).toHaveBeenCalledOnce();
	await vi.advanceTimersByTimeAsync(1);
	await failed;
	expect(bodies()[1]).toBe(bodies()[0]);
});

it("backs off within one budget and never retries a definitive refusal", async () => {
	post.mockRejectedValue(new TypeError("offline"));
	const failed = expect(submitContinuation("abc", "prompt", "keep")).rejects.toThrow("offline");
	await vi.advanceTimersByTimeAsync(180_000);
	await failed;
	expect(post.mock.calls.length).toBeLessThanOrEqual(12);
	expect(getPendingContinuation("abc")?.text).toBe("keep");
	const original = getPendingContinuation("abc");
	post.mockReset().mockResolvedValueOnce(new Response("", { status: 409 }));
	await expect(submitContinuation("abc", "prompt", "keep")).rejects.toMatchObject({ status: 409 });
	expect(post).toHaveBeenCalledOnce();
	expect(getPendingContinuation("abc")).toEqual(original);
	post.mockReset().mockResolvedValueOnce(new Response("", { status: 422 }));
	await expect(submitContinuation("fresh", "prompt", "keep")).rejects.toMatchObject({ status: 422 });
	expect(post).toHaveBeenCalledOnce();
	expect(getPendingContinuation("fresh")).toBeNull();
});
