import { afterEach, describe, expect, it, vi } from "vitest";

import { transcribeAudio } from "./api";

/**
 * The phone sends its locale as a hint, not as an assertion. The daemon
 * normalises it to an ISO-639-1 code and omits anything unmapped (Q20/Q21);
 * this test pins the client half so the hint never silently disappears.
 */
describe("transcribeAudio language hint", () => {
	afterEach(() => {
		vi.unstubAllGlobals();
	});

	it("sends navigator.language in the multipart body", async () => {
		Object.defineProperty(navigator, "language", {
			value: "en-US",
			configurable: true,
		});
		const fetchMock = vi.fn(
			async (_input: RequestInfo | URL, _init?: RequestInit) =>
				new Response(
					JSON.stringify({
						text: "hello",
						provider: "radient",
						model: null,
						path: "provider_stt_radient",
					}),
					{ status: 200, headers: { "content-type": "application/json" } },
				),
		);
		vi.stubGlobal("fetch", fetchMock);

		await transcribeAudio(new Blob(["RIFF"], { type: "audio/webm" }));

		const init = fetchMock.mock.calls[0]?.[1] as RequestInit | undefined;
		const body = init?.body as FormData;
		expect(body.get("language")).toBe("en-US");
	});

	it("names itself and its session so a daemon refusal can be found", async () => {
		const fetchMock = vi.fn(
			async (_input: RequestInfo | URL, _init?: RequestInit) =>
				new Response(
					JSON.stringify({ text: "hello", provider: "radient", model: null, path: "provider_stt_radient" }),
					{ status: 200, headers: { "content-type": "application/json" } },
				),
		);
		vi.stubGlobal("fetch", fetchMock);

		await transcribeAudio(new Blob(["RIFF"], { type: "audio/webm" }), { sessionId: "abcdef123456" });

		const body = (fetchMock.mock.calls[0]?.[1] as RequestInit).body as FormData;
		/* The daemon's log line and the request log's `reason` are the only places a
		   phone report can be joined to a failure; both fields are diagnostic and
		   the daemon re-validates the id. */
		expect(body.get("client")).toBe("web");
		expect(body.get("session_id")).toBe("abcdef123456");
	});

	it("omits an absent session (an older route has none to give)", async () => {
		const fetchMock = vi.fn(
			async (_input: RequestInfo | URL, _init?: RequestInit) =>
				new Response(
					JSON.stringify({ text: "hello", provider: "radient", model: null, path: "provider_stt_radient" }),
					{ status: 200, headers: { "content-type": "application/json" } },
				),
		);
		vi.stubGlobal("fetch", fetchMock);

		await transcribeAudio(new Blob(["RIFF"], { type: "audio/webm" }));

		const body = (fetchMock.mock.calls[0]?.[1] as RequestInit).body as FormData;
		expect(body.get("client")).toBe("web");
		expect(body.get("session_id")).toBeNull();
	});

	it("parses speaker_isolation strictly and treats malformed non-null isolation as degraded", async () => {
		const cases = [
			{
				payload: {
					text: "degraded speech",
					provider: "elevenlabs",
					model: null,
					path: "provider_stt_elevenlabs",
					speaker_isolation: {
						applied: false,
						mode: "voiceprint",
						outcome: "degraded_passthrough",
						degraded: true,
						degraded_reason: "VERIFIER_UNAVAILABLE",
					},
				},
				expected: {
					applied: false,
					mode: "voiceprint",
					outcome: "degraded_passthrough",
					degraded: true,
					degraded_reason: "verifier_unavailable",
				},
			},
			{
				payload: {
					text: "verified speech",
					provider: "radient",
					model: "scribe_v3",
					path: "provider_stt_radient",
					speaker_isolation: {
						applied: true,
						mode: "voiceprint",
						outcome: "matched",
						degraded: false,
						degraded_reason: "verifier_unavailable",
					},
				},
				expected: {
					applied: true,
					mode: "voiceprint",
					outcome: "matched",
					degraded: false,
				},
			},
			{
				payload: {
					text: "bad reason",
					provider: "radient",
					model: null,
					path: "provider_stt_radient",
					speaker_isolation: {
						applied: false,
						mode: "voiceprint",
						outcome: "degraded_passthrough",
						degraded: true,
						degraded_reason: "bad reason with spaces!",
					},
				},
				expected: {
					applied: false,
					mode: "voiceprint",
					outcome: "degraded_passthrough",
					degraded: true,
				},
			},
			{
				payload: {
					text: "malformed scalar",
					provider: "radient",
					model: null,
					path: "provider_stt_radient",
					speaker_isolation: "not-an-object",
				},
				expected: {
					degraded: true,
					outcome: "degraded_passthrough",
				},
			},
			{
				payload: {
					text: "coerced degraded",
					provider: "radient",
					model: null,
					path: "provider_stt_radient",
					speaker_isolation: {
						degraded: "yes",
						outcome: "matched",
					},
				},
				expected: {
					degraded: true,
					outcome: "matched",
				},
			},
		];

		for (const { payload, expected } of cases) {
			vi.stubGlobal(
				"fetch",
				vi.fn(
					async () =>
						new Response(JSON.stringify(payload), {
							status: 200,
							headers: { "content-type": "application/json" },
						}),
				),
			);
			const result = await transcribeAudio(new Blob(["RIFF"], { type: "audio/webm" }));
			expect(result.speaker_isolation).toEqual(expected);
		}
	});
});
