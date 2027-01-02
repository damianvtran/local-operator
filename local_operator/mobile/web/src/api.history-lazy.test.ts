/**
 * The history paging wire contract at the transport boundary:
 * `getHistory(..., { detailsLazy: true })` appends `details=lazy` and leaves
 * every existing query parameter unchanged; without it the URL is exactly the
 * one older callers sent; and the abort signal still rides the request.
 */
import { afterEach, describe, expect, it, vi } from "vitest";

import { getHistory } from "./api";

function stub(body: unknown) {
	const fetchMock = vi.fn(async () =>
		new Response(JSON.stringify(body), {
			status: 200,
			headers: { "content-type": "application/json" },
		}),
	);
	vi.stubGlobal("fetch", fetchMock);
	return fetchMock;
}

function urlOf(fetchMock: ReturnType<typeof stub>, index = 0): URL {
	const [path] = fetchMock.mock.calls[index] as unknown as [string, RequestInit];
	return new URL(path, "http://relay.test");
}

afterEach(() => {
	vi.unstubAllGlobals();
});

describe("getHistory details=lazy", () => {
	it("appends details=lazy after the existing cursor and inline_ui params", async () => {
		const fetchMock = stub({ entries: [], has_more: false });
		await getHistory("s1", "old-row", 120, { detailsLazy: true });
		const url = urlOf(fetchMock);
		expect(url.pathname).toBe("/api/sessions/s1/history");
		expect(url.searchParams.get("limit")).toBe("120");
		expect(url.searchParams.get("before")).toBe("old-row");
		expect(url.searchParams.get("inline_ui")).toBe("1");
		expect(url.searchParams.get("inline_ui_image_grid")).toBe("1");
		expect(url.searchParams.get("details")).toBe("lazy");
	});

	it("omits details when the caller did not opt in (older relay body)", async () => {
		const fetchMock = stub({ entries: [], has_more: false });
		await getHistory("s1", null, 80);
		const url = urlOf(fetchMock);
		expect(url.searchParams.has("details")).toBe(false);
		expect(url.searchParams.has("before")).toBe(false);
	});

	it("still forwards the abort signal through the options object", async () => {
		const fetchMock = stub({ entries: [], has_more: false });
		const controller = new AbortController();
		await getHistory("s1", "old-row", 120, { signal: controller.signal });
		const init = (fetchMock.mock.calls[0] as unknown as [string, RequestInit])[1];
		expect(init.signal).toBe(controller.signal);
	});
});
