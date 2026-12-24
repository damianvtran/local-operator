// The one state this page names ahead of the phone app.
//
// It is NOT in `ask-rules.vectors.json`: that file is the app's, vendored byte-for-byte
// and pinned, so a case is added there first and re-vendored. When the app's copy covers
// a signed phone answer, this file can go.
import { describe, expect, it } from "vitest";

import { askStateReading } from "./lib/ask-state";

describe("who answered", () => {
	const settled = (surface: string) =>
		askStateReading(
			{ status: "answered", delivered: true, answered_by: { surface } },
			{ now: 0 },
		);

	it("names an answer a paired phone signed", () => {
		expect(settled("phone")).toEqual({
			icon: "check_device",
			tone: "green",
			state: "answered_phone",
			remainingMs: null,
		});
	});

	it("keeps an unsigned phone answer apart from it", () => {
		expect(settled("remote").state).toBe("answered_remote");
	});
});
