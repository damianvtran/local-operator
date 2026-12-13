import { describe, expect, it } from "vitest";
import type { CompletionAttention } from "../types";
import { confirmsRead } from "./completion-receipt";

describe("retained acknowledgement", () => {
	it("requires an exact watermark under a distinct, still-unread head", () => {
		const rendered: CompletionAttention = {
			conversation_id: "session/s", anchor_id: "later", completion_token: "wake", kind: "complete",
			unseen: true, revision: [4, 1],
			human_unread: { sequence: 2, anchor_id: "a", completion_token: "reply", kind: "complete", at_ms: 40 },
		};
		const settled: CompletionAttention = { ...rendered, human_unread: null, revision: [4, 2] };
		const confirmed = (change: Partial<CompletionAttention>) =>
			confirmsRead("s", rendered, rendered.human_unread, { ...settled, ...change });
		expect(confirmed({})).toBe(true);
		expect(confirmed({ revision: [5, 2], completion_token: "new" })).toBe(true);
		expect(confirmed({ revision: [4, 4], unseen: false })).toBe(false);
		expect(confirmed({ revision: [4, 3] })).toBe(false);
		expect(confirmed({ revision: [3, 2] })).toBe(false);
		expect(confirmed({ revision: [4, NaN] })).toBe(false);
		expect(confirmed({ completion_token: "reply" })).toBe(false);
		expect(confirmed({ completion_token: "" })).toBe(false);
		expect(confirmed({ human_unread: undefined })).toBe(false);
		expect(confirmed({ conversation_id: "session/other" })).toBe(false);
	});
});
