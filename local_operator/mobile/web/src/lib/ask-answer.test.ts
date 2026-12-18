// The answer card's pure rules (PR 3c), the relay twin of the app's `ask-answer.test.ts`.
import { describe, expect, it } from "vitest";
import { HttpError } from "../api";
import type { AskQuestion } from "../types";
import {
	cardMode,
	chipAnswer,
	copyableAnswer,
	draftHasContent,
	foldedQuestions,
	refusalFor,
	sendLabel,
	skippableQuestion,
} from "./ask-answer";

const q = (patch: Partial<AskQuestion> = {}): AskQuestion => ({
	id: "q1",
	question: "which?",
	options: [{ label: "a", description: "" }],
	multi: false,
	secret: false,
	persist: false,
	...patch,
});

describe("cardMode", () => {
	it("is answer while waiting, late once timed out, whatever was typed", () => {
		expect(cardMode({ status: "open", hasDraft: true })).toBe("answer");
		expect(cardMode({ status: "timed_out", hasDraft: false })).toBe("late");
		expect(cardMode({ status: "timed_out", hasDraft: true })).toBe("late");
	});
	it("keeps a draft only where the ask is over for answering and nothing was sent", () => {
		for (const status of ["withdrawn", "answered", "declined", "dismissed", "expired"]) {
			expect(cardMode({ status, hasDraft: true })).toBe("kept");
		}
		/* A late answer WAS sent: what is left in the store is the receipt. */
		expect(cardMode({ status: "late", hasDraft: true })).toBe("receipt");
		expect(cardMode({ status: "expired", hasDraft: false })).toBe("expired");
		expect(cardMode({ status: "answered", hasDraft: false })).toBe("receipt");
	});
});

describe("draftHasContent", () => {
	it("counts a tick, typed text or a skip, and nothing else", () => {
		expect(draftHasContent(null)).toBe(false);
		expect(draftHasContent({ answers: {}, skipped: [] })).toBe(false);
		expect(draftHasContent({ answers: { q1: [""] }, skipped: [] })).toBe(false);
		expect(draftHasContent({ answers: { q1: ["a"] }, skipped: [] })).toBe(true);
		expect(draftHasContent({ answers: {}, skipped: ["q1"] })).toBe(true);
	});
	it("never counts a secret", () => {
		const secrets = new Set(["q1"]);
		expect(draftHasContent({ answers: { q1: ["hunter2"] }, skipped: ["q1"] }, secrets)).toBe(false);
	});
});

describe("sendLabel", () => {
	it("names how many answers are missing on a multi-question ask, before anything else", () => {
		expect(sendLabel({ mode: "answer", total: 3, unfilled: 2 })).toEqual({ key: "send_more", count: 2 });
		expect(sendLabel({ mode: "late", total: 3, unfilled: 1 })).toEqual({ key: "send_more", count: 1 });
	});
	it("says Send late whenever a late send could go, and the plain words otherwise", () => {
		expect(sendLabel({ mode: "late", total: 1, unfilled: 1 })).toEqual({ key: "send_late" });
		expect(sendLabel({ mode: "late", total: 2, unfilled: 0 })).toEqual({ key: "send_late" });
		expect(sendLabel({ mode: "answer", total: 1, unfilled: 1 })).toEqual({ key: "send_answer" });
		expect(sendLabel({ mode: "answer", total: 2, unfilled: 0 })).toEqual({ key: "send_answers" });
	});
});

describe("foldedQuestions", () => {
	const questions = [
		{ id: "a", filled: true },
		{ id: "b", filled: true },
		{ id: "c", filled: false },
	];
	it("folds nothing with the keyboard down or for a single question", () => {
		expect(foldedQuestions({ keyboardUp: false, editing: "c", questions }).size).toBe(0);
		expect(foldedQuestions({ keyboardUp: true, editing: "a", questions: [questions[0]] }).size).toBe(0);
	});
	it("folds the finished questions except the one being edited, never an unfinished one", () => {
		expect([...foldedQuestions({ keyboardUp: true, editing: "c", questions })]).toEqual(["a", "b"]);
		expect([...foldedQuestions({ keyboardUp: true, editing: "a", questions })]).toEqual(["b"]);
	});
});

describe("chipAnswer", () => {
	it("joins the ticks and the typed text, cut to one line; null is skipped; a secret is dots", () => {
		expect(chipAnswer({ question: q(), cell: ["a", "b"], skipped: false })).toBe("a, b");
		expect(chipAnswer({ question: q(), cell: [], skipped: true })).toBeNull();
		expect(chipAnswer({ question: q({ secret: true }), cell: ["hunter2"], skipped: false })).toBe("••••");
		const long = chipAnswer({ question: q(), cell: ["x".repeat(80)], skipped: false }) as string;
		expect(long.length).toBeLessThanOrEqual(28);
		expect(long.endsWith("…")).toBe(true);
	});
});

describe("skippableQuestion", () => {
	const two = [q({ id: "a" }), q({ id: "b" })];
	const none = () => false;
	it("prefers the question being edited, else the first unfilled one that can be skipped", () => {
		expect(skippableQuestion({ questions: two, editing: "b", filled: none, skipped: none })?.id).toBe("b");
		expect(skippableQuestion({ questions: two, editing: null, filled: none, skipped: none })?.id).toBe("a");
		expect(skippableQuestion({ questions: two, editing: null, filled: (x) => x.id === "a", skipped: none })?.id).toBe("b");
	});
	it("cannot skip the only option question, but can skip a free-text one", () => {
		expect(skippableQuestion({ questions: [q()], editing: null, filled: none, skipped: none })).toBeNull();
		expect(skippableQuestion({ questions: [q({ options: [] })], editing: null, filled: none, skipped: none })?.id).toBe("q1");
	});
});

describe("copyableAnswer", () => {
	it("copies what was typed, with the question above it when there are several, never a secret", () => {
		const draft = { answers: { a: ["yes"], b: ["hunter2"], c: ["x", "y"] }, skipped: [] };
		const questions = [q({ id: "a", question: "one?" }), q({ id: "b", question: "key?", secret: true }), q({ id: "c", question: "two?" })];
		expect(copyableAnswer({ questions, draft })).toBe("one?\nyes\n\ntwo?\nx\ny");
		expect(copyableAnswer({ questions: [questions[0]], draft })).toBe("yes");
		expect(copyableAnswer({ questions: [questions[1]], draft })).toBe("");
	});
});

describe("refusalFor", () => {
	const now = 1_000_000;
	it("is offline for anything that may not have reached the computer", () => {
		for (const failure of [new TypeError("fetch failed"), new Error("x"), new HttpError(503, "down")]) {
			const refusal = refusalFor({ failure, row: { status: "answered", delivered: true }, now });
			expect(refusal.kind).toBe("offline");
			if (refusal.kind === "offline") expect(refusal.reading.state).toBe("not_sent");
		}
	});
	it("names the state the ask is in after a definitive no, and says 'open' while it still reads waiting or late-answerable", () => {
		const state = refusalFor({ failure: new HttpError(409, "no"), row: { status: "answered", delivered: true, answered_by: { surface: "desktop" } }, now });
		expect(state.kind === "state" && state.reading.state).toBe("answered_desktop");
		expect(refusalFor({ failure: new HttpError(409, "no"), row: { status: "withdrawn" }, now }).kind).toBe("state");
		expect(refusalFor({ failure: new HttpError(409, "no"), row: { status: "open" }, now }).kind).toBe("open");
		expect(refusalFor({ failure: new HttpError(409, "no"), row: { status: "timed_out" }, now }).kind).toBe("open");
		expect(refusalFor({ failure: new HttpError(409, "no"), row: null, now }).kind).toBe("open");
	});
});
