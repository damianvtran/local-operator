import { describe, expect, it } from "vitest";
import { readStreamTextPiece, StreamTextMerge } from "./stream-text";

const piece = (id: string, offset: number, text: string, reset = false) => ({ id, offset, text, ...(reset ? { reset } : {}) });

describe("StreamTextMerge pieces", () => {
	it("extends the row at the offset, and is idempotent for a repeated or overlapping piece", () => {
		const merge = new StreamTextMerge();
		expect(merge.piece(piece("a", 5, " world"), "Hello")).toBe("Hello world");
		// The same piece again, and a re-sent overlapping one: nothing changes.
		expect(merge.piece(piece("a", 5, " world"), "Hello world")).toBeUndefined();
		expect(merge.piece(piece("a", 3, "lo world!"), "Hello world")).toBe("Hello world!");
	});

	it("buffers a piece beyond a gap and absorbs it when the snapshot closes the gap", () => {
		const merge = new StreamTextMerge();
		// The viewer joined mid-row: its snapshot has 5 chars, the first piece starts at 11.
		expect(merge.piece(piece("a", 11, "ahead"), "Hello")).toBeUndefined();
		expect(merge.piece(piece("a", 16, " more"), "Hello")).toBeUndefined();
		// The next snapshot reaches 11 chars: held text absorbs the waiting run.
		expect(merge.snapshot("a", "Hello world", false)).toBe("Hello worldahead more");
	});

	it("applies a reset piece as a replacement", () => {
		const merge = new StreamTextMerge();
		merge.piece(piece("a", 5, " world"), "Hello");
		expect(merge.piece(piece("a", 0, "Goodbye", true), "Hello world")).toBe("Goodbye");
	});

	it("rejects malformed pieces", () => {
		expect(readStreamTextPiece("not json")).toBeNull();
		expect(readStreamTextPiece(JSON.stringify({ id: "a", offset: -1, text: "x" }))).toBeNull();
		expect(readStreamTextPiece(JSON.stringify({ id: "a", offset: 0 }))).toBeNull();
		expect(readStreamTextPiece(JSON.stringify({ id: "a", offset: 2, text: "x", reset: true }))).toEqual(piece("a", 2, "x", true));
	});

	it("counts offsets in UTF-16 units like the sender (an emoji is two)", () => {
		const merge = new StreamTextMerge();
		expect(merge.piece(piece("a", 0, "Hi \u{1F600}"), "")).toBe("Hi \u{1F600}");
		// "Hi 😀".length === 5 in JS: the next piece starts at 5.
		expect(merge.piece(piece("a", 5, " there"), "Hi \u{1F600}")).toBe("Hi \u{1F600} there");
	});
});

describe("StreamTextMerge snapshots", () => {
	it("a snapshot that lags the pieces never makes the text go backwards", () => {
		const merge = new StreamTextMerge();
		merge.piece(piece("a", 5, " world and more"), "Hello");
		expect(merge.snapshot("a", "Hello world", false)).toBe("Hello world and more");
	});

	it("a longer snapshot supersedes the held text", () => {
		const merge = new StreamTextMerge();
		merge.piece(piece("a", 5, " world"), "Hello");
		expect(merge.snapshot("a", "Hello world and the rest", false)).toBeUndefined();
	});

	it("a snapshot that disagrees (a correction) wins outright", () => {
		const merge = new StreamTextMerge();
		merge.piece(piece("a", 5, " world"), "Hello");
		expect(merge.snapshot("a", "Howdy there", false)).toBeUndefined();
		// And later pieces extend the corrected text.
		expect(merge.piece(piece("a", 11, "!"), "Howdy there")).toBe("Howdy there!");
	});

	it("a final snapshot is exactly the snapshot, and forgets the row", () => {
		const merge = new StreamTextMerge();
		merge.piece(piece("a", 5, " world and more"), "Hello");
		expect(merge.snapshot("a", "Hello world", true)).toBeUndefined();
		expect(merge.known("a")).toBe(false);
	});

	it("only reconciles rows it has seen pieces for, and forgets everything on a new leg", () => {
		const merge = new StreamTextMerge();
		expect(merge.known("a")).toBe(false);
		expect(merge.snapshot("a", "anything", false)).toBeUndefined();
		merge.piece(piece("a", 0, "x"), "");
		merge.clear();
		expect(merge.known("a")).toBe(false);
	});
});
