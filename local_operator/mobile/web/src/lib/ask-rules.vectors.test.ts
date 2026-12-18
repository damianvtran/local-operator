// The ask rules, run against the SAME cases as the phone app.
//
// `ask-rules.vectors.json` is vendored byte-for-byte from the CANONICAL copy:
// damianvtran/local-operator-mobile `fixtures/relay/synthetic/ask-rules.vectors.json`
// at f28b19bbc87e62d51f4b999250d10def77964ac4 (PR #528; unchanged through #529,
// cbe0bdde). Pinned by sha256 in `parity-sources.json`, which `pnpm check` verifies.
// Change a rule in the app first, then re-vendor and re-pin; never edit this copy. A framework-
// free runner: read a case, call the named function, compare. A failure here is a
// DIVERGENCE from the app, never a reason to edit the vectors in this repo.
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import {
	advanceAfterSettle,
	askSheetTitle,
	waitingAsks,
	waitingCount,
} from "./asks";
import { askStateReading } from "./ask-state";
import {
	type ArrivalAsk,
	type ArrivalCue,
	type ArrivalState,
	INITIAL_ARRIVAL_STATE,
	stepArrival,
	streamLiveness,
} from "./ask-foreground";
import type { PendingAsk } from "../types";

const BYTES = readFileSync(join(__dirname, "ask-rules.vectors.json"));
const SOURCES = JSON.parse(readFileSync(join(__dirname, "parity-sources.json"), "utf8"));
const V = JSON.parse(BYTES.toString("utf8"));

// Rows in the vectors carry only the order facts; the functions take `PendingAsk`.
const rows = (list: unknown): PendingAsk[] => list as PendingAsk[];

describe("vendored vectors", () => {
	it("are the pinned bytes of the app's canonical file", () => {
		expect(createHash("sha256").update(BYTES).digest("hex")).toBe(
			SOURCES["ask-rules.vectors.json"].sha256,
		);
		expect(V.version).toBe(1);
	});

	it("name the functions this page ports", () => {
		expect(Object.keys(V.conventions.functions).sort()).toEqual(
			["advance", "arrival", "order", "stall", "state", "waiting_count"].sort(),
		);
	});
});

describe("arrival (stepArrival)", () => {
	for (const c of V.arrival) {
		it(c.name, () => {
			let state: ArrivalState = INITIAL_ARRIVAL_STATE;
			for (const step of c.steps) {
				const out = stepArrival(state, {
					prev: step.prev as ArrivalAsk[] | null,
					next: step.next as ArrivalAsk[],
					foreground: step.foreground,
					typing: step.typing,
					now: step.now,
					currentSessionId: step.currentSessionId,
				});
				state = out.state;
				const want = step.expect.cue as Record<string, unknown> | null;
				if (want === null) {
					expect(out.cue).toBeNull();
					continue;
				}
				expect(out.cue).not.toBeNull();
				const got = out.cue as ArrivalCue;
				for (const [key, value] of Object.entries(want)) {
					expect(got[key as keyof ArrivalCue], key).toEqual(value);
				}
				for (const key of (step.expect.noKeys ?? []) as string[]) {
					expect(Object.keys(got), key).not.toContain(key);
				}
			}
		});
	}
});

describe("waiting count and sheet title", () => {
	for (const c of V.waiting_count) {
		it(c.name, () => {
			expect({ count: waitingCount(rows(c.asks)), title: askSheetTitle(rows(c.asks)) }).toEqual(
				c.expect,
			);
		});
	}
});

describe("queue order (waitingAsks)", () => {
	for (const c of V.order) {
		it(c.name, () => {
			expect(waitingAsks(rows(c.asks)).map((row) => row.ask_id)).toEqual(c.expect);
		});
	}
});

describe("advance after settle", () => {
	for (const c of V.advance) {
		it(c.name, () => {
			expect(advanceAfterSettle(rows(c.asks), c.settled)).toEqual(c.expect);
		});
	}
});

describe("state vocabulary (askStateReading)", () => {
	for (const c of V.state) {
		it(c.name, () => {
			expect(
				askStateReading(c.row, {
					now: c.now,
					answeredHere: c.answeredHere,
					notSent: c.notSent,
				}),
			).toEqual(c.expect);
		});
	}
});

describe("stall check (streamLiveness)", () => {
	for (const c of V.stall) {
		it(c.name, () => {
			expect(streamLiveness(c.input)).toBe(c.expect);
		});
	}
});
