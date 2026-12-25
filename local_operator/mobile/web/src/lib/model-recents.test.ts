// @vitest-environment happy-dom
import { beforeEach, describe, expect, it, vi } from "vitest";
import {
	MODEL_RECENTS_HALF_LIFE_MS,
	MODEL_RECENTS_KEY,
	MODEL_RECENTS_SHOWN,
	MODEL_RECENTS_STORED,
	rankRecentModels,
	readModelRecents,
	recordModelUse,
	rememberModelSelector,
	type ModelRecentEntry,
} from "./model-recents";

const NOW = 1_760_000_000_000;

function entry(selector: string, count: number, lastUsedAt: number): ModelRecentEntry {
	return { selector, count, lastUsedAt };
}

beforeEach(() => {
	vi.restoreAllMocks();
	localStorage.clear();
});

describe("model-recents pure frecency ring", () => {
	it("records, dedupes by selector, and re-ranks by frecency without mutating input", () => {
		const initial = [entry("xai/grok-4", 3, NOW - 1_000), entry("anthropic/claude-opus-5", 2, NOW - 500)];
		const snapshot = initial.map((e) => ({ ...e }));

		const once = recordModelUse(initial, "anthropic/claude-opus-5", NOW);
		expect(initial).toEqual(snapshot);
		expect(once).toHaveLength(2);
		expect(once[0]).toEqual(entry("anthropic/claude-opus-5", 3, NOW));

		const twice = recordModelUse(once, "xai/grok-4", NOW);
		expect(twice).toHaveLength(2);
		// grok-4 had count 3, gains one to reach 4 at NOW and leads the count-3 opus row.
		expect(twice[0]).toEqual(entry("xai/grok-4", 4, NOW));
		expect(new Set(twice.map((e) => e.selector)).size).toBe(twice.length);
	});

	it("decays by half every 14 days and breaks frecency ties by most recent use then selector", () => {
		const halfLifeAgo = NOW - MODEL_RECENTS_HALF_LIFE_MS;
		// 2 uses 14 days ago weighs the same as 1 use right now (2 * 0.5 = 1).
		const tied = [
			entry("xai/older", 2, halfLifeAgo),
			entry("anthropic/newer", 1, NOW),
		];
		const rankedTied = rankRecentModels(tied, NOW, 5);
		expect(rankedTied.map((e) => e.selector)).toEqual(["anthropic/newer", "xai/older"]);

		// Equal lastUsedAt breaks deterministically by selector, never input order.
		const sameInstant = rankRecentModels(
			[entry("zai/z", 1, NOW), entry("xai/a", 1, NOW)],
			NOW,
			5,
		);
		expect(sameInstant.map((e) => e.selector)).toEqual(["xai/a", "zai/z"]);

		// 3 uses 14 days ago weigh 1.5, outranking 1 fresh use (weight 1).
		const heavier = rankRecentModels(
			[entry("anthropic/fresh", 1, NOW), entry("xai/frequent", 3, halfLifeAgo)],
			NOW,
			5,
		);
		expect(heavier.map((e) => e.selector)).toEqual(["xai/frequent", "anthropic/fresh"]);
	});

	it("caps stored rings at 24 and shown rankings at 5 by default", () => {
		let ring: ModelRecentEntry[] = [];
		for (let i = 0; i < 40; i++) {
			ring = recordModelUse(ring, `provider/model-${i}`, NOW + i * 1_000);
		}
		expect(MODEL_RECENTS_STORED).toBe(24);
		expect(MODEL_RECENTS_SHOWN).toBe(5);
		expect(ring).toHaveLength(MODEL_RECENTS_STORED);
		expect(ring[0].selector).toBe("provider/model-39");
		expect(ring.some((e) => e.selector === "provider/model-0")).toBe(false);

		const shown = rankRecentModels(ring, NOW + 50_000);
		expect(shown).toHaveLength(MODEL_RECENTS_SHOWN);
		expect(shown.map((e) => e.selector)).toEqual(ring.slice(0, 5).map((e) => e.selector));
		expect(rankRecentModels(ring, NOW, 0)).toEqual([]);
	});

	it("sanitizes corrupt shapes and non-finite fields without touching storage in pure helpers", () => {
		const getItem = vi.spyOn(localStorage, "getItem");
		expect(rankRecentModels([entry("a/b", Number.NaN, NOW)], NOW)).toEqual([]);
		expect(rankRecentModels([entry("a/b", Number.POSITIVE_INFINITY, NOW)], NOW)).toEqual([]);
		expect(rankRecentModels([entry("a/b", 0, NOW)], NOW)).toEqual([]);
		expect(rankRecentModels([entry("a/b", 1, 0)], NOW)).toEqual([]);
		expect(rankRecentModels([entry("", 1, NOW)], NOW)).toEqual([]);
		expect(recordModelUse([null as unknown as ModelRecentEntry], "c/d", NOW)).toEqual([
			entry("c/d", 1, NOW),
		]);
		expect(getItem).not.toHaveBeenCalled();
	});
});

describe("model-recents storage helpers", () => {
	it("records selectors through rememberModelSelector and reads them ranked", () => {
		rememberModelSelector("xai/grok-4", NOW);
		rememberModelSelector("anthropic/claude-opus-5", NOW + 100);
		rememberModelSelector("xai/grok-4", NOW + 200);

		const stored = JSON.parse(localStorage.getItem(MODEL_RECENTS_KEY) ?? "null");
		expect(stored).toHaveLength(2);
		const recents = readModelRecents(NOW + 300);
		expect(recents.map((e) => e.selector)).toEqual(["xai/grok-4", "anthropic/claude-opus-5"]);
		expect(recents[0].count).toBe(2);
	});

	it("dedupes and caps persisted storage to 24 entries across repeated records", () => {
		for (let i = 0; i < 30; i++) {
			rememberModelSelector(`provider/model-${i}`, NOW + i * 1_000);
		}
		const raw = JSON.parse(localStorage.getItem(MODEL_RECENTS_KEY) ?? "[]") as ModelRecentEntry[];
		expect(raw).toHaveLength(MODEL_RECENTS_STORED);
		expect(readModelRecents(NOW + 60_000)).toHaveLength(MODEL_RECENTS_STORED);
	});

	it.each([
		["corrupt JSON", "{not-json"],
		["non-array JSON", '{"selector":"a/b"}'],
		["primitive entries", '[1, 2, 3]'],
		["null entry", '[{"selector":"a/b","count":1,"lastUsedAt":1760000000000}, null]'],
		["non-finite count via overflow JSON", '[{"selector":"a/b","count":1e999,"lastUsedAt":1760000000000}]'],
		["NaN literal (invalid JSON)", '[{"selector":"a/b","count":NaN,"lastUsedAt":1760000000000}]'],
		["zero count", '[{"selector":"a/b","count":0,"lastUsedAt":1760000000000}]'],
		["missing lastUsedAt", '[{"selector":"a/b","count":2}]'],
	])("returns [] for %s", (_name, raw) => {
		localStorage.setItem(MODEL_RECENTS_KEY, raw);
		expect(readModelRecents(NOW)).toEqual([]);
	});

	it("returns [] without throwing when localStorage.getItem throws", () => {
		vi.spyOn(localStorage, "getItem").mockImplementation(() => {
			throw new Error("SecurityError: storage disabled");
		});
		expect(() => readModelRecents(NOW)).not.toThrow();
		expect(readModelRecents(NOW)).toEqual([]);
		expect(() => rememberModelSelector("xai/grok-4", NOW)).not.toThrow();
	});

	it("does not throw when localStorage.setItem throws", () => {
		vi.spyOn(localStorage, "setItem").mockImplementation(() => {
			throw new DOMException("QuotaExceededError");
		});
		expect(() => rememberModelSelector("xai/grok-4", NOW)).not.toThrow();
	});
});
