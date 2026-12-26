import { describe, expect, it } from "vitest";
import {
	CONVERSATION_SCROLL_TTL_MS,
	readSavedScrollOffset,
	writeSavedScrollOffset,
} from "./scroll-memory";

const KEY = "pid-1:root";
const NOW = 1_800_000_000_000;

function fakeStorage(initial: Record<string, string> = {}) {
	const map = new Map<string, string>(Object.entries(initial));
	return {
		map,
		storage: {
			getItem: (key: string) => map.get(key) ?? null,
			setItem: (key: string, value: string) => {
				map.set(key, String(value));
			},
		},
	};
}

const seeded = (scrollTop: string, savedAt?: string) =>
	fakeStorage({
		[`lo-mobile-scroll:${KEY}`]: scrollTop,
		...(savedAt !== undefined ? { [`lo-mobile-scroll-at:${KEY}`]: savedAt } : {}),
	});

describe("memorized conversation scroll positions", () => {
	it("expires after five minutes", () => {
		expect(CONVERSATION_SCROLL_TTL_MS).toBe(300_000);
	});

	it("restores an offset measured inside the TTL", () => {
		const { storage } = seeded("1200", String(NOW - (CONVERSATION_SCROLL_TTL_MS - 1000)));
		expect(readSavedScrollOffset(storage, KEY, NOW)).toBe(1200);
	});

	it("treats the exact TTL boundary as expired (strict <)", () => {
		const { storage } = seeded("1200", String(NOW - CONVERSATION_SCROLL_TTL_MS));
		expect(readSavedScrollOffset(storage, KEY, NOW)).toBeNull();
	});

	it("rejects an expired offset past the TTL", () => {
		const { storage } = seeded("1200", String(NOW - CONVERSATION_SCROLL_TTL_MS - 5000));
		expect(readSavedScrollOffset(storage, KEY, NOW)).toBeNull();
	});

	it("treats a legacy offset without a timestamp key as expired", () => {
		const { storage } = seeded("1200");
		expect(readSavedScrollOffset(storage, KEY, NOW)).toBeNull();
	});

	it("rejects empty or whitespace timestamps and offsets", () => {
		for (const bad of ["", "   ", "\t\n"]) {
			expect(readSavedScrollOffset(seeded("1200", bad).storage, KEY, NOW)).toBeNull();
			expect(readSavedScrollOffset(seeded(bad, String(NOW)).storage, KEY, NOW)).toBeNull();
		}
	});

	it("rejects non-finite offsets and timestamps", () => {
		for (const bad of ["NaN", "Infinity", "-Infinity", "not-a-number"]) {
			expect(readSavedScrollOffset(seeded(bad, String(NOW)).storage, KEY, NOW)).toBeNull();
			expect(readSavedScrollOffset(seeded("1200", bad).storage, KEY, NOW)).toBeNull();
		}
	});

	it("rejects zero and negative offsets", () => {
		for (const bad of ["0", "-1", "-250.5"]) {
			expect(readSavedScrollOffset(seeded(bad, String(NOW)).storage, KEY, NOW)).toBeNull();
		}
	});

	it("accepts a slightly future measurement time (negative age is under TTL)", () => {
		const { storage } = seeded("1200", String(NOW + 30_000));
		expect(readSavedScrollOffset(storage, KEY, NOW)).toBe(1200);
	});

	it("returns null when storage reads throw", () => {
		const storage = {
			getItem: () => {
				throw new DOMException("denied", "SecurityError");
			},
		};
		expect(readSavedScrollOffset(storage, KEY, NOW)).toBeNull();
	});

	it("never throws when storage writes throw", () => {
		const storage = {
			setItem: () => {
				throw new DOMException("quota", "QuotaExceededError");
			},
		};
		expect(() => writeSavedScrollOffset(storage, KEY, 1200, NOW)).not.toThrow();
	});

	it("writes the plain numeric offset and measurement timestamp under both keys", () => {
		const { storage, map } = fakeStorage();
		writeSavedScrollOffset(storage, KEY, 1234.5, NOW);
		expect(map.get(`lo-mobile-scroll:${KEY}`)).toBe("1234.5");
		expect(map.get(`lo-mobile-scroll-at:${KEY}`)).toBe(String(NOW));
		expect(readSavedScrollOffset(storage, KEY, NOW + 1000)).toBe(1234.5);
	});
});
