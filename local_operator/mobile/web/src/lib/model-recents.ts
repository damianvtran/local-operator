/**
 * Local Recents for the phone's model sheet — pure frecency ring plus a small
 * `localStorage` wrapper, mirroring native `model-recents.ts` so every touch
 * surface ranks recent models by the same rule.
 *
 * WHY FRECENCY (frequency × recency), NOT PLAIN MRU OR RAW COUNT: a pure MRU
 * drops a daily driver the moment the user taps two one-off models, while raw
 * lifetime count lets ten taps from last month outrank two taps today. Each
 * accepted pick adds one to `count` and stamps `lastUsedAt`; a row's weight
 * decays by half every 14 days. Storage holds at most `MODEL_RECENTS_STORED`
 * (24) entries and the sheet shows at most `MODEL_RECENTS_SHOWN` (5).
 *
 * The pure functions never touch storage so ranking and validation are
 * unit-testable in plain Node; only `readModelRecents` / `rememberModelSelector`
 * touch `localStorage`, and both degrade silently when storage is unavailable.
 */

export interface ModelRecentEntry {
	selector: string;
	count: number;
	lastUsedAt: number;
}

export const MODEL_RECENTS_KEY = "lo-mobile-model-recents";
export const MODEL_RECENTS_STORED = 24;
export const MODEL_RECENTS_SHOWN = 5;
export const MODEL_RECENTS_HALF_LIFE_MS = 14 * 24 * 60 * 60 * 1000;

/**
 * Validate untrusted persisted/input rows and dedupe by selector (first wins).
 * Strict by design: a corrupt array or any malformed entry (non-object, blank
 * selector, non-finite or <1 count, non-finite or <=0 timestamp) returns `[]`
 * rather than resurrecting half-broken rows into a ranking.
 */
function sanitizeEntries(value: unknown): ModelRecentEntry[] {
	if (!Array.isArray(value)) return [];
	const out: ModelRecentEntry[] = [];
	const seen = new Set<string>();
	for (const item of value) {
		if (typeof item !== "object" || item === null || Array.isArray(item)) return [];
		const { selector, count, lastUsedAt } = item as Record<string, unknown>;
		if (
			typeof selector !== "string" ||
			selector.trim().length === 0 ||
			typeof count !== "number" ||
			!Number.isFinite(count) ||
			count < 1 ||
			typeof lastUsedAt !== "number" ||
			!Number.isFinite(lastUsedAt) ||
			lastUsedAt <= 0
		) {
			return [];
		}
		if (seen.has(selector)) continue;
		seen.add(selector);
		out.push({ selector, count, lastUsedAt });
	}
	return out;
}

/** Frecency weight at `now`; future timestamps (clock skew) never boost a pick. */
function scoreOf(entry: ModelRecentEntry, now: number): number {
	const ageMs = Math.max(0, now - entry.lastUsedAt);
	return entry.count * Math.pow(0.5, ageMs / MODEL_RECENTS_HALF_LIFE_MS);
}

function compareRanked(
	a: { entry: ModelRecentEntry; score: number },
	b: { entry: ModelRecentEntry; score: number },
): number {
	if (b.score !== a.score) return b.score - a.score;
	// Deterministic tie-breaks: most recent use first, then selector code-unit
	// order so equal scores never depend on input array order.
	if (b.entry.lastUsedAt !== a.entry.lastUsedAt) return b.entry.lastUsedAt - a.entry.lastUsedAt;
	return a.entry.selector < b.entry.selector ? -1 : a.entry.selector > b.entry.selector ? 1 : 0;
}

/**
 * Rank `entries` by frecency at `now`, up to `limit` (default `MODEL_RECENTS_SHOWN`).
 * Pure: never mutates `entries` and never reads storage or the clock.
 */
export function rankRecentModels(
	entries: readonly ModelRecentEntry[],
	now: number,
	limit: number = MODEL_RECENTS_SHOWN,
): ModelRecentEntry[] {
	if (!Number.isFinite(limit) || limit <= 0) return [];
	const clean = sanitizeEntries(entries);
	return clean
		.map((entry) => ({ entry, score: scoreOf(entry, now) }))
		.sort(compareRanked)
		.map(({ entry }) => entry)
		.slice(0, Math.floor(limit));
}

/**
 * Record one accepted use of `selector` at `now` and return the updated ring
 * (deduped, frecency-ranked at `now`, capped at `MODEL_RECENTS_STORED`).
 * Pure: `entries` is not mutated.
 */
export function recordModelUse(
	entries: readonly ModelRecentEntry[],
	selector: string,
	now: number,
): ModelRecentEntry[] {
	const clean = sanitizeEntries(entries);
	if (typeof selector !== "string" || selector.trim().length === 0 || !Number.isFinite(now)) {
		return rankRecentModels(clean, now, MODEL_RECENTS_STORED);
	}
	const existing = clean.find((entry) => entry.selector === selector);
	const next: ModelRecentEntry = {
		selector,
		count: (existing?.count ?? 0) + 1,
		lastUsedAt: now,
	};
	const rest = clean.filter((entry) => entry.selector !== selector);
	return rankRecentModels([next, ...rest], now, MODEL_RECENTS_STORED);
}

/** Read stored recents ranked by frecency at `now`; `[]` on any storage/parse failure. */
export function readModelRecents(now: number = Date.now()): ModelRecentEntry[] {
	try {
		const storage = globalThis.localStorage;
		if (!storage) return [];
		const raw = storage.getItem(MODEL_RECENTS_KEY);
		if (!raw) return [];
		const parsed: unknown = JSON.parse(raw);
		const clean = sanitizeEntries(parsed);
		return rankRecentModels(clean, now, MODEL_RECENTS_STORED);
	} catch {
		return [];
	}
}

/**
 * Persist one accepted use of `selector`. Silent no-op on storage errors (full
 * quota, disabled storage, throwing `getItem`/`setItem`): recents are a
 * convenience, never allowed to break picking a model.
 */
export function rememberModelSelector(selector: string, now: number = Date.now()): void {
	try {
		const current = readModelRecents(now);
		const next = recordModelUse(current, selector, now);
		globalThis.localStorage?.setItem(MODEL_RECENTS_KEY, JSON.stringify(next));
	} catch {
		/* Best-effort persistence: never throw into `choose`. */
	}
}
