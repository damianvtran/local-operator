// @vitest-environment happy-dom
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { getUsage, type PhoneUsageLimit, type PhoneUsageReport } from "../api";
import { BUNDLED_OWNED } from "../i18n/bundled.gen";
import { createMessageRuntime } from "../i18n/runtime";
import { UsageSheet } from "./usage-sheet";

const context = vi.hoisted(() => ({ backendLocale: "fr", uiLocale: "en", direction: "ltr" as const, revision: 0 }));
// Keep the actual catalogue-selection/ICU runtime; only isolate store ingress.
// This is component/DOM text proof, not an audited French bundle or pixels.
vi.mock("../store", async () => {
	const { createMessageRuntime } = await import("../i18n/runtime");
	const runtime = createMessageRuntime(() => context, () => undefined, Object.keys(BUNDLED_OWNED));
	return { messageRuntime: runtime, useLanguage: () => context.backendLocale, useLocaleSnapshot: () => context };
});
vi.mock("../api", () => ({ getUsage: vi.fn(), refreshUsage: vi.fn(() => new Promise(() => undefined)) }));
import { messageRuntime } from "../store";

function select(locale: "en" | "fr" | "es" | "ru" | "vi" | "hi", translated: boolean) {
	context.backendLocale = locale;
	for (const [namespace, locales] of Object.entries(BUNDLED_OWNED)) {
		const messages = locales.en;
		messageRuntime.registerBundle(namespace, "en", { ...messages });
		if (translated) messageRuntime.registerBundle(namespace, locale, {
			...messages,
			...(namespace === "relay.shell" ? {
				"relay.shell.usage.unit_credits": "crédits",
				"relay.shell.usage.unit_usd": "dollars US",
				"relay.shell.usage.unit_tokens": "jetons",
				"relay.shell.usage.unit_requests": "requêtes",
			} : {}),
		});
	}
	context.uiLocale = messageRuntime.uiLocaleFor(locale);
}
const base: PhoneUsageLimit = {
	id: "test:limit",
	amount: { used: null, limit: null, remaining: null, used_fraction: null, unit: "percent" },
	paid_fallback: false, available: null, unlimited: false, supersedes_tiers: false,
	family_cap: false, shared: false, window: "5h", family: "unknown",
	resets_at_ms: null, payable: false, exhausted: false,
};
function load(limits: PhoneUsageLimit[], cached_at?: number, reportOver: Partial<PhoneUsageReport> = {}) {
	vi.mocked(getUsage).mockResolvedValue({ source: "cached", cached_at,
		reports: [{ provider: "synthetic", unavailable: false, fetched_at: 1, limits, ...reportOver }] });
	render(<UsageSheet open onClose={() => undefined} />);
}
afterEach(() => { cleanup(); vi.resetAllMocks(); context.uiLocale = "en"; });

it("rounds .29/.07 through percent style without binary tails", async () => {
	select("en", false);
	// Fraction-only rows read as REMAINING, matching the bar (1 - .29, 1 - .07).
	load([0.29, 0.07].map((used_fraction) => ({ ...base, amount: { ...base.amount, used_fraction } })));
	// findAll: the card header repeats the binding window's remaining percent.
	expect((await screen.findAllByText("71% left")).length).toBeGreaterThan(0);
	expect(screen.getAllByText("93% left").length).toBeGreaterThan(0);
	expect(document.body.textContent).not.toContain("28.999999999999996");
	expect(document.body.textContent).not.toContain("7.000000000000001");
});

it("formats FR decimals and unit labels using the served catalogue locale", async () => {
	select("fr", true);
	load(["credits", "usd", "tokens", "requests", "percent", "unknown", "UNTRUSTED_UNIT"].map((unit) =>
		({ ...base, amount: { ...base.amount, remaining: unit === "percent" ? 29 : 123.5, unit } })));
	expect(await screen.findByText(/123,5 crédits left/)).toBeTruthy();
	for (const unit of ["dollars US", "jetons", "requêtes"]) expect(screen.getByText(new RegExp(`123,5 ${unit} left`))).toBeTruthy();
	expect(screen.getByText(/29\s% left/)).toBeTruthy();
	expect(document.body.textContent).not.toMatch(/usd|tokens|requests|UNTRUSTED_UNIT/);
	// The amount column alone: the label sits in its own truncating span now.
	expect(screen.getAllByText("123,5 left")).toHaveLength(2);
});

it("formats used decimals and percent-point amounts without guessing unknown units", async () => {
	select("fr", true);
	load([
		{ ...base, amount: { ...base.amount, used: 12345.6789, unit: "tokens" } },
		{ ...base, amount: { ...base.amount, used: 7, unit: "percent" } },
		{ ...base, amount: { ...base.amount, used: 12.5, unit: "NEW_UNIT" } },
	]);
	expect(await screen.findByText(/12\s345,679 jetons used/)).toBeTruthy();
	expect(screen.getByText(/7\s% used/)).toBeTruthy();
	expect(screen.getByText("12,5 used")).toBeTruthy();
	expect(document.body.textContent).not.toContain("NEW_UNIT");
});

it("renders singular English units at one and plural units at other measured counts", async () => {
	select("en", false);
	const counts = [0, 1, 2, 1.5, -1, 1000000];
	load(["credits", "tokens", "requests"].flatMap((unit) => counts.map((remaining) =>
		({ ...base, amount: { ...base.amount, remaining, unit } }))));
	for (const unit of ["credits", "tokens", "requests"]) {
		for (const count of counts) {
			const noun = Math.abs(count) === 1 ? unit.slice(0, -1) : unit;
			expect((await screen.findAllByText(`${new Intl.NumberFormat("en").format(count)} ${noun} left`)).length).toBeGreaterThan(0);
		}
	}
});

it.each([
	["en", ["other", "one", "other", "other", "one", "other"]],
	["fr", ["one", "one", "other", "one", "one", "many"]],
	["es", ["other", "one", "other", "other", "one", "many"]],
	["ru", ["many", "one", "few", "other", "one", "many"]],
	["vi", ["other", "other", "other", "other", "other", "other"]],
	["hi", ["one", "one", "other", "other", "one", "other"]],
] as const)("uses actual %s CLDR count rules for all three unit nouns", async (locale, categories) => {
	select(locale, true);
	// Category markers deliberately are NOT native translations: this separates
	// the caller/runtime count proof from the independent native audit obligation.
	const messages = { ...BUNDLED_OWNED["relay.shell"].en };
	const valid = new Set(categories);
	for (const unit of ["credits", "tokens", "requests"]) {
		messages[`relay.shell.usage.unit_${unit}`] = `{count, plural, ${[...valid].map((category) => `${category} {${unit}_${category}}`).join(" ")}}`;
	}
	messageRuntime.registerBundle("relay.shell", locale, messages);
	const counts = [0, 1, 2, 1.5, -1, 1000000];
	load(["credits", "tokens", "requests"].flatMap((unit) => counts.map((remaining) =>
		({ ...base, amount: { ...base.amount, remaining, unit } }))));
	for (const unit of ["credits", "tokens", "requests"]) {
		for (const [index, count] of counts.entries()) {
			// Retain NBSP/narrow-NBSP grouping bytes instead of Testing Library's
			// default whitespace collapse, which hides the locale's real output.
			expect((await screen.findAllByText(`${new Intl.NumberFormat(locale).format(count)} ${unit}_${categories[index]} left`, { normalizer: (text) => text })).length).toBeGreaterThan(0);
		}
	}
});

it("does not send nonfinite counts to unit plural selection or alter safe branches", async () => {
	select("en", false);
	load([
		{ ...base, amount: { ...base.amount, remaining: NaN, used_fraction: 0.29, unit: "credits" } },
		{ ...base, amount: { ...base.amount, used: Infinity, unit: "tokens" } },
		{ ...base, amount: { ...base.amount, remaining: 1, unit: "UNKNOWN_UNIT" } },
		{ ...base, amount: { ...base.amount, remaining: 1, unit: "percent" } },
		{ ...base, amount: { ...base.amount, remaining: 1, unit: "usd" } },
	]);
	expect((await screen.findAllByText("71% left")).length).toBeGreaterThan(0);
	expect(screen.getByText("Amount not reported")).toBeTruthy();
	expect(screen.getByText("1 left")).toBeTruthy();
	expect(screen.getByText("1% left")).toBeTruthy();
	expect(screen.getByText("1 USD left")).toBeTruthy();
	expect(document.body.textContent).not.toMatch(/NaN|Infinity|UNKNOWN_UNIT|relay\.shell\.usage\.unit/);
});

it("formats reset and snapshot dates consistently in the catalogue locale", async () => {
	select("fr", true);
	const stamp = Date.UTC(2026, 0, 2, 15, 4);
	// "Now" one day later in the same year: the exact reset drops the year
	// (UX round 1, U8) but keeps the date, and the footer keeps its full form.
	vi.useFakeTimers({ shouldAdvanceTime: true, now: stamp + 86_400_000 });
	try {
		load([{ ...base, resets_at_ms: stamp }], stamp);
		// TZ=UTC is pinned by `test.env` in vite.config.ts, never inferred from the
		// host: without that pin these assertions describe the contributor's clock
		// (2 of 13 fail on a UTC-5 machine, 13/13 on a UTC one).
		const toggle = await screen.findByRole("button", { pressed: false });
		fireEvent.click(toggle);
		expect(toggle.getAttribute("aria-pressed")).toBe("true");
		expect(toggle.textContent).toBe("Resets at 2 janv., 15:04");
		expect(screen.getByText(/As of 2 janv\. 2026, 15:04\./)).toBeTruthy();
		expect(document.body.textContent).not.toContain("2026-01-02T15:04");
	} finally { vi.useRealTimers(); }
});

it("uses EN formatting when the backend preference has no complete owned bundle", async () => {
	// Own runtime guarantees no French registration leaks from earlier tests.
	const isolated = createMessageRuntime(() => ({ ...context, uiLocale: "en" }), () => undefined);
	for (const [ns, locales] of Object.entries(BUNDLED_OWNED)) isolated.registerBundle(ns, "en", { ...locales.en });
	expect(isolated.uiLocaleFor("fr")).toBe("en");
	context.backendLocale = "fr"; context.uiLocale = "en";
	load([{ ...base, amount: { ...base.amount, remaining: 123.5, unit: "credits" } }], Date.UTC(2026, 0, 2, 15, 4));
	expect(await screen.findByText(/123.5 credits left/)).toBeTruthy();
	expect(screen.getByText(/As of Jan 2, 2026, 3:04/)).toBeTruthy();
});

it("renders daemon-provided OpenRouter labels, remaining USD balance, and dotted rule", async () => {
	select("en", false);
	load([
		{
			...base, window: "lifetime", label: "Credits balance", tone: "ok", remaining_fraction: null,
			amount: { ...base.amount, remaining: 1869.18, unit: "usd" },
		},
		{
			...base, window: "lifetime", label: "Key spend", tone: "unknown", remaining_fraction: null,
			amount: { ...base.amount, used: 8867.36, unit: "usd" },
		},
		{
			...base, window: "lifetime", label: "Total spend", tone: "unknown", remaining_fraction: null,
			amount: { ...base.amount, used: 41780.82, unit: "usd" },
		},
	]);
	expect(await screen.findByText("Credits balance")).toBeTruthy();
	expect(screen.getByText("Key spend")).toBeTruthy();
	expect(screen.getByText("Total spend")).toBeTruthy();
	// None of the three rows collapses to the shared window label.
	expect(screen.queryByText("Lifetime")).toBeNull();

	const remainingLabel = `${new Intl.NumberFormat("en").format(1869.18)} USD left`;
	expect(screen.getByText(remainingLabel)).toBeTruthy();
	// Remaining-only balance with tone ok and null remaining_fraction draws a
	// dotted rule (not an empty/filled quota bar and not a 96%/4% reading).
	const bars = screen.getAllByRole("progressbar");
	const balanceBar = bars.find((el) => el.getAttribute("aria-valuetext")?.includes("Credits balance"));
	expect(balanceBar).toBeTruthy();
	expect(balanceBar!.className).toContain("border-dotted");
	expect(balanceBar!.hasAttribute("aria-valuenow")).toBe(false);
	expect(balanceBar!.getAttribute("aria-valuetext")).toContain(remainingLabel);
	expect(document.body.textContent).not.toContain("96%");
	expect(document.body.textContent).not.toContain("4% left");
});

it("falls back to Lifetime window label when daemon omits label (older daemon)", async () => {
	select("en", false);
	load([
		{ ...base, window: "lifetime", amount: { ...base.amount, remaining: 10, unit: "usd" } },
		{ ...base, window: "lifetime", label: null, amount: { ...base.amount, used: 5, unit: "usd" } },
		{ ...base, window: "lifetime", label: "", amount: { ...base.amount, used: 3, unit: "usd" } },
	]);
	expect((await screen.findAllByText("Lifetime")).length).toBe(3);
	expect(screen.queryByText("Credits balance")).toBeNull();
});

it("keeps run-rate labels uncrushed and figures nowrap on a wrapping attached row", async () => {
	select("en", false);
	load([
		{ ...base, id: "openrouter:spend", window: "lifetime", label: "Key spend", detail: "$382.94 today · $1097.60 this week · $2176.01 this month", amount: { ...base.amount, used: 9187.69, unit: "usd" } },
		{ ...base, id: "openrouter:total-spend", window: "lifetime", label: "Total spend", amount: { ...base.amount, used: 42399.18, unit: "usd" } },
	], undefined, { provider: "openrouter", spend_run_rate: { daily_usd: 412.184, monthly_usd: 12365.409, scope: "key" } });
	const day = await screen.findByText("$412.18/day");
	const mo = screen.getByText("$12,365.41/mo");
	const lane = day.closest("[data-run-rate]") as HTMLElement;
	expect(lane).toBeTruthy();
	expect(mo.closest("[data-run-rate]")).toBe(lane);
	const label = screen.getByText("Daily run rate");
	expect(label.className).not.toContain("truncate");
	expect(label.className).toContain("min-w-0");
	expect(lane.className).toContain("flex-wrap");
	const figures = day.parentElement as HTMLElement;
	expect(figures.className).toContain("whitespace-nowrap");
	expect(figures.className).toContain("ms-auto");
	expect(figures.className).toContain("tabular-nums");
	// Attached inside Key spend's LimitRow after its full detail line, before Total spend.
	const detail = screen.getByText("$382.94 today · $1097.60 this week · $2176.01 this month");
	expect(detail.parentElement).toBe(lane.parentElement);
	expect(lane.parentElement?.lastElementChild).toBe(lane);
	expect(screen.getByText("Total spend").compareDocumentPosition(lane) & Node.DOCUMENT_POSITION_PRECEDING).toBeTruthy();
});
