// @vitest-environment happy-dom
import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { getUsage, type PhoneQuotaRunout, type PhoneUsageLimit, type PhoneUsageReport } from "../api";
import { BUNDLED_OWNED } from "../i18n/bundled.gen";
import { BUNDLED_LOCALE as BUNDLED_AR } from "../i18n/bundled.ar.gen";
import { UsageSheet } from "./usage-sheet";
import { quotaRunoutRemainingMs, RUNOUT_MAX_AGE_MS } from "./usage-sheet.model";

const context = vi.hoisted(() => ({
	backendLocale: "en",
	uiLocale: "en",
	direction: "ltr" as "ltr" | "rtl",
	revision: 0,
}));

vi.mock("../store", async (importOriginal) => {
	const actual = await importOriginal<typeof import("../store")>();
	const { createMessageRuntime: create } = await import("../i18n/runtime");
	const runtime = create(() => context, () => undefined, Object.keys(BUNDLED_OWNED));
	return {
		...actual,
		messageRuntime: runtime,
		useLocaleSnapshot: () => context,
		useLanguage: () => context.backendLocale,
	};
});

import { messageRuntime } from "../store";

vi.mock("../api", async () => {
	const actual = await vi.importActual<typeof import("../api")>("../api");
	return {
		...actual,
		getUsage: vi.fn(),
		refreshUsage: vi.fn(() => new Promise(() => undefined)),
		resetUsage: vi.fn(),
	};
});

const runout = (over: Partial<PhoneQuotaRunout> = {}): PhoneQuotaRunout => ({
	window_key: "5h",
	kind: "5h",
	used_ratio: 0.62,
	burn_per_hour: 0.3,
	eta_seconds: 9_600,
	runout_at_ms: Date.now() + 9_600_000,
	time_until_reset_seconds: 5_400,
	will_exhaust_before_reset: true,
	depleted: false,
	surface: true,
	primary: true,
	as_of_ms: Date.now(),
	samples_used: 20,
	...over,
});

const limit = (over: Partial<PhoneUsageLimit> = {}): PhoneUsageLimit => ({
	id: "anthropic:5h",
	amount: { used: null, limit: null, remaining: null, used_fraction: 0.38, unit: "percent" },
	paid_fallback: false, available: null, unlimited: false, supersedes_tiers: false,
	family_cap: false, shared: true, window: "5h", family: "unknown",
	resets_at_ms: Date.now() + 5_400_000, payable: false, exhausted: false, ...over,
});
const report = (over: Partial<PhoneUsageReport> = {}): PhoneUsageReport => ({
	provider: "anthropic", unavailable: false, fetched_at: Date.now(), limits: [limit()], ...over,
});

/** `LimitRow`'s root column: label span -> inner flex row -> LimitRow root. */
function limitRowRoot(labelEl: HTMLElement): HTMLElement {
	const row = labelEl.parentElement;
	const root = row?.parentElement;
	expect(root, "LimitRow root column").toBeTruthy();
	return root as HTMLElement;
}

function selectEnglish(): void {
	context.backendLocale = "en";
	context.uiLocale = "en";
	context.direction = "ltr";
	for (const [namespace, locales] of Object.entries(BUNDLED_OWNED)) {
		for (const [locale, messages] of Object.entries(locales)) {
			messageRuntime.registerBundle(namespace, locale, messages);
		}
	}
}

beforeEach(() => {
	selectEnglish();
});

afterEach(() => {
	cleanup();
	vi.resetAllMocks();
	context.backendLocale = "en";
	context.uiLocale = "en";
	context.direction = "ltr";
});

it("model quotaRunoutRemainingMs obeys backend surface flag, freshness, degraded and validity gates", () => {
	const now = Date.now();
	const good = limit({ quota_runout: runout({ as_of_ms: now, runout_at_ms: now + 9_600_000 }) });
	expect(quotaRunoutRemainingMs(good, now)).toBe(9_600_000);
	expect(quotaRunoutRemainingMs(limit({ quota_runout: runout({ surface: false, will_exhaust_before_reset: true }) }), now)).toBeNull();
	expect(quotaRunoutRemainingMs(limit({ quota_runout: runout({ will_exhaust_before_reset: false, surface: true }) }), now)).not.toBeNull();
	expect(quotaRunoutRemainingMs(limit({ quota_runout: runout({ depleted: true }) }), now)).toBeNull();
	expect(quotaRunoutRemainingMs(good, now, true)).toBeNull();
	expect(quotaRunoutRemainingMs(limit({ paid_fallback: true, quota_runout: good.quota_runout }), now)).toBeNull();
	expect(quotaRunoutRemainingMs(limit({ unlimited: true, quota_runout: good.quota_runout }), now)).toBeNull();
	expect(quotaRunoutRemainingMs(limit({ quota_runout: runout({ as_of_ms: now - RUNOUT_MAX_AGE_MS - 1 }) }), now)).toBeNull();
	expect(quotaRunoutRemainingMs(limit({ quota_runout: runout({ runout_at_ms: null }) }), now)).toBeNull();
	expect(quotaRunoutRemainingMs(limit({ quota_runout: runout({ runout_at_ms: Number.NaN }) }), now)).toBeNull();
	expect(quotaRunoutRemainingMs(limit({ quota_runout: null }), now)).toBeNull();
	expect(quotaRunoutRemainingMs(limit({}), now)).toBeNull();
});

it("non-risk rows render identical outerHTML, a11y and meta span with no hint (surface=false or null)", async () => {
	const mk = (ro: PhoneQuotaRunout | null) => report({
		limits: [
			limit({ id: "anthropic:5h", quota_runout: ro }),
			limit({ id: "anthropic:7d", window: "7d", resets_at_ms: Date.now() + 3 * 86_400_000, quota_runout: ro ? { ...ro, window_key: "weekly", kind: "weekly", surface: false, will_exhaust_before_reset: false } : null }),
		],
	});

	vi.mocked(getUsage).mockResolvedValue({ source: "cached", reports: [mk(null)] });
	const first = render(<UsageSheet open onClose={() => undefined} />);
	await screen.findAllByText("5-hour");
	const htmlNone = first.container.innerHTML;
	const divsNone = first.container.querySelectorAll("div").length;
	const spansNone = first.container.querySelectorAll("span").length;
	const baseBarsA11y = Array.from(first.container.querySelectorAll('[role="progressbar"]')).map((el) => el.getAttribute("aria-valuetext"));
	first.unmount();
	cleanup();

	vi.mocked(getUsage).mockResolvedValue({ source: "cached", reports: [mk(runout({ surface: false, will_exhaust_before_reset: false }))] });
	const second = render(<UsageSheet open onClose={() => undefined} />);
	await screen.findAllByText("5-hour");
	expect(second.container.querySelectorAll("[data-runout-hint]").length).toBe(0);
	const norm = (h: string) => h.replace(/_r_\d+_/g, "_r_ID_");
	expect(norm(second.container.innerHTML)).toBe(norm(htmlNone));
	expect(second.container.querySelectorAll("div").length).toBe(divsNone);
	expect(second.container.querySelectorAll("span").length).toBe(spansNone);
	const secondBarsA11y = Array.from(second.container.querySelectorAll('[role="progressbar"]')).map((el) => el.getAttribute("aria-valuetext"));
	expect(secondBarsA11y).toEqual(baseBarsA11y);
	for (const el of second.container.querySelectorAll('[title]')) {
		expect(el.getAttribute("title")).not.toBe(BUNDLED_OWNED["relay.usage_runout"]["en"]["relay.usage_runout.runout_hint_title"]);
	}
});

it("risk window renders only the run-out hint in meta span, title on hint itself, and a11y on progressbar", async () => {
	const now = Date.now();
	const five = limit({ id: "anthropic:5h", quota_runout: runout({ as_of_ms: now, runout_at_ms: now + 9_600_000 }) });
	const week = limit({ id: "anthropic:7d", window: "7d", resets_at_ms: now + 3 * 86_400_000, quota_runout: null });

	vi.mocked(getUsage).mockResolvedValue({ source: "cached", reports: [report({ limits: [five, week] })] });
	const riskRender = render(<UsageSheet open onClose={() => undefined} />);
	const hints = await vi.waitFor(() => {
		const found = riskRender.container.querySelectorAll<HTMLElement>("[data-runout-hint]");
		expect(found.length).toBe(1);
		return found;
	});
	const firstHint = hints[0]!;
	// D3 + D4: 'out in ~' only — NO 'Within limit' or ' · ' prefix inside hint or meta span.
	expect(firstHint.textContent).toBe("out in ~\u20682h 40m\u2069");
	expect(firstHint.textContent).not.toContain("Within limit");
	expect(firstHint.textContent).not.toContain("·");
	expect(firstHint.parentElement?.textContent).toBe(firstHint.textContent);
	// D5: title sits directly on [data-runout-hint] itself.
	expect(firstHint.getAttribute("title")).toBe("Projected time until quota runs out at current burn rate, not the reset time");
	// Never use dir="auto" on hint or ancestors inside meta span (scrambles RTL units).
	expect(firstHint.getAttribute("dir")).toBeNull();
	expect(firstHint.parentElement?.getAttribute("dir")).toBeNull();

	const fiveRoot = limitRowRoot(screen.getByText("5-hour"));
	expect(fiveRoot.contains(firstHint)).toBe(true);
	// Tone is still spoken on the bar's aria-valuetext alongside run-out.
	const fiveBar = fiveRoot.querySelector('[role="progressbar"]');
	const fiveA11y = fiveBar?.getAttribute("aria-valuetext") ?? "";
	expect(fiveA11y).toContain("Within limit");
	expect(fiveA11y.endsWith(", " + firstHint.textContent)).toBe(true);
	expect(fiveA11y.startsWith("5-hour:")).toBe(true);
	// Non-risk 7-day sibling keeps tone in meta span, no title, unchanged a11y and outerHTML.
	const weekRoot = limitRowRoot(screen.getByText("7-day"));
	expect(weekRoot.textContent).not.toContain("out in ~");
	expect(weekRoot.querySelector("[data-runout-hint]")).toBeNull();
	const weekMetaSpan = Array.from(weekRoot.querySelectorAll("span")).find((s) => s.textContent === "Within limit");
	expect(weekMetaSpan).toBeTruthy();
	expect(weekMetaSpan!.getAttribute("title")).toBeNull();
	const riskDivs = riskRender.container.querySelectorAll("div").length;
	const riskSpans = riskRender.container.querySelectorAll("span").length;
	const riskWeekA11y = weekRoot.querySelector('[role="progressbar"]')?.getAttribute("aria-valuetext");
	riskRender.unmount();
	cleanup();

	vi.mocked(getUsage).mockResolvedValue({ source: "cached", reports: [report({ limits: [limit({ id: "anthropic:5h", quota_runout: null }), limit({ id: "anthropic:7d", window: "7d", resets_at_ms: now + 3 * 86_400_000, quota_runout: null })] })] });
	const baseRender = render(<UsageSheet open onClose={() => undefined} />);
	await screen.findByText("5-hour");
	expect(baseRender.container.querySelectorAll("div").length).toBe(riskDivs);
	expect(baseRender.container.querySelectorAll("span").length).toBe(riskSpans - 1);
	const baseWeekHtml = limitRowRoot(screen.getByText("7-day")).outerHTML;
	expect(baseWeekHtml).toBe(weekRoot.outerHTML);
	expect(limitRowRoot(screen.getByText("7-day")).querySelector('[role="progressbar"]')?.getAttribute("aria-valuetext")).toBe(riskWeekA11y);
});

it("D6: RTL locale with English run-out fallback isolates localized duration value in FSI/PDI", async () => {
	// All owned namespaces have Arabic (so uiLocale = ar, relay.shell units are Arabic),
	// while relay.usage_runout is registered ONLY in English -> partial-locale fallback.
	context.backendLocale = "ar";
	context.uiLocale = "ar";
	context.direction = "rtl";
	for (const [namespace, locales] of Object.entries(BUNDLED_AR)) {
		if (namespace === "relay.usage_runout") continue;
			for (const [locale, messages] of Object.entries(locales)) {
			messageRuntime.registerBundle(namespace, locale, messages);
		}
	}
	// selectEnglish() already registered ar relay.usage_runout from BUNDLED_OWNED;
	// an empty ar map makes sourceFor fall back per key to en while relay.shell
	// stays Arabic above, so this still exercises English partial-locale fallback.
	messageRuntime.registerBundle("relay.usage_runout", "ar", {});
	expect(context.uiLocale).toBe("ar");

	const now = Date.now();
	// 1h 5m -> durationValue in Arabic uses 'س' and 'د'.
	vi.mocked(getUsage).mockResolvedValue({
		source: "cached",
		reports: [report({ limits: [limit({ quota_runout: runout({ as_of_ms: now, runout_at_ms: now + 65 * 60_000 }) })] })],
	});
	const r = render(<UsageSheet open onClose={() => undefined} />);
	const hint = await vi.waitFor(() => {
		const el = r.container.querySelector<HTMLElement>("[data-runout-hint]");
		expect(el).toBeTruthy();
		return el!;
	});
	// Whole {value} wrapped in FSI/PDI: '~' immediately precedes FSI, digits/unit adjacency kept.
	const text = hint.textContent ?? "";
	expect(text.startsWith("out in ~\u2068")).toBe(true);
	expect(text.endsWith("\u2069")).toBe(true);
	const isolated = text.slice("out in ~\u2068".length, -"\u2069".length);
	expect(isolated).toContain("\u0633"); // Arabic hour unit inside isolate
	expect(isolated).toContain("\u062f"); // Arabic minute unit inside isolate
	expect(hint.getAttribute("dir")).toBeNull();
	expect(hint.parentElement?.getAttribute("dir")).toBeNull();
});

it("depleted or stale cached run-out estimates add zero text", async () => {
	vi.mocked(getUsage).mockResolvedValue({
		source: "cached",
		reports: [report({ limits: [limit({ quota_runout: runout({ depleted: true, surface: false, will_exhaust_before_reset: false, runout_at_ms: null }) })] })],
	});
	const dep = render(<UsageSheet open onClose={() => undefined} />);
	await screen.findByText("5-hour");
	expect(dep.container.querySelectorAll("[data-runout-hint]").length).toBe(0);
	dep.unmount();
	cleanup();

	vi.mocked(getUsage).mockResolvedValue({
		source: "cached",
		reports: [report({ limits: [limit({ quota_runout: runout({ as_of_ms: Date.now() - RUNOUT_MAX_AGE_MS - 60_000 }) })] })],
	});
	const stale = render(<UsageSheet open onClose={() => undefined} />);
	await screen.findByText("5-hour");
	expect(stale.container.querySelectorAll("[data-runout-hint]").length).toBe(0);
});
