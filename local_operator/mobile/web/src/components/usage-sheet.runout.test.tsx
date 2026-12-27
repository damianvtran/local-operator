// @vitest-environment happy-dom
import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { getUsage, type PhoneQuotaRunout, type PhoneUsageLimit, type PhoneUsageReport } from "../api";
import { BUNDLED_OWNED } from "../i18n/bundled.gen";
import { messageRuntime } from "../store";
import { UsageSheet } from "./usage-sheet";
import { quotaRunoutRemainingMs, RUNOUT_MAX_AGE_MS } from "./usage-sheet.model";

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

beforeEach(() => {
	messageRuntime.registerBundle("relay.shell", "en", BUNDLED_OWNED["relay.shell"].en);
	messageRuntime.registerBundle("relay.usage_runout", "en", BUNDLED_OWNED["relay.usage_runout" as keyof typeof BUNDLED_OWNED].en);
});
afterEach(() => {
	cleanup();
	vi.resetAllMocks();
});

it("model quotaRunoutRemainingMs obeys backend surface flag, freshness, degraded and validity gates", () => {
	const now = Date.now();
	const good = limit({ quota_runout: runout({ as_of_ms: now, runout_at_ms: now + 9_600_000 }) });
	expect(quotaRunoutRemainingMs(good, now)).toBe(9_600_000);
	// Never derive from burn_per_hour or eta_seconds when surface is false:
	expect(quotaRunoutRemainingMs(limit({ quota_runout: runout({ surface: false, will_exhaust_before_reset: true }) }), now)).toBeNull();
	expect(quotaRunoutRemainingMs(limit({ quota_runout: runout({ will_exhaust_before_reset: false, surface: true }) }), now)).not.toBeNull();
	expect(quotaRunoutRemainingMs(limit({ quota_runout: runout({ depleted: true }) }), now)).toBeNull();
	expect(quotaRunoutRemainingMs(good, now, true)).toBeNull(); // degraded numbers
	expect(quotaRunoutRemainingMs(limit({ paid_fallback: true, quota_runout: good.quota_runout }), now)).toBeNull();
	expect(quotaRunoutRemainingMs(limit({ unlimited: true, quota_runout: good.quota_runout }), now)).toBeNull();
	expect(quotaRunoutRemainingMs(limit({ quota_runout: runout({ as_of_ms: now - RUNOUT_MAX_AGE_MS - 1 }) }), now)).toBeNull();
	expect(quotaRunoutRemainingMs(limit({ quota_runout: runout({ runout_at_ms: null }) }), now)).toBeNull();
	expect(quotaRunoutRemainingMs(limit({ quota_runout: runout({ runout_at_ms: Number.NaN }) }), now)).toBeNull();
	expect(quotaRunoutRemainingMs(limit({ quota_runout: null }), now)).toBeNull();
	expect(quotaRunoutRemainingMs(limit({}), now)).toBeNull();
});

it("non-risk rows render identical DOM with no hint, no extra nodes and no extra blocks", async () => {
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
	first.unmount();
	cleanup();

	vi.mocked(getUsage).mockResolvedValue({ source: "cached", reports: [mk(runout({ surface: false, will_exhaust_before_reset: false }))] });
	const second = render(<UsageSheet open onClose={() => undefined} />);
	await screen.findAllByText("5-hour");
	expect(second.container.querySelectorAll("[data-runout-hint]").length).toBe(0);
	// React useId increments across mounts; compare DOM with generated ids normalized.
	const norm = (h: string) => h.replace(/_r_\d+_/g, "_r_ID_");
	expect(norm(second.container.innerHTML)).toBe(norm(htmlNone));
	expect(second.container.querySelectorAll("div").length).toBe(divsNone);
	expect(second.container.querySelectorAll("span").length).toBe(spansNone);
});

it("risk window renders one tiny inline hint on its existing meta span with zero extra div blocks", async () => {
	const now = Date.now();
	const five = limit({ id: "anthropic:5h", quota_runout: runout({ as_of_ms: now, runout_at_ms: now + 9_600_000 }) });
	const week = limit({ id: "anthropic:7d", window: "7d", resets_at_ms: now + 3 * 86_400_000, quota_runout: null });

	vi.mocked(getUsage).mockResolvedValue({ source: "cached", reports: [report({ limits: [five, week] })] });
	const riskRender = render(<UsageSheet open onClose={() => undefined} />);
	const hints = await vi.waitFor(() => {
		const found = riskRender.container.querySelectorAll("[data-runout-hint]");
		expect(found.length).toBe(1);
		return found;
	});
	const firstHint = hints[0];
	expect(firstHint).toBeTruthy();
	expect(firstHint!.textContent).toContain("run-out ~");
	expect(firstHint!.textContent).toContain("2h");
	// Tooltip explains projected run-out vs reset without adding a visible line
	expect(firstHint!.parentElement?.getAttribute("title")).toContain("not reset");
	// Hint lives inside the existing tone span of the 5-hour row's meta line:
	const fiveRoot = limitRowRoot(screen.getByText("5-hour"));
	expect(fiveRoot.contains(firstHint!)).toBe(true);
	const riskDivs = riskRender.container.querySelectorAll("div").length;
	const riskSpans = riskRender.container.querySelectorAll("span").length;
	// Non-risk 7-day row's LimitRow root contains no run-out text:
	const weekRoot = limitRowRoot(screen.getByText("7-day"));
	expect(weekRoot.textContent).not.toContain("run-out");
	riskRender.unmount();
	cleanup();

	// Compare against identical limits with quota_runout=null everywhere:
	vi.mocked(getUsage).mockResolvedValue({ source: "cached", reports: [report({ limits: [limit({ id: "anthropic:5h", quota_runout: null }), limit({ id: "anthropic:7d", window: "7d", resets_at_ms: now + 3 * 86_400_000, quota_runout: null })] })] });
	const baseRender = render(<UsageSheet open onClose={() => undefined} />);
	await screen.findByText("5-hour");
	expect(baseRender.container.querySelectorAll("div").length).toBe(riskDivs); // ZERO extra div elements
	expect(baseRender.container.querySelectorAll("span").length).toBe(riskSpans - 1); // only the inner inline span
	const baseWeekHtml = limitRowRoot(screen.getByText("7-day")).outerHTML;
	expect(baseWeekHtml).toBe(weekRoot.outerHTML); // non-risk sibling row HTML byte-identical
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
