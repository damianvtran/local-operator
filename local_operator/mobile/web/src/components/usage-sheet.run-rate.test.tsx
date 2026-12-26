// @vitest-environment happy-dom
import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { getUsage, type PhoneUsageLimit, type PhoneUsageReport } from "../api";
import { BUNDLED_OWNED } from "../i18n/bundled.gen";
import { messageRuntime } from "../store";
import { UsageSheet } from "./usage-sheet";
import { buildUsageModel, spendRunRate } from "./usage-sheet.model";

vi.mock("../api", async () => {
	const actual = await vi.importActual<typeof import("../api")>("../api");
	return {
		...actual,
		getUsage: vi.fn(),
		refreshUsage: vi.fn(() => new Promise(() => undefined)),
		resetUsage: vi.fn(),
	};
});

const limit = (over: Partial<PhoneUsageLimit> = {}): PhoneUsageLimit => ({
	amount: { used: null, limit: null, remaining: null, used_fraction: 0.2, unit: "percent" },
	paid_fallback: false, available: null, unlimited: false, supersedes_tiers: false,
	family_cap: false, shared: true, window: "5h", family: "unknown",
	resets_at_ms: null, payable: false, exhausted: false, ...over,
});
const report = (over: Partial<PhoneUsageReport> = {}): PhoneUsageReport => ({
	provider: "openrouter", unavailable: false, fetched_at: 1, limits: [limit()], ...over,
});

beforeEach(() => {
	messageRuntime.registerBundle("relay.shell", "en", BUNDLED_OWNED["relay.shell"].en);
});
afterEach(() => {
	cleanup();
	vi.resetAllMocks();
});

it("model derives runRate only from finite non-negative key/account values", () => {
	const rr = { daily_usd: 12.5, monthly_usd: 375, scope: "key" };
	expect(spendRunRate(report({ spend_run_rate: rr }))).toEqual({ dailyUsd: 12.5, monthlyUsd: 375, scope: "key" });
	const model = buildUsageModel([report({ spend_run_rate: rr })], new Intl.Collator("en"));
	expect(model[0]?.accounts[0]?.runRate).toEqual({ dailyUsd: 12.5, monthlyUsd: 375, scope: "key" });

	for (const bad of [
		null,
		undefined,
		{ daily_usd: Number.NaN, monthly_usd: 10, scope: "key" },
		{ daily_usd: Number.POSITIVE_INFINITY, monthly_usd: 10, scope: "key" },
		{ daily_usd: -0.5, monthly_usd: 10, scope: "key" },
		{ daily_usd: 1, monthly_usd: -1, scope: "key" },
		{ daily_usd: 1, monthly_usd: 2, scope: "org" },
	]) {
		expect(spendRunRate(report({ spend_run_rate: bad as never }))).toBeNull();
	}
});

it("model hides runRate when usage numbers are hidden and never alters binding/tallies", () => {
	const rr = { daily_usd: 50, monthly_usd: 1500, scope: "account" };
	expect(spendRunRate(report({ spend_run_rate: rr, unavailable: true, state: "unavailable" }))).toBeNull();
	expect(spendRunRate(report({ spend_run_rate: rr, state: "reauth_required", credential_invalid: true }))).toBeNull();
	expect(spendRunRate(report({ spend_run_rate: rr, state: "partial", limits: [limit({ tone: "exhausted", exhausted: true })] }))).not.toBeNull();

	const base = buildUsageModel([report({ provider: "radient", limits: [limit({ tone: "warning" })] })], new Intl.Collator("en"));
	const withRr = buildUsageModel([report({ provider: "radient", limits: [limit({ tone: "warning" })], spend_run_rate: rr })], new Intl.Collator("en"));
	expect(withRr[0]?.attention).toBe(base[0]?.attention);
	expect(withRr[0]?.accounts[0]?.binding).toEqual(base[0]?.accounts[0]?.binding);
	expect(withRr[0]?.accounts[0]?.rows).toEqual(base[0]?.accounts[0]?.rows);
});

it("renders localized Daily and Monthly run rate rows, USD amounts, and scope caption", async () => {
	vi.mocked(getUsage).mockResolvedValue({
		source: "cached",
		reports: [
			report({
				provider: "radient",
				provider_name: "Radient",
				limits: [limit({
					window: "lifetime",
					amount: { used: 40, limit: null, remaining: null, used_fraction: null, unit: "usd" },
					label: "Your spend",
				})],
				spend_run_rate: { daily_usd: 12.5, monthly_usd: 375, scope: "account" },
			}),
		],
	});
	render(<UsageSheet open onClose={() => undefined} />);
	expect(await screen.findByText("Daily run rate")).toBeTruthy();
	expect(screen.getByText("Monthly run rate")).toBeTruthy();
	expect(screen.getByText("12.50 USD/day")).toBeTruthy();
	expect(screen.getByText("375.00 USD/mo")).toBeTruthy();
	expect(screen.getByText("Estimated from recent account spend.")).toBeTruthy();
	expect(screen.getByText("Your spend")).toBeTruthy();
});

it("formats phone run rates with explicit /day and /mo velocity suffixes and exact cents", async () => {
	// Real ICU messageformat runtime interpolation of the new templates.
	expect(messageRuntime.t("relay.shell.usage.run_rate_per_day_amount", { amount: "14.25 USD" })).toBe("14.25 USD/day");
	expect(messageRuntime.t("relay.shell.usage.run_rate_per_month_amount", { amount: "427.50 USD" })).toBe("427.50 USD/mo");

	for (const [daily, monthly, expectedDay, expectedMo] of [
		[14.2534, 427.5012, "14.25 USD/day", "427.50 USD/mo"],
		[5.1234567, 12.345678, "5.12 USD/day", "12.35 USD/mo"],
		[1234.5678, 37037.0389, "1234.57 USD/day", "37037.04 USD/mo"],
	] as const) {
		vi.mocked(getUsage).mockResolvedValue({
			source: "cached",
			reports: [report({
				provider: "radient",
				limits: [limit({ window: "lifetime", label: "Key spend" })],
				spend_run_rate: { daily_usd: daily, monthly_usd: monthly, scope: "key" },
			})],
		});
		const { unmount } = render(<UsageSheet open onClose={() => undefined} />);
		expect(await screen.findByText(expectedDay)).toBeTruthy();
		expect(screen.getByText(expectedMo)).toBeTruthy();
		unmount();
	}
});

it("renders Radient spend period detail as a quiet full-width secondary line and wraps long text", async () => {
	const detailText = "$45.00 last 30 days · $4.50 last 24h · $30.10 last 7 days";
	vi.mocked(getUsage).mockResolvedValue({
		source: "cached",
		reports: [
			report({
				provider: "radient",
				provider_name: "Radient",
				limits: [
					limit({
						window: "unknown",
						label: "Key spend",
						detail: detailText,
						amount: { used: 3596, limit: null, remaining: null, used_fraction: null, unit: "usd" },
					}),
					limit({
						window: "unknown",
						label: "Long detail",
						detail: "Long preformatted composition detail ".repeat(20).trim(),
						amount: { used: 1, limit: null, remaining: null, used_fraction: null, unit: "usd" },
					}),
					limit({
						window: "unknown",
						label: "No detail row",
						detail: null,
						amount: { used: 2, limit: null, remaining: null, used_fraction: null, unit: "usd" },
					}),
				],
			}),
		],
	});
	render(<UsageSheet open onClose={() => undefined} />);
	const detailEl = await screen.findByText(detailText);
	expect(screen.getByText("Key spend")).toBeTruthy();
	expect(screen.getByText(/3,596/)).toBeTruthy();

	// Quiet secondary line below the main label/bar row, outside its flex row so it
	// never squeezes label or amount columns and wraps instead of overflowing narrow widths.
	const detailTag = detailEl.tagName.toLowerCase();
	expect(detailTag).toBe("p");
	expect(detailEl.className).toContain("text-meta");
	expect(detailEl.className).toContain("text-ink-dim");
	expect(detailEl.className).toContain("min-w-0");
	expect(detailEl.className).toContain("break-words");
	expect(detailEl.className).not.toContain("whitespace-nowrap");
	const mainRow = detailEl.parentElement?.querySelector(":scope > div.flex.items-baseline, :scope > div.flex");
	expect(mainRow).toBeTruthy();
	expect(detailEl.parentElement?.className).toContain("flex-col");

	const longEl = screen.getByText(/Long preformatted composition detail/);
	expect(longEl.className).toContain("break-words");
	expect(screen.getByText("No detail row")).toBeTruthy();
	expect(screen.queryByText("undefined")).toBeNull();
});

it("renders key scope caption and omits footer when run rate is missing or malformed", async () => {
	vi.mocked(getUsage).mockResolvedValue({
		source: "cached",
		reports: [
			report({
				provider: "radient",
				limits: [limit({ window: "lifetime", label: "Key spend", amount: { used: 10, limit: null, remaining: null, used_fraction: null, unit: "usd" } })],
				spend_run_rate: { daily_usd: 3, monthly_usd: 90, scope: "key" },
			}),
		],
	});
	render(<UsageSheet open onClose={() => undefined} />);
	expect(await screen.findByText("Estimated from recent spend on this API key.")).toBeTruthy();
	cleanup();

	vi.mocked(getUsage).mockResolvedValue({ source: "cached", reports: [report({ spend_run_rate: null })] });
	render(<UsageSheet open onClose={() => undefined} />);
	expect(await screen.findByText("OpenAI", { exact: false }).catch(() => null)).toBeNull();
	expect(screen.queryByText("Daily run rate")).toBeNull();
	expect(screen.queryByText("Monthly run rate")).toBeNull();
});

it("omits run rate when report state is unavailable", async () => {
	vi.mocked(getUsage).mockResolvedValue({
		source: "cached",
		reports: [report({ state: "unavailable", unavailable: true, spend_run_rate: { daily_usd: 9, monthly_usd: 270, scope: "key" } })],
	});
	render(<UsageSheet open onClose={() => undefined} />);
	await screen.findByText("Last known usage; current usage unavailable.");
	expect(screen.queryByText("Daily run rate")).toBeNull();
});
