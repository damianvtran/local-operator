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
	id: "test:limit",
	amount: { used: null, limit: null, remaining: null, used_fraction: 0.2, unit: "percent" },
	paid_fallback: false, available: null, unlimited: false, supersedes_tiers: false,
	family_cap: false, shared: true, window: "5h", family: "unknown",
	resets_at_ms: null, payable: false, exhausted: false, ...over,
});
const report = (over: Partial<PhoneUsageReport> = {}): PhoneUsageReport => ({
	provider: "openrouter", unavailable: false, fetched_at: 1, limits: [limit()], ...over,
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

it("renders one-line SpendRunRateRow inside anchor LimitRow after detail with sr-only hint", async () => {
	const detailText = "$4.50 last 24h · $30.10 last 7d · $45.00 last 30d";
	vi.mocked(getUsage).mockResolvedValue({
		source: "cached",
		reports: [
			report({
				provider: "radient",
				provider_name: "Radient",
				limits: [
					limit({
						id: "radient:user-spend",
						window: "lifetime",
						amount: { used: 30, limit: null, remaining: null, used_fraction: null, unit: "usd" },
						label: "Your spend",
						detail: detailText,
					}),
					limit({
						id: "radient:balance",
						window: "lifetime",
						amount: { used: null, limit: null, remaining: 100, used_fraction: null, unit: "usd" },
						label: "Credit balance (USD)",
					}),
				],
				spend_run_rate: { daily_usd: 12.5, monthly_usd: 375, scope: "account" },
			}),
		],
	});
	const { container } = render(<UsageSheet open onClose={() => undefined} />);
	const dayEl = await screen.findByText("$12.50/day");
	const moEl = screen.getByText("$375.00/mo");

	// Both values share ONE horizontal lane (not two stacked rows).
	const lane = dayEl.closest("[data-run-rate]") as HTMLElement;
	expect(lane).toBeTruthy();
	expect(moEl.closest("[data-run-rate]")).toBe(lane);
	expect(container.querySelectorAll("[data-run-rate]").length).toBe(1);
	expect(lane.getAttribute("role")).toBe("group");
	expect(lane.getAttribute("aria-label")).toBe("Daily run rate");
	for (const cls of ["flex", "flex-wrap", "min-w-0", "items-baseline", "justify-between"]) {
		expect(lane.className).toContain(cls);
	}

	// Label and figure styling follow the meta/mono token contract and never crush label.
	const labelEl = screen.getByText("Daily run rate");
	expect(labelEl.parentElement).toBe(lane);
	for (const cls of ["min-w-0", "text-meta", "text-ink-muted"]) {
		expect(labelEl.className).toContain(cls);
	}
	expect(labelEl.className).not.toContain("truncate");
	const figuresEl = dayEl.parentElement as HTMLElement;
	expect(figuresEl).toBe(moEl.parentElement);
	for (const cls of ["whitespace-nowrap", "font-mono", "text-mono-sm", "tabular-nums", "ms-auto"]) {
		expect(figuresEl.className).toContain(cls);
	}
	expect(dayEl.className).toContain("text-ink-muted");
	expect(moEl.className).toContain("text-ink-dim");

	// No visible scope <p> and no separate Monthly run rate row / footer section.
	expect(screen.queryByText("Monthly run rate")).toBeNull();
	const scopeNodes = screen.getAllByText("Estimated from recent account spend.");
	expect(scopeNodes.length).toBe(1);
	expect(scopeNodes[0].tagName).toBe("SPAN");
	expect(scopeNodes[0].classList.contains("sr-only")).toBe(true);
	expect(lane.querySelector(".sr-only")).toBe(scopeNodes[0]);
	// Attached directly inside a LimitRow <div>, never wrapped in a footer <section> or <p>.
	expect(lane.parentElement?.tagName).toBe("DIV");
	expect(lane.closest("p")).toBeNull();

	// Rendered as the LAST child of the anchor LimitRow, right after detail <p>,
	// and BEFORE the next meter row (Credit balance) in DOM order.
	const detailEl = screen.getByText(detailText);
	expect(detailEl.tagName).toBe("P");
	const root = limitRowRoot(screen.getByText("Your spend"));
	expect(detailEl.parentElement).toBe(root);
	expect(lane.parentElement).toBe(root);
	expect(lane.parentElement?.lastElementChild).toBe(lane);
	expect(detailEl.compareDocumentPosition(lane) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
	expect(lane.compareDocumentPosition(screen.getByText("Credit balance (USD)")) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
});

it("formats phone run rates with explicit /day and /mo velocity suffixes and exact cents", async () => {
	// Real ICU messageformat runtime interpolation of the new templates.
	expect(messageRuntime.t("relay.shell.usage.run_rate_per_day_amount", { amount: "14.25 USD" })).toBe("14.25 USD/day");
	expect(messageRuntime.t("relay.shell.usage.run_rate_per_month_amount", { amount: "427.50 USD" })).toBe("427.50 USD/mo");

	for (const [daily, monthly, expectedDay, expectedMo] of [
		[14.2534, 427.5012, "$14.25/day", "$427.50/mo"],
		[5.1234567, 12.345678, "$5.12/day", "$12.35/mo"],
		[1234.5678, 37037.0389, "$1,234.57/day", "$37,037.04/mo"],
	] as const) {
		vi.mocked(getUsage).mockResolvedValue({
			source: "cached",
			reports: [report({
				provider: "radient",
				limits: [limit({ id: "radient:key-spend", window: "lifetime", label: "Key spend" })],
				spend_run_rate: { daily_usd: daily, monthly_usd: monthly, scope: "key" },
			})],
		});
		const { unmount } = render(<UsageSheet open onClose={() => undefined} />);
		const dayEl = await screen.findByText(expectedDay);
		const moEl = screen.getByText(expectedMo);
		expect(dayEl.closest("[data-run-rate]")).toBe(moEl.closest("[data-run-rate]"));
		const lane = dayEl.closest("[data-run-rate]") as HTMLElement;
		const hint = lane.querySelector(".sr-only");
		expect(hint?.textContent).toBe("Estimated from recent spend on this API key.");
		unmount();
	}
});

it("chooses anchor by limit.id never label, and draws one fallback lane after rows when unmatched", async () => {
	vi.mocked(getUsage).mockResolvedValue({
		source: "cached",
		reports: [
			report({
				provider: "radient",
				limits: [
					limit({ id: "custom:decoy", window: "lifetime", label: "Key spend", detail: null }),
					limit({
						id: "radient:key-spend",
						window: "lifetime",
						label: "Clé API dépenses",
						detail: "$1.00 last 24h · $7.00 last 7d · $30.00 last 30d",
					}),
				],
				spend_run_rate: { daily_usd: 3, monthly_usd: 90, scope: "key" },
			}),
		],
	});
	const first = render(<UsageSheet open onClose={() => undefined} />);
	const dayEl = await screen.findByText("$3.00/day");
	const lane = dayEl.closest("[data-run-rate]") as HTMLElement;
	const decoyRoot = limitRowRoot(screen.getByText("Key spend"));
	const realRoot = limitRowRoot(screen.getByText("Clé API dépenses"));
	expect(lane.parentElement).toBe(realRoot);
	expect(lane.parentElement).not.toBe(decoyRoot);
	first.unmount();
	cleanup();

	// No matching id and no detail fallback -> one fallback lane after the rows.
	vi.mocked(getUsage).mockResolvedValue({
		source: "cached",
		reports: [
			report({
				provider: "radient",
				limits: [limit({ id: "vendor:custom-only", window: "lifetime", label: "Key spend" })],
				spend_run_rate: { daily_usd: 3, monthly_usd: 90, scope: "key" },
			}),
		],
	});
	const second = render(<UsageSheet open onClose={() => undefined} />);
	const fbDay = await screen.findByText("$3.00/day");
	const fbLane = fbDay.closest("[data-run-rate]") as HTMLElement;
	const fbRoot = limitRowRoot(screen.getByText("Key spend"));
	expect(second.container.querySelectorAll("[data-run-rate]").length).toBe(1);
	expect(screen.getAllByText("Daily run rate").length).toBe(1);
	expect(fbLane.parentElement).not.toBe(fbRoot);
	expect(fbLane.parentElement).toBe(fbRoot.parentElement); // sibling inside card flow, after rows
	expect(fbRoot.compareDocumentPosition(fbLane) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
});

it("renders Radient spend period detail as a quiet full-width secondary line and wraps long text", async () => {
	const detailText = "$4.50 last 24h · $30.10 last 7d · $45.00 last 30d";
	vi.mocked(getUsage).mockResolvedValue({
		source: "cached",
		reports: [
			report({
				provider: "radient",
				provider_name: "Radient",
				limits: [
					limit({
						id: "radient:key-spend",
						window: "unknown",
						label: "Key spend",
						detail: detailText,
						amount: { used: 3596, limit: null, remaining: null, used_fraction: null, unit: "usd" },
					}),
					limit({
						id: "radient:long",
						window: "unknown",
						label: "Long detail",
						detail: "Long preformatted composition detail ".repeat(20).trim(),
						amount: { used: 1, limit: null, remaining: null, used_fraction: null, unit: "usd" },
					}),
					limit({
						id: "radient:none",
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

it("renders key scope sr-only hint inside key spend row and omits lane when run rate is missing or malformed", async () => {
	vi.mocked(getUsage).mockResolvedValue({
		source: "cached",
		reports: [
			report({
				provider: "radient",
				limits: [limit({ id: "radient:key-spend", window: "lifetime", label: "Key spend", amount: { used: 10, limit: null, remaining: null, used_fraction: null, unit: "usd" } })],
				spend_run_rate: { daily_usd: 3, monthly_usd: 90, scope: "key" },
			}),
		],
	});
	render(<UsageSheet open onClose={() => undefined} />);
	const hint = await screen.findByText("Estimated from recent spend on this API key.");
	expect(hint.classList.contains("sr-only")).toBe(true);
	expect(hint.tagName).toBe("SPAN");
	expect(hint.closest("[data-run-rate]")).toBeTruthy();
	cleanup();

	vi.mocked(getUsage).mockResolvedValue({ source: "cached", reports: [report({ spend_run_rate: null })] });
	const { container } = render(<UsageSheet open onClose={() => undefined} />);
	expect(screen.queryByText("Daily run rate")).toBeNull();
	expect(container.querySelector("[data-run-rate]")).toBeNull();
});

it("omits run rate when report state is unavailable", async () => {
	vi.mocked(getUsage).mockResolvedValue({
		source: "cached",
		reports: [report({ state: "unavailable", unavailable: true, spend_run_rate: { daily_usd: 9, monthly_usd: 270, scope: "key" } })],
	});
	const { container } = render(<UsageSheet open onClose={() => undefined} />);
	await screen.findByText("Last known usage; current usage unavailable.");
	expect(screen.queryByText("Daily run rate")).toBeNull();
	expect(container.querySelector("[data-run-rate]")).toBeNull();
});

it("wraps narrow lanes instead of truncating label and uses narrowSymbol currency with no unit_usd word", async () => {
	vi.mocked(getUsage).mockResolvedValue({
		source: "cached",
		reports: [report({
			provider: "openai",
			limits: [limit({ id: "openai:key-spend", window: "lifetime", label: "API key spend" })],
			spend_run_rate: { daily_usd: 412.18, monthly_usd: 12365.4, scope: "key" },
		})],
	});
	render(<UsageSheet open onClose={() => undefined} />);
	const day = await screen.findByText("$412.18/day");
	const lane = day.closest("[data-run-rate]") as HTMLElement;
	expect(lane.textContent).toBeTruthy();
	expect(lane.textContent).not.toContain("USD/day");
	expect(lane.textContent).not.toContain("دولار");
	const label = screen.getByTestId("run-rate-label");
	const amounts = screen.getByTestId("run-rate-amounts");
	expect(label.parentElement).toBe(lane);
	expect(label.className).not.toContain("truncate");
	expect(label.className).toContain("min-w-0");
	expect(lane.className).toContain("flex-wrap");
	expect(amounts.className).toContain("whitespace-nowrap");
	expect(amounts.textContent).toContain("$412.18/day");
	expect(amounts.textContent).toContain("$12,365.40/mo");
});

it("renders Arabic narrowSymbol amounts without the long currency word and keeps non-truncating label", async () => {
	const arCompact = new Intl.NumberFormat("ar", {
		style: "currency", currency: "USD", currencyDisplay: "narrowSymbol",
		minimumFractionDigits: 2, maximumFractionDigits: 2,
	}).format(412.18);
	expect(arCompact).not.toContain("دولار");
	// Simulate Arabic narrow-symbol formatting on an Arabic-locale lane by
	// rendering the real lane and checking wrap-safe classes regardless of locale.
	vi.mocked(getUsage).mockResolvedValue({
		source: "cached",
		reports: [report({
			provider: "openai",
			limits: [limit({ id: "google-vertex:key-spend", window: "lifetime", label: "إنفاق المفتاح" })],
			spend_run_rate: { daily_usd: 412.18, monthly_usd: 12365.4, scope: "key" },
		})],
	});
	render(<UsageSheet open onClose={() => undefined} />);
	const lane = (await screen.findByText("$412.18/day")).closest("[data-run-rate]") as HTMLElement;
	expect(lane.className).toContain("flex-wrap");
	expect(screen.getByTestId("run-rate-label").className).not.toContain("truncate");
	// With *:key-spend id the lane is attached INSIDE the anchor LimitRow.
	expect(lane.parentElement).toBe(limitRowRoot(screen.getByText("إنفاق المفتاح")));
});
