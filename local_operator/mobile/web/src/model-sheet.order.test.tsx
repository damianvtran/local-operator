// @vitest-environment happy-dom
//
// Regression: the phone's model sheet used to group by provider in REGISTRY
// order, burying every direct route behind ~445 aggregated Radient rows (~45
// phone screens). The fix ranks from the server's `rank_rows` payload and never
// re-sorts providers alphabetically or by registry.
//
// Browse now groups rows under sticky provider headers in FIRST-SEEN server
// provider order (Map insertion order) with a non-duplicating top Recents ring;
// search stays ONE flat list in exact server rank order.
//
// THE FIXTURE'S PROVIDERS ARE INTERLEAVED ON PURPOSE, and that is load-bearing.
// With `xai, anthropic, zai, xai, …` interleaved inside the direct tier, a
// first-seen grouping reorders raw row positions (pulling later `xai` rows up
// next to the first `xai` header) while keeping provider order equal to
// first-seen order — so an alphabetical or registry sort mutant fails, and the
// direct-before-aggregated split stays intact. A provider-contiguous fixture
// additionally proves that across contiguous groups the rendered selector
// sequence equals the exact server array order.
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { getModels, sendCommand } from "./api";
import { ModelSheet } from "./components/model-sheet";
import { Sheet } from "./components/ui/sheet";
import { filterModels } from "./lib/model-filter";
import { rememberModelSelector } from "./lib/model-recents";
import ranked from "./fixtures/models.ranked.json";
import type { ModelEntry, SessionProjection } from "./types";

const models = ranked as ModelEntry[];

const AGGREGATORS = new Set(["openrouter", "radient", "radient-key"]);
const SEED_TIME = 1_760_000_000_000;

vi.mock("./api", () => ({
	getModels: vi.fn(async () => ({ models })),
	sendCommand: vi.fn(async () => ({ ok: true })),
	getDirectories: vi.fn(async () => ({ home: "/Users/x", recent: [], tmp: "" })),
	startSession: vi.fn(),
}));

const projection = {
	model_selector: "anthropic/claude-opus-5",
	effort: "high",
	effort_ladder: ["low", "medium", "high"],
} as unknown as SessionProjection;

/** Every rendered model row's selector, in DOM layout order. */
function renderedOrder(): string[] {
	return [...document.querySelectorAll("[data-model-selector]")]
		.map((el) => el.getAttribute("data-model-selector"))
		.filter((s): s is string => s !== null);
}

function firstSeenProviders(list: ModelEntry[]): string[] {
	return [...new Set(list.map((m) => m.provider))];
}

/** Expected browse order without Recents: first-seen provider groups, wire order inside each. */
function expectedGroupedOrder(list: ModelEntry[]): string[] {
	const out: string[] = [];
	for (const provider of firstSeenProviders(list)) {
		for (const m of list) {
			if (m.provider === provider) out.push(m.selector);
		}
	}
	return out;
}

function sectionGroups(): HTMLElement[] {
	return [...document.querySelectorAll<HTMLElement>('[role="group"]')];
}

function groupLabel(group: HTMLElement): string {
	return group.querySelector("h3 span")?.textContent ?? "";
}

function groupRows(group: HTMLElement): string[] {
	return [...group.querySelectorAll("[data-model-selector]")]
		.map((el) => el.getAttribute("data-model-selector"))
		.filter((s): s is string => s !== null);
}

function rowButton(selector: string): HTMLButtonElement {
	const el = document.querySelector<HTMLButtonElement>(`button[data-model-selector="${selector}"]`);
	expect(el, `row button for ${selector}`).not.toBeNull();
	return el!;
}

function makeRow(selector: string, provider: string, connected = true): ModelEntry {
	const modelId = selector.split("/").slice(1).join("/");
	return {
		selector,
		provider,
		model_id: modelId,
		name: modelId.toUpperCase(),
		label: modelId,
		connected,
		aggregated: false,
	};
}

/** Index bounds of the direct/aggregated split. */
function lastDirectIndex(order: string[]): number {
	let last = -1;
	order.forEach((s, i) => {
		if (!AGGREGATORS.has(s.split("/")[0])) last = i;
	});
	return last;
}

function firstAggregatedIndex(order: string[]): number {
	const found = order.findIndex((s: string) =>
		AGGREGATORS.has(s.split("/")[0]),
	);
	return found === -1 ? order.length : found;
}

beforeEach(() => {
	vi.clearAllMocks();
	document.body.innerHTML = "";
	localStorage.clear();
});

describe("the phone's model sheet browse layout", () => {
	it("renders seeded Recents first without duplicating models, then provider groups in first-seen server order", async () => {
		rememberModelSelector(models[2].selector, SEED_TIME);
		rememberModelSelector(models[0].selector, SEED_TIME + 1_000);
		// A stale stored selector no longer in the catalogue is ignored cleanly.
		rememberModelSelector("uninstalled/gone-model", SEED_TIME + 2_000);

		render(
			<ModelSheet
				open
				onClose={() => {}}
				pid="1"
				projection={projection}
			/>,
		);
		await screen.findByText(models[0].name);

		const groups = sectionGroups();
		const labels = groups.map(groupLabel);
		expect(labels[0]).toBe("recents");
		expect(labels.slice(1)).toEqual(firstSeenProviders(models));
		expect(labels.slice(1)).not.toEqual([...firstSeenProviders(models)].sort());

		const recentsSelectors = [models[0].selector, models[2].selector];
		expect(groupRows(groups[0])).toEqual(recentsSelectors);

		// Each provider group holds its server wire order minus promoted Recents.
		for (let i = 1; i < groups.length; i++) {
			const provider = firstSeenProviders(models)[i - 1];
			const expected = models
				.filter((m) => m.provider === provider && !recentsSelectors.includes(m.selector))
				.map((m) => m.selector);
			expect(groupRows(groups[i])).toEqual(expected);
			expect(expected.length).toBeGreaterThan(0);
		}

		// Every model renders ONCE across browse (no Recents duplication).
		const order = renderedOrder();
		expect(order).toHaveLength(models.length);
		expect(new Set(order).size).toBe(models.length);
		expect([...order].sort()).toEqual(models.map((m) => m.selector).sort());

		// Sticky, opaque headers with count badges, identical chrome on Recents & providers.
		const headings = groups.map((g) => {
			const h3 = g.querySelector("h3");
			expect(h3).not.toBeNull();
			return h3!;
		});
		for (const [index, h3] of headings.entries()) {
			expect(h3.className).toContain("sticky");
			expect(h3.className).toContain("top-0");
			expect(h3.className).toContain("bg-elevated");
			expect(groups[index].getAttribute("aria-labelledby")).toBe(h3.id);
			expect(h3.id).not.toBe("");
			const spans = h3.querySelectorAll("span");
			expect(spans[1].textContent).toBe(String(groupRows(groups[index]).length));
		}
		expect(headings[0].className).toBe(headings[1].className);

		// Recents rows carry their provider in subtitle; provider rows omit it.
		expect(rowButton(models[0].selector).textContent).toContain(models[0].provider);
		const providerOnlyRow = groups[1]
			.querySelector("[data-model-selector]")!
			.getAttribute("data-model-selector")!;
		const providerRowModel = models.find((m) => m.selector === providerOnlyRow)!;
		if (!providerRowModel.name.includes(providerRowModel.provider)) {
			expect(rowButton(providerOnlyRow).textContent).not.toContain(providerRowModel.provider);
		}

		// Current marker: ✓ and aria-current on current row, absent on others.
		const currentRow = rowButton("anthropic/claude-opus-5");
		expect(currentRow.getAttribute("aria-current")).toBe("true");
		expect(currentRow.textContent).toContain("✓");
		expect(rowButton(models[0].selector).getAttribute("aria-current")).toBeNull();

		// Scroller uses bottom-only fade; search input lives outside the scroller.
		const scroller = document.querySelector(".lo-scroll");
		expect(scroller).not.toBeNull();
		expect(scroller!.className).toContain("lo-fade-sticky-bottom");
		expect(scroller!.className).not.toContain("lo-fade-y");
		const input = screen.getByPlaceholderText("filter models");
		expect(scroller!.contains(input)).toBe(false);
	});

	it("with empty recents renders grouped selectors in first-seen provider order, equal to server order when contiguous", async () => {
		const { unmount } = render(
			<ModelSheet open onClose={() => {}} pid="1" projection={projection} />,
		);
		await screen.findByText(models[0].name);

		const order = renderedOrder();
		expect(sectionGroups().map(groupLabel)).toEqual(firstSeenProviders(models));
		expect(order).toEqual(expectedGroupedOrder(models));
		// On this deliberately interleaved fixture, grouping is NOT the identity.
		expect(order).not.toEqual(models.map((m) => m.selector));
		unmount();

		// When providers arrive contiguous from the server, grouped browse order
		// IS the exact server sequence.
		const contiguous = expectedGroupedOrder(models).map(
			(s) => models.find((m) => m.selector === s)!,
		);
		vi.mocked(getModels).mockResolvedValueOnce({ models: contiguous });
		render(<ModelSheet open onClose={() => {}} pid="1" projection={projection} />);
		await waitFor(() => expect(renderedOrder().length).toBe(contiguous.length));
		expect(renderedOrder()).toEqual(contiguous.map((m) => m.selector));
	});

	it("keeps Recents keys disjoint from a provider literally named recents", async () => {
		const custom = [makeRow("recents/model-a", "recents"), makeRow("xai/grok-4.6", "xai")];
		rememberModelSelector("xai/grok-4.6", SEED_TIME);
		vi.mocked(getModels).mockResolvedValueOnce({ models: custom });

		render(<ModelSheet open onClose={() => {}} pid="1" projection={projection} />);
		await waitFor(() => expect(renderedOrder()).toEqual(["xai/grok-4.6", "recents/model-a"]));

		const groups = sectionGroups();
		expect(groups).toHaveLength(2);
		expect(groupLabel(groups[0])).toBe("recents");
		expect(groupLabel(groups[1])).toBe("recents");
		const ids = groups.map((g) => g.getAttribute("aria-labelledby"));
		expect(new Set(ids).size).toBe(2);
	});

	it("puts every direct row ahead of every aggregated one", async () => {
		render(
			<ModelSheet
				open
				onClose={() => {}}
				pid="1"
				projection={projection}
			/>,
		);
		await screen.findByText(models[0].name);

		const order = renderedOrder();
		expect(lastDirectIndex(order)).toBeLessThan(firstAggregatedIndex(order));
	});

	it("shows the provider slug on section headers in browse and on rows in flat search", async () => {
		render(
			<ModelSheet
				open
				onClose={() => {}}
				pid="1"
				projection={projection}
			/>,
		);
		await screen.findByText(models[0].name);

		const headerLabels = sectionGroups().map(groupLabel);
		expect(headerLabels).toContain("anthropic");
		expect(headerLabels).toContain("openrouter");

		fireEvent.change(screen.getByPlaceholderText("filter models"), {
			target: { value: "claude" },
		});

		expect(sectionGroups()).toHaveLength(0);
		expect(document.querySelectorAll("h3")).toHaveLength(0);
		const order = renderedOrder();
		expect(order.length).toBeGreaterThan(0);
		expect(order).toEqual(filterModels(models, "claude").map((m) => m.selector));

		const anthropicHit = order.find((s) => s.startsWith("anthropic/"));
		expect(anthropicHit).toBeDefined();
		const row = rowButton(anthropicHit!);
		const providerSlot = row.querySelector('span[title="anthropic"]');
		expect(providerSlot?.textContent).toBe("anthropic");
		// Provider appears ONCE on a search row (right slot), never repeated in subtitle.
		expect(row.textContent!.split("anthropic")).toHaveLength(2);
	});

	it("separates sections on wrappers, bottom-anchors compact headers, and aligns 2-line subtitles", async () => {
		const connected = makeRow("xai/grok-4.6", "xai", true);
		const sibling = makeRow("openai/gpt-5", "openai", true);
		const disconnected = makeRow("anthropic/unauthed-model", "anthropic", false);
		rememberModelSelector(connected.selector, SEED_TIME);
		vi.mocked(getModels).mockResolvedValueOnce({
			models: [connected, sibling, disconnected],
		});

		render(<ModelSheet open onClose={() => {}} pid="1" projection={projection} />);
		await waitFor(() => expect(renderedOrder()).toHaveLength(3));

		const tokenList = (el: Element) =>
			(el.getAttribute("class") ?? "").split(/\s+/).filter(Boolean);

		const groups = sectionGroups();
		expect(groups).toHaveLength(3);
		expect(groupLabel(groups[0])).toBe("recents");
		for (const [index, group] of groups.entries()) {
			const classes = tokenList(group);
			if (index > 0) expect(classes).toContain("pt-4");
			else expect(classes).not.toContain("pt-4");

			const h3 = group.querySelector("h3")!;
			const h3Classes = tokenList(h3);
			for (const cls of ["sticky", "top-0", "bg-elevated", "h-8"]) {
				expect(h3Classes).toContain(cls);
			}
			expect(h3Classes.some((c) => c.startsWith("mt-"))).toBe(false);
		}

		// Recents 2-line row: provider-slug subtitle shares m.name's data-ltr axis.
		const recentBtn = rowButton(connected.selector);
		const recentClasses = tokenList(recentBtn);
		expect(recentClasses).toContain("py-1.5");
		expect(recentClasses).toContain("min-h-11");
		expect(recentClasses).toContain("scroll-mt-9");
		const recentSub = recentBtn.querySelector("span.text-meta")!;
		expect(recentSub.textContent).toBe("xai");
		expect(recentSub.hasAttribute("data-ltr")).toBe(true);

		// Single-line provider row keeps min-h-11 without extra vertical padding.
		const singleLineBtn = rowButton(sibling.selector);
		const singleClasses = tokenList(singleLineBtn);
		expect(singleClasses).toContain("min-h-11");
		expect(singleClasses).toContain("scroll-mt-9");
		expect(singleClasses).not.toContain("py-1.5");
		expect(singleLineBtn.querySelector("span.text-meta")).toBeNull();

		// Localized needs sign-in subtitle follows its own script with dir="auto".
		const unauthBtn = rowButton(disconnected.selector);
		expect(tokenList(unauthBtn)).toContain("py-1.5");
		const unauthSub = unauthBtn.querySelector("span.text-meta")!;
		expect(unauthSub.textContent).toBe("needs sign-in");
		expect(unauthSub.getAttribute("dir")).toBe("auto");
		expect(unauthSub.hasAttribute("data-ltr")).toBe(false);

		// m.name span keeps its data-ltr truncation island untouched (#3351).
		for (const btn of [recentBtn, singleLineBtn, unauthBtn]) {
			expect(btn.querySelector("span.text-body")?.hasAttribute("data-ltr")).toBe(true);
		}
	});
});

describe("filtering the sheet", () => {
	// The query a user actually types for a model both a direct provider and a
	// router can serve. Which DIRECT provider leads is not the claim (several
	// serve glm); that a router never does is.
	it.each(["glm", "opus"])(
		"leads %s with a direct route, never the router",
		async (query) => {
		render(
			<ModelSheet
				open
				onClose={() => {}}
				pid="1"
				projection={projection}
			/>,
		);
		await screen.findByText(models[0].name);

		fireEvent.change(screen.getByPlaceholderText("filter models"), {
			target: { value: query },
		});

		const order = renderedOrder();
		expect(order.length).toBeGreaterThan(0);
		expect(AGGREGATORS.has(order[0].split("/")[0])).toBe(false);
		// Every direct hit still precedes every aggregated one after filtering.
		expect(lastDirectIndex(order)).toBeLessThan(firstAggregatedIndex(order));
		// And the filter did not re-sort: what survives is a SUBSEQUENCE of the
		// server's array, which is what `Array.filter` guarantees and what a
		// client-side ranker would quietly break.
		const full = models.map((m) => m.selector);
		expect(order).toEqual(full.filter((s) => order.includes(s)));
		},
	);

	it("drops Recents and section headers when searching, even for a seeded recent", async () => {
		const recent = models.find((m) => m.name.includes("Claude")) ?? models[0];
		rememberModelSelector(recent.selector, SEED_TIME);

		render(<ModelSheet open onClose={() => {}} pid="1" projection={projection} />);
		await screen.findByText(models[0].name);
		expect(groupLabel(sectionGroups()[0])).toBe("recents");

		fireEvent.change(screen.getByPlaceholderText("filter models"), {
			target: { value: "claude" },
		});

		expect(sectionGroups()).toHaveLength(0);
		expect(document.querySelectorAll("h3")).toHaveLength(0);
		expect(screen.queryByText("recents")).toBeNull();
		expect(renderedOrder()).toEqual(filterModels(models, "claude").map((m) => m.selector));
	});
});

describe("provider-qualified queries", () => {
	// The regression these cover: the predicate was a single `includes` over
	// `` `${selector} ${name}` ``, and `selector` carries a SLASH, so the
	// provider-then-model form a user naturally types matched nothing at all.
	it.each([
		["xai grok", "xai"],
		["anthropic claude", "anthropic"],
	])("finds rows for %s and leads with the direct route", async (query, provider) => {
		render(
			<ModelSheet
				open
				onClose={() => {}}
				pid="1"
				projection={projection}
			/>,
		);
		await screen.findByText(models[0].name);

		fireEvent.change(screen.getByPlaceholderText("filter models"), {
			target: { value: query },
		});

		const order = renderedOrder();
		expect(order.length).toBeGreaterThan(0);
		expect(order[0].split("/")[0]).toBe(provider);
		expect(lastDirectIndex(order)).toBeLessThan(firstAggregatedIndex(order));
	});

	it("narrows with each token rather than widening", async () => {
		render(
			<ModelSheet
				open
				onClose={() => {}}
				pid="1"
				projection={projection}
			/>,
		);
		await screen.findByText(models[0].name);

		const input = screen.getByPlaceholderText("filter models");
		fireEvent.change(input, { target: { value: "claude" } });
		const broad = renderedOrder().length;
		fireEvent.change(input, { target: { value: "claude opus" } });
		const narrow = renderedOrder().length;

		expect(narrow).toBeGreaterThan(0);
		expect(narrow).toBeLessThan(broad);
	});
});

describe("the model row's text", () => {
	// Aggregated rows render `name` (the daemon's human listing name), never
	// `label` (which is the raw selector parity contract on reseller rows).
	it("shows an aggregated row's human name, not its slug", async () => {
		const aggregated = models.find((m) => m.aggregated);
		expect(aggregated).toBeDefined();
		if (!aggregated) return;
		expect(aggregated.name).not.toContain("/");
		expect(aggregated.label).toBe(aggregated.selector);

		render(
			<ModelSheet
				open
				onClose={() => {}}
				pid="1"
				projection={projection}
			/>,
		);
		await screen.findByText(models[0].name);

		expect(screen.getAllByText(aggregated.name).length).toBeGreaterThan(0);
		expect(screen.queryByText(aggregated.selector)).toBeNull();
	});
});

// happy-dom checks markup only; the browser fixture proves actual ellipsis pixels.
it("keeps technical model prefixes in their LTR truncation island inside RTL chrome", async () => {
	render(<div dir="rtl"><ModelSheet open onClose={() => {}} pid="qa-bidi" projection={projection} /></div>);
	const labels = await screen.findAllByText("GLM-5.2 (Token Plan)");
	for (const label of labels) {
		expect(label.hasAttribute("data-ltr")).toBe(true);
		expect(label.className).toContain("truncate");
		expect(label.closest("button")?.hasAttribute("dir")).toBe(false);
	}
});

describe("recents recording on choose", () => {
	it("records only AFTER sendCommand resolves (queued ack counts), never before send settles", async () => {
		const target = models[1].selector;
		let resolveSend!: (value: { ok: boolean; detail: string }) => void;
		vi.mocked(sendCommand).mockImplementationOnce(
			() =>
				new Promise<{ ok: boolean; detail: string }>((resolve) => {
					resolveSend = resolve;
				}),
		);
		const onClose = vi.fn();
		render(<ModelSheet open onClose={onClose} pid="1" projection={projection} />);
		await screen.findByText(models[0].name);

		fireEvent.click(rowButton(target));
		expect(localStorage.getItem("lo-mobile-model-recents")).toBeNull();

		resolveSend({ ok: true, detail: "queued" });
		await waitFor(() => expect(onClose).toHaveBeenCalledTimes(1));
		const stored = JSON.parse(localStorage.getItem("lo-mobile-model-recents") ?? "[]");
		expect(stored).toHaveLength(1);
		expect(stored[0]).toMatchObject({ selector: target, count: 1 });
	});

	it("does NOT record recents when sendCommand rejects and surfaces the error", async () => {
		const target = models[1].selector;
		vi.mocked(sendCommand).mockRejectedValueOnce(new Error("no credential for provider"));
		const onClose = vi.fn();
		render(<ModelSheet open onClose={onClose} pid="1" projection={projection} />);
		await screen.findByText(models[0].name);

		fireEvent.click(rowButton(target));
		await screen.findByText("no credential for provider");
		expect(localStorage.getItem("lo-mobile-model-recents")).toBeNull();
		expect(onClose).not.toHaveBeenCalled();
	});

	it("skips disconnected rows in Recents and shows an enabled needs sign-in row in its provider group", async () => {
		const disconnected = makeRow("anthropic/unauthed-model", "anthropic", false);
		const connected = makeRow("xai/grok-4.6", "xai", true);
		rememberModelSelector(disconnected.selector, SEED_TIME + 2_000);
		rememberModelSelector(connected.selector, SEED_TIME + 1_000);
		vi.mocked(getModels).mockResolvedValueOnce({ models: [disconnected, connected] });

		render(<ModelSheet open onClose={() => {}} pid="1" projection={projection} />);
		await waitFor(() => expect(renderedOrder()).toHaveLength(2));

		// Disconnected model promoted nowhere: Recents only has the connected row.
		const groups = sectionGroups();
		expect(groupRows(groups[0])).toEqual([connected.selector]);
		const needsSignInBtn = rowButton(disconnected.selector);
		expect(needsSignInBtn.disabled).toBe(false);
		expect(needsSignInBtn.textContent).toContain("needs sign-in");
		// Provider section subtitle is ONLY needs sign-in (no provider slug in subtitle span).
		const subtitle = needsSignInBtn.querySelector("span.text-meta");
		expect(subtitle?.textContent).toBe("needs sign-in");
	});
});

describe("pinned chrome and Sheet fade modes", () => {
	it("pins effort and search outside the scroller with clean title and no autofocus", async () => {
		const onOpenEffort = vi.fn();
		const { unmount } = render(
			<ModelSheet
				open
				onClose={() => {}}
				pid="1"
				projection={projection}
				onOpenEffort={onOpenEffort}
			/>,
		);
		const input = await screen.findByPlaceholderText("filter models");
		const effortButton = screen.getByRole("button", { name: /Reasoning effort/ });
		expect(document.querySelector(".lo-scroll")!.contains(input)).toBe(false);
		expect(document.querySelector(".lo-scroll")!.contains(effortButton)).toBe(false);
		expect(document.activeElement).not.toBe(input);
		expect(screen.getAllByText("model")).toHaveLength(1);

		fireEvent.click(effortButton);
		expect(onOpenEffort).toHaveBeenCalledTimes(1);
		unmount();

		// Controlled query contract: query + onQuery drive value and changes.
		const onQuery = vi.fn();
		const controlled = render(
			<ModelSheet
				open
				onClose={() => {}}
				pid="1"
				projection={projection}
				query="opus"
				onQuery={onQuery}
			/>,
		);
		const controlledInput = controlled.getByPlaceholderText("filter models") as HTMLInputElement;
		expect(controlledInput.value).toBe("opus");
		fireEvent.change(controlledInput, { target: { value: "grok" } });
		expect(onQuery).toHaveBeenCalledWith("grok");
	});

	it("keeps Sheet's default scroller classes byte-identical and opts into stickySections fade", () => {
		const first = render(<Sheet open onClose={() => {}} title="model"><p>body</p></Sheet>);
		const defaultScroller = first.container.querySelector(".lo-scroll");
		expect(defaultScroller?.className).toBe("lo-scroll lo-fade-y min-h-0 flex-1 overflow-y-auto");
		first.unmount();

		const second = render(<Sheet open onClose={() => {}} title="model" stickySections><p>body</p></Sheet>);
		const stickyScroller = second.container.querySelector(".lo-scroll");
		expect(stickyScroller?.className).toBe("lo-scroll lo-fade-sticky-bottom min-h-0 flex-1 overflow-y-auto");
	});
});
