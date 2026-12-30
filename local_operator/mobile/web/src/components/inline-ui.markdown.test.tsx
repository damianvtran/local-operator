// @vitest-environment happy-dom
/**
 * Inline Markdown in generative UI (lop-ui widgets): every user-visible text
 * paints inline Markdown with the transcript's own renderer (same tokens, same
 * classes), while exports, sort/filter, highlight matching and a11y names stay
 * raw or plain text. Also pins the SVG chart-label run pipeline: styled runs
 * are measured as rendered text (markers stripped, bold/code faces counted)
 * and truncation never splits markup or exposes a marker.
 */
import { act, cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { ImageGrid, InlineUi, Timeline } from "../inline-ui-parts";
import { AssistantContent } from "./inline-ui";
import { InlineImageGrid } from "./inline-image-grid";
import { InlineTimeline } from "./inline-timeline";
import { Markdown } from "./markdown";
import { Transcript } from "./transcript";

afterEach(cleanup);

const show = (value: InlineUi) => render(<AssistantContent text="" overlay={[{ kind: "ui", value }]} />);

describe("inline-ui markdown: HTML widget surfaces", () => {
	it("renders table headers and cells as inline markdown, including highlighted rows", () => {
		const raw = "Yes — `places` (nearby places routes and ETAs via Radiant Maps)";
		const table: InlineUi = {
			type: "table",
			title: "**Places** `mounted`",
			columns: ["`places` mounted", "Score **v2**"],
			rows: [
				[raw, 42],
				["*n* ~~old~~ __bold__", 7],
			],
			highlight: [raw],
		};
		const { container } = show(table);
		// Title: strong + code chips, no literal markers.
		expect(screen.getByText("Places").tagName).toBe("STRONG");
		expect(screen.getByText("mounted", { selector: "code" }).textContent).toBe("mounted");
		expect(container.querySelector("[data-inline-grid] > div > span")!.textContent).toBe("Places mounted");

		// Header button: accessible name is the rendered (stripped) label, contents are inline HTML.
		const header = screen.getByRole("button", { name: "places mounted" });
		expect(header.querySelector("code.rounded-xs.bg-sunken.px-0\\.5.font-mono.text-mono-sm")?.textContent).toBe("places");
		expect(header.textContent).not.toContain("`");
		const scoreHeader = screen.getByRole("button", { name: "Score v2" });
		expect(scoreHeader.querySelector("strong")?.textContent).toBe("v2");
		expect(scoreHeader.textContent).not.toContain("*");

		// Cells: the rendered text is the markdown, markers never paint.
		const cells = [...container.querySelectorAll("tbody tr")].map((row) =>
			[...row.querySelectorAll("td")].map((cell) => cell.textContent));
		expect(cells[0][0]).toBe("Yes — places (nearby places routes and ETAs via Radiant Maps)");
		expect(cells[0][0]).not.toContain("`");
		expect(cells[1][0]).toBe("n old bold");
		const secondRow = container.querySelectorAll("tbody tr")[1];
		expect(secondRow.querySelector("em")?.textContent).toBe("n");
		const struck = secondRow.querySelector("s")!;
		expect(struck.textContent).toBe("old");
		expect(struck.className).toContain("text-ink-muted");
		expect(secondRow.querySelector("strong")?.textContent).toBe("bold");

		// Highlighted row: exact raw-string match on the authored cell, still emphasised.
		const rows = container.querySelectorAll("tbody tr");
		expect(rows[0].hasAttribute("data-highlighted")).toBe(true);
		expect(rows[1].hasAttribute("data-highlighted")).toBe(false);
		expect(rows[0].querySelector("td")!.className).toContain("font-semibold");
		expect(rows[0].querySelector("code")?.textContent).toBe("places");
	});

	it("keeps highlight matching exact on raw strings (rendered text never matches)", () => {
		const base = { type: "table" as const, title: "T", columns: ["Key", "Value"], rows: [["**A**", "1"], ["B", "2"]] };
		const raw = show({ ...base, highlight: ["**A**"] });
		const rawRows = raw.container.querySelectorAll("tbody tr");
		expect(rawRows[0].hasAttribute("data-highlighted")).toBe(true);
		expect(rawRows[1].hasAttribute("data-highlighted")).toBe(false);
		expect(rawRows[0].querySelector("strong")?.textContent).toBe("A");
		raw.unmount();
		const stripped = show({ ...base, highlight: ["A"] });
		const strippedRows = stripped.container.querySelectorAll("tbody tr");
		expect(strippedRows[0].hasAttribute("data-highlighted")).toBe(false);
		expect(strippedRows[1].hasAttribute("data-highlighted")).toBe(false);
	});

	it("keeps the Markdown export raw and the search filter on raw source", async () => {
		let copied = "";
		const writeText = vi.fn(async (text: string) => { copied = text; });
		Object.defineProperty(navigator, "clipboard", { value: { writeText }, configurable: true });
		const { container } = show({
			type: "table",
			title: "T",
			columns: ["`c`", "B"],
			rows: [["**a**", 2], ["b", 1]],
		});
		await act(async () => { fireEvent.click(screen.getByRole("button", { name: "Copy" })); });
		expect(copied).toBe("| `c` | B |\n| --- | ---: |\n| **a** | 2 |\n| b | 1 |");

		// Filter compares raw source: searching a marker drops the unstyled row.
		fireEvent.click(screen.getByRole("button", { name: "Search" }));
		const input = screen.getByRole("searchbox", { name: "Search" });
		fireEvent.change(input, { target: { value: "**" } });
		const rows = [...container.querySelectorAll("tbody tr")];
		expect(rows).toHaveLength(1);
		expect(rows[0].textContent).toContain("a");
		// Sorting still sorts: clear the filter first, then sort column B.
		fireEvent.change(input, { target: { value: "" } });
		fireEvent.click(screen.getByRole("button", { name: "B" }));
		const sorted = [...container.querySelectorAll("tbody tr")].map((row) => row.querySelector("td")!.textContent);
		expect(sorted).toEqual(["b", "a"]);
	});

	it.each([
		"plain text",
		"`places` mounted",
		"**bold** and __also bold__",
		"*em* and _em2_",
		"~~gone~~",
		"[docs](https://example.com/x)",
		"[click](javascript:alert)",
		"<script>alert(1)</script>",
		"unmatched ` tick",
		"2 * 3 * 4",
		"snake_case_name",
		"![alt](https://example.com/i.png)",
		"![local](/tmp/a.png)",
	])("matches the transcript markdown renderer byte-for-byte: %s", (text) => {
		const view = render(
			<>
				<div data-prose=""><Markdown text={text} /></div>
				<AssistantContent text="" overlay={[{ kind: "ui", value: { type: "table", title: "T", columns: ["A"], rows: [[text]] } }]} />
			</>,
		);
		const prose = view.container.querySelector("[data-prose] p span")!.innerHTML;
		const cell = view.container.querySelector("tbody td bdi")!;
		expect(cell.innerHTML).toBe(prose);
		// Safety: raw HTML never becomes elements; javascript: URLs never become links.
		expect(view.container.querySelector("tbody script")).toBeNull();
		expect(view.container.querySelector("tbody a[href^='javascript']")).toBeNull();
		if (text === "<script>alert(1)</script>") expect(cell.textContent).toBe(text);
		if (text === "[click](javascript:alert)") {
			expect(cell.querySelector("a")).toBeNull();
			expect(cell.textContent).toBe("click");
		}
		if (text === "[docs](https://example.com/x)") {
			const link = cell.querySelector("a")!;
			expect(link.getAttribute("href")).toBe("https://example.com/x");
			expect(link.getAttribute("target")).toBe("_blank");
			expect(link.getAttribute("rel")).toBe("noopener noreferrer");
			expect(link.className).toContain("text-info");
		}
		view.unmount();
	});

	it("keeps block constructs literal inside inline positions", () => {
		const text = "# Heading\n- item\n> quoted";
		const { container } = show({ type: "table", title: "Blocks", columns: ["A"], rows: [[text]] });
		const cell = container.querySelector("tbody td bdi")!;
		expect(cell.textContent).toBe(text);
		expect(cell.querySelector("h1, ul, li, pre, blockquote, code")).toBeNull();
	});

	it("renders actions and preferences labels as markdown with plain a11y names", () => {
		const actions: InlineUi = {
			type: "actions",
			title: "**Next** step",
			description: "Pick `one`",
			items: [
				{ label: "Run **usage**", description: "Shows `spend`", prompt: "/usage" },
				{ label: "`Projects`", target: "projects" },
			],
		};
		const { container } = show(actions);
		const card = container.querySelector('[data-inline-card="actions"]')!;
		expect(card.querySelector("strong")?.textContent).toBe("Next");
		expect(card.querySelector("code")?.textContent).toBe("one");
		const run = screen.getByRole("button", { name: /Run usage/ });
		expect(run.textContent).toContain("Run usage");
		expect(run.textContent).toContain("Shows spend");
		expect(run.querySelector("strong")?.textContent).toBe("usage");
		expect(run.querySelector("code")?.textContent).toBe("spend");
		// A desktop-target action paints its label as markdown too.
		expect(screen.getByText("Projects").tagName).toBe("CODE");
		expect(card.textContent).not.toMatch(/[`*]/);
		cleanup();

		const preferences: InlineUi = {
			type: "preferences",
			title: "**Brief**",
			description: "Answer `all`",
			fields: [
				{ id: "size", kind: "single", label: "**Size**", options: ["`Short`", "**Long**"], default: "`Short`" },
				{ id: "notes", kind: "text", label: "Notes", placeholder: "`optional`" },
			],
		};
		const pref = show(preferences);
		// Radio group accessible name is plain text; options render markdown.
		const group = screen.getByRole("radiogroup", { name: "Size" });
		expect(group.querySelector("legend strong")?.textContent).toBe("Size");
		const short = screen.getByRole("radio", { name: "Short" });
		expect(short.querySelector("code")?.textContent).toBe("Short");
		const long = screen.getByRole("radio", { name: "Long" });
		expect(long.querySelector("strong")?.textContent).toBe("Long");
		// Input placeholders stay plain attributes on the composer field (never
		// rendered markdown), while the card's visible text has no markers left.
		expect(pref.container.querySelector('[data-inline-card="preferences"]')!.textContent).toContain("Answer all");
		expect(pref.container.querySelector('[data-inline-card="preferences"]')!.textContent).not.toMatch(/[`*]/);
	});

	it("renders computer_setup title and description as markdown", () => {
		const { container } = show({
			type: "computer_setup",
			title: "**Enable** Local Operator Computer",
			description: "Turn on the `global shortcut`",
			suggestedShortcut: "Alt+Space",
			ctaLabel: "Enable",
		});
		expect(screen.getByText("Enable").tagName).toBe("STRONG");
		expect(screen.getByRole("button", { name: /Enable Local Operator Computer/ })).toBeTruthy();
		expect(container.querySelector("code")?.textContent).toBe("global shortcut");
		expect(container.textContent).not.toContain("`");
		expect(container.textContent).not.toContain("**");
	});

	it("renders timeline dates, labels and descriptions as markdown; highlight stays raw", () => {
		const timeline: Timeline = {
			type: "timeline",
			title: "**Rights** timeline",
			events: [
				{ date: "**1833**", label: "`Factory` Act", description: "*Changed* things" },
				{ date: "1900", label: "Other" },
			],
			highlight: ["`Factory` Act"],
		};
		const { container } = render(<InlineTimeline value={timeline} />);
		expect(screen.getByText("Rights").tagName).toBe("STRONG");
		const list = screen.getByRole("list", { name: "Rights timeline" });
		const items = within(list).getAllByRole("listitem");
		expect(items[0].querySelector("p strong")?.textContent).toBe("1833");
		expect(items[0].querySelector("p code")?.textContent).toBe("Factory");
		expect(items[0].querySelector("p em")?.textContent).toBe("Changed");
		expect(items[0].hasAttribute("data-highlighted")).toBe(true);
		expect(items[1].hasAttribute("data-highlighted")).toBe(false);
		// The sr-only highlight summary is a plain a11y name, markers stripped.
		const summary = document.getElementById(list.getAttribute("aria-describedby")!)!;
		expect(summary.textContent).toBe("Factory Act");
		// The disclosure table paints the same markdown.
		fireEvent.click(screen.getByRole("button", { name: "Timeline data" }));
		const table = screen.getByRole("table", { name: "Rights timeline" });
		expect(within(table).getByRole("columnheader", { name: "Date" })).toBeTruthy();
		expect(within(table).getByRole("rowheader", { name: "1833" }).querySelector("strong")?.textContent).toBe("1833");
		expect(container.querySelector("table")!.textContent).not.toMatch(/[`*]/);
	});

	it("renders image_grid title and labels as markdown; alt, title and aria names are plain", () => {
		const grid: ImageGrid = {
			type: "image_grid",
			title: "**Gallery** `v1`",
			columns: 2,
			images: [
				{ src: "/tmp/a.png", label: "`Before` **shot**" },
				{ src: "/tmp/b.png", label: "After" },
			],
		};
		const { container } = render(<InlineImageGrid value={grid} sessionId="s1" />);
		expect(container.querySelector("section")!.getAttribute("aria-label")).toBe("Gallery v1");
		expect(container.querySelector("h3 strong")?.textContent).toBe("Gallery");
		expect(container.querySelector("h3 code")?.textContent).toBe("v1");
		const tile = container.querySelector('[data-image-tile="0"]')!;
		const button = within(tile as HTMLElement).getByRole("button", { name: "Before shot" });
		const img = tile.querySelector("img")!;
		expect(img.getAttribute("alt")).toBe("Before shot");
		const caption = tile.querySelector("figcaption")!;
		expect(caption.getAttribute("title")).toBe("Before shot");
		expect(caption.querySelector("code")?.textContent).toBe("Before");
		expect(caption.textContent).toBe("Before shot");
		fireEvent.click(button);
		const dialog = screen.getByRole("dialog", { name: "Before shot" });
		expect(dialog.querySelector("img")!.getAttribute("alt")).toBe("Before shot");
		expect(dialog.querySelector("p code")?.textContent).toBe("Before");
		expect(dialog.querySelector("p")!.textContent).not.toContain("`");
	});
});

describe("inline-ui markdown: SVG chart labels", () => {
	it("renders chart title and x labels as markdown runs with plain announcements", () => {
		const { container } = show({
			type: "bar",
			title: "**Spend** `USD`",
			data: [["`API` **v2**", 3], ["Plain", 5]],
		});
		expect(screen.getByText("Spend").tagName).toBe("STRONG");
		expect(screen.getByText("USD", { selector: "code" }).textContent).toBe("USD");
		// The chart's accessible name is plain rendered text.
		const chart = screen.getByRole("group", { name: "Spend USD" });
		const labels = [...container.querySelectorAll("[data-x-label]")];
		expect(labels.map((node) => node.textContent)).toEqual(["API v2", "Plain"]);
		const styled = labels[0];
		expect(styled.querySelectorAll("tspan")).toHaveLength(2);
		expect(styled.querySelector("tspan.font-mono")?.textContent).toBe("API");
		expect(styled.querySelector("tspan.font-semibold")?.textContent).toBe("v2");
		expect(styled.textContent).not.toMatch(/[`*]/);
		expect(labels[1].querySelectorAll("tspan")).toHaveLength(0);

		act(() => chart.focus());
		expect(chart.querySelector("[aria-live]")!.textContent).toBe("API v2, 3, 1 of 2");
		const tooltip = container.querySelector("[data-chart-tooltip]")!;
		expect(tooltip.querySelector("code")?.textContent).toBe("API");
		expect(tooltip.querySelector("strong")?.textContent).toBe("v2");
		expect(tooltip.textContent).not.toMatch(/[`*]/);

		fireEvent.click(screen.getByRole("button", { name: "Chart data" }));
		const table = screen.getByRole("table", { name: "Spend USD" });
		expect(within(table).getByRole("rowheader", { name: "API v2" }).querySelector("strong")?.textContent).toBe("v2");
		expect(table.querySelector("code")?.textContent).toBe("API");
	});

	it("renders donut legend, centre readout and outside labels as markdown", () => {
		const { container } = show({
			type: "pie",
			title: "Mix",
			data: [["**Alpha**", 60], ["`beta`", 40]],
		});
		const legend = container.querySelector<HTMLElement>('[data-pie-legend="0"]')!;
		expect(legend.querySelector("strong")?.textContent).toBe("Alpha");
		expect(legend.textContent).not.toContain("*");
		expect(container.querySelector('[data-pie-legend="1"] code')?.textContent).toBe("beta");
		// Tap the legend row: the centre readout paints the slice label runs.
		fireEvent.click(legend);
		const chart = screen.getByRole("group", { name: "Mix" });
		const plot = container.querySelector('[data-inline-plot="pie"]')!;
		expect(plot.textContent).not.toMatch(/[*`]/);
		expect([...plot.querySelectorAll("text")].some((node) => node.textContent === "Alpha")).toBe(true);
		expect(chart.querySelector("[aria-live]")!.textContent).toBe("Alpha, 60, 60%, 1 of 2");
	});

	it("renders scatter callouts and axis titles as markdown", () => {
		const { container } = show({
			type: "scatter",
			title: "Pareto",
			xLabel: "**Cost**",
			yLabel: "`Score`",
			data: [[1, 2], [9, 8]],
			labels: ["**Big** `model`", "Other"],
			highlight: [[1, 2], [9, 8]],
		});
		const callouts = [...container.querySelectorAll("[data-scatter-callout]")];
		expect(callouts.map((node) => node.textContent).sort()).toEqual(["Big model", "Other"]);
		const big = container.querySelector('[data-scatter-callout="Big model"]')!;
		expect(big.querySelector("tspan.font-semibold")?.textContent).toBe("Big");
		expect(big.querySelector("tspan.font-mono")?.textContent).toBe("model");
		expect(container.querySelector('[data-inline-plot="scatter"]')!.textContent).not.toMatch(/[`*]/);
		const chart = screen.getByRole("group", { name: "Pareto" });
		expect(within(chart).getByText("Cost").tagName).toBe("STRONG");
		expect(within(chart).getByText("Score").tagName).toBe("CODE");
		act(() => chart.focus());
		// Announcement is plain text with the axis labels' markers stripped.
		expect(chart.querySelector("[aria-live]")!.textContent).toBe("Big model, Cost: 1, Score: 2, 1 of 2");
	});

	it("truncates styled runs without splitting markup or exposing markers", () => {
		const source = "**lorem ipsum dolor sit amet** `consectetur adipiscing`";
		const { container } = show({ type: "bar", title: "Wide", data: [[source, 3]] });
		const label = container.querySelector('svg text[text-anchor="end"]')!;
		const text = label.textContent ?? "";
		expect(text.endsWith("…")).toBe(true);
		expect(text).not.toMatch(/[`*]/);
		expect(text).not.toContain("adipiscing");
		const classes = [...label.querySelectorAll("tspan")].map((node) => node.getAttribute("class"));
		expect(classes.length).toBeGreaterThan(0);
		for (const cls of classes) expect(["font-semibold", "font-mono", "italic", "line-through fill-ink-muted"]).toContain(cls);
		// Everything before the ellipsis still renders as complete runs.
		expect(label.querySelector("tspan.font-semibold")?.textContent?.startsWith("lorem")).toBe(true);
	});

	it("measures rendered text with the bold and monospace faces, never markers", () => {
		const calls: { font: string; text: string }[] = [];
		const canvas = {
			font: "",
			measureText(this: { font: string }, text: string) {
				calls.push({ font: this.font, text });
				const weight = Number.parseInt(this.font, 10) >= 600 ? 1.1 : 1;
				const mono = this.font.includes("monospace") ? 1.2 : 1;
				return { width: Array.from(text).length * 7 * weight * mono };
			},
		};
		const spy = vi.spyOn(HTMLCanvasElement.prototype, "getContext")
			.mockReturnValue(canvas as unknown as CanvasRenderingContext2D);
		try {
			const row = (container: HTMLElement) =>
				container.querySelector('svg text[text-anchor="end"]')!;
			// `places` mounted → rendered code "places" (6 × 7 × 1.2 = 50.4) + plain
			// " mounted" (8 × 7 = 56) = 106.4, not the 17-character source; gutter
			// ceil(106.4) + 8 = 115 → label x = left − 8 = 107.
			const a = show({ type: "heatmap", title: "A", columns: ["c"], rowLabels: ["`places` mounted"], rows: [[1]] });
			expect(row(a.container).textContent).toBe("places mounted");
			expect(row(a.container).getAttribute("x")).toBe("107");
			expect(calls.some((call) => call.text.includes("`"))).toBe(false);
			expect(calls.some((call) => call.font.includes("monospace") && call.text === "places")).toBe(true);
			a.unmount();
			calls.length = 0;
			// **bold** → "bold" in the 600 face: 4 × 7 × 1.1 = 30.8; gutter ceil(30.8)+8 = 39 → x = 31.
			const b = show({ type: "heatmap", title: "B", columns: ["c"], rowLabels: ["**bold**"], rows: [[1]] });
			expect(row(b.container).textContent).toBe("bold");
			expect(row(b.container).getAttribute("x")).toBe("31");
			expect(calls.some((call) => call.font.startsWith("600 12px") && call.text === "bold")).toBe(true);
			b.unmount();
			calls.length = 0;
			// `code` → "code" in the mono face: 4 × 7 × 1.2 = 33.6; gutter ceil(33.6)+8 = 42 → x = 34.
			const c = show({ type: "heatmap", title: "C", columns: ["c"], rowLabels: ["`code`"], rows: [[1]] });
			expect(row(c.container).textContent).toBe("code");
			expect(row(c.container).getAttribute("x")).toBe("34");
			expect(calls.some((call) => call.font.includes("monospace") && call.text === "code")).toBe(true);
		} finally {
			spy.mockRestore();
		}
	});
});

describe("inline-ui markdown: inline todos", () => {
	it("renders todo text, reasons and phase names as inline markdown", () => {
		const entry = (id: string, kind: "user" | "tool", extra: Record<string, unknown> = {}) => ({
			id, kind, text: "", final: true, tool_call_id: "", tool_name: "", tool_state: "done",
			summary: "", intent: "", diff_added: 0, diff_removed: 0, elapsed_s: 0, error: "", details: {}, ...extra,
		});
		const user = entry("u", "user", { text: "Plan it" });
		const init = entry("init", "tool", {
			tool_call_id: "init", tool_name: "todo", summary: "audit init",
			details: { args: { op: "init", phases: JSON.stringify([{ phase: "**Research**", items: ["**Outline** `costs`"] }]) } },
		});
		const view = render(<Transcript pid="s" entries={[user, init] as never} todos={[]} streaming={true} hasOlder={false} />);
		const list = view.container.querySelector("[data-inline-todos]")!;
		expect(list.querySelector("strong")?.textContent).toBe("Outline");
		expect(list.querySelector("code")?.textContent).toBe("costs");
		expect(list.textContent).not.toContain("**");
		expect(list.textContent).not.toContain("`");
	});
});
