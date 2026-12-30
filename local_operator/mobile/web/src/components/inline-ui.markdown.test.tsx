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
import { formatReply } from "./inline-replies";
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

	it("keeps literal edge cases literal while ordinary emphasis still paints (D1)", () => {
		for (const literal of ["2 * 3 * 4", "snake_case_name", "unmatched ` tick"]) {
			const { container, unmount } = show({ type: "table", title: "T", columns: ["A"], rows: [[literal]] });
			const cell = container.querySelector("tbody td bdi")!;
			expect(cell.textContent).toBe(literal);
			expect(cell.querySelector("em, strong, code, s")).toBeNull();
			unmount();
		}
		const mixed = "*em* _em_ **strong** __strong__ ~~del~~";
		const { container } = render(
			<>
				<div data-prose=""><Markdown text={mixed} /></div>
				<AssistantContent text="" overlay={[{ kind: "ui", value: { type: "table", title: "T", columns: ["A"], rows: [[mixed]] } }]} />
			</>,
		);
		const cell = container.querySelector("tbody td bdi")!;
		expect([...cell.querySelectorAll("em")].map((n) => n.textContent)).toEqual(["em", "em"]);
		expect([...cell.querySelectorAll("strong")].map((n) => n.textContent)).toEqual(["strong", "strong"]);
		expect(cell.querySelector("s")?.textContent).toBe("del");
		expect(cell.textContent).toBe("em em strong strong del");
		// One tokenizer: the widget HTML is byte-identical to the transcript's prose.
		expect(cell.innerHTML).toBe(container.querySelector("[data-prose] p span")!.innerHTML);
	});

	it("keeps fenced code and other block constructs literal in inline positions (M3)", () => {
		const fenced = "```js\nconst a = 1\n```";
		const { container, unmount } = show({ type: "table", title: "Blocks", columns: ["A"], rows: [[fenced]] });
		const cell = container.querySelector("tbody td bdi")!;
		expect(cell.textContent).toBe(fenced);
		expect(cell.querySelector("code")).toBeNull();
		unmount();

		const mixed = "Run `x` then:\n```js\nconst a = `y` *z*\n```";
		const m = show({ type: "table", title: "Mixed", columns: ["A"], rows: [[mixed]] });
		const mcell = m.container.querySelector("tbody td bdi")!;
		expect(mcell.textContent).toBe("Run x then:\n```js\nconst a = `y` *z*\n```");
		expect([...mcell.querySelectorAll("code")].map((node) => node.textContent)).toEqual(["x"]);
		expect(mcell.querySelector("em")).toBeNull();
		m.unmount();

		const blocks = "# **Heading**\n- **item**\n> *quoted*";
		const b = show({ type: "table", title: "Lines", columns: ["A"], rows: [[blocks]] });
		const bcell = b.container.querySelector("tbody td bdi")!;
		expect(bcell.textContent).toBe(blocks);
		expect(bcell.querySelector("strong, em, code")).toBeNull();
	});

	it("never nests links inside interactive hosts; non-interactive text keeps real anchors (D3)", () => {
		const noNestedLinks = (root: HTMLElement) =>
			expect(root.querySelectorAll("button a, label a, [role='button'] a")).toHaveLength(0);

		const table = show({
			type: "table", title: "T",
			columns: ["[Docs](https://example.com/x)"],
			rows: [["[Row](https://example.com/y)"]],
		});
		noNestedLinks(table.container);
		const header = screen.getByRole("button", { name: "Docs" });
		expect(header.querySelector("span.text-info")?.textContent).toBe("Docs");
		const rowLink = table.container.querySelector("tbody a")!;
		expect(rowLink.getAttribute("href")).toBe("https://example.com/y");
		expect(rowLink.getAttribute("target")).toBe("_blank");
		expect(rowLink.getAttribute("rel")).toBe("noopener noreferrer");
		table.unmount();

		const actions: InlineUi = {
			type: "actions",
			title: "[Brief](https://example.com/b)",
			description: "[Info](https://example.com/i)",
			items: [
				{ label: "[Run](https://example.com/r) **now**", description: "[See](https://example.com/s)", prompt: "go" },
				{ label: "[Open](https://example.com/o)", target: "projects" },
			],
		};
		const a = show(actions);
		noNestedLinks(a.container);
		expect(screen.getByRole("button", { name: /Run now/ }).querySelector("strong")?.textContent).toBe("now");
		expect(a.container.querySelector("button a[href='https://example.com/i']")).toBeNull();
		expect(a.container.querySelector("a[href='https://example.com/i']")).toBeTruthy();
		expect(a.container.querySelector("a[href='https://example.com/o']")).toBeTruthy();
		expect(a.container.querySelector("button a[href='https://example.com/o']")).toBeNull();
		a.unmount();

		const prefs = show({
			type: "preferences", title: "[Prefs](https://example.com/p)",
			fields: [{ id: "k", kind: "single", label: "[Pick](https://example.com/l)",
				options: ["[Opt](https://example.com/o)", "Plain"], default: "Plain" }],
		});
		noNestedLinks(prefs.container);
		expect(screen.getByRole("radio", { name: "Opt" })).toBeTruthy();
		expect(prefs.container.querySelector("legend a[href='https://example.com/l']")).toBeTruthy();
		prefs.unmount();

		const setup = show({
			type: "computer_setup", title: "[Enable](https://example.com/e) it",
			description: "[Read](https://example.com/d)", suggestedShortcut: "Alt+Space",
		});
		noNestedLinks(setup.container);
		expect(screen.getByRole("button", { name: /Enable it/ }).querySelector("span.text-info")?.textContent).toBe("Enable");
		expect(setup.container.querySelector("a[href='https://example.com/d']")).toBeTruthy();
		setup.unmount();

		const task = render(
			<Markdown
				text="- [ ] [Docs](https://example.com/x) run"
				tasks={new Map([[2, { message_id: "m", index: 0, source: "", initial: false }]])}
			/>,
		);
		noNestedLinks(task.container);
		expect(task.container.querySelector("label span.text-info")?.textContent).toBe("Docs");
		expect(task.container.querySelector("label input[type='checkbox']")).toBeTruthy();
	});

	it("keeps raw authored strings in the composed reply payload (formatReply, m1)", () => {
		const card = {
			type: "preferences" as const,
			title: "**Brief**",
			fields: [
				{ id: "size", kind: "single" as const, label: "`Size`", options: ["`Short`", "**Long**"], default: "`Short`" },
				{ id: "notes", kind: "text" as const, label: "_Notes_" },
			],
		};
		expect(formatReply(card, { 0: "`Short`" })).toBe("**Brief**:\n- `Size`: `Short`");
		expect(formatReply(card, { 0: "**Long**", 1: "plain" })).toBe("**Brief**:\n- `Size`: **Long**\n- _Notes_: plain");
		expect(formatReply(card, {})).toBe("");
	});

	it("keeps image_grid basename fallbacks literal; only authored labels are markdown (M2)", () => {
		const grid: ImageGrid = {
			type: "image_grid", title: "Files", columns: 2,
			images: [
				{ src: "/tmp/photo_album_final.png" },
				{ src: "/tmp/`v1`.png" },
				{ src: "/tmp/after.png", label: "**After** `run`" },
			],
		};
		const { container } = render(<InlineImageGrid value={grid} sessionId="s" />);
		const tiles = [...container.querySelectorAll("figure button")] as HTMLButtonElement[];
		expect(tiles).toHaveLength(3);
		const figcaptions = [...container.querySelectorAll("figure figcaption")];
		expect(figcaptions[0].textContent).toBe("photo_album_final.png");
		expect(figcaptions[0].querySelector("em")).toBeNull();
		expect(tiles[0].getAttribute("aria-label")).toBe("photo_album_final.png");
		expect(container.querySelector("img")?.getAttribute("alt")).toBe("photo_album_final.png");
		expect(figcaptions[0].getAttribute("title")).toBe("photo_album_final.png");
		expect(figcaptions[1].textContent).toBe("`v1`.png");
		expect(figcaptions[1].querySelector("code")).toBeNull();
		expect(tiles[1].getAttribute("aria-label")).toBe("`v1`.png");
		expect(figcaptions[2].querySelector("strong")?.textContent).toBe("After");
		expect(figcaptions[2].querySelector("code")?.textContent).toBe("run");
		expect(tiles[2].getAttribute("aria-label")).toBe("After run");

		fireEvent.click(tiles[0]);
		const dialog = screen.getByRole("dialog");
		expect(dialog.getAttribute("aria-label")).toBe("photo_album_final.png");
		expect(dialog.querySelector("img")?.getAttribute("alt")).toBe("photo_album_final.png");
		expect(dialog.querySelector("p")?.textContent).toBe("photo_album_final.png");
		fireEvent.keyDown(window, { key: "Escape" });
		fireEvent.click(tiles[1]);
		expect(screen.getByRole("dialog").querySelector("p")?.textContent).toBe("`v1`.png");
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

	it("renders composed units and scatter axis labels through markdown; announcements stay plain (M1)", () => {
		// Bar: unit as strong in the composed value and tooltip; live region plain.
		const bar = show({ type: "bar", title: "Spend", unit: "**USD**", data: [["Alpha", 3], ["Beta", 5]] });
		const barChart = screen.getByRole("group", { name: "Spend" });
		const live = barChart.querySelector("[aria-live]")!;
		act(() => barChart.focus());
		fireEvent.keyDown(barChart, { key: "ArrowRight" });
		const tip = bar.container.querySelector("[data-chart-tooltip]")!;
		expect(tip.querySelector("strong")?.textContent).toBe("USD");
		expect(tip.textContent).toContain("5 USD");
		expect(tip.textContent).not.toContain("**");
		expect(live.textContent).toBe("Beta, 5 USD, 2 of 2");
		expect(live.textContent).not.toMatch(/[*`~]/);
		bar.unmount();

		// Pie: unit as a code chip in the centre readout; legend still styled.
		const pie = show({
			type: "pie", title: "Mass", unit: "`kg`",
			data: [["Alpha", 60], ["Beta", 40]],
		});
		const plot = pie.container.querySelector('[data-inline-plot="pie"]')!;
		expect(plot.textContent).toContain("100 kg");
		expect(plot.textContent).not.toContain("`");
		fireEvent.click(pie.container.querySelector('[data-pie-legend="0"]')!);
		expect(plot.querySelector("tspan.font-mono")?.textContent).toBe("kg");
		expect(plot.textContent).toContain("60 kg");
		expect(screen.getByRole("group", { name: "Mass" }).querySelector("[aria-live]")!.textContent).toBe("Alpha, 60 kg, 60%, 1 of 2");
		pie.unmount();

		// Heatmap: bold unit in the legend/header cell, plain live announcement.
		const heat = show({
			type: "heatmap", title: "Lat", unit: "**ms**",
			columns: ["c"], rowLabels: ["r"], rows: [[1]],
		});
		expect(heat.container.querySelector("strong")?.textContent).toBe("ms");
		expect(heat.container.textContent).toContain("1 ms");
		const heatChart = screen.getByRole("group", { name: "Lat" });
		act(() => heatChart.focus());
		expect(heatChart.querySelector("[aria-live]")!.textContent).toBe("r, c, 1 ms, 1 of 1");
		heat.unmount();

		// Scatter: bold x axis title + code y axis title compose into tooltip lines.
		const scatter = show({
			type: "scatter", title: "Points", xLabel: "**Cost**", yLabel: "`Score`",
			data: [[1, 2]], labels: ["P"], highlight: [[1, 2]],
		});
		act(() => screen.getByRole("group", { name: "Points" }).focus());
		const st = scatter.container.querySelector("[data-chart-tooltip]")!;
		expect(st.querySelector("strong")?.textContent).toBe("Cost");
		expect(st.querySelector("code")?.textContent).toBe("Score");
		expect(st.textContent).toContain("Cost: 1");
		expect(st.textContent).toContain("Score: 2");
		expect(st.textContent).not.toMatch(/[*`]/);
		const slive = screen.getByRole("group", { name: "Points" }).querySelector("[aria-live]")!.textContent ?? "";
		expect(slive).toContain("Cost: 1");
		expect(slive).toContain("Score: 2");
		expect(slive).not.toMatch(/[*`]/);
	});

	it("clamps truncated scatter callouts inside the SVG right edge at 390px (D2)", () => {
		const rect = vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockImplementation(() => (
			{ width: 390, height: 0, left: 0, top: 0, right: 390, bottom: 0, x: 0, y: 0, toJSON: () => ({}) } as DOMRect));
		try {
			const name = "Extremely long highlighted point name for the 390px phone plot";
			const { container } = show({
				type: "scatter", title: "Wide", xLabel: "X", yLabel: "Y",
				data: [[1, 2], [9, 8]], labels: [name, "Other"], highlight: [[1, 2]],
			});
			const plot = container.querySelector('[data-inline-plot="scatter"]')!;
			const width = Number(plot.getAttribute("width"));
			const callout = plot.querySelector("[data-scatter-callout]")!;
			const text = callout.textContent ?? "";
			expect(text.endsWith("…")).toBe(true);
			expect(callout.getAttribute("data-scatter-callout")).toBe(text);
			// No canvas in happy-dom: the fallback estimate is 6.6px per glyph,
			// exactly what the placement used here.
			const w = Array.from(text).length * 6.6;
			const x = Number(callout.getAttribute("x"));
			const left = callout.getAttribute("text-anchor") === "end" ? x - w : x;
			expect(left).toBeGreaterThanOrEqual(-0.5);
			expect(left + w).toBeLessThanOrEqual(width + 0.5);
		} finally {
			rect.mockRestore();
		}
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
			c.unmount();
			calls.length = 0;
			// A highlighted heatmap row paints font-semibold (HIGHLIGHT_LABEL), so
			// its gutter and truncation measure in the 600 face: "Highlighted row"
			// (15 glyphs) is 15 × 7 × 1.1 = 115.5px, not 105px, and the label box
			// stays inside the SVG instead of overrunning the left edge (D4).
			const d = show({ type: "heatmap", title: "D", columns: ["c"], rowLabels: ["Highlighted row"], rows: [[1]], highlight: ["Highlighted row"] });
			const label = row(d.container);
			expect(label.textContent).toBe("Highlighted row");
			expect(calls.some((call) => call.font.startsWith("600 12px") && call.text === "Highlighted row")).toBe(true);
			const x = Number(label.getAttribute("x"));
			expect(x - 115.5).toBeGreaterThanOrEqual(-0.001);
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
