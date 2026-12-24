// @vitest-environment happy-dom
/**
 * Mobile inline table and inline-visual emphasis (design review D1–D9, m4):
 * the borderless search row under the title, the three-state sort whose third
 * click restores the authored order, clear-all-filters, the empty-state row,
 * the desktop's exact GFM copy payload, the accent wash on a highlighted row,
 * on-plot scatter callout names, and a highlighted heatmap column label.
 */
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { InlineUi } from "../inline-ui-parts";
import { AssistantContent } from "./inline-ui";

afterEach(cleanup);

const show = (value: InlineUi) => render(<AssistantContent text="" overlay={[{ kind: "ui", value }]} />);
const table: InlineUi = {
	type: "table",
	title: "Benchmarks",
	columns: ["Model", "Score", "Note"],
	rows: [
		["Kimi K3.2 Flash", 88.4, "a|b"],
		["GPT-6.2 Sol", 91, "ok"],
		["DeepSeek V4.1 Flash", 86, "ok"],
	],
	highlight: ["Kimi K3.2 Flash"],
};
const cellTexts = (root: HTMLElement) =>
	[...root.querySelectorAll("tbody tr")].map((row) => [...row.querySelectorAll("td")].map((cell) => cell.textContent));
const openSearch = () => fireEvent.click(screen.getByRole("button", { name: "Search" }));

describe("mobile inline table controls", () => {
	it("opens a borderless search row from the toggle and closes it with Escape", () => {
		const { container } = show(table);
		const toggle = screen.getByRole("button", { name: "Search" });
		expect(toggle.getAttribute("aria-expanded")).toBe("false");
		expect(screen.queryByRole("searchbox")).toBeNull();

		openSearch();
		expect(screen.getByRole("button", { name: "Close search" }).getAttribute("aria-expanded")).toBe("true");
		const input = screen.getByRole("searchbox", { name: "Search" });
		// The focus ring lives on the field's wrapper; the input is chrome-free.
		expect(input.className).toContain("border-0");
		expect(input.className).toContain("bg-transparent");
		expect(input.parentElement!.className).toContain("has-[:focus-visible]:outline-accent");
		expect(document.activeElement).toBe(input);

		fireEvent.change(input, { target: { value: "gpt" } });
		expect(cellTexts(container)).toEqual([["GPT-6.2 Sol", "91", "ok"]]);
		expect(screen.getByText("1 of 3").getAttribute("aria-live")).toBe("polite");

		fireEvent.keyDown(input, { key: "Escape" });
		expect(screen.queryByRole("searchbox")).toBeNull();
		expect(cellTexts(container)).toHaveLength(3);
	});

	it("announces the shown count and renders an empty-state row when nothing matches", () => {
		const { container } = show(table);
		openSearch();
		fireEvent.change(screen.getByRole("searchbox", { name: "Search" }), { target: { value: "no-such-model" } });
		expect(screen.getByText("0 of 3").getAttribute("aria-live")).toBe("polite");
		expect(cellTexts(container)).toEqual([["No data"]]);
		expect(container.querySelector("tbody td")!.getAttribute("colspan")).toBe("3");
	});

	it("cycles a column through ascending, descending, then the authored order", () => {
		const { container } = show(table);
		const header = (name: string) => screen.getByRole("button", { name });
		// Every header carries an aria-hidden sort glyph, so the accessible name
		// is the column alone (never "Score ↑").
		const score = header("Score");
		expect(score.querySelector("svg[aria-hidden='true']")).toBeTruthy();
		const th = score.closest("th")!;
		expect(th.getAttribute("aria-sort")).toBe("none");

		fireEvent.click(score);
		expect(th.getAttribute("aria-sort")).toBe("ascending");
		expect(cellTexts(container).map((row) => row[1])).toEqual(["86", "88.4", "91"]);

		fireEvent.click(score);
		expect(th.getAttribute("aria-sort")).toBe("descending");
		expect(cellTexts(container).map((row) => row[1])).toEqual(["91", "88.4", "86"]);

		fireEvent.click(score);
		expect(th.getAttribute("aria-sort")).toBe("none");
		expect(cellTexts(container).map((row) => row[1])).toEqual(["88.4", "91", "86"]);
	});

	it("clears both the query and the sort with the clear action", () => {
		const { container } = show(table);
		const clear = () => screen.queryByRole("button", { name: "Clear search" });
		expect(clear()).toBeNull();
		openSearch();
		const input = screen.getByRole("searchbox", { name: "Search" });
		fireEvent.change(input, { target: { value: "ok" } });
		fireEvent.click(screen.getByRole("button", { name: "Score" }));
		expect(clear()).toBeTruthy();

		fireEvent.click(clear()!);
		expect((screen.getByRole("searchbox", { name: "Search" }) as HTMLInputElement).value).toBe("");
		expect(screen.getByRole("button", { name: "Score" }).closest("th")!.getAttribute("aria-sort")).toBe("none");
		expect(clear()).toBeNull();
		expect(cellTexts(container)).toHaveLength(3);
		expect(cellTexts(container)[0]).toEqual(["Kimi K3.2 Flash", "88.4", "a|b"]);
	});

	it("copies the visible rows as the desktop GFM table", async () => {
		let copied = "";
		const writeText = vi.fn(async (text: string) => {
			copied = text;
		});
		Object.defineProperty(navigator, "clipboard", { value: { writeText }, configurable: true });
		show(table);
		await act(async () => {
			fireEvent.click(screen.getByRole("button", { name: "Copy" }));
		});
		expect(writeText).toHaveBeenCalledTimes(1);
		expect(copied).toBe(
			"| Model | Score | Note |\n"
			+ "| --- | ---: | --- |\n"
			+ "| Kimi K3.2 Flash | 88.4 | a\\|b |\n"
			+ "| GPT-6.2 Sol | 91 | ok |\n"
			+ "| DeepSeek V4.1 Flash | 86 | ok |",
		);
		expect(screen.getByRole("button", { name: "Copied" })).toBeTruthy();
	});

	it("shows visible feedback when the clipboard refuses", async () => {
		Object.defineProperty(navigator, "clipboard", {
			value: { writeText: vi.fn(async () => { throw new Error("denied"); }) },
			configurable: true,
		});
		show(table);
		await act(async () => {
			fireEvent.click(screen.getByRole("button", { name: "Copy" }));
		});
		expect(screen.getByRole("button", { name: "Couldn't copy" })).toBeTruthy();
	});

	it("washes a highlighted row in accent and emphasises its matched first cell", () => {
		const { container } = show(table);
		const rows = [...container.querySelectorAll("tbody tr")];
		expect(rows[0].hasAttribute("data-highlighted")).toBe(true);
		expect(rows[0].className).toContain("bg-accent-wash");
		expect(rows[0].className).toContain("font-semibold");
		const first = rows[0].querySelector("td")!;
		expect(first.className).toContain("font-semibold");
		expect(first.className).toContain("text-ink");
		expect(first.className).not.toContain("font-medium");
		expect(rows[1].hasAttribute("data-highlighted")).toBe(false);
		// Numeric cells and their headers end-align (D5).
		expect(rows[0].querySelectorAll("td")[1].className).toContain("text-end");
		expect(rows[0].querySelectorAll("td")[1].className).toContain("tabular-nums");
		const scoreHeader = screen.getByRole("button", { name: "Score" }).closest("th")!;
		expect(scoreHeader.className).toContain("text-end");
		expect(scoreHeader.className).not.toContain("text-start");
	});

	it("coerces a numeric first-column key the way desktop does", () => {
		const numeric: InlineUi = {
			type: "table", title: "Ranks", columns: ["#", "Name"], rows: [[1, "A"], [2, "B"]], highlight: ["1"],
		};
		const { container } = show(numeric);
		const rows = [...container.querySelectorAll("tbody tr")];
		expect(rows[0].hasAttribute("data-highlighted")).toBe(true);
		expect(rows[1].hasAttribute("data-highlighted")).toBe(false);
	});
});

describe("mobile inline visual emphasis", () => {
	it("paints scatter callout names as plain SVG text, flipped at the right edge", () => {
		const scatter: InlineUi = {
			type: "scatter",
			title: "Pareto",
			xLabel: "Cost",
			yLabel: "Score",
			data: [[1.2, 44], [1.1, 43.5], [10, 78], [3, 60]],
			labels: ["Kimi K3.2 Flash", "Kimi K3.1 Pro", "GPT-6.2 Astra", "Gemini 4 Neon"],
			highlight: [[1.2, 44], [10, 78]],
		};
		const { container } = show(scatter);
		const plot = container.querySelector('[data-inline-plot="scatter"]')!;
		const callouts = [...plot.querySelectorAll("[data-scatter-callout]")];
		expect(callouts.map((node) => node.tagName)).toEqual(["text", "text"]);
		expect(callouts.map((node) => node.textContent).sort()).toEqual(["GPT-6.2 Astra", "Kimi K3.2 Flash"]);
		// An HTML <bdi> inside an SVG <text> paints nothing.
		expect(plot.querySelectorAll("bdi")).toHaveLength(0);
		// The rightmost point's name cannot fit after the point: anchored at its end.
		const gpt = plot.querySelector('[data-scatter-callout="GPT-6.2 Astra"]')!;
		expect(gpt.getAttribute("text-anchor")).toBe("end");
		const kimi = plot.querySelector('[data-scatter-callout="Kimi K3.2 Flash"]')!;
		expect(kimi.getAttribute("text-anchor")).toBe("start");
	});

	it("stacks callouts that would overlap", () => {
		const scatter: InlineUi = {
			type: "scatter",
			title: "Stack",
			xLabel: "X",
			yLabel: "Y",
			data: [[1, 5], [1.02, 5], [9, 1]],
			labels: ["Alpha", "Alpha Two", "Omega"],
			highlight: [[1, 5], [1.02, 5]],
		};
		const { container } = show(scatter);
		const [a, b] = [...container.querySelectorAll("[data-scatter-callout]")];
		expect(a.textContent).toBe("Alpha");
		expect(b.textContent).toBe("Alpha Two");
		const ys = [a, b].map((node) => Number(node.getAttribute("y")));
		expect(Math.abs(ys[1] - ys[0])).toBeGreaterThanOrEqual(14);
	});

	it("names highlighted heatmap columns in ink and in the chart description", () => {
		const heat: InlineUi = {
			type: "heatmap",
			title: "Pass rates",
			columns: ["Coding", "Math"],
			rowLabels: ["Kimi K3.2 Flash", "GPT-6.2 Sol"],
			rows: [[68, 61], [75, 70]],
			highlight: ["Kimi K3.2 Flash"],
			highlightColumns: ["Math"],
		};
		const { container } = show(heat);
		const plot = container.querySelector('[data-inline-plot="heatmap"]')!;
		const labels = [...plot.querySelectorAll("[data-x-label]")];
		expect(labels[0].getAttribute("class")).toContain("fill-ink-muted");
		expect(labels[1].getAttribute("class")).toContain("fill-ink");
		expect(labels[1].getAttribute("class")).toContain("font-semibold");
		const disclosure = screen.getByRole("table", { name: "Pass rates", hidden: true });
		// Rows in the highlighted column are emphasised too, then the column name.
		expect(disclosure.querySelector("caption")?.textContent).toBe("Kimi K3.2 Flash, GPT-6.2 Sol, Math");
	});
});
