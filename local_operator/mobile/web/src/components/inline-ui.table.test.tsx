// @vitest-environment happy-dom
/**
 * Mobile inline table and inline-visual emphasis (design review D1–D9, m4):
 * the borderless search row under the title, the three-state sort whose third
 * click restores the authored order, the search-only clear action, the
 * empty-state row, the desktop's exact GFM copy payload, the accent wash on a
 * highlighted row, on-plot scatter callout names, and a highlighted heatmap
 * column label.
 */
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { InlineUi } from "../inline-ui-parts";
import { estimateWidth } from "../lib/chart-geometry";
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

	it("shows Clear search only while searching, and clears only the query", () => {
		const { container } = show(table);
		const clear = () => screen.queryByRole("button", { name: "Clear search" });
		expect(clear()).toBeNull();
		// A sort is not a search: sort-only state never shows the Clear search label.
		fireEvent.click(screen.getByRole("button", { name: "Score" }));
		expect(clear()).toBeNull();
		expect(screen.getByRole("button", { name: "Score" }).closest("th")!.getAttribute("aria-sort")).toBe("ascending");

		openSearch();
		const input = screen.getByRole("searchbox", { name: "Search" });
		fireEvent.change(input, { target: { value: "ok" } });
		expect(clear()).toBeTruthy();
		expect(cellTexts(container)).toHaveLength(2);

		fireEvent.click(clear()!);
		expect((screen.getByRole("searchbox", { name: "Search" }) as HTMLInputElement).value).toBe("");
		expect(clear()).toBeNull();
		// The sort stays: the sorted column header owns its own reset (third click).
		expect(screen.getByRole("button", { name: "Score" }).closest("th")!.getAttribute("aria-sort")).toBe("ascending");
		expect(cellTexts(container).map((row) => row[1])).toEqual(["86", "88.4", "91"]);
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

	it("D1: callouts at the min/max y edges clamp apart and stay inside the plot", () => {
		const scatter: InlineUi = {
			type: "scatter",
			title: "Edges",
			xLabel: "Cost",
			yLabel: "Score",
			data: [[1, 0], [1.02, 0], [1, 100], [1.02, 100], [10, 50]],
			labels: ["GPT-6.2 Sol preview", "GPT-6.2 Sol", "Kimi K3.2 Flash v2", "Kimi K3.2 Flash", "Other point"],
			highlight: [[1, 0], [1.02, 0], [1, 100], [1.02, 100]],
		};
		const { container } = show(scatter);
		const plot = container.querySelector('[data-inline-plot="scatter"]')!;
		const callouts = [...plot.querySelectorAll("[data-scatter-callout]")];
		expect(callouts).toHaveLength(4);
		const width = Number(plot.getAttribute("width"));
		const height = Number(plot.getAttribute("height"));
		const top = 12; // MARGIN.top
		const bottom = height - 24; // MARGIN.bottom
		// Y-axis tick labels sit 8px left of the plot gutter.
		const tick = plot.querySelector('text[text-anchor="end"][dominant-baseline="central"]')!;
		const plotLeft = Number(tick.getAttribute("x")) + 8;
		const plotRight = width - 12;
		const boxes = callouts.map((node) => {
			const x = Number(node.getAttribute("x"));
			const y = Number(node.getAttribute("y"));
			const w = estimateWidth(node.textContent ?? "");
			const left = node.getAttribute("text-anchor") === "end" ? x - w : x;
			return { left, right: left + w, top: y - 11, bottom: y + 4, y, text: node.textContent };
		});
		for (const box of boxes) {
			expect(box.left, `${box.text} left`).toBeGreaterThanOrEqual(plotLeft - 0.5);
			expect(box.right, `${box.text} right`).toBeLessThanOrEqual(plotRight + 0.5);
			expect(box.top, `${box.text} top`).toBeGreaterThanOrEqual(top - 0.5);
			expect(box.bottom, `${box.text} bottom`).toBeLessThanOrEqual(bottom + 0.5);
		}
		for (let a = 0; a < boxes.length; a++) {
			for (let b = a + 1; b < boxes.length; b++) {
				const vertical = boxes[a].top < boxes[b].bottom - 0.5 && boxes[b].top < boxes[a].bottom - 0.5;
				const horizontal = boxes[a].left < boxes[b].right - 0.5 && boxes[b].left < boxes[a].right - 0.5;
				expect(vertical && horizontal, `${boxes[a].text} overprints ${boxes[b].text}`).toBe(false);
			}
		}
		// The top pair and the bottom pair each get distinct clamped rows.
		const topYs = boxes.filter((box) => box.text?.startsWith("Kimi")).map((box) => box.y);
		const bottomYs = boxes.filter((box) => box.text?.startsWith("GPT")).map((box) => box.y);
		expect(Math.abs(topYs[0] - topYs[1])).toBeGreaterThanOrEqual(14);
		expect(Math.abs(bottomYs[0] - bottomYs[1])).toBeGreaterThanOrEqual(14);
	});

	it("measures scatter callouts at their semibold weight so boxes never overlap or leave the plot", () => {
		// happy-dom has no canvas, so measure() would fall back to the flat
		// 6.6px/char estimate — wider than a real face and blind to weight.
		// Stub the shared measuring context with a weight-aware one: the 400
		// width stays the estimate every other test already sees, and 600 (what
		// font-semibold paints) is 3% wider, as semibold glyphs really are.
		const semiboldScale = 1.03;
		const canvas = {
			font: "400 12px sans-serif",
			measureText(this: { font: string }, text: string) {
				return { width: estimateWidth(text) * (Number.parseInt(this.font, 10) >= 600 ? semiboldScale : 1) };
			},
		};
		const getContext = vi.spyOn(HTMLCanvasElement.prototype, "getContext")
			.mockReturnValue(canvas as unknown as CanvasRenderingContext2D);
		try {
			// At the 360px phone width the first two names sit 1.4px apart at
			// regular weight — no collision at 400, 2.4px of joined glyphs at
			// 600 — and the third name's regular-width box ends 3.3px inside
			// the plot while its semibold glyphs run 1.1px past the edge.
			const scatter: InlineUi = {
				type: "scatter",
				title: "Pareto",
				xLabel: "Cost",
				yLabel: "Score",
				data: [[10, 50], [11.62, 50], [12, 50], [14, 50]],
				labels: ["DeepSeek V4.1 Flash", "Qwen 4 Max", "GPT-6.2 Sol preview v2", "Other point"],
				highlight: [[10, 50], [11.62, 50], [12, 50]],
			};
			const { container } = show(scatter);
			const plot = container.querySelector('[data-inline-plot="scatter"]')!;
			const callouts = [...plot.querySelectorAll("[data-scatter-callout]")];
			expect(callouts).toHaveLength(3);
			const width = Number(plot.getAttribute("width"));
			const tick = plot.querySelector('text[text-anchor="end"][dominant-baseline="central"]')!;
			const plotLeft = Number(tick.getAttribute("x")) + 8;
			const plotRight = width - 12;
			const boxes = callouts.map((node) => {
				const x = Number(node.getAttribute("x"));
				const y = Number(node.getAttribute("y"));
				const w = estimateWidth(node.textContent ?? "") * semiboldScale;
				const left = node.getAttribute("text-anchor") === "end" ? x - w : x;
				return { left, right: left + w, top: y - 11, bottom: y + 4, y, text: node.textContent };
			});
			for (const box of boxes) {
				expect(box.left, `${box.text} left`).toBeGreaterThanOrEqual(plotLeft - 0.5);
				expect(box.right, `${box.text} right`).toBeLessThanOrEqual(plotRight + 0.5);
			}
			for (let a = 0; a < boxes.length; a++) {
				for (let b = a + 1; b < boxes.length; b++) {
					const vertical = boxes[a].top < boxes[b].bottom - 0.5 && boxes[b].top < boxes[a].bottom - 0.5;
					const horizontal = boxes[a].left < boxes[b].right - 0.5 && boxes[b].left < boxes[a].right - 0.5;
					expect(vertical && horizontal, `${boxes[a].text} overprints ${boxes[b].text}`).toBe(false);
				}
			}
			// The third name flips to the left of its point instead of overrunning the plot.
			expect(plot.querySelector('[data-scatter-callout="GPT-6.2 Sol preview v2"]')!.getAttribute("text-anchor")).toBe("end");
		} finally {
			getContext.mockRestore();
		}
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
