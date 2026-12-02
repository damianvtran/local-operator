// @vitest-environment happy-dom
//
// The RENDERED half of the history-fold convergence. The python fold now
// emits rows the phone never used to receive (refusals, failed turns,
// unattended gate timeouts, refused compactions) plus two new `details`
// fields — `severity` on a notice and `user_run` on a tool row. A fold that
// emits a field no renderer reads is a fix that does not reach the user, so
// these tests render the REAL Transcript component over the REAL fold's
// output shape and assert what a person would actually see.
//
// The fixtures below are the verbatim JSON the python fold produced for one
// session containing every restored row (see the PR's before/after evidence);
// keeping them as literal rows rather than hand-built objects is what makes
// this a test of the contract between the two halves rather than of a mock.
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { Transcript } from "./components/transcript";
import type { TranscriptEntry } from "./types";

vi.mock("./api", () => ({
	getHistory: vi.fn(async () => ({ entries: [], has_more: false })),
	getSubagentHistory: vi.fn(async () => ({ entries: [], has_more: false })),
	imageUrl: vi.fn(() => ""),
}));

afterEach(cleanup);

function entry(over: Partial<TranscriptEntry>): TranscriptEntry {
	return {
		id: "e1",
		kind: "notice",
		text: "",
		tool_call_id: "",
		tool_name: "",
		tool_state: "done",
		summary: "",
		intent: "",
		diff_added: 0,
		diff_removed: 0,
		elapsed_s: 0,
		error: "",
		details: {},
		final: true,
		...over,
	};
}

describe("rows the phone used to drop entirely", () => {
	it("shows a refusal, a failed turn and a gate timeout", () => {
		render(
			<Transcript
				pid="1"
				entries={[
					entry({ id: "a", kind: "assistant", text: "I started to answer but" }),
					entry({ id: "b", text: "content policy", details: { severity: "error" } }),
					entry({ id: "c", text: "turn failed", details: { severity: "error" } }),
					entry({
						id: "d",
						text: "waited 2h for approval with nobody attached, then denied it — bash · rm -rf /x",
						details: { severity: "warning" },
					}),
				]}
			/>,
		);

		// Each was invisible on the phone before this change.
		expect(screen.getByText("content policy")).toBeTruthy();
		expect(screen.getByText("turn failed")).toBeTruthy();
		expect(screen.getByText(/waited 2h for approval/)).toBeTruthy();
	});

	it("tints a notice by severity rather than flattening every row to grey", () => {
		// The severity distinction is the POINT of D7: a compaction that was
		// declined and one that FAILED are different things to the person
		// deciding what to do next, and one ink for both loses that.
		render(
			<Transcript
				pid="1"
				entries={[
					entry({ id: "a", text: "compaction failed", details: { severity: "error" } }),
					entry({ id: "b", text: "compaction skipped", details: { severity: "warning" } }),
					entry({ id: "c", text: "an ordinary receipt" }),
				]}
			/>,
		);

		/* The tint sits on the notice ROW, not on the text node: the row is
		   `<p class="…text-danger"><span aria-hidden>✗</span><span>text</span></p>`,
		   so the severity class lives on the text span's parent. */
		const row = (text: string) => screen.getByText(text).parentElement;

		expect(row("compaction failed")?.className).toContain("text-danger");
		expect(row("compaction skipped")?.className).toContain("text-warning");
		// Negative control: an unmarked notice keeps the quiet default rather
		// than acquiring the loudest ink in the palette.
		expect(row("an ordinary receipt")?.className).toContain("text-ink-dim");
	});

	it("fronts a notice with a glyph so severity survives losing colour", () => {
		/* Design D2: severity was HUE-ONLY here. danger-vs-ink-dim measures
		   1.30:1, and across all 31 themes those two sit within 1.6:1 on 30 of
		   them (1.00:1 on six) — so in grayscale a failure and a routine
		   receipt were one indistinguishable grey, while the TUI survived
		   desaturation because it fronts every notice with ✗/!/·. */
		render(
			<Transcript
				pid="1"
				entries={[
					entry({ id: "a", text: "compaction failed", details: { severity: "error" } }),
					entry({ id: "b", text: "compaction skipped", details: { severity: "warning" } }),
					entry({ id: "c", text: "an ordinary receipt" }),
				]}
			/>,
		);

		const glyphOf = (text: string) =>
			screen.getByText(text).parentElement?.textContent?.trimStart()[0];

		// The TUI's NOTICE_GLYPHS grammar exactly (transcript.py).
		expect(glyphOf("compaction failed")).toBe("✗");
		expect(glyphOf("compaction skipped")).toBe("!");
		expect(glyphOf("an ordinary receipt")).toBe("·");
	});

	it("splits the legacy Wake line so disclosure shows only the newly revealed prompt", () => {
		const { container } = render(
			<Transcript
				pid="1"
				entries={[
					entry({
						id: "a",
						text: "w-9 (1, every 6h) — Check the deploy pipeline",
						details: { notice_kind: "wake" },
					}),
				]}
			/>,
		);

		const trigger = container.querySelector<HTMLButtonElement>('[data-calm-receipt="wake"] > button')!;
		expect(trigger).not.toBeNull();
		expect(trigger.textContent).toBe("Wake · w-9 (1, every 6h)");
		expect(trigger.className).toContain("min-h-11");
		expect(trigger.querySelector("[data-tool-group-chevron]")).not.toBeNull();
		expect(screen.queryByText("Check the deploy pipeline")).toBeNull();
		expect(trigger.textContent).not.toContain("○");
		expect(trigger.className).not.toContain("text-danger");
		fireEvent.click(trigger);
		expect(
			container.querySelector('[data-calm-receipt-body] bdi[dir="auto"]')?.textContent,
		).toBe("Check the deploy pipeline");
	});

	it("does not treat an em dash in old plain Wake prose as an envelope boundary", () => {
		const prose = "The report is ready — check the final summary.";
		const { container } = render(<Transcript pid="1" entries={[entry({
			text: prose, details: { notice_kind: "wake" },
		})]} />);
		const trigger = screen.getByRole("button", { name: "Wake" });
		fireEvent.click(trigger);
		expect(container.querySelector("[data-calm-receipt-body] bdi")?.textContent).toBe(prose);
	});

	it.each([
		"Check the report.",
		`${"Confirm the next check in sequence. ".repeat(9)}Do not miss this final instruction.`,
	])("reveals the entire available Wake body on the producer wire (%s)", (body) => {
		const headline = "QA🕒 (1)";
		const { container } = render(<Transcript pid="1" entries={[entry({
			text: `${headline} — ${body}`,
			details: { notice_kind: "wake", wake_headline_chars: Array.from(headline).length },
		})]} />);
		const trigger = screen.getByRole("button", { name: `Wake · ${headline}` });
		expect(container.querySelector("[data-calm-receipt-body]")).toBeNull();
		fireEvent.click(trigger);
		expect(container.querySelector("[data-calm-receipt-body] bdi")?.textContent).toBe(body);
	});

	it.each([
		["w-9 (1)", undefined, "Wake · w-9 (1)"],
		["w-9 (1) — w-9 (1)", 7, "Wake · w-9 (1)"],
		["QA — paired wake (1)", 20, "Wake · QA — paired wake (1)"],
		["[object Object]", undefined, "Wake"],
		["(alarm) Scheduled wake w-9 (1)", undefined, "Wake"],
		["Synthetic notice with an invalid split", -1, "Wake"],
	] as const)("keeps a Wake without usable distinct detail static (%s)", (text, split, label) => {
		const { container } = render(<Transcript pid="1" entries={[entry({
			text, details: { notice_kind: "wake", wake_headline_chars: split },
		})]} />);
		const receipt = container.querySelector('[data-calm-receipt="wake"]')!;
		expect(receipt.textContent).toBe(label);
		expect(receipt.querySelector("button, [data-tool-group-chevron]")).toBeNull();
	});

	it("treats legacy Wake aliases as static even with the real Urdu catalogue", async () => {
		vi.resetModules();
		const { resolveInitialLocale } = await import("./store");
		const { Transcript: LocalizedTranscript } = await import("./components/transcript");
		const { lang, dir } = document.documentElement;
		vi.stubGlobal("fetch", vi.fn(async () => new Response('event: config\ndata: {"language":"ur"}\n\n')));
		try {
			await resolveInitialLocale();
			expect(document.documentElement.dir).toBe("rtl");
			for (const text of [" WAKE ", "wake_prompt", "بیداری", " \u202e "]) {
				const { container, unmount } = render(<LocalizedTranscript pid="1" entries={[entry({
					text, details: { notice_kind: "wake" },
				})]} />);
				const receipt = container.querySelector('[data-calm-receipt="wake"]')!;
				expect(receipt.textContent).toBe("بیداری");
				expect(receipt.querySelector("button, [data-tool-group-chevron]")).toBeNull();
				unmount();
			}
		} finally {
			vi.unstubAllGlobals();
			document.documentElement.lang = lang;
			document.documentElement.dir = dir;
		}
	});

	it("inks an explicit `info` notice the same as an unmarked one", () => {
		/* Review round 2 MINOR-2: written as three branches
		   (error / warning / !severity), an explicit `severity: "info"` fell
		   through ALL of them and rendered with no ink class at all — while
		   NOTICE_GLYPHS does handle `info`, so the glyph table and the ink
		   renderer disagreed about one tier. Latent (nothing emits it today)
		   and the same shape as the typed-but-unread `notice_kind` above:
		   a declared case the renderer drops. */
		render(
			<Transcript
				pid="1"
				entries={[
					entry({ id: "a", text: "explicitly info", details: { severity: "info" } }),
					entry({ id: "b", text: "unmarked" }),
				]}
			/>,
		);

		const row = (text: string) => screen.getByText(text).parentElement;
		// The point is that the two agree — `info` IS the default tier.
		expect(row("explicitly info")?.className).toContain("text-ink-dim");
		expect(row("unmarked")?.className).toContain("text-ink-dim");
		expect(row("explicitly info")?.className).toBe(row("unmarked")?.className);
	});

	it("gives every notice glyph one fixed column so the text starts on one edge", () => {
		/* Design D12: the marker span was bare `shrink-0`, so in the
		   PROPORTIONAL body font each glyph sized to its own advance width and
		   the text beside it started anywhere across a 7.6px range
		   (21.6→29.1px) — worst on the highest-severity rows. `w-4 text-center
		   font-mono` is the column recipe `tool-row.tsx` already uses; asserted
		   as classes because jsdom has no layout engine, with the measured
		   spread (7.6px → 0.0px) recorded on the PR. Grouped wakes keep their
		   `○` glyph inside the expanded quiet group. */
		const { container } = render(
			<Transcript
				pid="1"
				entries={[
					entry({ id: "a", text: "compaction failed", details: { severity: "error" } }),
					entry({ id: "b", text: "compaction skipped", details: { severity: "warning" } }),
					entry({ id: "c", text: "an ordinary receipt" }),
					entry({ id: "d", text: "first wake fired", details: { notice_kind: "wake" } }),
					entry({ id: "e", text: "second wake fired", details: { notice_kind: "wake" } }),
				]}
			/>,
		);

		const groupBtn = container.querySelector<HTMLButtonElement>(
			"[data-condense-header], [data-quiet-group] > button",
		)!;
		expect(groupBtn).not.toBeNull();
		fireEvent.click(groupBtn);

		for (const text of [
			"compaction failed",
			"compaction skipped",
			"an ordinary receipt",
			"first wake fired",
		]) {
			const marker = screen.getByText(text).parentElement?.firstElementChild;
			expect(marker?.className).toContain("w-4");
			expect(marker?.className).toContain("text-center");
			expect(marker?.className).toContain("font-mono");
		}
		expect(screen.getByText("first wake fired").parentElement?.textContent?.trimStart()[0]).toBe("○");
	});
});

describe("a hub steer never leaks its envelope", () => {
	it("renders the parent's own words behind a calm disclosure without leaking its envelope", () => {
		render(
			<Transcript
				pid="1"
				entries={[entry({ id: "a", kind: "parent_message", text: "focus on the parser", details: {direction: "to_child", body: "focus on the parser", text: "<parent-message>model envelope</parent-message>", steer: true} })]}
			/>,
		);

		expect(screen.queryByText("focus on the parser")).toBeNull();
		expect(screen.queryByText(/Hub · From/)).toBeNull();
		// Unnamed hub receipts fall back to localized "Peer message", never hardcoded English "Parent".
		fireEvent.click(screen.getByText("Peer message").closest("button")!);
		expect(screen.getByText("focus on the parser")).toBeTruthy();
		expect(screen.getByText(/Steered/)).toBeTruthy();
		expect(document.body.textContent).not.toContain("<parent-message>");
	});
});

describe("tool rows", () => {
	it("shows an unanswered call as interrupted, not as succeeded", () => {
		// D10: `–` is the interrupted glyph, `✓` the success one. A call that
		// never returned wearing a ✓ is the phone asserting an outcome nobody
		// observed.
		const { container } = render(
			<Transcript
				pid="1"
				entries={[
					entry({
						id: "a",
						kind: "tool",
						tool_name: "read",
						tool_call_id: "t9",
						tool_state: "interrupted",
						summary: "/var/log/deploy.log",
					}),
				]}
			/>,
		);

		fireEvent.click(container.querySelector("[data-condense-header]")!);
		expect(screen.getByText("–")).toBeTruthy();
		expect(screen.queryByText("✓")).toBeNull();
	});

	it("opens a bang-mode card expanded and leaves a model call collapsed", () => {
		// D11: the user typed `! ls -la` and is waiting to read its output.
		const rows = [
			entry({
				id: "a",
				kind: "tool",
				tool_name: "bash",
				tool_call_id: "sh1",
				summary: "ls -la",
				details: { user_run: true, output: "total 0\ndrwxr-xr-x" },
			}),
			entry({
				id: "b",
				kind: "tool",
				tool_name: "bash",
				tool_call_id: "m1",
				summary: "make deploy",
				details: { output: "MODEL RAN THIS" },
			}),
		];
		render(<Transcript pid="1" entries={rows} />);

		// The user's own command shows its output without a tap...
		expect(screen.getByText(/drwxr-xr-x/)).toBeTruthy();
		// ...while the model's call stays one line until asked.
		expect(screen.queryByText(/MODEL RAN THIS/)).toBeNull();
	});
});
