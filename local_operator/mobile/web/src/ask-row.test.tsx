// @vitest-environment happy-dom
//
// The transcript's ask rows (`ask_response` / `ask_timeout`, design §4/§5).
// One line at rest, carrying the SHARED copy the runtime wrote (`harness/rows.py`)
// — the phone must not paraphrase it — and a disclosure that shows the
// structured Q&A, with a secret answer rendered as the key the runtime stored
// and never a value.
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import { AskRow } from "./components/ask-row";
import type { TranscriptEntry } from "./types";

function entry(patch: Partial<TranscriptEntry> = {}): TranscriptEntry {
	return {
		id: "e1",
		kind: "ask_response",
		text: "Answered — delivering (ask ask-1)",
		tool_call_id: "",
		tool_name: "",
		tool_state: "done",
		summary: "",
		intent: "",
		diff_added: 0,
		diff_removed: 0,
		elapsed_s: 0,
		error: "",
		details: {
			ask_id: "ask-1",
			status: "answered",
			questions: [
				{
					id: "q1",
					question: "ship the fix?",
					options: [{ label: "yes", description: "merge it today" }],
					multi: false,
					secret: false,
					persist: false,
				},
			],
			answers: { q1: ["yes"] },
		},
		final: true,
		...patch,
	} as TranscriptEntry;
}

afterEach(() => cleanup());

describe("AskRow", () => {
	it("rests as the runtime's own one-liner and expands to the Q&A", () => {
		render(<AskRow entry={entry()} />);
		expect(screen.getByText("Answered — delivering (ask ask-1)")).toBeTruthy();
		expect(screen.queryByText("ship the fix?")).toBeNull();
		fireEvent.click(screen.getByRole("button"));
		expect(screen.getByText("ship the fix?")).toBeTruthy();
		expect(screen.getByText("yes — merge it today")).toBeTruthy();
	});

	it("separates a typed answer from an option's description in a multi answer", () => {
		/* U3/U7: `label — description` followed by `, typed text` ran the option's
		   description into the user's own words. The same ` · ` separator as the
		   card's receipt keeps the two readable. */
		render(
			<AskRow
				entry={entry({
					details: {
						ask_id: "ask-1",
						status: "answered",
						questions: [
							{
								id: "q1",
								question: "which surfaces?",
								options: [{ label: "phone", description: "the phone bundle" }],
								multi: true,
								secret: false,
								persist: false,
							},
						],
						answers: { q1: ["phone", "also the terminal"] },
					},
				})}
			/>,
		);
		fireEvent.click(screen.getByRole("button"));
		expect(screen.getByText("phone — the phone bundle · also the terminal")).toBeTruthy();
	});

	it("renders a late answer as late, in warning ink", () => {
		render(
			<AskRow
				entry={entry({ text: "Answered late — the agent was told (ask ask-1)", details: { ...entry().details, status: "late", severity: "warning" } })}
			/>,
		);
		expect(screen.getByTestId("ask-row").getAttribute("data-ask-status")).toBe("late");
	});

	it("shows a secret answer as the stored KEY, never a value", () => {
		render(
			<AskRow
				entry={entry({
					details: {
						ask_id: "ask-1",
						status: "answered",
						questions: [
							{
								id: "q1",
								question: "the token?",
								options: [],
								multi: false,
								secret: true,
								persist: false,
							},
						],
						answers: { q1: ["LINEAR_TOKEN"] },
					},
				})}
			/>,
		);
		fireEvent.click(screen.getByRole("button"));
		expect(screen.getByText("LINEAR_TOKEN")).toBeTruthy();
	});

	it("labels a timeout's expansion as what the AGENT was told", () => {
		render(
			<AskRow
				entry={entry({
					kind: "ask_timeout",
					text: "Timed out after 42m — the agent goes ahead without your answer (ask ask-1)",
					details: {
						ask_id: "ask-1",
						status: "timed_out",
						severity: "warning",
						waited_s: 2520,
						urgent: false,
						text: "Proceed without it: use your recommended option.",
					},
				})}
			/>,
		);
		fireEvent.click(screen.getByRole("button"));
		expect(screen.getByText("What the agent was told")).toBeTruthy();
		expect(screen.getByText(/Proceed without it/)).toBeTruthy();
	});

	it("renders ask_timeout as a bordered card with questions, clock badge, formatted notice, and accessible disclosure", () => {
		const { container } = render(
			<AskRow
				entry={entry({
					kind: "ask_timeout",
					text: 'a-745e · "Which region?" — Timed out after 15m',
					details: {
						ask_id: "a-745e",
						status: "timed_out",
						severity: "warning",
						waited_s: 900,
						urgent: false,
						lapsed_while_stopped: true,
						questions: [
							{ question: "Which region should we deploy to?" },
							{ question: "Enable canary rollout?" },
						],
						text: "Proceed without user input using us-east-1.",
					},
				})}
			/>,
		);

		const card = screen.getByTestId("ask-row");
		expect(card.getAttribute("data-ask-id")).toBe("a-745e");
		expect(card.getAttribute("data-ask-status")).toBe("timed_out");
		expect(card.hasAttribute("data-ask-timeout-card")).toBe(true);
		expect(card.className).toContain("rounded-lg");
		expect(card.className).toContain("border");
		expect(card.className).toContain("border-hairline");
		expect(card.className).toContain("bg-surface/50");

		// Original questions render in prominent medium primary ink wrapped in <bdi dir="auto">.
		const questionBdis = [
			...container.querySelectorAll('[data-ask-timeout-questions] bdi[dir="auto"]'),
		];
		expect(questionBdis.map((el) => el.textContent)).toEqual([
			"Which region should we deploy to?",
			"Enable canary rollout?",
		]);
		expect(screen.getByText("1/2")).toBeTruthy();
		expect(screen.getByText("2/2")).toBeTruthy();

		// Timed-out badge carries the localized warning copy + clock SVG beside formatted entry.text.
		const badge = container.querySelector<HTMLElement>("[data-ask-timeout-badge]")!;
		expect(badge.textContent).toContain("Timed out");
		expect(badge.querySelector("svg")).not.toBeNull();
		expect(screen.getByText('a-745e · "Which region?" — Timed out after 15m')).toBeTruthy();

		// Expandable "What the agent was told" button meets 44px touch floor, carries inline chevron and focus-visible ring.
		const toggle = screen.getByRole("button");
		expect(toggle.className).toContain("min-h-11");
		expect(toggle.className).toContain("focus-visible:outline-accent");
		expect(toggle.getAttribute("aria-expanded")).toBe("false");
		expect(toggle.querySelector("[data-tool-group-chevron] svg")).not.toBeNull();
		expect(screen.queryByText(/Proceed without user input/)).toBeNull();

		fireEvent.click(toggle);
		expect(toggle.getAttribute("aria-expanded")).toBe("true");
		expect(
			container.querySelector('[data-ask-timeout-told] bdi[dir="auto"]')?.textContent,
		).toBe("Proceed without user input using us-east-1.");
	});

	it.each([
		["secret", { question: "Synthetic secret prompt", secret: true }],
		["Bridge", { question: "Synthetic external words", question_id: "tm_fixture_request", bridge: { generation: "fixture-scope" } }],
	])("hides the entire mixed-version question block if one member is %s", (_kind, privateQuestion) => {
		const summary = "a-0001 — Timed out after 5m";
		const { container } = render(
			<AskRow entry={entry({
				kind: "ask_timeout",
				text: summary,
				details: {
					ask_id: "a-0001",
					questions: [{ question: "Synthetic public half?" }, privateQuestion],
					severity: "warning",
					text: "The safe recipient notice.",
				},
			})} />,
		);
		expect(container.querySelector("[data-ask-timeout-card]")).not.toBeNull();
		expect(container.querySelector("[data-ask-timeout-questions]")).toBeNull();
		expect(screen.getByText(summary)).toBeTruthy();
		fireEvent.click(screen.getByRole("button"));
		expect(screen.getByText("The safe recipient notice.")).toBeTruthy();
		expect(container.textContent).not.toMatch(/Synthetic|fixture-scope/);
	});

	it("keeps ordinary prompts and a browser site prompt from a mixed-version wire", () => {
		const site = {
			question: "Allow access to https://fixture.example from the synthetic runner?",
			question_id: "site:v1:fixture-digest",
			site: { node_device_id: "fixture-node-id" },
		};
		const { container } = render(
			<AskRow entry={entry({ kind: "ask_timeout", details: {
				questions: [{ question: "Check the report?" }, site],
			} })} />,
		);
		const prompts = container.querySelectorAll("[data-ask-timeout-questions] bdi");
		expect(Array.from(prompts, (prompt) => prompt.textContent)).toEqual([
			"Check the report?", site.question,
		]);
		expect(container.textContent).not.toContain("fixture-node-id");
	});

	it("omits empty question block and empty disclosure on minimal ask_timeout rows", () => {
		const { container } = render(
			<AskRow
				entry={entry({
					kind: "ask_timeout",
					text: "a-0001 — Timed out after 5m",
					details: {
						ask_id: "a-0001",
						status: "timed_out",
						severity: "warning",
						waited_s: 300,
						urgent: false,
						questions: [],
						text: "",
					},
				})}
			/>,
		);
		expect(container.querySelector("[data-ask-timeout-questions]")).toBeNull();
		expect(screen.queryByRole("button")).toBeNull();
		expect(screen.getByText("Timed out")).toBeTruthy();
		expect(screen.getByText("a-0001 — Timed out after 5m")).toBeTruthy();
	});

	it("handles plain-string and malformed questions without [object Object] and suppresses duplicate told copy", () => {
		const summaryText = "a-9999 — Timed out after 10m";
		const { container } = render(
			<AskRow
				entry={entry({
					kind: "ask_timeout",
					text: summaryText,
					details: {
						ask_id: "a-9999",
						status: "timed_out",
						severity: "warning",
						waited_s: 600,
						urgent: false,
						questions: [
							"Deploy to staging?" as unknown as never,
							{ id: "q-bad", question: { nested: true } } as unknown as never,
							{ id: "q2", question: "Run migrations?", options: [], multi: false, secret: false, persist: false },
						],
						// Identical (up to whitespace) to the card's summary text -> suppress redundant disclosure.
						text: "  a-9999 — Timed out after   10m  ",
					},
				})}
			/>,
		);
		const questionBdis = [
			...container.querySelectorAll('[data-ask-timeout-questions] bdi[dir="auto"]'),
		];
		expect(questionBdis.map((el) => el.textContent)).toEqual([
			"Deploy to staging?",
			"Run migrations?",
		]);
		expect(container.textContent).not.toContain("[object Object]");
		expect(screen.queryByRole("button")).toBeNull();
	});
});
