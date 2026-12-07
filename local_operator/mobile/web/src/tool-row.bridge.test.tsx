// @vitest-environment happy-dom
//
// The phone's Team Bridge tool row. The FACTS (`details.bridge_row`, from
// `harness/rows.py::bridge_row`) and the WORDS (`details.bridge_copy`, rendered
// by the daemon from `wire.tool_rows.bridge`) are both server-side; this pins
// the renderer's half: the bridge glyph, an inbox-only send reading as a caveat
// with its MessageSquareOff mark (never success), a refusal in danger ink, the
// expansion's headline / markdown body / outcome sentence, and no opaque
// `bcv_`/`ep_` id ever reaching the headline.
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { Transcript } from "./components/transcript";
import { ToolRow } from "./components/tool-row";
import type { BridgeRowCopy, BridgeRowFacts, TranscriptEntry } from "./types";

vi.mock("./api", () => ({
	getHistory: vi.fn(async () => ({ entries: [], has_more: false })),
	getSubagentHistory: vi.fn(async () => ({ entries: [], has_more: false })),
	imageUrl: vi.fn(() => ""),
}));

afterEach(cleanup);

/* The daemon's rendered words for each outcome, as `bridge_copy.py` emits them. */
const WORD: Record<string, string> = {
	inbox_only: "not posted to a conversation",
	refused: "refused",
	failed: "failed",
	unconfirmed: "delivery unconfirmed",
	awaiting_acceptance: "awaiting acceptance",
};

function copyFor(facts?: BridgeRowFacts, over: BridgeRowCopy = {}): BridgeRowCopy | undefined {
	if (!facts) return undefined;
	const word = facts.outcome ? WORD[facts.outcome] : "";
	return {
		outcome: word && facts.code ? `${word} · ${facts.code}` : word,
		headline: "",
		outcome_sentence: "",
		...over,
	};
}

function entry(
	over: Partial<TranscriptEntry>,
	facts?: BridgeRowFacts,
	args?: Record<string, unknown>,
	copy?: BridgeRowCopy,
): TranscriptEntry {
	return {
		id: "e1",
		kind: "tool",
		text: "",
		tool_call_id: "call_bridge",
		tool_name: "bridge",
		tool_state: "done",
		summary: "post · #release",
		intent: "",
		diff_added: 0,
		diff_removed: 0,
		elapsed_s: 0,
		error: "",
		details: {
			...(facts ? { bridge_row: facts, bridge_copy: copyFor(facts, copy) } : {}),
			...(args ? { args } : {}),
		},
		final: false,
		...over,
	};
}

const POST: BridgeRowFacts = {
	op: "channel_post",
	action: "post",
	target: { kind: "channel", label: "#release" },
	preview: "Shipping 0.93",
	count: null,
	emoji: null,
	outcome: null,
	code: null,
};

describe("the phone's bridge tool row", () => {
	it("leads with the messages-square glyph and the server summary", () => {
		const { container } = render(<ToolRow entry={entry({}, POST)} />);
		expect(container.querySelector('svg[data-icon="messages-square"]')).toBeTruthy();
		expect(screen.getByText("post · #release")).toBeTruthy();
		/* An ordinary landed post carries no outcome chip: ✓ already says it. */
		expect(container.querySelector("[data-bridge-outcome]")).toBeNull();
	});

	it("never paints the glyph on another tool", () => {
		const { container } = render(<ToolRow entry={entry({ tool_name: "sessions" })} />);
		expect(container.querySelector('svg[data-icon="messages-square"]')).toBeNull();
	});

	it("states an inbox-only send as a caveat in warning ink, not success", () => {
		const { container } = render(
			<ToolRow entry={entry({ summary: "send · Priya" }, { ...POST, op: "send", target: { kind: "person", label: "Priya" }, outcome: "inbox_only" })} />,
		);
		const chip = container.querySelector('[data-bridge-outcome="inbox_only"]')!;
		expect(chip.textContent).toBe("not posted to a conversation");
		expect(chip.querySelector('svg[data-icon="message-square-off"]')).toBeTruthy();
		expect(chip.className).toContain("text-warning");
		expect(chip.className).not.toContain("text-success");
	});

	it("drops the summary's outcome tail when the chip states it", () => {
		/* The daemon's one-line summary ends with ` · <outcome>` for capless
		   cells; with a chip beside it the caveat would read twice. */
		render(
			<ToolRow
				entry={entry(
					{ summary: "Sent to a teammate · ping · not posted to a conversation" },
					{ ...POST, op: "send", target: { kind: "person", label: null as unknown as string }, outcome: "inbox_only" },
				)}
			/>,
		);
		expect(screen.getByText("Sent to a teammate · ping")).toBeTruthy();
		expect(screen.getAllByText(/not posted to a conversation/).length).toBe(1);
	});

	it("names a refusal with its typed code in danger ink", () => {
		const { container } = render(
			<ToolRow entry={entry({ tool_state: "failed" }, { ...POST, outcome: "refused", code: "not_member" })} />,
		);
		const chip = container.querySelector('[data-bridge-outcome="refused"]')!;
		expect(chip.textContent).toBe("refused · not_member");
		expect(chip.className).toContain("text-danger");
	});

	it("puts unconfirmed and awaiting-acceptance on warning ink without a wash", () => {
		const { container } = render(
			<>
				<ToolRow entry={entry({ id: "a" }, { ...POST, outcome: "unconfirmed" })} />
				<ToolRow entry={entry({ id: "b" }, { ...POST, op: "dm", outcome: "awaiting_acceptance" })} />
			</>,
		);
		const quiet = [...container.querySelectorAll("[data-bridge-outcome]")];
		expect(quiet.map((n) => n.textContent)).toEqual(["delivery unconfirmed", "awaiting acceptance"]);
		/* Design D6: the TUI's amber `warn` tier, not muted ink; no wash, so
		   inbox-only stays the loudest of the three. */
		for (const n of quiet) {
			expect(n.className).toContain("text-warning");
			expect(n.className).not.toContain("bg-warning-wash");
			/* Design round 4, D12: the 40% narrow cap belongs to the long inbox
			   sentence alone. These two words fit 55% at every phone width, so
			   capping them cut `awaiting accepta…` / `refused · not_mem…`. */
			expect(n.className).not.toContain("@max-[24rem]");
		}
		expect(quiet[1].querySelector('svg[data-icon="hourglass"]')).toBeTruthy();
	});

	it("expands to the daemon's headline, the markdown body and the outcome sentence", () => {
		const { container } = render(
			<ToolRow
				entry={entry(
					{ summary: "Sent a DM to Priya Shah · Heads up" },
					{ ...POST, op: "dm", target: { kind: "dm", label: "Priya Shah" }, outcome: "awaiting_acceptance" },
					{ op: "dm", endpoint_id: "ep_01J9ZZ", conversation_id: "bcv_01J9ABCDEF", body: "**Heads up** — the `0.93` cut is *tonight*.", silent: true },
					{
						headline: "Direct message to Priya Shah",
						outcome_sentence: "Posted, but the recipient agent is invited — its owner must accept before it is woken.",
					},
				)}
			/>,
		);
		fireEvent.click(screen.getByRole("button"));
		expect(container.querySelector("[data-bridge-headline]")?.textContent).toBe("Direct message to Priya Shah");
		/* Markdown, not the raw asterisks. */
		expect(container.querySelector("strong")?.textContent).toBe("Heads up");
		expect(container.querySelector("code")?.textContent).toBe("0.93");
		const sentence = container.querySelector("[data-bridge-outcome-sentence]")!;
		expect(sentence.textContent).toMatch(/^Posted, but the recipient agent is invited/);
		expect(sentence.className).toContain("text-warning");
		/* The generic args block keeps only what the expansion did not say. */
		const text = container.textContent ?? "";
		expect(text).toContain("silent");
		expect(text).not.toContain("bcv_01J9ABCDEF");
		expect(text).not.toContain("ep_01J9ZZ");
		expect(text).not.toContain("**Heads up**");
	});

	it("paints no chip when the daemon sent no words (older daemon, shed details)", () => {
		const facts = { ...POST, outcome: "inbox_only" as const };
		const e = entry({}, facts);
		delete e.details.bridge_copy;
		const { container } = render(<ToolRow entry={e} />);
		/* No English guessed on the phone: the server owns the sentence. */
		expect(container.querySelector("[data-bridge-outcome]")).toBeNull();
	});

	it("never surfaces a bridge id in the headline", () => {
		const { container } = render(
			<ToolRow
				entry={entry(
					{ summary: "post · bcv_01J9ABCDEF · bcmsg_77 acc_9 ep_1" },
					{ ...POST, target: { kind: "channel", label: "bcv_01J9ABCDEF" }, outcome: "refused", code: "acc_123" },
					undefined,
					{ outcome: "refused · acc_123" },
				)}
			/>,
		);
		const headline = container.querySelector("button")!.textContent ?? "";
		expect(headline).not.toMatch(/\b(?:bcv|bcmsg|acc|ep)_/);
	});

	it("keeps the summary in the truncating lane inside the transcript", () => {
		const { container } = render(<Transcript pid="1" entries={[entry({ summary: "post · #release · " + "x".repeat(200) }, POST)]} />);
		fireEvent.click(container.querySelector("[data-condense-header]")!);
		const summary = screen.getByText(/post · #release ·/);
		expect(summary.className).toContain("truncate");
		expect(summary.className).toContain("min-w-0");
	});

	it("never paints a caveat row's leading tick in success ink", () => {
		/* Design D1: the ✓ shape stays (nothing failed) but the ink is warning. */
		const { container } = render(
			<>
				<ToolRow entry={entry({ id: "a" }, { ...POST, op: "send", outcome: "inbox_only" })} />
				<ToolRow entry={entry({ id: "b" }, { ...POST, op: "dm", outcome: "awaiting_acceptance" })} />
				<ToolRow entry={entry({ id: "c" }, POST)} />
			</>,
		);
		const glyphs = [...container.querySelectorAll("button > span:first-child")];
		expect(glyphs.map((g) => g.textContent)).toEqual(["✓", "✓", "✓"]);
		expect(glyphs[0].className).toContain("text-warning");
		expect(glyphs[1].className).toContain("text-warning");
		expect(glyphs[0].className).not.toContain("text-success");
		/* The control: a plain landed post keeps the success tick. */
		expect(glyphs[2].className).toContain("text-success");
	});

	it("sheds the name, then the chip words, then the code on a narrow row", () => {
		/* Design D3: the shed is container-query driven (`@max-[18rem]`); this
		   pins the classes and that the words stay in the accessibility tree. */
		const { container } = render(
			<>
				<ToolRow entry={entry({ id: "a" }, { ...POST, op: "send", outcome: "inbox_only" })} />
				<ToolRow entry={entry({ id: "b", tool_state: "failed" }, { ...POST, outcome: "refused", code: "not_member" })} />
			</>,
		);
		const [inbox, refused] = [...container.querySelectorAll("button")];
		expect(inbox.className).toContain("@container");
		const name = [...inbox.querySelectorAll("span")].find((n) => n.textContent === "bridge")!;
		/* D10: the name sheds below 22rem (360/390 rows), before the chip. */
		expect(name.className).toContain("@max-[22rem]:hidden");
		const inboxChip = inbox.querySelector("[data-bridge-outcome]")!;
		const word = [...inboxChip.querySelectorAll("span")].find((n) => n.textContent === "not posted to a conversation")!;
		expect(word.className).toContain("@max-[18rem]:sr-only");
		/* D11: on 360/390 rows the chip cap drops so the freed width reaches
		   the summary - for the inbox chip only (design round 4, D12). */
		expect(inboxChip.className).toContain("@max-[24rem]:max-w-[40%]");
		const refusedChip = refused.querySelector("[data-bridge-outcome]")!;
		/* D12: a verdict chip keeps 55%, so the code is never cut mid-token. */
		expect(refusedChip.className).not.toContain("@max-[24rem]");
		const parts = [...refusedChip.children].map((n) => [n.textContent, n.className]);
		/* `refused` has no mark, so its word never collapses; only the code sheds. */
		expect(parts).toEqual([
			["refused", ""],
			[" · not_member", "@max-[18rem]:hidden"],
		]);
	});

	it("strips a capped outcome tail so the caveat is said once", () => {
		/* Design D5 / QA Q3: the daemon caps the line before the phone sees it. */
		render(
			<ToolRow
				entry={entry(
					{ summary: "Messaged Priya Shah · Heads up - the 0.93 cut lands tonight. · awaiting…" },
					{ ...POST, op: "dm", outcome: "awaiting_acceptance" },
				)}
			/>,
		);
		expect(screen.getByText("Messaged Priya Shah · Heads up - the 0.93 cut lands tonight.")).toBeTruthy();
		const name = screen.getByRole("button").textContent ?? "";
		expect(name.match(/awaiting/g)?.length).toBe(1);
	});

	it.each([
		/* The daemon's real refused line (`_settle_bridge(channel_post,
		   {ok:false, code:"not_member"})`), a coded rate limit, and caps that
		   cut inside the code, inside the word, and to nothing (review round 2,
		   R7 / D9 / Q5; QA O2). */
		["Couldn't post in a conversation · rolling back · refused · not_member", "not_member", "Couldn't post in a conversation · rolling back"],
		["Couldn't post in a conversation · hi · refused · rate_limited", "rate_limited", "Couldn't post in a conversation · hi"],
		["Couldn't post in a conversation · rolling back · refused · not_m…", "not_member", "Couldn't post in a conversation · rolling back"],
		["Couldn't post in a conversation · rolling back · ref…", "not_member", "Couldn't post in a conversation · rolling back"],
		["Couldn't post in a conversation · rolling back · …", "not_member", "Couldn't post in a conversation · rolling back"],
		/* QA round 3, Q6: the cap at the code's first letter when the code
		   starts like the word, the cap right after the inner separator, and
		   the cap inside the separator itself. */
		["Couldn't post in a conversation · rrrr · refused · r…", "rate_limited", "Couldn't post in a conversation · rrrr"],
		["Couldn't post in a conversation · nnnn · refused · …", "not_member", "Couldn't post in a conversation · nnnn"],
		["Couldn't post in a conversation · dddd ·…", "not_member", "Couldn't post in a conversation · dddd"],
	])("strips a refusal's two-segment outcome once: %s", (summary, code, kept) => {
		const { container } = render(
			<ToolRow entry={entry({ tool_state: "failed", summary }, { ...POST, outcome: "refused", code })} />,
		);
		expect(screen.getByText(kept)).toBeTruthy();
		/* The accessible name says the outcome once - the chip's. */
		const name = container.querySelector("button")!.textContent ?? "";
		expect(name.match(/refused/g)?.length).toBe(1);
		expect(name).not.toMatch(/· …/);
	});

	it("strips a cap that landed in the spaces after a single-segment outcome", () => {
		/* Review round 4, R10: this is the shape `.trimEnd()` guards - the cap
		   sits in the spaces right after the outcome WORD, so the untrimmed
		   stub (`not posted to a conversation `) is no longer a prefix of the
		   outcome and the caveat would stay in the summary too. A two-segment
		   refusal matches either way: its text continues ` · <code>`, so even
		   the untrimmed stub is a prefix. */
		const { container } = render(
			<ToolRow
				entry={entry(
					{ summary: "Sent to a teammate · not posted to a conversation   …" },
					{ ...POST, op: "send", outcome: "inbox_only" },
				)}
			/>,
		);
		expect(screen.getByText("Sent to a teammate")).toBeTruthy();
		const name = container.querySelector("button")!.textContent ?? "";
		expect(name.match(/posted to a conversation/g)?.length).toBe(1);
	});

	it("keeps a summary whose last segment is not the outcome", () => {
		render(
			<ToolRow
				entry={entry({ summary: "Messaged Priya Shah · await the go-ahead" }, { ...POST, op: "dm", outcome: "inbox_only" })}
			/>,
		);
		expect(screen.getByText("Messaged Priya Shah · await the go-ahead")).toBeTruthy();
	});

	it("does not repeat a refusal as a raw red line or output block, and shows no id", () => {
		/* Design D2 / QA Q2: the daemon's sentence states the refusal; the
		   generic error line and output repeated it with a raw `bcv_` id. */
		const { container } = render(
			<ToolRow
				entry={entry(
					{
						tool_state: "failed",
						error: "not a member of bcv_FIXTURE0OPS",
						summary: "Couldn't post in a conversation · rolling back",
					},
					{ ...POST, outcome: "refused", code: "not_member" },
					{ op: "channel_post", conversation_id: "bcv_FIXTURE0OPS", body: "rolling back" },
					{ headline: "Couldn't post in a conversation", outcome_sentence: "Refused: not a member of … (not_member)" },
				)}
			/>,
		);
		fireEvent.click(screen.getByRole("button"));
		const text = container.textContent ?? "";
		expect(text).not.toMatch(/\b(?:bcv|bcmsg|acc|ep)_/);
		expect(text.match(/not a member/g)?.length).toBe(1);
		expect(container.querySelector("pre")).toBeNull();
	});

	it("still shows the error, scrubbed, when the daemon sent no sentence", () => {
		const e = entry(
			{ tool_state: "failed", error: "upstream 500 for bcv_Q-1 acc_remote_9" },
			{ ...POST, outcome: "failed", code: "x_failed" },
			{ op: "channel_post", body: "b" },
			{ outcome_sentence: "" },
		);
		const { container } = render(<ToolRow entry={e} />);
		fireEvent.click(screen.getByRole("button"));
		const err = [...container.querySelectorAll("p")].find((p) => p.textContent?.startsWith("upstream"))!;
		expect(err.textContent).toBe("upstream 500 for … …");
	});
});
