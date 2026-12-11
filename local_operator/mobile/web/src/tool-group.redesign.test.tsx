// @vitest-environment happy-dom
/**
 * Comprehensive regression suite for the unified single-tier condensed
 * tool-group bar, 3-state tense semantics, high-contrast shimmer timing/phase
 * stability, live elapsed timer (>= 10s), failed-tool rollup, and bottom
 * WorkingLine yielding.
 */
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import {
	EXIT_FADE_MS,
	IntentShimmer,
	PROCESS_TITLE_MINIMUM_MS,
	THINKING_GAP_GRACE_MS,
} from "./components/intent-shimmer";
import { CalmReceiptBar, LIVE_ELAPSED_THRESHOLD_S, TurnBar } from "./components/condense-rows";
import { Transcript } from "./components/transcript";
import { WorkingLine } from "./components/working-line";
import { collapsePlan } from "./lib/condense-plan";
import { buildRows } from "./lib/condense-rows";
import { composeCondensedEntries } from "./lib/condense-view";
import { buildToolGroupHeader, formatCompactDuration } from "./lib/tool-group-header";
import type { TranscriptEntry } from "./types";

vi.mock("./api", () => ({
	getHistory: vi.fn(async () => ({ entries: [], has_more: false })),
	getSubagentHistory: vi.fn(async () => ({ entries: [], has_more: false })),
	imageUrl: vi.fn(() => ""),
	sendCommand: vi.fn(async () => ({ ok: true })),
}));

afterEach(() => {
	cleanup();
	vi.useRealTimers();
});

function row(partial: Partial<TranscriptEntry> & { id: string; kind: TranscriptEntry["kind"] }): TranscriptEntry {
	return {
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
		...partial,
	};
}

const user = (id: string, text = "Ship the fix") => row({ id, kind: "user", text });
const answer = (id: string, text = "All set.", extra: Partial<TranscriptEntry> = {}) =>
	row({ id, kind: "assistant", text, ...extra });
const tool = (
	id: string,
	name: string,
	extra: Partial<TranscriptEntry> = {},
) =>
	row({
		id,
		kind: "tool",
		tool_call_id: id,
		tool_name: name,
		tool_state: "done",
		summary: extra.summary ?? name,
		...extra,
	});
const peer = (id: string, text: string, senderName: string) =>
	row({
		id,
		kind: "peer_message",
		text,
		details: { sender: { conversation_name: senderName, session_id: "sess-1" } },
	});

describe("tool-group header model: 3-state tense & past-tense hierarchy", () => {
	it("distinguishes all three tense states cleanly", () => {
		// State 1: segmentActive === true -> live present-tense intent
		const liveActive = buildToolGroupHeader({
			active: true,
			turnActive: true,
			intents: ["Reading project files", "Running unit tests"],
			activeTool: {
				toolName: "bash",
				intent: "Running unit tests...",
				phase: "running",
				summary: "pytest",
				op: "",
			},
			actionCount: 2,
			durationS: 12,
		});
		expect(liveActive.text).toBe("Running unit tests");
		expect(liveActive.kind).toBe("intent");

		// State 2: segmentActive === false && turnActive === true -> dimmed earlier
		// settled bar in a STILL-RUNNING turn keeps present-tense latestIntent.
		const earlierInRunningTurn = buildToolGroupHeader({
			active: false,
			turnActive: true,
			intents: ["Reading project files", "Inspecting config"],
			activeTool: null,
			actionCount: 2,
			durationS: 8,
		});
		expect(earlierInRunningTurn.text).toBe("Inspecting config");
		expect(earlierInRunningTurn.kind).toBe("intent");

		// State 2 exception: single peer receipt keeps `Message from <name>` even while turn is active.
		const peerInRunningTurn = buildToolGroupHeader({
			active: false,
			turnActive: true,
			intents: [],
			activeTool: null,
			actionCount: 0,
			receiptSender: "Reviewer",
		});
		expect(peerInRunningTurn.text).toBe("Message from Reviewer");
		expect(peerInRunningTurn.kind).toBe("receipt");

		// State 3: turnActive === false -> finished turn uses strictly past tense,
		// NEVER lingering present-participle `-ing` intent.
		const finishedWithDuration = buildToolGroupHeader({
			active: false,
			turnActive: false,
			intents: ["Reading project files", "Running unit tests"],
			activeTool: null,
			actionCount: 2,
			durationS: 14,
		});
		expect(finishedWithDuration.text).toBe("Worked for 14s");
		expect(finishedWithDuration.kind).toBe("summary");
		expect(finishedWithDuration.text).not.toMatch(/ing\b/i);
		// Full chronological intents stay accessible via tooltip.
		expect(finishedWithDuration.tooltip).toContain("Reading project files");
		expect(finishedWithDuration.tooltip).toContain("Running unit tests");
	});

	it("follows the exact past-tense fallback hierarchy when turnActive is false", () => {
		// 1. Single peer receipt
		expect(
			buildToolGroupHeader({
				active: false,
				turnActive: false,
				intents: [],
				actionCount: 0,
				receiptSender: "Coordinator",
			}).text,
		).toBe("Message from Coordinator");

		// 2. Duration known (`Worked for <compact duration>`)
		expect(
			buildToolGroupHeader({
				active: false,
				turnActive: false,
				intents: ["Checking logs"],
				actionCount: 3,
				durationS: 120,
			}).text,
		).toBe("Worked for 2m");

		// 3. Duration unknown + single family past-tense prose
		expect(
			buildToolGroupHeader({
				active: false,
				turnActive: false,
				intents: ["Exploring source files"],
				actionCount: 4,
				durationS: null,
				singleFamily: { family: "files", count: 4 },
			}).text,
		).toBe("Explored 4 files");
		expect(
			buildToolGroupHeader({
				active: false,
				turnActive: false,
				intents: ["Running test suite"],
				actionCount: 3,
				durationS: null,
				singleFamily: { family: "commands", count: 3 },
			}).text,
		).toBe("Ran 3 commands");
		expect(
			buildToolGroupHeader({
				active: false,
				turnActive: false,
				intents: ["Editing handlers"],
				actionCount: 2,
				durationS: null,
				singleFamily: { family: "edits", count: 2 },
			}).text,
		).toBe("Edited 2 files");
		expect(
			buildToolGroupHeader({
				active: false,
				turnActive: false,
				intents: ["Browsing docs"],
				actionCount: 1,
				durationS: null,
				singleFamily: { family: "web", count: 1 },
			}).text,
		).toBe("Searched the web");
		expect(
			buildToolGroupHeader({
				active: false,
				turnActive: false,
				intents: ["Grepping repo"],
				actionCount: 2,
				durationS: null,
				singleFamily: { family: "searches", count: 2 },
			}).text,
		).toBe("Ran 2 searches");
		expect(
			buildToolGroupHeader({
				active: false,
				turnActive: false,
				intents: ["Delegating"],
				actionCount: 2,
				durationS: null,
				singleFamily: { family: "delegated", count: 2 },
			}).text,
		).toBe("Ran 2 tasks");

		// 4. Mixed family / unknown duration fallback
		expect(
			buildToolGroupHeader({
				active: false,
				turnActive: false,
				intents: ["Checking everything"],
				actionCount: 3,
				durationS: null,
				singleFamily: null,
			}).text,
		).toBe("Worked · 3 steps");

		// 5. Partial head-cut fallback
		expect(
			buildToolGroupHeader({
				active: false,
				turnActive: false,
				intents: ["Still working"],
				actionCount: 3,
				partial: true,
				durationS: 40,
			}).text,
		).toBe("Worked · 3+ steps");
	});

	it("formats compact durations cleanly", () => {
		expect(formatCompactDuration(10)).toBe("10s");
		expect(formatCompactDuration(69)).toBe("1m 9s");
		expect(formatCompactDuration(120)).toBe("2m");
		expect(formatCompactDuration(3900)).toBe("1h 5m");
	});
});

describe("Transcript integration: 3-state tense transitions, failed-tool rollup, and visual contract", () => {
	it("renders State 1 (shimmer), State 2 (dimmed present-tense), and State 3 (past-tense) end-to-end", () => {
		const entries: TranscriptEntry[] = [
			// Historical earlier finished turn -> State 3 (past tense)
			user("u0", "First task"),
			tool("t0", "read", { intent: "Reading old file", elapsed_s: 5 }),
			answer("a0", "First answer."),
			// Current still-running turn with mid-turn commentary splitting two tool groups:
			//   - earlier settled group (t1) -> State 2 (dimmed, keeps present-tense intent)
			//   - active tail group (t2)     -> State 1 (active shimmer, present-tense intent)
			user("u1", "Second task"),
			tool("t1", "read", { intent: "Inspecting auth middleware", elapsed_s: 4 }),
			answer("a1", "Found the middleware; running checks next."),
			tool("t2", "bash", { tool_state: "running", intent: "Running integration tests" }),
		];

		const { container, rerender } = render(
			<Transcript pid="s1" entries={entries} streaming activeTurn />,
		);
		const bars = [...container.querySelectorAll<HTMLElement>("[data-condensed-turn]")];
		expect(bars).toHaveLength(3);

		// Historical bar (State 3): past tense, not active
		expect(bars[0].getAttribute("data-tool-group-active")).toBeNull();
		expect(bars[0].querySelector(".lo-intent-shimmer-base")?.textContent).toBe("Worked for 5s");

		// Earlier settled bar inside running turn (State 2): dimmed, NO shimmer, keeps present-tense intent
		expect(bars[1].getAttribute("data-tool-group-active")).toBeNull();
		expect(bars[1].querySelector("[data-active='true']")).toBeNull();
		expect(bars[1].querySelector("[data-tool-group-elapsed]")).toBeNull();
		expect(bars[1].querySelector(".lo-intent-shimmer-base")?.textContent).toBe("Inspecting auth middleware");

		// Live tail bar (State 1): active shimmer + live present-tense intent
		expect(bars[2].getAttribute("data-tool-group-active")).toBe("true");
		expect(bars[2].querySelector("[data-active='true']")).not.toBeNull();
		expect(bars[2].querySelector(".lo-intent-shimmer-base")?.textContent).toBe("Running integration tests");

		// Once the turn finishes, BOTH bars in the second turn transition strictly to past tense!
		const finishedEntries: TranscriptEntry[] = [
			entries[0],
			entries[1],
			entries[2],
			entries[3],
			entries[4],
			entries[5],
			tool("t2", "bash", { tool_state: "done", intent: "Running integration tests", elapsed_s: 9 }),
			answer("a2", "Everything passes."),
		];
		rerender(<Transcript pid="s1" entries={finishedEntries} streaming={false} activeTurn={false} />);
		const settledBars = [...container.querySelectorAll<HTMLElement>("[data-condensed-turn]")];
		expect(settledBars).toHaveLength(3);
		for (const bar of settledBars) {
			expect(bar.getAttribute("data-tool-group-active")).toBeNull();
			expect(bar.querySelector("[data-active='true']")).toBeNull();
		}
		expect(settledBars[1].querySelector(".lo-intent-shimmer-base")?.textContent).toBe("Worked for 4s");
		expect(settledBars[2].querySelector(".lo-intent-shimmer-base")?.textContent).toBe("Worked for 9s");
	});

	it("rolls failed and interrupted tool calls into ONE single tool group without splitting or collapsed failure badges", () => {
		const entries: TranscriptEntry[] = [
			user("u1", "Run diagnostics"),
			tool("t1", "read", { intent: "Reading config", summary: "config.toml" }),
			tool("t2", "bash", {
				tool_state: "failed",
				intent: "Checking build",
				summary: "pytest",
				error: "exit status 1",
			}),
			tool("t3", "bash", {
				tool_state: "interrupted",
				intent: "Retrying build",
				summary: "pytest -k fast",
			}),
			tool("t4", "read", { intent: "Reading fallback", summary: "README.md" }),
			answer("a1", "Done with diagnostics."),
		];

		const { container } = render(<Transcript pid="s1" entries={entries} />);
		// All 4 tools (including failed + interrupted) rolled up into ONE single bar!
		const bars = container.querySelectorAll("[data-condensed-turn]");
		expect(bars).toHaveLength(1);
		// Operator ruling: zero failure count badge and zero status glyphs on collapsed header.
		expect(container.querySelector("[data-failed-count]")).toBeNull();
		const header = container.querySelector<HTMLButtonElement>("[data-condense-header]")!;
		expect(header.textContent).not.toMatch(/[✓✗⟳]/);
		expect(header.className).toContain("w-full");
		expect(header.className).toContain("min-h-11");
		expect(header.className).toContain("hover:bg-surface");
		expect(header.className).toContain("active:bg-surface");

		// Inline trailing chevron is present and not yet rotated.
		const chevronSvg = header.querySelector("[data-tool-group-chevron] svg")!;
		expect(chevronSvg.getAttribute("class")).not.toContain("rotate-90");

		// Expanding renders flat rows directly inside the quiet inline-start rail with ZERO nested FoldBars.
		fireEvent.click(header);
		expect(chevronSvg.getAttribute("class")).toContain("rotate-90");
		const rail = container.querySelector("[data-tool-group-rail]")!;
		expect(rail.className).toContain("border-s");
		expect(rail.className).toContain("border-hairline");
		expect(rail.className).toContain("ps-3");
		expect(container.querySelector("[data-condense-fold]")).toBeNull();

		// The failed tool row is clearly visible in red inside the expanded list!
		expect(screen.getByText("pytest")).toBeTruthy();
		expect(screen.getByText("✗")).toBeTruthy();
		expect(screen.getByText("–")).toBeTruthy();
		expect(screen.getByText("README.md")).toBeTruthy();
	});

	it("rolls failed tools inside a peer-receipt internal episode into ONE single group without splitting", () => {
		const entries: TranscriptEntry[] = [
			user("u1", "Start"),
			answer("a1", "Standing by."),
			peer("p1", "Check staging", "Coordinator"),
			tool("t1", "read", { summary: "deploy.yaml", intent: "Checking deploy" }),
			tool("t2", "bash", { tool_state: "failed", summary: "kubectl get pods", error: "timeout", intent: "Querying pods" }),
		];

		const { container } = render(<Transcript pid="s1" entries={entries} />);
		const bars = container.querySelectorAll("[data-condensed-turn]");
		expect(bars).toHaveLength(1);
		// Failed tool did NOT pop out of the collapsed peer episode.
		expect(screen.queryByText("kubectl get pods")).toBeNull();
		fireEvent.click(container.querySelector("[data-condense-header]")!);
		expect(screen.getByText("kubectl get pods")).toBeTruthy();
		expect(screen.getByText("✗")).toBeTruthy();
	});

	it("shows synthesized wait intent or 'Waiting for jobs' fallback while wait is running, never 'Thinking'", () => {
		// With synthesized intent from core
		const withIntent = buildToolGroupHeader({
			active: true,
			turnActive: true,
			intents: ["Waiting for build-worker"],
			activeTool: {
				toolName: "wait",
				intent: "Waiting for build-worker",
				phase: "running",
				summary: "job_123",
				op: "",
			},
			actionCount: 1,
		});
		expect(withIntent.text).toBe("Waiting for build-worker");
		expect(withIntent.kind).toBe("intent");

		// Older core omitting intent on running/composing `wait` -> "Waiting for jobs", never "Thinking"
		const withoutIntent = buildToolGroupHeader({
			active: true,
			turnActive: true,
			intents: [],
			activeTool: {
				toolName: "wait",
				intent: null,
				phase: "running",
				summary: "job_123",
				op: "",
			},
			actionCount: 1,
		});
		expect(withoutIntent.text).toBe("Waiting for jobs");
		expect(withoutIntent.kind).toBe("active-tool");
		expect(withoutIntent.text).not.toBe("Thinking");
	});

	it("keeps helpful between-call assistant text visible and splits tool groups around it", () => {
		const entries: TranscriptEntry[] = [
			user("u1", "Fix the header"),
			tool("t1", "read", { summary: "header.tsx", intent: "Reading header" }),
			answer("a_mid", "Found the issue in header.tsx; applying the edit now."),
			tool("t2", "edit", { summary: "header.tsx", intent: "Editing header" }),
			answer("a_final", "Header fixed."),
		];

		const { container } = render(<Transcript pid="s1" entries={entries} />);
		expect(screen.getByText("Found the issue in header.tsx; applying the edit now.")).toBeTruthy();
		expect(screen.getByText("Header fixed.")).toBeTruthy();
		expect(container.querySelectorAll("[data-condensed-turn]")).toHaveLength(2);
	});

	it("rolls image read calls into the tool group with a collapsed thumbnail preview strip and inline image on expand", () => {
		const entries: TranscriptEntry[] = [
			user("u1", "Inspect the UI screenshot"),
			tool("t1", "read", { summary: "config.ts", intent: "Reading config" }),
			tool("t2", "read", {
				summary: "screenshot.png",
				intent: "Inspecting screenshot",
				images: [{ index: 0, mime_type: "image/png" }],
			}),
			tool("t3", "bash", { summary: "pnpm test", intent: "Running tests" }),
			answer("a1", "Screenshot looks good."),
		];

		const { container } = render(<Transcript pid="s1" entries={entries} />);
		// Image `read` did NOT split the tool group: all 3 tools sit in ONE bar!
		expect(container.querySelectorAll("[data-condensed-turn]")).toHaveLength(1);
		// Compact horizontal thumbnail preview strip renders beneath the collapsed bar
		// with tight top grouping (`-mt-1`) and generous bottom clearance (`pb-2`, D1).
		const strip = container.querySelector("[data-tool-group-thumbs]")!;
		expect(strip).not.toBeNull();
		expect(strip.className).toContain("-mt-1");
		expect(strip.className).toContain("pb-2");
		const thumbButton = strip.querySelector<HTMLButtonElement>("button")!;
		expect(thumbButton).not.toBeNull();
		expect(thumbButton.className).toContain("h-11");
		expect(thumbButton.className).toContain("w-11");

		// Tapping the thumbnail expands the tool group, removes the collapsed strip
		// (zero duplicates), and shows the full AttachmentImage directly under Read!
		fireEvent.click(thumbButton);
		expect(container.querySelector("[data-tool-group-thumbs]")).toBeNull();
		expect(container.querySelector("[data-tool-group-rail]")).not.toBeNull();
		expect(container.querySelector("[data-tool-images]")).not.toBeNull();
		expect(screen.getByText("screenshot.png")).toBeTruthy();
	});

	it("rolls mid-turn context compaction into ONE tool group and shows it chronologically on expand", () => {
		const entries: TranscriptEntry[] = [
			user("u1", "Long task"),
			tool("t1", "read", { summary: "a.ts", intent: "Reading a.ts" }),
			row({ id: "cx1", kind: "compaction", text: "Compacted conversation context" }),
			tool("t2", "bash", { summary: "pnpm test", intent: "Running tests" }),
			answer("a1", "All done."),
			row({ id: "cx_post", kind: "compaction", text: "Post-answer compaction" }),
		];

		const { container } = render(<Transcript pid="s1" entries={entries} />);
		// Mid-turn compaction does NOT split the tool group.
		expect(container.querySelectorAll("[data-condensed-turn]")).toHaveLength(1);
		expect(screen.queryByText("Compacted conversation context")).toBeNull();
		// Standalone post-answer compaction remains visible.
		expect(screen.getByText("Post-answer compaction")).toBeTruthy();

		// Expanding the tool group reveals the mid-turn compaction notice inline.
		fireEvent.click(container.querySelector("[data-condense-header]")!);
		expect(screen.getByText("Compacted conversation context")).toBeTruthy();
		expect(screen.getByText("a.ts")).toBeTruthy();
		expect(screen.getByText("pnpm test")).toBeTruthy();
	});
});

describe("IntentShimmer timing, grace, cross-fade, and phase stability", () => {
	it("enforces 150ms dwell, 400ms thinking-gap grace, 200ms settle fade on one persistent element, and stable wave phase", () => {
		vi.useFakeTimers();
		vi.setSystemTime(new Date("2026-11-30T20:00:00.000Z"));

		const { container, rerender } = render(
			<IntentShimmer text="Reading config" active />,
		);
		const root = container.querySelector<HTMLElement>(".lo-intent-shimmer")!;
		const initialPhase = root.style.getPropertyValue("--lo-shimmer-phase");
		expect(initialPhase).toMatch(/^-\d+ms$/);
		expect(root.getAttribute("data-active")).toBe("true");
		expect(container.querySelector(".lo-intent-shimmer-wave")?.getAttribute("data-run")).toBe("true");
		expect(container.querySelector(".lo-intent-shimmer-base")?.textContent).toBe("Reading config");

		// Rapid intent swap within 50ms -> held by 150ms dwell; phase stays invariant!
		act(() => {
			vi.advanceTimersByTime(50);
		});
		rerender(<IntentShimmer text="Editing handler" active />);
		expect(container.querySelector(".lo-intent-shimmer-base")?.textContent).toBe("Reading config");
		expect(root.style.getPropertyValue("--lo-shimmer-phase")).toBe(initialPhase);

		// Once dwell elapses, new intent commits cleanly on the SAME DOM node.
		act(() => {
			vi.advanceTimersByTime(PROCESS_TITLE_MINIMUM_MS);
		});
		expect(container.querySelector(".lo-intent-shimmer")).toBe(root);
		expect(container.querySelector(".lo-intent-shimmer-base")?.textContent).toBe("Editing handler");
		expect(root.style.getPropertyValue("--lo-shimmer-phase")).toBe(initialPhase);

		// Thinking-gap grace: holds "Editing handler" for 400ms before falling back to "Thinking".
		rerender(<IntentShimmer text="Thinking" active thinkingGap />);
		act(() => {
			vi.advanceTimersByTime(THINKING_GAP_GRACE_MS - 50);
		});
		expect(container.querySelector(".lo-intent-shimmer-base")?.textContent).toBe("Editing handler");
		act(() => {
			vi.advanceTimersByTime(60);
		});
		expect(container.querySelector(".lo-intent-shimmer-base")?.textContent).toBe("Thinking");

		// Active -> settled cross-fade: keeps the EXACT same DOM root, clears data-active
		// immediately, and retires wave animation after 200ms fade.
		rerender(<IntentShimmer text="Worked for 12s" active={false} />);
		expect(container.querySelector(".lo-intent-shimmer")).toBe(root);
		expect(root.getAttribute("data-active")).toBeNull();
		expect(container.querySelector(".lo-intent-shimmer-base")?.textContent).toBe("Worked for 12s");
		expect(container.querySelector(".lo-intent-shimmer-wave")?.getAttribute("data-run")).toBe("true");

		act(() => {
			vi.advanceTimersByTime(EXIT_FADE_MS + 10);
		});
		expect(container.querySelector(".lo-intent-shimmer")).toBe(root);
		expect(container.querySelector(".lo-intent-shimmer-wave")?.getAttribute("data-run")).toBeNull();
	});

	it("inherits UI locale dir for localized summary/receipt text starting with Latin chars while applying contentDir to model intents", () => {
		// Localized Urdu summary & receipt strings starting with Latin digits/names
		// must NOT be stamped `dir="ltr"`, so the active RTL document direction governs.
		const { container: summaryBox } = render(
			<IntentShimmer text="14s تک کام کیا" active={false} detectContentDir={false} />,
		);
		expect(summaryBox.querySelector(".lo-intent-shimmer")?.getAttribute("dir")).toBeNull();

		const { container: receiptBox } = render(
			<IntentShimmer text="Alice کی طرف سے پیغام" active={false} detectContentDir={false} />,
		);
		expect(receiptBox.querySelector(".lo-intent-shimmer")?.getAttribute("dir")).toBeNull();

		// Untranslated model intents (`header.kind === "intent"`) keep `contentDir` detection.
		const { container: intentBox } = render(
			<IntentShimmer text="Reading deploy config" active detectContentDir />,
		);
		expect(intentBox.querySelector(".lo-intent-shimmer")?.getAttribute("dir")).toBe("ltr");

		// End-to-end through Transcript: settled past-tense summary omits `dir`,
		// while active model intent carries `dir="ltr"`.
		cleanup();
		const { container: transcriptBox } = render(
			<Transcript
				pid="s1"
				entries={[
					user("u1", "Ship"),
					tool("t1", "read", { intent: "Reading config", elapsed_s: 14 }),
					answer("a1", "Shipped."),
					peer("p1", "Check health", "Alice"),
					tool("t2", "bash", { tool_state: "running", intent: "Checking health" }),
				]}
				streaming
				activeTurn
			/>,
		);
		const shimmers = [...transcriptBox.querySelectorAll<HTMLElement>(".lo-intent-shimmer")];
		expect(shimmers).toHaveLength(2);
		// Pre-answer bar settled before post-answer peer work -> past tense summary, no forced `dir`!
		expect(shimmers[0].querySelector(".lo-intent-shimmer-base")?.textContent).toBe("Worked for 14s");
		expect(shimmers[0].getAttribute("dir")).toBeNull();
		// Post-answer active bar -> live model intent, carries `dir="ltr"`!
		expect(shimmers[1].querySelector(".lo-intent-shimmer-base")?.textContent).toBe("Checking health");
		expect(shimmers[1].getAttribute("dir")).toBe("ltr");
	});
});

describe("live elapsed working time after 10s", () => {
	it("stays hidden under 10s, appears at 10s, survives tool-to-tool handoff without resetting, and clears on settle", () => {
		vi.useFakeTimers();
		vi.setSystemTime(new Date("2026-11-30T20:00:00.000Z"));

		const entries1: TranscriptEntry[] = [
			user("u1", "Deploy"),
			tool("t1", "read", { tool_state: "running", intent: "Reading manifest" }),
		];
		const { container, rerender } = render(
			<Transcript pid="s1" entries={entries1} streaming activeTurn />,
		);

		// Hidden at 0s..9s
		expect(container.querySelector("[data-tool-group-elapsed]")).toBeNull();
		act(() => {
			vi.advanceTimersByTime((LIVE_ELAPSED_THRESHOLD_S - 1) * 1000);
		});
		expect(container.querySelector("[data-tool-group-elapsed]")).toBeNull();

		// Appears at 10s
		act(() => {
			vi.advanceTimersByTime(1000);
		});
		expect(container.querySelector("[data-tool-group-elapsed]")?.textContent).toBe("10s");

		// Tool #2 starts inside the SAME group -> timer keeps running without resetting!
		const entries2: TranscriptEntry[] = [
			user("u1", "Deploy"),
			tool("t1", "read", { tool_state: "done", intent: "Reading manifest", elapsed_s: 10 }),
			tool("t2", "bash", { tool_state: "running", intent: "Building image" }),
		];
		rerender(<Transcript pid="s1" entries={entries2} streaming activeTurn />);
		act(() => {
			vi.advanceTimersByTime(59_000);
		});
		expect(container.querySelector("[data-tool-group-elapsed]")?.textContent).toBe("1m 9s");

		// Settles -> live timer clears cleanly.
		const entries3: TranscriptEntry[] = [
			user("u1", "Deploy"),
			tool("t1", "read", { tool_state: "done", intent: "Reading manifest", elapsed_s: 10 }),
			tool("t2", "bash", { tool_state: "done", intent: "Building image", elapsed_s: 59 }),
			answer("a1", "Deployed."),
		];
		rerender(<Transcript pid="s1" entries={entries3} streaming={false} activeTurn={false} />);
		expect(container.querySelector("[data-tool-group-elapsed]")).toBeNull();
		expect(container.querySelector(".lo-intent-shimmer-base")?.textContent).toBe("Worked for 1m 9s");
	});

	it("seeds immediately on rejoin when activeFallbackElapsedS is already >= 10s", () => {
		const entries: TranscriptEntry[] = [
			user("u1", "Long task"),
			tool("t1", "bash", { tool_state: "running", intent: "Running suite" }),
		];
		const { container } = render(
			<Transcript pid="s1" entries={entries} streaming activeTurn activeFallbackElapsedS={45} />,
		);
		expect(container.querySelector("[data-tool-group-elapsed]")?.textContent).toBe("45s");
	});
});

describe("WorkingLine yielding & hasActiveToolGroup", () => {
	it("detects an active tool group only when a live bar owns the tail", () => {
		const activeEntries = [
			user("u1", "Check"),
			tool("t1", "read", { tool_state: "running", intent: "Reading file" }),
		];
		expect(composeCondensedEntries(activeEntries, { live: true }).hasActiveToolGroup).toBe(true);

		// Before tool #1: no active tool group yet -> WorkingLine keeps ownership.
		expect(composeCondensedEntries([user("u1", "Check")], { live: true }).hasActiveToolGroup).toBe(false);

		// Streaming assistant prose after tools -> prose owns the tail, not a tool bar.
		expect(
			composeCondensedEntries(
				[
					user("u1", "Check"),
					tool("t1", "read", { tool_state: "done", intent: "Reading file" }),
					answer("a1", "Here is what I found...", { final: false }),
				],
				{ live: true, activeTurn: true },
			).hasActiveToolGroup,
		).toBe(false);
	});

	it("yields duplicate activity/spinner/clock while keeping Stop reachable when stopPid is set", () => {
		const { container } = render(
			<WorkingLine
				activity="Running tests"
				startedS={Math.floor(Date.now() / 1000) - 20}
				stopPid="s1"
				yieldActivity
			/>,
		);
		expect(container.querySelector("[data-working-yielded='true']")).not.toBeNull();
		expect(container.querySelector(".lo-spinner")).toBeNull();
		expect(screen.queryByText("Running tests")).toBeNull();
		expect(screen.getByRole("button", { name: "stop the agent" })).toBeTruthy();

		// Without stopPid (subagent view), yielding suppresses the entire bottom bar.
		cleanup();
		const { container: sub } = render(
			<WorkingLine activity="Running tests" startedS={Math.floor(Date.now() / 1000) - 20} yieldActivity />,
		);
		expect(sub.innerHTML).toBe("");
	});

	it("yields neither working line when the rendered live tail is a quiet group (R-MAJOR-3)", () => {
		const entries: TranscriptEntry[] = [
			user("u1", "Monitor peers"),
			answer("a1", "Standing by."),
			peer("p1", "ping 1", "Peer A"),
			tool("t1", "no_reply", { tool_state: "done", summary: "quiet" }),
			peer("p2", "ping 2", "Peer B"),
			tool("t2", "no_reply", { tool_state: "running", summary: "quiet" }),
		];
		// Counterfactual: planning the same wire slice without the scroller's
		// ownership would suppress the activity, even though no bar will pulse.
		expect(composeCondensedEntries(entries, { live: true }).hasActiveToolGroup).toBe(true);
		const { container } = render(
			<Transcript
				pid="s1"
				entries={entries}
				streaming
				renderAfterScroller={(yieldActivity) => (
					<WorkingLine activity="Parent still working" startedS={0} stopPid="s1" yieldActivity={yieldActivity} />
				)}
				renderTailContent={(yieldActivity) => (
					<WorkingLine activity="Child still working" startedS={0} yieldActivity={yieldActivity} />
				)}
			/>,
		);
		expect(container.querySelector("[data-tool-group-active]")).toBeNull();
		expect(screen.getByText("Parent still working").closest(".lo-scroll")).toBeNull();
		expect(screen.getByText("Child still working").closest(".lo-scroll")).not.toBeNull();
	});
});

describe("Wave 1 remediation regressions", () => {
	it("keeps in-flight tools in dimmed present tense while activeBlocked (approval gate open) instead of past tense (R-MAJOR-1)", () => {
		vi.useFakeTimers();
		vi.setSystemTime(new Date("2026-11-30T20:00:00.000Z"));

		const liveEntries: TranscriptEntry[] = [
			user("u1", "Deploy"),
			tool("t1", "bash", {
				tool_state: "running",
				summary: "deploy.sh",
				intent: "Running deploy script",
			}),
		];
		const { container, rerender } = render(
			<Transcript pid="s1" entries={liveEntries} streaming activeTurn activeBlocked />,
		);
		const bar = container.querySelector("[data-condensed-turn]")!;
		// Blocked on approval: shimmer & live timer are suppressed...
		expect(bar.getAttribute("data-tool-group-active")).toBeNull();
		expect(container.querySelector(".lo-intent-shimmer")?.getAttribute("data-active")).toBeNull();
		// ...yet present-tense intent stays visible (NOT prematurely past-tense "Ran 1 command")!
		expect(container.querySelector(".lo-intent-shimmer-base")?.textContent).toBe(
			"Running deploy script",
		);
		// Single-step trigger still exposes native hover tooltip text (D2).
		expect(container.querySelector("[data-condense-header]")?.getAttribute("title")).toBe(
			"Running deploy script",
		);
		act(() => {
			vi.advanceTimersByTime(15_000);
		});
		expect(container.querySelector("[data-tool-group-elapsed]")).toBeNull();

		// Once the turn actually finishes, the bar transitions cleanly to past tense.
		rerender(
			<Transcript
				pid="s1"
				entries={[
					user("u1", "Deploy"),
					tool("t1", "bash", {
						tool_state: "done",
						summary: "deploy.sh",
						intent: "Running deploy script",
						elapsed_s: 0.4,
					}),
					answer("a1", "Deployed."),
				]}
				streaming={false}
				activeTurn={false}
				activeBlocked={false}
			/>,
		);
		expect(container.querySelector(".lo-intent-shimmer-base")?.textContent).toBe(
			"Ran 1 command",
		);
	});

	it.each(["prose", "answer"] as const)("keeps the user-opened bar mounted across qg: -> seg: on %s (R-MAJOR-2)", (boundary) => {
		vi.useFakeTimers();
		vi.setSystemTime(new Date("2026-11-30T20:00:00.000Z"));

		const liveEntries: TranscriptEntry[] = [
			user("u1", "Build"),
			tool("t1", "bash", {
				tool_state: "running",
				summary: "pnpm build",
				intent: "Building bundle",
			}),
		];
		const { container, rerender } = render(
			<Transcript pid="s1" entries={liveEntries} streaming activeTurn />,
		);
		const liveSeg = container.querySelector("[data-condense-segment]")!;
		expect(liveSeg.getAttribute("data-condense-segment")).toMatch(/^qg:/);
		const liveShimmer = container.querySelector(".lo-intent-shimmer")!;

		// User opens the live bar while it is still running.
		const headerBtn = container.querySelector<HTMLButtonElement>("[data-condense-header]")!;
		fireEvent.click(headerBtn);
		expect(headerBtn.getAttribute("aria-expanded")).toBe("true");
		expect(container.querySelector("[data-tool-group-rail]")).not.toBeNull();

		// Prose or the answer bounds the previously appendable segment.
		rerender(
			<Transcript
				pid="s1"
				entries={[
					user("u1", "Build"),
					tool("t1", "bash", {
						tool_state: "done",
						summary: "pnpm build",
						intent: "Building bundle",
						elapsed_s: 12,
					}),
					answer("a1", "Build succeeded.", { final: boundary === "answer" }),
				]}
				streaming={boundary === "prose"}
			/>,
		);
		const settledSeg = container.querySelector("[data-condense-segment]")!;
		expect(settledSeg.getAttribute("data-condense-segment")).toMatch(/^seg:/);
		// Expanded state transferred seamlessly without snapping shut!
		const settledBtn = container.querySelector<HTMLButtonElement>("[data-condense-header]")!;
		expect(settledBtn.getAttribute("aria-expanded")).toBe("true");
		expect(container.querySelector("[data-tool-group-rail]")).not.toBeNull();
		// Same mounted DOM node allows the 200ms exit cross-fade to run cleanly.
		expect(container.querySelector(".lo-intent-shimmer")).toBe(liveShimmer);
		expect(container.querySelector(".lo-intent-shimmer-wave")?.getAttribute("data-run")).toBe(
			"true",
		);
		act(() => {
			vi.advanceTimersByTime(EXIT_FADE_MS + 10);
		});
		expect(container.querySelector(".lo-intent-shimmer-wave")?.getAttribute("data-run")).toBeNull();

		// User can still collapse the transferred settled bar with one click.
		fireEvent.click(settledBtn);
		expect(settledBtn.getAttribute("aria-expanded")).toBe("false");
		expect(container.querySelector("[data-tool-group-rail]")).toBeNull();
	});

	it("withholds live elapsed timer on head-cut partial:true active segments (R-MAJOR-4)", () => {
		vi.useFakeTimers();
		vi.setSystemTime(new Date("2026-11-30T20:00:00.000Z"));

		// No opening user row + `hasOlder`: head-cut partial segment (`facts.partial === true`).
		const entries: TranscriptEntry[] = [
			tool("t1", "bash", {
				tool_state: "running",
				summary: "pytest",
				intent: "Running tests",
				elapsed_s: 25,
			}),
		];
		const { container } = render(
			<Transcript
				pid="s1"
				entries={entries}
				streaming
				activeTurn
				hasOlder
				activeFallbackElapsedS={45}
			/>,
		);
		const bar = container.querySelector("[data-condensed-turn]")!;
		expect(bar.getAttribute("data-tool-group-active")).toBe("true");
		expect(container.querySelector("[data-tool-group-elapsed]")).toBeNull();

		act(() => {
			vi.advanceTimersByTime(20_000);
		});
		expect(container.querySelector("[data-tool-group-elapsed]")).toBeNull();
	});

	it("scopes RTL shimmer reversal to the wave element's own resolved direction (D3 / R-MINOR-1)", () => {
		const css = readFileSync(resolve(__dirname, "styles/index.css"), "utf8");
		expect(css).toContain('.lo-intent-shimmer-wave[data-run="true"]:dir(rtl)');
		expect(css).not.toContain(':dir(rtl) .lo-intent-shimmer-wave[data-run="true"]');
	});
});

describe("calm standalone peer-communication disclosures vs in-group rows", () => {
	it("renders standalone peer_message with calm full-row trigger, sender fallback ladder, no card/glyph, and one-click expand", () => {
		const { container } = render(
			<Transcript
				pid="s1"
				entries={[
					row({
						id: "p-named",
						kind: "peer_message",
						text: "Ship the release",
						details: {
							sender: {
								conversation_name: "Scout",
								pid: 4210,
								model_label: "claude-sonnet",
							},
						},
					}),
				]}
			/>,
		);
		const trigger = container.querySelector<HTMLButtonElement>('[data-calm-receipt="peer"] > button')!;
		expect(trigger).not.toBeNull();
		expect(trigger.className).toContain("lo-tool-group-trigger");
		expect(trigger.className).toContain("min-h-11");
		expect(trigger.className).toContain("w-full");
		expect(trigger.className).toContain("rounded-md");
		expect(trigger.className).toContain("text-body-sm");
		expect(trigger.className).toContain("text-ink-dim");
		expect(trigger.getAttribute("title")).toBe("Message from Scout");
		expect(trigger.textContent).toBe("Message from Scout");
		expect(trigger.textContent).not.toContain("↔");
		expect(container.textContent).not.toContain("Ship the release");
		// Inline trailing chevron sits directly after the truncated label; label has no dir="auto".
		const labelSpan = trigger.querySelector("span")!;
		expect(labelSpan.getAttribute("dir")).toBeNull();
		const chevron = trigger.querySelector("[data-tool-group-chevron] svg")!;
		expect(chevron.getAttribute("class")).not.toContain("rotate-90");

		// One click expands directly to full sender metadata + prose in left-railed body.
		fireEvent.click(trigger);
		expect(trigger.getAttribute("aria-expanded")).toBe("true");
		expect(chevron.getAttribute("class")).toContain("rotate-90");
		const body = container.querySelector("[data-calm-receipt-body]")!;
		expect(body.className).toContain("border-s");
		expect(body.className).toContain("border-hairline");
		expect(body.className).toContain("ps-3");
		expect(body.className).toContain("py-1");
		expect(body.textContent).toContain("Scout · pid 4210 · claude-sonnet");
		expect(body.textContent).toContain("Ship the release");

		// Model-label, pid, and anonymous fallbacks
		cleanup();
		const { container: modelView } = render(
			<Transcript
				pid="s1"
				entries={[
					row({
						id: "p-model",
						kind: "peer_message",
						text: "Model ping",
						details: { sender: { model_label: "claude-opus" } },
					}),
				]}
			/>,
		);
		expect(modelView.querySelector('[data-calm-receipt="peer"] > button')?.textContent).toBe(
			"Message from claude-opus",
		);

		cleanup();
		const { container: pidView } = render(
			<Transcript
				pid="s1"
				entries={[
					row({
						id: "p-pid",
						kind: "peer_message",
						text: "PID ping",
						details: { sender: { pid: 9012 } },
					}),
				]}
			/>,
		);
		expect(pidView.querySelector('[data-calm-receipt="peer"] > button')?.textContent).toBe(
			"Message from pid 9012",
		);

		cleanup();
		const { container: anonView } = render(
			<Transcript
				pid="s1"
				entries={[row({ id: "p-anon", kind: "peer_message", text: "Anon ping" })]}
			/>,
		);
		expect(anonView.querySelector('[data-calm-receipt="peer"] > button')?.textContent).toBe(
			"Peer message",
		);
	});

	it("renders standalone hub receipts calmly while keeping non-receipt Parent/Subagent launch blocks untouched", () => {
		const { container: parentView } = render(
			<Transcript
				pid="s1"
				entries={[
					row({
						id: "launch-parent",
						kind: "parent_message",
						text: "Implement the feature",
					}),
				]}
			/>,
		);
		expect(parentView.querySelector("[data-calm-receipt]")).toBeNull();
		expect(screen.getByText("Parent")).toBeTruthy();
		expect(screen.getByText("Implement the feature")).toBeTruthy();

		cleanup();
		const { container: subView } = render(
			<Transcript
				pid="s1"
				entries={[
					row({
						id: "launch-sub",
						kind: "subagent_message",
						text: "Subagent initial context",
					}),
				]}
			/>,
		);
		expect(subView.querySelector("[data-calm-receipt]")).toBeNull();
		expect(screen.getByText("Subagent")).toBeTruthy();
		expect(screen.getByText("Subagent initial context")).toBeTruthy();

		cleanup();
		const { container } = render(
			<Transcript
				pid="s1"
				entries={[
					row({
						id: "hub-1",
						kind: "parent_message",
						text: "Please check edge cases",
						details: {
							direction: "to_child",
							label: "Coordinator",
							job_id: "job-7",
							body: "Please check edge cases",
							expects_reply: true,
							steer: true,
						},
					}),
				]}
			/>,
		);

		// Standalone hub receipt uses calm disclosure without `Hub · From`, `Reply requested`, or `Steered` on the collapsed line.
		const trigger = container.querySelector<HTMLButtonElement>('[data-calm-receipt="hub"] > button')!;
		expect(trigger.textContent).toBe("Message from Coordinator");
		expect(trigger.textContent).not.toContain("Hub");
		expect(trigger.textContent).not.toContain("Reply requested");
		expect(trigger.textContent).not.toContain("Steered");
		expect(screen.queryByText("Please check edge cases")).toBeNull();

		fireEvent.click(trigger);
		const body = container.querySelector("[data-calm-receipt-body]")!;
		expect(body.textContent).toContain("Coordinator · to_child · Job job-7 · Reply requested · Steered");
		expect(body.textContent).toContain("Please check edge cases");
	});

	it("renders standalone non-music non-error job_result notices behind CalmReceiptBar while keeping error and music notices visible", () => {
		const { container: namedView } = render(
			<Transcript
				pid="s1"
				entries={[
					row({
						id: "job-named",
						kind: "notice",
						custom_type: "job_result",
						text: "background job 'reviewer' completed:\nAll checks green.",
					}),
				]}
			/>,
		);
		const namedTrigger = namedView.querySelector<HTMLButtonElement>('[data-calm-receipt="job"] > button')!;
		expect(namedTrigger.textContent).toBe("Message from reviewer");
		expect(screen.queryByText(/All checks green/)).toBeNull();
		fireEvent.click(namedTrigger);
		expect(screen.getByText(/All checks green/)).toBeTruthy();

		cleanup();
		const { container: unnamedView } = render(
			<Transcript
				pid="s1"
				entries={[
					row({
						id: "job-unnamed",
						kind: "notice",
						custom_type: "job_result",
						text: "Finished indexing.",
					}),
				]}
			/>,
		);
		const unnamedTrigger = unnamedView.querySelector<HTMLButtonElement>('[data-calm-receipt="job"] > button')!;
		expect(unnamedTrigger.textContent).toBe("Job result");
		expect(screen.queryByText("Finished indexing.")).toBeNull();
		fireEvent.click(unnamedTrigger);
		expect(screen.getByText("Finished indexing.")).toBeTruthy();

		cleanup();
		const { container: errView } = render(
			<Transcript
				pid="s1"
				entries={[
					row({
						id: "job-error",
						kind: "notice",
						custom_type: "job_result",
						text: "background job 'deployer' failed: timeout",
						details: { severity: "error" },
					}),
				]}
			/>,
		);
		expect(errView.querySelector('[data-calm-receipt="job"]')).toBeNull();
		expect(screen.getByText("background job 'deployer' failed: timeout")).toBeTruthy();

		cleanup();
		const { container: musicView } = render(
			<Transcript
				pid="s1"
				entries={[
					row({
						id: "job-music",
						kind: "notice",
						custom_type: "job_result",
						text: "Track ready: Ambient Pulse",
						details: { material: "music" },
					}),
				]}
			/>,
		);
		expect(musicView.querySelector('[data-calm-receipt="job"]')).toBeNull();
		expect(screen.getByText("Track ready: Ambient Pulse")).toBeTruthy();
	});

	it("keeps technical rows inside expanded TurnBar and QuietGroupRow and upgrades QuietGroupRow to inline trailing chevron", () => {
		// 1. Inside an expanded TurnBar (`insideGroup={true}`): peer + mid-turn hub keep `↔` and `Hub · From`!
		const { container } = render(
			<Transcript
				pid="s1"
				entries={[
					user("u1", "Coordinate"),
					tool("t0", "read", { summary: "spec.md", intent: "Reading spec.md" }),
					row({
						id: "h1",
						kind: "parent_message",
						text: "Run lint too",
						details: {
							direction: "to_child",
							label: "Lead",
							body: "Run lint too",
							expects_reply: true,
						},
					}),
					tool("t1", "bash", { summary: "pnpm lint", intent: "Running lint" }),
					answer("a1", "Ready."),
					peer("p1", "Check staging", "Scout"),
					tool("t2", "read", { summary: "app.ts", intent: "Reading app.ts" }),
				]}
			/>,
		);
		expect(container.querySelector("[data-calm-receipt]")).toBeNull();
		const headers = [...container.querySelectorAll<HTMLButtonElement>("[data-condense-header]")];
		expect(headers).toHaveLength(2);
		for (const header of headers) fireEvent.click(header);
		// Inside the expanded rails: zero nested CalmReceiptBars; technical `↔` and `Hub · From` rows render directly!
		expect(container.querySelector("[data-calm-receipt]")).toBeNull();
		expect(screen.getByText("↔ Scout")).toBeTruthy();
		expect(screen.getByText("Check staging")).toBeTruthy();
		expect(screen.getByText("Hub · From Lead · Reply requested")).toBeTruthy();

		// 2. QuietGroupRow uses calm `lo-tool-group-trigger` + inline trailing chevron (no leading `▸`/`▾`)
		//    and keeps technical `↔` rows inside when expanded!
		cleanup();
		const { container: qgContainer } = render(
			<Transcript
				pid="s1"
				entries={[peer("p1", "Ping 1", "Alpha"), peer("p2", "Ping 2", "Beta")]}
			/>,
		);
		const qgButton = qgContainer.querySelector<HTMLButtonElement>("[data-quiet-group] > button")!;
		expect(qgButton).not.toBeNull();
		expect(qgButton.className).toContain("lo-tool-group-trigger");
		expect(qgButton.className).toContain("min-h-11");
		expect(qgButton.className).toContain("w-full");
		expect(qgButton.className).toContain("text-body-sm");
		expect(qgButton.className).toContain("text-ink-dim");
		expect(qgButton.textContent).not.toMatch(/[▸▾]/);
		const qgChevron = qgButton.querySelector("[data-tool-group-chevron] svg")!;
		expect(qgChevron.getAttribute("class")).not.toContain("rotate-90");

		fireEvent.click(qgButton);
		expect(qgChevron.getAttribute("class")).toContain("rotate-90");
		expect(qgContainer.querySelector("[data-calm-receipt]")).toBeNull();
		expect(screen.getByText("↔ Alpha")).toBeTruthy();
		expect(screen.getByText("↔ Beta")).toBeTruthy();
	});

	it("omits dir='auto' on CalmReceiptBar localized labels so Urdu postpositions inherit UI locale RTL dir", () => {
		const { container } = render(
			<CalmReceiptBar label="Alice کی طرف سے پیغام" dataKind="peer">
				<p>Body</p>
			</CalmReceiptBar>,
		);
		const button = container.querySelector("button")!;
		const labelSpan = button.querySelector("span")!;
		const chevronWrap = button.querySelector("[data-tool-group-chevron]")!;
		expect(button.getAttribute("dir")).toBeNull();
		expect(labelSpan.getAttribute("dir")).toBeNull();
		expect(labelSpan.textContent).toBe("Alice کی طرف سے پیغام");
		expect(button.className).toContain("hover:text-ink");
		expect(button.className).toContain("focus-visible:text-ink");
		expect(chevronWrap.className).toContain("group-hover:text-ink-muted");
		expect(chevronWrap.className).toContain("group-focus-visible:text-ink-muted");
	});

	it("wraps expanded standalone peer/hub/job prose and identity nodes in <bdi dir='auto'>, guards empty bodies, rejects non-positive PIDs, excludes warning job_result notices, handles CRLF job labels, and localizes unnamed hub receipts", () => {
		// 1. Standalone peer_message: <bdi dir="auto"> on metadata + prose, no dir="auto" on collapsed label
		const { container: peerView } = render(
			<Transcript
				pid="s1"
				entries={[
					row({
						id: "p-bidi",
						kind: "peer_message",
						text: "مرحبا from peer",
						details: { sender: { conversation_name: "Scout", pid: 4210 } },
					}),
				]}
			/>,
		);
		const peerBtn = peerView.querySelector<HTMLButtonElement>('[data-calm-receipt="peer"] > button')!;
		expect(peerBtn.querySelector("span")?.getAttribute("dir")).toBeNull();
		fireEvent.click(peerBtn);
		const peerBdis = [...peerView.querySelectorAll('[data-calm-receipt-body] bdi[dir="auto"]')];
		expect(peerBdis.map((el) => el.textContent)).toEqual([
			"Scout · pid 4210",
			"مرحبا from peer",
		]);

		// 2. Empty body in standalone peer_message & isHubReceipt renders no empty <p>
		cleanup();
		const { container: emptyPeerView } = render(
			<Transcript
				pid="s1"
				entries={[
					row({
						id: "p-empty",
						kind: "peer_message",
						text: "   ",
						details: { sender: { conversation_name: "Scout" } },
					}),
				]}
			/>,
		);
		fireEvent.click(emptyPeerView.querySelector<HTMLButtonElement>('[data-calm-receipt="peer"] > button')!);
		expect(emptyPeerView.querySelectorAll("[data-calm-receipt-body] p")).toHaveLength(0);
		expect(emptyPeerView.querySelector('[data-calm-receipt-body] bdi[dir="auto"]')?.textContent).toBe("Scout");

		cleanup();
		const { container: emptyHubView } = render(
			<Transcript
				pid="s1"
				entries={[
					row({
						id: "h-empty",
						kind: "subagent_message",
						text: "",
						details: { direction: "to_parent", label: "Worker", body: "   " },
					}),
				]}
			/>,
		);
		fireEvent.click(emptyHubView.querySelector<HTMLButtonElement>('[data-calm-receipt="hub"] > button')!);
		const hubBodyPs = [...emptyHubView.querySelectorAll("[data-calm-receipt-body] p")];
		expect(hubBodyPs).toHaveLength(1);
		expect(hubBodyPs[0].querySelector('bdi[dir="auto"]')?.textContent).toBe("Worker · to_parent");

		// 3. Non-positive PIDs (0, -1) are rejected on standalone peer_message
		for (const badPid of [0, -1]) {
			cleanup();
			const { container: badPidView } = render(
				<Transcript
					pid="s1"
					entries={[
						row({
							id: `p-bad-${badPid}`,
							kind: "peer_message",
							text: "Bad pid ping",
							details: { sender: { pid: badPid } },
						}),
					]}
				/>,
			);
			const btn = badPidView.querySelector<HTMLButtonElement>('[data-calm-receipt="peer"] > button')!;
			expect(btn.textContent).toBe("Peer message");
			fireEvent.click(btn);
			expect(badPidView.querySelector("[data-calm-receipt-body]")?.textContent).not.toContain(`pid ${badPid}`);
		}

		// 4. Unnamed subagent_message / parent_message hub receipts fall back to localized "Peer message" (never hardcoded English "Subagent"/"Parent")
		for (const kind of ["subagent_message", "parent_message"] as const) {
			cleanup();
			const { container: unnamedHubView } = render(
				<Transcript
					pid="s1"
					entries={[
						row({
							id: `hub-unnamed-${kind}`,
							kind,
							text: "Status update",
							details: {
								direction: kind === "parent_message" ? "to_child" : "to_parent",
								body: "Status update",
							},
						}),
					]}
				/>,
			);
			const btn = unnamedHubView.querySelector<HTMLButtonElement>('[data-calm-receipt="hub"] > button')!;
			expect(btn.textContent).toBe("Peer message");
			expect(btn.textContent).not.toContain("Subagent");
			expect(btn.textContent).not.toContain("Parent");
		}

		// 5. Warning job_result stays inline (excluded from calm collapse)
		cleanup();
		const { container: warnJobView } = render(
			<Transcript
				pid="s1"
				entries={[
					row({
						id: "job-warn",
						kind: "notice",
						custom_type: "job_result",
						text: "background job 'linter' finished with warnings",
						details: { severity: "warning" },
					}),
				]}
			/>,
		);
		expect(warnJobView.querySelector('[data-calm-receipt="job"]')).toBeNull();
		expect(screen.getByText("background job 'linter' finished with warnings")).toBeTruthy();

		// 6. CRLF job_result label extraction & <bdi dir="auto"> on expanded prose
		cleanup();
		const { container: crlfJobView } = render(
			<Transcript
				pid="s1"
				entries={[
					row({
						id: "job-crlf",
						kind: "notice",
						custom_type: "job_result",
						text: "background job 'damian's build' completed:\r\nAll green.\r\n",
					}),
				]}
			/>,
		);
		const crlfBtn = crlfJobView.querySelector<HTMLButtonElement>('[data-calm-receipt="job"] > button')!;
		expect(crlfBtn.textContent).toBe("Message from damian's build");
		expect(crlfBtn.textContent).not.toContain("\r");
		fireEvent.click(crlfBtn);
		const jobBdi = crlfJobView.querySelector('[data-calm-receipt-body] p > bdi[dir="auto"]')!;
		expect(jobBdi.textContent).toContain("All green.");
	});

	it("matches peerName ladder (cwd basename & session_id[:8]), sanitizes bidi/whitespace sender fields, aligns hub sender & attachment wrapper, fixes QuietGroupRow truncation/RTL/partial title, and aligns TurnBar chevron hover parity", () => {
		// R-MAJOR-1: cwd basename -> session_id[:8] -> model_label -> pid, plus bidi sanitization
		const { container: cwdView } = render(
			<Transcript
				pid="s1"
				entries={[
					row({
						id: "p-cwd",
						kind: "peer_message",
						text: "Deploy complete",
						details: {
							sender: {
								cwd: "/work/billing-svc/",
								session_id: "abcdef1234567890",
								pid: 4210,
								model_label: "claude-sonnet",
							},
						},
					}),
				]}
			/>,
		);
		const cwdBtn = cwdView.querySelector<HTMLButtonElement>('[data-calm-receipt="peer"] > button')!;
		expect(cwdBtn.textContent).toBe("Message from billing-svc/");
		fireEvent.click(cwdBtn);
		expect(cwdView.querySelector('[data-calm-receipt-body] bdi[dir="auto"]')?.textContent).toBe(
			"billing-svc/ · pid 4210 · claude-sonnet",
		);

		cleanup();
		const { container: sidView } = render(
			<Transcript
				pid="s1"
				entries={[
					row({
						id: "p-sid",
						kind: "peer_message",
						text: "Session ping",
						details: { sender: { session_id: "abcdef1234567890" } },
					}),
				]}
			/>,
		);
		const sidBtn = sidView.querySelector<HTMLButtonElement>('[data-calm-receipt="peer"] > button')!;
		expect(sidBtn.textContent).toBe("Message from abcdef12");
		fireEvent.click(sidBtn);
		expect(sidView.querySelector('[data-calm-receipt-body] bdi[dir="auto"]')?.textContent).toBe(
			"abcdef12",
		);

		// Bidi/whitespace-only conversation_name + empty body -> non-expandable static row (no button/chevron)
		cleanup();
		const { container: bidiEmptyView } = render(
			<Transcript
				pid="s1"
				entries={[
					row({
						id: "p-bidi-empty",
						kind: "peer_message",
						text: "   ",
						details: {
							sender: {
								conversation_name: " \u200f\u202e ",
								model_label: " \u200e ",
							},
						},
					}),
				]}
			/>,
		);
		expect(bidiEmptyView.querySelector('[data-calm-receipt="peer"] button')).toBeNull();
		expect(bidiEmptyView.querySelector('[data-calm-receipt="peer"]')?.textContent).toBe(
			"Peer message",
		);

		// Bidi/whitespace-only conversation_name falls through cleanly to cwd basename without leaking bidi chars
		cleanup();
		const { container: bidiFallthroughView } = render(
			<Transcript
				pid="s1"
				entries={[
					row({
						id: "p-bidi-cwd",
						kind: "peer_message",
						text: "Hello",
						details: {
							sender: {
								conversation_name: " \u200f\u202e ",
								cwd: "/work/billing-svc",
								model_label: "claude\u202e-sonnet",
							},
						},
					}),
				]}
			/>,
		);
		const fallthroughBtn = bidiFallthroughView.querySelector<HTMLButtonElement>(
			'[data-calm-receipt="peer"] > button',
		)!;
		expect(fallthroughBtn.textContent).toBe("Message from billing-svc/");
		fireEvent.click(fallthroughBtn);
		const metaText =
			bidiFallthroughView.querySelector('[data-calm-receipt-body] bdi[dir="auto"]')?.textContent ??
			"";
		expect(metaText).toBe("billing-svc/ · claude-sonnet");
		expect(metaText).not.toMatch(/[\u200f\u202e]/);

		// R-MINOR-1 & D2: hubReceiptExplicitSender (cwd & 8-char session_id ahead of job_id), trimmed operator actor,
		// whitespace-only label no-dup job_id, and flex-wrap attachment container
		cleanup();
		const { container: hubCwdView } = render(
			<Transcript
				pid="s1"
				entries={[
					row({
						id: "h-cwd",
						kind: "subagent_message",
						text: "Worker report",
						details: {
							direction: "to_parent",
							job_id: "job-7",
							sender: { cwd: "/work/api-svc", session_id: "0123456789abcdef" },
							body: "Worker report",
						},
						images: [{ index: 0, mime_type: "image/png" }],
					}),
				]}
			/>,
		);
		const hubCwdBtn = hubCwdView.querySelector<HTMLButtonElement>('[data-calm-receipt="hub"] > button')!;
		expect(hubCwdBtn.textContent).toBe("Message from api-svc/");
		// D2: expanded standalone hub wraps <AttachmentImage> in flex-wrap gap-1.5
		fireEvent.click(hubCwdBtn);
		const cwdMediaWrap = hubCwdView
			.querySelector("[data-calm-receipt-body] img")
			?.closest("div.flex.flex-wrap");
		expect(cwdMediaWrap).not.toBeNull();
		expect(cwdMediaWrap?.className).toContain("gap-1.5");

		cleanup();
		const { container: hubSidView } = render(
			<Transcript
				pid="s1"
				entries={[
					row({
						id: "h-sid",
						kind: "subagent_message",
						text: "Session report",
						details: {
							direction: "to_parent",
							job_id: "job-8",
							sender: { session_id: "0123456789abcdef" },
							body: "Session report",
						},
					}),
				]}
			/>,
		);
		expect(
			hubSidView.querySelector<HTMLButtonElement>('[data-calm-receipt="hub"] > button')?.textContent,
		).toBe("Message from 01234567");

		cleanup();
		const { container: hubBlankLabelView } = render(
			<Transcript
				pid="s1"
				entries={[
					row({
						id: "h-blank-label",
						kind: "subagent_message",
						text: "Job report",
						details: {
							direction: "to_parent",
							label: " \u200f ",
							job_id: "job-9",
							body: "Job report",
						},
					}),
				]}
			/>,
		);
		const blankLabelBtn = hubBlankLabelView.querySelector<HTMLButtonElement>(
			'[data-calm-receipt="hub"] > button',
		)!;
		expect(blankLabelBtn.textContent).toBe("Message from job-9");
		fireEvent.click(blankLabelBtn);
		expect(
			hubBlankLabelView.querySelector('[data-calm-receipt-body] p bdi[dir="auto"]')?.textContent,
		).toBe("job-9 · to_parent");

		cleanup();
		const { container: hubOpView } = render(
			<Transcript
				pid="s1"
				entries={[
					row({
						id: "h-op-padded",
						kind: "parent_message",
						text: "Operator steer",
						details: {
							direction: "to_child",
							actor: " operator ",
							label: "Operator",
							body: "Operator steer",
							steer: true,
						},
					}),
				]}
			/>,
		);
		// Padded operator actor was NOT collapsed behind CalmReceiptBar
		expect(hubOpView.querySelector('[data-calm-receipt="hub"]')).toBeNull();
		expect(hubOpView.textContent).toContain("Hub · From Operator · Steered");

		// R-MAJOR-2 & D1: QuietGroupRow uses block-level truncate (no flex), wraps in <bdi dir="auto">,
		// and preserves clauses in button title when partial === true
		cleanup();
		const { container: qgView } = render(
			<Transcript
				pid="s1"
				entries={[
					peer("qg-p1", "Ping 1", "Alpha"),
					tool("qg-t1", "bash", { summary: "echo hi" }),
					row({
						id: "qg-h1",
						kind: "parent_message",
						text: "Check it",
						details: { direction: "to_child", label: "Lead", expects_reply: true, steer: true },
					}),
				]}
			/>,
		);
		const qgBtn = qgView.querySelector<HTMLButtonElement>("[data-quiet-group] > button")!;
		const qgLabelWrap = qgBtn.querySelector<HTMLElement>(":scope > span")!;
		expect(qgLabelWrap.className).toContain("block");
		expect(qgLabelWrap.className).toContain("truncate");
		expect(qgLabelWrap.className).not.toContain("flex");
		expect(qgLabelWrap.querySelector('bdi[dir="auto"]')).not.toBeNull();
		const qgTitle = qgBtn.getAttribute("title") ?? "";
		expect(qgTitle).toContain("Peer messages · 2+");
		expect(qgTitle).toContain("1 action");
		expect(qgTitle).toContain("1 reply requested");
		expect(qgTitle).toContain("1 steered");
		expect(qgTitle).toContain("At least 2 messages");

		// D3: TurnBar button carries `group` and chevron carries hover/focus-visible ink-muted
		cleanup();
		const { container: turnView } = render(
			<Transcript
				pid="s1"
				entries={[
					user("tb-u1", "Run check"),
					tool("tb-t1", "read", { summary: "README.md", elapsed_s: 3 }),
					answer("tb-a1", "Checked."),
				]}
			/>,
		);
		const turnBtn = turnView.querySelector<HTMLButtonElement>("[data-condense-header]")!;
		const turnChevron = turnBtn.querySelector<HTMLElement>("[data-tool-group-chevron]")!;
		expect(turnBtn.className.split(/\s+/)).toContain("group");
		expect(turnChevron.className).toContain("text-ink-dim");
		expect(turnChevron.className).toContain("group-hover:text-ink-muted");
		expect(turnChevron.className).toContain("group-focus-visible:text-ink-muted");
	});

	const projectedAsk = () => tool("ask-call", "ask", {
		// Actual Core /history shape, also asserted by the real deadline wire test.
		summary: "Which QA region?",
		ask_caption_safe: true,
		details: {
			args: { questions: "[{'id': 'q0', 'question': 'Which QA region?'}]" },
			output: "Queued QA ask.",
		},
	});

	it("renders the ordinary singleton Ask and deadline directly on history reload, without a peer pin", () => {
		const { container } = render(<Transcript pid="s1" entries={[
			user("u1"),
			projectedAsk(),
			row({ id: "timeout", kind: "ask_timeout", text: "a-0001 — Timed out after 2m" }),
			answer("a1", "Moving on.", { stop_reason: "stop" }),
		]} />);
		expect(container.querySelector("[data-condense-header]")).toBeNull();
		expect(container.querySelector("[data-ask-timeout-card]")).not.toBeNull();
		const ask = container.querySelector('[data-calm-receipt="ask"]')!;
		const trigger = screen.getByRole("button", { name: "Ask · Which QA region?" });
		expect(ask.contains(trigger)).toBe(true);
		expect(trigger.querySelector('bdi[dir="auto"]')?.textContent).toBe("Which QA region?");
		fireEvent.click(trigger);
		const body = ask.querySelector("[data-calm-receipt-body]")!;
		expect(body.textContent).toContain("Queued QA ask.");
		expect(body.querySelector("button")).toBeNull();
	});

	it("renders an eligible live singleton Ask without a competing active work bar", () => {
		const renderTailContent = vi.fn(() => null);
		const { container } = render(<Transcript pid="s1" streaming activeTurn
			renderTailContent={renderTailContent} entries={[
				user("u1"), { ...projectedAsk(), tool_state: "running", details: {} },
			]} />);
		expect(container.querySelector('[data-calm-receipt="ask"]')?.textContent).toBe("Ask · Which QA region?");
		expect(container.querySelector("[data-condense-header], .lo-pulse")).toBeNull();
		expect(renderTailContent).toHaveBeenLastCalledWith(false);
	});

	it("keeps the same genuine work bar and technical Ask from active to settled", () => {
		const entries = [user("u1"), tool("read1", "read"), projectedAsk()];
		const { container, rerender } = render(<Transcript pid="s1" streaming activeTurn entries={[
			...entries.slice(0, 2), { ...entries[2], tool_state: "running" },
		]} />);
		const bar = container.querySelector("[data-condensed-turn]")!;
		expect(bar.getAttribute("data-tool-group-active")).toBe("true");
		fireEvent.click(bar.querySelector("[data-condense-header]")!);
		rerender(<Transcript pid="s1" entries={[...entries, answer("a1")]} />);
		expect(container.querySelector("[data-condensed-turn]")).toBe(bar);
		expect(bar.getAttribute("data-tool-group-active")).toBeNull();
		expect(bar.querySelector('[data-completion-anchor="ask-call"] button')).not.toBeNull();
		expect(bar.querySelector('[data-calm-receipt="ask"]')).toBeNull();
	});

	it("does not extract the only tool from a quiet receipt group", () => {
		const { container } = render(<Transcript pid="s1" entries={[
			peer("p1", "First request", "Reviewer"), projectedAsk(),
			peer("p2", "Follow-up", "Reviewer"),
		]} />);
		const group = container.querySelector("[data-quiet-group]")!;
		expect(group).not.toBeNull();
		expect(container.querySelector('[data-completion-anchor="ask-call"]')).toBeNull();
		fireEvent.click(group.querySelector("button")!);
		expect(group.textContent).toContain("Which QA region?");
		expect(group.querySelector('[data-calm-receipt="ask"]')).toBeNull();
	});

	it("prefers Core's canonical Ask summary even when a peer already pins the repr-backed row", () => {
		const { container } = render(<Transcript pid="s1" entries={[
			user("u1"), answer("a1"), peer("p1", "Ping", "Reviewer"), projectedAsk(),
		]} />);
		expect(container.querySelector('[data-calm-receipt="ask"] > button')?.textContent).toBe("Ask · Which QA region?");
	});

	it.each([
		{ summary: "45m", args: { timeout: "45m" }, expected: "Ask" },
		{ summary: "1h 30m", args: { questions: "[object Object]" }, expected: "Ask" },
		{ summary: "questions=[…]", args: { questions: "[{'id': 'q0', 'question': 'trunc…" }, expected: "Ask" },
		{ summary: "{'question': 'Not prose'}", args: { questions: "[1, 2]" }, expected: "Ask" },
		{ summary: "Unclassified prompt?", args: { questions: "[QA] Which region?" }, expected: "Ask" },
		{ summary: "timeout=45m", args: { questions: ["[QA] Which region?"] }, expected: "Ask · [QA] Which region?" },
		{ summary: "ask", args: { question: "45m from now or later?" }, expected: "Ask · 45m from now or later?" },
	])("uses only human question text for legacy Ask ($summary)", ({ summary, args, expected }) => {
		const { container } = render(<Transcript pid="s1" entries={[
			user("u1"), answer("a1"), peer("p1", "Ping", "Reviewer"),
			tool("legacy", "ask", { summary, details: { args } }),
		]} />);
		expect(container.querySelector('[data-calm-receipt="ask"]')?.textContent).toBe(expected);
	});

	const first = { question: "First synthetic prompt?" };
	const secret = { question: "Synthetic credential prompt?", secret: true };
	const bridge = { question: "Synthetic external prompt?", question_id: "bridge-test-id" };
	it.each([
		{ label: "secret first", summary: secret.question, args: { questions: [secret, first] } },
		{ label: "secret later", summary: first.question, args: { questions: [first, secret] } },
		{ label: "external later overrides explicit summary", safe: true, summary: first.question, args: { questions: [first, bridge] } },
		{ label: "singular secret", summary: secret.question, args: secret },
		{ label: "ambiguous old repr", summary: secret.question, args: { questions: "[{'secret': True,…" } },
		{ label: "incomplete legacy questions", summary: secret.question, args: { questions: [first, {}] } },
		{ label: "Core opts out", safe: false, summary: "ask", args: { questions: [first] } },
		{ label: "canonical generic has no fallback", safe: true, summary: "ask", args: { question: first.question } },
	])("renders a generic Ask at rest ($label)", ({ safe, summary, args }) => {
		const { container } = render(<Transcript pid="s1" entries={[
			user("u1"), tool("ask-call", "ask", { summary, ask_caption_safe: safe, details: { args } }),
			answer("a1"),
		]} />);
		const trigger = screen.getByRole("button", { name: /^Ask$/ });
		expect(trigger.textContent).toBe("Ask");
		expect(trigger.getAttribute("title") ?? "").not.toContain("prompt");
		expect(container.querySelector("[data-calm-receipt-body]")).toBeNull();
		fireEvent.click(trigger);
		expect(container.querySelector("[data-calm-receipt-body]")).not.toBeNull();
	});

	it("keeps structured site Ask prose and details one tap away", () => {
		const { container } = render(<Transcript pid="s1" entries={[
			user("u1"), tool("ask-site", "ask", { summary: "Unclassified summary", details: {
				args: { questions: [{ question: "Allow fixture.example?", question_id: "site:v1:fixture" }] },
				output: "Queued site Ask.",
			} }), answer("a1"),
		]} />);
		const trigger = screen.getByRole("button", { name: "Ask · Allow fixture.example?" });
		fireEvent.click(trigger);
		expect(container.querySelector("[data-calm-receipt-body]")?.textContent).toContain("Queued site Ask.");
	});

	it.each([
		{ tool_state: "interrupted", error: "", marker: "–", peerPin: true },
		{ tool_state: "interrupted", error: "", marker: "–", peerPin: false },
		{ tool_state: "failed", error: "Synthetic validation refused", marker: "✗", peerPin: false },
	] as const)("keeps $tool_state Ask technical (peer pin: $peerPin)", ({ tool_state, error, marker, peerPin }) => {
		const ask = tool("ask-call", "ask", { tool_state, error, summary: "Which region?" });
		const entries = peerPin
			? [user("u1"), answer("a1"), peer("p1", "Ping", "Reviewer"), ask]
			: [user("u1"), ask, answer("a1")];
		const { container } = render(<Transcript pid="s1" entries={entries} />);
		const askRow = () => container.querySelector('[data-completion-anchor="ask-call"]');
		if (!peerPin) {
			expect(askRow()).toBeNull();
			fireEvent.click(container.querySelector("[data-condense-header]")!);
		}
		expect(askRow()?.querySelector('[data-calm-receipt="ask"]')).toBeNull();
		const technical = askRow()!.querySelector("button")!;
		expect(technical.firstElementChild?.textContent).toBe(marker);
		if (error) {
			fireEvent.click(technical);
			expect(screen.getByText(error)).toBeTruthy();
		}
	});

	it("renders standalone non-error ask tools and standalone wake notices via CalmReceiptBar, keeps technical rows inside groups or on error, and keeps ask_timeout cards visible outside collapsed tool groups", () => {
		// 1. Standalone pinned ask tool (even with legacy `timeout=45m` summary) -> CalmReceiptBar expanding directly to tool details.
		const { container: askView } = render(
			<Transcript
				pid="s1"
				entries={[
					user("u1", "Deploy"),
					answer("a1", "Checking first."),
					peer("p1", "Need sign-off", "Reviewer"),
					tool("ask-1", "ask", {
						summary: "timeout=45m",
						intent: "Asking for deploy region",
						details: {
							args: {
								timeout: "45m",
								questions: [{ id: "q1", question: "Which region should we deploy to?" }],
							},
							output: "Queued ask a-745e",
						},
					}),
				]}
			/>,
		);
		const calmAskBtn = askView.querySelector<HTMLButtonElement>('[data-calm-receipt="ask"] > button')!;
		expect(calmAskBtn).not.toBeNull();
		expect(calmAskBtn.textContent).toBe("Ask · Which region should we deploy to?");
		expect(calmAskBtn.textContent).not.toMatch(/[✓✗⟳]/);
		expect(calmAskBtn.textContent).not.toContain("timeout=45m");
		expect(calmAskBtn.querySelector("[data-tool-group-chevron] svg")).not.toBeNull();
		expect(askView.querySelector("[data-calm-receipt-body]")).toBeNull();

		// Single tap expands directly to tool details (no nested collapsed ToolRow).
		fireEvent.click(calmAskBtn);
		const askBody = askView.querySelector("[data-calm-receipt-body]")!;
		expect(askBody.textContent).toContain("Asking for deploy region");
		expect(askBody.textContent).toContain("Queued ask a-745e");
		expect(askBody.querySelector("button")).toBeNull();

		// 2. Standalone failed ask tool keeps technical ToolRow (red ✗ + error visible).
		cleanup();
		const { container: failedAskView } = render(
			<Transcript
				pid="s1"
				entries={[
					user("u1", "Deploy"),
					answer("a1", "Checking first."),
					peer("p1", "Ping", "Reviewer"),
					tool("ask-err", "ask", {
						tool_state: "failed",
						summary: "Which region?",
						error: "timeout must be >= 120s",
					}),
				]}
			/>,
		);
		expect(failedAskView.querySelector('[data-calm-receipt="ask"]')).toBeNull();
		expect(failedAskView.textContent).toContain("✗");
		expect(failedAskView.textContent).toContain("ask");

		// 3. Inside an expanded tool group, ask tool keeps technical ToolRow.
		cleanup();
		const { container: groupedAskView } = render(
			<Transcript
				pid="s1"
				entries={[
					user("u1", "Deploy"),
					tool("t1", "read", { summary: "deploy.yaml", elapsed_s: 1 }),
					tool("t2", "ask", { summary: "Which region?", elapsed_s: 1 }),
					answer("a1", "All set."),
				]}
			/>,
		);
		fireEvent.click(groupedAskView.querySelector("[data-condense-header]")!);
		expect(groupedAskView.querySelector('[data-calm-receipt="ask"]')).toBeNull();
		expect(groupedAskView.textContent).toContain("✓");
		expect(groupedAskView.textContent).toContain("Which region?");
		expect(Array.from(groupedAskView.querySelectorAll('[data-completion-anchor="t1"], [data-completion-anchor="t2"]'),
			(anchor) => anchor.getAttribute("data-completion-anchor"))).toEqual(["t1", "t2"]);

		// 4. Standalone wake notice without distinct body (bare "wake" / bidi-only) and empty-detail standalone ask
		//    render non-interactive dimmed text with NO dead chevron button!
		cleanup();
		const { container: bareWakeView } = render(
			<Transcript
				pid="s1"
				entries={[
					row({
						id: "w-bare",
						kind: "notice",
						text: "wake",
						details: { notice_kind: "wake" },
					}),
				]}
			/>,
		);
		const bareWakeRow = bareWakeView.querySelector<HTMLElement>('[data-calm-receipt="wake"]')!;
		expect(bareWakeRow.textContent).toBe("Wake");
		expect(bareWakeRow.textContent).not.toContain("○");
		expect(bareWakeRow.querySelector("button")).toBeNull();
		expect(bareWakeRow.querySelector("[data-tool-group-chevron]")).toBeNull();

		// Plain string array in standalone ask args extracts cleanly, and empty-detail ask (`args: {}`) has NO dead chevron.
		cleanup();
		const { container: emptyAskView } = render(
			<Transcript
				pid="s1"
				entries={[
					user("u1", "Check"),
					answer("a1", "Sure."),
					peer("p1", "Ping", "Scout"),
					tool("ask-empty", "ask", {
						summary: "Deploy?",
						ask_caption_safe: true,
						intent: "   ",
						details: { args: {}, output: "   " },
					}),
				]}
			/>,
		);
		const emptyAskRow = emptyAskView.querySelector<HTMLElement>('[data-calm-receipt="ask"]')!;
		expect(emptyAskRow.textContent).toBe("Ask · Deploy?");
		expect(emptyAskRow.querySelector("button")).toBeNull();
		expect(emptyAskRow.querySelector("[data-tool-group-chevron]")).toBeNull();

		cleanup();
		const { container: stringArrAskView } = render(
			<Transcript
				pid="s1"
				entries={[
					user("u1", "Check"),
					answer("a1", "Sure."),
					peer("p1", "Ping", "Scout"),
					tool("ask-str-arr", "ask", {
						summary: "timeout=45m",
						details: { args: { timeout: "45m", questions: ["Deploy now?"] } },
					}),
				]}
			/>,
		);
		const strArrBtn = stringArrAskView.querySelector<HTMLButtonElement>('[data-calm-receipt="ask"] > button')!;
		expect(strArrBtn.textContent).toBe("Ask · Deploy now?");
		expect(strArrBtn.textContent).not.toContain("timeout=45m");
		expect(strArrBtn.textContent).not.toContain("[object Object]");

		// 5. ask_timeout and ask_response stay pinned outside collapsed tool groups and render bordered timed-out ask card.
		cleanup();
		const { container: pinnedAsksView } = render(
			<Transcript
				pid="s1"
				entries={[
					user("u1", "Ship it"),
					tool("t1", "read", { summary: "app.ts", elapsed_s: 2 }),
					row({
						id: "at-1",
						kind: "ask_timeout",
						text: 'a-745e · "Deploy region?" — Timed out after 15m',
						details: {
							ask_id: "a-745e",
							status: "timed_out",
							severity: "warning",
							questions: [
								{
									id: "q1",
									question: "Deploy region?",
									options: [],
									multi: false,
									secret: false,
									persist: false,
								},
							],
							text: "Proceeding with default region.",
						},
					}),
					tool("t2", "bash", { summary: "deploy.sh", elapsed_s: 3 }),
					row({
						id: "ar-1",
						kind: "ask_response",
						text: 'a-8888 · "Run smoke?" — Answered',
						details: {
							ask_id: "a-8888",
							status: "answered",
							questions: [],
							answers: {},
						},
					}),
					answer("a1", "Shipped."),
				]}
			/>,
		);
		expect(pinnedAsksView.querySelector("[data-ask-timeout-card]")).not.toBeNull();
		expect(pinnedAsksView.textContent).toContain("Deploy region?");
		expect(pinnedAsksView.textContent).toContain("Timed out");
		expect(pinnedAsksView.textContent).toContain('a-8888 · "Run smoke?" — Answered');
		// Surrounding tools collapsed cleanly into tool-group bars without swallowing the ask rows.
		expect(pinnedAsksView.querySelectorAll("[data-condensed-turn]")).toHaveLength(2);
	});

	it("renders prior settled wake and new active wake as separate TurnBars with isolated intents and elapsed clock", () => {
		const { container } = render(
			<Transcript
				pid="s1"
				streaming
				activeTurn
				activeFallbackElapsedS={14}
				entries={[
					user("u1", "Watch deployments"),
					answer("a1", "Watching."),
					row({
						id: "w1",
						kind: "notice",
						custom_type: "wake_prompt",
						text: "Morning check",
						details: { notice_kind: "wake" },
						invocation_start: true,
					}),
					tool("t1", "bash", {
						summary: "check-morning",
						intent: "Checking morning builds",
						elapsed_s: 14_400, // 4h old wake duration must NEVER leak into Wake 2!
						tool_state: "done",
					}),
					row({
						id: "w2",
						kind: "notice",
						custom_type: "wake_prompt",
						text: "Afternoon check",
						details: { notice_kind: "wake" },
						invocation_start: true,
					}),
					tool("t2", "read", {
						summary: "deploy.log",
						intent: "Inspecting fresh deploy log",
						elapsed_s: 3,
						tool_state: "running",
					}),
				]}
			/>,
		);

		const bars = [...container.querySelectorAll<HTMLElement>("[data-condensed-turn]")];
		expect(bars).toHaveLength(2);

		// Bar 1: Prior wake settled, NOT active, carries no live elapsed timer or new intent.
		expect(bars[0].getAttribute("data-tool-group-active")).toBeNull();
		expect(bars[0].querySelector("[data-tool-group-elapsed]")).toBeNull();
		expect(bars[0].textContent).not.toContain("Inspecting fresh deploy log");

		// Bar 2: New active wake shimmers with fresh intent and ONLY its own ~14s elapsed clock (never 4h!).
		expect(bars[1].getAttribute("data-tool-group-active")).toBe("true");
		expect(bars[1].textContent).toContain("Inspecting fresh deploy log");
		expect(bars[1].textContent).not.toContain("Checking morning builds");
		const elapsed = bars[1].querySelector("[data-tool-group-elapsed]");
		expect(elapsed?.textContent).toBe("14s");
	});

	it("respects explicit null latestIntent (R1), renders honest wake-group worked duration without idle span, and adds activeElapsedBaseS cleanly in TurnBar", () => {
		// 1. R1: explicit `latestIntent: null` suppresses prior lumped wake's intent in paused/running turn,
		// while omitted `latestIntent: undefined` still falls back to `intents`.
		const blockedCloseWake = buildToolGroupHeader({
			active: false,
			turnActive: true,
			intents: ["Prior morning wake check"],
			latestIntent: null,
			actionCount: 1,
			durationS: 35,
			label: "Wake",
			labelKind: "wake",
		});
		expect(blockedCloseWake.text).toBe("Wake · Worked for 35s");
		expect(blockedCloseWake.text).not.toContain("Prior morning wake check");

		const legacyFallback = buildToolGroupHeader({
			active: false,
			turnActive: true,
			intents: ["Prior morning wake check"],
			actionCount: 1,
			durationS: 35,
		});
		expect(legacyFallback.text).toBe("Prior morning wake check");

		// 2. Wake QuietGroup displays honest cumulative worked duration (never wall-clock 2h 30m idle span!),
		// partial wake group omits worked duration, and non-wake peer group honors the `spanS >= 1` guard.
		const wakeGroupWorked = buildToolGroupHeader({
			active: false,
			intents: [],
			actionCount: 12,
			durationS: 80,
			label: "Wake messages",
			labelKind: "group",
			group: { count: 6, spanS: 9_000, family: "wake" },
		});
		expect(wakeGroupWorked.text).toBe("Wake messages · 6 · Worked for 1m 20s");
		expect(wakeGroupWorked.text).not.toContain("2h");

		const wakeGroupPartial = buildToolGroupHeader({
			active: false,
			intents: [],
			actionCount: 12,
			partial: true,
			durationS: 80,
			label: "Wake messages",
			labelKind: "group",
			group: { count: 6, spanS: 9_000, family: "wake" },
		});
		expect(wakeGroupPartial.text).toBe("Wake messages · 6+");

		const peerGroupSubSecondSpan = buildToolGroupHeader({
			active: false,
			intents: [],
			actionCount: 2,
			label: "Peer messages",
			labelKind: "group",
			group: { count: 2, spanS: 0.4, family: "peer" },
		});
		expect(peerGroupSubSecondSpan.text).toBe("Peer messages · 2");

		// Single settled wake (`labelKind: "wake"`, `group: null`): uses worked duration when >= 1s
		// and `Worked · N step(s)` when sub-second/undated or partial (never falling into singleFamily prose).
		const singleWakeSubSecond = buildToolGroupHeader({
			active: false,
			intents: [],
			actionCount: 1,
			durationS: null,
			singleFamily: { family: "files", count: 1 },
			labelKind: "wake",
		});
		expect(singleWakeSubSecond.text).toBe("Wake · Worked · 1 step");
		expect(singleWakeSubSecond.kind).toBe("summary");

		const singleWakePartial = buildToolGroupHeader({
			active: false,
			intents: [],
			actionCount: 2,
			partial: true,
			durationS: 12,
			labelKind: "wake",
		});
		expect(singleWakePartial.text).toBe("Wake · Worked · 2+ steps");
		expect(singleWakePartial.kind).toBe("summary");

		// 3. TurnBar live clock with `activeElapsedBaseS` (prior 35s + 2m idle gap + 12s live tail = 47s,
		// neither counting the 2m idle gap nor double-counting 35s).
		vi.useFakeTimers();
		const t0 = 1_700_000_000_000;
		const tailStart = t0 + 46_000 + 120_000; // 2m idle gap after prior wake finished
		vi.setSystemTime(tailStart + 12_000); // 12s into the live tail wake
		const plan = collapsePlan(
			buildRows(
				[
					{ kind: "user", id: "u0", ts: t0, text: "Watch" },
					{ kind: "assistant", id: "a0", ts: t0 + 500, text: "Watching.", streaming: false, stopReason: "stop" },
					{ kind: "wake", id: "w1", ts: t0 + 10_000, text: "Wake 1", invocationStart: true },
					{
						kind: "tool",
						id: "call:t1",
						ts: t0 + 45_000,
						toolName: "bash",
						phase: "done",
						isError: false,
						stopped: false,
						neverSent: false,
						notRunReason: null,
						durationS: 35,
						intent: "Prior check",
					},
					{
						kind: "tool",
						id: "call:z1",
						ts: t0 + 46_000,
						toolName: "no_reply",
						phase: "done",
						isError: false,
						stopped: false,
						neverSent: false,
						notRunReason: null,
						durationS: null,
					},
					{ kind: "wake", id: "w2", ts: tailStart, text: "Wake 2", invocationStart: true },
					{
						kind: "tool",
						id: "call:t2",
						ts: tailStart + 1000,
						startedAt: tailStart,
						toolName: "read",
						phase: "running",
						isError: false,
						stopped: false,
						neverSent: false,
						notRunReason: null,
						durationS: null,
						intent: "Reading live status",
					},
				],
				[],
			),
			{ live: true, activeTurn: true, activeTurnStartedAtMs: tailStart },
		);
		expect(plan.runs[0].segments).toHaveLength(1);
		const seg = plan.runs[0].segments[0];
		expect(seg.facts.activeElapsedBaseS).toBe(35);
		expect(seg.facts.activeStartedAtMs).toBe(tailStart);

		const { container } = render(
			<TurnBar
				pid="s1"
				open={false}
				onToggle={() => {}}
				entry={{
					kind: "turn",
					key: seg.key,
					run: plan.runs[0],
					segment: seg,
					children: [],
				}}
			>
				{null}
			</TurnBar>,
		);
		expect(container.textContent).toContain("Reading live status");
		expect(container.querySelector("[data-tool-group-elapsed]")?.textContent).toBe("47s");
		act(() => {
			vi.advanceTimersByTime(3_000);
		});
		expect(container.querySelector("[data-tool-group-elapsed]")?.textContent).toBe("50s");
	});
});
