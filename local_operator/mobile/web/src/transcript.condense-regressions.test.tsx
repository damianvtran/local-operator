// @vitest-environment happy-dom
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { Transcript } from "./components/transcript";
import { getHistory } from "./api";
import type { TranscriptEntry } from "./types";

vi.mock("./api", () => ({
	getHistory: vi.fn(async () => ({ entries: [], has_more: false })),
	getSubagentHistory: vi.fn(async () => ({ entries: [], has_more: false })),
	imageUrl: vi.fn(() => ""),
}));

afterEach(() => {
	cleanup();
	vi.clearAllMocks();
});

function entry(id: string, kind: TranscriptEntry["kind"], text = "", extra: Partial<TranscriptEntry> = {}): TranscriptEntry {
	return {
		id, kind, text, tool_call_id: "", tool_name: "", tool_state: "done",
		summary: "", intent: "", diff_added: 0, diff_removed: 0, elapsed_s: 0,
		error: "", details: {}, final: true, text_complete: true, ...extra,
	};
}
const tool = (id: string) => entry(id, "tool", "", {
	tool_name: "bash", tool_call_id: id, summary: `run ${id}`, elapsed_s: 2,
});

describe("condensed history and recovery", () => {
	it("advances all 22 pages beyond live retention and lets the reader reach their rows", async () => {
		vi.mocked(getHistory).mockImplementation(async (_pid, before, limit = 120) => {
			const end = Number(String(before).replace("row-", ""));
			return { entries: Array.from({ length: limit }, (_, i) => tool(`row-${end - limit + i}`)), has_more: true };
		});
		const rows = [entry("opening", "user", "question"),
			...Array.from({ length: 78 }, (_, i) => tool(`row-${3000 + i}`)), entry("answer", "assistant", "answer")];
		const view = render(<Transcript pid="history-regression" entries={rows} />);
		const scroller = view.container.querySelector(".lo-scroll")!;
		for (let i = 0; i < 22; i++) {
			// The mock resolves immediately. Flush its page commit before asking
			// for the next cursor, rather than racing a timer against React.
			await act(async () => { fireEvent.scroll(scroller); });
			expect(getHistory).toHaveBeenCalledTimes(i + 1);
		}
		const cursors = vi.mocked(getHistory).mock.calls.map((call) => call[1]);
		expect(cursors).toEqual(Array.from({ length: 22 }, (_, i) => `row-${3000 - 120 * i}`));
		expect(vi.mocked(getHistory).mock.calls.every((call) => call[2] === 120)).toBe(true);
		// Advancing a cursor alone is not recovery if the requested rows were
		// still discarded. Single-tier expand reveals both ends directly in one tap.
		fireEvent.click(view.container.querySelector("[data-condensed-turn] > button")!);
		expect(view.container.querySelector("[data-condense-fold]")).toBeNull();
		for (const id of ["row-360", "row-3077"]) {
			expect(scroller.querySelector(`[data-completion-anchor="${id}"]`)?.textContent).toContain(`run ${id}`);
		}
		expect(view.container.querySelectorAll("[data-completion-anchor]").length).toBeGreaterThan(2000);
		console.log("history: 22 unique 120-row cursors, row-3000 through row-480; loaded row-360 and row-3077 visible");
	});

	it("exposes a failed history page and retries the same cursor successfully", async () => {
		vi.mocked(getHistory).mockRejectedValueOnce(new Error("offline"))
			.mockResolvedValue({ entries: [tool("row-2880")], has_more: false });
		const rows = [tool("row-3000"), entry("answer", "assistant", "answer")];
		const view = render(<Transcript pid="history-error-regression" entries={rows} />);
		fireEvent.scroll(view.container.querySelector(".lo-scroll")!);
		await waitFor(() => expect(screen.getByRole("status")).toBeTruthy());
		fireEvent.click(screen.getByRole("button", { name: "Try again" }));
		await waitFor(() => expect(screen.queryByRole("status")).toBeNull());
		expect(getHistory).toHaveBeenCalledTimes(2);
		expect(vi.mocked(getHistory).mock.calls.map((call) => call[1])).toEqual(["row-3000", "row-3000"]);
		fireEvent.click(view.container.querySelector("[data-condensed-turn] > button")!);
		expect(screen.getByText("run row-2880")).toBeTruthy();
	});
});

describe("quiet-group ownership", () => {
	it("keeps canonical tools in their sole quiet group and restores exactly its hidden rows", () => {
		const rows = [entry("peer1", "peer_message", "first incoming"), tool("tc-a"), tool("tc-b"),
			tool("tc-c"), entry("peer2", "peer_message", "second incoming")];
		const view = render(<Transcript pid="quiet-regression" entries={rows} streaming />);
		expect(view.container.querySelectorAll("button")).toHaveLength(1);
		expect(view.container.querySelectorAll("[data-completion-anchor]")).toHaveLength(0);
		const header = view.container.querySelector("button")!;
		fireEvent.click(header);
		expect(view.container.querySelector("[data-condense-fold]")).toBeNull();
		expect(Array.from(view.container.querySelectorAll("[data-completion-anchor]"),
			(row) => row.getAttribute("data-completion-anchor"))).toEqual(rows.map((row) => row.id));
		for (const id of ["tc-a", "tc-b", "tc-c"]) expect(screen.getAllByText(`run ${id}`)).toHaveLength(1);
		fireEvent.click(header);
		expect(view.container.querySelectorAll("[data-completion-anchor]")).toHaveLength(0);
	});
});

describe("active turn presentation", () => {
	it("condenses tools immediately while keeping the full prompt unclamped during a live turn", () => {
		const rows = [entry("u", "user", "First question line\nThe rest of the prompt"),
			tool("a"), tool("b"), tool("c"), entry("answer", "assistant", "The answer")];
		const view = render(<Transcript pid="live-final-regression" entries={rows} streaming />);
		expect(view.container.querySelector("[data-condensed-turn]")).not.toBeNull();
		expect(screen.getByText(/The rest of the prompt/)).toBeTruthy();
	});
});

describe("transient live rows and legacy notice fallback", () => {
	const HEX_A = "0123456789abcdef0123456789abcdef";
	const HEX_B = "fedcba9876543210fedcba9876543210";

	it("pins a running user_action notice outside collapsed tools and drops it from heldLive once retired", () => {
		const waiting = entry("nt-action-c2", "notice", "Complete sign-in in your browser.", {
			details: { severity: "info", attention: "user_action", tool_call_id: "c2" },
		});
		const liveRows = [
			entry("u1", "user", "Connect my account"),
			tool("c1"),
			entry("tc-c2", "tool", "", {
				tool_name: "bash", tool_call_id: "c2", tool_state: "running", summary: "run c2",
			}),
			waiting,
		];
		const view = render(<Transcript pid="ua-notice-regression" entries={liveRows} streaming />);
		expect(screen.getByText("Complete sign-in in your browser.")).toBeTruthy();

		// Once ProjectionFold settles c2 and retires the waiting notice, heldLive
		// must NOT resurrect it into the settled transcript.
		const settledRows = [
			entry("u1", "user", "Connect my account"),
			tool("c1"),
			tool("c2"),
			entry("a1", "assistant", "Connected."),
		];
		view.rerender(<Transcript pid="ua-notice-regression" entries={settledRows} streaming={false} />);
		expect(screen.queryByText("Complete sign-in in your browser.")).toBeNull();
		expect(screen.getByText("Connected.")).toBeTruthy();
	});

	it("retires ephemeral nested eval sub-calls without resurrecting them below older history pages while keeping durable rows in order", async () => {
		const nestedId = `eval1:${HEX_A}`;
		const nestedRow = entry(`tc-${nestedId}`, "tool", "", {
			tool_name: "read", tool_call_id: nestedId, tool_state: "done", summary: "read nested.txt",
		});
		const evalRunning = entry("tc-eval1", "tool", "", {
			tool_name: "eval", tool_call_id: "eval1", tool_state: "running", summary: "eval script",
		});
		const evalDone = entry("msg-1:eval1", "tool", "", {
			tool_name: "eval", tool_call_id: "eval1", tool_state: "done", summary: "eval script",
		});
		const durableAgedOff = entry("msg-2:t-aged", "tool", "", {
			tool_name: "bash", tool_call_id: "t-aged", tool_state: "done", summary: "run t-aged",
		});
		const newerTool = entry("msg-3:t-new", "tool", "", {
			tool_name: "bash", tool_call_id: "t-new", tool_state: "done", summary: "run t-new",
		});

		vi.mocked(getHistory).mockResolvedValueOnce({
			entries: [entry("msg-0:old-1", "tool", "", {
				tool_name: "bash", tool_call_id: "old-1", tool_state: "done", summary: "run old-1",
			})],
			has_more: false,
		});

		// Frame 1: eval running with live nested sub-call visible.
		const view = render(
			<Transcript
				pid="nested-eval-regression"
				entries={[entry("u0", "user", "Run script"), evalRunning, nestedRow]}
				streaming
			/>,
		);
		fireEvent.click(view.container.querySelector("[data-condensed-turn] > button")!);
		expect(screen.getByText("read nested.txt")).toBeTruthy();

		// Frame 2: eval settles and daemon retires nestedRow; durableAgedOff arrives.
		view.rerender(
			<Transcript
				pid="nested-eval-regression"
				entries={[entry("u0", "user", "Run script"), evalDone, durableAgedOff]}
				streaming={false}
			/>,
		);
		expect(screen.queryByText("read nested.txt")).toBeNull();

		// Frame 3: durableAgedOff scrolls off the front of entries on a pinned-opener
		// projection; older history page loads ahead of the held durable rows.
		view.rerender(
			<Transcript
				pid="nested-eval-regression"
				entries={[entry("u0", "user", "Run script"), newerTool, entry("a1", "assistant", "All done")]}
				streaming={false}
				headPinned
				hasOlder
			/>,
		);
		await act(async () => {
			fireEvent.scroll(view.container.querySelector(".lo-scroll")!);
		});
		expect(getHistory).toHaveBeenCalledTimes(1);
		// Ensure every collapsed turn bar is expanded before inspecting row order.
		for (const btn of Array.from(view.container.querySelectorAll("[data-condensed-turn] > button"))) {
			if (btn.getAttribute("aria-expanded") !== "true") fireEvent.click(btn);
		}

		const anchors = Array.from(
			view.container.querySelectorAll("[data-completion-anchor]"),
			(el) => el.getAttribute("data-completion-anchor"),
		);
		// No ghost nested row anywhere, and durable older -> aged-off -> newer order is preserved.
		expect(anchors).not.toContain(`tc-${nestedId}`);
		expect(anchors.indexOf("msg-0:old-1")).toBeGreaterThan(-1);
		expect(anchors.indexOf("msg-0:old-1")).toBeLessThan(anchors.indexOf("msg-1:eval1"));
		expect(anchors.indexOf("msg-1:eval1")).toBeLessThan(anchors.indexOf("msg-2:t-aged"));
		expect(anchors.indexOf("msg-2:t-aged")).toBeLessThan(anchors.indexOf("msg-3:t-new"));
	});

	it("drops settled ephemeral nested rows from older daemons while preserving certified peer_cycle children", () => {
		const staleNestedId = `eval-old:${HEX_A}`;
		const certNestedId = `eval-peer:${HEX_B}`;
		const rows = [
			entry("u0", "user", "Check"),
			entry("msg-1:eval-old", "tool", "", {
				tool_name: "eval", tool_call_id: "eval-old", tool_state: "done", summary: "eval old",
			}),
			entry(`tc-${staleNestedId}`, "tool", "", {
				tool_name: "read", tool_call_id: staleNestedId, tool_state: "done", summary: "stale nested read",
			}),
			entry("peer-1", "peer_message", "ping from peer", {
				details: {
					sender: { conversation_name: "alpha" },
					peer_cycle: {
						version: 1,
						session_id: "peer-cert-regression",
						first_id: "peer-1",
						last_id: `tc-${certNestedId}`,
						member_ids: ["peer-1", "msg-2:eval-peer", `tc-${certNestedId}`],
						quiet_call_id: "q1",
					},
				},
			}),
			entry("msg-2:eval-peer", "tool", "", {
				tool_name: "eval", tool_call_id: "eval-peer", tool_state: "done", summary: "eval peer",
			}),
			entry(`tc-${certNestedId}`, "tool", "", {
				tool_name: "send", tool_call_id: certNestedId, tool_state: "done", summary: "certified peer send",
			}),
			entry("a1", "assistant", "Done"),
		];
		const view = render(
			<Transcript pid="peer-cert-regression" entries={rows} peerCycles />,
		);
		for (const btn of Array.from(view.container.querySelectorAll("button"))) {
			fireEvent.click(btn);
		}
		expect(screen.queryByText("stale nested read")).toBeNull();
		expect(screen.getByText("certified peer send")).toBeTruthy();
	});

	it("hides legacy internal runtime notices while keeping paging cursor and visible notices intact", async () => {
		vi.mocked(getHistory).mockResolvedValueOnce({
			entries: [entry("msg-older", "assistant", "Earlier reply")],
			has_more: false,
		});
		const rows = [
			entry("msg-hidden-1", "notice", "[model switch] switched", {
				custom_type: "session_model_switch",
			}),
			entry("msg-hidden-2", "notice", "[session warning] MCP offline", {
				details: { custom_kind: "session_mcp_unavailable" },
			}),
			entry("msg-hidden-3", "notice", "[team] rederived", {
				custom_type: "team_rederivation_notice",
			}),
			entry("msg-recovery", "notice", "[mcp recovery] online", {
				custom_type: "session_mcp_recovery",
			}),
			entry("msg-quote", "user", "[model switch] quoted by operator"),
			entry("msg-incident", "notice", "Provider error", {
				custom_type: "session_incident",
				terminal: true,
			}),
			entry("msg-untyped", "notice", "Plain system note"),
		];
		const view = render(
			<Transcript pid="legacy-notice-paging" entries={rows} hasOlder />,
		);
		expect(screen.queryByText("[model switch] switched")).toBeNull();
		expect(screen.queryByText("[session warning] MCP offline")).toBeNull();
		expect(screen.queryByText("[team] rederived")).toBeNull();
		expect(screen.getByText("[mcp recovery] online")).toBeTruthy();
		expect(screen.getByText("[model switch] quoted by operator")).toBeTruthy();
		expect(screen.getByText("Provider error")).toBeTruthy();
		expect(screen.getByText("Plain system note")).toBeTruthy();

		// Raw hidden wire row remains available to anchor `/history` paging.
		await act(async () => {
			fireEvent.scroll(view.container.querySelector(".lo-scroll")!);
		});
		expect(getHistory).toHaveBeenCalledWith("legacy-notice-paging", "msg-hidden-1", 120);
	});

	it("keeps an active user_action notice before a subsequent steer across repaints and retires it cleanly", () => {
		const u1 = entry("u1", "user", "Connect my workspace");
		const oauthRunning = entry("tc-oauth", "tool", "", {
			tool_name: "bash", tool_call_id: "oauth", tool_state: "running", summary: "run oauth",
		});
		const waiting = entry("nt-action-oauth", "notice", "Complete OAuth in your browser.", {
			details: { severity: "info", attention: "user_action", tool_call_id: "oauth" },
		});
		const steer = entry("s1", "steer", "Use the work profile");

		const anchorsOf = (container: HTMLElement) =>
			Array.from(
				container.querySelectorAll("[data-completion-anchor]"),
				(el) => el.getAttribute("data-completion-anchor"),
			);

		// Frame 1: running tool, waiting notice, then a mid-run steer.
		const view = render(
			<Transcript pid="ua-steer-order" entries={[u1, oauthRunning, waiting, steer]} streaming />,
		);
		const order1 = anchorsOf(view.container);
		expect(order1.indexOf("nt-action-oauth")).toBeGreaterThan(-1);
		expect(order1.indexOf("s1")).toBeGreaterThan(-1);
		expect(order1.indexOf("nt-action-oauth")).toBeLessThan(order1.indexOf("s1"));

		// Frame 2: streaming assistant reply arrives while waiting notice is still live.
		// heldLive must preserve nt-action-oauth's Map slot ahead of s1 (zero reorder).
		const streamingReply = entry("a1", "assistant", "Waiting for OAuth confirmation...", {
			final: false,
		});
		view.rerender(
			<Transcript
				pid="ua-steer-order"
				entries={[u1, oauthRunning, waiting, steer, streamingReply]}
				streaming
			/>,
		);
		const order2 = anchorsOf(view.container);
		expect(order2.indexOf("nt-action-oauth")).toBeGreaterThan(-1);
		expect(order2.indexOf("s1")).toBeGreaterThan(-1);
		expect(order2.indexOf("nt-action-oauth")).toBeLessThan(order2.indexOf("s1"));
		expect(order2.indexOf("s1")).toBeLessThan(order2.indexOf("a1"));

		// Frame 3: daemon retires nt-action-oauth once oauth settles; it must vanish completely.
		const oauthDone = entry("tc-oauth", "tool", "", {
			tool_name: "bash", tool_call_id: "oauth", tool_state: "done", summary: "run oauth",
		});
		const finalReply = entry("a1", "assistant", "Workspace connected.", { final: true });
		view.rerender(
			<Transcript
				pid="ua-steer-order"
				entries={[u1, oauthDone, steer, finalReply]}
				streaming={false}
			/>,
		);
		expect(screen.queryByText("Complete OAuth in your browser.")).toBeNull();
		expect(anchorsOf(view.container)).not.toContain("nt-action-oauth");
		expect(screen.getByText("Workspace connected.")).toBeTruthy();
	});

	it("keeps an active nested eval sub-call before a parallel bash tool across repaints and retires it cleanly", () => {
		const nestedId = `eval1:${HEX_A}`;
		const u1 = entry("u1", "user", "Inspect workspace");
		const evalRunning = entry("tc-eval1", "tool", "", {
			tool_name: "eval", tool_call_id: "eval1", tool_state: "running", summary: "eval script",
		});
		const nestedLive = entry(`tc-${nestedId}`, "tool", "", {
			tool_name: "read", tool_call_id: nestedId, tool_state: "done", summary: "read nested.py",
		});
		const bashRunning = entry("tc-bash2", "tool", "", {
			tool_name: "bash", tool_call_id: "bash2", tool_state: "running", summary: "run bash2",
		});

		const expandAllTurns = (container: HTMLElement) => {
			for (const btn of Array.from(container.querySelectorAll("[data-condensed-turn] > button"))) {
				if (btn.getAttribute("aria-expanded") !== "true") fireEvent.click(btn);
			}
		};
		const anchorsOf = (container: HTMLElement) =>
			Array.from(
				container.querySelectorAll("[data-completion-anchor]"),
				(el) => el.getAttribute("data-completion-anchor"),
			);

		// Frame 1: outer eval, nested sub-call, then parallel bash tool.
		const view = render(
			<Transcript
				pid="nested-parallel-order"
				entries={[u1, evalRunning, nestedLive, bashRunning]}
				streaming
			/>,
		);
		expandAllTurns(view.container);
		const order1 = anchorsOf(view.container);
		expect(order1.indexOf(`tc-${nestedId}`)).toBeGreaterThan(-1);
		expect(order1.indexOf("tc-bash2")).toBeGreaterThan(-1);
		expect(order1.indexOf(`tc-${nestedId}`)).toBeLessThan(order1.indexOf("tc-bash2"));

		// Frame 2: parallel bash tool updates while nested sub-call is still live in entries.
		// heldLive must keep tc-eval1:<HEX_A> BEFORE tc-bash2 (zero reorder).
		const bashUpdated = entry("tc-bash2", "tool", "", {
			tool_name: "bash", tool_call_id: "bash2", tool_state: "done", summary: "run bash2",
		});
		view.rerender(
			<Transcript
				pid="nested-parallel-order"
				entries={[u1, evalRunning, nestedLive, bashUpdated]}
				streaming
			/>,
		);
		expandAllTurns(view.container);
		const order2 = anchorsOf(view.container);
		expect(order2.indexOf(`tc-${nestedId}`)).toBeGreaterThan(-1);
		expect(order2.indexOf("tc-bash2")).toBeGreaterThan(-1);
		expect(order2.indexOf(`tc-${nestedId}`)).toBeLessThan(order2.indexOf("tc-bash2"));

		// Frame 3: eval1 settles and daemon retires nestedLive; it must be removed cleanly.
		const evalDone = entry("tc-eval1", "tool", "", {
			tool_name: "eval", tool_call_id: "eval1", tool_state: "done", summary: "eval script",
		});
		view.rerender(
			<Transcript
				pid="nested-parallel-order"
				entries={[u1, evalDone, bashUpdated, entry("a1", "assistant", "Done.")]}
				streaming={false}
			/>,
		);
		expandAllTurns(view.container);
		expect(screen.queryByText("read nested.py")).toBeNull();
		const order3 = anchorsOf(view.container);
		expect(order3).not.toContain(`tc-${nestedId}`);
		expect(order3.indexOf("tc-eval1")).toBeLessThan(order3.indexOf("tc-bash2"));
	});

	it("drops still-running 1-level and 2-level nested eval sub-calls from pre-#5154 daemons once outer eval settles", () => {
		const level1Id = `eval1:${HEX_A}`;
		const level2Id = `${level1Id}:${HEX_B}`;
		const rows = [
			entry("u1", "user", "Run nested script"),
			entry("tc-eval1", "tool", "", {
				tool_name: "eval", tool_call_id: "eval1", tool_state: "interrupted", summary: "eval outer",
			}),
			entry(`tc-${level1Id}`, "tool", "", {
				tool_name: "eval", tool_call_id: level1Id, tool_state: "running", summary: "nested level 1",
			}),
			entry(`tc-${level2Id}`, "tool", "", {
				tool_name: "read", tool_call_id: level2Id, tool_state: "running", summary: "nested level 2",
			}),
			entry("a1", "assistant", "Stopped."),
		];
		const view = render(
			<Transcript
				pid="pre5154-stuck-nested"
				entries={rows}
				streaming={false}
				renderTailContent={(hasActiveToolGroup) => (
					<div data-testid="active-group-state">{String(hasActiveToolGroup)}</div>
				)}
			/>,
		);
		expect(screen.getByTestId("active-group-state").textContent).toBe("false");
		expect(view.container.textContent).not.toContain("Working");

		for (const btn of Array.from(view.container.querySelectorAll("[data-condensed-turn] > button"))) {
			if (btn.getAttribute("aria-expanded") !== "true") fireEvent.click(btn);
		}
		expect(screen.getByText("eval outer")).toBeTruthy();
		expect(screen.queryByText("nested level 1")).toBeNull();
		expect(screen.queryByText("nested level 2")).toBeNull();
	});
});

describe("monitor alerts (#2354) and detached video jobs (#2357)", () => {
	it("pins monitor_prompt disabled/stalled/blind alerts inline while condensing routine monitor_prompt notices", () => {
		const alertRows = [
			entry("u1", "user", "Watch deploys"),
			tool("t1"),
			entry("m-stalled", "notice", "Watch stalled: no updates in 2h", {
				custom_type: "monitor_prompt",
				details: { kind: "stalled", name: "Deploy watch" },
			}),
			tool("t2"),
			entry("a1", "assistant", "Checking deploy pipeline."),
		];
		const view = render(<Transcript pid="monitor-alert-ui" entries={alertRows} />);
		// Alert renders inline outside collapsed tool groups without clicking any bar.
		expect(screen.getByText("Watch stalled: no updates in 2h")).toBeTruthy();
		expect(view.container.querySelectorAll("[data-condensed-turn]")).toHaveLength(2);

		// Routine monitor_prompt notices followed by work/reply condense behind one bar.
		const routineRows = [
			entry("u2", "user", "Watch deploys"),
			entry("a2", "assistant", "Watching."),
			entry("m-restored", "notice", "Watch restored (was disabled)", {
				custom_type: "monitor_prompt",
				details: { kind: "restored", name: "Deploy watch" },
			}),
			entry("m-delta", "notice", "Delta: disabled flag toggled", {
				custom_type: "monitor_prompt",
				details: { name: "Deploy watch" },
			}),
			entry("a3", "assistant", "All clear."),
		];
		view.rerender(<Transcript pid="monitor-routine-ui" entries={routineRows} />);
		expect(screen.queryByText("Watch restored (was disabled)")).toBeNull();
		expect(screen.queryByText("Delta: disabled flag toggled")).toBeNull();
		expect(view.container.querySelectorAll("[data-condensed-turn]")).toHaveLength(1);
	});

	it("keeps detached generate_video, in-flight generate_video, completed video_status, and standalone video job_result inline (never in CalmReceiptBar or QuietGroupRow)", () => {
		const rows = [
			entry("u1", "user", "Make a sunset clip"),
			tool("t1"),
			entry("tc-gv-q", "tool", "", {
				tool_name: "generate_video",
				tool_call_id: "gv-q",
				tool_state: "done",
				summary: "queued sunset clip",
				details: { stage: "queued", job_id: "vid_1" },
			}),
			tool("t2"),
			entry("tc-vs-done", "tool", "", {
				tool_name: "video_status",
				tool_call_id: "vs-done",
				tool_state: "done",
				summary: "video_status vid_1",
				details: { job_id: "vid_1", state: "completed", content_type: "video/mp4" },
			}),
			entry("jr-video-text", "notice", "Video clip ready", {
				custom_type: "job_result",
				details: {
					job: "vid_1",
					job_id: "obs_1",
					content_type: "video/mp4",
					media_result: true,
				},
			}),
			entry("jr-video-empty", "notice", "", {
				custom_type: "job_result",
				details: {
					job: "vid_2",
					job_id: "obs_2",
					content_type: "video/mp4",
					media_result: true,
				},
			}),
			entry("jr-plain", "notice", "background job 'Lint' completed", {
				custom_type: "job_result",
				details: { job_status: "completed", label: "Lint" },
			}),
			entry("a1", "assistant", "Your clip is ready."),
		];
		const view = render(<Transcript pid="video-jobs-ui" entries={rows} />);
		const anchors = Array.from(
			view.container.querySelectorAll("[data-completion-anchor]"),
			(el) => el.getAttribute("data-completion-anchor"),
		);
		expect(anchors).toContain("tc-gv-q");
		expect(anchors).toContain("tc-vs-done");
		expect(anchors).toContain("jr-video-text");
		expect(anchors).toContain("jr-video-empty");
		expect(screen.getByText("Video clip ready")).toBeTruthy();
		// Video job_result notices stay inline (NOT wrapped in CalmReceiptBar).
		const videoTextAnchor = view.container.querySelector('[data-completion-anchor="jr-video-text"]');
		expect(videoTextAnchor?.querySelector('[data-calm-receipt="job"]')).toBeNull();
		const videoEmptyAnchor = view.container.querySelector('[data-completion-anchor="jr-video-empty"]');
		expect(videoEmptyAnchor?.querySelector('[data-calm-receipt="job"]')).toBeNull();
		expect(videoEmptyAnchor?.querySelector("span.min-w-0")?.textContent?.trim()).toBe("Job result");
		// Ordinary non-media job_result still uses CalmReceiptBar when standalone.
		const standalonePlain = render(
			<Transcript
				pid="plain-job-ui"
				entries={[
					entry("jr-only", "notice", "background job 'Lint' completed", {
						custom_type: "job_result",
						details: { job_status: "completed", label: "Lint" },
					}),
				]}
			/>,
		);
		expect(standalonePlain.container.querySelector('[data-calm-receipt="job"]')).not.toBeNull();

		// In-flight generate_video and completed video_status between peer receipts
		// must split legacy QuietGroupRow and stay visible inline.
		const peerWithVideo = render(
			<Transcript
				pid="peer-video-split"
				entries={[
					entry("peer-1", "peer_message", "first peer"),
					entry("tc-gv-live", "tool", "", {
						tool_name: "generate_video",
						tool_call_id: "gv-live",
						tool_state: "running",
						summary: "generating clip",
					}),
					entry("peer-2", "peer_message", "second peer"),
					entry("tc-vs-peer", "tool", "", {
						tool_name: "video_status",
						tool_call_id: "vs-peer",
						tool_state: "done",
						summary: "video_status ready",
						details: { job_id: "vid_9", state: "completed", content_type: "video/mp4" },
					}),
					entry("peer-3", "peer_message", "third peer"),
				]}
				streaming
			/>,
		);
		const peerAnchors = Array.from(
			peerWithVideo.container.querySelectorAll("[data-completion-anchor]"),
			(el) => el.getAttribute("data-completion-anchor"),
		);
		expect(peerAnchors).toContain("tc-gv-live");
		expect(peerAnchors).toContain("tc-vs-peer");
		expect(peerWithVideo.container.querySelector('[data-quiet-group]')).toBeNull();
	});

	it("renders visible fallback text for empty-text video and music job_result notices (with and without details.label)", () => {
		const rows = [
			entry("u1", "user", "Render clips"),
			tool("t1"),
			entry("jr-vid-unlabeled", "notice", "", {
				custom_type: "job_result",
				details: {
					job: "vid_10",
					job_id: "obs_10",
					content_type: "video/mp4",
					media_result: true,
				},
			}),
			entry("jr-vid-labeled", "notice", "   ", {
				custom_type: "job_result",
				details: {
					job: "vid_11",
					job_id: "obs_11",
					content_type: "video/mp4",
					media_result: true,
					label: "Sunset render",
				},
			}),
			entry("jr-mus-unlabeled", "notice", "", {
				custom_type: "job_result",
				details: {
					material: "music",
					media_result: true,
				},
			}),
			entry("jr-mus-labeled", "notice", "", {
				custom_type: "job_result",
				details: {
					material: "music",
					media_result: true,
					label: "Ambient track",
				},
			}),
			tool("t2"),
			entry("a1", "assistant", "Ready."),
		];
		const view = render(<Transcript pid="empty-media-job-result-ui" entries={rows} />);
		// Both tools stay collapsed while all four media receipts stay visible outside collapsed groups.
		expect(view.container.querySelectorAll("[data-condensed-turn]")).toHaveLength(2);

		const expectations: Array<[string, string]> = [
			["jr-vid-unlabeled", "Job result"],
			["jr-vid-labeled", "Sunset render"],
			["jr-mus-unlabeled", "Job result"],
			["jr-mus-labeled", "Ambient track"],
		];
		for (const [id, expectedText] of expectations) {
			const anchor = view.container.querySelector(`[data-completion-anchor="${id}"]`);
			expect(anchor).not.toBeNull();
			expect(anchor?.querySelector('[data-calm-receipt="job"]')).toBeNull();
			const bodySpan = anchor?.querySelector("span.min-w-0");
			expect(bodySpan).not.toBeNull();
			expect(bodySpan?.textContent?.trim()).toBe(expectedText);
		}
	});
});
