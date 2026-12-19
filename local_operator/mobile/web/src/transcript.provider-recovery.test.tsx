// @vitest-environment happy-dom
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { Transcript } from "./components/transcript";
import { SessionScreen } from "./screens/session-view";
import type { SessionProjection, TranscriptEntry } from "./types";

vi.mock("./router", () => ({ navigate: vi.fn() }));

vi.mock("./api", async () => {
	const { HttpError } = await vi.importActual<typeof import("./api")>("./api");
	return {
		HttpError,
		getHistory: vi.fn(async () => ({ entries: [], has_more: false })),
		getSubagentHistory: vi.fn(async () => ({ entries: [], has_more: false })),
		getSubagentDetail: vi.fn(async () => null),
		imageUrl: vi.fn(() => ""),
		getCommands: vi.fn(async () => ({ commands: [] })),
		getSkills: vi.fn(async () => ({ skills: [] })),
		getModels: vi.fn(async () => ({
			models: [
				{
					provider: "openai",
					model_id: "gpt-5.4",
					selector: "openai/gpt-5.4",
					label: "GPT-5.4",
					reasoning_efforts: [],
					default_reasoning_effort: null,
				},
			],
		})),
		getDirectories: vi.fn(async () => ({ home: "/Users/tester", recent: [], tmp: "" })),
		changeDirectory: vi.fn(async () => ({ ok: true, pid: 1, session_id: "s1" })),
		sendCommand: vi.fn(async () => ({ ok: true, detail: "" })),
		markSessionSeen: vi.fn(async () => ({ ok: true })),
		setSessionPin: vi.fn(async () => ({ ok: true })),
		resumeSession: vi.fn(async () => ({ ok: true, pid: 42, session_id: "s1" })),
	};
});

let slot: { projection: SessionProjection | null; connected: boolean } = {
	projection: null,
	connected: true,
};
vi.mock("./store", async (importOriginal) => {
	const actual = await importOriginal<typeof import("./store")>();
	return {
		...actual,
		useProjection: vi.fn(() => slot),
		retainProjectionStream: vi.fn(() => () => {}),
		retainSessionListStream: vi.fn(() => () => {}),
		useDraft: vi.fn(() => ["", () => {}]),
	};
});

afterEach(() => {
	cleanup();
	vi.clearAllMocks();
});

function entry(
	id: string,
	kind: TranscriptEntry["kind"],
	text = "",
	extra: Partial<TranscriptEntry> = {},
): TranscriptEntry {
	return {
		id,
		kind,
		text,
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
		text_complete: true,
		...extra,
	};
}

function makeProjection(over: Partial<SessionProjection> = {}): SessionProjection {
	return {
		session_id: "s1",
		pid: 1,
		kind: "tui",
		conversation_name: "provider-recovery",
		cwd: "",
		model_label: "anthropic/claude-opus-4-6",
		model_selector: "anthropic/claude-opus-4-6",
		effort: "",
		effort_ladder: [],
		streaming: false,
		activity: "",
		activity_started_s: 0,
		stop_reason: "",
		queued_count: 0,
		ended: false,
		degraded: false,
		transcript: [],
		todos: [],
		subagents: [],
		pending: null,
		pending_count: 0,
		usage: {},
		version: 1,
		...over,
	} satisfies SessionProjection;
}

const providerErrorNotice = (id = "err-1", extra: Partial<TranscriptEntry> = {}) =>
	entry(id, "notice", "rate limit or quota exceeded (HTTP 429): busy", {
		terminal: true,
		details: {
			severity: "error",
			provider_recovery: {
				switch_model: true,
				kind: "quota",
				provider: "anthropic",
			},
		},
		...extra,
	});

describe("Transcript provider recovery Switch model CTA", () => {
	it("renders a Switch model tonal button on standalone switchable error notices and invokes callback", () => {
		const onSwitchModel = vi.fn();
		render(
			<Transcript
				pid="s1"
				entries={[entry("u1", "user", "Run check"), providerErrorNotice()]}
				onSwitchModel={onSwitchModel}
			/>,
		);
		const btn = screen.getByRole("button", { name: "Switch model" });
		expect(btn).toBeTruthy();
		expect(btn.className).toContain("min-h-11");
		expect(btn.className).toContain("border-control");
		fireEvent.click(btn);
		expect(onSwitchModel).toHaveBeenCalledTimes(1);
	});

	it("hides the CTA when severity is not error, switch_model is false, kind is compaction, or callback is absent", () => {
		const onSwitchModel = vi.fn();
		render(
			<Transcript
				pid="s1"
				entries={[
					entry("n-warn", "notice", "warning notice", {
						details: {
							severity: "warning",
							provider_recovery: { switch_model: true },
						},
					}),
					entry("n-false", "notice", "invalid request", {
						details: {
							severity: "error",
							provider_recovery: { switch_model: false },
						},
					}),
					entry("n-none", "notice", "generic error", {
						details: { severity: "error" },
					}),
					entry("n-comp", "compaction", "compacted", {
						details: {
							severity: "error",
							provider_recovery: { switch_model: true },
						},
					}),
				]}
				onSwitchModel={onSwitchModel}
			/>,
		);
		expect(screen.queryByRole("button", { name: "Switch model" })).toBeNull();

		// Also hidden when onSwitchModel is not provided.
		cleanup();
		render(<Transcript pid="s1" entries={[providerErrorNotice()]} />);
		expect(screen.queryByRole("button", { name: "Switch model" })).toBeNull();
	});

	it("SessionScreen opens model sheet on click when connected root session is live, and hides CTA when ended, disconnected, or in subagent view", () => {
		const notice = providerErrorNotice();

		// 1. Live connected root session -> button shows and opens model sheet
		slot = {
			projection: makeProjection({ transcript: [entry("u1", "user", "hi"), notice] }),
			connected: true,
		};
		const view = render(<SessionScreen sessionId="s1" />);
		const btn = screen.getByRole("button", { name: "Switch model" });
		fireEvent.click(btn);
		expect(screen.getByRole("dialog")).toBeTruthy();
		view.unmount();

		// 2. Disconnected -> hidden completely (no disabled button)
		slot = {
			projection: makeProjection({ transcript: [entry("u1", "user", "hi"), notice] }),
			connected: false,
		};
		const view2 = render(<SessionScreen sessionId="s1" />);
		expect(screen.queryByRole("button", { name: "Switch model" })).toBeNull();
		view2.unmount();

		// 3. Ended session -> hidden completely
		slot = {
			projection: makeProjection({
				ended: true,
				transcript: [entry("u1", "user", "hi"), notice],
			}),
			connected: true,
		};
		const view3 = render(<SessionScreen sessionId="s1" />);
		expect(screen.queryByRole("button", { name: "Switch model" })).toBeNull();
		view3.unmount();

		// 4. Subagent view (jobId) -> hidden completely
		slot = {
			projection: makeProjection({ transcript: [entry("u1", "user", "hi"), notice] }),
			connected: true,
		};
		const view4 = render(<SessionScreen sessionId="s1" jobId="job-1" />);
		expect(screen.queryByRole("button", { name: "Switch model" })).toBeNull();
		view4.unmount();
	});
});
