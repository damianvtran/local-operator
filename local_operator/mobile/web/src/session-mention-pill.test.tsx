// @vitest-environment happy-dom
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { Markdown } from "./components/markdown";
import {
	SessionMentionPill,
	SessionMentionProvider,
} from "./components/session-mention-pill";
import { FetchStreamFixture as Stream, settleStream } from "./sse-test-fixture";
import { retainSessionListStream, useSessionSummary } from "./store";
import type { SessionSummary } from "./types";

function summary(over: Partial<SessionSummary>): SessionSummary {
	return {
		session_id: "sess_alpha",
		section: "active",
		conversation_name: "Alpha build",
		cwd: "/Users/damian/work/local-operator",
		model_label: "claude-sonnet-4",
		effort: "hi",
		streaming: false,
		needs_attention: false,
		unseen: false,
		pending_kind: "",
		subagents_running: 0,
		subagents_queued: 0,
		todos_open: 0,
		mtime: Math.floor(Date.now() / 1000) - 120,
		...over,
	};
}

let release: (() => void) | null = null;

async function emitSessions(rows: SessionSummary[]) {
	await settleStream();
	Stream.instances[0].emit("sessions", { sessions: rows });
	await act(async () => {
		await vi.advanceTimersByTimeAsync(20);
	});
}

afterEach(async () => {
	cleanup();
	if (Stream.instances[0] && release) {
		Stream.instances[0].emit("sessions", { sessions: [] });
		if (vi.isFakeTimers()) {
			await act(async () => {
				await vi.advanceTimersByTimeAsync(20);
			});
		}
	}
	release?.();
	release = null;
	if (vi.isFakeTimers()) {
		await vi.advanceTimersByTimeAsync(10001);
		vi.useRealTimers();
	}
	vi.unstubAllGlobals();
	history.replaceState(null, "", "#/");
});

describe("SessionMentionPill performance & store stability", () => {
	it("never re-renders unrelated pills when another session streams at 30Hz", async () => {
		vi.useFakeTimers();
		Stream.install();
		release = retainSessionListStream();

		let alphaRenders = 0;
		let betaRenders = 0;

		function TrackedPill({ id, onRender }: { id: string; onRender: () => void }) {
			onRender();
			const row = useSessionSummary(id);
			return (
				<span data-testid={`tracked-${id}`}>
					{row?.conversation_name ?? "none"}:{String(row?.streaming ?? false)}
				</span>
			);
		}

		render(
			<div>
				<TrackedPill id="sess_alpha" onRender={() => alphaRenders++} />
				<TrackedPill id="sess_beta" onRender={() => betaRenders++} />
			</div>,
		);

		await emitSessions([
			summary({ session_id: "sess_alpha", conversation_name: "Alpha", streaming: false, mtime: 100 }),
			summary({ session_id: "sess_beta", conversation_name: "Beta", streaming: false, mtime: 90 }),
		]);

		const betaAfterSeed = betaRenders;
		const alphaAfterSeed = alphaRenders;

		// Simulate rapid ticks updating ONLY sess_alpha while sess_beta sends fresh JSON with same fields.
		for (let tick = 1; tick <= 5; tick++) {
			await emitSessions([
				summary({
					session_id: "sess_alpha",
					conversation_name: "Alpha",
					streaming: tick % 2 === 1,
					mtime: 100 + tick,
				}),
				summary({ session_id: "sess_beta", conversation_name: "Beta", streaming: false, mtime: 90 }),
			]);
		}

		expect(alphaRenders).toBeGreaterThan(alphaAfterSeed);
		expect(betaRenders).toBe(betaAfterSeed);
	});
});

describe("SessionMentionPill rendering, navigation, and hover card", () => {
	it("shows live spinner + live title, navigates on click, and no-ops for current session", async () => {
		vi.useFakeTimers();
		Stream.install();
		release = retainSessionListStream();

		render(
			<SessionMentionProvider currentSessionId="sess_self">
				<p>
					<SessionMentionPill sessionId="sess_alpha" fallbackLabel="Fallback Alpha" />
					<SessionMentionPill sessionId="sess_self" fallbackLabel="Self" />
				</p>
			</SessionMentionProvider>,
		);

		// Before list arrives, falls back to markdown label.
		const alphaPill = screen.getByRole("button", { name: "Open session Fallback Alpha" });
		expect(alphaPill.textContent).toBe("Fallback Alpha");
		expect(alphaPill.getAttribute("data-session-status")).toBe("unknown");

		// Live frame arrives with running session & renamed title.
		await emitSessions([
			summary({
				session_id: "sess_alpha",
				conversation_name: "Live Alpha Rename",
				streaming: true,
			}),
			summary({
				session_id: "sess_self",
				conversation_name: "Current Work",
				streaming: false,
			}),
		]);

		expect(alphaPill.textContent).toBe("Live Alpha Rename");
		expect(alphaPill.getAttribute("data-session-status")).toBe("running");
		expect(alphaPill.querySelector(".lo-spinner")).not.toBeNull();

		// Clicking current session pill is a no-op.
		history.replaceState(null, "", "#/s/sess_self");
		const selfPill = screen.getByRole("button", { name: "Current Work (current session)" });
		expect(selfPill.getAttribute("aria-current")).toBe("page");
		fireEvent.click(selfPill);
		expect(location.hash).toBe("#/s/sess_self");

		// Clicking another session navigates to #/s/<id>.
		fireEvent.click(alphaPill);
		expect(location.hash).toBe("#/s/sess_alpha");
	});

	it("opens a lazy hover card on non-touch hover, supports copy id, enforces single-open, and dismisses on Escape/scroll", async () => {
		vi.useFakeTimers();
		Stream.install();
		release = retainSessionListStream();

		const writeText = vi.fn().mockResolvedValue(undefined);
		Object.defineProperty(navigator, "clipboard", {
			value: { writeText },
			configurable: true,
		});

		render(
			<div>
				<SessionMentionPill sessionId="sess_alpha" fallbackLabel="Alpha" />
				<SessionMentionPill sessionId="sess_missing" fallbackLabel="Archived Run" />
			</div>,
		);

		await emitSessions([
			summary({
				session_id: "sess_alpha",
				conversation_name: "Remote Build Verification Run",
				cwd: "/Users/damian/work/local-operator",
				model_label: "claude-opus-4",
				effort: "hi",
				locality: "remote",
				owner_device_name: "Mac Studio",
				needs_attention: true,
				pending_kind: "approval",
			}),
		]);

		// Card is NOT in the DOM at rest.
		expect(document.querySelector("[data-session-mention-card]")).toBeNull();

		const alphaPill = document.querySelector('[data-session-mention="sess_alpha"]') as HTMLButtonElement;
		const missingPill = document.querySelector('[data-session-mention="sess_missing"]') as HTMLButtonElement;

		// Touch pointer never opens hover card.
		fireEvent.pointerDown(alphaPill, { pointerType: "touch" });
		fireEvent.pointerEnter(alphaPill, { pointerType: "touch" });
		await act(async () => {
			await vi.advanceTimersByTimeAsync(200);
		});
		expect(document.querySelector("[data-session-mention-card]")).toBeNull();

		// Mouse hover opens the card with full metadata.
		fireEvent.pointerEnter(alphaPill, { pointerType: "mouse" });
		await act(async () => {
			await vi.advanceTimersByTimeAsync(150);
		});
		const alphaCard = document.querySelector('[data-session-mention-card="sess_alpha"]');
		expect(alphaCard).not.toBeNull();
		expect(alphaCard?.textContent).toContain("Remote Build Verification Run");
		expect(alphaCard?.textContent).toContain("Waiting for you");
		expect(alphaCard?.textContent).toContain("claude-opus-4 · high");
		expect(alphaCard?.textContent).toContain("~/work/local-operator");
		expect(alphaCard?.textContent).toContain("On \u2068Mac Studio\u2069");
		expect(alphaCard?.textContent).toContain("sess_alpha");
		// MAJOR-2: no outer <bdi> around the interpolated remote sentence.
		expect(alphaCard?.querySelector("bdi")).toBeNull();
		// D4/MAJOR-3: untruncated title (no line-clamp-2).
		expect(alphaCard?.innerHTML).not.toContain("line-clamp-2");
		// D1/MAJOR-4: pill clamps to min(12rem, 100%) with min-w-0.
		expect(alphaPill.className).toContain("min-w-0");
		expect(alphaPill.className).toContain("max-w-[min(12rem,100%)]");
		// D9: aria-describedby covers status + descriptive body, excluding Copy button.
		const describedIds = (alphaPill.getAttribute("aria-describedby") ?? "").split(/\s+/).filter(Boolean);
		expect(describedIds.length).toBeGreaterThan(0);
		const describedText = describedIds
			.map((id) => document.getElementById(id)?.textContent ?? "")
			.join(" ");
		expect(describedText).toContain("Remote Build Verification Run");
		expect(describedText).toContain("Waiting for you");
		expect(describedText).not.toContain("Copy");

		// Copy ID button inside hover card works (D6: stable slot with live announcement).
		const copyBtn = screen.getByTestId("session-mention-copy-id");
		await act(async () => {
			fireEvent.click(copyBtn);
			await Promise.resolve();
		});
		expect(writeText).toHaveBeenCalledWith("sess_alpha");
		expect(copyBtn.querySelector("span > span")?.textContent).toBe("Copied");
		expect(alphaCard?.querySelector('[aria-live="polite"]')?.textContent).toBe("Copied sess_alpha");

		// Hovering a second pill closes the first card (single-open coordinator) and shows fallback hint.
		fireEvent.pointerEnter(missingPill, { pointerType: "mouse" });
		await act(async () => {
			await vi.advanceTimersByTimeAsync(150);
		});
		expect(document.querySelector('[data-session-mention-card="sess_alpha"]')).toBeNull();
		const missingCard = document.querySelector('[data-session-mention-card="sess_missing"]');
		expect(missingCard).not.toBeNull();
		expect(missingCard?.textContent).toContain("Archived Run");
		expect(missingCard?.textContent).toContain("Select to open session");
		expect(missingCard?.textContent).toContain("sess_missing");

		// Escape dismisses the card.
		fireEvent.keyDown(document, { key: "Escape" });
		expect(document.querySelector("[data-session-mention-card]")).toBeNull();

		// Scroll dismisses an open card.
		fireEvent.pointerEnter(missingPill, { pointerType: "mouse" });
		await act(async () => {
			await vi.advanceTimersByTimeAsync(150);
		});
		expect(document.querySelector('[data-session-mention-card="sess_missing"]')).not.toBeNull();
		fireEvent.scroll(window);
		expect(document.querySelector("[data-session-mention-card]")).toBeNull();
	});

	it("supports ArrowDown into Copy button, Escape return without reopen, and never steals external focus (D3/MAJOR-1)", async () => {
		vi.useFakeTimers();
		Stream.install();
		release = retainSessionListStream();

		render(
			<div>
				<textarea data-testid="composer-input" />
				<SessionMentionPill sessionId="sess_kbd" fallbackLabel="Keyboard Session" />
			</div>,
		);

		await emitSessions([
			summary({
				session_id: "sess_kbd",
				conversation_name: "Keyboard Session",
			}),
		]);

		const pill = document.querySelector('[data-session-mention="sess_kbd"]') as HTMLButtonElement;
		const textarea = screen.getByTestId("composer-input") as HTMLTextAreaElement;

		// (a) Focus pill -> opens card -> ArrowDown moves focus to Copy button -> Escape returns focus to pill without reopening.
		act(() => {
			pill.focus();
		});
		expect(document.querySelector('[data-session-mention-card="sess_kbd"]')).not.toBeNull();

		fireEvent.keyDown(pill, { key: "ArrowDown" });
		const copyBtn = screen.getByTestId("session-mention-copy-id");
		expect(document.activeElement).toBe(copyBtn);

		fireEvent.keyDown(copyBtn, { key: "Escape" });
		expect(document.querySelector('[data-session-mention-card="sess_kbd"]')).toBeNull();
		expect(document.activeElement).toBe(pill);

		// (b) External composer textarea focused + mouse hover pill + Escape closes card WITHOUT stealing focus.
		act(() => {
			textarea.focus();
		});
		expect(document.activeElement).toBe(textarea);

		fireEvent.pointerEnter(pill, { pointerType: "mouse" });
		await act(async () => {
			await vi.advanceTimersByTimeAsync(150);
		});
		expect(document.querySelector('[data-session-mention-card="sess_kbd"]')).not.toBeNull();

		fireEvent.keyDown(document, { key: "Escape" });
		expect(document.querySelector('[data-session-mention-card="sess_kbd"]')).toBeNull();
		expect(document.activeElement).toBe(textarea);

		// Scroll dismissal also preserves external focus.
		fireEvent.pointerEnter(pill, { pointerType: "mouse" });
		await act(async () => {
			await vi.advanceTimersByTimeAsync(150);
		});
		expect(document.querySelector('[data-session-mention-card="sess_kbd"]')).not.toBeNull();
		fireEvent.scroll(window);
		expect(document.querySelector('[data-session-mention-card="sess_kbd"]')).toBeNull();
		expect(document.activeElement).toBe(textarea);
	});

	it("applies contentDir on pill label and card title, recovers hybrid touch->keyboard focus, and tolerates copy rejection (D2/MINOR-2/D6)", async () => {
		vi.useFakeTimers();
		Stream.install();
		release = retainSessionListStream();

		Object.defineProperty(navigator, "clipboard", {
			value: { writeText: vi.fn().mockRejectedValue(new Error("denied")) },
			configurable: true,
		});

		render(
			<div dir="rtl">
				<SessionMentionPill sessionId="sess_ltr" fallbackLabel="English Pipeline Run" />
				<SessionMentionPill sessionId="sess_rtl" fallbackLabel="اردو سیشن" />
			</div>,
		);

		const ltrPill = document.querySelector('[data-session-mention="sess_ltr"]') as HTMLButtonElement;
		const rtlPill = document.querySelector('[data-session-mention="sess_rtl"]') as HTMLButtonElement;

		expect(ltrPill.querySelector("span.truncate")?.getAttribute("dir")).toBe("ltr");
		expect(rtlPill.querySelector("span.truncate")?.getAttribute("dir")).toBe("rtl");

		// Hybrid touch -> blur resets lastPointerType so subsequent keyboard focus opens the card.
		fireEvent.pointerDown(ltrPill, { pointerType: "touch" });
		fireEvent.blur(ltrPill);
		act(() => {
			ltrPill.focus();
		});
		const card = document.querySelector('[data-session-mention-card="sess_ltr"]');
		expect(card).not.toBeNull();
		expect(card?.querySelector('[dir="ltr"]')?.textContent).toBe("English Pipeline Run");

		// Rejected clipboard write does not throw or falsely show "Copied".
		const copyBtn = screen.getByTestId("session-mention-copy-id");
		await act(async () => {
			fireEvent.click(copyBtn);
			await Promise.resolve();
		});
		expect(copyBtn.querySelector("span > span")?.textContent).toBe("Copy");
	});
});

describe("Markdown session mention gating and sanitization", () => {
	it("renders interactive pills when sessionChips is enabled", () => {
		const { container } = render(
			<Markdown
				text={"Check [Build fix](session://a1b2c3d4e5f6) and [Docs](https://example.com)."}
				sessionChips
			/>,
		);
		const pill = screen.getByTestId("session-mention-pill");
		expect(pill.getAttribute("data-session-mention")).toBe("a1b2c3d4e5f6");
		expect(pill.textContent).toBe("Build fix");
		expect(container.querySelector("a")?.getAttribute("href")).toBe("https://example.com");
	});

	it("degrades to plain span when sessionChips is disabled (bridge/library default)", () => {
		const { container } = render(
			<Markdown text={"Untrusted [Build fix](session://a1b2c3d4e5f6) link."} />,
		);
		expect(screen.queryByTestId("session-mention-pill")).toBeNull();
		expect(container.querySelector("a")).toBeNull();
		expect(container.textContent).toContain("Build fix");
	});

	it("degrades malformed session: hrefs to plain span even with sessionChips enabled", () => {
		const { container } = render(
			<Markdown
				text={"Bad [Escape](session://../secret) and [Query](session://abc?x=1) links."}
				sessionChips
			/>,
		);
		expect(screen.queryByTestId("session-mention-pill")).toBeNull();
		expect(container.querySelector("a")).toBeNull();
		expect(container.textContent).toContain("Escape");
		expect(container.textContent).toContain("Query");
	});

	it("keeps inline code and fenced code blocks literal", () => {
		const { container } = render(
			<Markdown
				text={
					"Inline `[Build fix](session://a1b2c3d4e5f6)`.\n\n" +
					"```\n[Build fix](session://a1b2c3d4e5f6)\n```"
				}
				sessionChips
			/>,
		);
		expect(screen.queryByTestId("session-mention-pill")).toBeNull();
		expect(container.querySelector("code")?.textContent).toBe(
			"[Build fix](session://a1b2c3d4e5f6)",
		);
		expect(container.querySelector("pre")?.textContent).toContain(
			"[Build fix](session://a1b2c3d4e5f6)",
		);
	});

	it("supports session mentions inside emphasis and table cells", () => {
		const md =
			"**[Bold run](session://bold_1)** and *[Italic run](session://ital_2)*\n\n" +
			"| Session | Note |\n|---|---|\n| [Table run](session://tbl_3) | ok |";
		render(<Markdown text={md} sessionChips />);
		const pills = screen.getAllByTestId("session-mention-pill");
		expect(pills.map((p) => p.getAttribute("data-session-mention"))).toEqual([
			"bold_1",
			"ital_2",
			"tbl_3",
		]);
	});
});
