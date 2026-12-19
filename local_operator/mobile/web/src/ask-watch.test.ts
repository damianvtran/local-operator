// The page's standing view of every waiting ask: when it reads, what it cues, and
// that it never lets a failed read or a backlog masquerade as an arrival. The
// cue RULES are `ask-rules.vectors.test.ts`'s; this file is the wiring around them.
import { describe, expect, it, vi } from "vitest";
import { createAskWatch } from "./ask-watch";
import type { PendingAsk } from "./types";

const row = (id: string, patch: Partial<PendingAsk> = {}): PendingAsk =>
	({
		ask_id: id,
		session_id: "s-71c4",
		created_at: 1,
		expires_at: 0,
		timeout_s: 900,
		urgent: false,
		status: "open",
		questions: [{ id: "q", question: `Question of ${id}?` }],
		...patch,
	}) as unknown as PendingAsk;

function rig(over: { foreground?: boolean; typing?: boolean; current?: string | null } = {}) {
	let rows: PendingAsk[] = [];
	let fail = false;
	let at = 1_000_000;
	const haptic = vi.fn();
	const watch = createAskWatch({
		read: async () => {
			if (fail) throw new Error("offline");
			return rows;
		},
		now: () => at,
		currentSessionId: () => over.current ?? null,
		sessionName: (id) => (id === "s-71c4" ? "Release notes" : "Other chat"),
		foreground: () => over.foreground ?? true,
		typing: () => over.typing ?? false,
		haptic,
	});
	return {
		watch,
		haptic,
		set: (next: PendingAsk[]) => (rows = next),
		failing: (value: boolean) => (fail = value),
		tick: (ms: number) => (at += ms),
	};
}

describe("ask watch", () => {
	it("cues nothing on the first read: that read is the baseline, not an arrival", async () => {
		const r = rig();
		r.set([row("a-3f07")]);
		await r.watch.refresh();
		expect(r.watch.getSnapshot().cue).toBeNull();
		expect(r.watch.getSnapshot().asks).toHaveLength(1);
	});

	it("cues the ask that appears after the baseline, naming the conversation", async () => {
		const r = rig();
		await r.watch.refresh();
		r.set([row("a-3f07")]);
		await r.watch.refresh();
		const snap = r.watch.getSnapshot();
		expect(snap.cue).toMatchObject({ titleKey: "one", sessionName: "Release notes", sameConversation: false });
		expect(snap.cueSeq).toBe(1);
	});

	it("merges a second ask inside the window and replaces the banner (cueSeq moves)", async () => {
		const r = rig({ current: "s-71c4" });
		await r.watch.refresh();
		r.set([row("a-3f07")]);
		await r.watch.refresh();
		r.tick(2_000);
		r.set([row("a-3f07"), row("a-9a2c")]);
		await r.watch.refresh();
		expect(r.watch.getSnapshot().cue).toMatchObject({ titleKey: "many_same", count: 2, merged: true, sameConversation: true });
		expect(r.watch.getSnapshot().cueSeq).toBe(2);
	});

	it("does not replay a backlog as a banner when the page comes back to the front", async () => {
		const state = { foreground: false };
		const r = rig(state);
		await r.watch.refresh();
		r.set([row("a-3f07")]);
		await r.watch.refresh(); // hidden: no cue, but the baseline advances
		state.foreground = true;
		await r.watch.refresh();
		expect(r.watch.getSnapshot().cue).toBeNull();
	});

	it("a failed read keeps the last list, raises nothing, and the next read recovers", async () => {
		const r = rig();
		await r.watch.refresh();
		r.set([row("a-3f07")]);
		r.failing(true);
		await expect(r.watch.refresh()).resolves.toBeUndefined();
		expect(r.watch.getSnapshot().cue).toBeNull();
		r.failing(false);
		await r.watch.refresh();
		expect(r.watch.getSnapshot().cue?.askIds).toEqual(["a-3f07"]);
	});

	it("coalesces reads that arrive while one is in flight into exactly one more", async () => {
		const reads = vi.fn(async () => [] as PendingAsk[]);
		const watch = createAskWatch({
			read: reads, now: () => 0, currentSessionId: () => null, sessionName: () => undefined,
			foreground: () => true, typing: () => false,
		});
		await Promise.all([watch.refresh(), watch.refresh(), watch.refresh()]);
		await new Promise((resolve) => setTimeout(resolve, 0));
		expect(reads).toHaveBeenCalledTimes(2);
	});

	it("dismissing the banner keeps the asks (they are still the count's)", async () => {
		const r = rig();
		await r.watch.refresh();
		r.set([row("a-3f07")]);
		await r.watch.refresh();
		r.watch.dismissCue();
		expect(r.watch.getSnapshot().cue).toBeNull();
		expect(r.watch.getSnapshot().asks).toHaveLength(1);
	});

	it("asks for a refresh after 30 s of silence, and retries once per window, not per tick", async () => {
		const r = rig();
		await r.watch.refresh(); // attempt at t0
		const idle = { lastFrameAt: 1_000_000, connection: "connected" as const };
		r.tick(29_999);
		expect(r.watch.liveness(idle)).toBe("live");
		r.tick(1);
		expect(r.watch.liveness(idle)).toBe("refresh-now");
		await r.watch.refresh();
		expect(r.watch.liveness(idle)).toBe("live");
	});

	it("a read that was in flight when the relay changed is dropped, not applied to the new one", async () => {
		/* The epoch guard: without it a slow read from the OLD relay lands after
		   reset() and its asks become the new relay's baseline (or its cue). */
		let release: (rows: PendingAsk[]) => void = () => {};
		const watch = createAskWatch({
			read: () => new Promise<PendingAsk[]>((resolve) => (release = resolve)),
			now: () => 0, currentSessionId: () => null, sessionName: () => undefined,
			foreground: () => true, typing: () => false,
		});
		const flying = watch.refresh();
		watch.reset();
		release([row("a-old")]);
		await flying;
		expect(watch.getSnapshot()).toEqual({ asks: null, cue: null, cueSeq: 0 });
	});

	it("reset forgets the baseline: asks of the old relay say nothing about the new one", async () => {
		const r = rig();
		r.set([row("a-3f07")]);
		await r.watch.refresh();
		r.watch.reset();
		expect(r.watch.getSnapshot()).toEqual({ asks: null, cue: null, cueSeq: 0 });
		await r.watch.refresh();
		expect(r.watch.getSnapshot().cue).toBeNull();
	});

	it("hands the cue's haptic to the dep it is given (the live page gives none: see the host)", async () => {
		const r = rig();
		await r.watch.refresh();
		r.set([row("a-3f07", { urgent: true })]);
		await r.watch.refresh();
		expect(r.watch.getSnapshot().cue?.haptic).toBe("warning");
		expect(r.haptic).toHaveBeenCalledWith("warning");
	});
});
