// @vitest-environment happy-dom
import { act, cleanup, render } from "@testing-library/react";
import { useEffect } from "react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { Markdown } from "./components/markdown";
import { Transcript } from "./components/transcript";
import { FetchStreamFixture as Stream, settleStream } from "./sse-test-fixture";
import { projectionRevealEpoch, retainProjectionStream, useProjection } from "./store";
import type { TranscriptEntry } from "./types";

const SID = "stream-reveal-fixture";
const row = (id: string, text: string, overrides: Partial<TranscriptEntry> = {}): TranscriptEntry => ({
	id, text, kind: "assistant", final: false, tool_call_id: "", tool_name: "", tool_state: "done",
	summary: "", intent: "", diff_added: 0, diff_removed: 0, elapsed_s: 0, error: "", details: {}, ...overrides,
});
const history = row("history", "Previous answer", { final: true });

function Probe() {
	const { projection, connected } = useProjection(SID);
	useEffect(() => retainProjectionStream(SID), []);
	return projection && <Transcript pid={SID} entries={projection.transcript} streaming={projection.streaming}
		inlineUi={projection.inline_ui} revealEpoch={projectionRevealEpoch(projection, connected)} />;
}

async function frame(source: Stream, version: number, entries: TranscriptEntry[], streaming = true, inline_ui?: unknown) {
	await act(async () => {
		source.emit("projection", { session_id: SID, pid: 42, version, streaming, transcript: entries, inline_ui });
		await settleStream();
	});
}

const noPreference = Object.assign(new EventTarget(), { matches: true });
const effects: {
	target: HTMLElement; effect: { target: HTMLElement }; text: string; id: string;
	active: boolean; finished: Promise<void>; cancel: ReturnType<typeof vi.fn>;
	frames: Keyframe[]; options?: KeyframeAnimationOptions;
}[] = [];
const originalAnimate = Object.getOwnPropertyDescriptor(Element.prototype, "animate");
const originalGetAnimations = Object.getOwnPropertyDescriptor(Element.prototype, "getAnimations");
function restore(name: string, original: PropertyDescriptor | undefined) {
	if (original) Object.defineProperty(Element.prototype, name, original);
	else Reflect.deleteProperty(Element.prototype, name);
}
const finishEffects = () => act(async () => {
	// Use the actual animation deadline so the wrapper checks test retirement,
	// not a rounded clock value or a particular easing/duration choice.
	const duration = Math.max(0, ...effects.filter((effect) => effect.active).map((effect) => Number(effect.options?.duration)));
	await vi.advanceTimersByTimeAsync(duration);
});
const anchor = (id: string) => document.querySelector(`[data-completion-anchor="${id}"]`);

beforeEach(() => {
	vi.useFakeTimers();
	Stream.install();
	vi.spyOn(window, "matchMedia").mockImplementation(() => noPreference as unknown as MediaQueryList);
	noPreference.matches = true;
	effects.length = 0;
	Object.defineProperty(Element.prototype, "animate", { configurable: true, value(this: HTMLElement, frames: Keyframe[], options?: KeyframeAnimationOptions) {
		let done!: () => void;
		let reject!: (reason: unknown) => void;
		const finished = new Promise<void>((resolve, rejected) => { done = resolve; reject = rejected; });
		// Row effects do not subscribe to finished.
		void finished.catch(() => undefined);
		const timer = setTimeout(() => { effect.active = false; done(); }, Number(options?.duration) || 0);
		const cancel = vi.fn(() => {
			effect.active = false;
			clearTimeout(timer);
			reject(new DOMException("cancelled", "AbortError"));
		});
		const effect = { target: this, effect: { target: this }, text: this.textContent ?? "", id: "", active: true, finished, cancel, frames, options };
		effects.push(effect);
		return effect;
	} });
	Object.defineProperty(Element.prototype, "getAnimations", { configurable: true, value(this: HTMLElement, { subtree } = { subtree: false }) {
		return effects.filter(effect => effect.active &&
			(this === effect.target || (subtree && this.contains(effect.target))));
	} });
});

afterEach(async () => {
	cleanup();
	await vi.advanceTimersByTimeAsync(10001);
	vi.useRealTimers(); vi.unstubAllGlobals(); vi.restoreAllMocks();
	restore("animate", originalAnimate); restore("getAnimations", originalGetAnimations);
});

it("fades a plan once, then only changed and added rows without restarting unchanged wheels", () => {
	const epoch = {};
	const prompt = row("prompt", "Plan it", { kind: "user", final: true });
	const mutation = (id: string, op: string, items: string[]) => row(id, "", {
		kind: "tool", tool_call_id: id, tool_name: "todo", details: { args: { op, items } }, final: true,
	});
	const initial = [prompt, mutation("init", "init", ["Same", "Same", "Parallel"]), mutation("s", "start", ["Parallel"])];
	const paint = (entries: TranscriptEntry[]) => <Transcript pid={SID} entries={entries} todos={[]} streaming revealEpoch={epoch} />;
	const view = render(paint([prompt]));
	view.rerender(paint(initial));
	const plan = () => view.container.querySelector("[data-inline-todos]");
	const fades = () => effects.filter(effect => effect.target.closest("[data-inline-todos]"));
	expect(fades().map(effect => effect.target)).toEqual([plan()]);
	const wheel = plan()?.querySelector(".lo-spinner");
	const second = plan()?.querySelectorAll("li")[1];
	const update = [...initial, mutation("d", "done", ["Same"]), mutation("a", "add", ["Later"])];
	view.rerender(paint(update));
	expect(fades().map(effect => effect.target)).toEqual([plan(), plan()?.querySelector("li"), plan()?.querySelector("li:last-child")]);
	expect(fades().every(effect => effect.frames.every(frame => Object.keys(frame).join() === "opacity"))).toBe(true);
	const reading = row("work", "", { kind: "tool", tool_name: "read", tool_call_id: "reading", tool_state: "running" });
	view.rerender(paint([...update, reading]));
	view.rerender(paint([...update, { ...reading, tool_state: "done" }, row("answer", "Fresh prose")]));
	expect(plan()?.querySelector(".lo-spinner") === wheel).toBe(true);
	expect(plan()?.querySelectorAll("li")[1] === second).toBe(true);
	expect(fades()).toHaveLength(3);
	noPreference.matches = false;
	view.rerender(paint([...update, mutation("quiet", "add", ["Quiet"])]));
	expect(plan()?.textContent).toContain("Quiet");
	expect(fades()).toHaveLength(3);
});

it("reveals only live suffix and tool arrivals, preserving markup and settling hard changes", async () => {
	render(<Probe />);
	await settleStream();
	const source = Stream.instances[0];
	await frame(source, 1, [history]);
	expect(effects).toHaveLength(0);
	await frame(source, 2, [history, row("answer", "**Ready** for this")]);
	expect(effects.map(effect => effect.text.trimStart())).toEqual(["Ready for this"]);
	const bold = anchor("answer")?.querySelector("strong");
	await frame(source, 3, [history, row("answer", "**Ready** for this new addition")]);
	expect(effects.map(effect => effect.text.trimStart())).toEqual(["Ready for this", "new addition"]);
	// One paint-only, undelayed ramp on a stable text node, not word children.
	expect(effects[1].target.childNodes).toHaveLength(1);
	expect(effects[1].target.firstChild?.nodeType).toBe(Node.TEXT_NODE);
	expect(effects[1].frames).toEqual([{ opacity: 0.15 }, { opacity: 1 }]);
	expect(effects[1].options?.delay).toBeUndefined();
	expect(effects[1].options?.fill).toBeUndefined();
	expect(effects[0].cancel).toHaveBeenCalledOnce();
	expect(anchor("answer")?.querySelector("strong")).toBe(bold);
	// A pinned inline tool row (e.g. bang-mode user_run) mounts directly and
	// animates on arrival while ordinary tools condense immediately into a bar.
	const tool = row("tool", "", {
		kind: "tool",
		tool_call_id: "read",
		tool_name: "read_file",
		summary: "README.md",
		details: { user_run: true },
		final: true,
	});
	await frame(source, 4, [history, row("answer", "**Ready** for this new addition"), tool]);
	expect(effects[2].target).toBe(anchor("tool"));
	await frame(source, 5, [history, row("answer", "Corrected right now"), tool]);
	expect(anchor("answer")?.textContent).toBe("Corrected right now");
	// A correction may remove the old suffix node entirely. Either way the
	// corrected row must have no running effect on its visible subtree.
	expect(anchor("answer")?.getAnimations({ subtree: true })).toHaveLength(0);
	await frame(source, 6, [history, row("answer", "Corrected right now. Final write.", { final: true }), tool], false);
	expect(anchor("answer")?.textContent).toBe("Corrected right now. Final write.");
	expect(effects).toHaveLength(3);
	expect(effects[2].cancel).toHaveBeenCalledOnce();
});

it("keeps a negotiated widget mounted while only the following prose fades", async () => {
	render(<Probe />);
	await settleStream();
	const source = Stream.instances[0];
	const before = "**Ready** for the figures.\n\n";
	const payload = { type: "table", title: "Exact counts", columns: ["Total"], rows: [["9007199254740993"]] };
	const sidecar = (text: string) => ({ version: 1, messages: {
		answer: { version: 1, text, widgets: [{ offset: before.length, payload }] },
	} });
	await frame(source, 1, [history, row("answer", before)]);
	expect(anchor("answer")?.querySelector("table")).toBeNull();
	const closed = `${before}Counts verified`;
	await frame(source, 2, [history, row("answer", closed)], true, sidecar(closed));
	const table = anchor("answer")?.querySelector("table");
	expect(table?.textContent).toContain("9007199254740993");
	expect(effects).toHaveLength(0);
	const appended = `${closed} against the report.`;
	await frame(source, 3, [history, row("answer", appended)], true, sidecar(appended));
	expect(effects.map(effect => effect.text.trimStart())).toEqual(["against the report."]);
	expect(anchor("answer")?.querySelector("table")).toBe(table);
	expect(anchor("answer")?.querySelector("strong")?.textContent).toBe("Ready");
	await frame(source, 4, [history, row("answer", appended, { final: true })], false, sidecar(appended));
	expect(anchor("answer")?.querySelector("table")).toBe(table);
	expect(effects[0].cancel).not.toHaveBeenCalled();
	await finishEffects();
	expect(anchor("answer")?.getAnimations({ subtree: true })).toHaveLength(0);
});

it("treats a clean SSE reconnect as a baseline and resumes only with the next live append", async () => {
	render(<Probe />);
	await settleStream();
	const first = Stream.instances[0];
	await frame(first, 100, [history, row("answer", "Original seed")]);
	await act(async () => { await vi.advanceTimersByTimeAsync(6000); first.end(); await vi.advanceTimersByTimeAsync(250); });
	const second = Stream.instances[1];
	await frame(second, 1, [history, row("answer", "Original seed plus reconnect catchup")]);
	expect(effects).toHaveLength(0);
	await frame(second, 2, [history, row("answer", "Original seed plus reconnect catchup and live")]);
	expect(effects.map(effect => effect.text.trimStart())).toEqual(["and live"]);
});

it("keeps joined RTL and emoji text intact and settles when reduced motion changes", async () => {
	render(<Probe />);
	await settleStream();
	const source = Stream.instances[0];
	await frame(source, 1, [history, row("answer", "مرحبا 👩")]);
	await frame(source, 2, [history, row("answer", "مرحبا 👩‍🔬 الباحثة")]);
	expect(anchor("answer")?.textContent).toBe("مرحبا 👩‍🔬 الباحثة");
	expect(effects.map(effect => effect.text.trimStart())).toEqual(["الباحثة"]);
	noPreference.matches = false;
	noPreference.dispatchEvent(new Event("change"));
	expect(effects[0].cancel).toHaveBeenCalledOnce();
	await frame(source, 3, [history, row("answer", "مرحبا 👩‍🔬 الباحثة هنا")]);
	expect(anchor("answer")?.textContent).toBe("مرحبا 👩‍🔬 الباحثة هنا");
	expect(effects).toHaveLength(1);
});

it.each(["plain", "wrapped"] as const)("keeps both range endpoints when selection moves to the %s run after a retired fade", async (shape) => {
	render(<Probe />);
	await settleStream();
	const source = Stream.instances[0];
	const text = "Start here first second";
	await frame(source, 1, [history, row("answer", "Start here")]);
	const line = anchor("answer")!.querySelector("p > span")!;
	const selection = document.getSelection()!;
	await frame(source, 2, [history, row("answer", "Start here first")]);
	const first = effects[0].target.firstChild!;
	selection.setBaseAndExtent(first, 1, first, 6);
	await finishEffects();
	expect(selection.anchorNode).toBe(first);
	expect(first.isConnected).toBe(true);
	await frame(source, 3, [history, row("answer", text)]);
	const secondHost = effects[1].target;
	if (shape === "wrapped") {
		// Keep the second wrapper past animation settlement with a range
		// spanning both suffixes, then narrow to the right endpoint alone.
		selection.setBaseAndExtent(first, 1, secondHost.firstChild!, 7);
	}
	await finishEffects();
	const second = shape === "plain" ? line.lastChild! : secondHost.firstChild!;
	expect(second.nodeType).toBe(Node.TEXT_NODE);
	expect(second.textContent).toBe(" second");
	expect(second.parentNode).toBe(shape === "plain" ? line : secondHost);
	await act(async () => {
		selection.setBaseAndExtent(second, 1, second, 7);
		document.dispatchEvent(new Event("selectionchange"));
	});
	await finishEffects();
	expect(second.isConnected).toBe(true);
	expect([selection.anchorNode, selection.anchorOffset, selection.focusNode, selection.focusOffset])
		.toEqual([second, 1, second, 7]);
	expect(selection.toString()).toBe("second");
	expect(line.textContent).toBe(text);
	expect(effects).toHaveLength(2);
	await act(async () => {
		selection.removeAllRanges();
		document.dispatchEvent(new Event("selectionchange"));
	});
	expect(line.childNodes).toHaveLength(1);
	expect(line.firstChild?.nodeType).toBe(Node.TEXT_NODE);
	expect(line.textContent).toBe(text);
});

it("retires finished suffix wrappers through a sustained paragraph and same-text final", async () => {
	render(<Probe />);
	await settleStream();
	const source = Stream.instances[0];
	let text = "[Reference](https://example.test) followed by steady prose";
	await frame(source, 1, [history, row("answer", text)]);
	const paragraph = anchor("answer")!.querySelector("p")!;
	const link = paragraph.querySelector("a")!;
	link.focus();
	const selection = document.getSelection()!;
	let selected: Node | undefined;
	for (let i = 0; i < 204; i++) {
		text += ` word${i}`;
		await frame(source, i + 2, [history, row("answer", text)]);
		if (i === 0) {
			selected = effects[0].target.firstChild!;
			selection.setBaseAndExtent(selected, 1, selected, 5);
		}
		await finishEffects();
		if (i === 1) {
			selected = paragraph.firstElementChild!.lastChild!;
			expect(selected.nodeType).toBe(Node.TEXT_NODE);
			expect(selected.textContent).toBe(" word1");
			await act(async () => {
				selection.setBaseAndExtent(selected!, 1, selected!, 5);
				document.dispatchEvent(new Event("selectionchange"));
			});
		}
		expect(paragraph.querySelectorAll("span")).toHaveLength(2);
	}
	await frame(source, 206, [history, row("answer", text, { final: true })], false);
	expect(paragraph.textContent).toBe(text.replace("[Reference](https://example.test)", "Reference"));
	// The sole extra wrapper protects the following selected plain node.
	// A collapsed caret no longer blocks the merge at that seam.
	expect(paragraph.querySelectorAll("span")).toHaveLength(2);
	expect(selection.anchorNode).toBe(selected);
	expect(selection.toString()).toBe("word");
	expect(document.activeElement).toBe(link);
	await act(async () => {
		selection.collapse(selected!, 1);
		document.dispatchEvent(new Event("selectionchange"));
	});
	expect(paragraph.querySelectorAll("span")).toHaveLength(1);
	expect(effects).toHaveLength(204);
});

it("does not retain fade hosts for a range elsewhere or a caret in the fade", async () => {
	render(<Probe />);
	await settleStream();
	const source = Stream.instances[0];
	await frame(source, 1, [history, row("answer", "Start here")]);
	const line = anchor("answer")!.querySelector("p > span")!;
	const elsewhere = anchor("history")!.querySelector("p > span")!.firstChild!;
	const selection = document.getSelection()!;
	selection.setBaseAndExtent(elsewhere, 1, elsewhere, 4);
	await frame(source, 2, [history, row("answer", "Start here first")]);
	await finishEffects();
	expect(line.childNodes).toHaveLength(1);
	expect(selection.anchorNode).toBe(elsewhere);
	expect(selection.toString()).toBe("rev");
	await frame(source, 3, [history, row("answer", "Start here first second")]);
	selection.collapse(effects[1].target.firstChild!, 1);
	await finishEffects();
	expect(line.childNodes).toHaveLength(1);
	expect(line.textContent).toBe("Start here first second");
	expect(effects).toHaveLength(2);
});

const longSuffix = `${"streamed ".repeat(26)}ok`;

it("renders a whole 236-character first burst without advancing the clock", () => {
	const timers = vi.getTimerCount();
	const { container } = render(<Markdown text={longSuffix} live />);
	expect(container.textContent).toBe(longSuffix);
	expect(vi.getTimerCount()).toBe(timers);
});

it("renders a final-only 236-character append, including its last word, in the same commit", () => {
	const prefix = "Opening ";
	const view = render(<Markdown text={prefix} live />);
	const timers = vi.getTimerCount();
	view.rerender(<Markdown text={prefix + longSuffix} />);
	expect(view.container.textContent).toBe(prefix + longSuffix);
	expect(vi.getTimerCount()).toBe(timers);
});

it.each([[".", "."], ["🙂", "🙂"], ["**ready**", "ready"], ["**open", "**open"]])(
	"renders the complete live suffix %s immediately",
	(suffix, shown) => {
		const view = render(<Markdown text="Ready " live />);
		view.rerender(<Markdown text={`Ready ${suffix}`} live />);
		expect(view.container.textContent).toBe(`Ready ${shown}`);
		if (suffix === "**ready**") expect(view.container.querySelector("strong")?.textContent).toBe("ready");
	},
);

it("keeps the selected text node when a combining mark arrives inside the live fade", () => {
	const view = render(<Markdown text="Spelling: " live />);
	view.rerender(<Markdown text="Spelling: カ" live />);
	const text = effects[0].target.firstChild!;
	const selection = document.getSelection()!;
	selection.setBaseAndExtent(text, 0, text, 1);
	view.rerender(<Markdown text={"Spelling: カ\u3099"} live />);
	expect(view.container.textContent).toBe("Spelling: カ\u3099");
	expect(effects).toHaveLength(1);
	expect(effects[0].target.firstChild).toBe(text);
	expect([selection.anchorNode, selection.anchorOffset, selection.focusNode, selection.focusOffset]).toEqual([text, 0, text, 1]);
});

it("matches a cold final table, including the literal malformed tail, without waiting for a frame", () => {
	const opening = "Settled opening.";
	const header = `${opening}\n\n| Name | Value |\n`;
	const table = `${header}| --- | --- |\n| Apples | 3 |`;
	const final = `${table}\n| Broken`;
	const view = render(<Markdown text={opening} live />);
	view.rerender(<Markdown text={header} live />);
	view.rerender(<Markdown text={table} live />);
	view.rerender(<Markdown text={final} live />);
	view.rerender(<Markdown text={final} />);
	const cold = render(<Markdown text={final} />);
	expect(view.container.textContent).toBe("Settled opening.NameValueApples3| Broken");
	expect(view.container.textContent).toBe(cold.container.textContent);
	expect(view.container.querySelector("table")?.textContent).toBe("NameValueApples3");
});

it.each([["equal", "", false], ["prefix", " final-word", true]] as const)(
	"lets an existing suffix finish on a rapid %s final without starting another fade",
	async (_kind, more, stillStreaming) => {
		const epoch = {};
		const answer = (text: string, final = false, streaming = true) =>
			<Transcript pid={SID} entries={[history, row("answer", text, { final })]} streaming={streaming} revealEpoch={epoch} />;
		const view = render(answer("Start here"));
		const live = "Start here fading suffix";
		view.rerender(answer(live));
		await act(async () => { await vi.advanceTimersByTimeAsync(8); });
		const effect = effects[0];
		expect(effect.active).toBe(true);
		const text = effect.target.firstChild!;
		const selection = document.getSelection()!;
		selection.setBaseAndExtent(text, 1, text, 7);
		const timers = vi.getTimerCount();

		view.rerender(answer(live + more, true, stillStreaming));
		// The row may finish while the turn continues, then be repeated in an
		// idle snapshot; neither phase restarts or interrupts this same effect.
		expect(effect.active).toBe(true);
		view.rerender(answer(live + more, true, false));
		expect(anchor("answer")?.textContent).toBe(live + more);
		expect(effects).toEqual([effect]);
		expect(effect.active).toBe(true);
		expect(effect.cancel).not.toHaveBeenCalled();
		expect(vi.getTimerCount()).toBe(timers);
		expect(selection.anchorNode).toBe(text);
		expect(selection.toString()).toBe("fading");
		await finishEffects();
		expect(anchor("answer")?.getAnimations({ subtree: true })).toHaveLength(0);
		expect(effect.cancel).not.toHaveBeenCalled();
		expect(selection.toString()).toBe("fading");
		await act(async () => {
			selection.removeAllRanges();
			document.dispatchEvent(new Event("selectionchange"));
		});
		expect(anchor("answer")?.querySelector("p > span")?.childNodes).toHaveLength(1);
	},
);

it.each(["epoch", "hidden", "reduced motion", "rewrite", "unmount", "stopped without final"] as const)(
	"cancels on %s rather than treating it as a continuous final",
	async (event) => {
		const epoch = {};
		const answer = (text: string, final = false, streaming = true, revealEpoch = epoch) =>
			<Transcript pid={SID} entries={[history, row("answer", text, { final })]} streaming={streaming} revealEpoch={revealEpoch} />;
		const view = render(answer("Start here"));
		const live = "Start here fading suffix";
		view.rerender(answer(live));
		const effect = effects[0];
		expect(effect.active).toBe(true);
		if (event !== "rewrite" && event !== "stopped without final") {
			view.rerender(answer(live, true, false));
			expect(effect.active).toBe(true);
		}
		try {
			await act(async () => {
				switch (event) {
					case "epoch": view.rerender(answer(live, true, false, {})); break;
					case "hidden":
						vi.spyOn(document, "hidden", "get").mockReturnValue(true);
						document.dispatchEvent(new Event("visibilitychange"));
						break;
					case "reduced motion":
						noPreference.matches = false;
						noPreference.dispatchEvent(new Event("change"));
						break;
					case "rewrite": view.rerender(answer("Different final", true, false)); break;
					case "unmount": view.unmount(); break;
					case "stopped without final": view.rerender(answer(live, false, false)); break;
				}
			});
			expect(effect.cancel).toHaveBeenCalledOnce();
			if (event !== "unmount") expect(anchor("answer")?.textContent).toBe(event === "rewrite" ? "Different final" : live);
		} finally {
			// Selection and matchMedia are document-level, not React-local.
			noPreference.matches = true;
		}
	},
);

it.each(["assistant", "tool"] as const)("follows snapshot growth once with a %s tail, only while pinned", async (tailKind) => {
	sessionStorage.removeItem(`lo-mobile-scroll:${SID}:root`);
	const view = render(<Probe />);
	await settleStream();
	const source = Stream.instances[0];
	// ProjectionFold emits this shape when ToolCallCompose lands before the
	// open assistant's next text delta. The tool remains last and byte-identical.
	const tool = row("tc-fixture-call", "", {
		kind: "tool", tool_call_id: "fixture-call", tool_name: "read_file",
		tool_state: "composing", summary: "dictating read_file", final: true,
	});
	const trailing = tailKind === "tool" ? [tool] : [];
	const snapshot = (text: string) => [history, row("answer", text), ...trailing];
	const seed = "Start here";
	await frame(source, 1, snapshot(seed));
	const scroller = document.querySelector<HTMLElement>(".lo-scroll")!;
	const viewport = 300;
	const answerTop = 1800;
	const toolHeight = trailing.length ? 40 : 0;
	const answerHeight = () => 260 + Math.floor((anchor("answer")?.textContent?.length ?? 0) / 45) * 20;
	const height = () => answerTop + answerHeight() + toolHeight;
	let top = height() - viewport;
	const writes: number[] = [];
	// Model wrapping and scroll clamping; happy-dom has no layout. The
	// assistant starts nearest the pinned viewport's top, so the generic
	// anchor sees no movement when that row grows downward and pushes the tool.
	Object.defineProperties(scroller, {
		scrollHeight: { get: height }, clientHeight: { value: viewport },
		scrollTop: { get: () => top, set: (value: number) => { top = Math.min(value, height() - viewport); writes.push(top); } },
	});
	vi.spyOn(anchor("history")!, "getBoundingClientRect").mockImplementation(() => new DOMRect(0, -top, 390, answerTop));
	vi.spyOn(anchor("answer")!, "getBoundingClientRect").mockImplementation(() => new DOMRect(0, answerTop - top, 390, answerHeight()));
	if (trailing.length) {
		// Ordinary composing tools condense immediately into a tool-group bar.
		expect(document.querySelector("[data-condensed-turn]")).not.toBeNull();
		const toolAnchor = anchor(tool.id);
		if (toolAnchor) {
			vi.spyOn(toolAnchor, "getBoundingClientRect").mockImplementation(() => new DOMRect(0, height() - toolHeight - top, 390, toolHeight));
		}
	}
	await frame(source, 2, snapshot(seed)); // measure before growth; same content must not write
	expect(writes).toEqual([]);
	const live = `${seed} ${longSuffix}`;
	await frame(source, 3, snapshot(live));
	expect(anchor("answer")?.textContent).toBe(live);
	expect(top).toBe(height() - viewport);
	expect(writes).toEqual([top]);
	writes.length = 0;
	await finishEffects();
	expect(writes).toEqual([]);
	top = 140;
	act(() => { scroller.dispatchEvent(new Event("scroll")); });
	const chip = () => view.queryByRole("button", { name: "Jump to latest" });
	expect(chip()).toBeNull();
	const next = `${live} ${longSuffix}`;
	await frame(source, 4, snapshot(next));
	expect(anchor("answer")?.textContent).toBe(next);
	expect(top).toBe(140);
	expect(writes).toEqual([]);
	expect(chip()).not.toBeNull();
});

it("seeds a reported outage's recovery frame without fading and reveals its first fresh append", async () => {
	render(<Probe />);
	await settleStream();
	await frame(Stream.instances[0], 100, [history, row("answer", "Original seed")]);
	const outage = new Response(null, { status: 503, headers: { "Retry-After": "3" } });
	Stream.fetch.mockResolvedValueOnce(outage);
	await act(async () => { Stream.instances[0].fail(); await vi.advanceTimersByTimeAsync(3750); });
	const recovered = Stream.instances[1];
	await frame(recovered, 1, [history, row("answer", "Original seed plus catchup")]);
	await act(async () => { await vi.advanceTimersByTimeAsync(2100); });
	expect(effects).toHaveLength(0);
	await frame(recovered, 2, [history, row("answer", "Original seed plus catchup and live")]);
	expect(effects.map(effect => effect.text.trimStart())).toEqual(["and live"]);
});
