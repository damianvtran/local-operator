// @vitest-environment happy-dom
import { act, cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { sendCommand } from "../api";
import { readInlineUiMessages } from "../inline-ui-parts";
import { clearPendingEchoes } from "../pending-echo";
import { clearCachedProjections } from "../store";
import { SessionScreen } from "../screens/session-view";
import { FetchStreamFixture as Stream, settleStream } from "../sse-test-fixture";
import type { SessionProjection, TranscriptEntry } from "../types";
import { Transcript } from "./transcript";

const entry = (text: string, extra: Partial<TranscriptEntry> = {}): TranscriptEntry => ({
	id: "answer", kind: "assistant", text, tool_call_id: "", tool_name: "", tool_state: "done",
	summary: "", intent: "", diff_added: 0, diff_removed: 0, elapsed_s: 0, error: "",
	details: {}, final: true, text_complete: true, ...extra,
});
const transcript = (text: string, extra?: Partial<TranscriptEntry>, wire?: unknown) => {
	const rows = [entry(text, extra)];
	return <Transcript pid="s" entries={rows} inlineUi={readInlineUiMessages(wire, rows)} />;
};
const fence = (payload: unknown) => `\`\`\`lop-ui\n${JSON.stringify(payload)}\n\`\`\``;
const bar = { type: "bar", title: "Net change", unit: "USD", data: [["Q1", -3], ["Q2", 9]] };
const actions = { type: "actions", title: "Next", items: [
	{ label: "Example", prompt: "/usage" }, { label: "Projects", target: "projects" },
] };
const preferences = { type: "preferences", title: "Brief", fields: [
	{ id: "size", kind: "single", label: "Length", options: ["Short", "Long"], default: "Short" },
	{ id: "topics", kind: "multi", label: "Topics", options: ["Design", "Research"], default: ["Design"] },
	{ id: "notes", kind: "text", label: "Notes", default: "A sample" },
] };
const overlayText = "**📈 Before**\n\n*After*";
const overlay = (widgets: unknown = [{ offset: overlayText.indexOf("*After*"), payload: bar }]) => ({
	version: 1, messages: { answer: { version: 1, text: overlayText, widgets } },
});

afterEach(cleanup);

describe("mobile transcript inline UI", () => {
	it("mounts signed bars between surrounding Markdown in the completed assistant row", () => {
		const { container } = render(transcript("Legacy prose", undefined, overlay()));
		// The exact grid now sits behind the collapsed "Chart data" disclosure.
		const table = screen.getByRole("table", { name: "Net change", hidden: true });
		const before = screen.getByText("📈 Before");
		const after = screen.getByText("After");
		expect(before.tagName).toBe("STRONG");
		expect(after.tagName).toBe("EM");
		expect(before.compareDocumentPosition(table) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
		expect(table.compareDocumentPosition(after) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
		expect(within(table).getByRole("rowheader", { name: "Q1", hidden: true })).toBeTruthy();
		expect(within(table).getByRole("cell", { name: "-3", hidden: true })).toBeTruthy();
		expect(within(table).getByRole("cell", { name: "9", hidden: true })).toBeTruthy();
		// Signed bars share one zero-including nice axis: -5, 0, 5, 10 at the
		// 180px narrow plot (spec §2), "USD" once above the ticks, never on them.
		const plot = container.querySelector('[data-inline-plot="bar"]')!;
		expect([...plot.querySelectorAll("text")].map((node) => node.textContent).slice(0, 4)).toEqual(["-5", "0", "5", "10"]);
		expect(plot.querySelectorAll("path")).toHaveLength(2);
		expect(plot.textContent).not.toContain("USD");
		expect(screen.getByRole("group", { name: "Net change" }).textContent).toContain("USD");
	});

	it.each([
		["line", { data: [["Q1", 19]] }, "19"],
		["pie", { data: [["Q1", 19]] }, "19"],
		["histogram", { data: [["0–5", 19]] }, "19"],
		["scatter", { xLabel: "Time", yLabel: "Count", data: [[1, 19]] }, "19"],
		["heatmap", { columns: ["Mon", "Tue"], rowLabels: ["Night"], rows: [[19, null]] }, "19"],
		["dual", { mode: "dual", unit: "USD", rightUnit: "kg", labels: ["Q1"], series: [
			{ axis: "left", label: "Cost", values: [1] }, { axis: "right", label: "Mass", values: [19] },
		] }, "19"],
		["grouped", { mode: "grouped", labels: ["Q1", "Q2"], series: [{ label: "A", values: [-19, 3] }] }, "-19"],
		["stacked", { mode: "stacked", labels: ["Q1"], series: [{ label: "A", values: [19] }, { label: "B", values: [-3] }] }, "19"],
		["percent", { mode: "percent", labels: ["Q1"], series: [{ label: "A", values: [19] }, { label: "B", values: [3] }] }, "19"],
		["table", { columns: ["A"], rows: [["<img src=x onerror=alert(1)>"]] }, "<img src=x onerror=alert(1)>"],
		["spreadsheet", { columns: ["A", "B"], rows: [["=2+2", null]] }, "=2+2"],
	] as const)("renders %s with a literal, named value grid", (type, fields, expected) => {
		const payload = { ...fields, type: "mode" in fields ? "series" : type, title: "Preview" };
		const { container } = render(transcript("Legacy prose", undefined, overlay([{ offset: 0, payload }])));
		const table = screen.getByRole("table", { name: "Preview", hidden: true });
		expect(within(table).getByRole("cell", { name: expected, hidden: true })).toBeTruthy();
		expect(container.querySelector("img")).toBeNull();
		if (type === "dual") {
			expect(within(table).getByRole("columnheader", { name: "Mass (kg)", hidden: true })).toBeTruthy();
		}
		if (type !== "table" && type !== "spreadsheet") {
			const graphic = container.querySelector(`[data-inline-plot="${type}"]`);
			expect(graphic?.childElementCount).toBeGreaterThan(0);
			expect(graphic?.outerHTML).not.toMatch(/NaN|Infinity/);
		}
		if (type === "heatmap") {
			expect(within(table).getByRole("rowheader", { name: "Night", hidden: true })).toBeTruthy();
			// Two cells: one filled, one hatched "no data" (never drawn as zero).
			const cells = container.querySelectorAll('[data-inline-plot="heatmap"] rect');
			expect(cells).toHaveLength(2);
			expect(cells[1].getAttribute("fill")).toMatch(/^url\(#lo-hatch-/);
			expect(within(table).getByRole("row", { name: /Night/, hidden: true }).lastElementChild?.textContent).toBe("");
		}
	});

	it("keeps an exact unsafe count as decimal text and rejects an unsafe wire coordinate", () => {
		const count = JSON.parse('{"type":"table","title":"Exact","columns":["Count"],"rows":[["9007199254740993"]]}');
		const unsafe = JSON.parse('{"type":"bar","title":"Unsafe","data":[["A",9007199254740993]]}');
		const { rerender } = render(transcript("Legacy prose", undefined, overlay([{ offset: 0, payload: count }])));
		expect(screen.getByRole("cell", { name: "9007199254740993" })).toBeTruthy();
		rerender(transcript("Legacy prose", undefined, overlay([{ offset: 0, payload: unsafe }])));
		expect(screen.queryByRole("table")).toBeNull();
		expect(screen.getByText("Legacy prose")).toBeTruthy();
	});

	it("does not extract widgets from standalone or nested legacy literal fences", () => {
		const { container, rerender } = render(transcript(fence(bar)));
		expect(screen.queryByRole("table")).toBeNull();
		expect(container.textContent).toContain("Net change");
		rerender(transcript(`\`\`\`\`text\n${fence(bar)}\n\`\`\`\``));
		expect(screen.queryByRole("table")).toBeNull();
		expect(container.textContent).toContain("Net change");
	});

	it.each(["user", "steer", "parent_message"] as const)("does not interpret %s-authored fences", (kind) => {
		const { container } = render(transcript(fence(bar), { kind }));
		expect(screen.queryByRole("table")).toBeNull();
		expect(container.textContent).toContain("Net change");
	});

	it.each([
		[{ offset: -1, payload: bar }],
		[{ offset: overlayText.length + 1, payload: bar }],
		[{ offset: 2.5, payload: bar }],
		[{ offset: 3, payload: bar }], // Splits the emoji's UTF-16 surrogate pair.
		[{ offset: 8, payload: bar }, { offset: 4, payload: bar }],
		[{ offset: 0, payload: { ...bar, data: [["Q1", "not a number"]] } }],
	])("rejects invalid placed widgets: %j", (...placements) => {
		expect(readInlineUiMessages(overlay(placements), [entry("Fallback")])).toBeUndefined();
	});

	it.each([
		{ ...actions, url: "https://example.org" },
		{ ...actions, items: [{ label: "Both", prompt: "Yes", target: "projects" }] },
		{ ...actions, items: [{ label: "Unknown", target: "settings:unknown" }] },
		{ ...actions, items: [{ label: "Long", prompt: "🌐".repeat(129) }] },
		{ ...actions, items: Array(9).fill(actions.items[0]) },
		{ ...preferences, fields: [{ ...preferences.fields[0], options: ["Short", " Short "] }] },
		{ ...preferences, fields: [{ ...preferences.fields[0], default: "Unknown" }] },
		{ ...preferences, fields: [{ ...preferences.fields[1], default: ["Design", "Design"] }] },
		{ ...preferences, fields: [{ ...preferences.fields[2], options: ["A", "B"] }] },
		{ ...preferences, fields: [{ ...preferences.fields[2], id: " constructor " }] },
		{ ...preferences, fields: [...preferences.fields, { ...preferences.fields[2], id: " notes " }] },
		{ ...preferences, submitLabel: "X".repeat(65) },
	])("falls back to prose on malformed v1 reply %j", payload => {
		expect(readInlineUiMessages(overlay([{ offset: 0, payload }]), [entry("Fallback")])).toBeUndefined();
	});

	it.each([
		{ ...actions, title: "Next\u2066" },
		{ ...actions, description: "\x00hidden" },
		{ ...actions, items: [{ label: "Example", prompt: "123\u202e456\u202c" }] },
		{ ...actions, items: [{ label: "Example\ud800", prompt: "Show me" }] },
		{ ...actions, items: [actions.items[0], { ...actions.items[1], description: "a\x9fb" }] },
		{ ...preferences, submitLabel: "Send\u2069" },
		{ ...preferences, fields: [{ ...preferences.fields[0], id: "id\x7f" }] },
		{ ...preferences, fields: [{ ...preferences.fields[0], label: "Size\u202a" }] },
		{ ...preferences, fields: [{ ...preferences.fields[0], options: ["Short", "A\x1bB"] }] },
		{ ...preferences, fields: [{ ...preferences.fields[1], options: ["Design", "A\u2067"], default: ["A\u2067"] }] },
		{ ...preferences, fields: [{ ...preferences.fields[2], placeholder: "A\x0bB" }] },
		{ ...preferences, fields: [{ ...preferences.fields[2], default: "A\udfffB" }] },
	])("withholds the whole reply for unsafe generated text %#", payload => {
		expect(readInlineUiMessages(overlay([{ offset: 0, payload }]), [entry("Fallback")])).toBeUndefined();
	});

	it("keeps ordinary RTL, emoji, joins and whitespace; skipped replies still constrain placement order", () => {
		const safe = { ...actions, items: [{ label: "اگلا 👩‍💻", prompt: "سلام\tدنیا\r\n📈" }] };
		const unsafe = { offset: 8, payload: { ...actions, title: "Next\u202e" } };
		const decode = (offset: number) => readInlineUiMessages(overlay([unsafe, { offset, payload: safe }]), [entry("Legacy")]);
		expect(decode(4)).toBeUndefined();
		expect(decode(overlayText.length)?.get("answer")).toEqual([
			{ kind: "markdown", text: overlayText }, { kind: "ui", value: safe },
		]);
	});

	it("keeps zero, duplicate and end offsets without losing intervening prose", () => {
		const decoded = readInlineUiMessages(overlay([
			{ offset: 0, payload: bar },
			{ offset: 0, payload: bar },
			{ offset: overlayText.length, payload: bar },
		]), [entry("Legacy")]);
		expect(decoded?.get("answer")).toEqual([
			{ kind: "ui", value: bar }, { kind: "ui", value: bar },
			{ kind: "markdown", text: overlayText }, { kind: "ui", value: bar },
		]);
	});

	it("ignores unknown versions and rows outside the live assistant transcript", () => {
		const live = [entry("Legacy")];
		const wire = overlay();
		expect(readInlineUiMessages({ ...wire, version: 2 }, live)).toBeUndefined();
		expect(readInlineUiMessages({ ...wire, messages: { answer: { ...wire.messages.answer, version: 2 } } }, live)).toBeUndefined();
		expect(readInlineUiMessages(wire, [entry("A user", { kind: "user" })])).toBeUndefined();
		expect(readInlineUiMessages(wire, [entry("Other assistant", { id: "other" })])).toBeUndefined();
	});

});

describe("live session inline UI negotiation", () => {
	const sessionId = "inline-stream";
	const path = `/api/sessions/${sessionId}/events`;
	const legacyBar = { ...bar, title: "Legacy preview" };
	const fetchJson = vi.fn<(url: string, init?: RequestInit) => Promise<Response>>();
	const projection: SessionProjection = {
		session_id: sessionId, pid: 42, kind: "tui", conversation_name: "Inline UI session",
		cwd: "", model_label: "", model_selector: "", effort: "", effort_ladder: [],
		streaming: false, activity: "", activity_started_s: null, stop_reason: "", queued_count: 0,
		ended: false, degraded: false, transcript: [entry(`Legacy prose\n\n${fence(legacyBar)}`)],
		todos: [], subagents: [], pending: null, pending_count: 0, usage: {}, version: 1,
	};
	beforeEach(() => {
		vi.useFakeTimers();
		Stream.install();
		fetchJson.mockReset().mockImplementation(async () => Response.json({}));
		vi.stubGlobal("fetch", (url: string, init?: RequestInit) =>
			new Headers(init?.headers).get("Accept") === "text/event-stream"
				? Stream.fetch(url, init) : fetchJson(url, init),
		);
	});
	afterEach(async () => {
		cleanup();
		// This fixture acknowledges sends, but does not echo a matching user
		// row. A retained optimistic echo makes the next mount look live and
		// intentionally suppresses the first historical page until it settles.
		clearPendingEchoes();
		clearCachedProjections(true);
		localStorage.clear();
		await vi.runOnlyPendingTimersAsync();
		vi.useRealTimers();
		vi.restoreAllMocks();
		vi.unstubAllGlobals();
	});

	async function openSession(expectedPath: string) {
		render(<SessionScreen sessionId={sessionId} />);
		await act(settleStream);
		const stream = Stream.instances.find(({ url }) => url.startsWith(path));
		expect(stream?.url).toBe(expectedPath);
		return (frame: unknown) => act(async () => {
			stream!.emit("projection", frame);
			await settleStream();
		});
	}

	const button = (name: string | RegExp) => screen.getByRole("button", { name });
	const composer = () => screen.getByRole("textbox") as HTMLTextAreaElement;
	const commands = () => fetchJson.mock.calls.filter(([url]) => url.endsWith("/command"))
		.map(([, options]) => JSON.parse(String(options?.body)));
	const replies = { ...projection, inline_ui: overlay([{ offset: 0, payload: actions }, { offset: 0, payload: preferences }]) };
	const openReplies = async () => {
		const emit = await openSession(`${path}?steer_journal_order=1&inline_ui=1&inline_ui_image_grid=1&tail=20&details=lazy&have=`);
		await emit(replies);
		return emit;
	};

	async function attachImage() {
		// Give the ordinary draft an actual attachment. A missing images field
		// in the prompt alone would not prove that we kept the draft's image.
		vi.spyOn(URL, "createObjectURL").mockReturnValue("blob:attachment");
		vi.stubGlobal("createImageBitmap", vi.fn(async () => ({ width: 10, height: 10 })));
		vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue({ drawImage: vi.fn() } as unknown as CanvasRenderingContext2D);
		vi.spyOn(HTMLCanvasElement.prototype, "toBlob").mockImplementation(callback => callback(new Blob(["png"], { type: "image/png" })));
		await act(async () => {
			fireEvent.change(document.querySelector('input[type="file"]')!, { target: { files: [new File(["png"], "kept.png", { type: "image/png" })] } });
			await settleStream();
		});
		expect(button("remove attachment")).toBeTruthy();
	}

	it("stages editable prompts, never parses a command or submits on Enter, and preserves the ordinary draft", async () => {
		await openReplies();
		await attachImage();
		fireEvent.change(composer(), { target: { value: "124 draft" } });
		expect(fireEvent.keyDown(composer(), { key: "1" })).toBe(true);
		expect(screen.queryByRole("link", { name: /Projects/ })).toBeNull();
		expect(screen.getByText("Projects").parentElement?.textContent).toContain("Desktop only");
		fireEvent.click(button("Example"));
		expect(composer().value).toBe("/usage");
		expect(screen.queryByRole("button", { name: "remove attachment" })).toBeNull();
		expect(screen.queryByRole("dialog")).toBeNull();
		fireEvent.change(composer(), { target: { value: "/usage $example" } });
		expect(fireEvent.keyDown(composer(), { key: "Enter" })).toBe(true);
		fireEvent.click(button("Close reply"));
		expect(composer().value).toBe("124 draft");
		fireEvent.click(button("Example"));
		expect(composer().value).toBe("/usage $example");
		expect(commands()).toEqual([]);
		await act(async () => { fireEvent.click(button("send")); });
		expect(commands()).toEqual([expect.objectContaining({ op: "prompt", text: "/usage $example", inline_ui: true })]);
		expect(commands()[0]).not.toHaveProperty("expand_skills");
		expect(commands()[0]).not.toHaveProperty("images");
		expect(composer().value).toBe("124 draft");
		expect(button("remove attachment")).toBeTruthy();
		expect(button(/Reply cards · 1/)).toBeTruthy();
	});

	it("withholds misleading actions and preferences without dropping sibling prose or charts", async () => {
		const emit = await openReplies();
		await emit({ ...replies, inline_ui: overlay([
			{ offset: 0, payload: { ...actions, items: [{ label: "Example", prompt: "123\u202e456\u202c" }] } },
			{ offset: overlayText.indexOf("*After*"), payload: bar },
			{ offset: overlayText.length, payload: { ...preferences, fields: [{ ...preferences.fields[2], default: "x\ud800" }] } },
		]) });
		expect(screen.getByText("📈 Before")).toBeTruthy();
		expect(screen.getByText("After")).toBeTruthy();
		expect(screen.getByRole("table", { name: "Net change", hidden: true })).toBeTruthy();
		expect(screen.queryByRole("button", { name: /Example|Review reply|Reply cards/ })).toBeNull();
		expect(commands()).toEqual([]);
	});

	it("roves only within a focused radio group and reviews Other as a literal label", async () => {
		const emit = await openReplies();
		const card = { ...preferences, fields: [
			{ ...preferences.fields[0], options: ["Short", "Long", "Other"] }, preferences.fields[1],
		] };
		await emit({ ...replies, inline_ui: overlay([{ offset: 0, payload: card }]) });
		const radios = screen.getAllByRole("radio");
		const [short, long, other] = radios;
		const check = (option: HTMLElement) => {
			expect(document.activeElement).toBe(option);
			expect(radios.filter(radio => radio.tabIndex === 0)).toEqual([option]);
			expect(screen.getByRole("radio", { checked: true })).toBe(option);
		};
		short.focus();
		check(short);
		expect(fireEvent.keyDown(short, { key: "2" })).toBe(true);
		expect(fireEvent.keyDown(short, { key: "ArrowDown", ctrlKey: true })).toBe(true);
		check(short);
		expect(fireEvent.keyDown(short, { key: "ArrowRight" })).toBe(false);
		check(long);
		fireEvent.keyDown(long, { key: "ArrowUp" });
		check(short);
		fireEvent.keyDown(short, { key: "ArrowLeft" });
		check(other);
		fireEvent.keyDown(other, { key: "ArrowDown" });
		check(short);
		fireEvent.click(other);
		fireEvent.click(other);
		expect(screen.queryByRole("radio", { checked: true })).toBeNull();
		expect(radios.filter(radio => radio.tabIndex === 0)).toEqual([other]);
		fireEvent.click(other);
		const checkbox = screen.getByRole("checkbox", { name: "Design" });
		checkbox.focus();
		expect(fireEvent.keyDown(checkbox, { key: "ArrowRight" })).toBe(true);
		expect(document.activeElement).toBe(checkbox);
		fireEvent.click(button("Review reply"));
		expect(composer().value).toBe("Brief:\n- Length: Other\n- Topics: Design");
		expect(commands()).toEqual([]);
	});

	it("seeds visible defaults once, keeps edits across disclosure and picker, and sends only reviewed answers", async () => {
		const emit = await openReplies();
		const selected = (role: "radio" | "checkbox", name: string) => screen.getByRole(role, { name, checked: true });
		fireEvent.click(button("Review reply"));
		expect(composer().readOnly).toBe(true);
		expect(composer().value).toBe("Brief:\n- Length: Short\n- Topics: Design\n- Notes: A sample");
		fireEvent.click(button("Close reply"));
		fireEvent.click(selected("radio", "Short"));
		fireEvent.click(selected("checkbox", "Design"));
		fireEvent.click(button(/Notes.*A sample/));
		expect(document.activeElement).toBe(composer());
		fireEvent.change(composer(), { target: { value: "" } });
		fireEvent.keyDown(composer(), { key: "Escape" });
		expect(document.activeElement).toBe(composer()); // An intentional handoff.
		fireEvent.click(button("Brief"));
		await emit({ ...replies, version: 2 });
		fireEvent.click(button(/Reply cards · 2/));
		const sheet = within(screen.getByRole("dialog"));
		expect((sheet.getByRole("button", { name: "Review reply" }) as HTMLButtonElement).disabled).toBe(true);
		fireEvent.click(sheet.getByRole("radio", { name: "Long", checked: false }));
		fireEvent.click(sheet.getByRole("checkbox", { name: "Research", checked: false }));
		fireEvent.click(sheet.getByRole("checkbox", { name: "Design", checked: false }));
		fireEvent.click(sheet.getByRole("button", { name: /Notes.*optional/ }));
		expect(composer().value).toBe("");
		fireEvent.change(composer(), { target: { value: "  More detail  " } });
		expect((button("send") as HTMLButtonElement).disabled).toBe(true);
		fireEvent.click(button("Review reply"));
		const expected = "Brief:\n- Length: Long\n- Topics: Research, Design\n- Notes: More detail";
		expect(composer().value).toBe(expected);
		expect(commands()).toEqual([]);
		await act(async () => { fireEvent.click(button("send")); });
		expect(commands()).toEqual([expect.objectContaining({ op: "prompt", text: expected })]);
	});

	it.each(["approval", "ask", "queued ask", "withdrawal", "replacement", "disconnect"])("releases a focused reply on %s before more typing and Return", async reason => {
		const emit = await openReplies();
		await attachImage();
		const draft = composer();
		fireEvent.change(draft, { target: { value: "ordinary draft 42" } });
		fireEvent.click(button(reason === "approval" || reason === "disconnect" ? "Example" : /Notes.*A sample/));
		const editor = composer();
		editor.focus();
		fireEvent.change(editor, { target: { value: "editing this" } });
		expect(document.activeElement).toBe(editor);
		if (reason === "disconnect") {
			await act(async () => {
				Stream.instances.find(({ url }) => url.startsWith(path))!.fail();
				// A failed leg isn't yet a disconnect. Leave the retry without
				// a snapshot through the store's 2.5 s outage grace, then paint.
				await vi.advanceTimersByTimeAsync(2500);
				await settleStream();
			});
			expect((button("Example") as HTMLButtonElement).disabled).toBe(true);
		} else if (reason === "withdrawal") {
			await emit(projection);
		} else if (reason === "replacement") {
			await emit({ ...replies, version: 2 });
			expect(document.activeElement).toBe(editor); // Same key survives a repaint.
			expect(editor.value).toBe("editing this");
			await emit({ ...replies, version: 3, inline_ui: overlay([
				{ offset: 0, payload: actions }, { offset: 0, payload: { ...preferences, title: "Another brief" } },
			]) });
		} else if (reason === "queued ask") {
			await emit({ ...replies, asks: [{
				ask_id: "ask-1", created_at: 1, expires_at: Date.now() / 1000 + 900, timeout_s: 900,
				urgent: false, status: "open", delivered: false,
				questions: [{ id: "q1", question: "Which?", options: [], multi: false, secret: false, persist: false }],
			}] });
		} else {
			await emit({ ...replies, pending_count: 1, pending: { request_id: "test", kind: reason, title: "Review",
				detail: "Demo", options: [], secret: false, question_index: 0, question_total: 1 } });
		}
		// Send keystrokes where the browser would, never re-focus the draft.
		// happy-dom dispatches keydown without inserting printable text itself.
		const owner = document.activeElement!;
		if (fireEvent.keyDown(owner, { key: "7" }) && (owner instanceof HTMLTextAreaElement || owner instanceof HTMLInputElement)) {
			fireEvent.change(owner, { target: { value: `${owner.value}7` } });
		}
		await act(async () => { fireEvent.keyDown(document.activeElement!, { key: "Enter" }); });
		expect(commands()).toEqual([]);
		expect(owner).toBe(document.body);
		expect((screen.getByRole("textbox", { name: "Message" }) as HTMLTextAreaElement).value).toBe("ordinary draft 42");
		expect(button("remove attachment")).toBeTruthy();
		if (reason === "queued ask") {
			expect(screen.queryByRole("dialog")).toBeNull();
			await act(async () => { fireEvent.click(button("1 question waiting")); });
			/* The title is the bare noun until this opening's read lands; this fixture's aggregate
			   is empty, so it then says the queue is caught up. */
			expect(screen.getByRole("dialog", { name: "All caught up" })).toBeTruthy();
			expect(commands()).toEqual([]);
		}
	});

	it("preempts staging for approvals, preserves prior selections, and retracts withdrawn sources", async () => {
		const emit = await openReplies();
		fireEvent.change(composer(), { target: { value: "ordinary" } });
		fireEvent.click(screen.getByRole("radio", { name: "Long" }));
		fireEvent.click(button("Example"));
		await emit({ ...replies, pending_count: 1, pending: { request_id: "test", kind: "approval", title: "Review", detail: "Demo", options: [], secret: false, question_index: 0, question_total: 1 } });
		expect(composer().value).toBe("ordinary");
		expect((button("Example") as HTMLButtonElement).disabled).toBe(true);
		expect(screen.queryByRole("button", { name: /Reply cards/ })).toBeNull();
		await emit(replies);
		expect(screen.getByRole("radio", { name: "Long", checked: true })).toBeTruthy();
		fireEvent.click(button("Example"));
		await emit(projection);
		expect(composer().value).toBe("ordinary");
		expect(screen.queryByRole("button", { name: /Reply cards/ })).toBeNull();
		expect(commands()).toEqual([]);
	});

	it("accepts and preserves highlight fields on the closed widget shapes", () => {
		const rows = [entry("Fallback")];
		const decode = (payload: unknown) => readInlineUiMessages(overlay([{ offset: 0, payload }]), rows);
		const decoded = (payload: unknown) => {
			const parts = decode(payload)?.get("answer");
			const part = parts?.find((item) => item.kind === "ui");
			return part?.kind === "ui" ? part.value as Record<string, unknown> : undefined;
		};
		expect(decoded({ ...bar, highlight: ["Q2"] })?.highlight).toEqual(["Q2"]);
		expect(decoded({ type: "scatter", title: "Cloud", xLabel: "X", yLabel: "Y", data: [[1, 2]], highlight: [[1, 2]] })?.highlight).toEqual([[1, 2]]);
		expect(decoded({ type: "heatmap", title: "Heat", columns: ["Mon"], rowLabels: ["Night"], rows: [[1]], highlight: ["Night"] })?.highlight).toEqual(["Night"]);
		const series = decoded({ type: "series", title: "Mix", mode: "grouped", labels: ["Mon", "Tue"],
			series: [{ label: "Build", values: [3, 4] }], highlight: ["Tue"], highlightSeries: ["Build"] });
		expect(series?.highlight).toEqual(["Tue"]);
		expect(series?.highlightSeries).toEqual(["Build"]);
	});

	it.each([
		{ ...bar, highlight: [] },
		{ ...bar, highlight: [" "] },
		{ ...bar, highlight: ["X".repeat(257)] },
		{ ...bar, highlight: Array(9).fill("Q1") },
		{ ...bar, highlight: "Q2" },
		{ ...bar, highlight: [1] },
		{ type: "scatter", title: "Cloud", xLabel: "X", yLabel: "Y", data: [[1, 2]], highlight: [[1]] },
		{ type: "scatter", title: "Cloud", xLabel: "X", yLabel: "Y", data: [[1, 2]], highlight: [[1, "two"]] },
		{ type: "scatter", title: "Cloud", xLabel: "X", yLabel: "Y", data: [[1, 2]], highlight: Array.from({ length: 9 }, () => [1, 2]) },
		{ type: "heatmap", title: "Heat", columns: ["Mon"], rowLabels: ["Night"], rows: [[1]], highlight: [""] },
		{ type: "series", title: "Mix", mode: "grouped", labels: ["Mon"], series: [{ label: "A", values: [1] }], highlight: ["X".repeat(257)] },
		{ type: "series", title: "Mix", mode: "grouped", labels: ["Mon"], series: [{ label: "A", values: [1] }], highlightSeries: [] },
		{ type: "series", title: "Mix", mode: "grouped", labels: ["Mon"], series: [{ label: "A", values: [1] }], highlightSeries: Array(5).fill("A") },
		{ type: "series", title: "Mix", mode: "grouped", labels: ["Mon"], series: [{ label: "A", values: [1] }], highlightSeries: ["  "] },
	]) ("rejects a malformed highlight payload %#", (payload) => {
		expect(readInlineUiMessages(overlay([{ offset: 0, payload }]), [entry("Fallback")])).toBeUndefined();
	});

	it("renders decoded highlight emphasis through the placed overlay path", () => {
		const { container } = render(transcript("Legacy prose", undefined, overlay([{ offset: 0, payload: { ...bar, highlight: ["Q2"] } }])));
		const plot = container.querySelector('[data-inline-plot="bar"]')!;
		const marked = [...plot.querySelectorAll("path")].filter((bar) => bar.hasAttribute("data-highlighted"));
		expect(marked).toHaveLength(1);
		expect(marked[0].getAttribute("class")).toContain("fill-ink");
		const label = plot.querySelector('[data-x-label="1"]')!;
		expect(label.getAttribute("class")).toContain("font-semibold");
		const table = screen.getByRole("table", { name: "Net change", hidden: true });
		expect(table.querySelector("caption")?.textContent).toBe("Q2");
		expect(within(table).getByRole("rowheader", { name: "Q2", hidden: true }).closest("tr")!.hasAttribute("data-highlighted")).toBe(true);
	});

	it("renders exact overlay text through SSE and returns to source on a full repaint without it", async () => {
		const emit = await openSession(`${path}?steer_journal_order=1&inline_ui=1&inline_ui_image_grid=1&tail=20&details=lazy&have=`);
		await emit({ ...projection, inline_ui: overlay() });
		const before = screen.getByText("📈 Before");
		const after = screen.getByText("After");
		const table = screen.getByRole("table", { name: "Net change", hidden: true });
		expect(before.tagName).toBe("STRONG");
		expect(after.tagName).toBe("EM");
		expect(before.compareDocumentPosition(table) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
		expect(table.compareDocumentPosition(after) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
		expect(screen.queryByText("Legacy prose")).toBeNull();

		// The relay can change just the overlay without bumping projection.version.
		await emit({ ...projection, inline_ui: overlay([{ offset: -1, payload: bar }]) });
		expect(screen.queryByRole("table", { name: "Net change", hidden: true })).toBeNull();
		expect(screen.queryByRole("table", { name: "Legacy preview", hidden: true })).toBeNull();
		await emit({ ...projection, inline_ui: overlay() });
		expect(screen.getByRole("table", { name: "Net change", hidden: true })).toBeTruthy();
		await emit(projection);
		expect(screen.queryByRole("table", { name: "Net change", hidden: true })).toBeNull();
		expect(screen.getByText("Legacy prose")).toBeTruthy();
		expect(screen.queryByRole("table", { name: "Legacy preview", hidden: true })).toBeNull();
	});

	it("renders computer_setup as a collapsible desktop-only card and rejects extra keys", () => {
		const valid = {
			type: "computer_setup",
			title: "Enable Local Operator Computer",
			description: "Turn on the global shortcut to summon or dismiss it.",
			suggestedShortcut: "Alt+Space",
			ctaLabel: "Enable",
		};
		render(transcript("Legacy prose", undefined, overlay([{ offset: 0, payload: valid }])));
		const toggle = screen.getByRole("button", { name: /Enable Local Operator Computer/ });
		expect(toggle.getAttribute("aria-expanded")).toBe("true");
		expect(screen.getByText("alt+space")).toBeTruthy();
		expect(screen.getByText("alt+space").getAttribute("dir")).toBe("ltr");
		// Title inherits section RTL/LTR direction with explicit bidi isolation (never <bdi dir="auto">).
		const titleEl = screen.getByText("Enable Local Operator Computer");
		expect(titleEl.tagName.toLowerCase()).toBe("span");
		expect(titleEl.className).toContain("[unicode-bidi:isolate]");
		expect(screen.getByText("Desktop only")).toBeTruthy();
		fireEvent.click(toggle);
		expect(toggle.getAttribute("aria-expanded")).toBe("false");
		expect(screen.queryByText("alt+space")).toBeNull();
		cleanup();
		render(transcript("Legacy prose", undefined, overlay([{ offset: 0, payload: { ...valid, extra: true } }])));
		expect(screen.queryByText("Enable Local Operator Computer")).toBeNull();
		expect(screen.getByText("Legacy prose")).toBeTruthy();
		cleanup();
		for (const invalid of [
			{ ...valid, suggestedShortcut: "alt+\u202espace" },
			{ ...valid, ctaLabel: "🌐".repeat(33) },
			{ ...valid, title: "🌐".repeat(129) },
			{ ...valid, description: null },
		]) {
			render(transcript("Legacy prose", undefined, overlay([{ offset: 0, payload: invalid }])));
			expect(screen.queryByText(/Enable/)).toBeNull();
			expect(screen.getByText("Legacy prose")).toBeTruthy();
			cleanup();
		}
	});

	it("negotiates older pages without replacing or reviving the live overlay", async () => {
		const historyPath = `/api/sessions/${sessionId}/history`;
		const historicalAnswer = entry("Legacy history", { id: "older-answer" });
		const historicalOverlay = { version: 1, text: "Historical prose", widgets: [
			{ offset: 0, payload: { ...bar, title: "Historical preview" } },
		] };
		fetchJson.mockImplementation(async (url) => Response.json(url.startsWith(historyPath) ? {
			entries: [historicalAnswer, entry("Duplicate live answer")], has_more: false,
			inline_ui: { version: 1, messages: { "older-answer": historicalOverlay, answer: historicalOverlay } },
		} : {}));
		const emit = await openSession(`${path}?steer_journal_order=1&inline_ui=1&inline_ui_image_grid=1&tail=20&details=lazy&have=`);
		const pinned = { ...projection, transcript_head_pinned: true,
			transcript: [entry("Opener", { kind: "user", id: "opener" }), ...projection.transcript] };
		await emit({ ...pinned, inline_ui: overlay() });
		await act(settleStream);
		const request = fetchJson.mock.calls.find(([url]) => url.startsWith(historyPath))?.[0];
		expect(request).toContain("before=answer");
		expect(request).toContain("inline_ui=1");
		expect(request).toContain("inline_ui_image_grid=1");
		expect(screen.getByRole("table", { name: "Historical preview", hidden: true })).toBeTruthy();
		expect(screen.getByText("Historical prose")).toBeTruthy();
		expect(screen.getByRole("table", { name: "Net change", hidden: true })).toBeTruthy();
		await emit(pinned);
		expect(screen.getByRole("table", { name: "Historical preview", hidden: true })).toBeTruthy();
		expect(screen.queryByRole("table", { name: "Legacy preview", hidden: true })).toBeNull();
		expect(screen.queryByRole("table", { name: "Net change", hidden: true })).toBeNull();
	});

	it("shows server-projected live prose with no widget before a typed overlay arrives", async () => {
		const emit = await openSession(`${path}?steer_journal_order=1&inline_ui=1&inline_ui_image_grid=1&tail=20&details=lazy&have=`);
		await emit({ ...projection, streaming: true, transcript: [entry("Partial answer", { final: false })] });
		expect(screen.getByText("Partial answer")).toBeTruthy();
		expect(screen.queryByRole("table")).toBeNull();
		await emit({ ...projection, inline_ui: overlay() });
		expect(screen.getByRole("table", { name: "Net change", hidden: true })).toBeTruthy();
	});

	it("sends the v1 declaration on prompt and steer but not unrelated commands", async () => {
		await sendCommand(sessionId, { op: "prompt", text: "Chart please", command_id: "test" });
		await sendCommand(sessionId, { op: "steer", text: "Try bars", command_id: "test2" });
		await sendCommand(sessionId, { op: "abort" });
		expect(fetchJson.mock.calls.map(([url, init]) => [url, JSON.parse(String(init?.body))])).toEqual([
			[`/api/sessions/${sessionId}/command`, { op: "prompt", text: "Chart please", command_id: "test", inline_ui: true }],
			[`/api/sessions/${sessionId}/command`, { op: "steer", text: "Try bars", command_id: "test2", inline_ui: true }],
			[`/api/sessions/${sessionId}/command`, { op: "abort" }],
		]);
	});
});
