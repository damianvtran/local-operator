// @vitest-environment happy-dom
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { Transcript } from "./components/transcript";
import type { TodoPhase, TranscriptEntry } from "./types";

afterEach(() => { cleanup(); vi.restoreAllMocks(); });

const row = (id: string, kind: TranscriptEntry["kind"], text = ""): TranscriptEntry => ({
	id, kind, text, final: true, tool_call_id: "", tool_name: "", tool_state: "done",
	summary: "", intent: "", diff_added: 0, diff_removed: 0, elapsed_s: 0, error: "", details: {},
});
const todo = (id: string, args: string | Record<string, unknown>, extra: Partial<TranscriptEntry> = {}): TranscriptEntry => ({
	...row(id, "tool"), tool_call_id: id, tool_name: "todo", summary: `audit ${id}`, details: { args }, ...extra,
});
const user = row("u", "user", "Prepare a release");
const answer = row("a", "assistant", "Ready for review.");
const titles = ["Outline", "Review", "Retire", "Code", "Verify", "Ship", "Notify", "Publish", "Check access"];
const init = todo("init", { op: "init", phases: JSON.stringify([
	{ phase: "Research", items: titles.slice(0, 3) }, { phase: "Delivery", items: titles.slice(3) },
]) });
const progress = [user, init, todo("d", { op: "done", items: '["Outline","Review"]' }),
	todo("r", { op: "drop", items: ["Retire"] }), todo("b", { op: "block", items: ["Check access"], reason: "Awaiting permission" }),
	todo("s", JSON.stringify({ op: "start", items: ["Code", "Verify"] }))];
const renderPlan = (entries: TranscriptEntry[], streaming = false, todos: TodoPhase[] = [], pid = "s") =>
	<Transcript pid={pid} entries={entries} todos={todos} streaming={streaming} hasOlder={false} />;

it("updates one six-row preview, shows parallel work and blockers, then folds independently of the audit", () => {
	const view = render(renderPlan([user, init], true));
	const list = () => view.container.querySelector("[data-inline-todos]");
	expect(list()?.querySelectorAll(".lo-spinner")).toHaveLength(1);
	expect(list()?.querySelector("li")?.textContent).toContain("Pending");
	view.rerender(renderPlan(progress, true));
	expect(view.container.querySelectorAll("[data-inline-todos]")).toHaveLength(1);
	expect(list()?.querySelectorAll("li")).toHaveLength(6);
	expect(list()?.querySelectorAll(".lo-spinner")).toHaveLength(2);
	expect(list()?.textContent).toContain("Awaiting permission");
	expect(list()?.textContent).not.toContain("Outline");
	expect(list()?.textContent).toContain("Retire");
	fireEvent.click(screen.getByRole("button", { name: /Show more/ }));
	expect(list()?.querySelectorAll("li")).toHaveLength(9);
	expect(list()?.textContent).toContain("Research");
	expect(list()?.textContent).toContain("Delivery");
	view.rerender(renderPlan([...progress, answer]));
	expect(list()).toBeNull();
	const count = screen.getByRole("button", { name: /3\/9 to-dos/ });
	const trace = view.container.querySelector("[data-condense-header]")!;
	expect(count.closest("[data-condensed-turn]")).toBe(trace.closest("[data-condensed-turn]"));
	fireEvent.click(count);
	expect(trace.getAttribute("aria-expanded")).toBe("false");
	expect(list()?.querySelectorAll("li")).toHaveLength(9);
	expect(list()?.querySelectorAll(".lo-spinner")).toHaveLength(0);
	expect(list()?.querySelectorAll('[data-todo-focus="paused"]')).toHaveLength(2);
	fireEvent.click(trace);
	expect(screen.getByText("audit init")).toBeTruthy();
	expect(view.container.querySelectorAll("[data-inline-todos]")).toHaveLength(1);
});

it("uses the complete ordered plan identity, not partial title overlap, across sends and cold loads", () => {
	const first = [user, todo("first", { op: "init", items: ["One", "Shared"] }), answer];
	const second = [...first, row("next", "user", "New task"), todo("read", { op: "view" })];
	const wire: TodoPhase[] = [{ name: "Todos", items: ["One", "Shared", "New"].map(text => ({ text, status: "pending", reason: "" })) }];
	const view = render(renderPlan(second, true, wire));
	fireEvent.click(screen.getByRole("button", { name: /0\/2 to-dos/ }));
	expect(view.container.querySelector("[data-inline-todos]")?.textContent).not.toContain("New");
	expect(view.container.querySelector(".lo-spinner")).toBeNull();
	const frames = [...second, todo("next-init", { op: "init", items: ["One", "Shared", "New"] })];
	view.rerender(renderPlan(frames, true, wire));
	expect(view.container.querySelector('[data-inline-todos="live"]')?.textContent).toContain("New");
	view.unmount();
	const cold = render(renderPlan([...frames, row("end", "assistant", "Ready")], false, wire));
	fireEvent.click(screen.getByRole("button", { name: /0\/2 to-dos/ }));
	fireEvent.click(screen.getByRole("button", { name: /0\/3 to-dos/ }));
	expect(cold.container.querySelectorAll("[data-inline-todos]")).toHaveLength(2);
	cold.rerender(renderPlan([user, todo("view", { op: "view" })], true, wire, "another"));
	expect(cold.container.querySelector("[data-inline-todos], [data-todo-progress]")).toBeNull();
});

it("keeps the trace mounted as the plan moves, then folds at stop and on a new prompt", () => {
	const work = { ...row("work", "tool"), tool_name: "read", tool_call_id: "work" };
	const view = render(renderPlan([...progress, { ...work, tool_state: "running" }], true));
	const trace = view.container.querySelector("[data-condense-header]");
	expect(trace).toBeTruthy();
	view.rerender(renderPlan([...progress, work, row("peer", "peer_message", "Peer finished")], true));
	expect(view.container.querySelector("[data-condense-header]") === trace).toBe(true);
	// A busy peer update can itself be folded into the work trace. Open
	// the trace to check the actual peer row, not just its summary.
	for (const header of view.container.querySelectorAll('[data-condense-header][aria-expanded="false"]')) {
		fireEvent.click(header);
	}
	const order = view.container.querySelectorAll('[data-completion-anchor="peer"], [data-inline-todos]');
	expect(order[1]?.getAttribute("data-inline-todos")).toBe("live");
	const stop = { ...row("stop", "notice", "Stopped"), terminal: true };
	view.rerender(renderPlan([...progress, work, stop], true));
	expect(view.container.querySelector("[data-inline-todos]")).toBeNull();
	fireEvent.click(screen.getByRole("button", { name: /3\/9 to-dos/ }));
	view.rerender(renderPlan([...progress, work, stop, row("another", "user", "Next")], true));
	expect(view.container.querySelector("[data-inline-todos]")).toBeNull();
});

it("does not hide excess parallel work, or carry previous starts past phase-scoped replacement", () => {
	const view = render(renderPlan([...progress, todo("parallel", { op: "start", items: titles.slice(3, 8) }),
		todo("more", { op: "add", items: ["Extra", "Next"] }),
		todo("bulk", { op: "start", items: [...titles.slice(3, 8), "Extra", "Next"] })], true));
	expect(view.container.querySelectorAll(".lo-spinner")).toHaveLength(7);
	expect(view.container.querySelectorAll('[data-todo-status="blocked"]')).toHaveLength(1);
	view.rerender(renderPlan([...progress, todo("scoped", { op: "start", items: ["Ship"], phase: "Delivery" })], true));
	expect(view.container.querySelectorAll(".lo-spinner")).toHaveLength(1);
	expect(view.container.querySelector('[data-todo-focus="live"]')?.textContent).toContain("Ship");
});

const longRows = [user, todo("many", { op: "init" })];
const tall = (reason: string): TodoPhase[] => [{ name: "Todos", items: Array.from({ length: 18 }, (_, i) => ({
	text: `Check ${i} ` + "unbroken".repeat(24), status: "blocked", reason: `${reason}\n${"more detail ".repeat(32)}`,
})) }];

it("bounds blocker-heavy previews and expands duplicate rows independently across updates", () => {
	const phases = tall("Waiting");
	phases[0].items[1].text = phases[0].items[0].text;
	const view = render(renderPlan(longRows, true, phases));
	const steps = () => view.container.querySelectorAll<HTMLButtonElement>("[data-inline-todos] li button");
	expect(view.container.querySelectorAll("[data-inline-todos] li")).toHaveLength(6);
	expect(steps()).toHaveLength(6);
	const [first, second] = steps();
	expect(first.getAttribute("aria-expanded")).toBe("false");
	expect(first.querySelector(".truncate")?.textContent).toContain("Waiting");
	fireEvent.click(first);
	expect(first.getAttribute("aria-expanded")).toBe("true");
	expect(first.querySelector(".truncate")).toBeNull();
	expect(second.getAttribute("aria-expanded")).toBe("false");
	const changed = structuredClone(phases);
	changed[0].items[0].reason = "New evidence";
	view.rerender(renderPlan(longRows, true, changed));
	expect(steps()[0] === first).toBe(true);
	expect(first.textContent).toContain("New evidence");
	expect(first.getAttribute("aria-expanded")).toBe("true");
	fireEvent.click(screen.getByRole("button", { name: "Show more" }));
	expect(steps()).toHaveLength(18);
	expect(steps()[1] === second).toBe(true);
	fireEvent.click(first);
	expect(first.getAttribute("aria-expanded")).toBe("false");
});

it("does not reclaim the tail on a remote update when the reader scrolled back one line", () => {
	// Model the measured transition: prose inserts 81px above the plan,
	// but the trailing work bar disappears, so the scroll range grows by 29.
	let shift = 0;
	let height = 1200;
	vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockImplementation(function (this: HTMLElement) {
		const el = this.closest<HTMLElement>(".lo-scroll");
		if (!el || el === this) return new DOMRect();
		const offset = this.hasAttribute("data-todo-anchor") ? 760 + shift : 0;
		return new DOMRect(0, offset - el.scrollTop, 320, 44);
	});
	const wire = tall("Waiting");
	const view = render(renderPlan(longRows, true, wire));
	const el = view.container.querySelector<HTMLElement>(".lo-scroll")!;
	Object.defineProperties(el, { scrollHeight: { get: () => height }, clientHeight: { value: 400 } });
	el.scrollTop = 776;
	fireEvent.scroll(el);
	view.rerender(renderPlan(longRows, true, wire));
	expect(el.scrollTop).toBe(776);
	shift = 81;
	height += 29;
	view.rerender(renderPlan([...longRows, row("new", "assistant", "External update")], true, wire));
	expect(el.scrollHeight - el.clientHeight - el.scrollTop).toBe(24);
	fireEvent.scroll(el);
	shift += 21;
	height += 21;
	view.rerender(renderPlan([...longRows, row("new", "assistant", "External update with more text")], true, wire));
	expect(el.scrollHeight - el.clientHeight - el.scrollTop).toBe(24);
});

it("does not create plans from errors, reads, unowned mutations, or interrupted calls", () => {
	const wire: TodoPhase[] = [{ name: "Todos", items: [{ text: "Secret", status: "pending", reason: "" }] }];
	const rows = [init, user, todo("read", { op: "view" }), todo("bad", { op: "init" }, { tool_state: "failed" }),
		todo("cancel", { op: "start" }, { tool_state: "interrupted" }), todo("notrun", { op: "init" }, { details: { args: { op: "init" }, __fault: "skipped" } })];
	const view = render(renderPlan(rows, true, wire));
	expect(view.container.querySelector("[data-inline-todos], [data-todo-progress]")).toBeNull();
});
