// @vitest-environment happy-dom
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, expect, it } from "vitest";
import { Transcript } from "./components/transcript";
import type { TodoPhase, TranscriptEntry } from "./types";

afterEach(cleanup);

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

it("does not create plans from errors, reads, unowned mutations, or interrupted calls", () => {
	const wire: TodoPhase[] = [{ name: "Todos", items: [{ text: "Secret", status: "pending", reason: "" }] }];
	const rows = [init, user, todo("read", { op: "view" }), todo("bad", { op: "init" }, { tool_state: "failed" }),
		todo("cancel", { op: "start" }, { tool_state: "interrupted" }), todo("notrun", { op: "init" }, { details: { args: { op: "init" }, __fault: "skipped" } })];
	const view = render(renderPlan(rows, true, wire));
	expect(view.container.querySelector("[data-inline-todos], [data-todo-progress]")).toBeNull();
});
