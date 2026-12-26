// @vitest-environment happy-dom
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import {
	ChecklistContext,
	checklistMarkers,
	createChecklist,
	type ChecklistChange,
	type ChecklistMarker,
	type ChecklistState,
} from "./checklist";
import { AssistantContent } from "./components/inline-ui";
import { Markdown } from "./components/markdown";
import { Transcript } from "./components/transcript";
import type { TranscriptEntry } from "./types";

const PID = "aaaaaaaaaaa1";
const entry = (id: string, text: string, final = true, text_complete = true): TranscriptEntry => ({
	id, kind: "assistant", text, tool_call_id: "", tool_name: "", tool_state: "done",
	summary: "", intent: "", diff_added: 0, diff_removed: 0, elapsed_s: 0, error: "",
	details: {}, final, text_complete,
});

beforeEach(() => {
	try { localStorage.clear(); } catch { /* ignore */ }
});
afterEach(() => {
	cleanup();
	vi.unstubAllGlobals();
	vi.useRealTimers();
	try { localStorage.clear(); } catch { /* ignore */ }
});

it("renders interactive checkboxes on first paint while streaming with clean labels and correct list/code handling", async () => {
	vi.useFakeTimers();
	const puts: ChecklistChange[] = [];
	let server: ChecklistState = { revision: 0, items: {} };
	vi.stubGlobal("fetch", vi.fn(async (_url: string, init?: RequestInit) => {
		if (init?.method === "PUT") {
			const body = JSON.parse(String(init.body)) as ChecklistChange;
			puts.push(body);
			const rev = server.revision + 1;
			server = {
				revision: rev,
				items: { ...server.items, [body.message_id]: { ...server.items[body.message_id], [String(body.index)]: { source: body.source, checked: body.checked, revision: rev } } },
			};
			return Response.json(server);
		}
		return Response.json(server);
	}));
	const text = [
		"Started your grocery list:",
		"",
		"- [ ] Tea",
		"- [x] Coffee",
		"- bullet",
		"  - [ ] Cup",
		"",
		"```md",
		"- [ ] CodeExample",
		"```",
		"",
		"    - [ ] IndentedCode",
		"",
		"1. [ ] RealEnd",
	].join("\n");
	render(<Transcript pid={PID} entries={[entry("m1", text, false)]} />);

	const boxes = screen.getAllByRole("checkbox") as HTMLInputElement[];
	expect(boxes).toHaveLength(4);
	expect(boxes.map(b => b.closest("label")?.textContent?.trim())).toEqual(["Tea", "Coffee", "Cup", "RealEnd"]);
	for (const box of boxes) {
		expect(box.closest("label")?.textContent).not.toContain("[ ]");
		expect(box.closest("li")?.className).toContain("list-none");
	}
	expect((screen.getByRole("checkbox", { name: "Tea" }) as HTMLInputElement).checked).toBe(false);
	expect((screen.getByRole("checkbox", { name: "Coffee" }) as HTMLInputElement).checked).toBe(true);
	expect(screen.getByText("bullet").closest("li")?.className ?? "").not.toContain("list-none");
	expect(screen.getByText("- [ ] CodeExample").closest("pre")).not.toBeNull();

	await act(async () => { await vi.advanceTimersByTimeAsync(0); });
	const tea = screen.getByRole("checkbox", { name: "Tea" }) as HTMLInputElement;
	expect(tea.disabled).toBe(false);
	fireEvent.click(tea);
	expect(tea.checked).toBe(true);
	await act(async () => { await vi.advanceTimersByTimeAsync(0); });
	expect(puts[0]).toMatchObject({ message_id: "m1", index: 0, checked: true });
	expect(tea.checked).toBe(true);
});

it("survives source-stamp churn from label edits and appends and flushes durably to server state", async () => {
	vi.useFakeTimers();
	let journalReady = false;
	let finalSource = "";
	const puts: ChecklistChange[] = [];
	let server: ChecklistState = { revision: 0, items: {} };
	vi.stubGlobal("fetch", vi.fn(async (_url: string, init?: RequestInit) => {
		if (init?.method === "PUT") {
			const body = JSON.parse(String(init.body)) as ChecklistChange;
			puts.push(body);
			if (!journalReady) return Response.json({ error: "unknown_message" }, { status: 404 });
			const curRev = server.items[body.message_id]?.[String(body.index)]?.revision ?? 0;
			if (body.source !== finalSource) {
				return Response.json({ error: "checklist_conflict", reason: "source", source: finalSource, revision: curRev }, { status: 409 });
			}
			const rev = server.revision + 1;
			server = {
				revision: rev,
				items: { ...server.items, [body.message_id]: { ...server.items[body.message_id], [String(body.index)]: { source: body.source, checked: body.checked, revision: rev } } },
			};
			return Response.json(server);
		}
		return Response.json(server);
	}));
	const initial = "- [ ] Bread\n- [ ] Eggs\n- [x] Milk";
	const view = render(<Transcript pid={PID} entries={[entry("m1", initial, false)]} />);
	await act(async () => { await vi.advanceTimersByTimeAsync(0); });
	fireEvent.click(screen.getByRole("checkbox", { name: "Bread" }));
	expect((screen.getByRole("checkbox", { name: "Bread" }) as HTMLInputElement).checked).toBe(true);

	const grown = "- [ ] Bread (fresh)\n- [ ] Eggs (2 packs)\n- [x] Milk\n- [ ] Juice";
	view.rerender(<Transcript pid={PID} entries={[entry("m1", grown, false)]} />);
	expect(checklistMarkers("m1", grown).get(0)?.source).not.toBe(checklistMarkers("m1", initial).get(0)?.source);
	await act(async () => { await vi.advanceTimersByTimeAsync(300); });
	const bread = screen.getByRole("checkbox", { name: "Bread (fresh)" }) as HTMLInputElement;
	expect(bread.checked).toBe(true);
	expect((screen.getByRole("checkbox", { name: "Eggs (2 packs)" }) as HTMLInputElement).checked).toBe(false);
	expect(screen.queryByRole("alert")).toBeNull();

	finalSource = checklistMarkers("m1", grown).get(0)!.source;
	journalReady = true;
	view.rerender(<Transcript pid={PID} entries={[entry("m1", grown, true)]} />);
	await act(async () => { await vi.advanceTimersByTimeAsync(0); });
	await act(async () => { await vi.advanceTimersByTimeAsync(5000); });
	expect((screen.getByRole("checkbox", { name: "Bread (fresh)" }) as HTMLInputElement).checked).toBe(true);
	expect(screen.queryByRole("alert")).toBeNull();
	const settledWrites = puts.filter(p => p.source === finalSource).length;
	expect(settledWrites).toBeGreaterThanOrEqual(1);
	const writeCount = puts.length;
	await act(async () => { await vi.advanceTimersByTimeAsync(30000); });
	expect(puts).toHaveLength(writeCount);

	// Leaving and re-entering mounts a fresh store hydrated from server state.
	view.unmount();
	expect(vi.getTimerCount()).toBe(0);
	render(<Transcript pid={PID} entries={[entry("m1", grown, true)]} />);
	await act(async () => { await vi.advanceTimersByTimeAsync(0); });
	expect((screen.getByRole("checkbox", { name: "Bread (fresh)" }) as HTMLInputElement).checked).toBe(true);
});

it("coalesces rapid settled taps in-flight, never flickers before/after resolution, and restores on remount", async () => {
	const puts: ChecklistChange[] = [];
	const resolvers: Array<() => void> = [];
	let server: ChecklistState = { revision: 0, items: {} };
	const initialByIndex: Record<number, boolean> = { 0: false, 1: false };
	vi.stubGlobal("fetch", vi.fn(async (_url: string, init?: RequestInit) => {
		if (init?.method === "PUT") {
			const body = JSON.parse(String(init.body)) as ChecklistChange;
			puts.push(body);
			return new Promise<Response>(resolve => {
				resolvers.push(() => {
					const revision = server.revision + 1;
					const override = body.checked === initialByIndex[body.index] ? null : body.checked;
					server = {
						revision,
						items: {
							...server.items,
							[body.message_id]: {
								...server.items[body.message_id],
								[String(body.index)]: { source: body.source, checked: override, revision },
							},
						},
					};
					resolve(Response.json(server));
				});
			});
		}
		return Response.json(server);
	}));
	const text = "Grocery:\n\n- [ ] Bread\n- normal bullet\n- [ ] Eggs";
	const view = render(<Transcript pid={PID} entries={[entry("m1", text, true)]} />);
	await act(async () => {});
	const bread = screen.getByRole("checkbox", { name: "Bread" }) as HTMLInputElement;
	const eggs = screen.getByRole("checkbox", { name: "Eggs" }) as HTMLInputElement;
	expect(bread.disabled).toBe(false);

	fireEvent.click(bread); // true
	fireEvent.click(bread); // false
	fireEvent.click(bread); // true
	fireEvent.click(eggs);  // true
	fireEvent.click(eggs);  // false (coalesces to initial while first write in flight)
	expect(bread.checked).toBe(true);
	expect(eggs.checked).toBe(false);

	// Resolve the first wave, then any follow-up coalesced wave.
	for (let wave = 0; wave < 4 && resolvers.length; wave++) {
		const batch = resolvers.splice(0);
		await act(async () => {
			for (const r of batch) r();
			await Promise.resolve();
		});
	}
	expect(bread.checked).toBe(true);
	expect(eggs.checked).toBe(false);
	const breadPuts = puts.filter(p => p.index === 0);
	expect(breadPuts).toHaveLength(1); // three rapid taps coalesced into one write
	expect(breadPuts[0]).toEqual({
		message_id: "m1",
		index: 0,
		source: checklistMarkers("m1", text).get(2)!.source,
		checked: true,
		expected_revision: 0,
	});

	view.unmount();
	render(<Transcript pid={PID} entries={[entry("m1", text, true)]} />);
	await act(async () => {});
	expect((screen.getByRole("checkbox", { name: "Bread" }) as HTMLInputElement).checked).toBe(true);
	expect((screen.getByRole("checkbox", { name: "Eggs" }) as HTMLInputElement).checked).toBe(false);
});

it("retries settled immediate 404 journal lag without error UI and cleans timers on unmount", async () => {
	vi.useFakeTimers();
	const puts: ChecklistChange[] = [];
	let attempts = 0;
	let server: ChecklistState = { revision: 0, items: {} };
	vi.stubGlobal("fetch", vi.fn(async (_url: string, init?: RequestInit) => {
		if (init?.method === "PUT") {
			const body = JSON.parse(String(init.body)) as ChecklistChange;
			puts.push(body);
			attempts++;
			if (attempts === 1) return Response.json({ error: "unknown_message" }, { status: 404 });
			server = {
				revision: server.revision + 1,
				items: { m1: { [String(body.index)]: { source: body.source, checked: body.checked, revision: server.revision + 1 } } },
			};
			return Response.json(server);
		}
		return Response.json(server);
	}));
	const text = "- [ ] Tea\n- [ ] Cup";
	const view = render(<Transcript pid={PID} entries={[entry("m1", text, true)]} />);
	await act(async () => { await vi.advanceTimersByTimeAsync(0); });
	fireEvent.click(screen.getByRole("checkbox", { name: "Tea" }));
	await act(async () => { await vi.advanceTimersByTimeAsync(0); });
	expect(puts).toHaveLength(1);
	expect(screen.queryByRole("alert")).toBeNull();
	expect(screen.queryByRole("status")).toBeNull();
	expect((screen.getByRole("checkbox", { name: "Tea" }) as HTMLInputElement).checked).toBe(true);

	await act(async () => { await vi.advanceTimersByTimeAsync(249); });
	expect(puts).toHaveLength(1);
	await act(async () => { await vi.advanceTimersByTimeAsync(1); });
	expect(puts).toHaveLength(2);
	expect(puts[1]).toEqual({ message_id: "m1", index: 0, source: checklistMarkers("m1", text).get(0)!.source, checked: true, expected_revision: 0 });
	await act(async () => { await vi.advanceTimersByTimeAsync(20000); });
	expect(puts).toHaveLength(2);
	expect((screen.getByRole("checkbox", { name: "Tea" }) as HTMLInputElement).checked).toBe(true);

	view.unmount();
	expect(vi.getTimerCount()).toBe(0);
	await act(async () => { await vi.advanceTimersByTimeAsync(60000); });
	expect(vi.getTimerCount()).toBe(0);
	expect(puts).toHaveLength(2);
});

it("flushes a streaming tap without settled setMarkers through 404s then 409 reason:source then 200", async () => {
	vi.useFakeTimers();
	const finalSource = checklistMarkers("m1", "- [ ] Tea").get(0)!.source;
	const partialSource = "11112222";
	const sent: ChecklistChange[] = [];
	let server: ChecklistState = { revision: 0, items: {} };
	const request = vi.fn(async (change?: ChecklistChange): Promise<ChecklistState> => {
		if (!change) return server;
		sent.push(change);
		if (sent.length <= 2) throw { status: 404, body: { error: "unknown_message" } };
		if (sent.length === 3) throw { status: 409, body: { error: "checklist_conflict", reason: "source", source: finalSource, revision: 0 } };
		server = { revision: 1, items: { m1: { "0": { source: change.source, checked: change.checked, revision: 1 } } } };
		return server;
	});
	const store = createChecklist(request);
	const stop = store.subscribe(() => {});
	await act(async () => { await vi.advanceTimersByTimeAsync(0); });
	const m: ChecklistMarker = { message_id: "m1", index: 0, source: partialSource, initial: false, streaming: true };
	await store.toggle(m);
	await act(async () => { await vi.advanceTimersByTimeAsync(0); });
	expect(sent.length).toBe(1);
	expect(store.checked(m)).toBe(true);
	expect(store.failed(m)).toBe(false);

	// Never call setMarkers(streaming=false): store must heal source from 409.
	await act(async () => { await vi.advanceTimersByTimeAsync(250); });
	expect(sent.length).toBe(2);
	expect(store.checked(m)).toBe(true);
	await act(async () => { await vi.advanceTimersByTimeAsync(500); });
	expect(sent.length).toBe(4);
	expect(sent[2]?.source).not.toBe(finalSource);
	expect(sent[3]).toEqual({
		message_id: "m1",
		index: 0,
		source: finalSource,
		checked: true,
		expected_revision: sent[2]?.expected_revision,
	});
	expect(store.checked(m)).toBe(true);
	expect(store.failed(m)).toBe(false);

	stop();
	expect(vi.getTimerCount()).toBe(0);
});

it("keeps sustained 404 unknown_message overrides for >30s with no alert and no poll PUT storm", async () => {
	vi.useFakeTimers();
	let journalReady = false;
	const puts: ChecklistChange[] = [];
	let server: ChecklistState = { revision: 0, items: {} };
	vi.stubGlobal("fetch", vi.fn(async (_url: string, init?: RequestInit) => {
		if (init?.method === "PUT") {
			const body = JSON.parse(String(init.body)) as ChecklistChange;
			puts.push(body);
			if (!journalReady) return Response.json({ error: "unknown_message" }, { status: 404 });
			server = { revision: 1, items: { m1: { "0": { source: body.source, checked: body.checked, revision: 1 } } } };
			return Response.json(server);
		}
		return Response.json(server);
	}));
	const view = render(<Transcript pid={PID} entries={[entry("m1", "- [ ] Tea", false)]} />);
	await act(async () => { await vi.advanceTimersByTimeAsync(0); });
	fireEvent.click(screen.getByRole("checkbox", { name: "Tea" }));
	for (let i = 0; i < 7; i++) {
		await act(async () => { await vi.advanceTimersByTimeAsync(5000); });
	}
	expect((screen.getByRole("checkbox", { name: "Tea" }) as HTMLInputElement).checked).toBe(true);
	expect(screen.queryByRole("alert")).toBeNull();
	// Gentle capped backoff (~5s steady interval), never one PUT per 1.5s poll.
	expect(puts.length).toBeGreaterThanOrEqual(8);
	expect(puts.length).toBeLessThanOrEqual(14);

	journalReady = true;
	await act(async () => { await vi.advanceTimersByTimeAsync(5000); });
	expect((screen.getByRole("checkbox", { name: "Tea" }) as HTMLInputElement).checked).toBe(true);
	expect(screen.queryByRole("alert")).toBeNull();
	const doneCount = puts.length;
	await act(async () => { await vi.advanceTimersByTimeAsync(20000); });
	expect(puts).toHaveLength(doneCount);
	view.unmount();
	expect(vi.getTimerCount()).toBe(0);
});

it("clears retry timers when last subscriber unmounts mid-retry and resumes on resubscribe", async () => {
	vi.useFakeTimers();
	let server: ChecklistState = { revision: 0, items: {} };
	let putCalls = 0;
	const request = vi.fn(async (change?: ChecklistChange): Promise<ChecklistState> => {
		if (!change) return server;
		putCalls++;
		if (putCalls === 1) throw { status: 404, body: { error: "unknown_message" } };
		server = { revision: 1, items: { m1: { "0": { source: change.source, checked: change.checked, revision: 1 } } } };
		return server;
	});
	const store = createChecklist(request);
	const stop = store.subscribe(() => {});
	await act(async () => { await vi.advanceTimersByTimeAsync(0); });
	const m: ChecklistMarker = { message_id: "m1", index: 0, source: checklistMarkers("m1", "- [ ] Tea").get(0)!.source, initial: false, streaming: true };
	await store.toggle(m);
	await act(async () => { await vi.advanceTimersByTimeAsync(0); });
	expect(putCalls).toBe(1);

	stop();
	expect(vi.getTimerCount()).toBe(0);
	await act(async () => { await vi.advanceTimersByTimeAsync(10000); });
	expect(putCalls).toBe(1); // no timers fired while unsubscribed

	const stop2 = store.subscribe(() => {});
	await act(async () => { await vi.advanceTimersByTimeAsync(0); });
	expect(putCalls).toBe(2);
	expect(store.checked(m)).toBe(true);
	stop2();
	expect(vi.getTimerCount()).toBe(0);
});

it("rehydrates unflushed live booleans from localStorage on a fresh store and expires old entries", async () => {
	vi.useFakeTimers();
	const backing = new Map<string, string>();
	const fakeStorage: Storage = {
		get length() { return backing.size; },
		clear() { backing.clear(); },
		getItem(k: string) { return backing.has(k) ? backing.get(k)! : null; },
		key(i: number) { return [...backing.keys()][i] ?? null; },
		removeItem(k: string) { backing.delete(k); },
		setItem(k: string, v: string) { backing.set(k, String(v)); },
	};
	vi.stubGlobal("localStorage", fakeStorage);
	const key = "lop:test-live";
	const task: ChecklistMarker = { message_id: "m1", index: 0, source: checklistMarkers("m1", "- [ ] Bread").get(0)!.source, initial: false, streaming: true };

	// Store A cannot persist yet (journal row absent).
	const reqA = vi.fn(async (change?: ChecklistChange): Promise<ChecklistState> => {
		if (change) throw { status: 404, body: { error: "unknown_message" } };
		return { revision: 0, items: {} };
	});
	const storeA = createChecklist(reqA, undefined, key);
	const stopA = storeA.subscribe(() => {});
	await act(async () => { await vi.advanceTimersByTimeAsync(0); });
	await storeA.toggle(task);
	await act(async () => { await vi.advanceTimersByTimeAsync(0); });
	stopA();

	const raw = backing.get(key);
	expect(raw).toBeTruthy();
	const parsed = JSON.parse(raw!) as Record<string, Record<string, unknown>>;
	expect(Object.keys(parsed)).toEqual(["m1:0"]);
	expect(parsed["m1:0"]?.checked).toBe(true);
	expect(typeof parsed["m1:0"]?.at).toBe("number");
	expect(Object.keys(parsed["m1:0"]!).sort()).toEqual(["at", "checked"]);
	expect(raw).not.toContain("Bread");
	expect(raw).not.toContain(task.source);

	// Store B (fresh mount after reload) flushes it automatically without a new tap.
	const bodiesB: ChecklistChange[] = [];
	let serverB: ChecklistState = { revision: 0, items: {} };
	const reqB = vi.fn(async (change?: ChecklistChange): Promise<ChecklistState> => {
		if (change) {
			bodiesB.push(change);
			serverB = { revision: 1, items: { m1: { "0": { source: change.source, checked: change.checked, revision: 1 } } } };
		}
		return serverB;
	});
	const storeB = createChecklist(reqB, undefined, key);
	const stopB = storeB.subscribe(() => {});
	storeB.setMarkers("m1", [task], false); // markers mount after reload
	await act(async () => { await vi.advanceTimersByTimeAsync(0); });
	expect(storeB.checked(task)).toBe(true);
	expect(bodiesB).toHaveLength(1);
	expect(bodiesB[0]).toMatchObject({ message_id: "m1", index: 0, source: task.source, checked: true, expected_revision: 0 });
	expect(backing.has(key)).toBe(false); // cleared once confirmed
	stopB();

	// Entries older than 24h are dropped on load.
	backing.set(key, JSON.stringify({ "m1:0": { checked: true, at: Date.now() - 25 * 3600 * 1000 } }));
	const storeC = createChecklist(reqB, undefined, key);
	expect(storeC.checked(task)).toBe(false);
});

it("keeps text_complete:false prefixes non-actionable and null ChecklistContext rows read-only", () => {
	const fetches: Array<RequestInit | undefined> = [];
	vi.stubGlobal("fetch", vi.fn(async (_url: string, init?: RequestInit) => {
		fetches.push(init);
		return Response.json({ revision: 0, items: {} });
	}));
	const text = "- [ ] Tea\n- [x] Cup";
	const truncated = render(<Transcript pid={PID} entries={[entry("m1", text, true, false)]} />);
	expect(screen.queryAllByRole("checkbox")).toHaveLength(0);
	expect(screen.getByText(/\[ \] Tea/)).toBeTruthy();
	truncated.rerender(<Transcript pid={PID} entries={[entry("m1", text, false, false)]} />);
	expect(screen.queryAllByRole("checkbox")).toHaveLength(0);
	truncated.unmount();

	render(<Transcript pid={PID} jobId="job-123" entries={[entry("m1", text, false)]} />);
	const tea = screen.getByRole("checkbox", { name: "Tea" }) as HTMLInputElement;
	const cup = screen.getByRole("checkbox", { name: "Cup" }) as HTMLInputElement;
	expect(tea.checked).toBe(false);
	expect(cup.checked).toBe(true);
	expect(tea.disabled).toBe(true);
	expect(cup.disabled).toBe(true);
	fireEvent.click(tea);
	expect(tea.checked).toBe(false);
	expect(fetches.filter(init => init?.method === "PUT")).toEqual([]);
});

it("renders null-context AssistantContent cleanly and skips unchanged list blocks on append", () => {
	const view = render(
		<ChecklistContext.Provider value={null}>
			<AssistantContent messageId="m1" streaming text={"- [ ] Plain\n- [ ] Other"} />
		</ChecklistContext.Provider>,
	);
	expect(screen.getByRole("checkbox", { name: "Plain" })).toHaveProperty("disabled", true);

	const addSpy = vi.spyOn(document, "addEventListener");
	const listA = "- [ ] First\n- [ ] Second";
	const listB = "- [ ] Third\n- [ ] Fourth";
	const tasksFor = (text: string) => {
		const map = new Map<number, ChecklistMarker>();
		const markers = checklistMarkers("m1", text, true);
		let start = 0;
		text.split("\n").forEach((line, i) => {
			const m = markers.get(i);
			if (m) map.set(start + line.indexOf("["), m);
			start += line.length + 1;
		});
		return map;
	};
	const t1 = `${listA}\n\n${listB}`;
	const t2 = `${listA}\n\n${listB} more`;
	const md = render(<Markdown text={t1} tasks={tasksFor(t1)} />);
	addSpy.mockClear();
	md.rerender(<Markdown text={t2} tasks={tasksFor(t2)} />);
	const selectionRegistrations = addSpy.mock.calls.filter(([type]) => type === "selectionchange").length;
	expect(selectionRegistrations).toBeLessThanOrEqual(2);
	addSpy.mockRestore();
	view.unmount();
	md.unmount();
});
