// @vitest-environment happy-dom
import {act, cleanup, fireEvent, render, screen, waitFor} from "@testing-library/react";
import {afterEach, expect, it, vi} from "vitest";
import {checklistMarkers, createChecklist, type ChecklistState} from "./checklist";
import {Transcript} from "./components/transcript";
import type {TranscriptEntry} from "./types";

const text = "# Packing list\n- [ ] Tea\n- [x] Coffee\n- [X] Coffee\n  - [ ] **Cup** [link](https://example.test)\n- bullet\n\n```md\n- [ ] Code\n```\n- [ ] 🍵";
const entry = (id: string): TranscriptEntry => ({
	id, kind: "assistant", text, tool_call_id: "", tool_name: "", tool_state: "done",
	summary: "", intent: "", diff_added: 0, diff_removed: 0, elapsed_s: 0, error: "",
	details: {}, final: true, text_complete: true,
});
afterEach(() => {cleanup(); vi.unstubAllGlobals(); vi.useRealTimers();});

it("one read per conversation; label changes only its nested occurrence, links and fences are not toggles", async () => {
	const calls: unknown[] = [];
	vi.stubGlobal("fetch", vi.fn(async (url: string, init: RequestInit) => {
		const change = init.body ? JSON.parse(String(init.body)) : undefined;
		calls.push([url, change]);
		return Response.json(change ? {revision:1, items:{second:{3:{...change, revision:1}}}} : {revision:0,items:{}});
	}));
	render(<Transcript pid="aaaaaaaaaaa1" entries={[entry("first"), entry("second")]} />);
	const boxes = screen.getAllByRole("checkbox") as HTMLInputElement[];
	await waitFor(() => expect(boxes[0].disabled).toBe(false));
	expect(boxes.map(b => b.checked)).toEqual([false,true,true,false,false,false,true,true,false,false]);
	expect(calls).toEqual([["/api/sessions/aaaaaaaaaaa1/checklist",undefined]]);
	const link = screen.getAllByText("link")[1];
	link.addEventListener("click", e => e.preventDefault());
	fireEvent.click(link);
	expect(calls).toHaveLength(1);
	fireEvent.click(screen.getAllByText("Cup")[1]);
	await waitFor(() => expect(calls[1]).toEqual(["/api/sessions/aaaaaaaaaaa1/checklist", {message_id:"second",index:3,checked:true,source:"1a9c9c70",expected_revision:0}]));
	expect(boxes[8].checked).toBe(true);
	expect(boxes[3].checked).toBe(false);
});

it("hydrates first, serializes rapid presses, and refreshes while idle", async () => {
	vi.useFakeTimers();
	let current: ChecklistState = {revision:0, items:{}};
	const requests: number[] = [];
	const store = createChecklist(async change => {
		if (change) {
			requests.push(change.expected_revision);
			const revision = current.revision + 1;
			current = {revision, items:{row:{0:{...change, revision}}}};
		}
		return current;
	});
	const task = checklistMarkers("row", text).get(1)!;
	const stop = store.subscribe(() => {});
	await store.toggle(task);
	expect(requests).toEqual([]);
	await Promise.all([store.toggle(task), store.toggle(task)]);
	expect(requests).toEqual([0,1]);
	expect(store.checked(task)).toBe(false);
	current = {revision:3, items:{row:{0:{source:task.source, revision:3, checked:true}}}};
	await act(async () => vi.advanceTimersByTimeAsync(1500));
	expect(store.checked(task)).toBe(true);
	stop();
	expect(vi.getTimerCount()).toBe(0);
});


it("restores the confirmed choice on a failed press and leaves an older relay read-only", async () => {
	const request = vi.fn(async (_path: string, init?: RequestInit) => {
		if (init?.method === "PUT") return Response.json({error:"checklist_conflict"}, {status:409});
		return Response.json({revision:2,items:{first:{0:{checked:true,revision:2,source:"1a9c9c70"}}}});
	});
	vi.stubGlobal("fetch", request);
	const view = render(<Transcript pid="aaaaaaaaaaa1" entries={[entry("first")]} />);
	const box = screen.getByRole("checkbox", {name:"Tea"}) as HTMLInputElement;
	await waitFor(() => expect(box.checked).toBe(true));
	fireEvent.click(box);
	await screen.findByRole("alert");
	expect(box.checked).toBe(true);
	expect(JSON.parse(String(request.mock.calls[1]?.[1]?.body))).toMatchObject({checked:false,expected_revision:2});
	view.unmount();
	const absent = vi.fn(async () => Response.json({error:"not_found"}, {status:404}));
	vi.stubGlobal("fetch", absent);
	vi.useFakeTimers();
	render(<Transcript pid="aaaaaaaaaaa2" entries={[entry("first")]} />);
	await act(async () => {await vi.advanceTimersByTimeAsync(4500);});
	expect(absent).toHaveBeenCalledOnce();
	expect((screen.getByRole("checkbox", {name:"Tea"}) as HTMLInputElement).disabled).toBe(true);
});
