// @vitest-environment happy-dom
import {act, cleanup, fireEvent, render, screen, waitFor} from "@testing-library/react";
import {afterEach, expect, it, vi} from "vitest";
import {ChecklistContext, checklistMarkers, createChecklist, type ChecklistState} from "./checklist";
import {Transcript} from "./components/transcript";
import {AssistantContent} from "./components/inline-ui";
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

// Physical indices and FNV stamps from the owner's CommonMark projection.
it.each([
	{"text": "- ```md\n  - [x] ExampleInItem\n  ```\n- [ ] RealItem", "labels": ["RealItem"], "source": "a35b6a98"},
	{"text": "- normal\n\n      - [x] indented_example\n\n- [ ] Actual", "labels": ["Actual"], "source": "6bd8bde1"},
	{"text": "- [ ] Parent\n  continuation\n    - [ ] Nested", "labels": ["Parent", "Nested"], "source": "367eb71c"},
	{"text": "    - [ ] Example\n\n- [ ] Work", "labels": ["Work"], "source": "6ab4e564"},
])('only binds actual list items for $source', async ({text, labels, source}) => {
	const send = vi.fn();
	vi.stubGlobal("fetch", vi.fn(async (_url: string, init: RequestInit) => {
		if (init.body) send(JSON.parse(String(init.body)));
		return Response.json({revision:0,items:{}});
	}));
	render(<Transcript pid="aaaaaaaaaaa1" entries={[{...entry("answer"), text}]} />);
	const boxes = screen.getAllByRole("checkbox") as HTMLInputElement[];
	expect(boxes.map(b => b.closest("label")?.textContent?.trim())).toEqual(labels);
	await waitFor(() => expect(boxes[0].disabled).toBe(false));
	fireEvent.click(boxes.at(-1)!);
	expect(send).toHaveBeenCalledWith({message_id:"answer", index:1, source, checked:true, expected_revision:0});
});

it("reports one unavailable first read, then keeps the last good state and allows writes through poll errors", async () => {
	vi.useFakeTimers();
	let reads = 0;
	const send = vi.fn();
	vi.stubGlobal("fetch", vi.fn(async (_url: string, init: RequestInit) => {
		if (init.body) send(JSON.parse(String(init.body)));
		else if (++reads !== 2) return Response.json({}, {status:503});
		return Response.json({revision:2,items:{first:{0:{checked:true,revision:2,source:"1a9c9c70"}}}});
	}));
	render(<Transcript pid="aaaaaaaaaaa1" entries={[entry("first"),entry("second")]} />);
	const box = screen.getAllByRole("checkbox", {name:"Tea"})[0] as HTMLInputElement;
	await act(async () => vi.advanceTimersByTimeAsync(0));
	expect(box.disabled).toBe(true);
	expect(screen.getAllByRole("status")).toHaveLength(1);
	await act(async () => vi.advanceTimersByTimeAsync(4500));
	expect(reads).toBe(4);
	expect(screen.queryByRole("alert")).toBeNull();
	expect(screen.queryByRole("status")).toBeNull();
	expect(box.disabled).toBe(false);
	expect(box.checked).toBe(true);
	await act(async () => {fireEvent.click(box);});
	expect(send).toHaveBeenCalledWith(expect.objectContaining({checked:false, expected_revision:2}));
});

it("keeps the whole-answer stamp and candidate index after an inline widget", async () => {
	const send = vi.fn();
	const store = createChecklist(async change => {
		if (change) send(change);
		return {revision:0,items:{}};
	});
	render(<ChecklistContext.Provider value={store}>
		<AssistantContent text="fallback" messageId="answer" overlay={[
			{kind:"markdown",text:"    - [ ] Example\n"},
			{kind:"ui",value:{type:"table",title:"Grid",columns:["A"],rows:[[1]]}},
			{kind:"markdown",text:"\n- [ ] Work"},
		]} />
	</ChecklistContext.Provider>);
	const box = screen.getByRole("checkbox") as HTMLInputElement;
	await waitFor(() => expect(box.disabled).toBe(false));
	await act(async () => {fireEvent.click(box);});
	expect(send).toHaveBeenCalledWith(expect.objectContaining({source:"6ab4e564",index:1}));
});
