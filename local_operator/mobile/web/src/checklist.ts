import { createContext, useCallback, useId, useContext, useSyncExternalStore } from "react";

export type ChecklistMarker = {
	message_id: string;
	index: number;
	source: string;
	initial: boolean;
};
export type ChecklistChange = Omit<ChecklistMarker, "initial"> & {
	checked: boolean;
	expected_revision: number;
};
export type ChecklistState = {
	revision: number;
	items: Record<
		string,
		Record<
			string,
			{ source: string; checked: boolean | null; revision: number }
		>
	>;
};

// Wire contract: local_operator/session/checklist.py. Count physical marker
// lines across the whole answer, including examples. Only return actionable
// lines to the list renderer; the owner independently checks CommonMark.
const newline = /\r\n?|\n/;
const trimPadding = /^[ \t]+|[ \t]+$/g;
const marker = /^[ \t]*(?:[-*+]|[0-9]{1,9}[.)])[ \t]+\[([ xX])\](?:[ \t]+|$)/;
const indent = /^[ \t]*/;
const fence = /^(`{3,}|~{3,})(.*)$/;
const list = /^([-*+]|[0-9]{1,9}[.)])([ \t]+|$)/;
function columns(padding: string, column = 0) {
	for (const ch of padding) column += ch === "\t" ? 4 - (column % 4) : 1;
	return column;
}

// The phone's lightweight Markdown renderer flattens lists. Track their
// content columns, not just the preceding line: continuations and blank
// lines retain the parent, and code is indented four columns *within* it.
function listContext() {
	const parents: number[] = [];
	let open = "";
	return (raw: string) => {
		const padding = indent.exec(raw)?.[0] ?? "";
		const column = columns(padding);
		const body = raw.slice(padding.length);
		if (!body) return false;
		while (column < (parents.at(-1) ?? 0)) {
			parents.pop();
			open = ""; // A fence cannot outlive its list item.
		}
		if (column - (parents.at(-1) ?? 0) >= 4) return false;
		if (open) {
			const delimiter = fence.exec(body);
			if (delimiter?.[1]?.startsWith(open) && !delimiter[2]?.trim()) open = "";
			return false;
		}
		const prefix = list.exec(body);
		if (prefix) {
			const after = column + (prefix[1]?.length ?? 0);
			const width = columns(prefix[2] ?? "", after) - after;
			// More than four spaces after a bullet start indented code.
			parents.push(after + (width > 0 && width <= 4 ? width : 1));
			if (width > 4) return false;
		}
		const delimiter = fence.exec(body.slice(prefix?.[0].length ?? 0));
		if (delimiter && !(delimiter[1]?.startsWith("`") && delimiter[2]?.includes("`"))) {
			open = delimiter[1] ?? "";
		}
		return !!prefix;
	};
}

export function checklistMarkers(message_id: string, text: string) {
	const tasks = new Map<number, ChecklistMarker>();
	if (!text.includes("[")) return tasks;
	let stamp = 2166136261;
	let index = 0;
	const inList = listContext();
	for (const [line, raw] of text.split(newline).entries()) {
		const eligible = inList(raw);
		const match = marker.exec(raw);
		if (!match) continue;
		if (eligible) {
			tasks.set(line, {
				message_id,
				index,
				initial: match[1] !== " ",
				source: "",
			});
		}
		index++;
		// FNV-1a on UTF-16LE bytes. No labels are persisted or sent back.
		const value = `${raw.replace(trimPadding, "")}\n`;
		for (let i = 0; i < value.length; i++) {
			const code = value.charCodeAt(i);
			stamp = Math.imul(stamp ^ (code & 255), 16777619);
			stamp = Math.imul(stamp ^ (code >>> 8), 16777619);
		}
	}
	const source = (stamp >>> 0).toString(16).padStart(8, "0");
	for (const task of tasks.values()) task.source = source;
	return tasks;
}

// One lazy subscription per conversation, never a timer per item. Reuse the
// existing 1.5s relay transcript cadence (SUBAGENT_TRANSCRIPT_POLL_MS) on
// visible idle turns. The SSE feed does not change for sidecar-only writes.
export function createChecklist(
	request: (change?: ChecklistChange) => Promise<ChecklistState>,
	visible = () => typeof document === "undefined" || !document.hidden,
) {
	let state: ChecklistState = { revision: 0, items: {} };
	let timer: ReturnType<typeof setInterval> | undefined;
	let reading = false;
	let status: "loading" | "ready" | "failed" | "unsupported" = "loading";
	const listeners = new Set<() => void>();
	const mounted = new Set<string>();
	const pending = new Map<string, boolean>();
	const failed = new Set<string>();
	const key = (m: ChecklistMarker) => `${m.message_id}:${m.index}:${m.source}`;
	const current = (m: ChecklistMarker) => {
		const item = state.items[m.message_id]?.[m.index];
		return item?.source === m.source ? item : undefined;
	};
	const checked = (m: ChecklistMarker) =>
		pending.get(key(m)) ?? current(m)?.checked ?? m.initial;
	const notify = () => {
		for (const listener of listeners) listener();
	};
	async function refresh() {
		if (reading || !visible() || status === "unsupported") return;
		reading = true;
		try {
			const next = await request();
			if (next.revision > state.revision || status !== "ready") {
				if (next.revision >= state.revision) state = next;
				status = "ready";
				notify();
			}
		} catch (error) {
			// An older host is read-only; don't send it a 404 every tick.
			const code = (error as {status?: number} | null)?.status;
			if (code === 404 || code === 405 || code === 409) {
				status = "unsupported";
				clearInterval(timer);
			} else if (status === "loading") {
				status = "failed";
			} else {
				// Background read failures must not revoke a good snapshot or
				// masquerade as write failures. The next poll still retries.
				return;
			}
			notify();
		} finally {
			reading = false;
		}
	}
	function subscribe(listener: () => void, id?: string) {
		if (id) mounted.add(id);
		listeners.add(listener);
		if (listeners.size === 1 && status !== "unsupported") {
			void refresh();
			timer = setInterval(refresh, 1500);
		}
		return () => {
			listeners.delete(listener);
			if (id && mounted.delete(id) && status === "failed") notify();
			if (!listeners.size) clearInterval(timer);
		};
	}
	async function toggle(m: ChecklistMarker) {
		if (status !== "ready") return;
		const id = key(m);
		const busy = pending.has(id);
		pending.set(id, !checked(m));
		failed.delete(id);
		notify();
		if (busy) return;
		// Serialize one item's writes and coalesce repeated presses to the last
		// desired state. Never rebase a stale press onto another device's edit.
		let revision = current(m)?.revision ?? 0;
		try {
			for (;;) {
				const desired = pending.get(id) ?? m.initial;
				const next = await request({
					message_id: m.message_id,
					index: m.index,
					source: m.source,
					checked: desired,
					expected_revision: revision,
				});
				if (next.revision >= state.revision) state = next;
				if (pending.get(id) === desired) break;
				revision = next.items[m.message_id]?.[m.index]?.revision ?? 0;
			}
		} catch {
			failed.add(id);
			void refresh();
		} finally {
			pending.delete(id);
			notify();
		}
	}
	return {
		subscribe,
		toggle,
		checked,
		// Only the first mounted item reports an unavailable initial read.
		// It need not be occurrence zero (code, quotes or a virtualized page).
		status: (id?: string) => status === "failed" && id && mounted.values().next().value !== id ? "loading" : status,
		failed: (m: ChecklistMarker) => failed.has(key(m)),
	};
}

export const ChecklistContext = createContext<ReturnType<
	typeof createChecklist
> | null>(null);
const noop = () => () => {};
export function useChecklistItem(task: ChecklistMarker) {
	const store = useContext(ChecklistContext);
	const snapshot = () => store?.checked(task) ?? task.initial;
	const id = useId();
	const subscribe = useCallback((listener: () => void) => store?.subscribe(listener, id) ?? noop(), [store, id]);
	const readStatus = () => store?.status(id) ?? "unsupported";
	const status = useSyncExternalStore(subscribe, readStatus, readStatus);
	const error = () => store?.failed(task) ?? false;
	const checked = useSyncExternalStore(
		store?.subscribe ?? noop,
		snapshot,
		snapshot,
	);
	const failed = useSyncExternalStore(store?.subscribe ?? noop, error, error);
	return {
		checked,
		failed,
		retrying: status === "failed",
		toggle: store && status === "ready" ? () => void store.toggle(task) : undefined,
	};
}
