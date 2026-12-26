import { createContext, useCallback, useId, useContext, useSyncExternalStore } from "react";

export type ChecklistMarker = {
	message_id: string;
	index: number;
	source: string;
	initial: boolean;
	/** True while the assistant message is still streaming; source is omitted until settle. */
	streaming?: boolean;
};
export type ChecklistChange = Pick<ChecklistMarker, "message_id" | "index" | "source"> & {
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

export function checklistMarkers(message_id: string, text: string, streaming = false) {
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
				streaming,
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
	persistKey?: string,
	) {
	let state: ChecklistState = { revision: 0, items: {} };
	let timer: ReturnType<typeof setInterval> | undefined;
	let reading = false;
	let status: "loading" | "ready" | "failed" | "unsupported" = "loading";
	const listeners = new Set<() => void>();
	const mounted = new Set<string>();
	// Desired overrides are keyed by `${message_id}:${index}` (append-stable
	// candidate ordinal), never by the whole-answer stamp which churns on stream.
	// They hold across journal-lag 404s until confirmed by a 200 or a definitive
	// refusal (`reason: "index"` / `"revision"`), surviving reload via localStorage.
	const liveDesired = new Map<string, boolean>();
	const liveFlushing = new Set<string>();
	const liveDrains = new Map<string, Promise<void>>();
	const liveAttempts = new Map<string, number>();
	const nextRetryAt = new Map<string, number>();
	const liveFailed = new Set<string>();
	const liveTimers = new Map<string, ReturnType<typeof setTimeout>>();
	const lastMarkers = new Map<string, ChecklistMarker>();
	let persisted: Record<string, { checked: boolean; at: number }> = {};
		const STORAGE_MAX_AGE_MS = 24 * 60 * 60 * 1000;
		const STORAGE_MAX_ITEMS = 500;
	if (persistKey) {
		try {
			const raw = typeof localStorage !== "undefined" ? localStorage.getItem(persistKey) : null;
			const parsed = raw ? JSON.parse(raw) as Record<string, { checked?: unknown; at?: unknown }> : null;
			if (parsed && typeof parsed === "object") {
				const now = Date.now();
				const fresh = Object.entries(parsed)
					.filter(([, v]) => v && typeof v.checked === "boolean" && typeof v.at === "number" &&
						Math.abs(now - (v.at as number)) <= STORAGE_MAX_AGE_MS)
					.sort((a, b) => (b[1].at as number) - (a[1].at as number))
					.slice(0, STORAGE_MAX_ITEMS);
				for (const [id, v] of fresh) {
					liveDesired.set(id, v.checked as boolean);
					nextRetryAt.set(id, 0);
					persisted[id] = { checked: v.checked as boolean, at: v.at as number };
				}
			}
		} catch { /* private mode or corrupt cache: start empty */ }
	}
	const savePersisted = () => {
		if (!persistKey || typeof localStorage === "undefined") return;
		try {
			if (!Object.keys(persisted).length) localStorage.removeItem(persistKey);
			else localStorage.setItem(persistKey, JSON.stringify(persisted));
		} catch { /* quota or storage disabled */ }
	};
	const itemId = (m: Pick<ChecklistMarker, "message_id" | "index">) => `${m.message_id}:${m.index}`;
	const current = (m: ChecklistMarker) => {
		const item = state.items[m.message_id]?.[m.index];
		return item?.source === m.source ? item : undefined;
	};
	const checked = (m: ChecklistMarker) => {
		const local = liveDesired.get(itemId(m));
		if (local !== undefined) return local;
		if (m.streaming) return state.items[m.message_id]?.[m.index]?.checked ?? m.initial;
		return current(m)?.checked ?? m.initial;
	};
	const notify = () => {
		for (const listener of listeners) listener();
	};
	const RETRY_DELAYS = [250, 500, 1000, 2000, 5000];
	const clearLiveTimer = (id: string) => {
		const t = liveTimers.get(id);
		if (t !== undefined) clearTimeout(t);
		liveTimers.delete(id);
	};
	const clearLiveTimers = () => {
		for (const t of liveTimers.values()) clearTimeout(t);
		liveTimers.clear();
	};
	const armTimer = (id: string, delayMs: number) => {
		if (!listeners.size || !visible()) return;
		clearLiveTimer(id);
		const t = setTimeout(() => {
			liveTimers.delete(id);
			void flushLiveItem(id);
		}, Math.max(0, delayMs));
		liveTimers.set(id, t);
	};
	const scheduleBackoff = (id: string) => {
		const attempt = liveAttempts.get(id) ?? 0;
		// Attempts only shape interval growth; poll ticks never burn them.
		liveAttempts.set(id, attempt + 1);
		const delay = RETRY_DELAYS[Math.min(attempt, RETRY_DELAYS.length - 1)];
		nextRetryAt.set(id, Date.now() + delay);
		armTimer(id, delay);
	};
	const dropLive = (id: string) => {
		liveDesired.delete(id);
		liveAttempts.delete(id);
		nextRetryAt.delete(id);
		clearLiveTimer(id);
		if (id in persisted) {
			delete persisted[id];
			savePersisted();
		}
	};
	function kickLiveFlushes(messageId?: string) {
		if (!listeners.size || status === "unsupported") return;
		const now = Date.now();
		for (const id of [...liveDesired.keys()]) {
			if (messageId !== undefined && id.slice(0, id.lastIndexOf(":")) !== messageId) continue;
			if (liveFlushing.has(id)) continue;
			const due = nextRetryAt.get(id) ?? 0;
			if (now >= due) void flushLiveItem(id);
			else armTimer(id, due - now);
		}
	}
	function flushLiveItem(id: string): Promise<void> {
		const existing = liveDrains.get(id);
		if (existing) return existing;
		liveFlushing.add(id);
		const run = drainLiveItem(id).finally(() => {
			liveFlushing.delete(id);
			liveDrains.delete(id);
			// A kick arriving while the old drain was still unwinding (e.g. after
			// setMarkers reset nextRetryAt to due-now) must not be dropped.
			if (listeners.size && liveDesired.has(id) && Date.now() >= (nextRetryAt.get(id) ?? 0)) {
				armTimer(id, 0);
			}
		});
		liveDrains.set(id, run);
		return run;
	}
	async function drainLiveItem(id: string) {
		const at = id.lastIndexOf(":");
		const messageId = id.slice(0, at);
		const index = Number(id.slice(at + 1));
		let sourceHint: string | undefined;
		let expectedHint: number | undefined;
		let immediateSourceRetries = 0;
		for (;;) {
			const desired = liveDesired.get(id);
			if (desired === undefined || !listeners.size || !visible() || status === "unsupported") return;
			const source = sourceHint ?? lastMarkers.get(id)?.source;
			if (!source) {
				scheduleBackoff(id);
				return;
			}
			const item = state.items[messageId]?.[index];
			const expected = expectedHint ?? (item && item.source === source ? item.revision : 0);
			const sentExpected = expected;
			expectedHint = undefined;
			try {
				const next = await request({
					message_id: messageId,
					index,
					source,
					checked: desired,
					expected_revision: sentExpected,
				});
				if (next.revision >= state.revision) state = next;
				if (liveDesired.get(id) !== desired) continue;
				dropLive(id);
				liveFailed.delete(id);
				notify();
				return;
			} catch (error) {
				if (liveDesired.get(id) !== desired) continue;
				const err = error as { status?: number; body?: Record<string, unknown>; reason?: unknown } | null;
				const code = err?.status;
				if (code === 409) {
					const body = (err?.body && typeof err.body === "object" ? err.body : err) as Record<string, unknown> | null | undefined;
					const reason = body?.reason ?? err?.reason;
					if (reason === "index") {
						dropLive(id);
						notify();
						void refresh();
						return;
					}
					if (reason === "source") {
						const nextSource = body?.source;
						const nextRev = body?.revision;
						if (typeof nextSource === "string" && /^[0-9a-f]{8}$/.test(nextSource) &&
							typeof nextRev === "number" && nextRev === sentExpected && immediateSourceRetries < 3) {
							immediateSourceRetries++;
							sourceHint = nextSource;
							expectedHint = sentExpected;
							continue;
						}
						// Never drop local intent on a source race; heal on a later attempt.
						scheduleBackoff(id);
						return;
					}
					// reason === "revision" or legacy 409 without reason.
					dropLive(id);
					liveFailed.add(id);
					notify();
					void refresh();
					return;
				}
				if (code === 404 || code === 408 || code === undefined || code >= 500) {
					scheduleBackoff(id);
					return;
				}
				dropLive(id);
				liveFailed.add(id);
				notify();
				void refresh();
				return;
			}
		}
	}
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
			if (status === "ready") kickLiveFlushes();
		}
	}
	function subscribe(listener: () => void, id?: string) {
		if (id) mounted.add(id);
		listeners.add(listener);
		if (listeners.size === 1 && status !== "unsupported") {
			void refresh();
			timer = setInterval(refresh, 1500);
		}
		kickLiveFlushes();
		return () => {
			listeners.delete(listener);
			if (id && mounted.delete(id) && status === "failed") notify();
			if (!listeners.size) {
				clearInterval(timer);
				clearLiveTimers();
			}
		};
	}
	function setMarkers(messageId: string, markers: Iterable<ChecklistMarker>, streaming = true) {
		// Marker hints supply source/initial only; they are never a precondition
		// for flushing and never cause local intent to be dropped.
		let relevant = false;
		for (const m of markers) {
			const id = itemId(m);
			const hadHint = lastMarkers.has(id);
			lastMarkers.set(id, m);
			if (liveDesired.has(id) && (!hadHint || !streaming)) {
				clearLiveTimer(id);
				nextRetryAt.set(id, 0);
				relevant = true;
			}
		}
		if (relevant) kickLiveFlushes(messageId);
	}
	async function toggle(m: ChecklistMarker) {
		if (status !== "ready") return;
		const id = itemId(m);
		lastMarkers.set(id, m);
		liveFailed.delete(id);
		liveAttempts.delete(id);
		nextRetryAt.set(id, 0);
		clearLiveTimer(id);
		const desired = !checked(m);
		liveDesired.set(id, desired);
		persisted[id] = { checked: desired, at: Date.now() };
		savePersisted();
		notify();
		const drain = flushLiveItem(id);
		// Settled callers awaiting toggle expect the write drain to complete;
		// streaming taps enqueue optimistically and drain without blocking UI.
		if (!m.streaming) await drain;
	}
	return {
		subscribe,
		setMarkers,
		toggle,
		checked,
		// Only the first mounted item reports an unavailable initial read.
		// It need not be occurrence zero (code, quotes or a virtualized page).
		status: (id?: string) => status === "failed" && id && mounted.values().next().value !== id ? "loading" : status,
		failed: (m: ChecklistMarker) => liveFailed.has(itemId(m)),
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
