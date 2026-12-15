import type { TodoItem, TodoPhase, TranscriptEntry } from "../types";
import { rowKey } from "./condense-records";

const IMPLICIT = "Todos";
const MUTATIONS = new Set(["init", "add", "start", "done", "block", "drop"]);
type Args = Record<string, unknown>;

// The argument bag can itself be JSON. Relay also keeps array-valued fields
// as individually capped JSON strings. Never parse repr or localized output.
function decode(value: unknown): unknown {
	if (typeof value !== "string") return value;
	try { return JSON.parse(value); } catch { return null; }
}

function titles(value: unknown): string[] {
	const array = decode(value);
	return Array.isArray(array) && array.every(text => typeof text === "string" && text.trim())
		? array.map((text: string) => text.trim()) : [];
}

const pending = (text: string): TodoItem => ({ text, status: "pending", reason: "" });

/** Replay only complete, successful operations. A missing head or a capped
 * list is not evidence that a phase was empty or that the whole phase closed. */
function replay(previous: TodoPhase[] | null, op: string, args: Args): TodoPhase[] | null {
	const items = titles(args.items);
	if (op === "init") {
		const phases = decode(args.phases);
		if (!Array.isArray(phases) || !phases.length) {
			return items.length ? [{ name: IMPLICIT, items: items.map(pending) }] : null;
		}
		const groups: TodoPhase[] = [];
		for (const group of phases) {
			const texts = titles(group?.items);
			if (typeof group?.phase !== "string" || !texts.length) return null;
			groups.push({ name: group.phase.trim(), items: texts.map(pending) });
		}
		return groups;
	}
	if (!previous) return null;
	const name = typeof args.phase === "string" ? args.phase.trim() : "";
	const named = previous.find(group => group.name === (name || IMPLICIT));
	if (op === "add") {
		if (!items.length) return null;
		const group = named ?? { name: name || IMPLICIT, items: [] };
		if (!named) previous.push(group);
		const open = new Set(group.items.filter(t => t.status === "pending").map(t => t.text));
		for (const text of items) {
			if (!open.has(text)) group.items.push(pending(text));
			open.add(text);
		}
		return previous;
	}
	const all = previous.flatMap(group => group.items);
	const matched = new Set<TodoItem>();
	if (op === "start") {
		if (!items.length) return null;
		const scope = name ? named?.items ?? [] : all;
		for (const text of items) {
			const matches = scope.filter(t => t.status === "pending" && t.text === text);
			if (matches.length !== 1) return null;
			matched.add(matches[0]);
		}
		// A phase limits matching, not replacement: selection is session-wide.
		for (const item of all) item.active = matched.has(item);
		return previous;
	}
	const status = op === "drop" ? "dropped" : op === "block" ? "blocked" : "done";
	if (!items.length) {
		const raw = decode(args.items);
		if (!name || !named || (args.items != null && !(Array.isArray(raw) && !raw.length))) return null;
		for (const item of named.items) {
			if (item.status === "pending" || item.status === "blocked") matched.add(item);
		}
	} else {
		// Core matches a batch before applying it. Ambiguous scoped blockers
		// need private binding information that never belongs in a transcript.
		for (const text of items) {
			const matches = all.filter(t => t.text === text);
			if (!matches.length || (op === "block" && matches.length > 1)) return null;
			matched.add(matches.find(t => t.status !== status) ?? matches[0]);
		}
	}
	for (const item of matched) {
		item.status = status;
		item.active = false;
		item.reason = status === "blocked" && typeof args.reason === "string" ? args.reason.trim() : "";
	}
	return previous;
}

export type TurnPlan = { owner: string; anchor: string; phases: TodoPhase[] };

/** Only the most recent writer can use session.todos. When replay is possible
 * verify the ENTIRE ordered shape before preferring that snapshot: an init can
 * reach the store before its tool settles, even with some titles in common. */
function samePlan(a: TodoPhase[], b: TodoPhase[]) {
	return a.length === b.length && a.every((phase, i) => phase.name === b[i].name &&
		phase.items.length === b[i].items.length && phase.items.every((item, j) => item.text === b[i].items[j].text));
}

export function projectTurnTodos(entries: readonly TranscriptEntry[], wire?: TodoPhase[]) {
	type Writer = { owner: string; anchor: string; phases: TodoPhase[] | null };
	let owner: string | null = null;
	let lastUser: string | null = null;
	let phases: TodoPhase[] | null = null;
	let current: Writer | undefined;
	let latest: Writer | undefined;
	const writers: Writer[] = [];
	for (const entry of entries) {
		if (entry.kind === "user" || entry.kind === "steer") {
			lastUser = rowKey(entry);
			owner = entry.kind === "user" ? lastUser : null;
			current = undefined;
			continue;
		}
		if (entry.terminal || entry.invocation_start) {
			owner = null;
			current = undefined;
		}
		if (entry.kind !== "tool") continue;
		if (current) current.anchor = rowKey(entry);
		if (entry.tool_name !== "todo" || entry.details?.__fault || entry.details?.user_run) continue;
		const args = decode(entry.details?.args) as Args | null;
		const op = args?.op;
		if (!args || typeof op !== "string" || !MUTATIONS.has(op)) continue;
		if (entry.tool_state !== "done" || entry.error) {
			// Failed partial batches can have changed a subset. Only the store
			// can describe it; do not turn an error into a new writer.
			if ((entry.tool_state === "failed" || entry.error) && ["block", "done", "drop"].includes(op)) {
				phases = null;
				if (current) current.phases = null;
			}
			continue;
		}
		if (!owner) {
			latest = undefined;
			phases = null;
			continue;
		}
		if (!current && phases && op !== "init") {
			// Copy at the turn boundary only, never per receipt or on the wire.
			phases = phases.map(group => ({ ...group, items: group.items.map(item => ({ ...item })) }));
		}
		phases = replay(phases, op, args);
		if (!current) {
			current = { owner, anchor: rowKey(entry), phases };
			writers.push(current);
		} else current.phases = phases;
		latest = current;
	}
	const plans: TurnPlan[] = [];
	for (const writer of writers) {
		const snapshot = writer === latest && wire?.length && (!writer.phases || samePlan(writer.phases, wire))
			? wire : writer.phases;
		if (snapshot?.some(group => group.items.length)) plans.push({ ...writer, phases: snapshot });
	}
	return { plans, owner, lastUser };
}

export function todoPreview(phases: TodoPhase[], live: boolean) {
	const all = phases.flatMap(group => group.items);
	const open = all.filter(t => t.status === "pending");
	const focus = new Set(open.filter(t => t.active === true));
	if (live && !focus.size && open.length) focus.add(open[0]);
	// A long queue of blockers must not take over the conversation. Preserve
	// parallel work and at least one blocker, with the rest under Show more.
	const blockers = all.filter(t => t.status === "blocked");
	const keep = new Set([...focus, ...blockers.slice(0, Math.max(1, 6 - focus.size))]);
	const closed = all.filter(t => t.status === "done" || t.status === "dropped").reverse();
	for (const item of [...closed.slice(0, 2), ...open, ...closed]) {
		if (keep.size >= 6) break;
		keep.add(item);
	}
	return { focus, keep, hidden: all.length - keep.size, closed: closed.length, total: all.length };
}
