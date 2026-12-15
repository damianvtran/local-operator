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

// An empty list is legal in a phase. A missing or cut list is not an
// empty list, and a title is an exact key, including outer whitespace.
function titles(value: unknown): string[] | null {
	const array = decode(value);
	return Array.isArray(array) && array.every(text => typeof text === "string") ? array : null;
}

// Local replay metadata, never a change to session.todos or its wire format.
interface ReplayItem extends TodoItem { resolvedAt?: number }
interface ReplayPhase extends TodoPhase { items: ReplayItem[] }

const pending = (text: string): TodoItem => ({ text, status: "pending", reason: "" });

/** Replay only complete, successful operations. A missing head or a capped
 * list is not evidence that a phase was empty or that the whole phase closed. */
function replay(previous: ReplayPhase[] | null, op: string, args: Args, nextResolution: () => number): ReplayPhase[] | null {
	const items = titles(args.items);
	if (op === "init") {
		const phases = decode(args.phases);
		if (args.phases !== undefined && !Array.isArray(phases)) return null;
		if (!Array.isArray(phases) || !phases.length) {
			return items?.length ? [{ name: IMPLICIT, items: items.map(pending) }] : null;
		}
		const groups: TodoPhase[] = [];
		for (const group of phases) {
			const texts = titles(group?.items);
			if (typeof group?.phase !== "string" || !texts) return null;
			groups.push({ name: group.phase, items: texts.map(pending) });
		}
		return groups.some(group => group.items.length) ? groups : null;
	}
	if (!previous || (args.phase !== undefined && typeof args.phase !== "string")) return null;
	const name = args.phase ?? "";
	const named = previous.find(group => group.name === (name || IMPLICIT));
	if (op === "add") {
		if (!items?.length) return null;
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
	const matched = new Set<ReplayItem>();
	if (op === "start") {
		if (!items?.length) return null;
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
	const reason = typeof args.reason === "string" ? args.reason.trim() : "";
	if (op === "block" && !reason) return null;
	if (!items?.length) {
		if (!name || !named || (args.items !== undefined && !items)) return null;
		for (const item of named.items) {
			if (item.status === "pending" || item.status === "blocked") matched.add(item);
		}
	} else {
		// Core matches a batch before applying it. Ambiguous scoped blockers
		// need private binding information that never belongs in a transcript.
		const scoped = op === "block" && /^\[(wake|monitor|ask):[A-Za-z0-9_-]+\](?:\s|$)/.test(reason);
		for (const text of items) {
			const matches = all.filter(t => t.text === text);
			if (!matches.length || (scoped && matches.length > 1)) return null;
			matched.add(matches.find(t => t.status !== status) ?? matches[0]);
		}
	}
	for (const item of matched) {
		if (item.status !== status) item.resolvedAt = status === "blocked" ? undefined : nextResolution();
		item.status = status;
		item.active = false;
		item.reason = status === "blocked" ? reason : "";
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

type LazyReceipts = Map<string, { owner: string; phases: TodoPhase[] }>;

export function projectTurnTodos(entries: readonly TranscriptEntry[], wire?: TodoPhase[], complete = true, seen?: LazyReceipts) {
	type Writer = { owner: string; anchor: string; mutation: string; phases: ReplayPhase[] | null };
	let owner: string | null = null;
	let lastUser: string | null = null;
	// Core permits add before init, but a paged tail has an unknown seed.
	let phases: ReplayPhase[] | null = complete ? [] : null;
	let resolution = 0;
	const nextResolution = () => ++resolution;
	let current: Writer | undefined;
	let latest: Writer | undefined;
	const writers: Writer[] = [];
	for (const entry of entries) {
		if (entry.kind === "user" || entry.kind === "steer") {
			// The store can already describe the next turn before its first
			// successful receipt. Never lend that snapshot to a lazy prior turn.
			latest = undefined;
			lastUser = rowKey(entry);
			owner = entry.kind === "user" ? lastUser : null;
			current = undefined;
			continue;
		}
		if (entry.terminal || entry.invocation_start) {
			if (entry.invocation_start) latest = undefined;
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
		phases = entry.details?.todo_phase_truncated ? null : replay(phases, op, args, nextResolution);
		if (!current) {
			current = { owner, anchor: rowKey(entry), mutation: rowKey(entry), phases };
			writers.push(current);
		} else {
			current.mutation = rowKey(entry);
			current.phases = phases;
		}
		latest = current;
	}
	const plans: TurnPlan[] = [];
	const lazy: LazyReceipts = new Map();
	for (const writer of writers) {
		const { owner, anchor, mutation } = writer;
		let snapshot = writer.phases;
		if (!snapshot) {
			// Only a receipt observed while this exact writer owned the store
			// can survive a new send. Forget calls no longer in the transcript.
			const prior = seen?.get(mutation);
			snapshot = writer === latest && wire?.length ? wire : prior?.owner === owner ? prior.phases : null;
			if (snapshot) lazy.set(mutation, { owner, phases: snapshot });
		} else if (writer === latest && wire?.length && samePlan(snapshot, wire)) {
			// Take status and selection from the store, but keep the order
			// of successful resolutions on their exact replay occurrences.
			snapshot.forEach((group, i) => {
				group.items = group.items.map((item, j) => {
					const actual = wire[i].items[j];
					return item.resolvedAt && item.status === actual.status ? { ...actual, resolvedAt: item.resolvedAt } : actual;
				});
			});
		}
		if (snapshot?.some(group => group.items.length)) plans.push({ owner, anchor, phases: snapshot });
	}
	return { plans, owner, lastUser, lazy };
}

export function todoPreview(phases: TodoPhase[], live: boolean) {
	const all = phases.flatMap(group => group.items);
	const open = all.filter(t => t.status === "pending");
	const focus = new Set(open.filter(t => t.active === true));
	if (live && !focus.size && open.length) focus.add(open[0]);
	// Keep all focused states for Show more, but even parallel work must
	// share the six preview slots. With no chronology, use reverse plan order.
	const blockers = all.filter(t => t.status === "blocked");
	const keep = new Set<TodoItem>();
	const closed: ReplayItem[] = all.filter(t => t.status === "done" || t.status === "dropped").reverse();
	closed.sort((a, b) => (b.resolvedAt ?? 0) - (a.resolvedAt ?? 0));
	for (const item of [...focus, ...blockers, ...closed.slice(0, 2), ...open, ...closed]) {
		if (keep.size >= 6) break;
		keep.add(item);
	}
	return { focus, keep, hidden: all.length - keep.size, closed: closed.length, total: all.length };
}
