import { useCallback, useId, useLayoutEffect, useMemo, useRef, useState } from "react";
import { revealRow, revealRowUpdate } from "../lib/stream-reveal";
import { cn } from "../lib/cn";
import { projectTurnTodos, todoPreview } from "../lib/inline-todos";
import { messageRuntime, useLocaleSnapshot } from "../store";
import type { TodoItem, TodoPhase, TranscriptEntry } from "../types";
import { InlineChevron } from "./condense-rows";
import { InlineMarkdown } from "./markdown";
import { Spinner } from "./spinner";

const statusKeys = {
	active: "relay.transcript.todos.active",
	paused: "relay.transcript.todos.paused",
	pending: "relay.transcript.todos.pending",
	done: "relay.transcript.todos.done",
	blocked: "relay.transcript.todos.blocked",
	dropped: "relay.transcript.todos.dropped",
} as const;

function Step({ item, focus, running, reveal, onPress }: {
	item: TodoItem;
	focus: boolean;
	running: boolean;
	reveal: (node: HTMLLIElement | null) => void;
	onPress: (button: HTMLButtonElement) => void;
}) {
	const { status } = item;
	const id = useId();
	const [open, setOpen] = useState(false);
	const row = useRef<HTMLLIElement>(null);
	const previous = useRef({ status, reason: item.reason, focus });
	useLayoutEffect(() => {
		if (!row.current) return;
		const before = previous.current;
		if (before.status !== status || before.reason !== item.reason || before.focus !== focus) {
			revealRowUpdate(row.current);
		} else reveal(row.current);
		previous.current = { status, reason: item.reason, focus };
	}, [status, item.reason, focus, reveal]);
	const spinning = focus && running;
	// The fallback wheel is a reading cue, not an agent selection. Only a
	// real start operation is announced as work in progress.
	const state = focus && !running ? "paused" : spinning && item.active ? "active" : status;
	return (
		<li ref={row} data-todo-status={status} data-todo-focus={focus ? spinning ? "live" : "paused" : undefined}>
			<button type="button" id={`${id}-step`} data-todo-anchor={id} aria-expanded={open} aria-controls={id}
				onClick={event => {
					onPress(event.currentTarget);
					setOpen(value => !value);
				}}
				className={cn("flex min-h-11 w-full min-w-0 items-start gap-2 rounded-md py-3 text-start text-body-sm hover:bg-surface active:bg-surface",
					status === "done" || status === "dropped" ? "text-ink-dim" : "text-ink")}>
				<span aria-hidden className={cn("flex h-[1lh] w-4 shrink-0 items-center justify-center",
					status === "blocked" ? "text-warning" : "text-ink-dim")}>
					{spinning ? <Spinner className="size-3.5 motion-reduce:animate-none" /> : (
						<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.5"
							strokeLinecap="round" strokeLinejoin="round" className="size-4">
							{!focus && <circle cx="8" cy="8" r="6.25" />}
							{status === "done" && <path d="m5 8 2 2 4-4" />}
							{status === "dropped" && <path d="M5 8h6" />}
							{status === "blocked" && <path d="M8 5v3m0 2.5v.1" />}
							{focus && <path d="M6 4v8m4-8v8" strokeWidth="2.5" />}
						</svg>
					)}
				</span>
				<span id={id} className={cn("min-w-0 flex-1", open ? "whitespace-pre-wrap [overflow-wrap:anywhere]" : "truncate")}>
					<span className="sr-only">{messageRuntime.t(statusKeys[state])} </span>
					<bdi className={status === "dropped" ? "line-through" : undefined}><InlineMarkdown text={item.text} /></bdi>
					{status === "blocked" && item.reason && (
						<span className={cn("text-ink-muted", open && "block")}>
							{!open && " — "}<bdi><InlineMarkdown text={item.reason} /></bdi>
						</span>
					)}
				</span>
				<InlineChevron open={open} className="h-[1lh] text-ink-dim" />
			</button>
		</li>
	);
}

function InlineTodos({ phases, live, running, open, onPress, onStepPress }: {
	phases: TodoPhase[];
	live: boolean;
	running: boolean;
	open: boolean;
	onPress: (button: HTMLButtonElement) => void;
	onStepPress: (button: HTMLButtonElement) => void;
}) {
	useLocaleSnapshot();
	const id = useId();
	const { focus, keep, hidden, closed, total } = useMemo(() => todoPreview(phases, live), [phases, live]);
	const progress = messageRuntime.t("relay.transcript.todos.progress", { closed, total });
	const control = {
		id: `${id}-toggle`,
		"aria-expanded": open,
		"aria-controls": id,
		onClick: (event: React.MouseEvent<HTMLButtonElement>) => onPress(event.currentTarget),
	};
	// The section owns the first fade. Later steps and status updates
	// use the transcript's one-shot opacity reveal instead. No
	// timers, height transitions, or effects on identical streaming repaints.
	const showing = live || open;
	const mounted = useRef(false);
	useLayoutEffect(() => {
		mounted.current = showing;
		return () => { mounted.current = false; };
	}, [showing]);
	const revealStep = useCallback((node: HTMLLIElement | null) => {
		if (mounted.current) revealRow(node);
	}, []);
	const preview = live && !open;
	return <>
		{!live && (
			<button type="button" data-todo-progress="" {...control}
				className="flex min-h-11 min-w-0 items-center gap-1.5 rounded-md px-2 text-start text-meta text-ink-muted tabular-nums hover:bg-surface active:bg-surface">
				<svg aria-hidden viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="2"
					className="size-3.5 shrink-0 -rotate-90">
					<circle cx="8" cy="8" r="6" className="opacity-30" />
					<circle cx="8" cy="8" r="6" pathLength="1" strokeDasharray={`${closed / total} 1`} />
				</svg>
				<span className="min-w-0 [overflow-wrap:anywhere]">{progress}</span>
				<InlineChevron open={open} />
			</button>
		)}
		{showing && (
			<section ref={revealRow} data-inline-todos={live ? "live" : "paused"} aria-label={progress}
				className="col-span-full min-w-0 px-2 py-1">
				{live && hidden > 0 && (
					<button type="button" {...control}
						className="flex min-h-11 items-center gap-1.5 rounded-md text-meta text-ink-muted hover:bg-surface active:bg-surface">
						<InlineChevron open={open} />
						{messageRuntime.t(open ? "relay.transcript.message.show_less" : "relay.transcript.message.show_more")}
						{!open && <span aria-hidden className="tabular-nums">+{hidden}</span>}
					</button>
				)}
				<div id={id}>
					{phases.map((phase, index) => {
						// Count duplicate titles BEFORE filtering. A departing preview row
						// must not give its key (or its spinner) to the next visible step.
						const counts = new Map<string, number>();
						const rows = phase.items.flatMap(item => {
							const ordinal = counts.get(item.text) ?? 0;
							counts.set(item.text, ordinal + 1);
							if (preview && !keep.has(item)) return [];
							const focused = focus.has(item);
							const key = JSON.stringify([item.text, ordinal]);
							return [<Step key={key} item={item} focus={focused} running={running} reveal={revealStep} onPress={onStepPress} />];
						});
						if (!rows.length) return null;
						return <div key={`${index}:${phase.name}`}>
							{!preview && phase.name !== "Todos" && (
								<div className="py-1 text-meta font-medium text-ink-muted [overflow-wrap:anywhere]"><bdi><InlineMarkdown text={phase.name} /></bdi></div>
							)}
							<ul>{rows}</ul>
						</div>;
					})}
				</div>
			</section>
		)}
	</>;
}

/** Expansion belongs to the turn, not to a work bar: a streaming segment can
 * be regrouped, moved by prose, or settled without expanding the audit rail. */
export function useInlineTodos({ entries, todos, complete, scope, live, blocked, onPress }: {
	entries: TranscriptEntry[];
	todos?: TodoPhase[];
	complete: boolean;
	scope: string;
	live: boolean;
	blocked: boolean;
	onPress: (button: HTMLButtonElement) => void;
}) {
	// Retain only committed lazy receipts, never snapshots from another conversation.
	const seen = useRef<{ scope: string; lazy: ReturnType<typeof projectTurnTodos>["lazy"] } | null>(null);
	const { plans, owner, lastUser, lazy } = useMemo(() => projectTurnTodos(
		todos ? entries : [], todos, complete, seen.current?.scope === scope ? seen.current.lazy : undefined,
	), [entries, todos, complete, scope]);
	useLayoutEffect(() => { seen.current = { scope, lazy }; }, [scope, lazy]);
	const [expanded, setExpanded] = useState(() => ({ scope, lastUser, keys: new Set<string>() }));
	if (expanded.scope !== scope || expanded.lastUser !== lastUser) {
		setExpanded({ scope, lastUser, keys: new Set() });
	}
	const receipts = new Map<string, React.ReactNode>();
	let current: React.ReactNode = null;
	for (const plan of plans) {
		const active = live && plan.owner === owner;
		const key = `${active ? "live" : "closed"}:${plan.owner}`;
		const view = <InlineTodos key={key} phases={plan.phases} live={active} running={active && !blocked}
			open={expanded.keys.has(key)} onStepPress={onPress} onPress={button => {
				onPress(button);
				setExpanded(prev => {
					const keys = new Set(prev.keys);
					if (keys.has(key)) keys.delete(key);
					else keys.add(key);
					return { ...prev, keys };
				});
			}} />;
		if (active) current = view;
		else receipts.set(plan.anchor, view);
	}
	return { current, receipts, expanded };
}
