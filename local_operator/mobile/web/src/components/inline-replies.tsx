import { createContext, useCallback, useContext, useId, useLayoutEffect, useState, type ReactNode } from "react";
import type { ReplyCard, ReplyField } from "../inline-ui-parts";
import { isolate } from "../lib/bidi";
import { cn } from "../lib/cn";
import { messageRuntime } from "../store";
import { Chip } from "./ui/chip";
import { Sheet } from "./ui/sheet";
import { InlineMarkdown, inlinePlainText } from "./markdown";

// A reprojected part is a new JS object. Keep answers on the semantic slot,
// not on DOM mounts, and never carry them into a replacement question.
export function replyKey(messageId: string, slot: number, card: ReplyCard) {
	return JSON.stringify([messageId, slot, card]);
}

type Cards = Map<string, ReplyCard>;
type Values = Record<number, string | string[]>;
type Target = { key: string; index: number; mode: "text" | "prompt" | "review" };
type SheetState = { values: Values; sent?: number };

export function formatReply(card: Extract<ReplyCard, { type: "preferences" }>, values: Values) {
	// The composer previews precisely the visible answers, in field order. This
	// text is the composed reply payload, so it keeps the author's RAW strings
	// (the stored option value is raw too) — display parsing never rewrites what
	// is sent.
	const lines: string[] = [];
	card.fields.forEach((field, i) => {
		const raw = values[i];
		const value = Array.isArray(raw) ? raw.map(item => item.trim()).join(", ") : raw?.trim();
		if (value) lines.push(`- ${field.label.trim()}: ${value}`);
	});
	return lines.length ? `${card.title.trim()}:\n${lines.join("\n")}` : "";
}

function useReplies(blocked: boolean) {
	const [cards, setCards] = useState<Cards>(new Map());
	const [sheets, setSheets] = useState(new Map<string, SheetState>());
	// Seed visible defaults exactly once. Clearing a choice or text is itself
	// an answer; a repaint, disclosure or history replay must not undo it.
	const publish = useCallback((next: Cards) => {
		setCards(next);
		setSheets(prev => {
			let result = prev;
			for (const [key, card] of next) {
				if (card.type !== "preferences" || result.has(key)) continue;
				const values: Values = {};
				card.fields.forEach((field, index) => {
					if (field.default !== undefined) values[index] = field.default;
				});
				if (result === prev) result = new Map(prev);
				result.set(key, { values });
			}
			return result;
		});
	}, []);
	const [target, setTarget] = useState<Target | null>(null);
	const [busy, setBusy] = useState(false);
	const [open, setOpen] = useState(false);
	const card = target && cards.get(target.key);
	useLayoutEffect(() => {
		// A retraction or a real decision preempts the composer before paint.
		// The in-session answers remain available when the user reopens it.
		if (blocked || !cards.size) setOpen(false);
		if (blocked || !card) setTarget(null);
	}, [blocked, card, cards.size]);
	function write(key: string, i: number, value: string | string[]) {
		setSheets(prev => new Map(prev).set(key, {
			...prev.get(key), values: { ...prev.get(key)?.values, [i]: value },
		}));
	}
	function stage(next: Target) {
		if (busy || blocked || !cards.has(next.key)) return;
		setOpen(false);
		setTarget(next);
	}
	function compose(active: Target, source: ReplyCard) {
		const { key, index, mode } = active;
		const values = sheets.get(key)?.values ?? {};
		const field = source.type === "preferences" ? source.fields[index] : undefined;
		const item = source.type === "actions" ? source.items[index] : undefined;
		const prompt = item && "prompt" in item ? item.prompt.trim() : "";
		const formatted = source.type === "preferences" ? formatReply(source, values) : "";
		return {
			target: active,
			title: messageRuntime.t("relay.composer.inline_reply.replying_to", {
				label: isolate(inlinePlainText(field?.label ?? item?.label ?? source.title)),
			}),
			placeholder: field?.kind === "text" ? field.placeholder || messageRuntime.t("relay.composer.inline_reply.optional") : undefined,
			text: mode === "review" ? formatted : String(values[index] ?? prompt),
			canReview: !!formatted,
			change: (text: string) => { if (mode !== "review") write(key, index, text); },
			review: () => stage({ key, index: -1, mode: "review" }),
			close: () => setTarget(current => current === active ? null : current),
			accepted: () => {
				setSheets(prev => new Map(prev).set(key, { values: prev.get(key)?.values ?? {}, sent: index }));
				setTarget(current => current === active ? null : current);
			},
		};
	}
	const reply = !blocked && target && card ? compose(target, card) : null;
	const outstanding = [...cards].reverse().filter(([key, source]) => sheets.get(key)?.sent === undefined &&
		(source.type === "preferences" || source.items.some(item => "prompt" in item)));
	// Only a gate, disconnect or retraction hides a still-owned target. An
	// explicit close (including Escape) or delivery clears the target itself.
	const preempted = !!target && !reply;
	return { blocked, busy, setBusy, sheets, write, stage, reply, preempted, publish, open, setOpen, outstanding };
}

const Replies = createContext<ReturnType<typeof useReplies> | null>(null);
// Transcript publishes even the loaded pages outside its render window. It
// must not itself subscribe to every keystroke or every choice in a sheet.
const Publish = createContext<((cards: Cards) => void) | null>(null);
export const usePublishReplies = () => useContext(Publish);
export const useComposerReplies = () => useContext(Replies);

export function ReplyHost({ blocked, children }: { blocked: boolean; children: ReactNode }) {
	const model = useReplies(blocked);
	return <Publish.Provider value={model.publish}><Replies.Provider value={model}>
		{children}
		<Sheet open={model.open && !blocked} onClose={() => model.setOpen(false)}
			title={messageRuntime.t("relay.composer.inline_reply.cards", { count: model.outstanding.length })}>
			<div className="flex min-w-0 flex-col gap-3">
				{model.outstanding.map(([key, card]) => <ReplyPanel key={key} source={key} card={card} />)}
			</div>
		</Sheet>
	</Replies.Provider></Publish.Provider>;
}

export function ReplyDock() {
	const model = useContext(Replies);
	if (!model || model.blocked || !model.outstanding.length) return null;
	return <Chip className="ms-3 my-1.5 shrink-0 self-start" selected={!!model.reply} aria-haspopup="dialog"
		onClick={() => model.setOpen(true)}>
		{messageRuntime.t("relay.composer.inline_reply.cards", { count: model.outstanding.length })}
	</Chip>;
}

function Choice({ kind, index, selected, disabled, tabIndex, onPick, children }: {
	kind: "prompt" | "single" | "multi"; index: number; selected: boolean; disabled: boolean; tabIndex?: number; onPick: () => void; children: ReactNode;
}) {
	const role = kind === "single" ? "radio" : kind === "multi" ? "checkbox" : undefined;
	return <button type="button" role={role} aria-checked={role ? selected : undefined} disabled={disabled} tabIndex={tabIndex} onClick={onPick}
		className={cn("flex min-h-11 min-w-0 max-w-full grow items-center gap-2 rounded-sm border px-2 py-1.5 text-start wrap-anywhere focus-visible:outline-accent",
			selected ? "border-accent bg-accent-wash text-ink" : "border-control bg-sunken text-ink-muted active:bg-elevated")}>
		<span aria-hidden className={cn("text-meta tabular-nums", selected ? "text-accent" : "text-ink-dim")}>{index + 1}</span>
		<span className="min-w-0 flex-1">{children}</span>
		{kind === "prompt" ? <span aria-hidden className="text-accent rtl:rotate-180">→</span> :
			<span aria-hidden className={cn("flex size-4 shrink-0 items-center justify-center border text-meta",
				kind === "single" ? "rounded-full" : "rounded-xs",
				selected ? "border-accent bg-accent text-on-accent" : "border-control")}>
				{selected ? kind === "single" ? <span className="size-1.5 rounded-full bg-on-accent" /> : "✓" : null}
			</span>}
	</button>;
}

function Field({ source, field, index, value, disabled }: {
	source: string; field: ReplyField; index: number; value?: string | string[]; disabled: boolean;
}) {
	const model = useContext(Replies);
	const multi = field.kind === "multi";
	const picked = Array.isArray(value) ? value : [];
	// Re-activating a radio clears it. Keep that option as the single tab stop
	// so Shift+Tab can still leave the group after a keyboard clear.
	const [clearedIndex, setClearedIndex] = useState(0);
	if (field.kind === "text") return <button type="button" disabled={disabled}
		onClick={() => model?.stage({ key: source, mode: "text", index })}
		className="flex min-h-11 w-full items-center gap-2 rounded-sm border border-control bg-sunken px-2 py-1.5 text-start active:bg-elevated focus-visible:outline-accent">
		<bdi className="font-medium"><InlineMarkdown text={field.label} links={false} /></bdi>
		<bdi className="min-w-0 flex-1 text-end text-ink-muted">{value || messageRuntime.t("relay.composer.inline_reply.optional")}</bdi>
		<span aria-hidden className="text-accent">✎</span>
	</button>;
	return <fieldset className="min-w-0" role={multi ? "group" : "radiogroup"} aria-label={inlinePlainText(field.label)}
		onKeyDown={multi || disabled ? undefined : event => {
			if (event.target !== document.activeElement || !(event.target instanceof HTMLButtonElement) ||
				event.nativeEvent.isComposing || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
			const { key } = event;
			const horizontal = key === "ArrowLeft" || key === "ArrowRight";
			if (!horizontal && key !== "ArrowUp" && key !== "ArrowDown") return;
			const radios = Array.from(event.currentTarget.querySelectorAll<HTMLButtonElement>('[role="radio"]'));
			const current = radios.indexOf(event.target);
			if (current < 0) return;
			event.preventDefault();
			const rtl = horizontal && getComputedStyle(event.currentTarget).direction === "rtl";
			const forward = key === "ArrowDown" || key === "ArrowRight";
			const next = (current + (forward !== rtl ? 1 : -1) + radios.length) % radios.length;
			model?.write(source, index, field.options[next]);
			radios[next].focus();
		}}>
		<legend className="mb-1.5 max-w-full font-medium"><bdi><InlineMarkdown text={field.label} /></bdi>{" "}
			<span className="text-meta font-normal text-ink-muted">{multi ? messageRuntime.t("relay.asks.card.choose_any") : messageRuntime.t("relay.composer.inline_reply.choose_one")}</span>
		</legend>
		<div className="flex flex-wrap gap-1.5">
			{field.options.map((option, i) => {
				const selected = multi ? picked.includes(option) : value === option;
				return <Choice kind={field.kind} key={option} index={i} selected={selected} disabled={disabled}
					tabIndex={multi ? undefined : !disabled && (selected || (!value && i === clearedIndex)) ? 0 : -1}
					onPick={() => {
						if (!multi && selected) setClearedIndex(i);
						model?.write(source, index, multi
							? selected ? picked.filter(item => item !== option) : [...picked, option]
							: selected ? "" : option);
					}}><bdi><InlineMarkdown text={option} links={false} /></bdi></Choice>;
			})}
		</div>
	</fieldset>;
}

export function ReplyPanel({ source, card }: { source: string; card: ReplyCard }) {
	const model = useContext(Replies);
	const titleId = useId();
	const [collapsed, setCollapsed] = useState(false);
	const sheet = model?.sheets.get(source);
	const disabled = !model || model.blocked || model.busy;
	const active = model?.reply?.target;
	const sent = sheet?.sent !== undefined;
	return <section data-inline-card={card.type} aria-labelledby={titleId}
		className="flex min-w-0 flex-col gap-2 rounded-md bg-surface px-2.5 pb-2.5 text-start text-body-sm wrap-anywhere text-ink">
		<button type="button" className="flex min-h-11 items-center gap-2 text-start focus-visible:outline-accent"
			aria-expanded={!collapsed} onClick={() => {
				if (!collapsed && active?.key === source) model?.reply?.close();
				setCollapsed(!collapsed);
			}}>
			<bdi id={titleId} className="min-w-0 flex-1 text-body font-medium"><InlineMarkdown text={card.title} links={false} /></bdi>
			{sent ? <span className="text-meta text-accent">{messageRuntime.t("relay.composer.inline_reply.sent")}</span> : null}
			<span aria-hidden className="text-ink-muted">{collapsed ? "▾" : "▴"}</span>
		</button>
		{!collapsed && <>
			{card.description && <bdi className="text-ink-muted"><InlineMarkdown text={card.description} /></bdi>}
			{card.type === "actions" ? card.items.map((item, index) => {
				// A prompt action sits inside the Choice button (no nested links); a
				// desktop-target row is non-interactive and keeps real safe anchors.
				const label = (links: boolean) => <>
					<bdi><InlineMarkdown text={item.label} links={links} /></bdi>
					{item.description && <bdi className="block text-meta text-ink-muted"><InlineMarkdown text={item.description} links={links} /></bdi>}
				</>;
				if ("target" in item) return <div key={index} className="text-ink-muted">{label(true)}{" "}· {messageRuntime.t("relay.composer.inline_reply.desktop")}</div>;
				return <Choice kind="prompt" key={index} index={index} disabled={disabled || sent}
					selected={sheet?.sent === index || (active?.key === source && active.index === index)}
					onPick={() => model?.stage({ key: source, mode: "prompt", index })}>{label(false)}</Choice>;
			}) : <>
				{card.fields.map((field, i) => <Field key={field.id} source={source} index={i} field={field}
					value={sheet?.values[i]} disabled={disabled || sent} />)}
				{!sent && <button type="button" className="min-h-11 rounded-sm bg-accent-wash px-2 font-medium text-accent disabled:bg-sunken disabled:text-ink-dim focus-visible:outline-accent"
					disabled={disabled || !formatReply(card, sheet?.values ?? {})}
					onClick={() => model?.stage({ key: source, index: -1, mode: "review" })}>
					{messageRuntime.t("relay.composer.inline_reply.review")}
				</button>}
			</>}
		</>}
	</section>;
}
