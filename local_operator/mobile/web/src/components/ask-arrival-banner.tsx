/**
 * The arrival banner: one card at the top of the screen that says a question
 * arrived, without taking the screen (design spec §1; operator ruling
 * 2026-12-17, "show a banner and a count"). The app's banner, drawn for the page.
 *
 * WHAT IT NEVER DOES. It never opens the sheet, never takes keyboard focus (it
 * holds no text input and nothing here calls `focus()`), and never covers more
 * than its own card: the wrapper ignores pointers outside it, so a thumb beside
 * the card reaches the screen. Closing it loses nothing — the ask keeps its
 * place in the count. An open sheet covers it (z-40 under the sheet's z-50, and
 * the sheet makes its siblings inert): a sheet is the answer surface already.
 *
 * LARGE TEXT. Past `LARGE_TEXT_SCALE` the one-row card (title, question, Answer)
 * leaves the words a sliver, so it STACKS as the app's does: the title wraps in
 * full with the close button on its row, the question gets two lines, and Answer
 * takes its own full-width row. The Urgent tag wraps under the title.
 *
 * KEYBOARD UP. The card sits at the top of the VISIBLE viewport
 * (`useVisualViewportTop`), not the layout one, so it is on screen while the
 * reader types.
 *
 * Pure presentation: the cue and the two actions come in; the timer, the
 * announcement and the navigation are the host's (`ask-arrival-host.tsx`).
 */
import { useRef } from "react";
import { messageRuntime } from "../store";
import type { ArrivalCue } from "../lib/ask-foreground";
import { useLargeText } from "../lib/large-text";
import { useVisualViewportTop } from "../lib/use-visual-viewport-top";
import { Button } from "./ui/button";

/** A swipe up of at least this far closes the banner: a flick, not a graze. */
const SWIPE_UP_PX = 32;

/** The first line. A question raised in the conversation already on screen needs
 *  no name ("New question from <the chat you are in>" says where you already
 *  are). A merged cue is `many_same` only while it has a name to carry: without
 *  one it reads as the mixed form rather than falling through to "New question",
 *  which would say one where there are several. */
export function bannerTitle(cue: ArrivalCue): string {
	const t = messageRuntime.t.bind(messageRuntime);
	if (cue.titleKey !== "one") {
		if (cue.titleKey === "many_same" && cue.sessionName !== null) {
			return t("relay.asks.arrival.many_same", { count: cue.count, name: cue.sessionName });
		}
		return t("relay.asks.arrival.many_mixed", { count: cue.count });
	}
	return cue.sessionName === null || cue.sameConversation
		? t("relay.asks.arrival.one_unnamed")
		: t("relay.asks.arrival.one", { name: cue.sessionName });
}

/** The screen reader's one reading: Urgent first (it changes how fast to act),
 *  then the title, then the question. Every join goes through the catalogue's own
 *  `{title}. {question}` template, so a locale that spells its sentence break
 *  differently does so in one place; an empty question leaves the title alone
 *  rather than a dangling break. */
export function bannerAnnouncement(cue: ArrivalCue): string {
	const join = (title: string, question: string): string =>
		question.trim() === "" ? title : messageRuntime.t("relay.asks.arrival.announce", { title, question });
	const title = cue.urgent ? join(messageRuntime.t("relay.asks.arrival.urgent"), bannerTitle(cue)) : bannerTitle(cue);
	return join(title, cue.question);
}

export function AskArrivalBanner({
	cue,
	onAnswer,
	onClose,
}: {
	cue: ArrivalCue;
	onAnswer: () => void;
	onClose: () => void;
}) {
	const origin = useRef<{ x: number; y: number } | null>(null);
	const stacked = useLargeText();
	const top = useVisualViewportTop();
	const close = (
		<button
			type="button"
			aria-label={messageRuntime.t("relay.asks.arrival.close")}
			onClick={onClose}
			className="flex size-11 shrink-0 items-center justify-center rounded-md text-ink-muted active:bg-surface"
		>
			<span aria-hidden>×</span>
		</button>
	);
	const title = (
		<p className="flex min-w-0 flex-1 flex-wrap items-center gap-x-2 text-body-sm font-semibold text-ink">
			<span className="wrap-anywhere">{bannerTitle(cue)}</span>
			{cue.urgent ? (
				<span className="rounded-sm bg-accent-wash px-1.5 text-meta font-medium text-accent">
					{messageRuntime.t("relay.asks.arrival.urgent")}
				</span>
			) : null}
		</p>
	);
	const question = cue.question ? (
		<p className={stacked ? "line-clamp-2 text-body-sm text-ink-muted" : "truncate text-body-sm text-ink-muted"} title={cue.question}>
			{cue.question}
		</p>
	) : null;
	return (
		<div
			data-testid="ask-arrival"
			data-stacked={stacked ? "" : undefined}
			style={{ top: `${top}px` }}
			className="pointer-events-none fixed inset-x-0 z-40 mx-auto w-full max-w-[var(--lo-column-max,28rem)] px-3 pt-[calc(env(safe-area-inset-top)+0.5rem)]"
		>
			<div
				className="lo-snack pointer-events-auto flex min-h-16 touch-none flex-wrap items-center gap-x-2 gap-y-1 rounded-lg border-s-[3px] border-accent bg-elevated py-2 ps-3 pe-1 shadow-overlay"
				onPointerDown={(event) => {
					origin.current = { x: event.clientX, y: event.clientY };
				}}
				onPointerUp={(event) => {
					const start = origin.current;
					origin.current = null;
					if (start && start.y - event.clientY > SWIPE_UP_PX && Math.abs(event.clientX - start.x) < 64) {
						onClose();
					}
				}}
			>
				{stacked ? (
					<>
						<div className="flex w-full items-start gap-1">
							{title}
							{close}
						</div>
						<div className="w-full min-w-0">{question}</div>
						<Button variant="primary" onClick={onAnswer} className="w-full">
							{messageRuntime.t("relay.asks.arrival.answer")}
						</Button>
					</>
				) : (
					<>
						<div className="min-w-[8rem] flex-1">
							{title}
							{question}
						</div>
						<Button variant="primary" onClick={onAnswer} className="shrink-0">
							{messageRuntime.t("relay.asks.arrival.answer")}
						</Button>
						{close}
					</>
				)}
			</div>
		</div>
	);
}
