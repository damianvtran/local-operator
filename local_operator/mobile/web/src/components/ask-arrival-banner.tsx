/**
 * The arrival banner: one card at the top of the screen that says a question
 * arrived, without taking the screen (design spec §1; operator ruling
 * 2026-12-17, "show a banner and a count"). The app's banner, drawn for the page.
 *
 * WHAT IT NEVER DOES. It never opens the sheet, never takes keyboard focus (it
 * holds no text input and nothing here calls `focus()`), and never covers more
 * than its own card: the wrapper ignores pointers outside it, so a thumb beside
 * the card reaches the screen. Closing it loses nothing — the ask keeps its
 * place in the count.
 *
 * LARGE TEXT. The card WRAPS rather than switching on a measured scale: past
 * roughly 200 % the one-row card (title, question, Answer) leaves the words a
 * sliver, so Answer drops under the text on its own full-width row.
 *
 * Pure presentation: the cue and the two actions come in; the timer, the
 * announcement and the navigation are the host's (`ask-arrival-host.tsx`).
 */
import { useRef } from "react";
import { messageRuntime } from "../store";
import type { ArrivalCue } from "../lib/ask-foreground";
import { Button } from "./ui/button";

/** A swipe up of at least this far closes the banner: a flick, not a graze. */
const SWIPE_UP_PX = 32;

/** The first line. A question raised in the conversation already on screen needs
 *  no name ("New question from <the chat you are in>" says where you already
 *  are); a merged cue keeps `many_same`, which has no unnamed form. */
export function bannerTitle(cue: ArrivalCue): string {
	const t = messageRuntime.t.bind(messageRuntime);
	if (cue.titleKey === "many_mixed") return t("relay.asks.arrival.many_mixed", { count: cue.count });
	if (cue.titleKey === "many_same" && cue.sessionName !== null) {
		return t("relay.asks.arrival.many_same", { count: cue.count, name: cue.sessionName });
	}
	return cue.sessionName === null || cue.sameConversation
		? t("relay.asks.arrival.one_unnamed")
		: t("relay.asks.arrival.one", { name: cue.sessionName });
}

/** The screen reader's one reading: Urgent first (it changes how fast to act),
 *  then the title, then the question. */
export function bannerAnnouncement(cue: ArrivalCue): string {
	const line = messageRuntime.t("relay.asks.arrival.announce", {
		title: bannerTitle(cue),
		question: cue.question,
	});
	return cue.urgent ? `${messageRuntime.t("relay.asks.arrival.urgent")}. ${line}` : line;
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
	return (
		<div
			data-testid="ask-arrival"
			className="pointer-events-none fixed inset-x-0 top-0 z-40 mx-auto w-full max-w-[var(--lo-column-max,28rem)] px-3 pt-[calc(env(safe-area-inset-top)+0.5rem)]"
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
				<div className="min-w-[8rem] flex-1">
					<p className="flex flex-wrap items-center gap-x-2 text-body-sm font-semibold text-ink">
						<span className="wrap-anywhere">{bannerTitle(cue)}</span>
						{cue.urgent ? (
							<span className="rounded-sm bg-danger-wash px-1.5 text-meta font-medium text-danger">
								{messageRuntime.t("relay.asks.arrival.urgent")}
							</span>
						) : null}
					</p>
					{cue.question ? (
						<p className="truncate text-body-sm text-ink-muted" title={cue.question}>
							{cue.question}
						</p>
					) : null}
				</div>
				<Button variant="primary" onClick={onAnswer} className="shrink-0">
					{messageRuntime.t("relay.asks.arrival.answer")}
				</Button>
				<button
					type="button"
					aria-label={messageRuntime.t("relay.asks.arrival.close")}
					onClick={onClose}
					className="flex size-11 shrink-0 items-center justify-center rounded-md text-ink-muted active:bg-surface"
				>
					<span aria-hidden>×</span>
				</button>
			</div>
		</div>
	);
}
