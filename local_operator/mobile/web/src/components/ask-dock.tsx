/**
 * Ask dock — the MINIMIZED ask affordance (design §5.0, R7).
 *
 * ONE LINE, ABOVE THE COMPOSER, and it is the *minimized* half of the two-state
 * model the design fixes for every surface: an ask is either MINIMIZED (this
 * chip, no answer surface mounted) or EXPANDED (the asks sheet, which is the
 * answer surface).
 *
 * A CHIP, NOT A STRIP (design round 1, D1). The first version was a full-bleed
 * tinted row: the wash spanned x=0..390 with no radius and no inset, 1.20:1
 * against the canvas — read as a banner, which §5.0 names as the thing this must
 * NOT be ("a chip … not a modal, a toast or a banner"), and it was the only
 * edge-to-edge tint in a composer stack whose siblings (`pending-card.tsx`, the
 * working line) are either inset-and-rounded or canvas-backed. It now wears the
 * approval card's own shape — inset, rounded, accent-bordered, wash-backed — so
 * the two things that can sit in this slot read as the same kind of object.
 *
 * WHAT IT SAYS, AND WHAT IT MUST NOT SAY. The count is the number of QUESTIONS
 * still waiting across this session's outstanding asks — the number the user can
 * act on — followed by the head ask's own question, truncated. It never says
 * "needs you" and never carries danger ink: the agent keeps working while an ask
 * is queued (§5's header rule), so an outstanding ask is not a run held hostage
 * the way an approval is.
 *
 * THE NAMED ASK IS THE ONE THE SHEET LEADS WITH. The preview comes from
 * `dockAsk` (the oldest open ask, or the first answerable timeout when nothing
 * is open) and `AsksSheet` orders its rows the same way, because a thumb that
 * taps a chip reading "Which sequencing…" and lands on a different question has
 * been told one thing and shown another (UX round 1, U8).
 *
 * ABSENT AT ZERO. The bar is not rendered (never rendered empty, never a zero
 * badge), so its presence is itself the statement.
 */
import { useId } from "react";
import { cn } from "../lib/cn";
import { dockAsk, outstandingAsks, questionTally, waitingCount } from "../lib/asks";
import { messageRuntime } from "../store";
import type { PendingAsk } from "../types";

export function AskDock({
	rows,
	onOpen,
	compact = false,
	stale = false,
}: {
	rows: PendingAsk[] | undefined | null;
	/** Summon the asks sheet — the answer surface. */
	onOpen: () => void;
	/** The session tray's short form (operator finding B): the visible text is
	    `relay.chrome.session.tray.questions` ("2 questions"), minted for this pill
	    and already translated, while the accessible name stays the full existing
	    sentence. The long visible sentence was what pushed the tray past one
	    phone-width line. A lapsed-only queue keeps its own wording. */
	compact?: boolean;
	/** The conversation has not been live for the grace period: the count may be
	    old, so the dock SAYS so and stays (it used to be the one thing that could
	    not be trusted and still looked sure). It is never disabled: pressing it
	    opens the sheet, which re-reads the asks. */
	stale?: boolean;
}) {
	const previewId = useId();
	const head = dockAsk(rows);
	const preview = String(head?.questions?.[0]?.question ?? "").trim();
	const outstanding = outstandingAsks(rows);
	if (outstanding.length === 0) return null;
	
	/* THE COUNT IS ASKS, the one number every surface states (design spec §2: the
	   bar, the session row chip, the bell and the sheet title cannot disagree), and
	   only WAITING asks are in it: a lapsed (`timed_out`) ask is shown read-only, so
	   an accent "1 question waiting" over a card that says there is nothing to
	   answer was the first thing on screen of a stopped conversation. A queue of
	   only lapsed asks keeps the chip, because the sheet behind it is where Dismiss
	   lives, but in the quiet register and saying what it holds. The visible unit
	   word stays "question", as in the phone app. */
	const waiting = waitingCount(rows);
	const { lapsed } = questionTally(rows);
	const quiet = waiting === 0;
	const count = quiet
		? messageRuntime.t("relay.asks.dock.timed_out", { count: lapsed })
		: messageRuntime.t("relay.asks.dock.waiting", { count: waiting });
	/* The accessible name is the count and the mark as two sentences, joined by the
	   catalogue's own `{title}. {question}` template (no new key). */
	const label = stale
		? messageRuntime.t("relay.asks.arrival.announce", { title: count, question: messageRuntime.t("relay.asks.dock.out_of_date") })
		: count;
	

	return (
		<button
			type="button"
			aria-label={label}
			aria-describedby={preview ? previewId : undefined}
			data-testid="ask-dock"
			data-ask-count={outstanding.length}
			onClick={onOpen}
			/* The whole chip is the target, so the chevron is decoration rather
			   than a second control: two hit targets on one line is how a bar
			   becomes a toolbar. `text-ink-muted` on the count and the preview
			   `text-ink` — the ORDER the design asked for is that the thing being
			   asked is the most legible mark on the line (design round 1, D3). */
			className={cn(
				"lo-hit flex min-h-8 shrink-0 items-center gap-1 py-1",
				"rounded-full px-3 text-start active:bg-elevated",
				quiet ? "bg-surface" : "bg-accent-wash",
			)}
		>
			{/* A persistent accent on the glyph, never animated: a pulse would be
			   the focus steal this design exists to avoid, in colour instead of
			   keys (§5.0). */}
			<span
				aria-hidden
				className={cn("shrink-0 font-mono text-body-sm", quiet ? "text-ink-dim" : "text-accent")}
			>
				?
			</span>
			<span className="shrink-0 text-body-sm text-ink-muted">{compact && !quiet
				? messageRuntime.t("relay.chrome.session.tray.questions", { count: waiting })
				: count}</span>
			{stale ? <span className="min-w-0 text-body-sm text-ink-dim">{messageRuntime.t("relay.asks.dock.out_of_date")}</span> : null}
			{preview ? <span id={previewId} className="sr-only">{preview}</span> : null}
		</button>
	);
}
