/**
 * Asks sheet — the queued asks of the conversation it was opened from (design
 * §5.3, R7's EXPANDED state).
 *
 * ONE CONVERSATION, ON PURPOSE. The sheet used to list every conversation's
 * asks, so opening one session's questions showed every session's (Ben's
 * report, 2026-10-15): the entry sits on a conversation's own screen and reads
 * as that conversation's questions, and other conversations' rows under it
 * were noise at best and a wrong answer at worst. It now shows only the rows whose `session_id` is the opening conversation's.
 * Other conversations' asks stay visible where they belong: on the session
 * list, as each row's own ask chip.
 *
 * IT STILL READS THE AGGREGATE (`GET /api/asks`) and filters client-side,
 * because the aggregate is index-backed and needs no runtime: it answers the
 * same way whether the owning runtime is alive or long gone, which a read of
 * the live projection cannot.
 *
 * THE ANSWER SURFACE IS HERE. While this sheet is open, the phone's ask
 * composer is the sheet's own controls — each ask's form, with its own send —
 * and the conversation composer underneath is unreachable (the sheet is modal
 * over the phone column; see `ui/sheet.tsx`). That is §5.0's routing invariant
 * kept structurally rather than by a flag: with the surface EXPANDED the only
 * field that can receive a keystroke is an answer field, so a chat draft can
 * never become an answer, and with it MINIMIZED (this sheet closed) the
 * composer underneath is an ordinary conversation composer, so an answer can
 * never be sent as chat. The two drafts live in different components and
 * neither is ever copied into the other.
 *
 * LIVE WITHOUT A MANUAL REFRESH, and bounded. The sheet re-reads the aggregate
 * when it opens, whenever the daemon's own list frames change the outstanding
 * ask population (the store's `asksRevision` — a new ask or a settlement moves
 * it) or this conversation's own ask rows change (how a lapsed ask's dismissal
 * or late answer arrives: the list frame's count is 0 either side, #2388), and
 * on a 20 s backstop while it is open. The backstop is there for the
 * one event the list cannot announce: a DEADLINE passing in a conversation
 * whose runtime is gone, where nothing publishes a frame at all. It is a read
 * from an open sheet rather than a poll feeding a push, which is the bound
 * `asks/store.index_asks` asks a caller to keep in mind.
 *
 * A QUEUE, NOT A LIST OF ACCORDIONS (ask revamp PR 3b; the phone app's PR 2b,
 * `asks-sheet.tsx` there, same words and same numbers). Step shows ONE card with a
 * `1 of N` stepper; List shows one row per ask, timed-out and settled ones under
 * their own headings. The order is `compareWaiting` (urgent, then the nearest
 * deadline, then the oldest), the shown ask is PINNED BY ID so a newcomer that
 * outranks it never swaps the card under a reader, a send says "Sent" and walks on
 * to the next waiting ask, and a question raised while the sheet is open is
 * pointed to by a strip rather than slotted in. The pure rules live in
 * `lib/ask-queue.ts` and are tested there.
 */

import { contentDir } from "../lib/content-direction";
import { useCallback, useEffect, useId, useLayoutEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { getAsks } from "../api";
import { AskCard, AskStateText, askStateOf } from "./ask-card";
import { AskIdFoot } from "./ask-id";
import { Chevron } from "./ui/disclosure";
import { Segmented } from "./ui/segmented";
import { Sheet } from "./ui/sheet";
import {
	isAnswerable,
	askRowsSignature,
	isDeadConversation,
	isLapsed,
	isOutstanding,
	orderedForDisplay,
	askSheetTitle,
	waitingAsks,
} from "../lib/asks";
import {
	CAUGHT_UP_CLOSE_MS,
	NEXT_LINE_MS,
	SENT_HOLD_MS,
	type AfterState,
	type QueueView,
	afterAdvance,
	afterSent,
	autoCloseAllowed,
	currentAskId,
	newArrivals,
	stepperState,
	swipeStep,
} from "../lib/ask-queue";
import {
	acknowledgeAskArrivals,
	registerOpenAskSheet,
	useAskSheetPresence,
} from "../lib/ask-sheet-presence";
import { useLargeText } from "../lib/large-text";
import { useReducedMotion } from "../lib/use-reduced-motion";
import { messageRuntime, rememberAskChipSettled, useAsksRevision, useProjection, useSessions } from "../store";
import type { PendingAsk } from "../types";

import { cn } from "../lib/cn";

/** How often the open sheet re-reads the aggregate as a deadline backstop. */
const BACKSTOP_MS = 20000;
/** How long a single aggregate read may hang before the sheet says so.
 *
 *  WHY A CLOCK IS THE RIGHT ANSWER FOR A HUNG READ (UX round 1, U6). A read that
 *  FAILS was already handled (the daemon's sentence, or "could not reach the
 *  daemon"); a read that never settles — a connection that is merely flaky,
 *  never reset — left `reading asks…` on screen forever, with the 20 s backstop
 *  re-issuing the same stalled request and no way forward but closing the sheet.
 *  The wait is the failure here, so the wait is what must be bounded. */
const READ_TIMEOUT_MS = 8000;
/** How often the countdowns re-render while the sheet is open.
 *
 *  Deadlines are stated in minutes, so a per-second tick would buy nothing; a
 *  coarse one keeps the crossing within half a minute of the truth (agent review
 *  round 1, N2 — before this the countdown was sampled only when a re-read
 *  landed, so a crossing could be stated up to 20 s late). */
const TICK_MS = 15000;

/** The sentence a dismissal receipt shows, per reason.

    A LOOKUP RATHER THAN A TEMPLATE. This used to be
    `` `relay.ask.dismiss.receipt_${reason}` `` — a key no static check can
    verify (a renamed or missing key would surface as the key text on screen)
    and a shape the relay copy gate counts as unextracted literals. Spelling
    each key here keeps them greppable and type-checked against the generated
    key union; ``lapsed`` is the door with no recorded reason, so it names the
    generic receipt. */
const RECEIPT_KEY = {
	lapsed: "relay.ask.dismiss.receipt",
	moot: "relay.ask.dismiss.receipt_moot",
	answered_in_chat: "relay.ask.dismiss.receipt_answered_in_chat",
} as const;

/** The body's own padding (`p-3`), so "scroll to the card" lands the card where
    it sits at rest instead of flush against the sheet's header. */
const BODY_PAD_PX = 12;
/** The queue panel's MINIMUM height, as a share of the column (the sheet's own cap, 0.85, stays
 *  the ceiling, so a short column grows the panel instead of spilling its footer). */
const QUEUE_PANEL_FRACTION = 0.74;
/** How long before the one retry of a read that did not list an ask a cue announced. */
const GHOST_RETRY_MS = 1500;

/** The start of an ask's first question, one line of it, for a collapsed row. */
function questionStart(row: PendingAsk): string {
	const first = Array.isArray(row.questions) ? row.questions[0]?.question : "";
	return String(first ?? "").split("\n")[0].trim();
}

function failureText(error: unknown): string {
	if (error instanceof TypeError) return messageRuntime.t("relay.asks.error.reach_failed");
	const message = error instanceof Error ? error.message : String(error);
	if (message === "" || /^\d{3}$/.test(message)) return messageRuntime.t("relay.asks.error.no_reason");
	return message;
}

export function AsksSheet({
	open,
	onClose,
	currentSessionId,
	jumpAsk = null,
}: {
	open: boolean;
	onClose: () => void;
	/** The conversation this sheet was opened from, or empty for the
	    cross-conversation view the navigation drawer's Questions destination
	    opens (UX review round 1, U1). */
	currentSessionId: string;
	/** The ask a chip in the transcript named: the sheet opens with THAT ask's
	    card expanded (a settled row expands in place), scrolled to it, and with
	    focus moved onto it — the reader pressed a control that promised this
	    question, so landing anywhere else would make the tap a lie. `null` is
	    every other door (the dock, the policy, the drawer). */
	jumpAsk?: string | null;
}) {
	/* EMPTY MEANS ALL CONVERSATIONS, and that is a real mode rather than a
	   missing argument: the drawer's destination is machine-wide. Passing "" into
	   the per-conversation filter matched no row at all, so a destination that
	   exists to show what is waiting painted "nothing waiting" over three
	   outstanding asks. In this mode every row carries its own conversation's
	   name, so an answer is never attributed to the wrong conversation. */
	const crossConversation = currentSessionId === "";
	const [allRows, setRows] = useState<PendingAsk[]>([]);
	const [loaded, setLoaded] = useState(false);
	/** The receipt for a dismissal this sheet has just seen, KEYED TO THE ASK it
	    was about (agent review round 2, M1 = UX round 2, U9).

	    The daemon answers `{"ok": true, "detail": "dismissed"}`, and the card
	    leaves the aggregate — so the receipt is the only trace of the act. Two
	    things the first cut got wrong, both fixed here: it rendered only when the
	    sheet was EMPTY (so the ordinary multi-ask queue acknowledged nothing), and
	    it survived the operator's NEXT act (answering a second ask left "Dismissed
	    — no longer needed" over an answer, which is the class of claim this lane
	    exists to remove). The ask id is kept so a later dismissal replaces this
	    one rather than being confused with it. */
	const [receipt, setReceipt] = useState<
		{ askId: string; reason: "moot" | "answered_in_chat" | "lapsed" } | null
	>(null);
	/** Whether THIS opening's own read has landed. `loaded` and the rows outlive a
	    close (the sheet stays mounted), so on a reopen the first passes draw the last
	    opening's rows: nothing that states a count or pins an ask may trust them. */
	const [readNow, setReadNow] = useState(false);
	/** Whether a read has SUCCEEDED in this opening. `readNow` is also true after a
	    failed read, and then the rows and the count are the last opening's: they are
	    not shown over the error. */
	const [readOk, setReadOk] = useState(false);

	const [error, setError] = useState("");
	const [nowMs, setNowMs] = useState(() => Date.now());
	const revision = useAsksRevision();
	const { sessions } = useSessions();
	/* THIS CONVERSATION'S OWN ROWS MOVE WHEN A LAPSED ASK LEAVES. The list
	   frame's `asks_open` does not (a timed-out ask is not counted, #2388), so
	   a dismissal or a late answer on another surface would otherwise wait for
	   the backstop. */
	/* THE HOOK IS UNCONDITIONAL (code review round 2, C2-3). It used to be
	   `crossConversation ? undefined : useProjection(...)`, which changes the hook
	   count if one mounted sheet ever moved between the two modes. Today's callers
	   pass a fixed mode, so nothing breaks now — but a rules-of-hooks violation
	   that is currently unreachable is still a trap for the next caller, and the
	   cost of obeying the rule is one discarded value. */
	const ownProjection = useProjection(currentSessionId).projection;
	const rowsSignature = askRowsSignature(crossConversation ? undefined : ownProjection?.asks);

	/** The asks the sheet is announcing as new, and how many reads in a row have not listed them. */
	const arrivedRef = useRef<string[]>([]);
	const misses = useRef(new Map<string, number>());
	const retryTimer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
	const loadRef = useRef<() => Promise<unknown>>(async () => {});

	const load = useCallback(async () => {
		/* THE READ IS BOUNDED (U6). `AbortSignal.timeout` is the platform's own
		   answer and needs no bookkeeping of its own; where the engine lacks it
		   (the happy-dom test environment does), the read is simply unbounded
		   rather than unavailable — a missing abort must not break the sheet. */
		const signal =
			typeof AbortSignal !== "undefined" && "timeout" in AbortSignal
				? AbortSignal.timeout(READ_TIMEOUT_MS)
				: undefined;
		try {
			const answer = await getAsks(signal);
			const list = Array.isArray(answer.asks) ? answer.asks : [];
			setRows(list);
			/* A CUE'S ASK THAT TWO READS IN A ROW DO NOT LIST IS A GHOST (withdrawn before
			   it was ever shown): acknowledge it, or the strip and the caught-up close
			   would wait on a Show that has nothing to show. One retry, because the cue can
			   outrun the aggregate. */
			const listed = new Set((Array.isArray(answer.asks) ? answer.asks : []).map((row) => row.ask_id));
			let retry = false;
			for (const id of arrivedRef.current) {
				if (listed.has(id)) {
					misses.current.delete(id);
					continue;
				}
				const count = (misses.current.get(id) ?? 0) + 1;
				misses.current.set(id, count);
				if (count >= 2) acknowledgeAskArrivals([id]);
				else retry = true;
			}
			if (retry) {
				if (retryTimer.current !== undefined) clearTimeout(retryTimer.current);
				retryTimer.current = setTimeout(() => void loadRef.current(), GHOST_RETRY_MS);
			}
			setReadOk(true);
			setError("");
			/* The transcript's chips read the same list for the one state no live
			   frame and no receipt can name (a withdrawn ask). */
			rememberAskChipSettled(answer.asks);
			return list;
		} catch (failure) {
			if (failure instanceof DOMException && failure.name === "TimeoutError") {
				setError(messageRuntime.t("relay.asks.error.read_timeout"));
				return null;
			}
			/* The daemon's sentence, or the plainest honest line when it gave
			   none — the projects sheet's rule, which exists because `request`
			   falls back to the bare status ("503" explains nothing) and a
			   fetch-level failure arrives as the browser's own TypeError. */
			setError(failureText(failure));
			return null;
		} finally {
			setLoaded(true);
			setReadNow(true);
		}
	}, []);

	loadRef.current = load;
	useEffect(() => () => clearTimeout(retryTimer.current), []);

	/* A NEW OPENING RE-READS, and so does a changed population (a new ask, or
	   one settled on another surface, lapsed ones included). ONE effect for all
	   triggers: two effects keyed on `open` would each fire on the opening
	   transition and fetch the aggregate twice for one tap. */
	useEffect(() => {
		if (!open) {
			wasOpen.current = false;
			/* A RECEIPT BELONGS TO ONE OPENING: reopening later must not present
			   a dismissal from the last visit as though it just happened. */
			setReceipt(null);
			/* AND SO DOES THE REST OF THE SITTING: the pick, the view, the green
			   line and its timers (a closed sheet says nothing), and "this opening's
			   read has landed", so the next opening's first frame states no count. */
			setChoice(undefined);
			setFocusAsk(null);
			setView("step");
			setAfter(null);
			setReadNow(false);
			setReadOk(false);
			setTall(false);
			keptAfterLine.current = null;
			misses.current.clear();
			clearTimeout(retryTimer.current);
			return;
		}
		if (!wasOpen.current) {
			wasOpen.current = true;
			/* A NEW SITTING: Step, from the head, with nothing said yet. */
			doneCount.current = 0;
			declinedInSitting.current = false;
			settledRows.current.clear();
		}
		void load();
	}, [open, revision, rowsSignature, load]);

	/* The deadline backstop, while the sheet is open only. */
	useEffect(() => {
		if (!open) return;
		const timer = setInterval(() => void load(), BACKSTOP_MS);
		return () => clearInterval(timer);
	}, [open, load]);

	/* The countdown's own clock (N2): the deadline lines are rendered from
	   `expires_at` on the CLIENT's clock (§5), and this is what makes them
	   advance while the sheet sits open rather than only when a read lands. */
	useEffect(() => {
		if (!open) return;
		setNowMs(Date.now());
		const timer = setInterval(() => setNowMs(Date.now()), TICK_MS);
		return () => clearInterval(timer);
	}, [open]);

	/* Only the ended/not-running strip reads the session list now: whether the
	   opening conversation has ended changes the strip's wording. */
	const ended = useMemo(
		() =>
			!crossConversation &&
			sessions.some((session) => session.session_id === currentSessionId && session.ended === true),
		[sessions, currentSessionId, crossConversation],
	);

	/* THIS CONVERSATION'S ROWS ONLY, before anything orders or counts them, so
	   the title, the empty state and the list all describe the same set. */
	const rows = useMemo(() => {
		/* A read that FAILED in this opening leaves the last opening's rows behind: an
		   error over a stale card and count is worse than the error alone. */
		const held = readNow && !readOk ? [] : allRows;
		return crossConversation ? held : held.filter((row) => String(row.session_id) === currentSessionId);
	}, [allRows, currentSessionId, crossConversation, readNow, readOk]);

	/* WHAT THE QUEUE WALKS: this conversation's rows, less the asks this sheet has
	   itself just settled. The aggregate re-read after a settle is a round trip, and
	   until it lands the row still says `open`: counting it would leave "2 questions
	   waiting" over an ask the reader answered a moment ago, and would put it back
	   in the walk. A settled id leaves only while its row still claims to be
	   outstanding, so the re-read's own answer (`answered`, `late`) takes over. */
	const [settledIds, setSettledIds] = useState<ReadonlySet<string>>(() => new Set());
	const shownRows = useMemo(
		() =>
			rows.flatMap((row) => {
				if (!(settledIds.has(row.ask_id) && isOutstanding(String(row.status || "open")))) return [row];
				/* A LATE ANSWER STAYS ON SCREEN: a timed-out ask this sheet has just answered
				   reads `late` at once (the re-read that says so is a beat behind), so the card
				   the reader is on does not vanish and does not offer Send late twice. */
				return String(row.status) === "timed_out" ? [{ ...row, status: "late" } as PendingAsk] : [];
			}),
		[rows, settledIds],
	);
	/* THE HEAD FIRST, then the wire's own order (`orderedForDisplay`) for the bands
	   below; the WAITING asks are ordered by the shared queue rule instead
	   (`waitingAsks`: urgent, nearest deadline, oldest). */
	const listed = useMemo(() => orderedForDisplay(shownRows), [shownRows]);
	/* The asks that still show a card but are not waiting (timed out, or an
	   `expired` one drawn as a receipt) go under "Timed out"; the settled ones
	   under "Settled". Neither is in the count or in the walk. */
	const waitingRows = useMemo(() => waitingAsks(shownRows), [shownRows]);
	const lapsedRows = useMemo(
		() =>
			listed.filter((row) => {
				const status = String(row.status || "open");
				return status !== "open" && (isOutstanding(status) || status === "expired");
			}),
		[listed],
	);
	const settledRowsBand = useMemo(
		() =>
			listed.filter((row) => {
				const status = String(row.status || "open");
				return !isOutstanding(status) && status !== "expired";
			}),
		[listed],
	);
	/** The reader's pick: `undefined` = not chosen yet (a chip's jump, else the head
	    of the queue applies from the very first render, an effect would paint one
	    wrong frame first), `null` = deliberately nothing. In List only a settled row
	    expanded in place is "picked". */
	const [choice, setChoice] = useState<string | null | undefined>(undefined);
	/** Step walks the waiting asks one at a time; List draws every ask as a row. */
	const [view, setView] = useState<QueueView>("step");
	/** The green line after a settle ("Sent · 1 of 2 done", then "Next: a-xxxx", then
	    "All caught up"). `null` when there is nothing to say. */
	const [after, setAfter] = useState<AfterState | null>(null);
	/** A send, decline or dismissal of the open card is in flight (the card knows). */
	const [cardBusy, setCardBusy] = useState(false);
	/** The ask whose first question takes focus on mount: set when an answer moves
	    the reader on to the next ask. */
	const [focusAsk, setFocusAsk] = useState<string | null>(null);
	const [closeFocus, setCloseFocus] = useState(0);
	const wasOpen = useRef(false);
	/** A FIXED-HEIGHT panel once the sheet is a queue (latched for the opening): the
	    strip and the Sent hold change what the footer holds, and in an auto-height
	    bottom-anchored panel that moves the open card. */
	const [tall, setTall] = useState(false);
	/** How many asks this opening has settled: the "done" in "1 of 2 done". */
	const doneCount = useRef(0);
	/** The row each settled ask had when it was settled, so the advance can place it
	    in the queue, and its card can stand as the receipt, when the re-read has not
	    listed it yet. */
	const settledRows = useRef(new Map<string, PendingAsk>());
	/** Whether this opening has declined or dismissed an ask: then "Sent" is not the
	    word for the count (it is the neutral "Done"). */
	const declinedInSitting = useRef(false);
	/** The latest close handler, so the caught-up countdown is not restarted by a
	    parent that re-renders with a new function. */
	const onCloseRef = useRef(onClose);
	onCloseRef.current = onClose;
	const jumpTarget = typeof jumpAsk === "string" && jumpAsk !== "" ? jumpAsk : null;
	/* THE ASK IN FRONT. During the "Sent" hold it is the ask just answered (its
	   receipt), whatever the re-read says; otherwise the reader's pick if it is
	   still drawn, else the head of the queue. A chip's jump is the pick until the
	   reader makes one. */
	const picked = choice === undefined ? jumpTarget : choice;
	const openId =
		after?.phase === "sent"
			? after.askId
			: currentAskId({ view, picked, rows: shownRows, loaded: readNow });
	/* THE HEAD IS PINNED once this opening's read has answered, and RE-PINNED when
	   the pin goes: a pick whose ask has left the rows (answered on the desktop,
	   withdrawn) no longer holds the card, the queue head does, and without a new
	   pin the next urgent arrival would replace it unannounced. An urgent newcomer
	   outranking the card under the reader is pointed to by the strip instead. */
	useEffect(() => {
		if (!open || view !== "step" || after?.phase === "sent") return;
		if (!readNow || openId === null) return;
		if (choice != null && shownRows.some((row) => row.ask_id === choice)) return;
		setChoice(openId);
	}, [open, view, after, readNow, openId, choice, shownRows]);
	const openRow =
		openId === null ? null : (shownRows.find((row) => row.ask_id === openId) ?? settledRows.current.get(openId) ?? null);
	const stepper = stepperState(shownRows, openId);
	/* Step with nothing in front (every ask timed out or settled) has no card to
	   draw, so the list is the surface: it is where those asks are. */
	const shownView: QueueView = view === "step" && openId === null && shownRows.length > 0 && readNow ? "list" : view;
	const largeText = useLargeText();
	const reduceMotion = useReducedMotion();
	const closeAllowed = autoCloseAllowed({ reduceMotion });
	const settleBusy = cardBusy;

	/* A CHIP'S JUMP IS A ONE-SHOT INTENT, applied the first time its row is
	   present. The sheet reads the aggregate asynchronously, so the id exists in
	   `shownRows` a frame or two after the open; the effect waits for it rather than
	   dropping the tap. AFTER IT LANDS IT IS SPENT: `shownRows` gets a new identity on
	   every read (the 20 s backstop, `revision`, `rowsSignature`), so keying only
	   on it re-applied the jump and pulled the reader back to the chip's ask —
	   reproduced by jumping, tapping another row, and waiting one backstop tick.
	   `jumpRowHere` is a BOOLEAN so the identity of the read cannot retrigger it;
	   `jumped` holds the last consumed target, and a close resets both so
	   reopening the same chip jumps again. */
	const jumpRowHere = jumpTarget !== null && shownRows.some((row) => row.ask_id === jumpTarget);
	const jumped = useRef<string | null>(null);
	/** The open card that still owes its jump one focus move; cleared by the
	 *  scroll effect below, so a later re-render or read cannot move focus again. */
	const jumpFocus = useRef<string | null>(null);
	useEffect(() => {
		if (!open) {
			jumped.current = null;
			jumpFocus.current = null;
			return;
		}
		if (jumpTarget === null || jumped.current === jumpTarget || !jumpRowHere) return;
		jumped.current = jumpTarget;
		jumpFocus.current = jumpTarget;
		setView("step");
		setChoice(jumpTarget);
		setFocusAsk(jumpTarget);
	}, [open, jumpTarget, jumpRowHere]);
	/* THE PINNED BAR'S ELEMENT. The open card portals its answering controls into
	   it (`AskCard`'s `footerSlot`); a state rather than a ref so the card is
	   re-rendered with the element once the bar mounts. */
	const [barEl, setBarEl] = useState<HTMLElement | null>(null);
	const scroller = useRef<HTMLDivElement>(null);
	/* THE OPEN CARD STARTS AT THE TOP: when the sheet opens, and when the reader
	   moves on to the next ask, so a long previous card does not leave them
	   scrolled past the question they now have to read. Keyed on the open ask's
	   id, never on a re-read, so the backstop poll does not move a reader who has
	   scrolled on purpose. */
	const cardHere = openRow !== null;
	useEffect(() => {
		if (!open || openId === null || !cardHere) return;
		const region = scroller.current;
		const card = Array.from(
			region?.querySelectorAll<HTMLElement>('[data-testid="ask-card"]') ?? [],
		).find((element) => element.dataset.askId === openId);
		if (!region || !card) return;
		region.scrollTop +=
			card.getBoundingClientRect().top - region.getBoundingClientRect().top - BODY_PAD_PX;
		/* FOCUS FOLLOWS A CHIP'S JUMP, and only a jump: moving the reader's place
		   on every open would steal focus from the control they pressed (U2's
		   rule for the close control is the same). The question text is the first
		   thing the card says; a settled receipt has no question element of its
		   own, so the card itself takes focus there (`tabIndex={-1}`). */
		if (jumpFocus.current !== null && jumpFocus.current === openId) {
			jumpFocus.current = null;
			const target = card.querySelector<HTMLElement>('[data-testid="ask-question-text"]') ?? card;
			target.focus({ preventScroll: true });
		}
	}, [open, openId, cardHere]);
	const sessionOf = (row: PendingAsk) =>
		crossConversation ? String(row.session_id) : currentSessionId;
	const nameOf = (row: PendingAsk) => {
		const key = String(row.session_id);
		return sessions.find((session) => session.session_id === key)?.conversation_name || key;
	};
	/* THE WAIT IS STATED BEFORE THE TAP, AND ONLY WHERE THERE IS ONE (design round 1,
	   D4 = UX U4; round-2 corrections below), now on the open card.

	   ANSWERABLE, because a settled receipt offers nothing to answer, so a wait
	   stated above it is noise about a tap that does not exist (UX round 2, U6).
	   `runtime_live` widened it from `ended` alone to the merely-not-running
	   conversation the operator actually hits.

	   DURABILITY, because `runtime_live === false` is ALSO true of a conversation
	   with no transcript at all — where the op is a terminal refusal and the promise
	   of a ~30 s bring-up is a claim about a backend that does not exist (design
	   round 2, D6). It is `isDeadConversation`, the CONJUNCTION of the two fields —
	   not `durable` alone, which would silence the strip on a live conversation that
	   answers fine (design round 3, D7).

	   A LAPSED card offers a late answer now (2026-12-17), so the wait holds for it too. */
	const waitsFor = (row: PendingAsk) =>
		isAnswerable(String(row.status || "open")) &&
		!isDeadConversation(row) &&
		(ended || row.runtime_live === false);
	/* WHAT SITS UNDER THE STATE LINE of the open card: the conversation's name
	   (data, not copy — the projection's own name; UX round 2, U6) only when the
	   sheet holds several conversations' asks, and the wait where there is one. */
	const leadOf = (row: PendingAsk) => {
		const name = crossConversation ? nameOf(row) : "";
		const wait = waitsFor(row)
			? ended
				? messageRuntime.t("relay.asks.sheet.ended_wait")
				: messageRuntime.t("relay.asks.sheet.not_running_wait")
			: "";
		if (name === "" && wait === "") return undefined;
		return (
			<>
				{name ? (
					<p dir={contentDir(name)} className="truncate text-meta font-medium text-ink-dim">
						{name}
					</p>
				) : null}
				{wait ? <p className="text-meta text-ink-dim">{wait}</p> : null}
			</>
		);
	};
	/* THE RECEIPT IS THE INSTANT ECHO, AND IT STANDS DOWN WHEN ITS ROW HAS
	   SETTLED (SA-D8, design D1 = UX U2; review round 2, M2). Since §17 a
	   dismissal taken before the ask's deadline KEEPS the row as a settled
	   receipt, so once that row is here the sheet would state one fact twice:
	   this unattributed line above the list, and the same catalogue sentence on
	   the card below it — two type sizes, two ink tokens, one `gap-3` apart, and
	   the upper one reads as a status of whatever sits directly under it.

	   PRESENCE OF THE ID IS NOT THE TEST. The read that follows a tap is a round
	   trip, and until it lands `rows` is the OLD list, which still carries the
	   ask as `open` — the exact gap this line exists to cover. Suppressing on the
	   id alone hid the acknowledgement precisely when it was needed and left a
	   live-looking card after a successful dismissal, so the test is the ROW's
	   own status: only a row that says `dismissed` replaces the sentence.

	   THE LAPSED DOOR FALLS OUT OF THAT RULE rather than needing its own: a
	   dismissal at or after the deadline removes the row (case 2 of §17), so the
	   read either omits it or still shows it as `timed_out` — never `dismissed` —
	   and the receipt stays as that door's only acknowledgement. */
	const shownReceipt =
		receipt &&
		!listed.some(
			(row) => row.ask_id === receipt.askId && String(row.status) === "dismissed",
		)
			? receipt
			: null;
	/* THE SAME NUMBER AS THE DOCK, THE ROW CHIP AND THE BELL (design spec §2): the
	   waiting ASKS, from the shared rule. Answered, timed-out and withdrawn rows
	   read "caught up" instead of counting (mobile #326: a title of "8 timed out"
	   over answered rows).

	   NO COUNT OF ANY KIND UNTIL THIS OPENING'S READ HAS LANDED: before it the rows
	   are the last opening's, and "2 questions waiting" over asks answered since is
	   the stale-title defect this title exists to avoid. "All caught up" is said
	   only once the queue is KNOWN: while the read is in flight, or when it failed
	   (`readOk`), the bare noun stays. */
	const heading = askSheetTitle(shownRows);
	/* A TIMED-OUT CARD IN FRONT KEEPS THE NEUTRAL "Questions": a late answer is still
	   possible there, so "All caught up" above a Send late would contradict it. */
	const lateCardOpen = view === "step" && openRow !== null && String(openRow.status) === "timed_out";
	const title = !readOk || lateCardOpen
		? messageRuntime.t("relay.asks.sheet.title_plain")
		: heading.key === "waiting"
			? messageRuntime.t("relay.asks.sheet.title_waiting", { count: heading.count })
			: messageRuntime.t("relay.asks.queue.caught_up");

	/* ---- the queue's walk after a settle ---- */

	/** The latest rows, for timers that fire after the render that armed them. */
	const shownRowsRef = useRef(shownRows);
	shownRowsRef.current = shownRows;

	/** Where the sheet goes after a settle: the next waiting ask (with the green
	 *  "Next" line when `strip`), or "All caught up". */
	const moveOn = useCallback((verdict: AfterState, strip: boolean) => {
		setView("step");
		if (verdict.phase === "next") {
			setChoice(verdict.next);
			/* The reader's place goes with it, so the next question is the next thing
			   read instead of focus falling to the buttons the last card left. */
			setFocusAsk(verdict.next);
			setAfter(strip ? verdict : null);
			return;
		}
		/* Nothing to walk on to: the answered card (and the control that had focus) is
		   gone, so the reader's place goes to the sheet's ✕. */
		setChoice(null);
		setAfter(verdict);
		setCloseFocus((n) => n + 1);
	}, []);

	/* The "Sent" hold: `SENT_HOLD_MS` after an answer landed the sheet moves to the
	   next waiting ask, read from the queue AS IT IS NOW so a question that arrived in
	   the meantime is not walked past. Any press that takes the reader elsewhere
	   replaces `after`, which cancels this. */
	useEffect(() => {
		if (!open || after?.phase !== "sent") return;
		const { askId, done } = after;
		const timer = setTimeout(() => {
			const now = shownRowsRef.current;
			const held = settledRows.current.get(askId);
			/* The settled row stays in the ring by its own facts even when the read
			   no longer lists it. */
			const ring = held === undefined || now.some((row) => row.ask_id === askId) ? now : [...now, held];
			moveOn(afterAdvance({ rows: ring, settledId: askId, done }), true);
		}, SENT_HOLD_MS);
		return () => clearTimeout(timer);
	}, [after, open, moveOn]);

	/* The "Next: a-xxxx" line is a pointer, not a status to keep: it goes after
	   `NEXT_LINE_MS` (it was announced when it appeared), or at the reader's first
	   move, which replaces `after`. */
	useEffect(() => {
		if (!open || after?.phase !== "next") return;
		const timer = setTimeout(() => setAfter(null), NEXT_LINE_MS);
		return () => clearTimeout(timer);
	}, [after, open]);

	/* "Sent" is only the word for a count of answers: once the sitting has declined
	   or dismissed anything the line is the neutral "Done". */
	/* The last line said in a queue, so its room can be kept when it lapses. */
	const keptAfterLine = useRef<string | null>(null);
	const afterLine =
		after === null
			? null
			: after.phase === "next" && after.by !== undefined
				? messageRuntime.t(after.by === "declined" ? "relay.asks.queue.declined_next" : "relay.asks.queue.dismissed_next", { id: after.next })
				: declinedInSitting.current
				? messageRuntime.t("relay.asks.queue.done")
				: after.phase === "done"
					? messageRuntime.t("relay.asks.queue.sent", { done: String(after.done), total: String(after.done) })
					: after.phase === "next"
						? messageRuntime.t("relay.asks.queue.sent_next", { done: String(after.done), total: String(after.total), id: after.next })
						: messageRuntime.t("relay.asks.queue.sent", { done: String(after.done), total: String(after.total) });

	if (afterLine !== null) keptAfterLine.current = afterLine;

	/* ---- questions that arrive while the sheet is open ---- */

	const token = useId();
	useEffect(() => (open ? registerOpenAskSheet(token) : undefined), [open, token]);
	const presence = useAskSheetPresence();
	/* A CONVERSATION'S OWN SHEET DRAWS ITS OWN ARRIVALS. Another conversation's ask
	   cannot be shown here (this sheet holds only the rows of the conversation it was
	   opened from), so it is not counted: its banner stays held under the sheet and
	   is there again when it closes. The drawer's sheet holds every conversation. */
	const newIds = useMemo(
		() =>
			open
				? newArrivals({
						arrived: presence.arrived.filter(
							(id) => crossConversation || (presence.sessionOf[id] ?? "") === "" || presence.sessionOf[id] === currentSessionId,
						),
						acknowledged: new Set(presence.acknowledged),
						rows: shownRows,
					})
				: [],
		[open, presence, shownRows, crossConversation, currentSessionId],
	);
	/* An ask in front is an ask shown: it no longer counts as new, and a banner for
	   it is not owed when the sheet closes. */
	useEffect(() => {
		if (open && openId !== null) acknowledgeAskArrivals([openId]);
	}, [open, openId]);
	/* The cue reaches the sheet before the sheet's own read does: read once for any
	   new ask the rows do not hold yet. */
	const unknownNew = newIds.filter((id) => !shownRows.some((row) => row.ask_id === id)).join(",");
	useEffect(() => {
		if (unknownNew !== "") void load();
		// The joined ids ARE the trigger; `load` is stable.
		// eslint-disable-next-line react-hooks/exhaustive-deps
	}, [unknownNew]);

	arrivedRef.current = newIds;
	const holdClose = newIds.length > 0;
	/* Latched when the sheet becomes a queue (two asks or an arrival). NOT on `after`: a
	   lone ask also says "Sent", and fixing a lone ask's panel then grew it by a third
	   under the reader (it holds its own height instead, `holdHeight`). */
	useLayoutEffect(() => {
		if (open && !tall && shownView === "step" && (shownRows.length >= 2 || newIds.length > 0)) setTall(true);
	}, [open, tall, shownView, shownRows.length, newIds.length]);
	/* "All caught up": the sheet closes itself `CAUGHT_UP_CLOSE_MS` later, unless the
	   reader asked for less motion (then it stays, announced) or a question arrived
	   meanwhile (then the line goes and the queue is shown). A new ask whose row the
	   re-read has not returned yet also holds the close: it would vanish unseen.
	   FOUR SECONDS, not the app's two: a page cannot tell that a screen reader is
	   running, and a close at 2 s cuts its announcement off and drops focus. The close handler is
	   read through a ref so a parent re-render does not restart the countdown. */
	const waitingNow = waitingRows.length;
	useEffect(() => {
		if (after?.phase !== "done" || !open) return;
		if (waitingNow > 0) {
			setAfter(null);
			return;
		}
		if (!closeAllowed || holdClose) return;
		const timer = setTimeout(() => onCloseRef.current(), CAUGHT_UP_CLOSE_MS);
		return () => clearTimeout(timer);
	}, [after, open, waitingNow, closeAllowed, holdClose]);

	/** AFTER THE CARD SETTLED an ask (the card sent it; the sheet decides where the
	    reader goes next). A WAITING ask is done: count it, then say so. An answer
	    holds the card under a green "Sent" line and the sheet moves on
	    `SENT_HOLD_MS` later (the effect above); a decline or a dismissal is not a
	    "send", so it moves at once with no such line. */
	const settled = (row: PendingAsk, kind: "respond" | "decline" | "dismiss") => {
		/* A NON-DISMISSAL SETTLEMENT RETIRES THE RECEIPT (M1): after answering, an
		   unretired "Dismissed — …" would describe the operator's previous act as
		   though it were their last. */
		if (kind !== "dismiss") setReceipt(null);
		/* Read BEFORE the re-read replaces the row: whether this ask was waiting is a
		   fact about the moment it was answered. */
		const wasWaiting = String(row.status || "open") === "open";
		setSettledIds((previous) => new Set(previous).add(row.ask_id));
		settledRows.current.set(row.ask_id, row);
		if (wasWaiting) {
			if (kind !== "respond") declinedInSitting.current = true;
			doneCount.current += 1;
			const facts = { rows: shownRows, settledId: row.ask_id, done: doneCount.current };
			if (kind === "respond") setAfter(afterSent(facts));
			else {
				/* A decline or a dismissal moves on at once; where there IS a next ask the
				   line says what was done and where the reader went ("Declined · Next: a-9a2c"). */
				const verdict = afterAdvance(facts);
				moveOn(
					verdict.phase === "next" ? { ...verdict, by: kind === "decline" ? "declined" : "dismissed" } : verdict,
					verdict.phase === "next",
				);
			}
		} else if (kind === "respond") {
			/* A LATE ANSWER (a timed-out ask): it was never in the walk, so it does not
			   count or advance. The card stays, and the re-read turns its line into
			   "Answered late — the agent was told" (the operator's ruling, 2026-12-17). */
			setView("step");
			setChoice(row.ask_id);
		} else {
			/* A LAPSED ask's Dismiss (reached from the list): back to the list, where
			   the rest of the queue is; it never joined the walk. */
			setView("list");
			setChoice(null);
			setCloseFocus((n) => n + 1);
		}
		void load();
	};
	/** After a REFUSED Send / Decline / Dismiss: re-read, and hand the card the ask as it
	    now stands (`null` when the read failed or the ask is gone), so the refusal is said
	    by what is true now. */
	const rereadAsk = async (askId: string): Promise<PendingAsk | null> =>
		(await load())?.find((row) => row.ask_id === askId) ?? null;
	const dismissed = (askId: string, reason: "moot" | "answered_in_chat" | undefined) =>
		setReceipt({ askId, reason: reason ?? "lapsed" });

	/* ---- the queue's header and its moves ---- */

	/** Take the reader to an ask in Step: the one move every control makes. Each ask
	    keeps its own draft (it lives in the store, keyed by ask), so coming back
	    finds it as typed. */
	const goTo = (askId: string | null) => {
		setAfter(null);
		setView("step");
		setChoice(askId);
	};
	const stepBy = (delta: -1 | 1) => {
		/* A send in flight owns the card (a swipe comes this way too). */
		if (settleBusy) return;
		const target = delta < 0 ? stepper.prev : stepper.next;
		if (target !== null) goTo(target);
	};
	const chooseView = (next: QueueView) => {
		if (settleBusy) return;
		setAfter(null);
		setView(next);
		/* Step opens on the ask the reader was on if it waits, else the head; List
		   starts with nothing expanded. */
		setChoice(next === "step" && stepper.position !== null && openId !== null ? openId : null);
	};
	/* "Show" on the new-arrivals strip: the first new ask in queue order, in Step. A
	   new ask the read never returned (answered in the meantime) is dropped rather
	   than left as a strip that points nowhere. */
	const showNew = () => {
		/* Moving the card mid-send would mark the ask seen without showing it. */
		if (settleBusy) return;
		const target = waitingRows.find((row) => newIds.includes(row.ask_id));
		if (target === undefined) {
			acknowledgeAskArrivals(newIds);
			void load();
			return;
		}
		/* Only the ask the reader is taken to is marked seen: the others keep the strip
		   counting until they are shown too. */
		acknowledgeAskArrivals([target.ask_id]);
		goTo(target.ask_id);
	};
	/* A HORIZONTAL SWIPE ON THE CARD STEPS THE SAME WAY THE ARROWS DO, by touch only
	   (a mouse drag selects text). `touch-action: pan-y` on the card hands the page's
	   vertical scroll to the browser and leaves horizontal travel to us, so scrolling a
	   tall card is never claimed; a vertical pan cancels the pointer and nothing steps.
	   A text field is left alone: a drag inside it moves the caret. */
	const swipeFrom = useRef<{ x: number; y: number; id: number } | null>(null);
	const swipeable = shownView === "step" && stepper.position !== null && stepper.total > 1;
	const swipeHandlers = swipeable
		? {
				onPointerDown: (event: React.PointerEvent<HTMLDivElement>) => {
					const target = event.target as HTMLElement;
					if (event.pointerType !== "touch" || target.closest("input, textarea, select, [contenteditable]")) return;
					swipeFrom.current = { x: event.clientX, y: event.clientY, id: event.pointerId };
				},
				onPointerUp: (event: React.PointerEvent<HTMLDivElement>) => {
					const start = swipeFrom.current;
					swipeFrom.current = null;
					if (!start || start.id !== event.pointerId) return;
					const direction = swipeStep({
						dx: event.clientX - start.x,
						dy: event.clientY - start.y,
						rtl: document.documentElement.dir === "rtl",
					});
					if (direction !== 0) stepBy(direction);
				},
				onPointerCancel: () => {
					swipeFrom.current = null;
				},
			}
		: {};

	const arrow = (delta: -1 | 1) => {
		const target = delta < 0 ? stepper.prev : stepper.next;
		const off = target === null || settleBusy;
		return (
			<button
				type="button"
				aria-label={delta < 0 ? messageRuntime.t("relay.asks.queue.previous") : messageRuntime.t("relay.asks.queue.next")}
				disabled={off}
				onClick={() => stepBy(delta)}
				data-testid={delta < 0 ? "ask-step-prev" : "ask-step-next"}
				className="flex size-[44px] shrink-0 items-center justify-center rounded-sm border border-control active:bg-surface disabled:opacity-50"
			>
				{/* The glyph points at where the ask lies: it mirrors in a right-to-left
				    layout (`lo-directional`), where "next" is to the left. */}
				<span aria-hidden className={cn("lo-directional text-heading", off ? "text-ink-dim" : "text-ink")}>
					{delta < 0 ? "‹" : "›"}
				</span>
			</button>
		);
	};
	const positionText =
		stepper.position === null
			? null
			: messageRuntime.t(largeText ? "relay.asks.queue.position_short" : "relay.asks.queue.position", {
					current: String(stepper.position),
					total: String(stepper.total),
				});
	/* What stands where the arrows would: a timed-out or settled ask reached from the
	   list has no place in the walk, so it is named instead. */
	const openStatus = String(openRow?.status || "open");
	const sideLabel =
		shownView === "step" && stepper.position === null && openRow !== null && after?.phase !== "sent"
			? isOutstanding(openStatus) && openStatus === "open"
				? null
				: isLapsed(openRow) || openStatus === "expired"
					? messageRuntime.t("relay.asks.queue.timed_out")
					: messageRuntime.t("relay.asks.sheet.settled")
			: null;
	const navVisible = readNow && (shownRows.length >= 2 || after !== null);
	/* The toggle has nothing to toggle once no ask waits: the list is then the only
	   view. It stays where a card is open (a timed-out or settled ask reached from the
	   list), as the way back to it. */
	const showToggle = waitingRows.length > 0 || (shownView === "step" && after === null);
	const showStepper = shownView === "step" && stepper.position !== null && stepper.total > 1;
	const panelId = `${token}-queue`;
	const tabId = (value: QueueView) => `${token}-view-${value}`;

	/* WHAT ARRIVED, said as specifically as the rows allow: one new ask from another
	   conversation names it (the banner's own wording); anything else is a count. */
	const onlyNew = newIds.length === 1 ? shownRows.find((row) => row.ask_id === newIds[0]) : undefined;
	const onlyNewName =
		onlyNew && String(onlyNew.session_id || "") !== currentSessionId ? nameOf(onlyNew) : null;
	const arrivedText =
		onlyNewName !== null
			? messageRuntime.t("relay.asks.arrival.one", { name: onlyNewName })
			: messageRuntime.t("relay.asks.queue.arrived", { count: newIds.length });
	const showHint =
		newIds.length > 1
			? messageRuntime.t("relay.asks.arrival.many_mixed", { count: newIds.length })
			: onlyNewName !== null
				? messageRuntime.t("relay.asks.arrival.one", { name: onlyNewName })
				: messageRuntime.t("relay.asks.arrival.one_unnamed");
	const arrivedStrip =
		newIds.length === 0 ? null : (
			<div
				data-testid="ask-sheet-arrived"
				className="order-first mb-3 flex items-center gap-x-2 rounded-md border border-info-border bg-info-wash py-1 ps-3 pe-2"
			>
				<span aria-hidden className="text-meta text-info">
					●
				</span>
				<span className="min-w-0 flex-1 py-1 text-start text-body-sm text-ink">{arrivedText}</span>
				<button
					type="button"
					aria-label={messageRuntime.t("relay.asks.queue.show")}
					aria-describedby={`${token}-show-hint`}
					disabled={settleBusy}
					onClick={showNew}
					data-testid="ask-sheet-arrived-show"
					className="flex min-h-[44px] min-w-[44px] items-center justify-center rounded-sm border border-control bg-accent-wash px-4 text-body-sm font-medium text-ink disabled:opacity-60"
				>
					{messageRuntime.t("relay.asks.queue.show")}
				</button>
				<span id={`${token}-show-hint`} className="sr-only">
					{showHint}
				</span>
			</div>
		);
	/* WHERE THE ANSWER'S CONTROLS ARE PINNED the strip rides WITH them, in the pinned
	   bar: the bar is bottom-anchored, so the card the reader is answering keeps its
	   place (a strip above the card pushed it down by the strip's height, mid-answer).
	   With no card drawn (a list, caught up) it sits under the header instead. */
	const cardDrawn = shownView === "step" && openRow !== null && after?.phase !== "sent";
	const stripInBar = cardDrawn && barEl !== null;

	/** A collapsed ask: ONE line, the question first, then its state, then the id at
	    the end. In the list a waiting or timed-out row takes the reader to its card
	    (Step); a settled row expands in place into its receipt, under the line. */
	const collapsedRow = (row: PendingAsk, inPlace: boolean) => {
		const state = askStateOf(row, nowMs, settledIds.has(row.ask_id));
		const asked = questionStart(row);
		const expanded = inPlace && openId === row.ask_id;
		return (
			<div key={`${sessionOf(row)}:${row.ask_id}`} className="flex flex-col gap-1">
				{/* THE ID SITS BESIDE THE ROW, not inside it (spec §2, §4): the row is
				    one button, and a copy control nested in a button is invalid HTML and
				    unreachable as its own target. The foot keeps the click-to-copy door
				    at the 44 px floor while the row keeps its whole-line press. */}
				<div className="flex flex-wrap items-start gap-1">
					<button
						type="button"
						aria-expanded={inPlace ? expanded : undefined}
						data-testid="ask-row"
						data-ask-id={row.ask_id}
						onClick={() => (inPlace ? setChoice(expanded ? null : row.ask_id) : goTo(row.ask_id))}
						className="flex min-h-11 min-w-0 flex-1 items-start gap-2 rounded-sm py-1 text-start active:bg-surface"
					>
						{/* THE QUESTION LEADS, the state sentence follows on its own line and is
						    never cut: a waiting row is read for WHAT it asks first, and the state
						    sentence is the part that must stay whole. The conversation's name
						    (data) is the row's own first line when the sheet holds several
						    conversations. The caret stays on the first line, beside the text it
						    opens, and mirrors in a right-to-left layout (`lo-directional`). */}
						<span className="flex min-w-0 flex-1 flex-col">
							{crossConversation ? (
								<span dir={contentDir(nameOf(row))} className="truncate text-start text-meta text-ink-muted">
									{nameOf(row)}
								</span>
							) : null}
							{asked === "" ? null : (
								<span
									dir={contentDir(asked)}
									className="line-clamp-2 text-start text-body-sm font-medium break-words text-ink"
								>
									{asked}
								</span>
							)}
							<span className="text-start text-meta">
								<AskStateText state={state} />
								{row.urgent && !expanded ? (
									<span className="font-medium text-warning"> {messageRuntime.t("relay.asks.card.urgent")}</span>
								) : null}
							</span>
						</span>
						<Chevron open={expanded} />
					</button>
					<AskIdFoot askId={row.ask_id} className="shrink-0" align="title" />
				</div>
				{expanded ? (
					<AskCard
						row={row}
						sessionId={sessionOf(row)}
						nowMs={nowMs}
						hideState
						hideId
						onSettled={(settledKind) => settled(row, settledKind)}
						onDismissed={dismissed}
						onBusyChange={setCardBusy}
						answeredHere={settledIds.has(row.ask_id)}
						rereadAsk={() => rereadAsk(row.ask_id)}
					/>
				) : null}
			</div>
		);
	};

	/* THE LIVE REGIONS ARE MOUNTED BEFORE THEY HAVE TEXT, which is what makes a screen
	   reader speak a change (the host banner does the same): this header wrapper is
	   always drawn, and carries no padding of its own so an idle one is zero height. */
	/* ALWAYS DRAWN while the sheet is open, so the live region for the green line exists
	   before it has text (a region that mounts filled is not announced). Spacing is on
	   the children, not a `gap`, so an empty region adds no height. */
	const headerDetail = (
			<div className="flex flex-col">
				<div role="status" data-testid="ask-sheet-after-live" className="empty:hidden">
				{afterLine === null ? (
					/* THE LINE'S ROOM STAYS once a queue has shown it: when "Next: a-xxxx" lapses,
					   removing the row moved the open card up ~45 px under a reader about to tap it. */
					tall && keptAfterLine.current !== null ? (
						<div
							aria-hidden
							data-testid="ask-sheet-after-slot"
							className="invisible mx-3 mb-2 flex items-center gap-x-2 rounded-md border border-transparent px-3 py-2"
						>
							<span className="text-body-sm font-medium">✓</span>
							<span className="min-w-0 flex-1 text-start text-body-sm">{keptAfterLine.current}</span>
						</div>
					) : null
				) : (
					<div
						data-testid="ask-sheet-after"
						className="mx-3 mb-2 flex items-center gap-x-2 rounded-md border border-success-border bg-success-wash px-3 py-2"
					>
						<span aria-hidden className="text-body-sm font-medium text-success">
							✓
						</span>
						<span className="min-w-0 flex-1 text-start text-body-sm text-ink">{afterLine}</span>
						{/* The title already says "All caught up" but a title is not a live region:
						    the reader who asked for less motion keeps the sheet open and is told. */}
						{after?.phase === "done" ? (
							<span className="sr-only">{messageRuntime.t("relay.asks.queue.caught_up")}</span>
						) : null}
					</div>
				)}
				</div>
				{stripInBar ? null : <div className="px-3 pt-0 empty:hidden">{arrivedStrip}</div>}
				{navVisible ? (
					<div className="flex items-center gap-x-[4px] px-3 pb-2">
						{showStepper ? (
							<>
								{arrow(-1)}
								<span
									role="status"
									aria-label={messageRuntime.t("relay.asks.queue.position_label", {
										current: String(stepper.position ?? 0),
										total: String(stepper.total),
									})}
									data-testid="ask-sheet-position"
									className="shrink-0 px-[4px] text-center text-body font-medium text-ink"
								>
									{positionText}
								</span>
								{arrow(1)}
								<span className="flex-1" />
							</>
						) : (
							<span className="min-w-0 flex-1 text-start text-meta font-medium text-ink-muted">{sideLabel ?? ""}</span>
						)}
						{showToggle ? (
							<div className="ms-auto">
								<Segmented
									label={messageRuntime.t("relay.asks.queue.view_label")}
									panelId={panelId}
									value={shownView}
									onChange={chooseView}
									disabled={settleBusy}
									options={[
										{ value: "step", label: messageRuntime.t("relay.asks.queue.view_step"), id: tabId("step") },
										{ value: "list", label: messageRuntime.t("relay.asks.queue.view_list"), id: tabId("list") },
									]}
								/>
							</div>
						) : null}
					</div>
				) : null}
			</div>
	);

	return (
		<Sheet
			open={open}
			onClose={onClose}
			title={title}
			scrollerRef={scroller}
			closeFocusSignal={closeFocus}
			headerDetail={headerDetail}
			/* A QUEUE'S PANEL DOES NOT RESIZE: the card keeps its place when a strip rides in
			   or the Sent hold swaps the footer. */
			fixedHeight={tall ? QUEUE_PANEL_FRACTION : undefined}
			holdHeight={!tall && after !== null}
			/* THE ANSWERING CONTROLS ARE PINNED, outside the scroller: content may
			   scroll, the control that answers the card may not. The bar is empty (and
			   collapsed) unless the open ask has something to answer with.

			   ONLY WHILE A CARD IS DRAWN (QA Q-4): the sheet gives the scroller a
			   reading floor whenever it has a footer, so offering one on the empty and
			   loading states turned a one-line sheet into a blank slab. The bar mounts
			   with the card; `setBarEl` hands the card its portal target on the next
			   render, the same one-frame gap the always-mounted bar had on first open,
			   and clears it when the card goes. NOT DURING THE "SENT" HOLD: the answered
			   card stands as its receipt and offers nothing to press.

			   The bar is a flex column so the arrivals strip, portalled into it, can sit
			   above the card's own controls whatever order they mounted in. */
			footer={
				cardDrawn ? (
					<div ref={setBarEl} data-testid="asks-bar" className="flex flex-col px-3 py-2 empty:hidden" />
				) : undefined
			}
		>
			<div
				role="tabpanel"
				id={panelId}
				aria-labelledby={navVisible && showToggle ? tabId(shownView) : undefined}
				className="flex flex-col gap-3 p-3"
			>
				{/* The arrivals strip's announcement: mounted empty, filled when a question
				    arrives. The strip itself is the visible half. */}
				<div role="status" className="sr-only" data-testid="ask-sheet-arrived-live">
					{newIds.length > 0 ? arrivedText : ""}
				</div>
				{error ? (
					<div className="flex flex-col items-start gap-2">
						<p className="text-start text-body-sm text-danger">{error}</p>
						{/* A RETRY, because a hung or failed read must not leave the sheet
						   with closing as its only move (U6). */}
						<button
							type="button"
							onClick={() => void load()}
							className="flex min-h-11 items-center rounded-sm border border-control px-3 text-body-sm text-ink active:bg-surface"
						>
							{messageRuntime.t("relay.asks.sheet.retry")}
						</button>
					</div>
				) : null}
				{/* THE LOADING LINE IS NOT DECORATION: without it the sheet paints its
				    empty state while the read is still in flight, so "nothing waiting"
				    is shown about an answer that has not arrived yet. It is one line and
				    it disappears the moment the read settles. */}
				{!loaded && !error ? (
					<p className="text-body-sm text-ink-muted">{messageRuntime.t("relay.asks.sheet.loading")}</p>
				) : null}
				{/* THE RECEIPT IS NOT THE EMPTY STATE (agent review round 2, M1 = UX
				    round 2, U9). It used to render only when the list was empty, so a
				    dismissal from a queue of two acknowledged nothing at all; it now
				    sits above whatever remains — the place the card left — with the
				    empty state below it saying only that nothing is waiting.

				    AND IT STANDS DOWN ONCE ITS OWN ROW ARRIVES (SA-D8): the settled
				    card below states the same sentence, so keeping both would say one
				    thing twice. See `shownReceipt`. */}
				{shownReceipt ? (
					<p className="text-body-sm text-ink-muted" data-testid="ask-receipt">
						{messageRuntime.t(RECEIPT_KEY[shownReceipt.reason])}
					</p>
				) : null}
				{loaded && rows.length === 0 && !error && !shownReceipt ? (
					<p className="text-body-sm text-ink-muted" data-testid="ask-sheet-empty">
						{messageRuntime.t("relay.asks.sheet.empty")}
					</p>
				) : null}
				{/* STEP: the ask in front, ONE card — the reader came to read it, and it is
				    the one the pinned bar answers. LIST: one row per ask (waiting first, in
				    queue order), the timed-out ones under their own heading, then the
				    settled ones, which expand in place into their receipt. */}
				{shownView === "step" ? (
					openRow ? (
						<div
							{...swipeHandlers}
							/* The sent card is a receipt in waiting: nothing on it can be pressed or
							   changed while the hold runs, so a second send is not possible. */
							inert={after?.phase === "sent" || undefined}
							style={{ touchAction: swipeable ? "pan-y" : undefined }}
						>
							<AskCard
								key={`${sessionOf(openRow)}:${openRow.ask_id}`}
								row={openRow}
								sessionId={sessionOf(openRow)}
								nowMs={nowMs}
								footerSlot={after?.phase === "sent" ? null : barEl}
								lead={leadOf(openRow)}
								focusQuestion={focusAsk === openRow.ask_id}
								onFocused={() => setFocusAsk(null)}
								onSettled={(kind) => settled(openRow, kind)}
								onDismissed={dismissed}
								onBusyChange={setCardBusy}
								answeredHere={settledIds.has(openRow.ask_id)}
								rereadAsk={() => rereadAsk(openRow.ask_id)}
							/>
						</div>
					) : null
				) : (
					<>
						{waitingRows.map((row) => collapsedRow(row, false))}
						{lapsedRows.length > 0 ? (
							<>
								<h3 className="pt-1 text-meta font-medium text-ink-muted">
									{messageRuntime.t("relay.asks.queue.timed_out")}
								</h3>
								{lapsedRows.map((row) => collapsedRow(row, false))}
							</>
						) : null}
						{settledRowsBand.length > 0 ? (
							<>
								<h3 className="pt-1 text-meta font-medium text-ink-muted">
									{messageRuntime.t("relay.asks.sheet.settled")}
								</h3>
								{settledRowsBand.map((row) => collapsedRow(row, true))}
							</>
						) : null}
					</>
				)}
			</div>
			{stripInBar && arrivedStrip && barEl ? createPortal(arrivedStrip, barEl) : null}
		</Sheet>
	);
}
