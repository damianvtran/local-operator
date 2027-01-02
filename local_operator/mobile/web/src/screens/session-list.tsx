import { confirmsRead, listReceipt } from "../lib/completion-receipt";
import {
	isAckablePassiveUnread,
	isDirectUnreadError,
	isPassiveUnread,
	isSessionAsking,
	isSessionBlockingGate,
	isSessionNeedsYou,
	isSessionUrgentNotice,
	isSessionWedged,
	sessionSections,
	sortNeedsYouRows,
	unreadReply,
} from "../lib/session-sections";
import { contentDir } from "../lib/content-direction";
import { useScrollCues } from "../lib/use-scroll-cues";
import { usePriorityFit } from "../lib/use-priority-fit";
/**
 * Session list (`#/`) — the phone's home. One card per live session, kept
 * current by the list SSE; footer row with new session, past sessions,
 * projects and the theme picker.
 *
 * The unread pile gets ONE gesture (issue #2016): a `mark all N read` control
 * rides above the sections only while the daemon's unread aggregate is
 * non-empty, clearing every rendered completion in a single write.
 *
 * Streaming, decisions and failures keep the state slot. A separate dot can
 * announce an unread answer without replacing that state.
 *
 * The daemon owns the facts and broad badge. The reader's calendar owns
 * date sections; a new ambient completion cannot promote a row into Unread.
 */
import {
	useCallback,
	useEffect,
	useLayoutEffect,
	useRef,
	useState,
	type Ref,
} from "react";
import {
	getAttentionUnread,
	getDirectories,
	getTags,
	HttpError,
	markAllSeen,
	setSessionPin,
	setSessionTemporary,
} from "../api";
import { ProjectsSheet } from "../components/projects-sheet";
import { SessionTagLine } from "../components/session-tag-line";
import { Drawer, type DrawerItem } from "../components/ui/drawer";
import { ChromeIcon } from "../components/ui/chrome-icon";
import { BrandMark } from "../components/ui/brand-mark";
import { Snackbar } from "../components/ui/snackbar";
import { Chip } from "../components/ui/chip";
import { AsksSheet } from "../components/asks-sheet";
import { UsageSheet } from "../components/usage-sheet";
import { SessionGroupToggle } from "../components/session-group-toggle";
import { SessionTagsSheet } from "../components/session-tags-sheet";
import { Sheet } from "../components/ui/sheet";
import { Spinner } from "../components/spinner";
import { markPendingFocus } from "../lib/pending-focus";
import { badgeText, inboxServed } from "../lib/notifications";
import { navigate, useRouteGuard } from "../router";
import { useSessionStart } from "../lib/session-start";
import { useListPrefetch } from "../lib/session-prefetch";
import {
	applySessionPin,
	clearSessionPinMark,
	getLastViewedSession,
	messageRuntime,
	notificationsBadge,
	publishMarkNotice,
	retainSessionListStream,
	useCapabilities,
	useMarkNotice,
	useNotificationsBlock,
	usePinMarks,
	useLocaleSnapshot,
	useSessions,
} from "../store";
import { WideViewButton } from "../components/wide-view-button";
import { applyTheme, getTheme, THEMES } from "../theme";
import { shortenHome } from "../lib/format";
import { MARK_DATA_URI } from "../lib/mark";
import { clampPinReason, pinRefusalReason } from "../lib/pin-refusal";
import { getGroupTags, setGroupTags } from "../lib/session-group-pref";
import { groupByPrimaryTag, hasGroupedRows } from "../lib/session-grouping";
import type { SessionSummary, TagCatalogueEntry } from "../types";
import { cn } from "../lib/cn";
import {
	partitionTemporary,
	readTemporary,
	SESSION_TEMPORARY_CODE,
	temporaryChatsEnabled,
	temporaryGroupOpen,
	temporaryRowLabel,
} from "../lib/temporary";
import { AvatarWithStatus, useAgentAvatar } from "../components/agent-avatar";

/** What a successful bulk clear says it did — naming every bucket it missed.

    THE THREE BUCKETS ARE THE RECEIPT, per the shared rule
    (``AttentionStore.acknowledge_many``): a count that silently dropped the
    leftovers would be the silent partial success the design refuses, so
    ``superseded`` and ``unknown`` are named whenever they are non-zero. The
    sentences are the TUI's own (``tui/app.py`` ``_notifications_cleared``),
    phone-terse where the terminal pads. */
function markAllReceipt(read: number, superseded: number, unknown: number): string {
	const parts: string[] = [];
	if (read > 0) parts.push(`Marked ${read} read.`);
	if (superseded > 0) {
		parts.push(
			superseded === 1
				? "1 has a newer result and stays unread."
				: `${superseded} have newer results and stay unread.`,
		);
	}
	if (unknown > 0) {
		parts.push(
			unknown === 1
				? "1 could not be found on this machine and stays unread."
				: `${unknown} could not be found on this machine and stay unread.`,
		);
	}
	return parts.join(" ") || "Nothing to clear.";
}

/** A failed bulk clear, in the reader's words (UX round 1, U5).

    ``fetch`` rejects with a bare ``TypeError`` whose message is browser-ese
    ("Failed to fetch"), and that string would be the only account the reader
    gets of a clear that did not happen — so it must name what happened and what
    to do. Any other failure keeps the daemon's own message, which is already a
    sentence. */
function markAllFailure(error: unknown): string {
	const message = error instanceof Error ? error.message : String(error);
	const unreachable =
		message === "" ||
		/failed to fetch|networkerror|load failed|network request failed/i.test(message);
	const reason = unreachable ? "the daemon could not be reached" : message;
	return `Nothing was cleared — ${reason}. Try again.`;
}

/** The shared noun for a delegated child, in the singular at one.

    "subagent" and not "agent": that is the record's own field name, the word
    `/info` tallies in and the word the TUI's own stop notice uses. "Agent"
    alone is ambiguous in a product with an "Agents" page of reusable PROFILES.
    Singular at 1 matches the `Scheduled (1 wake)` style the rest of the product
    uses. */
function subagentNoun(n: number): string {
	return n === 1 ? "subagent" : "subagents";
}

/** Past this, the chip stops spelling the count and CAPS it.

    A `shrink-0` chip is paid for by the row's name, and the name is the row's
    identity while the count is context (UX round 1, U4 — the 360px frame shows
    `Parent at capacity, twelve parked …` truncated to ~31 cells beside a
    12-cell chip). Three digits is where that trade stops being worth making,
    and the exact figure is one tap away in the session view's roster header. */
const COUNT_CAP = 99;

/** The end-cluster chip for a session's delegated children.

    IT COUNTS `running + queued` BY DESIGN, which is deliberately NOT how the
    catalogue label counts: `CatalogEntry.status` prints `2 subagents running ·
    1 queued`, the precise form for a row with room for a sentence. This chip
    has room for a number, and the number it must agree with is the one the
    SESSION VIEW shows after a tap — the roster header prints
    `{running}/{direct.length} running`, and both sides of that come from the
    folded projection, where a parked child is drawn as running
    (`mobile/projection.py` maps `queued` to the `running` mobile status).

    So `1 running + 1 queued` reads `2 subagents` here and `2/2 running` there:
    one number for one population across the tap (UX round 1, U2, which caught
    the two disagreeing). The fold itself — queued drawn as running — is a
    pre-existing presentation in a different subsystem, recorded on the PR as a
    deferred finding rather than changed here.

    The noun is always present, including for a parent with nothing running,
    where the count-only form would have read `3 queued` and left the reader to
    guess WHAT was queued (UX round 1, U3). */
function delegatedChip(children: number): string {
	const shown = children > COUNT_CAP ? `${COUNT_CAP}+` : String(children);
	return `${shown} ${subagentNoun(children)}`;
}

function SessionCard({
	s,
	home,
	pinned,
	elevated = false,
	onLongPress,
	onIntent,
	ref,
	temporaryLabel,
}: {
	s: SessionSummary;
	home: string;
	/** A temporary row's countdown or hold reason (`lib/temporary`), leading its
	    meta line behind the dashed mark. Absent on every ordinary row. */
	temporaryLabel?: { text: string; warning: boolean };
	/* The pin as RENDERED — the user's unanswered mark over the daemon's
	   confirmed flag. A separate input from `s.pinned` on purpose: a row may
	   show its ★ long before the daemon confirms the pin, and the mark must
	   never be mistaken for the fact that decides which section the row renders
	   in. */
	pinned: boolean;
	/** True when this card is currently elevated inside the `Needs you` section
	    so pinned rows keep a quiet inline ★ beside their title. */
	elevated?: boolean;
	/* A long-press opens the pin action sheet for this row. Passed in rather
	   than handled here so the card stays a pure presentation of one summary and
	   the gesture's timer lives with the screen that owns the sheet — and so the
	   card can be rendered in a test with no gesture machinery at all. */
	onLongPress?: () => void;
	/* Hover intent: the reader is reaching for this row. The screen warms its
	   seed from this; hover-capable pointers only (a tap is an open). */
	onIntent?: () => void;
	/* FLIP anchor: the list measures every card before/after a reorder so it
	   can settle it into its new slot instead of teleporting it. */
	ref?: Ref<HTMLButtonElement>;
}) {
	/* A POINTER, NOT A HOVER: a phone has no hover, so a long-press is the one
	   gesture that reliably means "more actions for this row" without a visible
	   control on every card (which would cost width the title needs). A press
	   that moves — a scroll — CANCELS the timer, or a flick through the list
	   would open the sheet on whatever row the finger happened to pass over. */
	const pressTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
	const pressedAt = useRef<{ x: number; y: number } | null>(null);
	/* Set by the long-press firing; read and reset by the click that follows it. */
	const suppressClick = useRef(false);
	const cancelPress = () => {
		if (pressTimer.current !== null) {
			clearTimeout(pressTimer.current);
			pressTimer.current = null;
		}
		pressedAt.current = null;
	};
	/* CLEANUP ON UNMOUNT (review round 1, MINOR 2). The list re-renders rows
	   constantly, and a press in flight when a row unmounts — or when the whole
	   screen is left by a navigation — would otherwise fire its ``setTimeout``
	   against a torn-down tree: ``onLongPress`` would open a sheet for a row that
	   is no longer on screen. */
	useEffect(() => cancelPress, []);
	const onPointerDown = (event: React.PointerEvent) => {
		if (!onLongPress) return;
		/* A NEW PRESS CLEARS THE SUPPRESSION, so it can never outlive the gesture
		   that set it (review round 1, NIT 1). Without this a long-press whose
		   finger lifted off the card (a ``pointerleave`` with no following click)
		   left the flag set, and the user's NEXT genuine tap was swallowed. */
		suppressClick.current = false;
		pressedAt.current = { x: event.clientX, y: event.clientY };
		pressTimer.current = setTimeout(() => {
			pressTimer.current = null;
			/* A long-press must not ALSO fire the card's onClick and navigate:
			   `cancelPress` clears the timer on pointerup, and this flag is what
			   tells the click handler to stand down. */
			suppressClick.current = true;
			onLongPress();
		}, 450);
	};
	const onPointerMove = (event: React.PointerEvent) => {
		const start = pressedAt.current;
		if (start === null) return;
		/* 10px of travel is a scroll, not a press held still. */
		if (Math.hypot(event.clientX - start.x, event.clientY - start.y) > 10) {
			cancelPress();
		}
	};
	/* THE MIRRORED WORD, AND WHEN IT IS RETIRED (UX round 1, U4 = agent review
	   round 1, R3). `pending_kind === "ask"` is the daemon's projection of the
	   LEGACY single-slot mirror — the same card the session screen already
	   refuses to draw twice once `asks` is published (§4's client rule N3). The
	   rule applies to the WORD too: with `asks_open` present this row rendered
	   "question" immediately followed by its own asks chip, two quantities for
	   one queue under two spellings. The mirrored word survives only where the
	   asks field is ABSENT, which is exactly the old-client skew it exists for. */
	const mirroredAskWord = s.pending_kind === "ask" && s.asks_open === undefined;
	const pendingLabel =
		s.pending_kind === "approval"
			? messageRuntime.t("relay.chrome.row.approval")
			: mirroredAskWord
				? messageRuntime.t("relay.chrome.row.question")
				: isSessionBlockingGate(s)
					? messageRuntime.t("relay.chrome.row.question")
					: null;
	const decision = Boolean(isSessionBlockingGate(s) && pendingLabel);
	const asking = isSessionAsking(s);
	const urgent = isSessionUrgentNotice(s);
	const wedged = isSessionWedged(s);
	const unread = unreadReply(s);
	const failed = isDirectUnreadError(s);
	/* The delegated-work counts, normalised once, and the derived state the slot
	   ladder and the chip both read.

	   `null` (or a field an older daemon never sent) means THE DAEMON DID NOT
	   REPORT A COUNT, which is not the same fact as zero children: a durable-only
	   row has no live record to read, and a pre-field record has no field. Both
	   arms below stay silent about it — no mark, no chip — rather than rendering
	   "0", which would tell the operator there are no subagents on a session the
	   phone never managed to ask.

	   "Queued with nothing running" COUNTS as delegating. A child parked waiting
	   for a capacity slot is not spending anything, but the parent is certainly
	   not idle, and that is the one shape a reader cannot infer from the running
	   count alone.

	   A LEAVING SESSION ADVERTISES NOTHING (UX round 1, U1). A signalled runtime
	   is still working — that is what makes it leave politely — and its children
	   are still running, but the phrase the list itself prints for that row is
	   "Leaving…", so a mark drawn from the counts alone would say two things at
	   once. The daemon already refuses to REPORT counts for an entry it cannot
	   vouch for (a degraded dial, a stopped heartbeat, a runtime on its way out —
	   `_advertisable_counts`); this gate is what covers a client talking to a
	   build that predates that refusal. */
	const leaving = Boolean(s.leaving);
	const running = typeof s.subagents_running === "number" ? s.subagents_running : null;
	const queued = typeof s.subagents_queued === "number" ? s.subagents_queued : null;
	const children = (running ?? 0) + (queued ?? 0);
	const delegating = !leaving && !wedged && children >= 1;
	// A job or wait keeps a non-streaming row busy even in groups without a
	// Running heading. Gates, wedged runtimes and children already have more specific marks.
	const working = !wedged && (s.streaming || Boolean((s.running || s.background_work) &&
		!decision && !delegating && !leaving && !s.degraded && !s.ended));
	const visibleError = failed && !working && !wedged;
	const hasPassiveNotify = (s.agent_unread_at_ms ?? 0) > 0 && !urgent;
	// A visible failure or urgent mark already says more than a dot. Restore the
	// dot if a decision/work/failure owns the slot and an independent passive reply exists.
	const showDot = unread && (!visibleError || decision || working || hasPassiveNotify) &&
		(!urgent || Boolean(s.unseen && s.human_unread?.completion_token && s.human_unread.kind !== "error"));
	const slotOccupiedByNeedsYou = decision || wedged || visibleError || asking || urgent;
	/* The second line's cwd half, computed once so the D1 reservation below can
	   test emptiness against exactly what is rendered. */
	const cwd = s.cwd ?? ""; // Peer summaries don't publish a local path.
	const cwdText = (home ? shortenHome(cwd, home) : cwd).split("/").filter(Boolean).at(-1) ?? "";
	/* The bound agent's picture; `avatar.url` is null again if it failed to load,
	   and the row then lays out exactly as a pictureless one. */
	const avatar = useAgentAvatar(s.agent_id, s.avatar_sha256);
	return (
		<button
			ref={ref}
			type="button"
			onPointerEnter={(event) => {
				if (event.pointerType === "mouse") onIntent?.();
			}}
			onPointerDown={onPointerDown}
			onPointerMove={onPointerMove}
			onPointerUp={cancelPress}
			onPointerLeave={cancelPress}
			onPointerCancel={cancelPress}
			/* THE SAME REQUEST, WITHOUT A POINTER. A end-click and the platform's
			   long-press context menu both mean "actions for this row", so they open
			   the sheet instead of being swallowed. */
			onContextMenu={(event) => {
				event.preventDefault();
				onLongPress?.();
			}}
			/* Shift+F10 and the dedicated ContextMenu key are the keyboard's version
			   of that request. Enter and Space are deliberately NOT here: on this
			   control they activate the row and open the conversation, and making them
			   also open a sheet would leave one key with two meanings. */
			onKeyDown={(event) => {
				if (
					(event.key === "F10" && event.shiftKey) ||
					event.key === "ContextMenu"
				) {
					event.preventDefault();
					onLongPress?.();
				}
			}}
			aria-haspopup="dialog"
			aria-keyshortcuts="Shift+F10"
			onClick={() => {
				if (suppressClick.current) {
					suppressClick.current = false;
					return;
				}
				navigate(`/s/${encodeURIComponent(s.session_id)}`);
			}}
			className="group flex min-h-14 w-full flex-col justify-center gap-0.5 ps-4 pe-11 py-2 text-start select-none active:bg-surface"
		>
			<div className="flex items-center gap-2">
				{/* ONE reserved indicator slot serving every state, so every title
				    starts at the same x forever — indicators change colour,
				    never geometry.

				    The slot is sized to the LARGEST occupant (the 12px spinner)
				    and the 6px dot is centred inside it. Rendering the spinner
				    BESIDE the slot, as this did before, defeated the whole point:
				    a streaming row paid slot + gap + spinner and its title sat
				    ~19.5px right of every other row's, so the reserved-slot
				    promise held for three states and broke on the fourth — the
				    one that changes most often. Spinner itself is untouched; it
				    is a shared component and its own size is correct.

				    THE LADDER decides what occupies the slot, not `streaming`.
				    An approval gate runs INSIDE a turn (the harness blocks in
				    _execute_tool_calls, between agent_start and agent_end), so
				    the ordinary "may I run this?" carries streaming AND pending
				    at once. Testing `streaming` first therefore replaced the red
				    pulse with a neutral spinner on exactly the loudest state in
				    the ladder — the pulse is the only motion reserved for danger,
				    and it was being spent on ordinary work. Decision wins the
				    slot; "working" is still carried on that row by the title's
				    shimmer (applied below whenever `working`), which is
				    sufficient and costs no geometry — a second mark would have
				    to come out of the same 12px box the alignment depends on. */}
				{/* THE AGENT'S PICTURE, when the row's session is bound to an agent
				    that has one. The status slot below is passed in UNCHANGED and kept
				    as a corner badge (see `components/agent-avatar.tsx`): status must
				    stay legible, so the picture never replaces the ladder. A row with
				    no picture renders the slot exactly as before. */}
				<AvatarWithStatus
					avatar={avatar}
					hasStatus={decision || working || visibleError || wedged || asking || urgent || unread || delegating}
					status={
					<span
						className="flex size-3 shrink-0 items-center justify-center"
						aria-hidden={!decision && working ? undefined : true}
					>
						{decision ? (
							<span className="lo-pulse inline-block size-1.5 rounded-full bg-danger" />
						) : working ? (
							/* The obvious in-progress mark beside the title: a small
							   loading wheel, not just the text sweep — the sweep alone
							   was too subtle to catch at a glance. */
							<Spinner />
						) : visibleError ? (
							<span className="text-danger">×</span>
						) : asking || wedged || urgent ? (
							<span className="inline-block size-1.5 rounded-full bg-warning" />
						) : showDot && !delegating ? (
							<span data-unread-dot="" className="inline-block size-1.5 rounded-full bg-accent" />
						) : delegating ? (
							<span className="flex items-center gap-[2px]">
								<span className="inline-block size-1 rounded-full bg-accent" />
								<span className="inline-block size-1 rounded-full bg-accent" />
							</span>
						) : (
							<span className="inline-block size-1.5 rounded-full bg-transparent" />
						)}
					</span>
					}
				/>
				{decision && working ? (
					/* The "working" announcement for assistive tech, carried as TEXT
					   rather than as a mark in the slot. The spinner owns
					   role="status" aria-label="working" and covers every OTHER
					   streaming row; but the ladder gives the slot to the danger
					   dot on a decision+streaming row and hides the slot there, so
					   a screen-reader user heard the pending word and nothing about
					   the turn being mid-flight — the shimmer is a pure CSS paint
					   and conveys nothing to AT. Rendered ONLY for that row, so a
					   plain streaming row is not announced twice. Zero geometry
					   cost: sr-only is clipped out of the layout, so this cannot
					   revive the title shift D2 fixed. */
					<span className="sr-only" role="status">
						{messageRuntime.t("relay.chrome.session.subtitle.working_plain")}
					</span>
				) : null}
				<span
					dir={contentDir(s.conversation_name || "untitled")}
					className={cn(
						"min-w-0 flex-1 truncate text-body font-medium",
						working && "lo-shimmer",
					)}
				>
					{s.conversation_name || "untitled"}
				</span>
				{elevated && pinned ? (
					<span aria-hidden className="shrink-0 text-meta text-ink-dim">★</span>
				) : null}
				{decision && pendingLabel ? <span className="max-w-[40%] truncate text-meta text-danger">{pendingLabel}</span>
					: wedged ? <span className="shrink-0 text-meta text-warning">{messageRuntime.t("relay.chrome.session.subtitle.not_answering")}</span>
					: visibleError ? <span className="shrink-0 text-meta text-danger">{messageRuntime.t("relay.chrome.row.error")}</span>
					: s.ended ? <span className="shrink-0 text-meta text-ink-dim">{messageRuntime.t("relay.chrome.session.subtitle.ended")}</span>
					: s.degraded ? <span className="shrink-0 text-meta text-ink-dim">{messageRuntime.t("relay.chrome.session.subtitle.not_answering")}</span> : null}
				{urgent ? (
					<span className="inline-flex shrink-0 items-center gap-1 text-meta text-warning">
						<svg width="12" height="10" viewBox="0 0 12 10" fill="currentColor" aria-hidden="true">
							<rect x="0" y="6" width="2.5" height="4" rx="0.75" />
							<rect x="4.75" y="3" width="2.5" height="7" rx="0.75" />
							<rect x="9.5" y="0" width="2.5" height="10" rx="0.75" />
						</svg>
						<span>{messageRuntime.t("relay.chrome.row.urgent")}</span>
					</span>
				) : null}
				{s.asks_open && s.asks_open > 0 ? <span role="img" className="shrink-0 text-meta tabular-nums text-warning"
					aria-label={messageRuntime.t("relay.asks.dock.waiting", { count: s.asks_open })}>{s.asks_open}?</span>
					: asking && s.pending_queued ? <span role="img" className="shrink-0 text-meta text-warning"
						aria-label={messageRuntime.t("relay.asks.pending.kind_question")}>?</span> : null}
				{/* Keep the state slot for a decision, error, ask/urgent/wedged or live work.
				    In that case the same small reply dot rides beside the title instead. */}
				{showDot && (slotOccupiedByNeedsYou || working || delegating) ?
					<span data-unread-dot="" aria-hidden className="size-1.5 shrink-0 rounded-full bg-accent" /> : null}
				{unread ? <span className="sr-only">{messageRuntime.t("relay.chrome.list.section.unread")}</span> : null}
				{/* The optimistic pin MARK remains observable while the daemon alone
				    owns section membership; hiding its glyph must not erase the
				    acknowledgement of a press awaiting confirmation. */}
				{pinned ? <span aria-label={messageRuntime.t("relay.chrome.list.section.pinned")} className="sr-only">★</span> : null}
			</div>
			{/* THE CONVERSATION'S TAGS, as a LABEL under the title row.

			    Static by construction: the whole card is one button, so an
			    interactive chip here would nest a control in a button. Assignment is
			    the long-press sheet; this line only says what the row carries.

			    NO LINE WHEN UNTAGGED — not an empty one. A placeholder would add a
			    line box to every untagged row and make the list's density depend on
			    which conversations happen to be tagged, the same defect class the
			    blank second line had. A tagged row grows by exactly one line. */}
			{/* The second line starts under the title: slot (12px) + gap = ps-5, or the
			    24px picture + gap = ps-8 on a row that draws one. */}
			<div className={cn("flex min-w-0 items-center gap-2 text-meta tabular-nums text-ink-dim", avatar.url ? "ps-8" : "ps-5")}>
				{temporaryLabel ? (
					<span data-temporary-label="" className={cn("flex shrink-0 items-center gap-1", temporaryLabel.warning && "text-warning")}>
						<ChromeIcon name="temporary" size={12} />
						<span>{temporaryLabel.text}</span>
					</span>
				) : null}
				<SessionTagLine tags={s.tags ?? []} primary={s.primary ?? null} className="max-w-[45%] shrink-0" />
				<span dir={contentDir([
					working ? messageRuntime.t("relay.chrome.session.subtitle.working_plain") : null,
					delegating ? delegatedChip(children) : null,
					s.todos_open ? `${s.todos_open} todo` : null,
					!s.tags?.length ? cwdText : null].filter(Boolean).join(" · ") || "\u00a0")} className="min-w-0 truncate">{[
					working ? messageRuntime.t("relay.chrome.session.subtitle.working_plain") : null,
					delegating ? delegatedChip(children) : null,
					s.todos_open ? `${s.todos_open} todo` : null,
					!s.tags?.length ? cwdText : null].filter(Boolean).join(" · ") || "\u00a0"}</span>
				{s.opened_by != null ? <span className="ms-2 shrink-0"><span className="sr-only">opened by </span>agent</span> : null}
			</div>
		</button>
	);
}

function ThemePicker({
	open,
	onClose,
	children,
}: {
	open: boolean;
	onClose: () => void;
	children?: React.ReactNode;
}) {
	const [current, setCurrent] = useState(getTheme);
	return (
		<Sheet open={open} onClose={onClose} title={messageRuntime.t("relay.chrome.drawer.appearance")}>
			<div className="flex flex-col p-2">
				{/* The wide-view preference moved here when the Library entry made the
				    footer six controls wide: measured at 360px the six-control row ran
				    372px against a 360px footer, clipping `wide`. Both preferences are
				    per-phone display settings, so one sheet is where they belong; the
				    component stays shared with the session header. */}
				<div className="pb-1">
					<WideViewButton className="w-full" />
					{children}
				</div>
				{THEMES.map((t) => (
					<button
						key={t.id}
						type="button"
						onClick={() => {
							applyTheme(t.id);
							setCurrent(t.id);
						}}
						className="flex min-h-11 items-center gap-2 rounded-sm px-2 text-start active:bg-surface"
					>
						<span
							className={cn(
								"w-4 shrink-0 font-mono text-mono-sm",
								t.id === current ? "text-accent" : "text-ink-disabled",
							)}
							aria-hidden
						>
							{t.id === current ? "✓" : ""}
						</span>
						<span className="min-w-0 flex-1">
							<span dir={contentDir(t.name)} className="block truncate text-body">
								{t.name}
							</span>
							<span dir={contentDir(t.description)} className="block truncate text-meta text-ink-dim">
								{t.description}
							</span>
						</span>
					</button>
				))}
			</div>
		</Sheet>
	);
}

/* The daemon's own words for a refused pin come from `lib/pin-refusal` — shared
   with the session view so one refusal cannot grow two sentences (batch 2, U2). */

/* ------------------------------------------------------------------ */
/* The frame hand-off and the FLIP settle                              */
/* ------------------------------------------------------------------ */

/** A card's top in LAYOUT space: `offsetTop` summed up the offsetParent chain.

    WHY NOT `getBoundingClientRect`. A rect is where the card is PAINTED, so it
    includes the CSS transform the settle itself is running — on a commit
    inside the 180ms window, re-measuring the rect read the settle's own
    in-flight transform as movement (the mirrored jump this change removes) —
    and it moves with the reader's scroll, which must not read as a layout
    change either. Layout offsets cannot see either: measured on the jitter
    rig, a 173px scroll moved a card's rect (397.2 → 224.2) and left its
    offset chain at 397.0. */
function layoutTop(el: HTMLElement): number {
	let top = 0;
	let node: HTMLElement | null = el;
	while (node) {
		top += node.offsetTop;
		node = node.offsetParent as HTMLElement | null;
	}
	return top;
}

/** The card's CURRENT translateY in px, mid-transition value included (the
    computed matrix interpolates while a settle runs). 0 when nothing is set,
    and in non-DOM environments, where DOM geometry does not exist. */
function translateYOf(el: HTMLElement): number {
	if (typeof DOMMatrixReadOnly === "undefined") return 0;
	const transform = getComputedStyle(el).transform;
	if (!transform || transform === "none") return 0;
	try {
		return new DOMMatrixReadOnly(transform).f;
	} catch {
		return 0;
	}
}

/** The settle's own transition, in one place: the invert, a touch's resume and
    the shared duration/easing can never drift apart. */
const SETTLE_TRANSITION =
	"transform var(--transition-duration-base, 180ms) var(--ease-out-quart, ease-out)";

/** Plays a card from its current pose — the settle's inversion, or the pose a
    touch froze it at — back to its layout slot. The transition is stripped on
    `transitionend` so a later settle starts from a clean element, and the
    handler checks the TARGET because `transitionend` BUBBLES: an unrelated
    transition inside the card can end, and acting on that event would
    strip the transform transition mid-settle. */
function releaseCard(el: HTMLButtonElement): void {
	el.style.transition = SETTLE_TRANSITION;
	el.style.transform = "";
	const done = (event: TransitionEvent) => {
		if (event.target !== el) return;
		el.style.transition = "";
		el.removeEventListener("transitionend", done);
	};
	el.addEventListener("transitionend", done);
}

/** Writes ONE settle on one card: invert the move with no transition, force
    the inverted position to commit as a style, then play it back to zero. */
function settleCard(el: HTMLButtonElement, dy: number): void {
	el.style.transition = "none";
	el.style.transform = `translateY(${dy}px)`;
	/* Force the inverted position to commit as a style before the
	   transition property returns, or the browser collapses both
	   writes and the card jumps straight to its new slot. */
	void el.offsetHeight;
	releaseCard(el);
}

/** The rows the list PAINTS: every store frame lands in a one-slot buffer,
    applied on the next animation frame — at most one application per frame —
    and NOT AT ALL while a pointer is down on the list.

    WHY BOTH PROPERTIES (both operator-reported, both measured on this
    change's own rig):

    * A frame applied between `pointerdown` and `pointerup` reorders the DOM
      under the finger; the row slides out, and the tap's synthesised click
      then resolves to whatever is underneath — the container — so the tap
      opens nothing. Measured on the rig: a reorder plus two frames landing
      mid-touch moved the tapped row 51px and `location.hash` stayed `#/`;
      with the buffer held it does not move during the touch and the tap
      navigates. The buffer is applied on the NEXT ANIMATION FRAME after the
      release, not inside the pointerup handler: a reorder applied in that
      handler re-renders before the browser dispatches the tap's click,
      which puts the moved target back in the click's path one event later.

    * The daemon pushes a list frame per projection update — ~24-30/s while a
      runtime streams (30.4/s measured over 60s on this rig) — each a new
      array, so applying them the instant they arrive re-rendered (and, before
      the settle's own fix, re-settled a moving row) several times between two
      painted frames. One application per animation frame coalesces a burst
      into one.

    A finger that lifts where the list never hears it must not freeze the
    list forever: the release listens on `window` for `pointerup` /
    `pointercancel`, and on `blur` / `visibilitychange` for a browser that
    takes the gesture away (a call, a tab switch) without a cancel. Pointer
    ids are tracked in a Set so the hold ends when the LAST finger lifts.

    THE HOLD COVERS MOTION, NOT JUST FRAMES (UX round 1, U32). The buffer
    stops moves a NEW frame would start; a settle already gliding when the
    finger lands is still a moving target under it — measured on the rig,
    presses landing while a multi-slot settle glided opened the WRONG session
    (the pressed row travelled 16.9-196.0px under a 120-300ms press, on every
    try; 0 of 10 wrong on a settled list), and the tap is right once the row
    cannot move at all. `onHoldChange` is the screen's cue: on the first
    finger down it pins every mid-settle card where it currently paints, and
    the release plays each its one remaining glide. The screen's settle
    effect pins too, for a settle that would otherwise START mid-hold — one
    invariant under both: a row cannot move under a finger, whatever started
    the move. */
function usePaintedRows(
	sessions: SessionSummary[],
	onHoldChange: (held: boolean) => void,
): {
	rows: SessionSummary[];
	onListPointerDown: (event: { pointerId: number }) => void;
} {
	const [rows, setRows] = useState(sessions);
	const latest = useRef(sessions);
	latest.current = sessions;
	const pointers = useRef(new Set<number>());
	const frame = useRef<number | null>(null);
	/* Read through a ref: the callback closes over element state by identity,
	   and the window listeners below are mounted once. */
	const holdChange = useRef(onHoldChange);
	holdChange.current = onHoldChange;

	/* One scheduled application at a time. A hold BLOCKS the apply instead of
	   rescheduling it: the release is what schedules, so everything that
	   arrived during a touch collapses to one application on the frame after
	   the lift. */
	const schedule = () => {
		if (pointers.current.size > 0 || frame.current !== null) return;
		frame.current = requestAnimationFrame(() => {
			frame.current = null;
			if (pointers.current.size > 0) return;
			setRows(latest.current);
		});
	};

	useEffect(() => {
		if (sessions !== rows) schedule();
	});

	useEffect(() => {
		const release = (event: PointerEvent) => {
			if (!pointers.current.delete(event.pointerId)) return;
			if (pointers.current.size === 0) {
				holdChange.current(false);
				schedule();
			}
		};
		const releaseAll = () => {
			if (pointers.current.size === 0) return;
			pointers.current.clear();
			holdChange.current(false);
			schedule();
		};
		window.addEventListener("pointerup", release);
		window.addEventListener("pointercancel", release);
		window.addEventListener("blur", releaseAll);
		document.addEventListener("visibilitychange", releaseAll);
		return () => {
			window.removeEventListener("pointerup", release);
			window.removeEventListener("pointercancel", release);
			window.removeEventListener("blur", releaseAll);
			document.removeEventListener("visibilitychange", releaseAll);
			if (frame.current !== null) cancelAnimationFrame(frame.current);
			frame.current = null;
			pointers.current.clear();
		};
	}, []);

	/* Stable across renders (round-1 review, N2): the handler reaches
	   everything through refs, so `<main>`'s prop identity never churns. */
	const onListPointerDown = useCallback((event: { pointerId: number }) => {
		/* The FIRST finger down pauses the list — frames and motion both;
		   later fingers join the same hold. */
		if (pointers.current.size === 0) holdChange.current(true);
		pointers.current.add(event.pointerId);
	}, []);

	return { rows, onListPointerDown };
}

export function SessionListScreen() {
	/* A live language write changes copy this screen has already painted; the
	   snapshot is the ONE locale authority, so subscribing repaints it (QA Q-1). */
	useLocaleSnapshot();
	const { sessions, connected, revision } = useSessions();
	const capabilities = useCapabilities();
	const notificationsBlock = useNotificationsBlock();
	/* FLIP settle state: per session id, the card ELEMENT measured last time and
	   its top in LAYOUT space (see `layoutTop`). The element is part of the
	   record because a pin LIFT remounts a card under another section — a new
	   element must appear in place, never glide across the screen. */
	const cardRefs = useRef(new Map<string, HTMLButtonElement>());
	// Lifting a row across section parents remounts both buttons. Restore only
	// the control that actually held focus, never a sheet or search field.
	const detachedFocus = useRef<{ id: string; more: boolean } | null>(null);
	const prevCards = useRef(
		new Map<string, { el: HTMLButtonElement; top: number }>(),
	);
	/* Cards a touch has PAUSED (id → the pose they were pinned at), so the
	   release plays exactly those the rest of the way. */
	const frozenSettles = useRef(new Map<string, number>());
	/* Whether a finger is down RIGHT NOW. The settle effect reads it: a move
	   that lands mid-hold is PINNED, never glided (see `freezeSettles`). */
	const holdActive = useRef(false);

	/* A FINGER PAUSES THE LIST'S MOTION, NOT JUST ITS FRAMES (UX round 1,
	   U32). The frame hand-off stops moves a new frame would start; a settle
	   already gliding when the finger lands is still a moving target under it —
	   measured on the rig, presses landing while a multi-slot settle glided
	   opened the WRONG session (the pressed row travelled 16.9-196.0px under a
	   120-300ms press, on every try; 0 of 10 wrong on a settled list). So the
	   first finger down pins every mid-settle card where it currently paints,
	   and the release gives each its one remaining glide. */
	const freezeSettles = () => {
		for (const [id, el] of cardRefs.current) {
			const ty = translateYOf(el);
			if (ty === 0) continue; // at rest: nothing to pause
			el.style.transition = "none";
			el.style.transform = `translateY(${ty}px)`;
			frozenSettles.current.set(id, ty);
		}
	};
	const resumeSettles = () => {
		if (frozenSettles.current.size === 0) return;
		const frozen = [...frozenSettles.current.keys()];
		frozenSettles.current.clear();
		for (const id of frozen) {
			const el = cardRefs.current.get(id);
			if (el?.isConnected) releaseCard(el);
		}
	};
	const handleHoldChange = useCallback((held: boolean) => {
		holdActive.current = held;
		if (held) freezeSettles();
		else resumeSettles();
	}, []);

	/* THE ROWS BELOW RENDER `rows`, NOT `sessions`: the painted list is the
	   hand-off's (see `usePaintedRows`), which is what keeps a touch's rows
	   stationary and a burst to one paint. Logic that ANSWERS a press (the pin
	   sheet's row, the refusal band) still reads live `sessions` — an answer
	   must not be a frame behind. */
	const { rows, onListPointerDown } = usePaintedRows(sessions, handleHoldChange);
	const pinMarks = usePinMarks();
	const [home, setHome] = useState("");
	const [themeOpen, setThemeOpen] = useState(false);
	/* The Projects sheet lives over THIS screen (the design's "reachable from the
	   sessions screen"), next to the other footer entries. Its state is local:
	   nothing on the list changes when the sheet opens, and the sheet re-reads
	   the store on every open, so a project another surface created meanwhile is
	   never missed. */
	const [projectsOpen, setProjectsOpen] = useState(false);
	const listCue = useScrollCues();
	const [tagFiltersOpen, setTagFiltersOpen] = useState(false);
	const [query, setQuery] = useState("");
	const [searchOpen, setSearchOpen] = useState(false);
	const [drawerOpen, setDrawerOpen] = useState(false);
	const [questionsOpen, setQuestionsOpen] = useState(false);
	const [usageOpen, setUsageOpen] = useState(false);
	const [filter, setFilter] = useState("all");
	/* The Temporary group's open state for this visit (null = follow the rule
	   in `temporaryGroupOpen`), and the clock its countdowns read. The clock
	   ticks only while a temporary row is listed; the deadline itself is the
	   daemon's (`deletes_at`), so a late tick shows an older minute, never a
	   wrong deletion. */
	const [temporaryOpen, setTemporaryOpen] = useState<boolean | null>(null);
	const [temporaryNow, setTemporaryNow] = useState(() => Date.now());
	const listsTemporary = temporaryChatsEnabled(capabilities) && sessions.some((row) => readTemporary(row.temporary));
	useEffect(() => {
		if (!listsTemporary) return;
		setTemporaryNow(Date.now());
		const timer = setInterval(() => setTemporaryNow(Date.now()), 30000);
		return () => clearInterval(timer);
	}, [listsTemporary]);
	const [fabCollapsed, setFabCollapsed] = useState(false);
	const listScroll = useRef(0);
	const searchRef = useRef<HTMLInputElement>(null);
	useEffect(() => { if (searchOpen) searchRef.current?.focus(); }, [searchOpen]);
	/* The row whose pin action sheet is open, or NONE. Held as the id rather than
	   the summary so a list repaint while the sheet is open cannot leave the
	   sheet describing a stale object — the row it names is re-read from
	   `sessions` on every render, so the toggle always acts on current state. */
	const [pinTarget, setPinTarget] = useState<string | null>(null);
	/* The row whose TAG sheet is open, held as the id for the same reason as
	   `pinTarget`: a repaint must not leave the sheet describing a stale object,
	   so the row is re-read from live `sessions` on every render. */
	const [tagsTarget, setTagsTarget] = useState<string | null>(null);
	/* The row that OPENED the tag sheet, so Done/Escape returns focus there. The
	   opener is the row, not the pin sheet's `Tags…` button: that button is
	   unmounted in the same commit the tag sheet opens, and focused elements
	   removed from the DOM drop focus to `<body>`. Captured before the close so
	   the ref is already pointing at a live element when `Sheet` reads it. */
	const tagsReturnFocusRef = useRef<HTMLElement | null>(null);
	/* THE REFUSAL TO RENDER INSIDE THAT SHEET, and the row it answers for.

	   Held as a pair rather than as one sentence because the answer can land
	   after the reader has moved on: a slow refusal for one row must never paint
	   inside another row's sheet, so the render gate compares ids as well as
	   clearing on open. */
	const [pinRefusal, setPinRefusal] = useState<{
		sessionId: string;
		reason: string;
		/* A temporary chat's pin refusal (409 `session_temporary`): the sheet
		   offers Keep and pin beside the daemon's reason. */
		keepAndPin?: boolean;
	} | null>(null);
	/* THE ROWS WITH A PIN REQUEST STILL IN FLIGHT, ONE ENTRY PER REQUEST. The
	   sheet STAYS OPEN across that wait (design round 11, D25), so a row's action
	   has to be dead while ITS OWN request is outstanding. A single screen-wide
	   slot holding "the row last pressed" answered a different question — "was
	   this row the last press?" — so a press on one row left another row's
	   re-opened sheet live, offering a verb and a request that contradicted the
	   one already on its way (review round 12, MAJOR 1). */
	const [pinPending, setPinPending] = useState<ReadonlySet<string>>(() => new Set());
	const markPinPending = (sessionId: string, pending: boolean) =>
		setPinPending((current) => {
			const next = new Set(current);
			if (pending) next.add(sessionId);
			else next.delete(sessionId);
			return next;
		});
	/* WHAT THE SHEET'S LIVE REGION SAYS, held apart from the text it is derived
	   from so the region can be mounted EMPTY and filled on the commit after (see
	   the effect below). Opening the sheet clears it, so what is written is always
	   this sheet's own answer and never the last one's. */
	const [pinNotice, setPinNotice] = useState("");
	/* The pin action itself, so a wait that ends with the sheet still open can give
	   focus back to the control the reader pressed. */
	const pinActionRef = useRef<HTMLButtonElement>(null);
	/* The footer's Projects entry, so closing that sheet hands focus back to the
	   control that opened it — the `returnFocusRef` contract `ui/sheet.tsx`
	   implements, and which the agents sheet already passes. Without it the
	   sheet fell back to `document.activeElement`, which on a phone is usually
	   `<body>`: closing dropped the reader at the top of the document. */
	const projectsButtonRef = useRef<HTMLButtonElement>(null);
	const wasPinBusy = useRef(false);
	/* THE ONE-TAP START (mobile new-session streamline). The footer control used
	   to open a `#/new` screen that asked for a working directory; the operator's
	   ask is that starting a session costs ONE tap and lands with the composer
	   focused, and that the directory is resolved FOR the user rather than asked
	   OF them. The daemon owns that resolution (`_default_start_cwd`), which is
	   why this call posts no `cwd` at all; the directory stays changeable from the
	   composer's own chip once the session is open.

	   `starting` deliberately STAYS TRUE through the navigation: a second tap
	   during the round trip would start a SECOND conversation, and this screen is
	   about to unmount anyway. Only a failure re-enables the control. */
	const [starting, setStarting] = useState(false);
	const [startError, setStartError] = useState("");
	const stillHere = useRouteGuard();
	const { start: startSession, held, openHeld } = useSessionStart("list");
	const openLabel = held ? messageRuntime.t("relay.session_mentions.pill_label_unknown", { name: held }) : "";
	const startNewSession = async () => {
		if (starting) return;
		setStarting(true);
		setStartError("");
		try {
			const res = await startSession();
			if (!stillHere()) return;
			/* The focus intent travels OUT OF BAND (see lib/pending-focus): the
			   composer that must take focus mounts one route later, once the
			   session's projection arrives, and no prop can reach across that. */
			markPendingFocus(res.session_id);
			navigate(`/s/${encodeURIComponent(res.session_id)}`);
		} catch (e) {
			/* The daemon's own message, in the danger line beside the footer: a
			   control that quietly re-enables says "tap me again" while telling the
			   reader nothing about what went wrong. */
			setStartError(String((e as Error).message ?? e));
			setStarting(false);
		}
	};

	/* THE ONE-GESTURE CLEAR (issue #2016). The control is GATED on the painted
	   pile rather than a second read: the daemon's unread aggregate counts
	   EXACTLY the rows whose `unseen` this screen renders ("one predicate, one
	   population" — the route's count is pinned equal to the number of unseen
	   rows in the same snapshot, tests/unit/mobile/test_attention_unread.py), so
	   the row set IS the badge. The TOKENS such a gesture must name are the one
	   thing a summary does not carry: they live on the unread read, taken at the
	   moment of the press, and are then INTERSECTED with the live `sessions`
	   store list — which drops a badge row for a conversation this screen does
	   not list at all. That is ALL the intersection narrows; it does NOT close
	   the paint->press race (review round 2, MINOR-1, correcting an earlier
	   claim): a newer completion on a LISTED conversation lands after the last
	   paint and before the press and IS posted and cleared here, where the
	   desktop's per-row token would answer `superseded`. The bound that stays is
	   the STORE's: every pair is compared against the conversation's CURRENT
	   completion inside one write, so a result that landed after the READ answers
	   superseded and stays unread. */
	const unreadCount = sessions.filter(isPassiveUnread).length;
	const ackableUnreadCount = sessions.filter(isAckablePassiveUnread).length;
	const [markingAll, setMarkingAll] = useState(false);
	/* U11 (UX round 2): the count is derived from the painted pile, so in the one
	   state where this screen has just said it could NOT read unread state, the
	   control must stop asserting a number as fact. Set when the read comes back
	   degraded, cleared as soon as a read answers for real — the number is
	   verified again, not merely restored. */
	const [, setCountUnverified] = useState(false);
	/* The receipt is STORE state, not component state: this screen unmounts on the
	   way into a conversation and back, and the receipt is the only explanation
	   of a partial or failed clear, so it must outlive the route change (UX U2);
	   the store bounds it with a TTL and offers a dismiss (UX U8). */
	const markNotice = useMarkNotice();
	const bandRef = useRef<HTMLDivElement>(null);
	/* THE CONTROL IS MOUNTED ONLY WHILE IT HAS A PILE, with a short exit window so
	   the collapse below still has content to slide away. Steady-state unmount,
	   not a parked zero-height copy, for two reasons: a hidden-but-focusable
	   control is an accessibility defect, and this screen's own tests read
	   every `main button` as a session card. `heldControl` extends the window
	   across the wrapper's own 200ms easing (220ms here), after which the row is
	   already zero-height and removing the button changes nothing visually. The
	   gate below is the store's live set, so it turns on in the SAME render the
	   first unseen row appears (the entry animation needs the content present
	   when 0fr becomes 1fr); only the exit is held. */
	const [heldControl, setHeldControl] = useState(false);
	const showMarkAll = ackableUnreadCount > 0 || heldControl;
	useEffect(() => {
		if (ackableUnreadCount > 0) {
			setHeldControl(true);
			return;
		}
		const timer = setTimeout(() => setHeldControl(false), 220);
		return () => clearTimeout(timer);
	}, [ackableUnreadCount]);
	/* KEEP THE KEYBOARD WHERE THE GESTURE WAS (UX round 1, U3). The control
	   unmounts when the pile clears, and a focused element removed from the DOM
	   drops focus to `<body>`, so the next Tab restarts at the top of the
	   document. When that happens — and only when the focus we lost was ours —
	   move it to the first card, whose DOM position continues the tab walk into
	   the list. A pile cleared somewhere else must NOT steal the reader's focus,
	   hence the guard on what was focused.

	   BOTH targets must SHOW the focus (design round 2, D7 / QA Q-2): the first
	   card is a real button, and the band — the fallback taken when a query
	   registers no card — carries `tabIndex={-1}` plus an explicit
	   `focus:outline-*` ring on its own element, so neither path can land the
	   keyboard on an invisible position (WCAG 2.4.7). */
	const showMarkAllRef = useRef(false);
	useEffect(() => {
		if (showMarkAll) {
			showMarkAllRef.current = true;
			return;
		}
		if (!showMarkAllRef.current) return;
		showMarkAllRef.current = false;
		const active = document.activeElement;
		const ours = active === null || active === document.body || bandRef.current?.contains(active);
		if (!ours) return;
		const firstCard = cardRefs.current.values().next().value;
		if (firstCard) firstCard.focus();
		else bandRef.current?.focus();
	}, [showMarkAll]);
	const markAllRead = async () => {
		if (markingAll) return;
		setMarkingAll(true);
		publishMarkNotice(null);
		try {
			const badge = await getAttentionUnread();
			/* A DEGRADED READ IS NOT AN EMPTY PILE (agent MAJOR-1 = design D1).
			   The route answers 200 with `degraded` naming the sources and NO
			   `conversations` key at all — "we could not look", which this file's
			   own `AttentionUnread` type says must never be served as "nothing
			   unread". Read the failure BEFORE the empty-set branch, so the reader is
			   told the truth and nothing is posted. */
			if (badge.degraded?.length) {
				/* The count on the control is now an assertion this screen cannot
				   stand behind (U11): drop it to the plain label until a read
				   answers for real. */
				setCountUnverified(true);
				publishMarkNotice({
					text: messageRuntime.t("relay.transcript.session.unread_refused"),
					danger: true,
				});
				return;
			}
			/* The read answered for real, so the number is verified again (U11) and
			   the control may state it. */
			setCountUnverified(false);
			// Scope bulk Mark all read strictly to passive Unread completions
			// (never clearing unread errors or other Needs-you rows).
			const listed = new Map(rows.filter(isAckablePassiveUnread).map(s => [s.session_id, s]));
			const observed = new Map((badge.conversations ?? []).map(head => [head.session_id, head]));
			const items = [];
			for (const [id, head] of observed) {
				const row = listed.get(id);
				if (!row || !head.completion_token) continue;
				const item = listReceipt(row, head, capabilities?.human_unread === 1);
				if (!item) {
					publishMarkNotice({ text: messageRuntime.t("relay.transcript.session.unread_refused"), danger: true });
					return;
				}
				items.push(item);
			}
			if (items.length === 0) {
				// The desktop contract's own sentence for a genuinely empty pile.
				publishMarkNotice({ text: "Nothing to clear.", danger: false });
				return;
			}
			const receipt = await markAllSeen(items);
			for (const read of receipt.read) {
				const id = read.conversation_id?.slice("session/".length);
				const head = observed.get(id);
				const reply = listed.get(id)?.human_unread;
				if (!receipt.ok || !listed.has(id) || !head || !confirmsRead(id, head, reply, read)) {
					publishMarkNotice({ text: messageRuntime.t("relay.transcript.session.unread_refused"), danger: true });
					return;
				}
			}
			publishMarkNotice({
				text: markAllReceipt(
					receipt.read.length,
					receipt.superseded.length,
					receipt.unknown.length,
				),
				danger: false,
			});
		} catch (error) {
			publishMarkNotice({ text: markAllFailure(error), danger: true });
		} finally {
			setMarkingAll(false);
		}
	};
	const visible = rows.filter((session) =>
		`${session.conversation_name} ${session.session_id} ${session.cwd}`.toLowerCase().includes(query.toLowerCase()) &&
		(filter === "all" || (filter === "unread" ? isPassiveUnread(session) : filter === "needs" ?
			isSessionNeedsYou(session) : session.tags?.some(tag => tag.id === filter))),
	);
	/* Only confirmed pins affect placement. An optimistic mark changes the
	   affordance, never the reader's scroll position. */
	/* TEMPORARY CHATS LEAVE THE ORDINARY SECTIONS (contract §2.2): they are
	   split off FIRST, so a temporary row never repeats in an ordinary section
	   (and a temporary chat cannot be pinned anyway). Without the capability
	   the split is the identity and the group never renders. */
	const temporaryEnabled = temporaryChatsEnabled(capabilities);
	const { normal: ordinary, temporary: temporaryRows } = partitionTemporary(visible, temporaryEnabled);
	const needsYou = sortNeedsYouRows(ordinary.filter(isSessionNeedsYou));
	const pinned = ordinary
		.filter((session) => session.pinned && !isSessionNeedsYou(session))
		.sort((a, b) => (a.pin_order ?? Infinity) - (b.pin_order ?? Infinity));
	const rest = ordinary.filter((session) => !session.pinned && !isSessionNeedsYou(session));
	const pinRow = pinTarget
		? sessions.find((session) => session.session_id === pinTarget) ?? null
		: null;
	/* The group's open state: the reader's tap for this visit, else open
	   exactly while it holds the chat last opened on this page. */
	const temporaryGroupIsOpen = temporaryOpen ?? temporaryGroupOpen(getLastViewedSession(), temporaryRows);
	/* LIVE row, and `null` when it is gone: the sheet is open only while the row
	   exists, the same rule the pin sheet follows. */
	const tagsRow = tagsTarget
		? sessions.find((session) => session.session_id === tagsTarget) ?? null
		: null;
	/* A RELAY capability, and the only gate: `features.session_tags` is core's
	   build fact and is `1` on released relays whose routes would 404 here. */
	const tagsAvailable = capabilities?.session_tags?.available === true;

	/* S2b GROUPING IS A LOCAL VIEW PREFERENCE, READ ONCE AT MOUNT. It defaults
	   off and survives reloads/sign-out like the theme and wide-view preferences
	   (see `session-group-pref`); the capability remains the gate, so a saved
	   preference on a relay without tags leaves no control and no grouping. */
	const [groupEnabled, setGroupEnabled] = useState(getGroupTags);
	const [catalogue, setCatalogue] = useState<TagCatalogueEntry[] | null>(null);
	const [catalogueError, setCatalogueError] = useState(false);
	/* PENDING IS PER ATTEMPT, NOT "NO CATALOGUE YET". A refocus or a retry after a
	   failure runs while a cached catalogue keeps painting its (now stale)
	   groups, and the reader still needs to know a read is in flight — QA round
	   2, Q-r2-1, where the retry after a 500 showed no status at all because the
	   cached list made the read invisible. */
	const [cataloguePending, setCataloguePending] = useState(false);
	const [catalogueAttempt, setCatalogueAttempt] = useState(0);
	const groupingOn = tagsAvailable && groupEnabled;

	/* THE CATALOGUE IS READ ON ENABLE AND ON REFOCUS, never per SSE frame. Group
	   membership comes from each row's own `primary`, which the list stream keeps
	   current, so a tag edit regroups live without a request. The visibility
	   refresh catches categories created on another surface while the phone was
	   away; rows are regrouped from the store in the same commit. */
	useEffect(() => {
		if (!groupingOn) {
			/* A disable abandons whatever read was in flight and must not leave
			   the flag set for the next enable. `catalogueBusy` is gated on
			   `groupingOn` too, so this is bookkeeping rather than a visible
			   state — but a flag that only ever flips true is how this defect
			   came back the first time. */
			setCataloguePending(false);
			return;
		}
		/* EVERY ATTEMPT STARTS HERE — enable, retry, refocus — so the flag has one
		   funnel and cannot describe an attempt that is not running. */
		setCataloguePending(true);
		let cancelled = false;
		getTags()
			.then((response) => {
				if (cancelled) return;
				setCatalogue(response.tags);
				setCatalogueError(false);
				setCataloguePending(false);
			})
			.catch(() => {
				if (cancelled) return;
				setCatalogueError(true);
				setCataloguePending(false);
			});
		return () => {
			cancelled = true;
		};
	}, [groupingOn, catalogueAttempt]);
	useEffect(() => {
		if (!groupingOn) return;
		const refresh = () => {
			if (document.visibilityState === "visible") {
				setCatalogueAttempt((attempt) => attempt + 1);
			}
		};
		document.addEventListener("visibilitychange", refresh);
		return () => document.removeEventListener("visibilitychange", refresh);
	}, [groupingOn]);
	const toggleGrouping = () => {
		const next = !groupEnabled;
		setGroupEnabled(next);
		setGroupTags(next);
		/* A fresh enable starts from the flat view until the catalogue answers; an
		   error belongs to the attempt before. A cached catalogue from an earlier
		   enable is refreshed in the background while it keeps painting. */
		setCatalogueError(false);
	};
	const retryCatalogue = () => {
		/* CLEARING THE ERROR IS PART OF THE RETRY, not just the success: the status
		   line then reads `loading tags…` for the attempt instead of leaving the
		   failure on screen until the answer lands. A second failure puts the
		   error back through the same effect. */
		setCatalogueError(false);
		setCatalogueAttempt((attempt) => attempt + 1);
	};
	/* THE GROUPED VIEW REPLACES THE ORDINARY SECTIONS ONLY WHEN ALL FOUR HOLD: the
	   capability, the preference, no search, and a usable catalogue. While the
	   catalogue loads (or after a failed read) the ordinary sections stay on
	   screen rather than an empty grouped shell; a list where no unpinned row has
	   a resolvable primary stays flat too (`hasGroupedRows`). A non-empty query
	   is always the normal filtered view — grouping returns when it clears. */
	const groupingApplied =
		groupingOn && query === "" && catalogue !== null && !catalogueError;
	const groups = groupingApplied ? groupByPrimaryTag(rest, catalogue) : [];
	const showGroups = hasGroupedRows(groups);
	/* THE FIRST VISIBLE ROWS, in the order the reader sees them: the idle warm
	   spends at most `LIST_PREFETCH_ROWS` seed requests there (and the hovered
	   row on intent). */
	const prefetchOrder = [
		...(temporaryGroupIsOpen ? temporaryRows : []),
		...needsYou,
		...pinned,
		...(showGroups ? groups.flatMap(group => group.rows) : sessionSections(rest).flatMap(section => section.rows)),
	];
	const warmSession = useListPrefetch(prefetchOrder);
	/* THE TWO HINTS THE TOGGLE CAN CARRY (round 1, D3/Q-1 and U2/Q-2). Both leave
	   the list exactly as the reader found it and change only the status line: a
	   read still outstanding (against the cached catalogue too, QA round 2
	   Q-r2-1), and a non-empty search holding the grouping off while the
	   preference stays on. Neither is a reason to disable the control or to paint
	   a grouped shell with nothing in it. */
	const catalogueBusy = groupingOn && cataloguePending;
	const groupingPaused = groupingOn && query !== "";
	/* Busy is about THIS row's action, not about any request: a press on one row
	   never disables another row's sheet. */
	const pinBusy = pinRow !== null && pinPending.has(pinRow.session_id);
	const refusalFor = pinRefusal && pinRow && pinRefusal.sessionId === pinRow.session_id
		? pinRefusal.reason
		: null;
	/* THE DAEMON'S FLAG, WHICH IS WHAT THE ACTION TALKS ABOUT. Not `renderedPin`:
	   the ★ records what the reader asked for, and an unanswered request is not a
	   state — a sheet opened while this row's request is in flight must offer
	   neither a verb nor an intent derived from it (review round 12, MAJOR 1).
	   While that request IS in flight the verb claims nothing at all and simply
	   says what is happening, so no label can precede the daemon's agreement. */
	const pinConfirmed = Boolean(pinRow?.pinned);
	const pinActionLabel = pinBusy
		? messageRuntime.t("relay.chrome.row.saving")
		: pinConfirmed ? messageRuntime.t("relay.chrome.row.unpin") : messageRuntime.t("relay.chrome.row.pin");
	const pinRefusalText = refusalFor
		? `Could not save the pin: ${clampPinReason(refusalFor)}`
		: null;
	const pinNoticeText = pinRefusalText ?? (pinBusy ? "Saving…" : "");

	/* The pin to RENDER for a row: the reader's unanswered mark over the daemon's
	   confirmed flag. This drives the ★ ON THE CARD AND NOTHING ELSE — not the
	   sheet's verb and not what a press sends. Those read `session.pinned`
	   (`pinConfirmed` above), because a mark is the evidence of a request and not
	   an answer: a sheet re-opened mid-flight would otherwise claim the state the
	   reader is still waiting to hear about, and offer to invert it. */
	const renderedPin = (session: SessionSummary) =>
		pinMarks.get(session.session_id) ?? Boolean(session.pinned);

	/* The ★ shows what the reader asked for; only the daemon may move the row.
	   A failed POST clears the mark, and the ★ falls back with it.

	   THE SHEET STAYS OPEN UNTIL THE ANSWER LANDS (design round 11, D25), and
	   that is the whole point of this shape. Closing on the press left a refused
	   pin with no reason anywhere: the ★ appeared at +2.2…5.0ms and cleared at
	   +5.3…20.5ms — an existence window of ~3ms, a fifth of a 60Hz frame, so the
	   reader often saw nothing at all, and on a slow answer saw a
	   confirmation-shaped mark stay up for the whole wait (306ms, 1516ms, 46.9s
	   measured) and then be withdrawn with no explanation. The refusal reason is
	   rendered IN FLOW inside this sheet — never as an overlay: the reason the
	   band was split out of this change is that anything floating above the list
	   covers the search field. */
	const togglePin = async (sessionId: string, pinnedNext: boolean) => {
		applySessionPin(sessionId, pinnedNext);
		/* A retry in the same sheet starts from no answer, not the last one. */
		setPinRefusal(null);
		markPinPending(sessionId, true);
		try {
			const saved = await setSessionPin(sessionId, pinnedNext);
			/* The route answers with the state it READ BACK, which is the daemon's
			   answer and not ours. A 200 that disagrees means the row was not pinned
			   (a folder-less session answers 409, but a 200 reporting the old value
			   is the same fact), and the mark has to go now: `settlePinMarks` only
			   retires a mark a later frame AGREES with, so this one would never
			   settle and the ★ would sit on a row the daemon never pinned. */
			if (saved.pinned !== pinnedNext) clearSessionPinMark(sessionId);
			/* Only a sheet still showing THIS row closes: the answer can land after
			   the reader dismissed it and opened another row's, and closing that one
			   would answer a press nobody made. */
			setPinTarget((current) => (current === sessionId ? null : current));
		} catch (error) {
			/* A refusal takes the MARK back with it: the row never moved, because
			   only a confirmed list frame reorders this screen. The reason the
			   daemon gave is kept for the sheet to say, in the sheet's own layout,
			   so the press that failed is the press that explains itself. */
			clearSessionPinMark(sessionId);
			setPinRefusal({
				sessionId,
				reason: pinRefusalReason(error),
				keepAndPin: pinnedNext && error instanceof HttpError && error.code === SESSION_TEMPORARY_CODE,
			});
		} finally {
			markPinPending(sessionId, false);
		}
	};

	useEffect(() => retainSessionListStream(), []);

	/* THE LIVE REGION IS FILLED AFTER THE SHEET HAS MOUNTED, never with it: WebKit
	   AT takes a region's mount as its baseline, so text that arrives inside an
	   already-populated container is not announced — and a re-opened sheet arrives
	   exactly that way, its wait already true. The sheet clears the text as it
	   opens, so the fill is always this sheet's own answer. */
	useEffect(() => {
		setPinNotice(pinNoticeText);
	}, [pinNoticeText]);

	/* FOCUS COMES BACK TO THE ACTION WHEN THE WAIT ENDS. `disabled` blurs a
	   control in a real browser, which drops the reader out of the sheet's column
	   mid-wait and leaves the Sheet's trap with nothing to hold but the first and
	   last element; a refusal is the case the sheet now stays open for, so the
	   action is where the reader was and takes focus back. Only a busy→idle
	   transition, so opening a sheet never steals focus from its own controls. */
	useEffect(() => {
		if (wasPinBusy.current && !pinBusy) pinActionRef.current?.focus();
		wasPinBusy.current = pinBusy;
	}, [pinBusy]);

	/* One predicate for the pin hint, used by BOTH the height class and
	   ``aria-hidden`` — two spellings of one condition is how a control ends up
	   painted one way and read out another (review round 3, NIT 1). Gated on what
	   is VISIBLE (D5) and on the CONFIRMED pins the PAINTED rows carry (D6;
	   round-1 review N1: the source is the hand-off's `rows`, up to a frame
	   behind the store — the same flag, a different source than the comment here
	   once claimed): the caption names a row the reader can see, and a search
	   that merely hides the pinned rows must not bring it back. It is CONFIRMED
	   pins only, so a press the daemon has not answered for leaves the caption
	   up: the ★ Pinned section it points at does not exist until the pin is
	   confirmed, and retiring the caption for a mark alone would take away the
	   only thing explaining the gesture, with nothing to replace it. */
	

	/* One card factory for all three sections, so a section cannot forget the FLIP
	   ref or the long-press handler — the bug a fourth copy of this markup would
	   eventually grow. */
	const temporaryLabelFor = (s: SessionSummary) => {
		const info = readTemporary(s.temporary);
		if (!info) return undefined;
		const label = temporaryRowLabel(info, temporaryNow);
		return {
			text: label.key === "relay.chrome.temporary_deletes_in"
				? messageRuntime.t(label.key, { minutes: label.minutes })
				: messageRuntime.t(label.key),
			warning: label.warning,
		};
	};
	const renderCard = (s: SessionSummary, elevated = false) => (
		<div key={s.session_id} className="relative flex items-center">
		<SessionCard
			s={s}
			home={home}
			temporaryLabel={temporaryEnabled ? temporaryLabelFor(s) : undefined}
			pinned={renderedPin(s)}
			elevated={elevated}
			onIntent={() => warmSession(s.session_id)}
			onLongPress={() => {
				setPinTarget(s.session_id);
				/* Opening a sheet clears the last refusal AND its text: they belonged
				   to the press before, and a stale reason under a fresh action is a
				   lie — the region starts empty whatever it will say next. */
				setPinRefusal(null);
				setPinNotice("");
			}}
			ref={(el) => {
				if (el) cardRefs.current.set(s.session_id, el);
				else {
					const old = cardRefs.current.get(s.session_id);
					if (old && old.parentElement?.contains(document.activeElement)) {
						detachedFocus.current = { id: s.session_id, more: document.activeElement !== old };
					}
					cardRefs.current.delete(s.session_id);
				}
			}}
		/>
		<button type="button" aria-label={messageRuntime.t("relay.chrome.row.more")}
			onClick={() => { setPinTarget(s.session_id); setPinRefusal(null); setPinNotice(""); }}
			className="absolute end-0 top-1 flex size-11 items-center justify-center rounded-md text-ink-dim active:bg-surface">⋮</button>
		</div>
	);

	/* FLIP settle for reorders (spec §3): a card never teleports under a
	   thumb mid-scroll. After each commit, measure every card's top in LAYOUT
	   space (`layoutTop` — where neither the settle's own in-flight transform
	   nor the reader's scroll can be seen), and where the LAYOUT moved, invert
	   the move with no transition, force a style flush, then play it back to
	   zero (`settleCard`).

	   A commit that moved nothing leaves any in-flight settle ALONE — that
	   guard is this change's core fix. The old code re-measured each card with
	   `getBoundingClientRect` (which INCLUDES the settle's own transform), so a
	   commit inside the 180ms window read the mid-flight offset as movement
	   and wrote it back as a new settle, mirroring the card across its slot
	   (sign-alternating per commit — at the measured ~24-30Hz frame cadence a
	   settle's mirrored writes amplified to millions of pixels within
	   seconds).

	   A card whose layout moves again WHILE settling continues from where it
	   currently paints — its previous layout top plus whatever transform is
	   still in flight — so one real move reads as one settle, never a restart
	   from stale coordinates.

	   New cards — and a card that REMOUNTS because a pin lifted it into
	   another section (React mounts a new element under the new heading) —
	   appear in place, exactly where the reader last saw them. Scroll offset is
	   untouched: only transforms animate, and scroll anchoring stays on.
	   Implemented with `transition`, never `animation`, so the global
	   prefers-reduced-motion block caps the settle to instant for free. Runs
	   synchronously before paint (useLayoutEffect) so the inverted frame is
	   what the user would have seen anyway — the pre-reorder layout. */
	useLayoutEffect(() => {
		const nextCards = new Map<string, { el: HTMLButtonElement; top: number }>();
		for (const [id, el] of cardRefs.current) {
			const top = layoutTop(el);
			nextCards.set(id, { el, top });
			const prev = prevCards.current.get(id);
			/* No previous measurement (a new card), or a NEW ELEMENT under the
			   same id (a section move): appear in place. */
			if (!prev || prev.el !== el) continue;
			/* This commit moved nothing for this card: leave any in-flight
			   settle alone. */
			if (prev.top === top) continue;
			const dy = prev.top + translateYOf(el) - top;
			if (dy === 0) continue;
			/* A finger is down right now: PIN this move where it is instead of
			   gliding it — the row stays put for the whole hold and the release
			   plays it home. This is `freezeSettles`' contract for a settle
			   that would otherwise START mid-touch (the frame that caused this
			   move arrived before the press, but its commit landed after it). */
			if (holdActive.current) {
				el.style.transition = "none";
				el.style.transform = `translateY(${dy}px)`;
				frozenSettles.current.set(id, dy);
				continue;
			}
			settleCard(el, dy);
		}
		prevCards.current = nextCards;
		const lost = detachedFocus.current;
		detachedFocus.current = null;
		if (lost && document.activeElement === document.body) {
			const card = nextCards.get(lost.id)?.el;
			const control = lost.more ? card?.nextElementSibling : card;
			if (control instanceof HTMLButtonElement) control.focus({ preventScroll: true });
		}
	});
	useEffect(() => {
		getDirectories()
			.then((d) => setHome(d.home))
			.catch(() => {
				/* Home is cosmetic (path shortening); the list works without it. */
			});
	}, []);

	/* Navigation is data so a future capability-owned Notifications destination
	   has a reserved slot after Questions without shipping a dead placeholder.
	   Unknown capabilities have no entry at all (the Library contract). */
	const DRAWER_ITEMS: DrawerItem[] = [
		{ id: "conversations", icon: "☰", label: messageRuntime.t("relay.chrome.drawer.conversations"), href: "#/", current: true },
		{ id: "questions", icon: "?", label: messageRuntime.t("relay.chrome.drawer.questions"), onSelect: () => setQuestionsOpen(true) },
		/* The inbox (notifications lane). Shown when this relay serves the inbox
		   (`inboxServed`: no row without one; a row, and no number, when the
		   store is unreadable). The count is the one badge formula (D16),
		   omitted at zero or unknown, capped 99+. */
		{ id: "notifications", icon: "◉", label: messageRuntime.t("relay.notifications.title"), href: "#/notifications", available: inboxServed(capabilities, notificationsBlock), count: badgeText(notificationsBadge(notificationsBlock)) },
		{ id: "past", icon: "◷", label: messageRuntime.t("relay.chrome.drawer.past"), href: "#/past" },
		{ id: "projects", icon: "▱", label: messageRuntime.t("relay.chrome.drawer.projects"), onSelect: () => setProjectsOpen(true) },
		{ id: "library", icon: "▤", label: messageRuntime.t("relay.chrome.drawer.library"), href: "#/library", available: Boolean(capabilities?.library) },
		{ id: "usage", icon: "▥", label: messageRuntime.t("relay.chrome.drawer.usage"), onSelect: () => setUsageOpen(true), preference: true },
		{ id: "appearance", icon: "◐", label: messageRuntime.t("relay.chrome.drawer.appearance"), onSelect: () => setThemeOpen(true), preference: true },
		{ id: "settings", icon: "⚙", label: messageRuntime.t("relay.chrome.drawer.settings"), href: "#/settings/account-routing", preference: true },
	];
	const tags = Array.from(new Map(sessions.flatMap(row => row.tags ?? []).map(tag => [tag.id, tag])).values());
	/* THE FILTER STRIP NEVER SCROLLS SIDEWAYS (operator finding B). It was an
	   `overflow-x: auto` rail, so a tag past the edge was reachable only by a
	   sideways swipe most phone users never try. All / Needs you / Unread always
	   show; tags fill what is left of the one 44 px line; the rest sit behind
	   ONE `+N` chip that opens the full tag list. A tag filter in force is never
	   hidden — it takes the last visible slot. */
	const tagFit = usePriorityFit(
		tagsAvailable ? tags.map(tag => tag.id) : [],
		tags.some(tag => tag.id === filter) ? filter : null,
	);
	const visibleTags = tags.filter(tag => tagFit.visible.includes(tag.id));
	const needsCount = sessions.filter(isSessionNeedsYou).length;
	const sectionClass = "sticky top-0 z-10 truncate bg-canvas px-4 pt-4 pb-1 text-meta font-medium text-ink-dim";
	return (
		<div className="relative mx-auto flex h-dvh w-full max-w-[var(--lo-column-max,28rem)] flex-col">
			<header className="flex h-[calc(52px+env(safe-area-inset-top))] shrink-0 items-center gap-1 px-1 pt-[env(safe-area-inset-top)]">
				<button type="button" className="relative flex size-11 shrink-0 items-center justify-center rounded-md text-ink-muted active:bg-surface"
					ref={projectsButtonRef} aria-label={messageRuntime.t("relay.chrome.drawer.open")} aria-expanded={drawerOpen} aria-controls="relay-navigation" onClick={() => setDrawerOpen(true)}><ChromeIcon name="menu" />
					{sessions.length > 0 && !connected ? <span aria-hidden className="absolute end-2 top-2 size-2 rounded-full bg-warning" /> : null}
				</button>
				{searchOpen ? <input ref={searchRef} value={query} onChange={event => setQuery(event.target.value)}
					aria-label={messageRuntime.t("relay.chrome.list.search_label")} placeholder={messageRuntime.t("relay.session.list.search_placeholder")}
					className="min-h-11 min-w-0 flex-1 rounded-md bg-elevated px-3 text-body text-ink placeholder:text-ink-dim" /> :
					<div className="flex min-w-0 flex-1 items-center gap-2"><BrandMark />
						<div className="min-w-0 flex-1"><h1 dir={contentDir(messageRuntime.t("relay.chrome.drawer.conversations"))} className="truncate text-heading font-semibold">{messageRuntime.t("relay.chrome.drawer.conversations")}</h1>
							{sessions.length > 0 && !connected ? <p role="status" className="text-meta text-ink-dim">{messageRuntime.t("relay.chrome.link.reconnecting")}</p> : null}</div></div>}
				<button type="button" className="flex size-11 shrink-0 items-center justify-center rounded-md text-ink-muted active:bg-surface"
					aria-label={searchOpen ? messageRuntime.t("relay.chrome.list.search_close") : messageRuntime.t("relay.chrome.list.search_open")}
					onClick={() => { setSearchOpen(!searchOpen); setQuery(""); }}><ChromeIcon name={searchOpen ? "close" : "search"} /></button>
			</header>
			{/* `flex-wrap` is only the safety net for a column too narrow for even
			    the three fixed filters plus `+N`; the fit keeps it to one line at
			    phone width from 360 up; at 320 the three fixed filters plus `+N`
			    need 306 px of a 296 px line and take two (measured). `gap-y-3` is
			    what keeps a wrapped row's 44 px bands from overlapping: each chip's
			    `::before` reaches 6 px past its 32 px pill, so rows need 12 px, and
			    `py-1.5` keeps the first and last rows' bands inside the strip (the
			    list below otherwise takes the bottom 6 px: measured 38 px). One line
			    is still exactly 44 px tall (32 + 2 x 6).
			    `overflow-hidden` is not used: nothing here may be clipped, it must
			    fit or move behind `+N`. */}
			{!searchOpen && (rows.length > 0 || !connected) ? <div ref={tagFit.rowRef} role="group" aria-label={messageRuntime.t("relay.chrome.list.filter_label")}
				className="flex min-h-11 shrink-0 flex-wrap items-center gap-x-2 gap-y-3 px-3 py-1.5">
				{/* `max-[380px]:px-2` is what keeps the 320 px strip to ONE line: the
				    three fixed chips need 306 px of the 296 px a 320 phone offers, and
				    the 8 px a narrower inset saves on each of them buys the 16 px the
				    `+N` control was short. Reachability was never the problem — an
				    orphaned `+N` alone on a second line was (design review round 2,
				    NIT). The inset is scoped to this strip; the tray has the room. */}
				<Chip data-fit-fixed selected={filter === "all"} aria-pressed={filter === "all"} onClick={() => setFilter("all")} className="shrink-0 max-[380px]:px-2">{messageRuntime.t("relay.chrome.list.filter.all")}</Chip>
				<Chip data-fit-fixed selected={filter === "needs"} aria-pressed={filter === "needs"} onClick={() => setFilter("needs")} className="shrink-0 max-[380px]:px-2">{messageRuntime.t("relay.chrome.list.filter.needs_you", { count: needsCount })}</Chip>
				<Chip data-fit-fixed selected={filter === "unread"} aria-pressed={filter === "unread"} onClick={() => setFilter("unread")} className="shrink-0 max-[380px]:px-2">{messageRuntime.t("relay.chrome.list.filter.unread", { count: unreadCount })}</Chip>
				{tagsAvailable ? visibleTags.map(tag => <Chip key={tag.id} data-fit-key={tag.id} className="min-w-0 max-w-40 shrink-0" title={tag.name} selected={filter === tag.id} aria-pressed={filter === tag.id} onClick={() => setFilter(tag.id)}><span dir={contentDir(tag.name)} className="truncate">{tag.name}</span></Chip>) : null}
				{/* ONE TAP TO EVERY TAG. The visible mark is `+N`; its accessible
				    name is the existing "N more tags" sentence (the tag line's own
				    `+N` mark, same meaning). The sheet lists EVERY tag, so the
				    choice is never split between two places. */}
				{tagsAvailable && tagFit.hidden > 0 ? <Chip data-fit-overflow className="shrink-0 max-[380px]:px-2" aria-haspopup="dialog" aria-expanded={tagFiltersOpen}
					aria-label={messageRuntime.t("relay.session.tags.more", { count: tagFit.hidden })} onClick={() => setTagFiltersOpen(true)}>
					<span aria-hidden>+{tagFit.hidden}</span></Chip> : null}
			</div> : null}
			<Sheet open={tagFiltersOpen} onClose={() => setTagFiltersOpen(false)} title={messageRuntime.t("relay.session.tags.sheet_title")}>
				<div className="flex flex-wrap gap-2 p-3">
					{tags.map(tag => <Chip key={tag.id} className="min-w-0 max-w-full" selected={filter === tag.id} aria-pressed={filter === tag.id}
						onClick={() => { setFilter(tag.id); setTagFiltersOpen(false); }}><span dir={contentDir(tag.name)} className="truncate">{tag.name}</span></Chip>)}
				</div>
			</Sheet>
			<main ref={listCue} onPointerDown={onListPointerDown} onScroll={event => {
				const y = event.currentTarget.scrollTop;
				if (Math.abs(y - listScroll.current) > 4) setFabCollapsed(y > 24 && y > listScroll.current);
				listScroll.current = y;
			}} className="lo-scroll lo-fade-y min-h-0 flex-1 overflow-y-auto pb-[calc(88px+env(safe-area-inset-bottom))]">
				<div ref={bandRef} tabIndex={-1} className="sticky top-0 z-20 bg-canvas focus:outline-2 focus:outline-accent">
					{filter === "unread" && showMarkAll ? <button type="button" onClick={() => void markAllRead()} aria-disabled={markingAll} aria-busy={markingAll}
						className="min-h-11 w-full px-4 text-start text-body-sm text-ink-muted active:bg-surface">
						{markingAll ? messageRuntime.t("relay.chrome.list.marking") : messageRuntime.t("relay.chrome.list.mark_all")}</button> : null}
				</div>
				{rows.length === 0 ? connected ? <div className="flex min-h-[55vh] flex-col items-center justify-center gap-2 px-6 text-center">
					<img src={MARK_DATA_URI} alt="" width={40} height={40} className="mb-3" />
					<h2 className="text-heading font-semibold">{messageRuntime.t("relay.chrome.list.empty")}</h2>
					<p className="text-body-sm text-ink-muted">{messageRuntime.t("relay.chrome.list.empty_hint")}</p>
				</div> : <div aria-label={messageRuntime.t("relay.chrome.list.connecting")} aria-busy="true" className="px-4 pt-4">{[0, 1, 2].map(i => <div key={i} className="flex h-14 flex-col justify-center gap-2"><div className="h-3 w-3/5 rounded-sm bg-surface" /><div className="h-2 w-[35%] rounded-sm bg-surface" /></div>)}</div> : <>
					{temporaryRows.length > 0 ? <section data-section="temporary">
						{/* COLLAPSED BY DEFAULT, at the head of the list (above Pinned), and
						    open on its own while it holds the chat the reader just came
						    from; a tap overrides that for this visit. */}
						<h2 className={sectionClass}>
							<button type="button" aria-expanded={temporaryGroupIsOpen} onClick={() => setTemporaryOpen(!temporaryGroupIsOpen)}
								className="flex min-h-11 w-full items-center gap-1.5 text-start">
								<ChromeIcon name="temporary" size={14} />
								<span className="min-w-0 flex-1 truncate">{messageRuntime.t("relay.chrome.section_temporary", { count: temporaryRows.length })}</span>
								<span aria-hidden className={cn("shrink-0 transition-transform", temporaryGroupIsOpen && "rotate-90")}>▸</span>
							</button>
						</h2>
						{temporaryGroupIsOpen ? temporaryRows.map((s) => renderCard(s)) : null}
					</section> : null}
					{needsYou.length > 0 ? (
						<section data-section="needs_you">
							<h2 className={sectionClass}>{messageRuntime.t("relay.chrome.list.section.needs_you")}</h2>
							{needsYou.map((s) => renderCard(s, true))}
						</section>
					) : null}
					{pinned.length > 0 ? <section data-section="pinned"><h2 className={sectionClass}>{messageRuntime.t("relay.chrome.list.section.pinned")}</h2>{pinned.map((s) => renderCard(s))}</section> : null}
					{showGroups ? groups.map(group => <section key={group.key}><h2 className={sectionClass}>{group.label}</h2>{group.rows.map((s) => renderCard(s))}</section>) :
						sessionSections(rest).map(({ key, label, rows: sectionRows }) =>
							<section key={key} data-section={key}><h2 className={sectionClass}>{messageRuntime.t(label)}</h2>{sectionRows.map((s) => renderCard(s))}</section>)}
					{visible.length === 0 ? <div className="px-4 py-8 text-center text-body-sm text-ink-dim"><p>{query ? messageRuntime.t("relay.chrome.list.no_matches") : messageRuntime.t("relay.chrome.list.filter_empty")}</p>
						{query ? <button type="button" className="min-h-11 px-3 text-ink-muted" onClick={() => setQuery("")}>{messageRuntime.t("relay.chrome.list.clear_search")}</button> : null}</div> : null}
				</>}
			</main>
			{/* The FAB costs no list row; its 88px end clearance keeps the final row
			    finger-reachable. Collapse is presentation only: accessible name and
			    starting re-entry guard never change with scrolling. */}
			<button type="button" onClick={held ? openHeld : () => void startNewSession()} disabled={starting} aria-busy={starting} aria-label={openLabel || messageRuntime.t("relay.chrome.list.new_label")}
				className={cn("absolute end-4 bottom-[calc(16px+env(safe-area-inset-bottom))] flex h-14 items-center justify-center gap-2 rounded-lg bg-accent text-body font-semibold text-on-accent shadow-overlay active:bg-accent-active disabled:bg-sunken disabled:text-ink-disabled", fabCollapsed && !held ? "w-14 rounded-full" : "px-5")}>
				{held ? <span>{messageRuntime.t("relay.chrome.row.open")}</span> : <>
					<span aria-hidden>＋</span>{!fabCollapsed || starting ? <span>{starting ? messageRuntime.t("relay.chrome.list.starting") : messageRuntime.t("relay.chrome.list.new")}</span> : null}
				</>}
			</button>
			<Snackbar text={startError || markNotice?.text || ""} danger={Boolean(startError || markNotice?.danger)} onDismiss={() => { setStartError(""); publishMarkNotice(null); }} />
			<Drawer open={drawerOpen} onClose={() => setDrawerOpen(false)} items={DRAWER_ITEMS}
				status={messageRuntime.t("relay.chrome.drawer.status", { state: connected ? "online" : sessions.length ? "retrying" : "connecting" })} />
			<ThemePicker open={themeOpen} onClose={() => setThemeOpen(false)}>
				{tagsAvailable ? <SessionGroupToggle grouped={groupEnabled} busy={catalogueBusy} failed={groupingOn && catalogueError} paused={groupingPaused} onToggle={toggleGrouping} onRetry={retryCatalogue} /> : null}
			</ThemePicker>
			<ProjectsSheet open={projectsOpen} onClose={() => setProjectsOpen(false)} returnFocusRef={projectsButtonRef} />
			<AsksSheet open={questionsOpen} onClose={() => setQuestionsOpen(false)} currentSessionId="" />
			<UsageSheet open={usageOpen} onClose={() => setUsageOpen(false)} />
			{/* THE PIN ACTION SHEET. Long-press opened it, so it is where the gesture's
			    meaning is spelled out rather than left to be discovered — the row shows
			    a ★ once pinned, and this sheet is how a reader learns the gesture that
			    put it there. ONE primary action and nothing else: a menu of one is a
			    better fit for a phone than an inline control on every row, which would
			    cost the title the width it truncates against. */}
			<Sheet
				open={pinRow !== null}
				onClose={() => setPinTarget(null)}
				title={pinRow?.conversation_name || "untitled"}
			>
				<div className="flex flex-col p-2">
					<button
						ref={pinActionRef}
						type="button"
						disabled={pinBusy}
						/* `disabled` is silent on its own: it says the control is dead and
						   nothing about the wait that killed it, which no assistive tech can
						   see either. */
						aria-busy={pinBusy ? true : undefined}
						onClick={() =>
							pinRow && void togglePin(pinRow.session_id, !pinConfirmed)
						}
						className="flex min-h-11 items-center gap-2 rounded-sm px-2 text-start text-body active:bg-surface disabled:opacity-50"
					>
						<span className="w-4 shrink-0 text-accent" aria-hidden>
							★
						</span>
						{/* The verb names the state the press will SET, and it is read from the
						    DAEMON's flag rather than from the ★ on the row: the ★ records a
						    request the daemon has not answered for, so a sheet opened while
						    that request is in flight would otherwise claim the opposite state
						    and offer to invert it (review round 12, MAJOR 1). While a request
						    for THIS row is outstanding the verb claims nothing at all. */}
						{pinActionLabel}
					</button>
					{/* THE SECOND ACTION, and only when the RELAY serves the routes. A
					    long-press is already the row's "what can I do with this" gesture, so
					    tags belong in this sheet rather than on the card: one gesture, two
					    verbs, and nothing added to a row whose width is its scarcest
					    resource. It CLOSES this sheet before opening the other one — the
					    system draws one panel, and a second scrim would make Back mean two
					    things. HIDDEN, never disabled, on a relay without the capability:
					    a dead control promises a screen this build cannot serve. */}
					{tagsAvailable ? (
						<button
							type="button"
							onClick={() => {
								if (!pinRow) return;
								/* Captured while the row is still on screen: `Sheet` reads
								   `returnFocusRef` when it opens, and the pin sheet's own
								   button is unmounted in that same commit. */
								tagsReturnFocusRef.current =
									cardRefs.current.get(pinRow.session_id) ?? null;
								setPinTarget(null);
								setTagsTarget(pinRow.session_id);
							}}
							className="flex min-h-11 items-center gap-2 rounded-sm px-2 text-start text-body active:bg-surface"
						>
							<span className="w-4 shrink-0 text-accent" aria-hidden>
								#
							</span>
							{messageRuntime.t("relay.chrome.row.tags")}
						</button>
					) : null}
					{pinRow?.unseen ? <button type="button" className="min-h-12 rounded-sm px-2 text-start text-body active:bg-surface"
						onClick={async () => {
							try {
								const badge = await getAttentionUnread();
								/* A DEGRADED READ IS NOT A CLEARED ROW (agent review round 1,
								   C1-4 = QA Q1-3), the same rule the bulk control in this file
								   already applies: the route answers 200 naming the sources it
								   could not read and no `conversations` key at all, so falling
								   through left a pressed control with no outcome and no
								   explanation. Nothing is posted, and the refusal is stated
								   in-flow inside this sheet. */
								if (badge.degraded?.length) {
									setPinNotice(messageRuntime.t("relay.transcript.session.unread_refused"));
									return;
								}
								const row = badge.conversations?.find(row => row.session_id === pinRow.session_id);
								/* The read answered and this row is not in it: the conversation is
								   no longer unread (another surface cleared it, or a newer turn
								   replaced it), so the receipt says nothing was cleared rather
								   than the press going silent. */
								if (!row?.completion_token) {
									publishMarkNotice({ text: markAllReceipt(0, 0, 0), danger: false });
									setPinTarget(null);
									return;
								}
								// This action names the displayed reply; unlike Mark all it must
								// not consume later ambient work. A newer reply yields superseded.
								const item = listReceipt(pinRow, row, capabilities?.human_unread === 1);
								if (!item) {
									setPinNotice(messageRuntime.t("relay.transcript.session.unread_refused"));
									return;
								}
								const receipt = await markAllSeen([item]);
								if (receipt.read.length && (!receipt.ok || receipt.read.length !== 1 ||
									!confirmsRead(pinRow.session_id, row, pinRow.human_unread, receipt.read[0]))) {
									setPinNotice(messageRuntime.t("relay.transcript.session.unread_refused"));
									return;
								}
								publishMarkNotice({ text: markAllReceipt(receipt.read.length, receipt.superseded.length, receipt.unknown.length), danger: false });
								setPinTarget(null);
							} catch (error) { setPinNotice(markAllFailure(error)); }
						}}>{messageRuntime.t("relay.chrome.row.mark_read")}</button> : null}
					<button type="button" className="min-h-12 rounded-sm px-2 text-start text-body active:bg-surface"
						onClick={() => { if (pinRow) navigate(`/s/${encodeURIComponent(pinRow.session_id)}`); }}>
						{messageRuntime.t("relay.chrome.row.open")}
					</button>
					{/* THE REFUSAL, IN FLOW INSIDE THE SHEET. A paragraph in the sheet's own
					    column, not an overlay: it takes layout space, so it cannot cover
					    another control, and nothing on the list scrolls or reorders to
					    make room for it. `role="alert"` is what announces it — inside a
					    dialog that is in flow, which is fine, unlike an alert floating over
					    the list behind it. The wording is the app's own (`Could not save the
					    pin: <daemon's reason>`), the same shape the withdrawn band used. */}
					{/* THE SHEET'S ONE LIVE REGION, MOUNTED EMPTY AND FILLED AFTER. It is a
					    sibling of the action in the sheet's own column, so it takes layout
					    space and cannot be drawn over the control above it; anything
					    floating (an overlay above the list, a positioned box) fails that,
					    and anything floating above the list covers the search field. The
					    text lands on the commit AFTER the sheet mounts (the `pinNotice`
					    effect), because a container that arrives already populated is not
					    announced — the shape a re-opened sheet has, its wait already true.
					    `break-words` and the clamp in `clampPinReason` keep a long daemon
					    message inside the column. */}
					<p
						role="alert"
						className={cn(
							"px-2 pb-1 text-meta break-words",
							pinRefusalText ? "text-danger" : "text-ink-muted",
						)}
					>
						{pinNotice}
					</p>
					{pinRow && pinRefusal?.keepAndPin && pinRefusal.sessionId === pinRow.session_id ? (
						<button
							type="button"
							data-remedy="keep-and-pin"
							onClick={() => {
								const sessionId = pinRow.session_id;
								setPinRefusal(null);
								void setSessionTemporary(sessionId, false).then(
									() => togglePin(sessionId, true),
									(error: unknown) => setPinRefusal({ sessionId, reason: pinRefusalReason(error) }),
								);
							}}
							className="mx-2 mb-2 flex min-h-11 items-center justify-center rounded-sm bg-accent-wash px-3 text-body font-medium text-accent"
						>
							{messageRuntime.t("relay.session.keep_and_pin")}
						</button>
					) : null}
				</div>
			</Sheet>
			<SessionTagsSheet
				open={tagsRow !== null}
				onClose={() => setTagsTarget(null)}
				sessionId={tagsRow?.session_id ?? ""}
				assigned={tagsRow?.tags ?? []}
				primary={tagsRow?.primary ?? null}
				revision={revision}
				returnFocusRef={tagsReturnFocusRef}
			/>
		</div>
	);
}
