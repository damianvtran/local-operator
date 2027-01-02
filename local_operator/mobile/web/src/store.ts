/**
 * The client store: plain React hooks over module state, fed by the two SSE
 * channels (session list, per-session projection). No library — the shape is
 * a list plus a map keyed by durable session identity.
 *
 * SSE discipline: fetch-streamed snapshots with invisible lease rotation,
 * a byte-silence watchdog, bounded retries and delayed outage reporting.
 */
import { useEffect, useRef, useState, useSyncExternalStore } from "react";
import { handleUnauthorized } from "./api";
import { readInlineUiMessages } from "./inline-ui-parts";
import { SESSION_TEMPORARY_DELETED_CODE, temporaryChatsEnabled } from "./lib/temporary";
import { supplementsFromWire } from "./lib/supplement";
import { afterPaint, newStreamId, postOpenReceipt, receiptEnabled, takeSessionOpenClick } from "./open-receipt";
import { createMessageRuntime, directionFor, isResolvedLocale, type LocaleSnapshot } from "./i18n/runtime";
import { createWireLoader } from "./i18n/wire-cache";
import { BUNDLED_OWNED } from "./i18n/bundled.gen";
import { createLocaleBundleLoader } from "./i18n/locale-bundles";
import type {
	Capabilities,
	NotificationsBlock,
	PendingAsk,
	SessionProjection,
	SubagentRow,
	TodoPhase,
	TranscriptEntry,
	SessionSummary,
} from "./types";

function list<T>(value: T[] | undefined | null): T[] {
	return Array.isArray(value) ? value : [];
}

function normalizeTodoPhase(phase: TodoPhase): TodoPhase {
	return { ...phase, items: list(phase.items) };
}

function normalizeSubagent(row: SubagentRow): SubagentRow {
	/* The daemon fills these defaults for rolling upgrades, but SSE is the last
	   trust boundary before React. Preserve the repaint if a hand-built relay or
	   mixed-version proxy omits a newly introduced nested collection: one absent
	   peer list must not unmount the entire phone session. */
	return {
		...row,
		ancestors: list(row.ancestors),
		ancestor_ids: list(row.ancestor_ids),
		child_ids: list(row.child_ids),
		peer_ids: list(row.peer_ids),
		transcript: list<TranscriptEntry>(row.transcript),
		todos: list(row.todos).map(normalizeTodoPhase),
	};
}

type WireProjection = Omit<SessionProjection, "inline_ui"> & { inline_ui?: unknown };

export function normalizeProjection(incoming: WireProjection): SessionProjection {
	const { inline_ui, ...rest } = incoming;
	const projection: SessionProjection = {
		...rest,
		transcript: list(incoming.transcript),
		todos: list(incoming.todos).map(normalizeTodoPhase),
		subagents: list(incoming.subagents).map(normalizeSubagent),
	};
	/* Turn supplements: the sibling map is re-read through its ONE reader at
	   this last trust boundary, like every nested shape beside it — a beat
	   whose anchor/state does not parse is dropped rather than rendered from
	   a guess. ABSENT stays absent: the daemon emits the key only when it
	   carries beats, and every renderer reads a missing key and an empty map
	   the same way (the distinction is deliberately not laundered here). */
	if (incoming.supplements !== undefined) {
		projection.supplements = supplementsFromWire(incoming.supplements);
	}
	// Each accepted projection is complete. Never retain a sidecar from an
	// earlier snapshot when this frame omits it or supplies no valid messages.
	if (inline_ui !== undefined) {
		const messages = readInlineUiMessages(inline_ui, projection.transcript);
		if (messages) projection.inline_ui = messages;
	}
	return projection;
}

export interface ProjectionSlot {
	projection: SessionProjection | null;
	/** True once at least one snapshot has landed; false = still connecting. */
	connected: boolean;
}


let sessions: SessionSummary[] = [];
/* O(1) index of the current list frame, backed by structural row reuse
   (`reuseSessions`). Unchanged rows keep their exact object reference across
   30 Hz list frames so `useSessionSummary(id)` never re-renders unrelated
   inline session-mention pills. */
let sessionsById = new Map<string, SessionSummary>();
let sessionsConnected = false;
/* Client-clock ms of the last accepted list frame, for the ask watcher's stall
   check (`streamLiveness`): a stream that reads connected while nothing arrives
   is the failure with no signal. Not a render input, so it never emits. */
let listFrameAt: number | null = null;
/* Monotonic count of ACCEPTED list frames. Consumers that need "has a newer
   authoritative frame arrived?" read this, never the `sessions` array's
   identity: identity is only a change signal for `useSyncExternalStore`
   itself, and a caller may legally hand back a fresh array every render (the
   screen tests do exactly that). Counting HERE — in the one handler that
   accepts a frame — is what keeps the counter tied to frames rather than to
   renders. */
let sessionsRevision = 0;
/* Server capabilities off the SAME list frames that carry the sessions (see
   the daemon's ``_list_frame``): one answer, two transports. ``null`` means an
   older daemon omitted the key — read it as "no capabilities", never as
   "unchanged" — and the voice mic's rule for it is the rule for
   ``available: false``: hide. */
let capabilities: Capabilities | null = null;
/* The inbox badge block off the same list frame (`notifications`, a sibling of
   `unread`). `undefined` = the relay predates the inbox, so no destination is
   offered; `{}` = the relay has an inbox whose store it could not read this
   frame, so the destination stays and the count says nothing (D16: unknown is
   never painted as 0). Replaced, never merged, so a frame that drops a number
   cannot leave the previous frame's value standing in for it. */
let notificationsBlock: NotificationsBlock | undefined = undefined;
/* Backend preference and actual UI copy language are different facts. The
   generated package may carry audited non-English bundles; an incomplete owned
   surface still selects English/LTR as a whole. No OS/device/storage guess is
   allowed to impersonate backend authority. */
let localeSnapshot: LocaleSnapshot = Object.freeze({
	backendLocale: null, uiLocale: "en", direction: "ltr", revision: 0,
});
export const messageRuntime = createMessageRuntime(
	() => localeSnapshot,
	() => publishLocaleSnapshot(),
	Object.keys(BUNDLED_OWNED),
);
/* The other shipped locales arrive as chunks the first time a locale is named
   (`BUNDLED_CHUNKS`). Registered through `registerBundles`, so a chunk landing
   repaints and re-labels the document by exactly the path the eager English map
   uses — one notification for the whole map, no second locale truth. The
   pre-mount bootstrap AWAITS this inside its budget (`resolveInitialLocale`), so
   a chunk that arrives in time paints the right language on the first frame;
   the live stream ignores the promise and lets the flip land when it lands. */
export const localeBundleLoader = createLocaleBundleLoader({
	activate: (entries) => {
		messageRuntime.registerBundles(entries);
	},
});
export const wireCatalogueLoader = createWireLoader({
	context: () => ({ origin: typeof location === "object" ? location.origin : "", locale: localeSnapshot.backendLocale }),
	capabilities: () => capabilities,
	activate: (namespace, locale, messages) => { messageRuntime.registerWire(namespace, locale, messages); },
	deactivate: (namespace, locale) => { messageRuntime.unregisterWire(namespace, locale); },
});
export function initializeLocaleMetadata(): void {
	if (typeof document === "object") {
		document.documentElement.lang = localeSnapshot.uiLocale;
		document.documentElement.dir = localeSnapshot.direction;
	}
}
function publishLocaleSnapshot(backendLocale = localeSnapshot.backendLocale): void {
	const uiLocale = messageRuntime.uiLocaleFor(backendLocale);
	localeSnapshot = Object.freeze({ backendLocale, uiLocale, direction: directionFor(uiLocale), revision: localeSnapshot.revision + 1 });
	wireCatalogueLoader.invalidateContext();
	initializeLocaleMetadata();
	emit(); // one existing notification channel, including same-locale registration
}
/* The pins the user has ASKED FOR and the daemon has not answered for yet,
   held as the value that was asked for. An overlay on the server's list, never
   a rewrite of it, and the distinction is the whole point.

   `applySessionPin` used to write straight into `sessions`, and the list
   PARTITIONS by `pinned`, so pressing pin lifted the row into ★ Pinned before
   the daemon agreed. That reorder is what moved the reader's rows: the browser
   reacts to a list that reorders under it by adjusting the scroll (scroll
   anchoring), measured at +88.0px on a successful pin and −51.0px at 100% /
   −101.5px at 200% root font on an ordinary refusal — against a screen that
   wrote `scrollTop` zero times in 72 instrumented runs.

   A mark is enough for the instant feedback the gesture needs: the row's ★ is
   drawn from it at once, while every DECISION (which section a row renders in,
   and therefore the order the reader sees) stays on the confirmed flag until
   the daemon's own list repaint says so. */
let pinMarks: ReadonlyMap<string, boolean> = new Map();
/* THE ASK SIGNATURE'S REVISION (design §5.3). The aggregate asks sheet reads
   `GET /api/asks` on demand — an HTTP route, deliberately not a feed — so it
   needs a signal for WHEN re-reading is worth doing. The list frame carries
   every session's `asks_open`, and a change in that signature is exactly "a
   queued ask appeared, settled, or changed hands" — the events a reader of the
   sheet would want to see. A counter rather than a boolean so two changes
   between renders cannot collapse into one; the signature compares the count
   per session, so an unrelated repaint (a streaming session bumping its
   activity 30x/s) does not move it.

   WHY NOT EVERY LIST FRAME: a list frame is emitted on every projection push,
   which is ~30/s while a turn streams. Re-reading the whole aggregate on each
   would be a poll disguised as an event. */
let asksRevision = 0;
let asksSignature = "";
let waitingTotal = 0;
const projections = new Map<string, ProjectionSlot>();// useSyncExternalStore requires referentially stable snapshots, including the
// first render before the route's effect has subscribed its SSE stream.
const EMPTY_PROJECTION_SLOT: ProjectionSlot = { projection: null, connected: false };

const listeners = new Set<() => void>();
let streamEmitPending = false;
/** Both streams can update in one paint. Gestures still emit synchronously. */
function emitStream() {
	if (streamEmitPending) return;
	streamEmitPending = true;
	const flush = () => { streamEmitPending = false; emit(); };
	if (typeof requestAnimationFrame === "function") requestAnimationFrame(flush);
	else setTimeout(flush, 16);
}


/* THE EAGER ENGLISH RELAY COPY, registered before any consumer renders the relay
   (the RFC's "bundle a bootstrap set", §2.1/§3.3). This is what makes the
   owned-copy language an ACTUAL rendered fact rather than a claim: English is
   complete in every owned namespace by construction, and `uiLocaleFor` selects a
   non-English UI locale only when EVERY owned namespace carries the WHOLE English
   key set plus that locale. A locale with one absent or partial owned namespace
   therefore paints the whole surface EN/LTR — never a per-key mix — and
   `lang`/`dir` describe the copy on screen, not the backend preference (that
   stays on `useLanguage`). The generator emits the explicit owned namespaces
   only; no wire prose is bundled, so this cannot smuggle a served namespace into
   the client.
   THE OTHER SHIPPED LOCALES ARE CHUNKS, not part of this map: one
   `bundled.<locale>.gen.ts` each, requested when a locale is named and awaited
   only inside the pre-mount budget (`localeBundleLoader`, `resolveInitialLocale`).
   A locale's copy is paid for only when its chunk is asked for, never by a reader
   who never selects it. No size is quoted here: the chunk set grows every time a
   catalogue completes, so measure `dist/assets` after a `vite build` instead.
   Registration runs through the ONE store channel — `registerBundle`/`registerBundles`
   -> `changed()` -> `publishLocaleSnapshot` — so it repaints and re-labels the
   document instead of creating a second locale truth. Placed AFTER the listener
   set is declared: an init-time registration notifies that set, so registering
   above it would emit into a `listeners` binding still in its temporal dead zone
   and abort module evaluation. */
for (const [namespace, locales] of Object.entries(BUNDLED_OWNED)) {
	for (const [locale, messages] of Object.entries(locales)) {
		messageRuntime.registerBundle(namespace, locale, { ...messages });
	}
}

function emit() {
	for (const l of listeners) l();
}

function subscribe(l: () => void): () => void {
	listeners.add(l);
	return () => listeners.delete(l);
}

/**
 * The bridge into module state. Selector results are the module values
 * themselves (primitives, or Map lookups returning the same object between
 * emissions), so useSyncExternalStore stays stable without a cache.
 */
export function useSessions(): {
	sessions: SessionSummary[];
	connected: boolean;
	/** Every accepted list frame increments this once; it never moves on a
	    component render. A write that compares it before and after can tell
	    whether a newer authoritative frame landed meanwhile. */
	revision: number;
} {
	const list = useSyncExternalStore(subscribe, () => sessions);
	const connected = useSyncExternalStore(subscribe, () => sessionsConnected);
	const revision = useSyncExternalStore(subscribe, () => sessionsRevision);
	return { sessions: list, connected, revision };
}

/** Bounded structural equality for `SessionSummary` rows (primitives plus
    small nested objects/arrays such as `human_unread`, `tags`, `temporary`). */
function sessionFieldEqual(a: unknown, b: unknown, depth = 0): boolean {
	if (Object.is(a, b)) return true;
	if (depth >= 3 || a === null || b === null || typeof a !== "object" || typeof b !== "object") {
		return false;
	}
	if (Array.isArray(a) || Array.isArray(b)) {
		if (!Array.isArray(a) || !Array.isArray(b) || a.length !== b.length) return false;
		for (let i = 0; i < a.length; i++) {
			if (!sessionFieldEqual(a[i], b[i], depth + 1)) return false;
		}
		return true;
	}
	const left = a as Record<string, unknown>;
	const right = b as Record<string, unknown>;
	const keys = Object.keys(left);
	if (keys.length !== Object.keys(right).length) return false;
	for (const key of keys) {
		if (!Object.hasOwn(right, key)) return false;
		if (!sessionFieldEqual(left[key], right[key], depth + 1)) return false;
	}
	return true;
}

/** Reuse unchanged `SessionSummary` object references across list frames so
    per-session subscribers (`useSessionSummary`) stay referentially stable. */
export function reuseSessions(
	incoming: SessionSummary[],
	previous: ReadonlyMap<string, SessionSummary>,
): { list: SessionSummary[]; byId: Map<string, SessionSummary> } {
	const byId = new Map<string, SessionSummary>();
	const list = incoming.map((row) => {
		const prior = previous.get(row.session_id);
		const kept = prior !== undefined && sessionFieldEqual(prior, row) ? prior : row;
		byId.set(kept.session_id, kept);
		return kept;
	});
	return { list, byId };
}

/** O(1) live summary for one session id. Unchanged rows retain their exact
    object identity across list ticks so unrelated mention pills never re-render. */
export function useSessionSummary(sessionId: string): SessionSummary | undefined {
	return useSyncExternalStore(subscribe, () => sessionsById.get(sessionId));
}

/** The pins the user has asked for and the daemon has not confirmed yet, keyed
    by session id. A selector of its own, like `useProjection`: it is a slice of
    store state with its own change signal, and a caller that reads the list
    alone (the sections' order) must not be made to re-render by a mark, nor to
    miss one. The Map is replaced rather than mutated, so its identity is what
    `useSyncExternalStore` compares. */
export function usePinMarks(): ReadonlyMap<string, boolean> {
	return useSyncExternalStore(subscribe, () => pinMarks);
}

/** The mark-all receipt, as MODULE state rather than component state.

    Two things the component-local version could not answer (design D3, UX
    U2/U8): a glance into a conversation and back (``#/`` -> ``#/s/<id>`` ->
    ``#/``) unmounted the screen and erased the receipt -- the only explanation
    of a partial or failed clear -- and the receipt never expired, so it
    outlived the gesture indefinitely. Module state carries it across a route
    change; the TTL bounds it; ``null`` clears it (the next press, or the
    dismiss control on the line itself).

    Same shape as ``pinMarks`` above and for the same reason: this is a slice
    of state with its own change signal, so a caller that only reads the list
    must not be made to re-render by it. */
export interface MarkNotice {
	text: string;
	danger: boolean;
}

let markNotice: MarkNotice | null = null;

/** How long a receipt survives once it is ON SCREEN, without the reader
    dismissing it -- long enough to read after a glance away, short enough that
    it does not outlive the gesture it describes (UX round 1, U8). */
export const MARK_NOTICE_TTL_MS = 12000;

export function useMarkNotice(): MarkNotice | null {
	const notice = useSyncExternalStore(subscribe, () => markNotice);
	/* THE CLOCK RUNS ONLY WHILE THE RECEIPT IS BEING LOOKED AT (UX round 2, U9).
	   A store-owned timer armed at publish kept ticking through a route change,
	   so a glance into a conversation longer than the TTL still erased the
	   receipt on return -- and the receipt is the only explanation of a partial
	   or failed clear (the same U2 reason it outlives the route change at all).
	   Owning the timer HERE, and clearing it on unmount, ties the window to the
	   reader's own viewing time: leaving the screen pauses the clock, coming
	   back restarts it, and a fresh receipt gets its own full window. */
	useEffect(() => {
		if (notice === null) return;
		const timer = setTimeout(() => publishMarkNotice(null), MARK_NOTICE_TTL_MS);
		return () => clearTimeout(timer);
	}, [notice]);
	return notice;
}

/** Publish (``notice``) or clear (``null``) the receipt. No timer lives here:
    the consuming hook owns the countdown, so an unmounted screen cannot expire
    a receipt nobody is looking at (U9), and ``null`` is also how the dismiss
    control and every new press clear the line. */
export function publishMarkNotice(notice: MarkNotice | null): void {
	markNotice = notice;
	emit();
}

/** The inbox badge block (see `notificationsBlock`), as the last list frame
    carried it. `undefined` when the relay does not serve the inbox. */
export function useNotificationsBlock(): NotificationsBlock | undefined {
	return useSyncExternalStore(subscribe, () => notificationsBlock);
}

/** Keep only finite, non-negative integers: a wire value is untrusted, and a
    count this screen cannot vouch for must read as absent, never as a number. */
function readNotificationsBlock(raw: unknown): NotificationsBlock | undefined {
	if (raw === undefined || raw === null || typeof raw !== "object" || Array.isArray(raw)) return undefined;
	const block: NotificationsBlock = {};
	for (const key of ["unread_count", "waiting_count", "waiting_unread_count", "high_water"] as const) {
		const value = (raw as Record<string, unknown>)[key];
		if (typeof value === "number" && Number.isInteger(value) && value >= 0) block[key] = value;
	}
	return block;
}

/** The badge formula, ONE everywhere (D16): unread updates + unread live asks.
    `undefined` when either half is unknown, so the caller draws nothing. */
export function notificationsBadge(block: NotificationsBlock | undefined): number | undefined {
	if (block?.unread_count === undefined || block.waiting_unread_count === undefined) return undefined;
	return block.unread_count + block.waiting_unread_count;
}

/** The daemon's capability answer (``capabilities`` on the list payload). */
export function useCapabilities(): Capabilities | null {
	return useSyncExternalStore(subscribe, () => capabilities);
}

export function useLanguage(): string | null {
	return useSyncExternalStore(subscribe, () => localeSnapshot.backendLocale);
}
export function useLocaleSnapshot(): LocaleSnapshot {
	return useSyncExternalStore(subscribe, () => localeSnapshot);
}

/* DELETED TEMPORARY CHATS this page has been told about (404
   `session_temporary_deleted` on the events stream or a write), id → the
   relay's `deleted_at` (epoch s, or null when it sent none). The session
   screen swaps to the tombstone on this and nothing else: a plain 404 or an
   outage is not a deletion, and painting "deleted" for one would be a lie. */
let temporaryTombstones: ReadonlyMap<string, number | null> = new Map();

export function recordTemporaryTombstone(sessionId: string, deletedAt: unknown): void {
	if (temporaryTombstones.has(sessionId)) return;
	temporaryTombstones = new Map(temporaryTombstones).set(
		sessionId,
		typeof deletedAt === "number" && Number.isFinite(deletedAt) ? deletedAt : null,
	);
	/* The cached transcript goes with the chat: the tombstone must not leave
	   the deleted conversation readable behind it. */
	projections.delete(sessionId);
	projectionDigests.delete(sessionId);
	emit();
}

/** `undefined` while the chat is not known to be deleted. */
export function useTemporaryTombstone(sessionId: string): number | null | undefined {
	return useSyncExternalStore(subscribe, () =>
		temporaryTombstones.has(sessionId) ? (temporaryTombstones.get(sessionId) ?? null) : undefined,
	);
}

/* The conversation this page last opened. The list's Temporary group opens on
   its own while it holds this chat (the reader came back from it). Page state
   only: a reload starts collapsed, which is the group's default. */
let lastViewedSession: string | null = null;

export function noteViewedSession(sessionId: string): void {
	lastViewedSession = sessionId;
}

export function getLastViewedSession(): string | null {
	return lastViewedSession;
}

export function useProjection(sessionId: string): ProjectionSlot {
	return useSyncExternalStore(
		subscribe,
		() =>
			projections.get(sessionId) ?? EMPTY_PROJECTION_SLOT,
	);
}

/** The list stream as the ask watcher reads it: when it last spoke and whether
    it is connected. Plain reads, no subscription. */
export function listStreamHealth(): { lastFrameAt: number | null; connected: boolean } {
	return { lastFrameAt: listFrameAt, connected: sessionsConnected };
}

/** Check the current authenticated frame at dispatch, not the one from the
 * first edit. Even idle/provisional owners have a nonempty live_state. */
export function canPrewarmSession(sessionId: string | undefined): boolean {
	const start = capabilities?.session_start;
	if (!sessionsConnected || start?.version !== 1 || start.prewarm !== true) return false;
	if (!sessionId) return true; // Library question with no linked conversation yet.
	const row = sessionsById.get(sessionId);
	return !!row && row.locality !== "remote" && !row.running && !row.streaming && !row.degraded &&
		(row.live_state === "" || (row.live_state === undefined && row.ended === true));
}

export function useCanPrewarmSession(enabled: boolean, sessionId: string | undefined): boolean {
	return useSyncExternalStore(subscribe, () => enabled && canPrewarmSession(sessionId));
}

/** A conversation's display name off the list, for the arrival banner. */
export function sessionNameOf(sessionId: string): string | undefined {
	const name = sessionsById.get(sessionId)?.conversation_name;
	return name ? name : undefined;
}

/** Waiting asks across every conversation, as the list stream reports them
    (`asks_open` per row): the bell's number, live without a read. */
export function useWaitingTotal(): number {
	return useSyncExternalStore(subscribe, () => waitingTotal);
}

/** A counter that moves whenever the outstanding-ask population changes.

    The aggregate asks sheet subscribes to it so a new ask (or one settled on
    another surface) re-reads `GET /api/asks` without anybody pressing
    refresh — and without re-reading on every unrelated repaint. */
export function useAsksRevision(): number {
	return useSyncExternalStore(subscribe, () => asksRevision);
}

/* THE ASKS SHEET'S LAST SUCCESSFUL READ, as MODULE state.

   WHY IT LIVES HERE. A chip in the agent's prose must say `withdrawn` for an
   ask that has left the live frame — the one settled state with no transcript
   receipt — and the only source that still knows it is the aggregate the asks
   sheet reads. The sheet owns that read; the transcript owns the chip. Lifting
   the rows into the store is what lets the two agree without the transcript
   issuing a second read of the same index on every session view.

   IT IS A CACHE, NOT A TRUTH: `null`/absent before the sheet has ever been
   opened means "not read yet", which draws an id as plain rather than guessed.
   The chip reads it filtered to its own session (ids repeat across sessions). */
let askChipSettled: PendingAsk[] = [];
let askChipSettledSignature = "";

/** Order-insensitive, and per-ask: a re-rank is not new information, a state or
    question change is. `askRowsSignature` is the same rule the sheet uses for
    its own re-reads, extended with the head question the chip's label carries. */
function askChipSettledSignatureOf(rows: readonly PendingAsk[]): string {
	return rows
		.map((row) =>
			`${row?.session_id ?? ""}:${row?.ask_id ?? ""}:${row?.status ?? ""}:${
				String(row?.questions?.[0]?.question ?? "")
			}`,
		)
		.sort()
		.join("|");
}

/** Remember the asks sheet's successful aggregate read for the chips. */
export function rememberAskChipSettled(rows: PendingAsk[] | null | undefined): void {
	const next = Array.isArray(rows) ? rows : [];
	const signature = askChipSettledSignatureOf(next);
	if (signature === askChipSettledSignature) return;
	askChipSettledSignature = signature;
	askChipSettled = next;
	emit();
}

/** The last aggregate read, for chips that must name a settled ask. */
export function useAskChipSettled(): PendingAsk[] {
	return useSyncExternalStore(subscribe, () => askChipSettled);
}

/** Fold one list frame's per-session ask counts into a signature.

    PURE and exported so the rule is testable on its own (agent review round 1,
    R4): the sheet mocks the hook, so nothing exercised the part that decides
    WHEN a re-read is worth doing. The rule is threefold and each clause is a
    deliberate answer: per-SESSION counts (so an unrelated repaint of a session
    streaming at 30/s cannot move it), ORDER-INSENSITIVE (the daemon's row order
    is its own rank and a re-rank is not new information), and a runtime that
    does not publish asks contributes NOTHING rather than a zero (absence is the
    capability proxy, §4 — a zero would be a claim it cannot make).

    A TIMED-OUT ASK IS NOT IN THE COUNT (#2388), so a session holding only
    lapsed asks contributes nothing, and dismissing or late-answering one does
    not move this signature. An open asks sheet learns that from the
    conversation's own projection rows instead (`askRowsSignature`). */
export function asksPopulationSignature(rows: SessionSummary[]): string {
	const parts: string[] = [];
	for (const row of rows) {
		const count = row?.asks_open;
		if (typeof count !== "number" || count <= 0) continue;
		parts.push(`${row.session_id}:${count}`);
	}
	parts.sort();
	return parts.join(",");
}

function publishAsksRevision(rows: SessionSummary[]): void {
	waitingTotal = rows.reduce((sum, row) => sum + (Number(row?.asks_open) > 0 ? Number(row.asks_open) : 0), 0);
	const next = asksPopulationSignature(rows);
	if (next === asksSignature) return;
	asksSignature = next;
	asksRevision += 1;
}

/* ------------------------------------------------------------------ */
/* Streams                                                             */
/* ------------------------------------------------------------------ */

const BACKOFF_MIN_MS = 250;
const BACKOFF_MAX_MS = 10000;
const SILENCE_MS = 35000;
const WAKE_SILENCE_MS = 20000;
const OUTAGE_GRACE_MS = 2500;
// A seed is sent even by a leg that immediately dies. Require continuous
// residency before calling it recovered; shorter than the outage grace so a
// quick working reconnect never paints a false outage while proving itself.
const STABLE_STREAM_MS = 2000;

/** Incremental SSE framing, including comments and CR/LF/CRLF boundaries.
 * Resynchronization uses full snapshots, never Last-Event-ID replay. */
export function sseFramer(deliver: (event: string, data: string) => void) {
	let line = "", event = "", data: string[] = [], afterCR = false;
	const finish = () => {
		if (!line) {
			if (data.length) deliver(event || "message", data.join("\n"));
			event = ""; data = [];
		} else if (!line.startsWith(":")) {
			const colon = line.indexOf(":");
			const key = colon < 0 ? line : line.slice(0, colon);
			let value = colon < 0 ? "" : line.slice(colon + 1);
			if (value.startsWith(" ")) value = value.slice(1);
			if (key === "event") event = value;
			if (key === "data") data.push(value);
		}
		line = "";
	};
	return (chunk: string) => {
		for (const char of chunk) {
			if (afterCR && char === "\n") { afterCR = false; continue; }
			afterCR = char === "\r";
			if (char === "\r" || char === "\n") finish();
			else line += char;
		}
	};
}

/** Fetch rather than EventSource: the tunnel's clean 60 s lease rotation is
 * routine, comments prove liveness, and HTTP 401/503 must remain observable.
 * The last good view survives brief failures; only a sustained outage reaches
 * onDisconnect. Each onOpen establishes a NEW snapshot/version fence.
 * onData returns false for an invalid/stale snapshot; its connected argument
 * stays false during a reported outage. onRecovered restores connectivity
 * only after an accepted snapshot and a continuously open stability window. */
export function openEventStream(
	url: string | (() => string), event: string, onData: (data: string, connected: boolean) => boolean | void,
	onOpen: () => void, onDisconnect: () => void,
	onRecovered: () => void = () => {},
	/* A 404 whose typed `code` the caller recognises as PERMANENT (a deleted
	   temporary chat): returning true ends the stream instead of retrying a
	   resource that will never come back. Any other 404 keeps the retry policy. */
	onGone?: (code: string, body: Record<string, unknown>) => boolean,
	onUnchanged?: (data: string, connected: boolean) => boolean | void,
): () => void {
	let closed = false, failures = 0, generation = 0, lastByte = Date.now();
	let controller: AbortController | null = null;
	let retry: ReturnType<typeof setTimeout> | null = null;
	let watchdog: ReturnType<typeof setTimeout> | null = null;
	let outage: ReturnType<typeof setTimeout> | null = null;
	let reported = false, inBackoff = false;
	let reader: ReadableStreamDefaultReader<Uint8Array> | null = null;
	let stableTimer: ReturnType<typeof setTimeout> | null = null;
	const clearWatchdog = () => { if (watchdog !== null) clearTimeout(watchdog); watchdog = null; };
	const unhealthy = () => {
		if (reported || outage !== null || closed) return;
		outage = setTimeout(() => { outage = null; reported = true; onDisconnect(); }, OUTAGE_GRACE_MS);
	};
	const healthy = () => {
		if (outage !== null) clearTimeout(outage);
		outage = null;
		const wasReported = reported;
		reported = false; failures = 0;
		if (wasReported) onRecovered();
	};
	const schedule = (delay: number, backoff: boolean) => {
		if (closed) return;
		inBackoff = backoff;
		retry = setTimeout(() => { retry = null; inBackoff = false; void connect(); }, delay);
	};
	const stopLeg = () => {
		controller?.abort();
		void reader?.cancel().catch(() => {});
		reader = null;
		clearWatchdog();
		if (stableTimer !== null) clearTimeout(stableTimer);
		stableTimer = null;
	};
	const connect = async () => {
		if (closed) return;
		const id = ++generation;
		stopLeg();
		const ctl = new AbortController(); controller = ctl;
		const current = () => !closed && generation === id;
		let opened: number | null = null, eof = false, stalled = false;
		let retryAfter: number | undefined;
		let acceptedSnapshot = false;
		const recoverIfStable = () => {
			if (current() && acceptedSnapshot && opened !== null && Date.now() - opened >= STABLE_STREAM_MS) healthy();
		};
		const arm = () => {
			clearWatchdog();
			watchdog = setTimeout(() => {
				if (!current()) return;
				stalled = true; unhealthy(); stopLeg();
			}, SILENCE_MS);
		};
		// Covers a fetch whose headers never arrive as well as a stalled body.
		lastByte = Date.now(); arm();
		try {
			const targetUrl = typeof url === "function" ? url() : url;
			const response = await fetch(targetUrl, {
				credentials: "same-origin", cache: "no-store",
				headers: { Accept: "text/event-stream" }, signal: ctl.signal,
			});
			if (!current()) { void response.body?.cancel(); return; }
			if (response.status === 401) {
				clearCachedProjections(true);
				dispose(); handleUnauthorized(); return;
			}
			if (!response.ok || !response.body || !response.headers.get("content-type")?.includes("text/event-stream")) {
				if (response.status === 404 && onGone) {
					let body: Record<string, unknown> = {};
					try {
						const parsed: unknown = await response.json();
						if (parsed && typeof parsed === "object") body = parsed as Record<string, unknown>;
					} catch { /* A non-JSON 404 names nothing; keep retrying. */ }
					if (!current()) return;
					if (typeof body.code === "string" && onGone(body.code, body)) {
						dispose(); return;
					}
				}
				if (response.status === 503) {
					const header = response.headers.get("retry-after");
					if (header) {
						const value = /^\d+(\.\d+)?$/.test(header) ? Number(header) * 1000 : Date.parse(header) - Date.now();
						if (Number.isFinite(value)) retryAfter = Math.max(250, Math.min(30000, value));
					}
				}
				void response.body?.cancel(); throw response;
			}
			opened = Date.now(); onOpen();
			stableTimer = setTimeout(recoverIfStable, STABLE_STREAM_MS);
			const localReader = response.body.getReader(); reader = localReader;
			const decoder = new TextDecoder();
			const parse = sseFramer((name, data) => {
				if (!current()) return;
				if (name === "unchanged" && onUnchanged) {
					if (onUnchanged(data, !reported) !== false) acceptedSnapshot = true;
					recoverIfStable();
					return;
				}
				if (name !== event) return;
				// Accept every snapshot BEFORE batching renders. Last-arrival raw
				// coalescing hid version 9 behind version 8 before the fence could
				// see it. The daemon already caps projection/list rates at 10/2.5Hz.
				if (onData(data, !reported) !== false) acceptedSnapshot = true;
				recoverIfStable();
			});
			for (;;) {
				const { done, value } = await localReader.read();
				if (!current()) return;
				if (done) { eof = true; break; }
				if (value?.length) {
					lastByte = Date.now(); arm();
					parse(decoder.decode(value, { stream: true }));
				}
			}
		} catch { /* Network failure follows the bounded retry policy below. */ }
		finally {
			if (current()) {
				clearWatchdog(); reader = null;
				if (stableTimer !== null) clearTimeout(stableTimer);
				stableTimer = null;
			}
		}
		if (!current()) return;
		if (!stalled && eof && acceptedSnapshot && opened !== null && Date.now() - opened >= 5000) {
			// Security lease unchanged: reauthorize with a fresh request, no UI blip.
			schedule(Math.random() * 250, false); return;
		}
		unhealthy();
		if (stalled) { schedule(0, false); return; }
		const delay = Math.min(BACKOFF_MAX_MS, BACKOFF_MIN_MS * 2 ** Math.min(failures++, 10));
		schedule(retryAfter ?? delay * (0.5 + Math.random() * 0.5), true);
	};
	const wake = () => {
		if (closed || document.visibilityState === "hidden") return;
		if (inBackoff || Date.now() - lastByte >= WAKE_SILENCE_MS) {
			if (retry !== null) clearTimeout(retry);
			retry = null; inBackoff = false;
			unhealthy(); void connect();
		}
	};
	const hasDOM = typeof window !== "undefined" && typeof document !== "undefined";
	if (hasDOM) {
		window.addEventListener("pageshow", wake); window.addEventListener("online", wake);
		document.addEventListener("visibilitychange", wake);
	}
	const dispose = () => {
		closed = true; generation++;
		if (retry !== null) clearTimeout(retry);
		if (outage !== null) clearTimeout(outage);
		stopLeg();
		if (hasDOM) {
			window.removeEventListener("pageshow", wake); window.removeEventListener("online", wake);
			document.removeEventListener("visibilitychange", wake);
		}
	};
	void connect();
	return dispose;
}

/* ------------------------------------------------------------------ */
/* Session list stream, refcounted                                     */
/* ------------------------------------------------------------------ */

let listStreamClose: (() => void) | null = null;
let listStreamRefs = 0;
let listStreamLinger: ReturnType<typeof setTimeout> | null = null;
/* WHETHER THE OPEN LIST STREAM ASKED FOR TEMPORARY ROWS. The flag is a
   connection-open parameter on the relay (`_list_frame`, like `include_peers`),
   and the capability that permits sending it arrives on the stream's own first
   frame — so the stream opens without it and is reopened once with it when the
   relay advertises `features.temporary_chats`, and reopened without it if a
   later frame withdraws the capability (fail closed: never send it unasked). */
let listIncludesTemporary = false;

function sessionListUrl(): string {
	return listIncludesTemporary ? "/api/sessions/events?include_temporary=1" : "/api/sessions/events";
}

function reopenSessionListStream(): void {
	if (listStreamClose === null) return;
	listStreamClose();
	listStreamClose = openSessionListStream();
}

export function retainSessionListStream(): () => void {
	listStreamRefs++;
	if (listStreamLinger !== null) clearTimeout(listStreamLinger);
	listStreamLinger = null;
	if (listStreamClose === null) listStreamClose = openSessionListStream();
	return () => {
		listStreamRefs--;
		if (listStreamRefs === 0 && listStreamClose) {
			// React destroys before creating the next route. A brief linger makes
			// list/conversation navigation reuse the same authenticated stream.
			listStreamLinger = setTimeout(() => {
				listStreamLinger = null;
				if (listStreamRefs) return;
				listStreamClose?.(); listStreamClose = null;
			}, 10000);
		}
	};
}

function openSessionListStream(): () => void {
	/* The list frame handler, unchanged but for the temporary reopen below; it
	   stays at its historical indentation so the move is reviewable. */
	{
		return openEventStream(
			sessionListUrl(),
			"sessions",
			(data, connected) => {
				try {
					const payload = JSON.parse(data) as {
						sessions: SessionSummary[];
						capabilities?: Capabilities;
						notifications?: unknown;
					};
					if (!Array.isArray(payload.sessions)) return false;
					const reused = reuseSessions(payload.sessions, sessionsById);
					sessions = reused.list;
					sessionsById = reused.byId;
					sessionsRevision++;
					capabilities = payload.capabilities ?? null;
					notificationsBlock = readNotificationsBlock(payload.notifications);
					wireCatalogueLoader.invalidateCapabilities();
					sessionsConnected = connected;
					listFrameAt = Date.now();
					publishAsksRevision(payload.sessions);
					/* A frame is the daemon's answer for every row it carries, so a mark
					   it AGREES with has been confirmed and is dropped: from here the
					   confirmed flag alone renders the row, in the section it belongs in.
					   A mark the frame contradicts is kept — a repaint older than the
					   press is not an answer to it — and a refused POST is cleared by the
					   screen that sent it. */
					settlePinMarks(payload.sessions);
					emitStream();
					const wantTemporary = temporaryChatsEnabled(capabilities);
					if (wantTemporary !== listIncludesTemporary) {
						listIncludesTemporary = wantTemporary;
						/* Not from inside this stream's own read loop: the reopen
						   disposes the leg that is delivering this frame. */
						setTimeout(reopenSessionListStream, 0);
					}
					return true;
				} catch {
					/* A malformed frame is dropped; the next one repaints. */
					return false;
				}
			},
			() => {}, // HTTP headers cannot certify a retained list as current.
			() => {
				sessionsConnected = false;
				emitStream();
			},
			() => { sessionsConnected = true; emitStream(); },
		);
	}
}

/* ------------------------------------------------------------------ */
/* Config stream (resolved language), refcounted                       */
/* ------------------------------------------------------------------ */

const CONFIG_STREAM_PATH = "/api/config/events";

let configStreamClose: (() => void) | null = null;
let configStreamCancel: (() => void) | null = null;
let configStreamRefs = 0;

/** The resolved locale a config frame names, or null if it names none. */
function parseConfigLanguage(data: string): string | null {
	try {
		const payload = JSON.parse(data) as {
			changed_keys?: string[];
			language?: string;
		};
		return isResolvedLocale(payload.language) ? payload.language : null;
	} catch {
		/* A malformed frame is dropped; the next one repaints. */
		return null;
	}
}

function applyConfigFrame(data: string): Promise<void> | null {
	const language = parseConfigLanguage(data);
	if (!language) return null;
	publishLocaleSnapshot(language);
	// The English surface is already complete; this asks for the resolved
	// locale's chunk. The live stream drops the returned promise and lets the
	// flip land when it lands; the pre-mount bootstrap awaits it inside
	// `LOCALE_BOOTSTRAP_BUDGET_MS` before it commits the snapshot the first frame
	// renders from (two publishes on the way, never painted: `resolveInitialLocale`).
	return localeBundleLoader.ensure(language);
}

/* Probe ONCE whether this daemon serves the config stream.

   An older daemon answers 404 on ``/api/config/events``. Keep capability
   negotiation separate from transport retry: subscribing blind would retry a
   route that will never exist. One probe fetch settles it: headers
   land immediately even for a live event-stream (``fetch`` resolves on them;
   the body is then cancelled).

   ONLY 404 is PERMANENT absence (CI round 1, MINOR-3); 401 is a terminal
   authentication transition. Every other non-ok answer — a 5xx behind a restarting proxy, a captive portal, a tunnel that
   is not up yet — is TRANSIENT and branches to the retry path, so it
   self-heals instead of disabling live language for the whole load; a
   NETWORK failure is the same retry. A daemon that disappears AFTER a
   successful probe keeps the stream wrapper's normal reconnect behaviour;
   the probe covers the mixed-version load. */
async function configEndpointPresence(signal: AbortSignal): Promise<"present" | "absent" | "retry" | "unauthorized"> {
	try {
		const res = await fetch(CONFIG_STREAM_PATH, {
			headers: { Accept: "text/event-stream" }, signal,
		});
		const isStream =
			(res.headers.get("content-type") ?? "").includes("text/event-stream");
		// Headers settle capability presence. Waiting for cancellation would let
		// a stalled body strand negotiation after the headers already arrived.
		void res.body?.cancel().catch(() => {});
		if (signal.aborted) return "retry";
		// The owning subscription must fence this result BEFORE auth cleanup:
		// a late response from a disposed/replaced probe owns no current drafts.
		if (res.status === 401) return "unauthorized";
		if (res.ok && isStream) return "present";
		return res.status === 404 ? "absent" : "retry";
	} catch {
		return "retry";
	}
}

export function retainConfigStream(): () => void {
	configStreamRefs++;
	if (configStreamRefs === 1) {
		let disposed = false;
		let attempt = 0;
		let timer: ReturnType<typeof setTimeout> | null = null;
		let probe: AbortController | null = null;
		let probeDeadline: ReturnType<typeof setTimeout> | null = null;
		let probeStarted = 0;
		const stopProbe = () => {
			probe?.abort(); probe = null;
			if (probeDeadline !== null) clearTimeout(probeDeadline);
			probeDeadline = null;
		};
		const start = async () => {
			if (disposed) return;
			stopProbe();
			const controller = new AbortController(); probe = controller;
			probeStarted = Date.now();
			// Capability negotiation precedes openEventStream, so it needs the SAME
			// silence bound; otherwise a fetch with no headers never reaches retry.
			probeDeadline = setTimeout(() => controller.abort(), SILENCE_MS);
			const presence = await configEndpointPresence(controller.signal);
			if (disposed || probe !== controller) return;
			stopProbe();
			if (presence === "unauthorized") { clearCachedProjections(true); handleUnauthorized(); return; }
			if (presence === "retry") {
				const delay = Math.min(BACKOFF_MAX_MS, BACKOFF_MIN_MS * 2 ** attempt++);
				timer = setTimeout(() => { timer = null; void start(); }, delay);
				return;
			}
			if (presence === "absent") return; // terminal, no retries
			configStreamClose = openEventStream(
				CONFIG_STREAM_PATH,
				"config",
				// The live subscription drops the chunk promise: the flip lands when
				// the chunk does. Only the pre-mount bootstrap awaits it.
				(data) => { void applyConfigFrame(data); },
				() => {},
				() => {},
			);
		};
		const wake = () => {
			if (disposed || document.visibilityState === "hidden") return;
			// Match ordinary SSE wakeups: skip a backoff or replace a silent leg,
			// but never churn an established subscription on foreground events.
			if (timer !== null || (probe !== null && Date.now() - probeStarted >= WAKE_SILENCE_MS)) {
				if (timer !== null) clearTimeout(timer);
				timer = null; void start();
			}
		};
		const hasDOM = typeof window !== "undefined" && typeof document !== "undefined";
		if (hasDOM) {
			window.addEventListener("pageshow", wake); window.addEventListener("online", wake);
			document.addEventListener("visibilitychange", wake);
		}
		configStreamCancel = () => {
			disposed = true;
			stopProbe();
			if (timer !== null) clearTimeout(timer);
			if (hasDOM) {
				window.removeEventListener("pageshow", wake); window.removeEventListener("online", wake);
				document.removeEventListener("visibilitychange", wake);
			}
			configStreamClose?.();
			configStreamClose = null;
		};
		void start();
	}
	return () => {
		configStreamRefs--;
		if (configStreamRefs === 0) {
			configStreamCancel?.();
			configStreamCancel = null;
		}
	};
}

/* THE FIRST CONTENT PAINT'S LANGUAGE (i18n review round 1, QA Q-2 / design D3).

   The config stream's FIRST frame is the baseline (the daemon's own no-replay
   contract), but it only arrives AFTER the SPA has mounted — so a cold deep
   link painted English copy under whatever metadata the page started with, and
   the flip to Urdu landed after the reader was already looking at it. Resolving
   it BEFORE `main.tsx` renders removes the flip: `lang`/`dir` and the copy they
   describe come from one snapshot on the first frame that has any content.

   THAT INCLUDES THE LOCALE'S OWN CHUNK (i18n review round 2, #3165 major). A
   non-English locale's copy is a lazily loaded chunk, so resolving only the
   backend preference would re-create the very flip this function exists to
   prevent: the first frame would be complete English under `lang="en"` and the
   flip would land when the import resolved (measured at 416.8 ms on an
   uncompressed chunk). The chunk load is therefore AWAITED inside this same
   budget — a chunk that arrives in time paints the right language on the first
   frame, and one that misses it falls back to the documented behaviour: the
   complete English surface now, that locale when the chunk lands later, never a
   half-painted mix.

   One-shot on purpose: this reads exactly the first frame of the SAME route the
   live subscription uses, then cancels the request (the daemon detaches on
   client close), so there is one authority and no extra stream left open. An
   older daemon (404), a dead network or a stream that never speaks before the
   budget leaves the English default in place — the same failure mode the live
   subscription has, and never a blank first paint. */
export const LOCALE_BOOTSTRAP_BUDGET_MS = 1500;

/** Wait for a locale chunk only as long as the bootstrap budget allows.
 *
 *  A slow chunk must never turn the first paint into a hang: past the deadline
 *  the English default stands and the flip lands when the chunk does (the
 *  loader keeps no timer of ours alive — `unref` below). A failed load is not
 *  this function's to report: the loader retries it on its own schedule. */
async function awaitBootstrapChunk(load: Promise<void> | null, deadline: number): Promise<void> {
	if (!load) return;
	const remaining = deadline - Date.now();
	if (remaining <= 0) {
		void load.catch(() => undefined);
		return;
	}
	let timer: ReturnType<typeof setTimeout> | undefined;
	await Promise.race([
		load.catch(() => undefined),
		new Promise<void>(resolve => { timer = setTimeout(resolve, remaining); }),
	]);
	if (timer !== undefined) clearTimeout(timer);
}

export async function resolveInitialLocale(): Promise<void> {
	if (localeSnapshot.backendLocale !== null) return;
	if (typeof fetch !== "function" || typeof AbortController !== "function") return;
	const deadline = Date.now() + LOCALE_BOOTSTRAP_BUDGET_MS;
	const controller = new AbortController();
	const timer = setTimeout(() => controller.abort(), LOCALE_BOOTSTRAP_BUDGET_MS);
	let reader: ReadableStreamDefaultReader<Uint8Array> | null = null;
	try {
		const response = await fetch(CONFIG_STREAM_PATH, {
			headers: { Accept: "text/event-stream" },
			signal: controller.signal,
		});
		if (!response.ok || !response.body) return;
		reader = response.body.getReader();
		const decoder = new TextDecoder();
		let buffered = "";
		for (;;) {
			const { value, done } = await reader.read();
			if (done) return;
			buffered += decoder.decode(value, { stream: true });
			const end = buffered.indexOf("\n\n");
			if (end === -1) continue;
			// A comment/keep-alive block before the baseline is not the baseline:
			// keep reading until a block actually carries a `data:` line, bounded
			// by the same abort budget.
			let language: string | null = null;
			for (const line of buffered.slice(0, end).split("\n")) {
				if (!line.startsWith("data:")) continue;
				language = parseConfigLanguage(line.slice(5).trim()) ?? language;
			}
			buffered = buffered.slice(end + 2);
			if (language) {
				// Start the chunk, wait for it inside the budget, THEN commit the
				// snapshot the first frame renders from. Not one publish but two: the
				// registration below notifies the store's one channel first, emitting an
				// intermediate null-backend English snapshot. No frame sees it — this
				// whole sequence runs before mount. Publishing the preference FIRST would
				// instead set `lang="en"` before the chunk lands and re-create the flip
				// this function exists to prevent (i18n review round 2, #3165 major).
				await awaitBootstrapChunk(localeBundleLoader.ensure(language), deadline);
				publishLocaleSnapshot(language);
				return;
			}
		}
	} catch {
		/* English stays: an absent or stalled stream is not a paint failure. */
	} finally {
		clearTimeout(timer);
		try {
			await reader?.cancel();
		} catch {
			/* the request may already be gone */
		}
		controller.abort();
	}
}

/* ------------------------------------------------------------------ */
/* Per-session projection streams, refcounted                          */
/* ------------------------------------------------------------------ */

/* A connected boolean survives an invisible lease rotation, so it cannot
   identify the boundary between live progress and a reconnect snapshot.
   Tag accepted objects locally instead of adding a field to the wire. */
const projectionEpochs = new WeakMap<SessionProjection, object>();
export function projectionRevealEpoch(projection: SessionProjection | null, connected: boolean): object | undefined {
	return projection && connected ? projectionEpochs.get(projection) : undefined;
}

const MAX_CACHED_PROJECTIONS = 8;
const projectionDigests = new Map<string, string>();

function touchCachedProjection(sessionId: string, value: { projection: SessionProjection | null; connected: boolean }): void {
	projections.delete(sessionId);
	projections.set(sessionId, value);
	while (projections.size > MAX_CACHED_PROJECTIONS) {
		let evicted = false;
		for (const key of projections.keys()) {
			if (key !== sessionId && !projectionStreams.has(key)) {
				projections.delete(key);
				projectionDigests.delete(key);
				evicted = true;
				break;
			}
		}
		if (!evicted) break;
	}
}

export function clearCachedProjections(force = false): void {
	projectionDigests.clear();
	if (force) {
		for (const entry of prefetchInFlight.values()) entry.abort();
		prefetchInFlight.clear();
		prefetchedIds.clear();
		for (const [key, entry] of Array.from(projectionStreams.entries())) {
			if (entry.linger !== null) {
				clearTimeout(entry.linger);
				entry.linger = null;
				entry.close();
				projectionStreams.delete(key);
			}
		}
		projections.clear();
		return;
	}
	for (const key of Array.from(projections.keys())) {
		if (!projectionStreams.has(key)) {
			projections.delete(key);
		}
	}
	for (const key of Array.from(prefetchedIds)) {
		if (!projections.has(key)) prefetchedIds.delete(key);
	}
}

const projectionStreams = new Map<
	string,
	{ close: () => void; refs: number; linger: ReturnType<typeof setTimeout> | null }
>();

/** The conversation screen's compact seed request. Shared with the list's
 *  idle prefetch (`prefetchProjection`) so the digest the prefetch stores is
 *  the one the real open sends back as `have=` and gets `unchanged` for. */
function projectionSeedBaseUrl(sessionId: string): string {
	return `/api/sessions/${encodeURIComponent(sessionId)}/events?steer_journal_order=1&inline_ui=1&inline_ui_image_grid=1&tail=20&details=lazy`;
}

export function retainProjectionStream(
	sessionId: string,
	options: { receipt?: boolean } = {},
): () => void {
	const existing = projectionStreams.get(sessionId);
	if (existing) {
		existing.refs++;
		if (existing.linger !== null) clearTimeout(existing.linger);
		existing.linger = null;
	} else {
		/* A real open supersedes any list prefetch still in flight for this
		   session: the stream below is the same seed and owns the cache writes
		   (and the receipt, which a prefetch must never post). */
		prefetchInFlight.get(sessionId)?.abort();
		prefetchInFlight.delete(sessionId);
		/* Relay-web open receipt (`capabilities.interaction_receipt`): OPT-IN
		   from the conversation screen only (`receipt: true`). Cross-
		   conversation retains (the asks sheet / a bare ask card reading
		   another session's projection) are not conversation opens and must
		   never post a fake `surface:"relay-web"` row into the switch
		   distribution, nor consume a still-pending click gesture from an
		   unrelated navigation. One fire-and-forget receipt per opted-in
		   fresh stream open, stamped click (the gesture that navigated here,
		   or this open when the route was not reached by an in-app click) ->
		   routed (this store entry) -> parsed (first accepted snapshot
		   applied) -> painted (after the frame it triggers). Stamps are
		   clamped monotonic so a client clock step can never make the server
		   drop the derived paint total. */
		const receipt =
			options.receipt === true
				? (() => {
						const openedMs = Date.now();
						const clickMs = takeSessionOpenClick(openedMs) ?? openedMs;
						return {
							streamId: newStreamId(),
							clickMs,
							routedMs: Math.max(clickMs, openedMs),
							parsedMs: null as number | null,
							posted: false,
						};
					})()
				: null;
		const cached = projections.get(sessionId);
		touchCachedProjection(sessionId, cached ? { ...cached, connected: false } : { projection: null, connected: false });
		let awaitingSnapshot = true;
		let revealEpoch = {};
		/* parsed -> painted: the first accepted snapshot, `projection` or the
		   `unchanged` confirmation of a copy this screen already holds (a
		   prefetched or cached open), stamps parsed here and paints after the
		   frame it triggers, once per opted-in open. */
		const markParsed = () => {
			if (receipt === null || receipt.parsedMs !== null) return;
			const parsedMs = Math.max(receipt.routedMs, Date.now());
			receipt.parsedMs = parsedMs;
			afterPaint(() => {
				if (receipt.posted) return;
				receipt.posted = true;
				if (!receiptEnabled(capabilities)) return;
				postOpenReceipt({
					streamId: receipt.streamId,
					sessionId,
					clickMs: receipt.clickMs,
					routedMs: receipt.routedMs,
					parsedMs,
					paintedMs: Math.max(parsedMs, Date.now()),
				});
			});
		};
		/* COMPACT SEED. The relay's seed frame is bounded by `PROJECTION_TRANSCRIPT_LIMIT`
		   (80 rows, each carrying full tool details up to the 700 KB frame cap), and a
		   conversation switch pays for every byte of it before the first row paints.
		   `tail=20` (the daemon's `TAIL_PARAM_MIN`) asks for the newest 20 rows — a
		   phone viewport plus a screen, with the rest one `transcript_has_older`
		   history page away, which this client already pages on — and `details=lazy`
		   strips settled tool rows' expand payloads, which `ToolRow` fetches on
		   demand (`lib/entry-details.ts`) the first time a row is expanded. Older
		   relays ignore both parameters; both transforms run before the daemon's
		   `have=` digest, so the digest and an `unchanged` answer stay consistent.
		   The sliced seed is a CONTIGUOUS tail (`transcript_has_older`, no
		   `transcript_head_pinned`), so the transcript opens on it without a history
		   request — no mount fetch, no head-completion auto-fill — and pages on the
		   reader's first scroll up or top-slot tap (`components/transcript.tsx`,
		   `contiguousSeed`): a switch is one request. */
		const baseUrl = projectionSeedBaseUrl(sessionId);
		const close = openEventStream(
			/* STEER JOURNAL ORDER (`capabilities.steer_journal_order`, docs/mobile.md):
			   always pass `&have=` (empty on first open to opt in to daemon digest
			   stamping, populated with the held digest on reconnects/revisits so
			   unchanged sessions receive a tiny `unchanged` event instead of a full
			   snapshot). */
			() => `${baseUrl}&have=${encodeURIComponent(projectionDigests.get(sessionId) ?? "")}`,
			"projection",
			(data, connected) => {
				let raw: WireProjection & { digest?: unknown };
				let incoming: SessionProjection;
				try {
					raw = JSON.parse(data) as WireProjection & { digest?: unknown };
					incoming = normalizeProjection(raw);
				} catch {
					return false;
				}
				if (incoming.session_id !== sessionId) return false;
				const current = projections.get(sessionId);
				/* The daemon reconciles owner epochs while it is alive. Its counter
				   can restart after reconnection, whose first authenticated snapshot
				   is authoritative. Within that fenced source, keep normal ordering. */
				if (
					!awaitingSnapshot && current?.projection &&
					incoming.version < current.projection.version
				) {
					return false;
				}
				if (current?.projection?.pid !== incoming.pid) revealEpoch = {};
				awaitingSnapshot = false;
				if (typeof raw.digest === "string" && raw.digest) {
					projectionDigests.set(sessionId, raw.digest);
				}
				// Tag the accepted recovery seed even while it is still hidden
				// from motion. onRecovered reuses this snapshot as the baseline;
				// lookup still requires a connected, authenticated projection.
				if (incoming.pid > 0) projectionEpochs.set(incoming, revealEpoch);
				touchCachedProjection(sessionId, { projection: incoming, connected });
				emitStream();
				markParsed();
				return true;
			},
			() => {
				// Connection establishment alone does not validate the old rendered
				// result. Only the new source's first snapshot makes it viewable.
				awaitingSnapshot = true;
				revealEpoch = {};
			},
			() => {
				// Outage reporting can land during a new leg's stability window.
				// Only onOpen resets ordering; a status change must not reopen it.
				const cur = projections.get(sessionId);
				if (cur) {
					/* Retain the last good projection while making its staleness
					   explicit. Recovery swaps only the connection flag until a fresh
					   frame arrives, so a flaky link never blanks selected detail. */
					projections.set(sessionId, { ...cur, connected: false });
					emitStream();
				}
			},
			() => {
				const current = projections.get(sessionId);
				if (current?.projection) {
					projections.set(sessionId, { ...current, connected: true });
					emitStream();
				}
			},
			/* A deleted temporary chat never comes back: stop retrying and let the
			   screen show the tombstone. Every other 404 keeps the retry policy. */
			(code, body) => {
				if (code !== SESSION_TEMPORARY_DELETED_CODE) return false;
				recordTemporaryTombstone(sessionId, body.deleted_at);
				return true;
			},
			(data, connected) => {
				const cur = projections.get(sessionId);
				if (!cur?.projection) return false;
				let next = cur.projection;
				try {
					const parsed = JSON.parse(data) as {
						digest?: unknown;
						version?: unknown;
						activity_started_s?: unknown;
					};
					if (typeof parsed.digest === "string" && parsed.digest) {
						projectionDigests.set(sessionId, parsed.digest);
					}
					if (
						typeof parsed.version === "number" ||
						typeof parsed.activity_started_s === "number"
					) {
						next = {
							...next,
							...(typeof parsed.version === "number" ? { version: parsed.version } : {}),
							...(typeof parsed.activity_started_s === "number"
								? { activity_started_s: parsed.activity_started_s }
								: {}),
						};
					}
				} catch {
					return false;
				}
				awaitingSnapshot = false;
				if (next.pid > 0) projectionEpochs.set(next, revealEpoch);
				touchCachedProjection(sessionId, { projection: next, connected });
				emitStream();
				markParsed();
				return true;
			},
		);
		projectionStreams.set(sessionId, { close, refs: 1, linger: null });
	}
	return () => {
		const entry = projectionStreams.get(sessionId);
		if (!entry) return;
		entry.refs--;
		if (entry.refs > 0) return;
		// A glance at the list and back must not tear down the viewer. After the
		// 5 s linger closes the SSE leg, retain the last projection in the
		// bounded LRU (MAX_CACHED_PROJECTIONS = 8) so revisits paint instantly.
		entry.linger = setTimeout(() => {
			entry.linger = null;
			if (entry.refs > 0) return;
			entry.close();
			projectionStreams.delete(sessionId);
			const cur = projections.get(sessionId);
			if (cur?.projection) {
				touchCachedProjection(sessionId, { projection: cur.projection, connected: false });
			} else {
				projections.delete(sessionId);
				projectionDigests.delete(sessionId);
			}
			emitStream();
		}, 5000);
	};
}

/* ------------------------------------------------------------------ */
/* Idle conversation prefetch                                          */
/* ------------------------------------------------------------------ */

/* The list warms the first visible conversations with the SAME SSE seed the
   conversation screen opens (`lib/session-prefetch.ts`). Only the first
   `projection` frame is kept: it fills the bounded `projections` LRU and the
   `have=` digest, so a tap paints those rows from cache and the real open's
   seed comes back as the tiny `unchanged` event. A prefetch is NOT an open:
   it never posts an open receipt, never consumes the pending click stamp,
   and never creates a `projectionStreams` entry — a real retain during the
   flight aborts it and wins. */
const PREFETCH_TIMEOUT_MS = 4000;
const MAX_PREFETCHED_IDS = 32;
const prefetchedIds = new Set<string>();
const prefetchInFlight = new Map<string, AbortController>();

/** Whether the list may spend a seed request on this session right now. */
export function canPrefetchProjection(sessionId: string): boolean {
	if (!sessionsConnected || !sessionsById.has(sessionId)) return false;
	/* Live, lingering behind the 5 s retain, in flight, or already answered by
	   an earlier prefetch: the stream or the cache owns it, so no second
	   request. */
	if (projectionStreams.has(sessionId) || prefetchInFlight.has(sessionId) || prefetchedIds.has(sessionId)) return false;
	if (projections.get(sessionId)?.projection) return false;
	if (typeof document !== "undefined" && document.visibilityState === "hidden") return false;
	if (typeof navigator !== "undefined" && navigator.onLine === false) return false;
	return true;
}

function rememberPrefetched(sessionId: string): void {
	prefetchedIds.add(sessionId);
	while (prefetchedIds.size > MAX_PREFETCHED_IDS) {
		const oldest = prefetchedIds.values().next().value;
		if (oldest === undefined) break;
		prefetchedIds.delete(oldest);
	}
}

/** Fetch the compact seed for one conversation, keep its first projection
 *  frame in the cache, then close the stream. Resolves true when seeded. */
export function prefetchProjection(sessionId: string, signal?: AbortSignal): Promise<boolean> {
	if (signal?.aborted || !canPrefetchProjection(sessionId)) return Promise.resolve(false);
	const controller = new AbortController();
	prefetchInFlight.set(sessionId, controller);
	const abort = () => controller.abort();
	signal?.addEventListener("abort", abort, { once: true });
	const timeout = setTimeout(abort, PREFETCH_TIMEOUT_MS);
	const url = `${projectionSeedBaseUrl(sessionId)}&have=${encodeURIComponent(projectionDigests.get(sessionId) ?? "")}`;
	return (async () => {
		let reader: ReadableStreamDefaultReader<Uint8Array> | null = null;
		let settled = false;
		let kept = false;
		try {
			const response = await fetch(url, {
				credentials: "same-origin", cache: "no-store",
				headers: { Accept: "text/event-stream" }, signal: controller.signal,
			});
			if (!response.ok || !response.body || !response.headers.get("content-type")?.includes("text/event-stream")) {
				void response.body?.cancel();
				return false;
			}
			reader = response.body.getReader();
			const decoder = new TextDecoder();
			const parse = sseFramer((name, data) => {
				if (settled || name !== "projection") return;
				let raw: WireProjection & { digest?: unknown };
				let incoming: SessionProjection;
				try {
					raw = JSON.parse(data) as WireProjection & { digest?: unknown };
					incoming = normalizeProjection(raw);
				} catch {
					return;
				}
				if (incoming.session_id !== sessionId) return;
				settled = true;
				/* A real open may have started while the seed was in flight; it
				   owns the cache now, so keep nothing. */
				if (projectionStreams.has(sessionId)) return;
				if (projections.get(sessionId)?.projection) return;
				if (typeof raw.digest === "string" && raw.digest) {
					projectionDigests.set(sessionId, raw.digest);
				}
				if (incoming.pid > 0) projectionEpochs.set(incoming, {});
				touchCachedProjection(sessionId, { projection: incoming, connected: false });
				rememberPrefetched(sessionId);
				emitStream();
				kept = true;
			});
			while (!settled) {
				const { done, value } = await reader.read();
				if (done) break;
				if (value?.length) parse(decoder.decode(value, { stream: true }));
			}
			return kept;
		} catch {
			/* Aborted, refused or offline: the real open still fetches its seed. */
			return false;
		} finally {
			clearTimeout(timeout);
			signal?.removeEventListener("abort", abort);
			if (prefetchInFlight.get(sessionId) === controller) prefetchInFlight.delete(sessionId);
			if (!controller.signal.aborted) controller.abort();
			try {
				await reader?.cancel();
			} catch {
				/* the stream may already be gone */
			}
		}
	})();
}

/* ------------------------------------------------------------------ */
/* Seen handshake, optimistic half                                     */
/* ------------------------------------------------------------------ */

/** Optimistic half of the seen handshake (the POST is `markSessionSeen` in
    api.ts): opening a session IS viewing it, so clear `unseen` locally at
    once — back-navigation must never flash a stale `new` mark while the POST
    is in flight. The daemon's next list repaint confirms the clear; if the
    POST fails, that repaint simply restores the mark, which is the honest
    state. */
export function clearSessionUnseen(sessionId: string): void {
	const target = sessionsById.get(sessionId);
	if (!target || !target.unseen) return;
	const updated: SessionSummary = { ...target, unseen: false };
	sessions = sessions.map((s) => (s.session_id === sessionId ? updated : s));
	const nextById = new Map(sessionsById);
	nextById.set(sessionId, updated);
	sessionsById = nextById;
	emit();
}

/** Optimistic half of the pin handshake (the POST is `setSessionPin` in
    api.ts): the row must show its ★ the instant the user acts, or a tap that
    visibly changed nothing reads as a fault. It is a MARK, not a move — see
    the note on `pinMarks` for why the row must not change section until the
    daemon's next list repaint (which `set_pins` already woke) confirms it. */
export function applySessionPin(sessionId: string, pinned: boolean): void {
	if (pinMarks.get(sessionId) === pinned) return;
	pinMarks = new Map(pinMarks).set(sessionId, pinned);
	emit();
}

/** Drops the mark for a row the server has answered for and could NOT pin —
    the POST's own failure path. The row never moved, so there is nothing to
    put back; only the ★ this mark drew has to go. */
export function clearSessionPinMark(sessionId: string): void {
	if (!pinMarks.has(sessionId)) return;
	const next = new Map(pinMarks);
	next.delete(sessionId);
	pinMarks = next;
	emit();
}

/** Confirmation sweep for one list frame: a mark the frame agrees with has
    been confirmed and is retired, so the row is rendered from the daemon's own
    value from that commit on. */
function settlePinMarks(frame: SessionSummary[]): void {
	if (pinMarks.size === 0) return;
	const aged = new Set<string>();
	for (const row of frame) {
		const mark = pinMarks.get(row.session_id);
		if (mark !== undefined && mark === Boolean(row.pinned)) {
			aged.add(row.session_id);
		}
	}
	if (aged.size === 0) return;
	const next = new Map(pinMarks);
	for (const id of aged) next.delete(id);
	pinMarks = next;
}

/* ------------------------------------------------------------------ */
/* Tab title                                                           */
/* ------------------------------------------------------------------ */

/* Two writers decide the title, and they COMPOSE rather than race.

   THE LIST owns the attention aggregate: n = sessions with unseen ||
   needs_attention — finished reading matter plus decisions, the two states that
   want the user (spec §4). It is computed from a module subscription instead of
   a hook because a number in the chrome must not re-render any component.

   A SESSION OR AGENT ROUTE owns its own context (U4, batch 2). A phone's task
   switcher reads `document.title`, and a session route wearing the list's
   `(3) local operator` described the wrong screen — the audit's exact finding.
   The route writer sets `routeTitle`; the list writer keeps applying the count
   whenever no route overrides it, so the count returns the moment the reader is
   back on the list while a conversation route names the conversation. */
let listTitle = "local operator";
let routeTitle: string | null = null;

function applyTabTitle(): void {
	/* The store also loads in non-DOM contexts (the node-env unit suite). */
	if (typeof document === "undefined") return;
	const title = routeTitle ?? listTitle;
	if (document.title !== title) document.title = title;
}

function syncTabTitle(): void {
	const n = sessions.filter((s) => s.unseen || s.needs_attention).length;
	listTitle = n > 0 ? `(${n}) local operator` : "local operator";
	applyTabTitle();
}

subscribe(syncTabTitle);
syncTabTitle();

/** The route's own title while it is mounted; `null` releases the list's.
    A hook rather than a module call so unmount restores the list title without
    the screen having to remember what it was. */
export function useRouteTitle(title: string | null): void {
	useEffect(() => {
		routeTitle = title;
		applyTabTitle();
		return () => {
			routeTitle = null;
			applyTabTitle();
		};
	}, [title]);
}

/* ------------------------------------------------------------------ */
/* Composer drafts, per pid, in localStorage                           */
/* ------------------------------------------------------------------ */

const DRAFT_PREFIX = "lo-mobile-draft:";

/** The answer-draft key for one ask: the CHAT draft's prefix plus an ask
    namespace, so an ask draft is purged by the same auth sweep
    (`private-storage.ts` matches on the prefix) without that sweep needing to
    learn a second spelling. */
const ASK_DRAFT_PREFIX = `${DRAFT_PREFIX}ask:`;

/** What an answer draft holds: the chosen labels (or the typed text) per
 *  question id, plus the questions the user explicitly skipped.
 *
 *  WHY THIS SURVIVES UNMOUNTING (QA round 1 Q-1 = UX round 1 U1, design §5.0's
 *  R7). The draft used to live in `AskCard`'s own `useState`, and the sheet
 *  unmounts when it closes — so collapsing to read the transcript and coming
 *  back re-answered every question from scratch, which is exactly what R7's
 *  "toggling preserves BOTH drafts" forbids (it keeps the chat draft, which
 *  has lived here all along). Storage is the same home the chat draft uses, for
 *  the same reasons, and it comes free with the reload/navigation survival and
 *  the sign-out purge. */
export interface AskDraft {
	answers: Record<string, string[]>;
	skipped: string[];
}

const EMPTY_ASK_DRAFT: AskDraft = { answers: {}, skipped: [] };

/** The draft with every SECRET question's value removed.
 *
 *  A secret is a credential the agent asked for by name. The draft cell lives in
 *  `localStorage` (plaintext, readable by anything on the origin, surviving a
 *  reload), so it must never hold one: the value is kept in the component's
 *  memory while the card is mounted and is gone with it, as on the native app
 *  (ADR 0005). `skipped` carries no value and is kept. Returns the SAME object
 *  when nothing was stripped, so a caller can tell. */
function withoutSecrets(draft: AskDraft, secretIds: readonly string[]): AskDraft {
	if (!secretIds.some((id) => Object.hasOwn(draft.answers, id))) return draft;
	const answers = { ...draft.answers };
	for (const id of secretIds) delete answers[id];
	return { ...draft, answers };
}

function readAskDraft(askId: string, secretIds: readonly string[] = []): AskDraft {
	const raw = localStorage.getItem(ASK_DRAFT_PREFIX + askId);
	if (!raw) return EMPTY_ASK_DRAFT;
	try {
		const parsed = JSON.parse(raw) as Partial<AskDraft>;
		const read: AskDraft = {
			answers: parsed.answers && typeof parsed.answers === "object" ? parsed.answers : {},
			skipped: Array.isArray(parsed.skipped) ? parsed.skipped.map(String) : [],
		};
		/* A CELL WRITTEN BY AN OLDER BUILD MAY STILL HOLD A SECRET (this hook used to
		   persist every answer). Strip it and REWRITE the cell, so reading it once is
		   enough to take the credential off disk rather than leaving it there until
		   the ask settles. */
		const clean = withoutSecrets(read, secretIds);
		if (clean !== read) persistAskDraft(askId, clean, secretIds);
		return clean;
	} catch {
		/* Unreadable is the same as absent: a half-written value must not take
		   the card down, and the user's next gesture overwrites it. */
		return EMPTY_ASK_DRAFT;
	}
}

/** Drop one ask's draft, called when the ask SETTLES.

    A settled ask's draft is spent: leaving it would re-fill a card the user
    already answered (and the sheet re-reads the aggregate, so a settled card can
    come back in the list). Ids are unique per ask, so this is hygiene rather
    than collision defence. */
export function clearAskDraft(askId: string): void {
	localStorage.removeItem(ASK_DRAFT_PREFIX + askId);
}

/** A value, or an updater over the current one — React's own two spellings. */
export type AskDraftSetter = (next: AskDraft | ((current: AskDraft) => AskDraft)) => void;

function persistAskDraft(askId: string, next: AskDraft, secretIds: readonly string[] = []): void {
	const kept = withoutSecrets(next, secretIds);
	if (Object.keys(kept.answers).length === 0 && kept.skipped.length === 0) {
		clearAskDraft(askId);
	} else {
		localStorage.setItem(ASK_DRAFT_PREFIX + askId, JSON.stringify(kept));
	}
}

/**
 * Answer-draft hook, keyed by ask id: initialises from storage, writes through
 * on change. The ask twin of `useDraft`, deliberately the same shape so the two
 * buffers cannot drift in how they survive a collapse.
 *
 * THE SETTER IS FUNCTIONAL, and that is not decoration. The card holds one draft
 * map for ALL of an ask's questions, so answering question 2 has to build on
 * question 1's pick — and two taps in the same tick (a fast thumb, or the
 * capture rig's own scripted pair) both closed over the SAME pre-tick `draft`,
 * so the second overwrote the first and the form stayed incomplete with the send
 * control disabled. The rig found it: `scripts/mobile_asks_capture.py` clicks
 * both of the head ask's options in one evaluate, and its log said "send
 * disabled — the form is incomplete" while the frame showed one option pressed.
 */
export function useAskDraft(
	askId: string,
	secretIds: readonly string[] = [],
): [AskDraft, AskDraftSetter] {
	/* THE SECRET QUESTIONS' IDS ARE KEPT OUT OF STORAGE, never out of state: the
	   card still holds what the reader typed while it is mounted (see
	   `withoutSecrets`). Held in a ref so the setter below reads the latest list
	   without becoming a new function (and re-running the read) per render. */
	const secrets = useRef(secretIds);
	secrets.current = secretIds;
	const [draft, setDraftState] = useState<AskDraft>(() => readAskDraft(askId, secretIds));
	useEffect(() => {
		setDraftState(readAskDraft(askId, secrets.current));
	}, [askId]);
	const setDraft: AskDraftSetter = (next) =>
		setDraftState((current) => {
			const value = typeof next === "function" ? next(current) : next;
			/* Written from inside the updater so the stored copy cannot lag the
			   rendered one. Idempotent, so a double-invoked updater is harmless. */
			persistAskDraft(askId, value, secrets.current);
			return value;
		});
	return [draft, setDraft];
}

export function getDraft(sessionId: string): string {
	return localStorage.getItem(DRAFT_PREFIX + sessionId) ?? "";
}

export function setDraft(sessionId: string, text: string): void {
	if (text) {
		localStorage.setItem(DRAFT_PREFIX + sessionId, text);
	} else {
		localStorage.removeItem(DRAFT_PREFIX + sessionId);
	}
}

/**
 * Draft hook: initialises from localStorage, writes through on change.
 * Drafts survive navigation away and back, which is the phone case — the
 * user answers a message mid-compose and returns.
 */
export function useDraft(sessionId: string): [string, (t: string) => void] {
	const [text, setText] = useState(() => getDraft(sessionId));
	useEffect(() => {
		setText(getDraft(sessionId));
	}, [sessionId]);
	return [
		text,
		(t: string) => {
			setText(t);
			setDraft(sessionId, t);
		},
	];
}
