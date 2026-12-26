import { sendCommand } from "./api";
import { retryableDelivery } from "./handoff";
import { heldContinuation, holdContinuation, releaseContinuation } from "./continuation-memory";
import type { DeliveryMode, InputMode, PromptImage, SkillExpansionReceipt } from "./types";

/*
 * ============================================================================
 * Pending-retry envelope lifecycle — the one authoritative contract
 * ============================================================================
 *
 * The persisted immutable retry envelope (`lo-mobile-command:<sessionId>`) is
 * the exact bytes of an instruction whose delivery outcome is UNKNOWN. Its UUID
 * is the identity of that body: a retry replays these bytes under the SAME UUID
 * so an already-admitted instruction is de-duplicated by the daemon instead of
 * being sent twice. Every keep/clear decision in this module and its callers
 * (composer.tsx, api.ts, private-storage.ts, main.tsx) resolves to this table.
 * A second, ad-hoc rule beside it is a defect.
 *
 * KEEP the envelope across — anything that leaves the outcome genuinely
 * ambiguous, because the original UUID may already be admitted on the host:
 *   - transient transport failure: fetch/network error, timeout, AND HTTP
 *     502/504/408. These statuses are ACKNOWLEDGEMENT loss, not rejection: the
 *     daemon writes and drains the owner frame before awaiting its ack
 *     (daemon.py `request`), so a 504 ack-timeout / 502 transport error can
 *     occur after the command was durably admitted.
 *   - temporary overload (429 or a retryable 503), so backoff and any manual
 *     recovery still address the same UUID, including after a lost ack.
 *   - page reload and SSE reconnect (persistence + TTL revalidation on read).
 *   - a `waking: true` acknowledgement of a cold prompt (capability
 *     `prompt_wake`, which this module opts into with `accept_waking: true`).
 *     That 2xx means "a runtime is booting", NOT "admitted": until the runtime
 *     admits it, the prompt lives only in the relay's memory, so a relay
 *     restart or a failed boot would lose it if this were the only other copy
 *     that was dropped. The envelope is kept until the session's stream
 *     carries a row under its `command_id` (clear — that IS the definitive
 *     acknowledgement) or the stream reports the session `ended` without it
 *     (the composer turns it back into the failed-send retry). See
 *     `settleWakingContinuation`.
 *   - switching to another of MY OWN conversations and back. The envelope is
 *     scoped per session/route, so navigating away must NOT delete it —
 *     returning restores the recovery affordance. (This is U1: the prior build
 *     purged every other route's envelope on composer mount, silently losing
 *     the affordance on the most ordinary navigation there is.)
 *
 * CLEAR the envelope only on — a definitive end of THIS UUID's ambiguity, or an
 * end of the privacy scope it lives in:
 *   - definitive acknowledgement of the UUID (the send resolved).
 *   - definitive first-attempt rejection when the caller still owns its draft.
 *     A rejoining composer instead keeps that draft for manual recovery. A
 *     later refusal cannot settle a previous attempt with a lost ack.
 *   - TTL expiry (24h) — read-time revalidation drops an aged envelope.
 *   - explicit user discard.
 *   - logout / identity change / a 401 that ends the authenticated session's
 *     privacy scope: clear ALL scoped storage (drafts + every envelope), so a
 *     later user on the device never inherits private content. This is distinct
 *     from "navigating between my own sessions", which keeps per-session state.
 *
 * WHERE IT IS KEPT. localStorage, so a reload keeps it. localStorage is a shared,
 * small budget (iOS Safari: ~5 M characters for the whole origin), and an envelope
 * carrying screenshots is ~3 M, so a second one can be refused with
 * `QuotaExceededError`. A refused write is NEVER a reason to refuse the send: the
 * envelope is held in memory instead (`continuation-memory.ts`), the request goes
 * out under its UUID, and an in-page retry replays it. Survival across a reload is
 * lost in that case, and so is the de-duplication it bought: an AMBIGUOUS failure
 * followed by a reload (iOS evicts tabs mid-upload) mints a fresh UUID on the next
 * send, so the first body may be admitted twice. That is the price of not
 * refusing the send, and it applies only while the browser refuses the write.
 *
 * The keep/clear split for a caught HTTP error is centralised in
 * `retryableDelivery` so transport, correlation, and tests share one
 * definition instead of re-deriving it.
 */

export type ContinuationOp = "prompt" | "steer";

export interface ContinuationEnvelope {
	command_id: string;
	op: ContinuationOp;
	text: string;
	images?: PromptImage[];
	/** The reserved annotation (input-mode-v1). Part of the envelope's identity:
	    a retry replays these bytes, so the annotation must not be re-derived from
	    whatever the composer holds at retry time. Absent = the legacy reading. */
	input_mode?: InputMode;
	input_path?: string;
	/** The busy-send delivery mode (busy-delivery-v1). Part of the envelope's
	    identity like `input_mode`: a retry of a queued send must replay as
	    queued, never as an urgent steer the composer now holds. Absent or
	    `steer` is the legacy urgent reading. */
	delivery?: DeliveryMode;
	/** Ask the server to expand `$skill` references in `text` before delivery
	    (SKILL invocation). Present only when the body that was accepted carried
	    `$` and the session's capability said the backend understands it. Like
	    every other field here, it is part of the envelope's identity: a retry
	    replays the same request, so a retry after the skill catalogue changed
	    still asks the server to expand (the expansion itself is re-derived on
	    the server at delivery time, which is the intended behaviour). */
	expand_skills?: boolean;
}

export interface ContinuationReceipt {
	ok: boolean;
	detail: string;
	envelope: ContinuationEnvelope;
	/** The additive `skills` block the relay returns when it honoured the
	    envelope's `expand_skills`: what attached and what was skipped. Absent
	    on every other reply (and on an older relay), so a caller cannot mistake
	    "nothing expanded" for "the relay does not expand". */
	skills?: SkillExpansionReceipt;
	/** Carried through from `CommandReceipt.delivered_as` (api.ts). */
	delivered_as?: "prompt" | "steer";
	/** The relay accepted a cold prompt and a runtime is booting, but the
	    prompt is NOT admitted yet: the envelope is still retained (see the
	    lifecycle contract) and the caller must not treat this as delivery. */
	waking?: boolean;
}

interface StoredContinuation {
	version: 1;
	saved_at: number;
	envelope: ContinuationEnvelope;
}

const COMMAND_PREFIX = "lo-mobile-command:";
const COMMAND_TTL_MS = 24 * 60 * 60 * 1000;
const MAX_STORED_COMMAND_CHARS = 4 * 1024 * 1024;
const MAX_COMMAND_TEXT_CHARS = 100_000;
const MAX_COMMAND_IMAGES = 8;
/* Mirrors the server's ``INPUT_PATH_MAX_CHARS`` (mobile/types.py): the bound is
   enforced where the value lands (the daemon), and this copy exists so a
   corrupt stored envelope is retired here rather than 422ing on every retry. */
const MAX_COMMAND_INPUT_PATH_CHARS = 96;
/* Envelopes are scoped per session so navigating between my own conversations
   never drops one (U1). Storage is instead bounded by COUNT: only a handful of
   distinct conversations can hold an unresolved uncertain instruction at once,
   and a new one beyond the bound evicts the OLDEST by save time — never the
   route the user is on. This replaces the old single-envelope, purge-on-mount
   design that failed silently on ordinary navigation. */
const MAX_PENDING_ENVELOPES = 8;
const UUID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i;

function commandStorageKey(sessionId: string): string {
	return `${COMMAND_PREFIX}${sessionId}`;
}

/** A remount can join an outstanding receipt instead of reporting a failure
 * or starting another retry loop. Never join by session alone: a discarded
 * command can finish after its replacement. */
const active = new Map<string, Promise<ContinuationReceipt>>();
export function activeContinuation(commandId: string) {
	return active.get(commandId);
}

function validEnvelope(value: Partial<ContinuationEnvelope>): value is ContinuationEnvelope {
	return (
		typeof value.command_id === "string" &&
		UUID_RE.test(value.command_id) &&
		(value.op === "prompt" || value.op === "steer") &&
		typeof value.text === "string" &&
		value.text.length <= MAX_COMMAND_TEXT_CHARS &&
		(value.images === undefined ||
			(Array.isArray(value.images) &&
				value.images.length <= MAX_COMMAND_IMAGES &&
				value.images.every(
					(image) =>
						typeof image === "object" &&
						image !== null &&
						typeof image.data_b64 === "string" &&
						typeof image.mime_type === "string" &&
						image.mime_type.startsWith("image/"),
				))) &&
		(value.input_mode === undefined ||
			value.input_mode === "typed" ||
			value.input_mode === "dictated" ||
			value.input_mode === "mixed") &&
		(value.input_path === undefined ||
			(typeof value.input_path === "string" &&
				value.input_path.length <= MAX_COMMAND_INPUT_PATH_CHARS)) &&
		/* Absent is the legacy reading (a draft typed before this field existed),
		   so an older stored envelope upgrades in place instead of being retired. */
		(value.expand_skills === undefined || typeof value.expand_skills === "boolean") &&
		/* The busy-send delivery mode (busy-delivery-v1): absent is the legacy
		   urgent steer; a present value must be the wire vocabulary, never
		   coerced — a mangled mode retires the envelope rather than riding to
		   a queued steer the sender never wrote. */
		(value.delivery === undefined ||
			value.delivery === "steer" ||
			value.delivery === "queue" ||
			value.delivery === "both")
	);
}

/** Every stored envelope key with its save time, oldest first. Corrupt or
 * legacy-shaped entries sort as oldest (time 0) so they are the first evicted. */
function storedEnvelopeAges(): { key: string; savedAt: number }[] {
	const rows: { key: string; savedAt: number }[] = [];
	for (let index = 0; index < localStorage.length; index++) {
		const key = localStorage.key(index);
		if (!key?.startsWith(COMMAND_PREFIX)) continue;
		let savedAt = 0;
		try {
			const value = JSON.parse(localStorage.getItem(key) ?? "") as Partial<StoredContinuation>;
			if (typeof value.saved_at === "number") savedAt = value.saved_at;
		} catch {
			/* Unparseable state sorts oldest; it is evicted first. */
		}
		rows.push({ key, savedAt });
	}
	return rows.sort((a, b) => a.savedAt - b.savedAt);
}

/** Hold total pending envelopes at the count bound by evicting the OLDEST,
 * never the route being written. ``keepKey`` is always retained even if it is
 * the oldest, so writing the active route can never evict itself. */
function enforceEnvelopeBound(keepKey: string): void {
	const rows = storedEnvelopeAges().filter((row) => row.key !== keepKey);
	while (rows.length + 1 > MAX_PENDING_ENVELOPES) {
		const victim = rows.shift();
		if (!victim) break;
		localStorage.removeItem(victim.key);
	}
}

function saveEnvelope(key: string, envelope: ContinuationEnvelope, savedAt: number): void {
	const record: StoredContinuation = { version: 1, saved_at: savedAt, envelope };
	const raw = JSON.stringify(record);
	/* Bound BEFORE the write so a fresh envelope for a new route evicts an older
	   route's, never the one we are about to persist (U1: per-session scope). */
	enforceEnvelopeBound(key);
	if (raw.length <= MAX_STORED_COMMAND_CHARS) {
		try {
			localStorage.setItem(key, raw);
			releaseContinuation(key);
			return;
		} catch {
			/* Quota: another conversation's envelope (or any other key) already holds
			   the origin's budget. Fall through to the memory copy rather than
			   aborting a send that has not been attempted yet. */
		}
	}
	/* Too big for localStorage, or refused by it: the send still goes out. The
	   envelope is retained for an in-page retry, not for a reload. */
	holdContinuation(key, record, MAX_PENDING_ENVELOPES);
}

export function getPendingContinuation(sessionId: string): ContinuationEnvelope | null {
	return storedEnvelope(commandStorageKey(sessionId));
}

export function hasPendingContinuation(sessionId: string): boolean {
	return getPendingContinuation(sessionId) !== null;
}

/** Settle the envelope a `waking` answer left retained, against what the
 * session's stream now shows. This settles only the envelope `wakingCommandId`
 * names — the one a wake is being watched for. Any other retained envelope (an
 * ambiguous 504, a reload) is settled by the composer's retirement effect on
 * the same evidence, the projection's row under the envelope's id; this
 * function is the waking path's share of that one rule, not a second rule.
 *
 * `"delivered"`: the projection carries a row under the envelope's id — the
 * session wrote the message, the definitive acknowledgement of this UUID — so
 * the envelope is cleared.
 * `"failed"`: the caller's `failed` — the stream reported THIS wake failed
 * (the relay's `wake_failed` marker, or `ended` after a live owner's frame;
 * the composer decides, see its settle effect) — without the row, so the
 * envelope stays and the caller offers it as the failed send's retry.
 * `"pending"`: neither yet (or not a waking envelope). `null`: nothing
 * retained. Pure apart from the clear, so the composer's effect and the tests
 * share one rule. */
export function settleWakingContinuation(
	sessionId: string,
	carried: (commandId: string) => boolean,
	failed: boolean,
	wakingCommandId: string | null,
): "delivered" | "failed" | "pending" | null {
	const pending = getPendingContinuation(sessionId);
	if (pending === null) return null;
	if (wakingCommandId !== pending.command_id) return "pending";
	if (carried(pending.command_id)) {
		clearPendingContinuation(sessionId);
		return "delivered";
	}
	return failed ? "failed" : "pending";
}

// Only a command id, never private payload. A rejoining composer can tell
// a known refusal from an uncertain delivery without trusting stale UI state.
const rejected = new Map<string, string>();
export function wasRefused(sessionId: string, commandId: string): boolean {
	return rejected.get(sessionId) === commandId;
}

export function clearPendingContinuation(sessionId: string): void {
	rejected.delete(sessionId);
	const key = commandStorageKey(sessionId);
	localStorage.removeItem(key);
	releaseContinuation(key);
}

function storedEnvelope(key: string): ContinuationEnvelope | null {
	const raw = localStorage.getItem(key);
	if (!raw) return heldEnvelope(key);
	if (raw.length > MAX_STORED_COMMAND_CHARS) {
		/* Over the bound: never trustworthy as a persisted copy. A memory copy of
		   the same key (held because it was too large to persist) still counts. */
		localStorage.removeItem(key);
		return heldEnvelope(key);
	}
	try {
		const value = JSON.parse(raw) as Partial<StoredContinuation> & Partial<ContinuationEnvelope>;
		if (value.version === 1) {
			if (
				typeof value.saved_at === "number" &&
				value.saved_at <= Date.now() &&
				Date.now() - value.saved_at <= COMMAND_TTL_MS &&
				value.envelope &&
				validEnvelope(value.envelope)
			) {
				return value.envelope;
			}
			localStorage.removeItem(key);
			return null;
		}
		if (validEnvelope(value)) {
			/* Upgrade the short-lived raw envelope shipped by the previous build
			   without granting it unbounded storage lifetime. When the write is
			   refused the envelope is held in memory instead, and the raw copy is
			   removed: left in place, every read would upgrade it again with a
			   fresh `saved_at` and the 24 h TTL would never expire. */
			saveEnvelope(key, value, Date.now());
			if (localStorage.getItem(key) === raw) localStorage.removeItem(key);
			return value;
		}
	} catch {
		/* Corrupt or quota-truncated state has no trustworthy UUID/body pairing. */
	}
	localStorage.removeItem(key);
	return null;
}

/** The in-memory copy of an envelope localStorage could not hold, under the same
 * TTL and shape rules as a persisted one. */
function heldEnvelope(key: string): ContinuationEnvelope | null {
	const record = heldContinuation(key);
	if (!record) return null;
	const envelope = record.envelope as Partial<ContinuationEnvelope> | undefined;
	if (
		record.saved_at <= Date.now() &&
		Date.now() - record.saved_at <= COMMAND_TTL_MS &&
		envelope &&
		validEnvelope(envelope)
	) {
		return envelope;
	}
	releaseContinuation(key);
	return null;
}

/** The provenance a FRESH send annotates; a retry replays the stored envelope. */
export interface SendAnnotation {
	input_mode: InputMode;
	input_path?: string;
	/** The busy-send delivery mode this fresh send carries. Only `queue`/`both`
	    ever appear here (and only when the relay advertised the feature);
	    `steer` is omitted so the fresh envelope stays byte-identical to a
	    legacy one. Part of the envelope's identity: a retry replays the pinned
	    mode, never the composer's current preference. */
	delivery?: DeliveryMode;
}

/** Retain the exact producer envelope until acknowledgement. The UUID is the
 * identity of this body, not a mutable composer slot: after uncertain delivery,
 * retries replay these bytes while later edits stay a fresh draft.
 *
 * `expand_skills` is a FRESH-SEND ONLY flag: only used when minting a new
 * envelope, because a stored envelope already carries the flag the accepted
 * body asked for. It is a separate argument rather than part of `annotation`
 * because it is not provenance — it is a request to the server for this body,
 * and on a retry the envelope's own value wins.
 *
 * ``onEnvelope`` is called with the resolved envelope BEFORE the round trip,
 * which is the one moment a caller can paint a row for a command whose
 * acknowledgement has not arrived yet (see `pending-echo.ts`). It is handed the
 * envelope rather than minting one itself because the id is this module's to
 * choose: a caller generating its own would be the second identity rule the
 * contract above exists to prevent, and a retry must reuse the stored id rather
 * than a fresh one. It fires on the retry path too, with the stored envelope, so
 * a replayed send paints its row the same way a first attempt does.
 *
 * ``annotation`` (mobile STT, input-mode-v1) is consulted ONLY for a fresh
 * send: a stored envelope carries its own annotation and a retry replays IT,
 * never the provenance of a draft typed since — the same rule text/images
 * already follow. */
export async function submitContinuation(
	sessionId: string,
	op: ContinuationOp,
	text: string,
	images?: PromptImage[],
	annotation?: SendAnnotation,
	onEnvelope?: (envelope: ContinuationEnvelope) => void,
	expandSkills = false,
	retainRefusal?: () => boolean,
): Promise<ContinuationReceipt> {
	const key = commandStorageKey(sessionId);
	const stored = storedEnvelope(key);
	const envelope = stored ?? {
		op,
		command_id: crypto.randomUUID(),
		text,
		images: images?.map((image) => ({ ...image })),
		...(annotation ?? {}),
		...(expandSkills ? { expand_skills: true } : {}),
	};
	if (!validEnvelope(envelope)) {
		clearPendingContinuation(sessionId);
		throw new Error("This instruction cannot be retained safely for retry.");
	}
	if (!stored) saveEnvelope(key, envelope, Date.now());
	/* Before the round trip, never after: the caller's row has to be on screen for
	   the whole window this receipt is awaited in, which is the window the user
	   spends wondering whether their message went. */
	onEnvelope?.(envelope);
	const prior = active.get(envelope.command_id);
	if (prior) return prior;
	rejected.delete(sessionId);
	const pending = deliver(sessionId, envelope, stored !== null, retainRefusal);
	active.set(envelope.command_id, pending);
	try {
		return await pending;
	} finally {
		active.delete(envelope.command_id);
	}
}

async function deliver(
	sessionId: string, envelope: ContinuationEnvelope, replay: boolean, retainRefusal?: () => boolean,
): Promise<ContinuationReceipt> {
	const stillPending = () => getPendingContinuation(sessionId)?.command_id === envelope.command_id;
	try {
		/* `accept_waking` is a TRANSPORT flag, not part of the envelope's identity:
		   the relay pops it before the frame is validated or forwarded, so the
		   retained bytes stay what they were. Only a cold prompt can be answered
		   `waking`, so a steer stays byte-identical to the legacy frame. This SPA
		   is served by the relay it talks to, so the relay always understands the
		   flag; no capability gate is needed (an older relay would never serve
		   this bundle). */
		const reply = await sendCommand(
			sessionId,
			envelope.op === "prompt" ? { ...envelope, accept_waking: true } : envelope,
			() => {
				// A later disconnected/invalid response only refuses THAT attempt.
				// It cannot disprove a previous admission under this same UUID.
				replay = true;
				return stillPending();
			},
		);
		if (reply.waking === true) {
			/* Not an acknowledgement of THIS UUID yet: keep the envelope until the
			   stream settles it (`settleWakingContinuation`). */
			return { ...reply, envelope, waking: true };
		}
		if (stillPending()) clearPendingContinuation(sessionId);
		return { ...reply, envelope };
	} catch (error) {
		/* Keep the UUID/body pair retryable whenever the outcome is ambiguous —
		   every transport failure, plus the acknowledgement-loss statuses
		   (408/502/504) that can follow a durable admission. Retire it only for a
		   status that proves the daemon definitively refused an un-run command;
		   an unmounted composer may additionally need the envelope as its
		   only remaining copy of a refused photo. Recovery is explicit. */
		if (
			typeof error === "object" &&
			error !== null &&
			"status" in error &&
			typeof error.status === "number" &&
			!retryableDelivery(error) && !replay && stillPending()
		) {
			if (retainRefusal?.()) {
				rejected.set(sessionId, envelope.command_id);
				if (rejected.size > MAX_PENDING_ENVELOPES) rejected.delete(rejected.keys().next().value!);
			} else clearPendingContinuation(sessionId);
		}
		throw error;
	}
}
