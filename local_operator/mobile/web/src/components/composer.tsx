/**
 * Composer — the bottom-docked input cluster: textarea, send/steer, stop,
 * queued count, plus the three sheets it can raise (slash commands, model,
 * effort rungs) and the post-abort "resume" row.
 *
 * Ergonomics: the textarea renders at 16px so iOS does not zoom on focus;
 * it auto-grows to six lines then scrolls. While the session is streaming
 * the send button switches to the `steer` op (same action, different
 * command) and a stop button appears beside it.
 */
import { contentDir } from "../lib/content-direction";
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import type { KeyboardEvent as ReactKeyboardEvent } from "react";
import { useFootFit } from "../lib/use-foot-fit";
import { useSessionPrewarm } from "../lib/session-prewarm";
import {
	busyDeliverySupported,
	deliveryForSend,
	getDeliveryMode,
	nextDeliveryMode,
	setDeliveryMode,
	type DeliveryMode,
} from "../lib/delivery";
import {
	appendTranscriptionSessionChunk,
	cancelTranscriptionSession,
	completeTranscriptionSession,
	createTranscriptionSession,
	getCommands,
	getHistory,
	getSkills,
	HttpError,
	sendCommand,
	type TranscribeAudioResult,
	transcribeAudio,
} from "../api";
import {
	QUEUED_DETAIL,
	deferredSettingsFields,
	dismissSettingsRefusal,
	reconcileSettingsResults,
	settleSettingsPick,
	trackSettingsPick,
	useSessionSettings,
} from "../lib/settings-defer";
import { capturePrivateScope } from "../private-storage";
import {
	activeContinuation,
	clearPendingContinuation,
	getPendingContinuation,
	settleWakingContinuation,
	submitContinuation,
	wasRefused,
} from "../continuation-command";
import {
	annotationForSend,
	applyEdit,
	computeEdit,
	emptyProvenance,
	extractCompleteSessionFlushText,
	formatDuration,
	joinDraft,
	MAX_RECORDING_MS,
	MAX_SESSION_RECORDING_MS,
	noteDictation,
	pickRecorderMime,
	resolveChunkRotationMs,
	shouldFallbackFromSessionError,
	summarizeLongTranscript,
	type DictationProvenance,
} from "../lib/dictation";
import {
	markPendingEchoAccepted,
	markPendingEchoWaking,
	failedWakeFor,
	forgetFailedWake,
	pendingEchoAttachment,
	pendingEchoFor,
	projectionCarriesCommand,
	recordFailedWake,
	registerPendingEcho,
	transcriptTailId,
	withdrawPendingEcho,
	type PendingEchoAttachment,
} from "../pending-echo";
import { Sheet } from "./ui/sheet";
import { useComposerReplies } from "./inline-replies";
import { UsageSheet } from "./usage-sheet";
import { SessionStatus, meterFacts } from "./session-status";
import { WorkingDirectoryChip } from "./directory-sheet";
import { SkillTray } from "./skill-tray";
import { cn } from "../lib/cn";
import { isolate, textDirection } from "../lib/bidi";
import { aboveComposerOccupied } from "../lib/asks";
import {
	isLeadingSkillToken,
	skillMatches,
	skillSpanReplacement,
	skillToken,
} from "../lib/skill-token";
import { getDraft, messageRuntime, setDraft, useCapabilities, useDraft } from "../store";
import {
	browserCanRecord,
	micSlot,
	dictatedDraftIntact,
	pressIsReflex,
	primaryRole,
	sendRecordingNext,
	trackArrival,
	type Arrival,
	type PrimaryRole,
	type SendRecordingPhase,
} from "../lib/composer-slots";
import { stopTurn, useTurnStopping } from "../lib/turn-stop";
import { firstHistoryCursor, projectionHeadPinned } from "../lib/history-cursor";
import type { PromptImage, SessionProjection, SkillEntry, SlashCommand } from "../types";

/** One attached image, kept as the wire form plus a local object URL for the
    thumbnail strip. */
interface AttachedImage extends PromptImage {
	/** Object URL for the thumbnail preview; revoked on remove/send. */
	preview: string;
}

/* Read a pasted/dropped image File into the wire form. Oversize images are
   downscaled first: a 12 MP phone photo is several MB of base64 that the
   provider would reject anyway, and the rebound the session would do on the
   way in costs the same pixels. 1568px matches the session's own bound. */
const MAX_IMAGE_EDGE = 1568;
async function fileToImage(file: File): Promise<AttachedImage | null> {
	if (!file.type.startsWith("image/")) return null;
	const preview = URL.createObjectURL(file);
	try {
		const bmp = await createImageBitmap(file);
		let { width, height } = bmp;
		const scale = Math.min(1, MAX_IMAGE_EDGE / Math.max(width, height));
		width = Math.round(width * scale);
		height = Math.round(height * scale);
		const canvas = document.createElement("canvas");
		canvas.width = width;
		canvas.height = height;
		const ctx = canvas.getContext("2d");
		if (!ctx) return null;
		ctx.drawImage(bmp, 0, 0, width, height);
		const blob: Blob | null = await new Promise((res) =>
			canvas.toBlob(res, file.type === "image/png" ? "image/png" : "image/jpeg", 0.9),
		);
		if (!blob) return null;
		const buf = await blob.arrayBuffer();
		let bin = "";
		const bytes = new Uint8Array(buf);
		for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
		return {
			data_b64: btoa(bin),
			mime_type: blob.type,
			preview,
		};
	} catch {
		URL.revokeObjectURL(preview);
		return null;
	}
}


/** Whether two paths name the same directory, allowing for a trailing slash.

    ONE spelling difference is worth absorbing here and no more: the daemon
    resolves its own input, so a trailing slash is the difference between what
    a reader types and what the projection publishes. Everything else (``~``,
    relative paths) is resolved above the client, which is why the bridge also
    yields on a changed projection rather than relying on this alone. */
function sameDirectory(a: string, b: string): boolean {
	const norm = (p: string) => (p.length > 1 ? p.replace(/\/+$/, "") : p);
	return norm(a) === norm(b);
}

/** Detect "/cmd args" at the very start of the draft — the slash trigger. */
function slashQuery(text: string): string | null {
	if (!text.startsWith("/")) return null;
	if (text.includes("\n")) return null;
	const space = text.indexOf(" ");
	return (space === -1 ? text.slice(1) : text.slice(1, space)).toLowerCase();
}

/** True while the draft is still just the command TOKEN — no arguments yet.

    U5 (mobile UX batch 1): the sheet opens on the token and yields the composer
    the moment a space arrives — `/delete x` is the user composing arguments,
    not a sheet query, and re-opening the sheet over that keystroke stole focus
    (and the keyboard) mid-typing.

    U13 (batch 2): "the moment a space arrives" covers both arrival paths. On a
    phone the space usually arrives in the SHEET'S FILTER (focus lives there
    after typing `/`), which used to strand the arguments in a filter matching
    nothing; the filter's onChange now hands the composed line back to the
    composer (see `onSlashSpace`), so both paths converge on the same draft and
    this predicate stays the single rule. */
function slashTokenOnly(text: string): boolean {
	return slashQuery(text) !== null && !text.includes(" ");
}

/** Whether the draft is a SLASH DRAFT — the ONE predicate send() and the skill
    picker share.

    The send path has always classified its input this way: a leading `/`, on a
    single line, with no attachment is a command; anything else is a message. The
    `$` picker must ask the same question because the two surfaces compete for
    one composer, and a second copy of this rule is how `/team x $skill` would
    open a skill list inside a command's argument. `/team x $skill` is out of
    scope (SKM-D5), so a slash draft simply closes the tray: the slash surface
    owns that draft.

    The attachment clause is load-bearing rather than incidental: a "/…" caption
    with an image is a prompt, not a command, and the send path already treats it
    that way. */
export function isSlashDraft(text: string, imageCount: number): boolean {
	const trimmed = text.trim();
	return trimmed.startsWith("/") && !trimmed.includes("\n") && imageCount === 0;
}

/** The voice state machine's resting points (error surfaces as `idle` + copy). */
type DictationState = "idle" | "recording" | "paused" | "transcribing";

interface QueuedSessionChunk {
	index: number;
	blob: Blob;
	idempotencyKey: string;
}

/** Mutable bookkeeping for one chunked long-dictation take. Lives in a ref so
    async segment stops and background chunk uploads share one authoritative
    lifecycle without stale React closure captures. */
interface SessionTake {
	epoch: number;
	takeId: string;
	mimeType: string;
	chunkRotationMs: number;
	startedAtMs: number;
	sessionId: string | null;
	createPromise: Promise<string | null>;
	createError: unknown;
	fallbackToSingleShot: boolean;
	nextChunkIndex: number;
	/** Chunk indices already processed & appended for the current remote session. */
	appendedChunkIndices: Set<number>;
	/** Accumulated transcript emitted during this remote session (guards against /complete duplication). */
	emittedTakeText: string;
	uploadQueue: QueuedSessionChunk[];
	/** Raw segment blobs kept ONLY until `sessionId` resolves, so a 501/404
	    fallback degrades seamlessly to single-shot `/api/transcribe` with zero
	    lost audio without retaining hour-long recordings in RAM. */
	fallbackBlobs: Blob[];
	pendingStops: number;
	pendingStopWaiters: Array<() => void>;
	draining: boolean;
	drainPromise: Promise<void> | null;
	/** True once a chunk exhausts retries so later segments never advance chunk_index into a 409. */
	uploadHalted: boolean;
	completing: boolean;
	cancelled: boolean;
	hadVoicedText: boolean;
	hadChunkFailure: boolean;
	controller: AbortController;
	/** Updated whenever our own progressive chunk append grows the draft after
	    a "Send recording" press, so our own appends never masquerade as a user edit. */
	sendRecordingExpectedDraft: string | null;
}

const SESSION_CHUNK_RETRY_DELAYS_MS = [500, 1500] as const;
const FATAL_SESSION_CHUNK_STATUSES = new Set([402, 403, 404, 409, 410]);

function randomTakeId(): string {
	if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
		return crypto.randomUUID();
	}
	return `take-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
}

function isTransientChunkError(err: unknown): boolean {
	if (err instanceof TypeError) return true;
	if (err instanceof HttpError) {
		return err.status === 429 || (err.status >= 500 && err.status <= 599);
	}
	return false;
}

function abortableDelay(ms: number, signal: AbortSignal): Promise<void> {
	if (signal.aborted) return Promise.resolve();
	return new Promise((resolve) => {
		const timer = setTimeout(() => {
			signal.removeEventListener("abort", onAbort);
			resolve();
		}, ms);
		const onAbort = () => {
			clearTimeout(timer);
			resolve();
		};
		signal.addEventListener("abort", onAbort, { once: true });
	});
}

/**
 * The relay's own request-body cap, BELOW the daemon's audio cap.
 *
 * The tunnel gateway answers 413 to any body over 10 MiB
 * (`local_operator/tunnels/gateway.py`), while the daemon accepts 20 MiB of
 * audio — so a take in between can never reach the daemon at all, and an offer
 * to "try again" with it would be a lie the user pays for twice.
 */
const TUNNEL_MAX_BODY_BYTES = 10 * 1024 * 1024;
/** The failure row's own sentence for a transient refusal (shown WITH Retry). */
const DICTATION_FAILED = "Transcription failed";
/** Said instead of a retry when the take can never fit through the tunnel. */
const DICTATION_TOO_LONG = "That recording is too long to send. Discard it and record a shorter one.";

/** The focus ring both failure-row actions paint for a KEYBOARD (D6). The shape
    matches the app's document-level 2px accent outline, spelled out here so the
    two actions never depend on a default focus paint to be visible. */
const DICTATION_ACTION_FOCUS =
	"focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent";

/** One failed take as the status row presents it: the sentence, and whether a
    retry can honestly help. */
type DictationFailure = { message: string; retry: boolean };

/** Classify one failed transcription attempt for the failure row.

    402/422/503 carry the DAEMON's own actionable sentence (top up, wrong
    format, no path) and are shown verbatim: a retry would answer them word for
    word, so they get Discard alone. 413, and any retained take over the
    tunnel's own cap, can never be sent, so they say that instead of pretending
    a retry could work. Every OTHER 5xx is transient — the same rule the desktop
    applies (500-599) — so a tunnel's 504 gets a Retry too, and the row says
    "Transcription failed" rather than repeating the server's diagnostics (those
    belong in a log, not on a phone). An unknown status outside 5xx (a 418, a
    stray 409) keeps Discard alone and says the same short sentence: "Try
    again" would offer a retry the row does not draw. */
function dictationFailureFor(error: unknown, blob: Blob): DictationFailure {
	if ((error instanceof HttpError && error.status === 413) || blob.size > TUNNEL_MAX_BODY_BYTES) {
		return { message: DICTATION_TOO_LONG, retry: false };
	}
	if (error instanceof HttpError) {
		if ([401, 402, 403, 410, 422, 503].includes(error.status)) return { message: error.message, retry: false };
		if (error.status >= 500 && error.status <= 599) return { message: DICTATION_FAILED, retry: true };
		return { message: DICTATION_FAILED, retry: false };
	}
	/* fetch rejects with a TypeError when it never reached the daemon (offline,
	   DNS, a dropped connection): the one class where the same bytes are worth
	   sending again. */
	if (error instanceof TypeError) return { message: DICTATION_FAILED, retry: true };
	return { message: DICTATION_FAILED, retry: false };
}

/**
 * What a tap on a command row does: run it now, or wait for the text it takes.
 *
 * The catalogue's `arguments` field means "does a space open a value list", and
 * that is exactly the question here: a command with an argument surface needs
 * the user's text before it can mean anything, so the tap FILLS the composer and
 * stops; a command with none runs on the tap.
 *
 * Named and exported rather than left inline because the answer changed for two
 * commands without this file being touched: the backend moved `/goal` and
 * `/loop` from `none` to `optional` when their flag rows landed, so tapping
 * either now inserts `/goal ` / `/loop ` and waits where it used to run the bare
 * word. That is the same treatment `/rename`, `/theme`, `/stop`, `/mcp` and
 * `/approvals` already get — and for `/loop` it is the safer one, since the bare
 * word used to start iterations — but a shipped surface changing under a remote
 * field is exactly the kind of thing that should be pinned by a test, which is
 * what `composer-slash-tap.test.ts` does.
 */
export function tapFillsOnly(argumentsField: SlashCommand["arguments"]): boolean {
	return argumentsField !== "none";
}

function SlashSheet({
	open,
	onClose,
	onPick,
	onSpace,
	query,
}: {
	open: boolean;
	onClose: () => void;
	/** fill: text to place in the composer; submit: send immediately. */
	onPick: (fill: string, submit: boolean) => void;
	/** A space typed in the FILTER — the composed line belongs to the
	    composer now (U13, batch 2). Receives the filter's full value. */
	onSpace: (value: string) => void;
	/** The token after `/` in the composer — seeds the filter. */
	query: string;
}) {
	const [commands, setCommands] = useState<SlashCommand[]>([]);
	const [filter, setFilter] = useState(query);
	const [loaded, setLoaded] = useState(false);
	/* U8: focus lands on the FILTER, not the ✕. The sheet is opened by typing
	   `/…` on a phone; focusing the ✕ moved the caret out of every text field,
	   which closes the software keyboard, and the characters typed after `/`
	   reached nothing. The filter is already seeded with the token typed so far
	   — continuing to type filters, exactly what the seed implies. */
	const filterRef = useRef<HTMLInputElement>(null);

	useEffect(() => {
		if (!open) return;
		setFilter(query);
		setLoaded(false);
		getCommands()
			.then((r) => {
				// The phone owns this read-only sheet; it never routes a terminal
				// frontend-local command to the authoritative session dispatcher.
				setCommands([...r.commands.filter((item) => item.name !== "usage"), {
					name: "usage", description: messageRuntime.t("relay.shell.usage.command"),
					aliases: [], arguments: "none",
				}]);
				setLoaded(true);
			})
			.catch(() => {
				setCommands([]);
				setLoaded(true);
			});
	}, [open, query]);

	const filtered = useMemo(() => {
		const q = filter.trim().toLowerCase();
		if (!q) return commands;
		return commands.filter(
			(c) =>
				c.name.toLowerCase().includes(q) ||
				c.aliases.some((a) => a.toLowerCase().includes(q)) ||
				c.description.toLowerCase().includes(q),
		);
	}, [commands, filter]);

	return (
		<Sheet open={open} onClose={onClose} title="commands" initialFocusRef={filterRef}>
			<div className="flex flex-col gap-1 p-2">
				<input
					ref={filterRef}
					value={filter}
					onChange={(e) => {
						const next = e.target.value;
						setFilter(next);
						/* U13 (batch 2): a space means the reader is composing
						   ARGUMENTS, which the filter cannot match (measured:
						   `delete x` → "no matching commands", the text surviving
						   only here, discarded on dismissal). Close and hand the
						   line back — the hand-off the sheet's contract already
						   promises for the draft path. */
						if (next.includes(" ")) onSpace(next);
					}}
					placeholder="filter commands"
					spellCheck={false}
					autoCapitalize="off"
					autoCorrect="off"
					className="mb-1 min-h-11 rounded-sm bg-canvas px-3 text-body text-ink outline-none placeholder:text-ink-dim"
				/>
				{filtered.map((c) => (
					<button
						key={c.name}
						type="button"
						onClick={() => {
							/* Fill and wait when the command takes an argument; run it
							   outright when it takes none. See `tapFillsOnly`. */
							if (tapFillsOnly(c.arguments)) {
								onPick(`/${c.name} `, false);
							} else {
								onPick(`/${c.name}`, true);
							}
							onClose();
						}}
						className="flex min-h-11 items-center gap-2 rounded-sm px-2 text-start active:bg-surface"
					>
						<span dir="ltr" className="shrink-0 font-mono text-mono-sm text-ink">
							/{c.name}
							{c.arguments === "required" ? (
								<span className="text-ink-dim"> …</span>
							) : null}
						</span>
						<span dir={contentDir(c.description)} className="min-w-0 flex-1 truncate text-body-sm text-ink-dim">
							{c.description}
						</span>
					</button>
				))}
				{!loaded ? (
					<p className="px-3 py-2 text-body-sm text-ink-dim">
						loading…
					</p>
				) : filtered.length === 0 ? (
					<p className="px-3 py-2 text-body-sm text-ink-dim">
						no matching commands
					</p>
				) : null}
			</div>
		</Sheet>
	);
}

function EffortSheet({
	open,
	onClose,
	onBack,
	pid,
	projection,
}: {
	open: boolean;
	onClose: () => void;
	/** Back to the model list this view was opened FROM (UX review round 1, U2).
	    The effort rungs replace the model rows in the same sheet slot, so without
	    this the only way back to the model list was to close the sheet and press
	    the meta button again. Named for its DESTINATION, the drawer's own
	    convention, using the model sheet's existing title copy. */
	onBack: () => void;
	pid: string;
	projection: SessionProjection;
}) {
	const set = async (effort: string) => {
		const fields = deferredSettingsFields();
		/* Same contract as the model sheet: tracked before sending, closed on
		   the ack, and a later refusal shown by the composer (R1-M2). */
		trackSettingsPick(pid, { requestId: fields.request_id, kind: "effort", label: effort });
		try {
			const receipt = await sendCommand(pid, { op: "set_effort", effort, ...fields });
			if (receipt.detail !== QUEUED_DETAIL) settleSettingsPick(pid, fields.request_id);
		} catch {
			/* The next repaint shows the truth; a failed set leaves it. */
			settleSettingsPick(pid, fields.request_id);
		}
		onClose();
	};
	return (
		<Sheet open={open} onClose={onClose} title="effort">
			<div className="flex flex-col p-2">
				<button
					type="button"
					onClick={onBack}
					aria-label={messageRuntime.t("relay.session.model.sheet_title")}
					className="flex min-h-11 w-11 items-center rounded-sm px-2 text-start text-ink-dim active:bg-surface"
				>
					<span aria-hidden>‹</span>
				</button>
				{projection.effort_ladder.map((rung) => (
					<button
						key={rung}
						type="button"
						onClick={() => set(rung)}
						className="flex min-h-11 items-center gap-2 rounded-sm px-2 text-start active:bg-surface"
					>
						<span
							className={cn(
								"size-2 shrink-0 rounded-full",
								rung === projection.effort
									? "bg-accent"
									: "bg-hairline",
							)}
							aria-hidden
						/>
						<span className="font-mono text-mono text-ink">
							{rung}
						</span>
					</button>
				))}
			</div>
		</Sheet>
	);
}

/** The busy-send delivery-mode picker (busy-delivery-v1). One row per mode,
    the chosen one marked with the same accent dot effort uses. The mode is a
    per-device preference (`lib/delivery.ts`), never a command: choosing it
    writes localStorage and closes; the next busy send carries it. */
function DeliverySheet({
	open,
	onClose,
	value,
	onChoose,
}: {
	open: boolean;
	onClose: () => void;
	value: DeliveryMode;
	onChoose: (mode: DeliveryMode) => void;
}) {
	const modes: Array<{ mode: DeliveryMode; labelKey: "relay.composer.delivery.steer" | "relay.composer.delivery.queue" | "relay.composer.delivery.both"; hintKey: "relay.composer.delivery.steer_hint" | "relay.composer.delivery.queue_hint" | "relay.composer.delivery.both_hint" }> = [
		{ mode: "steer", labelKey: "relay.composer.delivery.steer", hintKey: "relay.composer.delivery.steer_hint" },
		{ mode: "queue", labelKey: "relay.composer.delivery.queue", hintKey: "relay.composer.delivery.queue_hint" },
		{ mode: "both", labelKey: "relay.composer.delivery.both", hintKey: "relay.composer.delivery.both_hint" },
	];
	return (
		<Sheet
			open={open}
			onClose={onClose}
			title={messageRuntime.t("relay.composer.delivery.label")}
		>
			<div className="flex flex-col p-2">
				{modes.map(({ mode, labelKey, hintKey }) => (
					<button
						key={mode}
						type="button"
						onClick={() => {
							onChoose(mode);
							onClose();
						}}
						/* The muted hint names what the mode DOES (D1): a bare
						   word does not say that queue never interrupts tools,
						   and "queue, then steer" does not say when it steers.
						   `min-h-11` is the 44 px touch floor; the hint wraps to
						   two lines at 280 px without pushing the row taller
						   (sheet padding absorbs it). */
						className="flex min-h-11 items-center gap-2 rounded-sm px-2 py-1 text-start active:bg-surface"
					>
						<span
							className={cn(
								"size-2 shrink-0 rounded-full",
								mode === value ? "bg-accent" : "bg-hairline",
							)}
							aria-hidden
						/>
						<span className="min-w-0 flex-1">
							<span className="block text-body text-ink">
								{messageRuntime.t(labelKey)}
							</span>
							<span className="block text-body-sm text-ink-dim">
								{messageRuntime.t(hintKey)}
							</span>
						</span>
					</button>
				))}
			</div>
		</Sheet>
	);
}

const MAX_TEXTAREA_PX = 6 * 22; /* six lines at body line-height */
const MAX_LONG_TEXTAREA_PX = 14 * 16; /* expanded long-draft ceiling, bounded by --lo-vvh */
/* How long after a `waking` receipt the relay's wake has certainly settled
   (review round 5, M1 on PR #4522). Invariant: the relay boots under
   `PROMPT_WAKE_DEADLINE_S = 180` (`mobile/daemon.py`, set above the measured
   engage max of 169.6 s, n=2845) and that task starts before the receipt, so
   by 180 s after the receipt it has delivered or failed. +30 s covers the
   relay's work outside that deadline: `engage_runtime` takes it only after
   `_engage_and_publish`'s pre-engage durable fold, and the failure frame is
   published after it expires. (Not clock skew: both stamps are this device's
   `Date.now()`.) `composer.wake-bound.test.ts` reads the daemon constant and
   fails if the two drift apart. Only gates a
   failure the relay's one-shot `wake_failed` frame should already have
   reported — a composer that missed it (unmounted, stream down). Exported
   for the regression cells. */
export const WAKE_SETTLED_BOUND_MS = 210_000;
const CONTINUATION_ERROR = "Couldn’t continue this conversation. Try again.";
const SLASH_ERROR = "Couldn’t run that command. Try again.";
const STEER_ERROR = "Couldn’t send this instruction. Try again.";
/* U5: one vocabulary for the retained instruction across the alert, the retry
   button, and the delivered acknowledgement — "earlier" throughout, matching
   the "Earlier instruction delivered." success line. */
const RETAINED_RETRY_ERROR =
	"An earlier instruction may have been delivered. Retry that earlier instruction before sending your current draft.";
const RETRY_BUTTON_LABEL = "Retry earlier instruction";
/* Review round 2, R2-M1 on PR #4584: past the wake bound the session wrote
   something, but neither the tail nor the bounded history walk carries this
   command's row. The tail can move for reasons other than our delivery (the
   failed wake's runtime booting late, the wake supervisor, another surface, a
   re-fold), so this is NOT a failure claim and NOT a delivery claim: it says
   what the phone knows and points at the Retry, whose same-`command_id` replay
   the session dedupes. A literal like its retained-retry siblings above (U5
   vocabulary: "earlier instruction"), not a relay catalogue key. */
const UNCONFIRMED_WAKE_ERROR =
	"Couldn’t confirm your earlier instruction was delivered. Retry it to be sure — it won’t be sent twice.";
/* How far back the moved-tail confirmation pages (R2-M1). The cap is what
   keeps a remount after a long absence (the envelope lives up to 24 h) from
   walking a whole long session's history on every mount. Missing the row
   because it sits deeper than this is the SAFE direction: the user sees
   UNCONFIRMED_WAKE_ERROR and a Retry the session dedupes by `command_id`, at
   worst one extra boot, never a lost message. 3 pages of `getHistory`'s
   default 80 rows = 240 rows past the 80-row tail. */
const WAKE_CONFIRM_HISTORY_PAGES = 3;
const WAKE_CONFIRM_PAGE_ROWS = 80;
/* D11: the positive acknowledgement is a SUCCESS, not a failure — it renders in
   the neutral/success notice, never the danger alert container.

   U4: the sent draft is no longer the only thing that can be in the field when
   the receipt lands — a send now MOVES the draft out, so the common case is a
   SECOND message the user started while this one was in flight. "Your edited
   draft" named a noun that describes only the retry-of-a-retained-instruction
   case, which is now the rarer one. */
const RETRY_ACK_NOTICE = "Earlier instruction delivered. Your draft is ready to send.";
/* The same situation while the earlier instruction is still WAKING its session
   (agent review round 2, R2-2): a new send replays the retained envelope first,
   and a `waking` answer means it is not delivered yet, so RETRY_ACK_NOTICE's
   "delivered" would be false. Without any line the tap looked like it did
   nothing — the draft simply stayed. Same vocabulary ("earlier", "draft").
   Design round 1, D1: "ready to send" invited exactly the send this line is
   asking the user to hold, so it says when instead; the settle effect swaps it
   for RETRY_ACK_NOTICE once the earlier instruction lands. */
const RETRY_WAKING_NOTICE = "Earlier instruction is still sending. Send your draft once it's delivered.";
/* U4: the reason the primary send is disabled while an uncertain envelope is
   pending — stated inline so the dead control reads as intentional. */
const RETRY_DISABLED_HINT = "Resolve the earlier instruction first.";
const CONNECTING_STATUS = "Connecting…";
/* U3: a submit while a send is in flight is a NO-OP — the send control is
   disabled and `send()` returns on its `sending` guard — so the phone's return
   key (`enterKeyHint="send"`) answered nothing at all. The disabled control and
   the status line below were both already on screen, so the answer belongs in
   that line's own sentence rather than in a fourth element beside the row's
   caption and the button's glyph (UX round 1, U3, and nit N1 which asks for FEWER
   ways of saying one thing). It appears only when there IS a draft that cannot
   go, which is the moment the question is asked. */
const SENDING_HINT = `${CONNECTING_STATUS} — send again when this one lands.`;
/* THE EMPTY FIELD SAYS WHAT THE READER CAN DO, mirroring the desktop UI's
   composer (`ui.chat.composer.placeholder.idle` / `.waiting`): ask while the
   session is idle, steer while a turn is running. "In progress" is
   `projection.streaming` — the same flag the header's subtitle reads for its
   "Working" rung (`components/session-subtitle.tsx`) and the send button reads
   to switch to the `steer` op, so the field, the button and the header cannot
   disagree. An ENDED session reads as idle: a send there does wake it (in the
   home folder), but that is behaviour, not field copy — the operator found
   "Send to reopen in your home folder…" described plumbing, not the reader's
   next step, and the header's `Ended` + Resume already carry the state.

   D1: the placeholder must FIT the textarea's narrowest resting width (184px
   beside the mic at 390×844) or the empty box wraps to two lines and the
   first keystroke collapses it 45→24 with a visible reflow above the
   composer (design round 1, D1). The desktop strings ("Ask anything. @ adds
   files, / runs commands") are ~300px and cannot fit, so the relay carries
   its own first-clause variants. Measured at 16px with the macOS system UI
   font (CoreText; the widest of each locale's idle/steer pair): en 124.4
   "Steer the agent…", es 156.4, fr 164.5, hi 107.6, ru 172.8, ur 139.4,
   vi 162.7, zh-CN 120.4 — all under 184 (the old "Message…" was 77.8). es
   was shortened to "Pregunta lo que sea…" because "…lo que quieras…"
   measured 184.3. The margin is thinner than "Message…" had, so a new
   locale or a longer rewording must be re-measured against 184. The
   product name is carried by the app shell (document title, header mark).

   The field's DIRECTION follows the placeholder's own script while the draft
   is empty (`textDirection`), so an RTL placeholder keeps its trailing
   ellipsis at its visual end and an LTR one cannot have it moved to the
   visual start by the RTL document ("…Message", QA Q-6); once the reader
   types, the field follows the draft's first strong character. */
function composerPlaceholder(streaming: boolean): string {
	return streaming
		? messageRuntime.t("relay.chrome.composer.placeholder.steer")
		: messageRuntime.t("relay.chrome.composer.placeholder.idle");
}

/* THE CLUSTER'S BOX, IN ONE PLACE. The composer is the biggest thing on this
   screen that arrives with the projection, and the conversation's first frame
   has to reserve exactly the room it will take (first-paint lane T2): the
   screen paints `<ComposerFrame>` before the projection lands, and a reserved
   box that does not match the real one is a layout shift with extra steps.
   Sharing the class strings is what makes the match structural rather than a
   pair of numbers someone keeps in step by hand — the frame and the composer
   cannot disagree about the shell, the input row, the field or the control size. */
/* ONE OPTICAL INSET, ALL FOUR SIDES (operator finding, round 2 verbatim: "too
   much below and not enough above … how close the Message… placeholder is to the
   top and left vs how everything else feels"). Measured on the 390 frame before
   this change: placeholder 13.5 px from the top and left, the paperclip's glyph
   21.5 px from the left, the meta text 23-25 px above the bottom and its folder
   glyph 13 px from the left — four different numbers for one edge.

   Now every one of them is 15 px, and the numbers are structural rather than
   four hand-kept values:
   - LEFT/top: `px-2` +`pt-1.5` on the shell (8 + 6 px) plus the field box's own
     `px-1.5`/`py-1` put the placeholder at 15-15.5 px.
   - BOTTOM: `pb-0.5` (2 px) plus the meta row's own centring of a 17.4 px line
     inside its 44 px band (13.3 px) = 15.3 px under the meta text. The band stays
     44 px tall, which is why the bottom padding is 2 px and not 8: an 8 px foot
     under a full-height row read as 23 px of dead space.
   - LEADING GLYPHS: the paperclip is centred in a 44 px circle, so its glyph sat
     6 px right of the text column; `-ms-1.5` shifts the BOX by 6 px (the band
     still starts inside the composer's own padding box, never outside it). The
     folder glyph gets `ps-1.5` in `WorkingDirectoryChip` for the same reason.
   Total height fits: 6 + 52 + 44 + 44 + 2 = 148 px, against 152 before. */
const COMPOSER_SHELL =
	"lo-composer mx-2 mb-[max(env(safe-area-inset-bottom),0.5rem)] flex flex-col rounded-frame bg-elevated px-2 pt-2 pb-0.5";
/* THE RIGHT-SIDE CONTROL CLUSTER, shared with the first-paint frame. Keep the
   44 px mic and primary slots pinned to the inline end: `ms-auto` absorbs a
   secondary Stop on their leading side, so the mic and primary cannot slide
   under a finger as turn/draft state changes. Hold the mic's box while its
   capability is unknown. The 8 px slot gutter separates unlike actions and
   leaves room for another 44 px target without crowding the attach control. */
const COMPOSER_ACTION_CLUSTER = "ms-auto flex shrink-0 items-center gap-2";
/* A fixed 44 px glyph slot. It was `flex-1 min-w-0`, which let the meta line
   squeeze it to 2 px at 320 while the 44 px chip inside kept its width — the
   chip then painted over the model button (measured, review round 1b). */
const COMPOSER_CWD_ROW = "flex shrink-0 items-center";
/* 2 px between every control in the row (operator finding A): the right-side
   discs are grouped by `COMPOSER_ACTION_CLUSTER`, and this covers the left pair
   (attach + workspace glyph) so no two 44 px targets sit flush anywhere in the
   composer. Column gap only — the field keeps `basis-full`. */
const COMPOSER_INPUT_ROW = "flex flex-wrap items-center gap-x-0.5";
const COMPOSER_FIELD_BOX =
	"order-first flex min-h-11 w-full min-w-0 basis-full items-end px-1.5 py-1.5";
const COMPOSER_FIELD_BASE =
	"lo-scroll min-h-11 w-full resize-none bg-transparent text-[16px] leading-[1.4] text-ink outline-none placeholder:text-ink-muted";
const COMPOSER_FIELD = cn(COMPOSER_FIELD_BASE, "max-h-33");
const COMPOSER_FIELD_LONG_EXPANDED = cn(
	COMPOSER_FIELD_BASE,
	"max-h-[min(14rem,max(5.5rem,calc(var(--lo-vvh,100dvh)-15rem)))] short-column:max-h-[min(7.5rem,max(4.5rem,calc(var(--lo-vvh,100dvh)-15rem)))]",
);
const COMPOSER_TOUCH_TARGET = "flex size-11 shrink-0 items-center justify-center";
const COMPOSER_ROUND = cn(COMPOSER_TOUCH_TARGET, "rounded-full");
/* The attach control opens the row, so its GLYPH is the row's first pixel of ink:
   44 px round box, 18 px glyph → 13 px of centring. `-ms-1.5` (6 px) moves the box
   so that glyph lands on the text column at 15 px. The band still starts 2 px
   inside the composer's padding box (x = 8 - 6 = 2), never outside the composer. */
const COMPOSER_LEADING = "-ms-1.5";
/* The model/effort chips row, which is BELOW the field. It is easy to miss as
   part of the box and it is 44 px of it: a reserve without it left the field
   59 px lower than the real one, which is exactly the shift this whole frame
   exists to prevent (measured before it was added: field rect
   [64, 812, 262, 24] against the settled [77, 753, 236, 24]). */
/* THE META FACTS GET THEIR OWN LINE (operator finding B, design D1). Measured
   in the streaming state, the action line holds attach + stop + steer + the
   workspace glyph, leaving 98 px at 320 and 168 px at 390 for the model and the
   spend reading together; spend alone needs 96 px and "Claude Opus 5.5 · high"
   129 px, so on one line the model could never show its version. On its own
   full-width line it gets the row minus the glyph and the 96 px spend slot. The
   structure is FIXED (not a width- or content-dependent wrap), so the
   first-paint frame reserves exactly these lines and a stop button appearing
   cannot reflow the composer. */
/* SHORT VIEWPORTS put the meta facts INLINE,
   between attach and the stop/send pair, so the footer is one 44 px line
   instead of two. `basis-0`, not `basis-auto` (QA round 3, O1): an auto basis
   is the facts' max-content width (cwd 44 + model label + the 96 px reading =
   248 px at 320), so the line breaker sent the 90 px action pair to a SECOND
   line, and that third composer row took 44 px from the above-composer slot
   (20.6 px left at 320x440, Approve/Deny 20.5 px visible). A zero basis lets
   the facts take only the leftover width; the model label is the elastic
   element and truncates, and the reading compacts itself below 359 px wide
   (`SessionStatus` compact), so nothing on the line needs to wrap. */
const COMPOSER_CHIP_ROW =
	"order-last flex min-w-0 basis-full items-center gap-1 overflow-x-clip short-column:order-none short-column:basis-0 short-column:flex-1";
/* The chip's colour is ONE class, never a stacked override (D4): the
   generated stylesheet's order let `text-ink-dim` win over an appended
   `text-accent`, so the non-default mode never looked accent. */
const COMPOSER_CHIP = (accent: boolean) =>
	cn("flex min-h-11 min-w-11 items-center text-meta tabular-nums", accent ? "text-accent" : "text-ink-dim");

/** The composer's box, empty, for the frames before a session's projection.

    WHY IT EXISTS. `SessionScreen` used to paint a header and one status
    sentence until the projection arrived, then mount the whole column in a
    single commit: the composer and transcript appeared at once, and
    everything below the header MOVED. The reserved frame
    keeps the column's geometry fixed so that arrival is a content fill.

    INERT ON PURPOSE, and it is not a second composer: there is no draft, no
    send, no attachment path and no data to act on yet, so `disabled` on the
    field is the honest state and a live field here would be a control that
    silently drops what the reader types. Nothing inside is focusable, and the
    whole box is `aria-hidden` — a screen reader gets the status line in the
    transcript area instead of an unlabelled row of dead controls.

    THE HEIGHT FLOOR UNDER THE FIELD is the working-directory chip's own 44 px
    (`ui/chip.tsx`), rendered as a plain reserve: the chip itself is a control
    that opens the directory sheet, and a dead button in a frame that is gone
    in ~50 ms is worse than a gap of the same size. The model/effort row BELOW
    the field is reserved the same way and for the same reason — it, too, is
    44 px the settled composer has and this one must hold.

    The field's own box is shared with the real composer through
    `COMPOSER_FIELD_BOX`: the settled field sits inside a bordered container
    (`px-3 py-2`), which is 24 px of width and 16 px of height the reserve
    would otherwise be missing. */
/* The attach disc's paperclip, drawn so it needs no icon font — ONE definition,
   shared by the settled composer and by its reserved frame, because design
   review round 1 (D1) measured the swap moving three glyphs and a placeholder
   into place when all four are static and knowable before any data arrives. The
   reserve is the settled empty composer or it is a different composer. */
function PaperclipGlyph() {
	return (
		<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
			<path d="M21.44 11.05l-9.19 9.19a6 6 0 0 1-8.49-8.49l8.57-8.57A4 4 0 1 1 18 8.84l-8.59 8.57a2 2 0 0 1-2.83-2.83l8.49-8.48" />
		</svg>
	);
}

export function ComposerFrame() {
	/* The frame is drawn BEFORE the projection arrives, so it cannot know
	   whether a turn is running; it carries the idle copy, which is what the
	   live composer shows for every state except a running turn (ended
	   included). A frame that matches the live field for the common case is
	   the no-pop contract `session-view.first-frame.test.tsx` pins. */
	const placeholder = composerPlaceholder(false);
	const frameMic = micSlot(browserCanRecord(), useCapabilities());
	return <div className={COMPOSER_SHELL} aria-hidden>
		<div className={COMPOSER_INPUT_ROW}>
			<div className={COMPOSER_FIELD_BOX}><textarea disabled aria-hidden rows={1} tabIndex={-1} placeholder={placeholder} dir={textDirection(placeholder)} className={COMPOSER_FIELD} /></div>
			<span className={cn(COMPOSER_ROUND, COMPOSER_LEADING, "text-ink-disabled")}><PaperclipGlyph /></span>
			<div className={COMPOSER_CHIP_ROW}><span className={COMPOSER_CHIP(false)} /></div>
			<div className={COMPOSER_ACTION_CLUSTER}>
				{/* The mic's box is held whenever the live composer will hold or draw it
				    (`micSlot`, the same rule): a browser or daemon that cannot dictate
				    gets no void, so the settle moves nothing. */}
				{frameMic !== "none" ? <span aria-hidden data-mic-reserve className="size-11 shrink-0" /> : null}
				<span className={cn(COMPOSER_ROUND, "bg-sunken text-ink-disabled")}>↑</span>
			</div>
		</div>
	</div>;
}

/* Both Stop positions use the 500 ms pointer arrival guard. A pointer press
   immediately after Stop appears can be a reflex, not a decision to interrupt.
   Do not disable the control during the guard: keyboard activation still works. */
function TurnStopButton({ busy, arrivedAt, onStop, onFocusChange, secondary = false }: {
	busy: boolean;
	arrivedAt: () => number;
	onStop: () => void;
	onFocusChange: (focused: boolean) => void;
	secondary?: boolean;
}) {
	return (
		<button
			type="button"
			data-role={busy ? "stopping" : "stop"}
			aria-label={messageRuntime.t(busy ? "relay.composer.action.stopping" : "relay.composer.action.stop")}
			aria-busy={busy || undefined}
			aria-disabled={busy || undefined}
			onClick={(event) => {
				if (busy || pressIsReflex(arrivedAt(), performance.now(), event.detail)) return;
				onStop();
			}}
			onFocus={() => onFocusChange(true)}
			onBlur={() => onFocusChange(false)}
			className={cn(
				COMPOSER_TOUCH_TARGET,
				secondary ? "rounded-sm" : "rounded-full",
				"bg-danger-wash text-danger active:bg-danger-wash",
				busy ? "opacity-60" : "",
			)}
		>
			<span aria-hidden>{busy ? "…" : "■"}</span>
		</button>
	);
}

/* Slot B has one occupant, keyed by role so a press cannot finish on a
   different action after React updates the composer. */
function PrimaryButton({
	role,
	arrivedAt,
	canSend,
	onSend,
	onStop,
	onFocusChange,
}: {
	role: PrimaryRole;
	/** A getter: the arrival is stamped in a layout effect AFTER this render, so a
	    value captured at render would be the previous role's. */
	arrivedAt: () => number;
	canSend: boolean;
	onSend: () => void;
	onStop: () => void;
	onFocusChange: (focused: boolean) => void;
}) {
	const focus = {
		onFocus: () => onFocusChange(true),
		onBlur: () => onFocusChange(false),
	};
	if (role === "stop" || role === "stopping") {
		return <TurnStopButton busy={role === "stopping"} arrivedAt={arrivedAt} onStop={onStop} onFocusChange={onFocusChange} />;
	}
	if (role === "send-recording-busy") {
		/* The press was taken: a static disc that still names what it was, inert.
		   `aria-disabled` + a no-op rather than `disabled`, so the disc keeps its
		   accent look instead of the sunken disabled one. It is a fresh button
		   (keyed by role), so a press that
		   began on the role before it cannot complete here; focus is handed to the
		   field by the role-change effect. Slot A carries the one spinner. */
		return (
			<button
				type="button"
				data-role={role}
				aria-label="send recording"
				aria-busy
				aria-disabled
				onClick={() => {}}
				{...focus}
				className={cn(COMPOSER_ROUND, "bg-accent text-on-accent")}
			>
				<span aria-hidden>↑</span>
			</button>
		);
	}
	const connecting = role === "connecting";
	return (
		<button
			type="button"
			data-role={role}
			onClick={onSend}
			disabled={!canSend || connecting}
			aria-label={
				role === "send-recording"
					? "send recording"
					: messageRuntime.t(
							connecting ? "relay.composer.action.connecting" : role === "steer" ? "relay.composer.action.steer" : "relay.composer.action.send",
						)
			}
			{...focus}
			className={cn(
				COMPOSER_ROUND,
				"bg-accent text-on-accent active:bg-accent-active disabled:bg-sunken disabled:text-ink-disabled",
			)}
		>
			<span aria-hidden>{connecting ? "…" : "↑"}</span>
		</button>
	);
}

/* The dictation outcome lines (U2/U3/D2), rendered in the same polite status
   row the live states use. DICTATION_ADDED is the completion announcement:
   focus is deliberately NOT returned to the field with it — a programmatic
   focus() on iOS pops the keyboard over wherever the user moved on to — so a
   screen reader hears the line while a sighted user taps the field to keep
   typing. DICTATION_EMPTY answers a transcript that came back empty; the
   discarded line surfaces the dictation a send/steer just dropped, which used
   to be silent. */
const DICTATION_ADDED = "Transcript added";
const DICTATION_EMPTY = "Didn't catch that — try again.";
const DICTATION_DISCARDED = "Voice input discarded.";
const DICTATION_DEGRADED =
	"Voice Lock couldn't verify your voice — review the transcript before sending.";

export function Composer({
	pid,
	projection,
	onOpenModels,
	onReturnToModels,
	effortOpen,
	onCloseEffort,
	autoFocus = false,
	ended,
	short = false,
	onFitLevel,
}: {
	/** Route pid — the discovery record's, not the fold's (which stamps 0). */
	pid: string;
	projection: SessionProjection;
	onOpenModels: () => void;
	/** The effort view's back control (UX round 2, U5): the same sheet, one step
	    back inside it — NOT a fresh opening, so the caller must not clear the
	    search text the way `onOpenModels` does. */
	onReturnToModels: () => void;
	onOpenEffort: () => void;
	effortOpen: boolean;
	onCloseEffort: () => void;
	/** Whether the textarea takes focus once this composer mounts.

	    A MOUNT-TIME ONE-SHOT rather than the DOM ``autoFocus`` attribute, and the
	    difference matters here: this composer mounts only AFTER the session's
	    projection arrives (the screen renders a waiting state until then), so the
	    caller's intent — "this conversation was just created FOR the user to type
	    into" — has to survive the gap between the tap and the mount. It is a
	    one-shot flag the caller consumes (see ``lib/pending-focus.ts``), so an
	    ordinary navigation into an existing conversation never steals focus.

	    BEST-EFFORT for the phone's keyboard, and accepted as such: on iOS the
	    initial tap IS the gesture that raises the keyboard, and a programmatic
	    ``focus()`` later in the same response may not raise it again. The
	    alternative — forcing a keyboard open from script — fights the platform
	    and is worse than a focused field with a closed keyboard. */
	autoFocus?: boolean;
	/** Whether the session is ENDED as the header's status dot reads it — the
	    screen passes `sessionHealth(...) === "ended"` (review round 2, R2-2 =
	    U7). Not `projection.ended` alone: a conversation opened from history is
	    a disk rebuild with no running owner (`pid: 0`, `ended: false`), the dot
	    calls it Ended, and a send to it is the same wake, so the failure copy
	    must say the same thing the header does. Defaults
	    to the projection's own flag for callers without the screen's health. */
	ended: boolean;
	short?: boolean;
	onFitLevel?: (level: number) => void;
}) {
	const [text, setText] = useDraft(pid);
	// A reply borrows the field, not the user's persisted draft, attachments,
	// command parser or skill-expansion path. Keep those on `text` throughout.
	const replies = useComposerReplies();
	const reply = replies?.reply;
	const editingField = reply?.target.mode === "text";
	const reviewing = reply?.target.mode === "review";
	// A preemption has one layout pass to release focus before the host
	// clears the target. Don't put the ordinary draft in the focused field.
	const displayText = replies?.preempted ? "" : reply?.text ?? text;
	const displayRef = useRef(displayText);
	displayRef.current = displayText;
	const replyDelivery = useRef<{ id: string; accepted: () => void } | null>(null);
	function acceptReply(id: string) {
		if (replyDelivery.current?.id !== id) return false;
		replyDelivery.current.accepted();
		replyDelivery.current = null;
		return true;
	}
	/* Whether the draft counts as a gesture for the picker at all. `null` means
	   "the field has not reported a caret since this draft was restored", and
	   the parse treats it as CLOSED rather than as end-of-text: a restored `$ux`
	   draft used to open the tray before the user had touched anything (UX
	   review U2). Typing or moving the caret sets a number; there is no route
	   back to `null` except a restore. */
	const [caret, setCaret] = useState<number | null>(null);
	/* Whether the user closed the tray for this draft (UX review U1). Reset by
	   the next EDIT or caret move, so dismissing is per-gesture, never sticky. */
	const [skillDismissed, setSkillDismissed] = useState(false);
	/* The parse the user CLOSED the tray at: caret and token, captured by the
	   gesture that dismissed it.

	   WHY A SNAPSHOT AND NOT JUST `setSkillDismissed(false)`. An Escape press is
	   not one event. The key reaches `onKeyDown`, and the same key press also
	   makes React report the selection (`onSelect`) with the caret unchanged —
	   which re-armed the dismissal in the same gesture. One Escape then appeared
	   to do nothing and a second worked, because only the first press carries
	   that report (UX review U1, QA round 2 Q-R2-1; measured with trusted key
	   events and with React's own props wrapped). Re-arming only when the parse's
	   inputs changed makes the GESTURE the trigger rather than the event: the
	   pair the dismissal recorded arriving again is that gesture's own tail,
	   while a moved caret or a different token at it is a fresh decision. */
	const closedAtRef = useRef<{ caret: number | null; token: string | null } | null>(null);
	/* The parse as of THIS render, readable from a handler that may run after a
	   re-render (the document-level dismiss listener). */
	const parseRef = useRef<{ text: string; caret: number | null }>({ text, caret });
	parseRef.current = { text, caret };
	/* Whether the notice currently painted is the skipped-skill receipt, which
	   describes the message just SENT and must not outlive it into the next
	   draft (UX review U5). A ref: it gates a clear, and never renders. */
	const skipNoticeRef = useRef(false);
	/* The `$name` catalogue. Empty while the capability is absent or the fetch
	   failed — both mean "no picker", never a banner (SKM-D5). */
	const [skills, setSkills] = useState<SkillEntry[]>([]);
	/* The busy-send delivery mode (busy-delivery-v1): a per-device preference,
	   read from localStorage once per composer mount. Re-read when streaming
	   changes so a mode picked in another conversation applies here without
	   a reload; a fresh send pins it into the envelope at submit time. */
	const [delivery, setDelivery] = useState<DeliveryMode>(() => getDeliveryMode());
	const [deliveryOpen, setDeliveryOpen] = useState(false);
	const deliveryLabelKey = (delivery === "queue" ? "relay.composer.delivery.queue" : delivery === "both" ? "relay.composer.delivery.both" : "relay.composer.delivery.steer") as "relay.composer.delivery.steer" | "relay.composer.delivery.queue" | "relay.composer.delivery.both";
	/* The chip's VISIBLE text for queue-then-steer: the full label ("queue,
	   then steer") runs the composer row past 280 px, so this one mode shows the
	   short form. The accessible name above and the sheet row keep the full
	   label; only the glyph-sized chip shortens. */
	const deliveryChipKey: typeof deliveryLabelKey | "relay.composer.delivery.both_chip" =
		delivery === "both" ? "relay.composer.delivery.both_chip" : deliveryLabelKey;
	const deliveryVisibleText = messageRuntime.t(deliveryChipKey);
	/* WCAG 2.5.3, label in name: the accessible name must CONTAIN the text on
	   the chip. For `both` the chip reads `queue→steer` while the name carried
	   only the full label, so a voice-control user saying what the chip shows
	   could not reach it. Both parts are existing keys — the full mode label
	   first, the chip's own text after it — so no third string is authored and
	   the shortened chip stays a display-only decision. */
	const deliveryAriaLabel =
		delivery === "both"
			? `${messageRuntime.t("relay.composer.delivery.label")}: ${messageRuntime.t(deliveryLabelKey)}: ${deliveryVisibleText}`
			: `${messageRuntime.t("relay.composer.delivery.label")}: ${messageRuntime.t(deliveryLabelKey)}`;
	/* Set by a tray pick, consumed by the [text] layout effect to put the caret
	   where the insertion left it. A ref because it is an instruction to an
	   effect, not rendered state. */
	const pendingCaretRef = useRef<number | null>(null);
	/* A pick can produce the SAME buffer (tapping the name already typed with a
	   space after it). `setText` then bails out and the [text] layout effect
	   never runs, so the caret would stay inside the token and the tray would
	   stay open. This tick makes the effect run on every pick regardless. */
	const [caretTick, setCaretTick] = useState(0);
	/* U5/U8 (mobile UX batch 1): the sheet follows the draft only while the draft
	   is still the command TOKEN (see `slashTokenOnly`), and once the user has
	   closed it for this draft it stays closed until the draft is no longer a
	   slash draft at all — so typing arguments is never fought by a re-opening
	   sheet, while a fresh `/x` still opens it. */
	const [slashDismissed, setSlashDismissed] = useState(false);
	const [usageOpen, setUsageOpen] = useState(false);
	const slashOpen = !reply && slashTokenOnly(text) && !slashDismissed;
	const [sending, setSending] = useState(false);
	const [rejoined, setRejoined] = useState(0);
	const [retryEnvelope, setRetryEnvelope] = useState(() => getPendingContinuation(pid));
	/* The cold prompt answered `waking` and not yet settled by the stream. A ref,
	   not state: nothing renders from it; the settle effect reads it. */
	const wakingCommand = useRef<{
		pid: string;
		commandId: string;
		text: string;
		/* A frame from a RUNNING owner (`projection.pid > 0`) arrived since the
		   `waking` answer: only then is a later `projection.ended` this boot's end
		   (the fallback for a relay without the `wake_failed` marker). */
		sawLive: boolean;
		/* The stream already reported this wake failed and the composer turned it
		   into the failed send. Still tracked, because the row can land after all
		   (another surface woke the session, or the retry joined), and that row
		   must take the failure copy down with it. */
		failed: boolean;
		/* `Date.now()` of the LATEST `waking` answer for this id (review round 1,
		   m1 on PR #4584: a retry re-stamps it, see `PendingEcho.wakingAt`). What
		   `WAKE_SETTLED_BOUND_MS` is measured from. */
		startedAt: number;
		/* The projection's newest row id at the first `waking` answer, taken only
		   from a pid-0 durable rebuild (see `PendingEcho.wakingTailId` and the
		   settle effect). Undefined = no baseline: the bound then fails the send
		   as before. */
		tailId?: string;
		/* Past the bound with a moved tail (R2-M1): the bounded search for this
		   command's row. Undefined = not started; `"found"` = delivered;
		   `"missing"` = unconfirmed (envelope and Retry kept). Per tracker, so a
		   remount re-checks once. */
		confirm?: "checking" | "found" | "missing";
	} | null>(null);
	/* Bumped by the tracker's deadline timer, so the settle effect re-runs
	   when the wake's settled bound passes even if no frame arrives (a cold
	   session whose wake failed while nobody watched publishes nothing more). */
	const [wakeDeadlineTick, setWakeDeadlineTick] = useState(0);
	const retryPending = retryEnvelope !== null;
	/* Presentation is deliberately separate from the immutable retry envelope.
	   Each occurrence is an object, even for identical copy: a queued close from
	   an older render must not swallow a newer failure. Route identity also
	   rejects old callbacks when this mounted composer changes conversations.
	   Authentication changes reload/unmount the SPA (private-storage.ts). */
	const [errorOccurrence, setErrorOccurrence] = useState(() => ({
		message: retryPending ? RETAINED_RETRY_ERROR : "",
	}));
	const error = errorOccurrence.message;
	const errorRoute = useRef(pid);
	errorRoute.current = pid;
	const setError = (message: string) => setErrorOccurrence({ message });
	const dismissError = () => {
		if (errorRoute.current !== pid) return;
		setErrorOccurrence(current => current === errorOccurrence ? { message: "" } : current);
	};
	/* THE FAILURE THIS COMPOSER'S LAST SEND RAISED, tied to the envelope it
	   submitted. The row that later proves delivery must clear exactly that
	   sentence and exactly the body the failure handed back — never an
	   unrelated alert (a slash refusal, a refused attachment, a dictation) and
	   never text the user typed since. Copy is not identity here: two failures
	   share `CONTINUATION_ERROR`, so the occurrence object itself is recorded. */
	const [failedSend, setFailedSend] = useState<{
		commandId: string;
		text: string;
		occurrence: { message: string };
	} | null>(null);
	/* Success acknowledgement lives apart from `error` so it renders in the
	   success token, not the danger alert (D11). */
	const [notice, setNotice] = useState("");
	/* Read by the waking settle effect (D1), which must not re-run per notice
	   change: it swaps RETRY_WAKING_NOTICE for the delivered line only when that
	   is still the line on screen, never over a notice that replaced it. */
	const noticeRef = useRef(notice);
	noticeRef.current = notice;
	/* Deferred settings picks (model/effort sheets) and their late outcomes,
	   per session in `lib/settings-defer`: the sheets close on the `queued` ack,
	   so the refusal — which lands on a later repaint — is shown HERE, where it
	   is still on screen after the sheet is gone (PR #3697 review R1-M2). */
	const sessionSettings = useSessionSettings(pid);
	useEffect(() => {
		reconcileSettingsResults(pid, projection.settings_results);
	}, [pid, projection.settings_results]);
	const settingsPending = Object.keys(sessionSettings.pending).length > 0;
	/* WHICH CONTAINER the notice paints in (design round 1, D1). A receipt reports
	   an OUTCOME, and the runtime leaves a completed write and a plain report at
	   the same `style="info"` — so the daemon classifies and the tone travels on
	   the reply. The success wash stays for a real acknowledgement (the delivered
	   instruction above), which is what it was built for. */
	const [noticeTone, setNoticeTone] = useState<"success" | "neutral">("success");
	const [images, setImages] = useState<AttachedImage[]>([]);
	const textRef = useRef(text);
	const imagesRef = useRef(images);
	textRef.current = text;
	imagesRef.current = images;
	const [dragOver, setDragOver] = useState(false);
	const textareaRef = useRef<HTMLTextAreaElement>(null);
	/* The dictation status row, focusable by script only (`tabIndex={-1}` while a
	   failure is shown): the Retry press removes the button that had focus, and
	   focus must land here rather than fall to <body>. */
	const dictationRowRef = useRef<HTMLDivElement>(null);
	/* THE PRIMARY SLOT'S ROLE (slot B of the action cluster). One occupant;
	   recording and in-flight sends keep their precedence in `primaryRole`. */
	const [dictation, setDictation] = useState<DictationState>("idle");
	/* The transient outcome line (added / empty / discarded / degraded warning);
	   lives in the same status row as the live states so nothing moves between
	   them (D3). */
	const [dictationNotice, setDictationNotice] = useState<{
		text: string;
		warning?: boolean;
	} | null>(null);
	const dictationRef = useRef<DictationState>("idle");
	dictationRef.current = dictation;
	/* "SEND RECORDING" (slot B while the mic records): stop the take, transcribe it
	   and submit the words as a message, in one press. The phase is state because it
	   draws slot B; the pending press (the draft and attachments it saw, and what
	   the box must hold when the transcript has landed) is a ref because only the
	   handlers and the effect below read it. See `sendRecordingNext`. */
	const [sendRecording, setSendRecording] = useState<SendRecordingPhase>("idle");
	const sendRecordingRef = useRef<{
		draft: { text: string; images: typeof images };
		expected: string | null;
	} | null>(null);
	const stopping = useTurnStopping(pid, projection.streaming);
	const role = primaryRole({
		alive: projection.streaming,
		stopping,
		sending,
		hasPayload: !!reply || text.trim() !== "" || images.length > 0,
		dictation,
		sendRecording,
	});
	const showSecondaryStop = projection.streaming && role !== "stop" && role !== "stopping";
	/* Stamp each Stop's arrival after commit, before it can be tapped. A primary
	   role change (e.g. Steer → Connecting) does not re-arm an already visible
	   secondary Stop. */
	const arrivalRef = useRef<Arrival | null>(null);
	const secondaryArrivalRef = useRef(0);
	useLayoutEffect(() => {
		if (showSecondaryStop && !stopping) secondaryArrivalRef.current = performance.now();
	}, [pid, showSecondaryStop, stopping]);
	const slotFocusedRef = useRef(false);
	const onActionFocus = (focused: boolean) => { slotFocusedRef.current = focused; };
	useLayoutEffect(() => {
		arrivalRef.current = trackArrival(arrivalRef.current, role, performance.now());
		// The field will return to an unrelated draft, where Return sends.
		// Release the keyboard before paint; don't redirect it to the draft or gate.
		if (replies?.preempted) {
			slotFocusedRef.current = false;
			textareaRef.current?.blur();
			return;
		}
		/* A focused action that unmounted drops focus to <body>. Hand it to the
		   field so keyboard users keep their place. A finger tap does not focus
		   a button on iOS, so this does not raise the soft keyboard for touch. */
		if (slotFocusedRef.current && document.activeElement === document.body) {
			textareaRef.current?.focus();
			slotFocusedRef.current = false;
		}
	}, [role, showSecondaryStop, replies?.preempted]);
	const fileInputRef = useRef<HTMLInputElement>(null);
	/* The composer's own wrapper, which holds the tray AND the card: the arrow
	   keys are routed here so the tray stays a pure list (see `trayRows`). */
	const trayRootRef = useRef<HTMLDivElement>(null);

	/* THE MOVE'S LOCAL BRIDGE (see ``directory-sheet.tsx``). The directory route
	   answers only once the successor runtime is ready, and the successor's
	   first projection lands a scan tick later; without this the chip would keep
	   naming the OLD directory for that second, which reads as "the change did
	   not take".

	   IT YIELDS ON THE SUCCESSOR'S OWN ANSWER, not on string equality (review
	   round 1, nit 4). Equality only holds when the spelling the client sent is
	   the spelling the daemon resolves to, which is NOT guaranteed -- a typed
	   ``~`` path or a relative one is resolved server-side, so the strings
	   differ and an equality test would hold the optimistic value for the life
	   of the page, leaving the chip disagreeing with the session it describes.
	   The value the projection carried BEFORE the move is the discriminator: a
	   projection that now names the directory we asked for (any spelling), or
	   any directory other than that pre-move one, is the successor answering.
	   What the chip shows is therefore always either the session's real cwd or a
	   directory the daemon has just confirmed. */
	const [movedCwd, setMovedCwd] = useState("");
	const cwdBeforeMove = useRef("");
	const projectedCwd = projection.cwd;
	const shownCwd = movedCwd || projectedCwd;
	const requestMove = (target: string) => {
		cwdBeforeMove.current = projectedCwd;
		setMovedCwd(target);
	};
	useEffect(() => {
		if (!movedCwd || !projectedCwd) return;
		if (sameDirectory(projectedCwd, movedCwd) || projectedCwd !== cwdBeforeMove.current) {
			setMovedCwd("");
		}
	}, [movedCwd, projectedCwd]);

	useEffect(() => {
		if (!autoFocus) return;
		textareaRef.current?.focus();
	}, [autoFocus]);

	/* ---- voice dictation (mobile STT) ------------------------------------ */

	const prewarm = useSessionPrewarm(
		ended && !reply && !sending && !retryPending && !wakingCommand.current && sendRecording === "idle",
		pid, textareaRef,
	);

	/* The mic exists iff the daemon knows a path that can RUN and this browser
	   can record one: a secure context, getUserMedia and MediaRecorder. The old
	   plain-HTTP case is deliberately excluded — a mic that appears and fails is
	   worse than one that never does. */
	const capabilities = useCapabilities();
	const micSlotState = micSlot(browserCanRecord(), capabilities);
	const micAvailable = micSlotState === "mic";
	/* EVERY INPUT THAT MOVES THE FACTS ROW'S GEOMETRY WITHOUT RESIZING THE ROW
	   (QA Q2 = review R3-6): the model label, the reading's own rendered text
	   (it spans spend, subagent spend and context, not just `usage`), and the
	   mic slot, which takes 52 px from the line (44 + the 8 px gutter) whether it
	   is drawn or only reserved. Missing one let a cold load commit a
	   stale level until the row's observer happened to fire. The count is passed
	   on its own because the hook must know it even when it is not in the row. */
	const queuedLabel = projection.queued_count > 0
		? messageRuntime.t("relay.transcript.composer.queued", { count: projection.queued_count })
		: "";
	const readingKey = [projection.model_label, projection.effort, meterFacts(projection).label, micSlotState].join("|");
	const foot = useFootFit(short, readingKey, queuedLabel);
	useEffect(() => { onFitLevel?.(foot.level); }, [foot.level, onFitLevel]);

	/* The skill catalogue, once per session, only when the relay advertises the
	   capability. A FETCH ERROR OR AN EMPTY CATALOGUE = THE TRAY NEVER OPENS
	   (SKM-D5): the draft keeps working as plain prose, and nothing shouts about
	   a picker the user never asked for. */
	const skillCapability = capabilities?.skill_invocation?.available === true;
	useEffect(() => {
		/* Cleared BEFORE the fetch, not after it lands: a reused Composer instance
		   (the same screen repointed at another session) otherwise keeps showing
		   the previous session's list, with rows the new relay may not have
		   (agent review m4). A skill created mid-session still needs a reload;
		   that is the fetch-once contract SKM-D5 chose, and the relay drops
		   unknown names anyway. */
		setSkills([]);
		if (!skillCapability) return;
		let cancelled = false;
		getSkills(pid)
			.then((answer) => {
				if (!cancelled) setSkills(answer.skills);
			})
			.catch(() => {
				if (!cancelled) setSkills([]);
			});
		return () => {
			cancelled = true;
		};
	}, [pid, skillCapability]);

	const [recordSeconds, setRecordSeconds] = useState(0);
	const [sessionModeActive, setSessionModeActive] = useState(false);
	const [silenceSkippedSecs, setSilenceSkippedSecs] = useState(0);
	const [longDraftExpanded, setLongDraftExpanded] = useState(false);
	const [textareaFocused, setTextareaFocused] = useState(false);
	const [dictationLiveAnnouncement, setDictationLiveAnnouncement] = useState("");
	const longTranscriptSummary = useMemo(
		() => summarizeLongTranscript(displayText),
		[displayText],
	);
	/* D10: Key the collapsible long-transcript card directly on draft length so
	   it survives page reloads from persisted drafts without ephemeral flags. */
	const showLongTranscriptCard = longTranscriptSummary.isLong;
	/* D1: Never auto-collapse the editable textarea while the user has focus in it. */
	const longDraftCollapsed = showLongTranscriptCard && !longDraftExpanded && !textareaFocused;
	useLayoutEffect(() => {
		if (showLongTranscriptCard && (textareaFocused || document.activeElement === textareaRef.current)) {
			setLongDraftExpanded(true);
		}
	}, [showLongTranscriptCard, textareaFocused]);
	const recorderRef = useRef<MediaRecorder | null>(null);
	const streamRef = useRef<MediaStream | null>(null);
	const chunksRef = useRef<Blob[]>([]);
	const dictationTimerRef = useRef<ReturnType<typeof setInterval> | null>(null);
	const dictationCapRef = useRef<ReturnType<typeof setTimeout> | null>(null);
	const dictationRotateRef = useRef<ReturnType<typeof setTimeout> | null>(null);
	const sessionTakeRef = useRef<SessionTake | null>(null);
	/* An epoch per attempt: the permission prompt is async, so a cancel or a
	   send during it must refuse the stream when it arrives (and a stale result
	   must never append to a draft it did not record into). */
	const dictationEpochRef = useRef(0);
	const dictationActiveRef = useRef(false);
	/* U5: the in-flight transcribe request, so the status row's cancel aborts
	   it rather than only hiding the wait. Null whenever nothing is in flight. */
	const transcribeAbortRef = useRef<AbortController | null>(null);
	/* THE LAST COMPLETE TAKE, kept while its transcription is REFUSED so Retry
	   resends exactly those bytes instead of asking the user to speak again. A
	   ref, not state: handlers read it and the row renders through
	   `dictationFailure`. Released on success, Discard, a new take, a cancel, a
	   route change and unmount, so a recording never outlives its attempt. */
	const lastTakeRef = useRef<Blob | null>(null);
	/* The failed take as the status row presents it (message + whether Retry is
	   honest). Lives in the status row, NOT the danger alert: a failed take is
	   recoverable in place, and the alert row's dismiss would throw it away. */
	const [dictationFailure, setDictationFailure] = useState<DictationFailure | null>(null);
	/* U1: set when a transcript has just been committed, consumed by the [text]
	   layout effect to reveal the appended span (scroll, never focus). */
	const revealAppendRef = useRef(false);
	/* The send window's provenance (see lib/dictation.ts). A ref, not state: it
	   changes with every keystroke and renders nothing itself. */
	const draftProvenance = useRef<DictationProvenance>(emptyProvenance());
	const replyProvenance = useRef<DictationProvenance>(emptyProvenance());
	const provenanceRef = reply ? replyProvenance : draftProvenance;

	/* U1: what the retry button is about to resend.
	 *
	 * The withdrawn row took the failed message's only visible copy with it, and
	 * the composer's restore is deliberately gated on an EMPTY field (text typed
	 * since is the user's) — so the operator who carried on typing was being asked
	 * to retry a message whose words appeared nowhere on screen, while the empty
	 * state said "no messages yet". The first line names WHICH instruction; CSS
	 * clips it to whatever width the alert has, and the body itself stays in the
	 * envelope behind the button. An image-only instruction has no first line, so
	 * the count stands in for it — the same words the pending row uses. */
	const retainedPreview = retryEnvelope?.text.split("\n")[0]?.trim() ?? "";
	const retainedCount = retryEnvelope?.images?.length ?? 0;
	const retainedMedia = retainedCount === 1 ? "1 image attached" : retainedCount > 1 ? `${retainedCount} images attached` : "";

	/* The resume affordance is driven by the WIRE fact (stop_reason), not an
	   inference from the streaming flag: a turn that completes also flips
	   streaming off, and only an aborted turn should offer "resume".

	   AN ENDED SESSION YIELDS TO THE HEADER'S RESUME (UX round 1, U15). `ended`
	   and `stop_reason="aborted"` coexist on the shape the daemon serves after
	   a mid-turn death (the terminal repaint fills the end from the durable
	   record), and this button was the SECOND resume path — the prominent one,
	   in the thumb zone — sending `continue` to a runtime that is gone, over
	   and over. On an ended session the health sheet's `Resume` (also in the ⋮
	   menu) is the one action: it
	   is the path that respawns the session, and one act must not read as two
	   different controls. */
	const showResume = !reply && projection.stop_reason === "aborted" && !ended;
	const placeholder = reply?.placeholder ?? composerPlaceholder(projection.streaming);

	/* WHICH word, when it does, follows the verdict the notice above it states.
	   `aborted` covers a deliberate stop and a harness cut-off alike, and the
	   red `Stopped with an error — ...` row sitting a few rows up made
	   `interrupted — tap to resume` name one act two ways (design round 2, D7).
	   `cut_off` is absent from an older daemon's payload, so absence keeps
	   today's word rather than inventing a verdict nobody sent. */
	const resumeLabel = projection.cut_off
		? "turn cut off — tap to resume"
		: "interrupted — tap to resume";

	/* Auto-grow: reset to auto so shrink works, then clamp at six lines; when a
	   transcript just landed, also reveal it (U1). The reveal is a plain
	   scrollTop assignment on the field — never focus(), which on iOS would
	   pop the keyboard over whatever the user was doing while it transcribed. */
	useEffect(() => {
		const el = textareaRef.current;
		if (!el || longDraftCollapsed) return;
		el.style.height = "auto";
		const maxPx = showLongTranscriptCard && longDraftExpanded ? MAX_LONG_TEXTAREA_PX : MAX_TEXTAREA_PX;
		el.style.height = `${Math.min(el.scrollHeight, maxPx)}px`;
		if (revealAppendRef.current) {
			revealAppendRef.current = false;
			el.scrollTop = el.scrollHeight;
		}
	}, [displayText, longDraftCollapsed, longDraftExpanded, showLongTranscriptCard]);

	/* A tray pick must leave the caret where `_skill_span_replacement`'s
	   arithmetic put it — one cell past the separator — not wherever React's
	   value write happens to leave it. A LAYOUT effect, so the caret moves in the
	   same paint the text lands and the next keystroke cannot read a stale
	   position. Focus returns to the field here rather than in the pointer
	   handler because a pick may race the field's own blur. */
	useLayoutEffect(() => {
		const at = pendingCaretRef.current;
		if (at === null) return;
		pendingCaretRef.current = null;
		const el = textareaRef.current;
		if (!el) return;
		el.focus();
		el.setSelectionRange(at, at);
		setCaret(at);
	}, [text, caretTick]);

	const disabled = false;

	/* The skill tray's own parse. Slash drafts win (SKM-D5): while the draft is
	   a slash command the slash surface owns the composer, so `/team x $skill`
	   never opens this list. `isSlashDraft` is the same predicate send() uses.

	   NO IME GUARD (agent review M1, superseding SKM-D5's composition clause).
	   Android soft keyboards compose every LATIN word, not just CJK input, so
	   suppressing the parse while `composing` held the tray shut for the whole
	   time a user typed `$res` on the platform this feature exists for. What the
	   guard was protecting against — a token parsed from a half-composed string
	   flickering the list open — is decided by `selectionStart` instead: it is
	   the settled caret both mid- and post-composition, and a partially
	   composed word is a partially typed word, which is exactly when a prefix
	   list SHOULD narrow. `compositionend` re-reads it once more so a browser
	   that only reports the final position still lands here. */
	const skillDraft = !reply && skillCapability && !isSlashDraft(text, images.length);
	const activeSkillToken =
		skillDraft && caret !== null && !skillDismissed ? skillToken(text, caret) : null;
	const skillLeading =
		activeSkillToken !== null && isLeadingSkillToken(text, activeSkillToken);
	const skillRows = activeSkillToken
		? skillMatches(activeSkillToken.query, skills, skillLeading)
		: [];
	const skillTrayOpen = !disabled && skillRows.length > 0;

	/** The tray's row buttons, in DOM order — the destination of the arrow
	    keys. A query rather than row state: the tray owns which rows exist, and
	    a pick unmounts the list, so there is no stable index to hold. */
	const trayRows = () =>
		Array.from(
			trayRootRef.current?.querySelectorAll<HTMLButtonElement>("[data-skill-tray] button") ?? [],
		);

	/** Close the tray, recording the parse it was closed at, so the selection
	    report the SAME gesture also produces is not mistaken for a new one. */
	const dismissSkillTray = () => {
		const { text: drafted, caret: at } = parseRef.current;
		const token = at === null ? null : skillToken(drafted, at);
		closedAtRef.current = {
			caret: at,
			token: token ? `${token.start}:${token.end}:${token.query}` : null,
		};
		setSkillDismissed(true);
	};

	/* A tap ANYWHERE outside the list and the field closes it (UX review U1):
	   before this, the only exits were editing the token away or sending, and on
	   a phone the list covers up to 45 % of the column while the user reads.
	   Ignored for a target inside the tray — a row's own tap must reach its
	   pointer handlers — and for the field, where a tap is a caret move and
	   `onSelect` re-decides. Capture phase so a handler that stops propagation
	   (a chip opening its sheet) still dismisses. */
	useEffect(() => {
		if (!skillTrayOpen) return;
		const onPointerDown = (event: PointerEvent) => {
			const target = event.target;
			if (!(target instanceof Element)) return;
			if (target.closest("[data-skill-tray]")) return;
			if (target === textareaRef.current) return;
			dismissSkillTray();
		};
		/* The same rule for the KEYBOARD (UX round 2 U7): the tray follows the
		   field, so focus landing anywhere else closes it. Without this, moving
		   focus from a row to the transcript would strand an open list behind a
		   field nobody is typing in — the blur that used to close it belongs to
		   the textarea, which is not the element being left. */
		const onFocusIn = (event: FocusEvent) => {
			const target = event.target;
			if (!(target instanceof Element)) return;
			if (target === textareaRef.current) return;
			if (target.closest("[data-skill-tray]")) return;
			dismissSkillTray();
		};
		/* An Escape pressed while a ROW has focus closes the list too, and puts
		   the caret back where it came from: the field's own handler cannot see
		   the key, and a list that the keyboard can enter but not leave would be
		   a trap (U7). The listener is scoped to the tray's own rows (agent
		   review m9): an Escape aimed at anything else belongs to that thing,
		   not to a list the user is not in. `preventDefault` keeps the browser's
		   own Escape (stop the page load, close a native popup) from racing a
		   gesture the app is already handling. */
		const onKeyDown = (event: KeyboardEvent) => {
			if (event.key !== "Escape") return;
			const target = event.target;
			if (!(target instanceof Element)) return;
			if (!target.closest("[data-skill-tray]")) return;
			event.preventDefault();
			dismissSkillTray();
			textareaRef.current?.focus();
		};
		document.addEventListener("pointerdown", onPointerDown, true);
		document.addEventListener("focusin", onFocusIn, true);
		document.addEventListener("keydown", onKeyDown, true);
		return () => {
			document.removeEventListener("pointerdown", onPointerDown, true);
			document.removeEventListener("focusin", onFocusIn, true);
			document.removeEventListener("keydown", onKeyDown, true);
		};
	}, [skillTrayOpen]);

	useEffect(() => {
		/* Envelopes are scoped per session and survive navigation (U1): moving to
		   another of my conversations must NOT delete this one's uncertain
		   instruction. On mount for a route, restore its own pending envelope so
		   returning to it re-shows the recovery affordance. Cross-session storage
		   is bounded by count inside the continuation module, and logout/401 is
		   what clears every route's private state — not navigation. */
		const pending = getPendingContinuation(pid);
		const flight = pending && activeContinuation(pending.command_id);
		if (flight) {
			// A route switch is neither failure nor permission to replay. On
			// settlement, re-read this route's own envelope and wake marker.
			let watching = true;
			setRetryEnvelope(null);
			setError("");
			setSending(true);
			const settled = () => {
				if (!watching) return;
				setSending(false);
				setRejoined(n => n + 1);
			};
			void flight.then(settled, settled);
			return () => { watching = false; };
		}
		setRetryEnvelope(pending);
		/* A wake this device already reported as failed (or unconfirmed) keeps
		   that copy across a remount (QA round 2, row 4 on PR #4584): the generic
		   "may have been delivered" line is for an envelope whose fate nobody
		   saw, and showing it here replaced a definite answer with a vaguer one.
		   See `FailedWake`; the settle effect rebuilds the tracker from it. */
		const failed = pending ? failedWakeFor(pid, pending.command_id) : undefined;
		const refused = pending && wasRefused(pid, pending.command_id);
		if (refused && !textRef.current.trim() && !imagesRef.current.length) setText(pending.text);
		const occurrence = {
			message: !pending
				? ""
				: refused ? CONTINUATION_ERROR
				: failed
					? failed.unconfirmed
						? UNCONFIRMED_WAKE_ERROR
						: messageRuntime.t("relay.health.ended_send_failed")
					: RETAINED_RETRY_ERROR,
		};
		setErrorOccurrence(occurrence);
		/* Recorded beside the copy, so the retirement effect can tell THIS
		   failure's sentence from any other alert that replaced it. */
		setFailedSend(
			pending !== null && occurrence.message !== ""
				? { commandId: pending.command_id, text: pending.text, occurrence }
				: null,
		);
	}, [pid, rejoined]);

	/* The wake confirmation's history walk, cancelled on UNMOUNT only (review
	   round 3, R3-m2 on PR #4584) — not from the settle effect's per-frame
	   cleanup, which runs on every SSE frame and would abort the walk it just
	   started. `mounted` lets an aborted walk tell a real unmount (drop the
	   result: the remount runs its own) from StrictMode's dev-only
	   cleanup/re-run (restart the walk, or the tracker would sit at
	   "checking" with nothing left to finish it). */
	const confirmAbort = useRef<AbortController | null>(null);
	const mounted = useRef(true);
	const wakeDeadlineTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
	const clearWakeDeadline = useCallback(() => {
		if (wakeDeadlineTimer.current === null) return;
		clearTimeout(wakeDeadlineTimer.current);
		wakeDeadlineTimer.current = null;
	}, []);
	/* Both a route remount and a fresh waking receipt can install the tracker.
	   Scheduling is not settling: do not replay the last projection on a new
	   receipt, as it may still carry the previous attempt's same-id failure. */
	const armWakeDeadline = useCallback((tracker: NonNullable<typeof wakingCommand.current>) => {
		clearWakeDeadline();
		const remaining = tracker.startedAt + WAKE_SETTLED_BOUND_MS - Date.now();
		if (!mounted.current || remaining <= 0) return;
		const timer = setTimeout(() => {
			if (wakeDeadlineTimer.current !== timer) return;
			wakeDeadlineTimer.current = null;
			if (wakingCommand.current === tracker) setWakeDeadlineTick((n) => n + 1);
		}, remaining);
		wakeDeadlineTimer.current = timer;
	}, [clearWakeDeadline]);
	useEffect(() => {
		mounted.current = true;
		return () => {
			mounted.current = false;
			clearWakeDeadline();
			confirmAbort.current?.abort();
			confirmAbort.current = null;
		};
	}, [clearWakeDeadline]);

	/* SETTLE A RETAINED ENVELOPE FROM THE STREAM (prompt wake, R1-1). Two
	   outcomes only the stream can report:
	   - the projection carries a row under the envelope's id: the session wrote
	     the message, so the envelope is cleared — and if the stream had already
	     reported this wake failed, the failure copy and the restored draft go
	     with it (the message is in the transcript; leaving "send failed" up
	     would invite a second send under a NEW id);
	   - the stream reports THIS wake failed without that row: the boot failed,
	     so this becomes the failed send it is — the row comes down, the text
	     returns to an empty composer, and the retry replays the SAME id.

	   WHY NOT THE SCREEN'S `ended` (agent review round 2, R2-1). `ended` is the
	   header dot's health, and a cold conversation is served as a disk rebuild
	   with `pid: 0`, which health reads as ended BEFORE, DURING and after a
	   wake. Keyed on it, a boot that failed before its first live frame was
	   never reported (the row said "sending…" forever), and a reconnect blip
	   (health `reconnecting`, then the reconnect's pid-0 seed) read as a
	   failure while the boot carried on. The failure signal is now a fact about
	   the wake itself: the relay's `wake_failed: <command_id>` marker on the
	   terminal frame it publishes for a failed wake, or — from a relay without
	   the marker — `projection.ended` after a frame from a running owner. */
	useEffect(() => {
		/* RE-ATTACH A WAKE THIS COMPOSER DID NOT SEE START (review round 5, M1 on
		   PR #4522). `SessionScreen` is keyed per route, so a session switch
		   unmounts this composer and its tracker ref with it, while the pending
		   row — module-level in `pending-echo.ts` — survives with `waking` set.
		   Without a tracker this effect could never fail the send, and the row
		   read "waking session…" until a land, a retry or a reload.

		   Rebuilt from the two durable facts, both required: the retained
		   envelope (the retry's body, same id) and a held row for THAT id still
		   flagged waking. An envelope alone is not enough — an ambiguous 504 or a
		   reload retains one too, and those keep their own retained-retry
		   affordance rather than becoming a failed wake. `sawLive` restarts false
		   (the frames since are unknown), which only ever delays the `ended`
		   fallback; the marker and the bound below do not depend on it.

		   Re-attaching rather than merely clearing the flag on unmount (the
		   review's cheaper option): clearing would turn the caption back into
		   `sending…` — the pre-#4522 stuck row — while a re-attached tracker
		   lets the failure land as the ordinary failed send. */
		if (wakingCommand.current === null || wakingCommand.current.pid !== pid) {
			const envelope = getPendingContinuation(pid);
			const held = envelope ? pendingEchoFor(pid, envelope.command_id) : undefined;
			const failedWake = envelope && !held?.waking ? failedWakeFor(pid, envelope.command_id) : undefined;
			if (envelope && held?.waking) {
				wakingCommand.current = {
					pid,
					commandId: envelope.command_id,
					text: envelope.text,
					sawLive: false,
					failed: false,
					startedAt: held.wakingAt ?? Date.now(),
					tailId: held.wakingTailId,
				};
			} else if (envelope && failedWake) {
				/* A wake that FAILED while a composer watched (QA round 2, row 4
				   and Q2-2 on PR #4584). Its row was withdrawn, so the waking row
				   above is gone, but the failure is still the route's answer and a
				   late delivery (the failed wake's runtime booting after all, a
				   retry from another surface) must still take it down. Rebuilt
				   FAILED, so nothing re-reports it; an unconfirmed one keeps its
				   "missing" verdict, so a remount does not walk history again. */
				wakingCommand.current = {
					pid,
					commandId: envelope.command_id,
					text: envelope.text,
					sawLive: false,
					failed: true,
					startedAt: failedWake.startedAt,
					tailId: failedWake.tailId,
					confirm: failedWake.unconfirmed ? "missing" : undefined,
				};
			}
		}
		const waking = wakingCommand.current?.pid === pid ? wakingCommand.current : null;
		if (waking && projection.pid > 0 && projection.ended !== true) waking.sawLive = true;
		/* THE WAKE HAS SETTLED BY NOW, WHETHER OR NOT ANYONE SAW IT. The relay's
		   `wake_failed` marker rides ONE frame and is never stored, so a composer
		   that was unmounted (or whose stream was down) when it was published
		   never sees it, and a re-subscribed cold session serves only its pid-0
		   disk rebuild — the same frame a running wake shows. What bounds the
		   wait is the relay itself: the boot runs under `deadline_s =
		   PROMPT_WAKE_DEADLINE_S` and the task started before this receipt. Past
		   the bound, a frame with NO running owner and no row under the id means
		   the wake ended without delivering, i.e. it failed. A frame from a
		   running owner never trips this: the runtime is up (this wake or another
		   surface's) and its `command_id` dedupe owns the message from there. */
		const pastBound =
			waking !== null &&
			Date.now() - waking.startedAt >= WAKE_SETTLED_BOUND_MS &&
			(projection.pid === 0 || projection.ended === true);
		/* PAST THE BOUND, A MOVED TAIL STARTS A CONFIRMATION (review round 1, M1
		   on PR #4584; narrowed by R2-M1 below). The projection is the 80-row tail, so a wake that delivered and
		   then ran a long turn has pushed the user row out of it, and "no row
		   under the id" stopped meaning "not delivered". A failed wake writes
		   nothing to the journal, so a durable rebuild whose newest row is not
		   the one it showed when the wake was answered means the session wrote
		   after the wake started — something to check, not yet a delivery (see
		   the next block). Only consulted past the bound with no running
		   owner, i.e. once the wake has certainly settled: a live frame's
		   transient notice rows could move the tail mid-boot, and before the
		   bound the row's own arrival is the signal. Not the session list's
		   activity time or a turn counter: neither rides the pid-0 rebuild this
		   composer is served while the session is cold. */
		const hasMovedColdTail =
			waking !== null &&
			/* The baseline is only ever stamped from a durable rebuild; an ended
			   LIVE frame can end in a transient notice row no rebuild reproduces
			   (review round 2, R2-m1). */
			projection.pid === 0 &&
			waking.tailId !== undefined &&
			(projection.transcript?.length ?? 0) > 0 &&
			transcriptTailId(projection.transcript) !== waking.tailId;
		const movedPastBaseline = pastBound && hasMovedColdTail;
		/* A MOVED TAIL IS NOT PROOF OF DELIVERY (review round 2, R2-M1). Something
		   wrote, but it need not be our message: the failed wake's own runtime
		   booting late, the wake supervisor, another surface's prompt, or a
		   re-fold all move the newest id too. Treating that as delivered retired
		   the row, the envelope and the Retry, and the message was gone from the
		   phone. So the move only means "look": the command's own id is the proof,
		   in the tail (the projection check below) or in a bounded walk of older
		   history. Found settles as delivered; not found (or the walk errored)
		   is unconfirmed — the failed-send affordances with neutral copy. A
		   brand-new session's baseline is `""`, so its first row takes this path
		   as well. */
		const carriedInTail =
			waking !== null && projectionCarriesCommand(projection.transcript, waking.commandId);
		if (waking && movedPastBaseline && !carriedInTail && waking.confirm === undefined) {
			const tracker = waking;
			tracker.confirm = "checking";
			/* A pinned opener has no history before it, and `carriedInTail` has
			   already checked it. With `transcript_has_older` but no pin, the
			   current daemon can send a contiguous, user-headed 80-row tail:
			   skipping its head would spend one of our bounded older-row slots on
			   overlap. Keep the shape fallback only for legacy projections without
			   that signal, and don't change the transcript's own paging policy. */
			const tail = projection.transcript ?? [];
			const headPinned = projection.transcript_head_pinned ??
				(projection.transcript_has_older === true ? false : undefined);
			const oldest = firstHistoryCursor(tail, projectionHeadPinned(tail, headPinned));
			confirmAbort.current?.abort();
			const abort = new AbortController();
			confirmAbort.current = abort;
			void (async () => {
				let found = false;
				try {
					let before = oldest;
					for (let page = 0; page < WAKE_CONFIRM_HISTORY_PAGES && before; page++) {
						const { entries, has_more } = await getHistory(pid, before, WAKE_CONFIRM_PAGE_ROWS, { signal: abort.signal });
						if (projectionCarriesCommand(entries, tracker.commandId)) {
							found = true;
							break;
						}
						if (!has_more || entries.length === 0) break;
						before = entries[0].id;
					}
				} catch {
					/* Unreachable history is not evidence of delivery: unconfirmed. */
				}
				if (confirmAbort.current === abort) confirmAbort.current = null;
				if (abort.signal.aborted) {
					/* Unmounted: the remount runs its own walk. Still mounted (StrictMode's
					   dev re-run): start again rather than sit at "checking". */
					if (mounted.current && wakingCommand.current === tracker) {
						tracker.confirm = undefined;
						setWakeDeadlineTick((n) => n + 1);
					}
					return;
				}
				/* A newer tracker (a retry's) owns the outcome now. */
				if (wakingCommand.current !== tracker) return;
				tracker.confirm = found ? "found" : "missing";
				setWakeDeadlineTick((n) => n + 1);
			})();
		}
		const unconfirmed =
			waking !== null &&
			!waking.failed &&
			movedPastBaseline &&
			!carriedInTail &&
			waking.confirm === "missing";
		const wakeFailed =
			waking !== null &&
			!waking.failed &&
			!movedPastBaseline &&
			(projection.wake_failed === waking.commandId ||
				(waking.sawLive && projection.ended === true) ||
				pastBound);
		const outcome = settleWakingContinuation(
			pid,
			(commandId) =>
				projectionCarriesCommand(projection.transcript, commandId) ||
				(waking?.commandId === commandId && waking.confirm === "found"),
			wakeFailed || unconfirmed,
			waking?.commandId ?? null,
		);
		if (outcome === "delivered") {
			const deliveredReply = waking && acceptReply(waking.commandId);
			wakingCommand.current = null;
			forgetFailedWake(pid);
			/* A row the tail no longer carries is never retired by the projection
			   (`usePendingEchoes` filters on the tail), so a delivery read off the
			   moved tail takes it down here, or it would sit at the bottom. */
			/* A `found` verdict counts even when the bound no longer holds (review
			   round 3, R3-m1): another surface may have booted the session during
			   the walk, so `movedPastBaseline` is false, yet the row is still in
			   older history, not the tail, and nothing else would retire it. */
			if (waking && !carriedInTail && (movedPastBaseline || waking.confirm === "found")) {
				withdrawPendingEcho(pid, waking.commandId);
			}
			else if (waking) markPendingEchoWaking(pid, waking.commandId, false);
			/* Design round 1, D1 (QA round 3, Q1): the "still sending" line told
			   the user to wait for exactly this; leaving it up after the landing
			   kept them waiting on nothing. Same success line as a plain retry. */
			if (noticeRef.current === RETRY_WAKING_NOTICE) {
				setNoticeTone("success");
				setNotice(RETRY_ACK_NOTICE);
			}
			/* The envelope is cleared, so the retained-retry affordance a remount
			   restored for it is stale (M1 on PR #4584): a delivered message must
			   not keep offering "Retry earlier instruction". */
			setRetryEnvelope(null);
			if (!waking?.failed) {
				setErrorOccurrence((current) =>
					current.message === RETAINED_RETRY_ERROR ? { message: "" } : current,
				);
			}
			if (waking?.failed) {
				const failedCopy = messageRuntime.t("relay.health.ended_send_failed");
				setErrorOccurrence((current) =>
					current.message === failedCopy ||
					current.message === RETAINED_RETRY_ERROR ||
					current.message === UNCONFIRMED_WAKE_ERROR
						? { message: "" }
						: current,
				);
				/* Only the draft THIS failure handed back, untouched since: anything
				   the user typed over it is theirs. */
				if (!deliveredReply && textRef.current.trim() === waking.text.trim()) clearDraft();
			}
		} else if (outcome === "failed" && waking && (wakeFailed || unconfirmed)) {
			waking.failed = true;
			withdrawPendingEcho(pid, waking.commandId);
			recordFailedWake(pid, {
				commandId: waking.commandId,
				unconfirmed,
				startedAt: waking.startedAt,
				tailId: waking.tailId,
			});
			if (replyDelivery.current?.id !== waking.commandId && textRef.current.trim() === "") {
				draftProvenance.current = emptyProvenance();
				setText(waking.text);
				setCaret(null);
			}
			setRetryEnvelope(getPendingContinuation(pid));
			const occurrence = {
				message: unconfirmed ? UNCONFIRMED_WAKE_ERROR : messageRuntime.t("relay.health.ended_send_failed"),
			};
			setErrorOccurrence(occurrence);
			/* The retirement effect clears this one by identity when the row lands
			   after all (the tracker keeps a failed wake for exactly that). */
			setFailedSend({ commandId: waking.commandId, text: waking.text, occurrence });
		} else if (outcome === null) {
			/* Settled out from under the tracker (the envelope is gone): the row,
			   if any is left, no longer knows a wake is running. */
			if (waking) markPendingEchoWaking(pid, waking.commandId, false);
			wakingCommand.current = null;
			forgetFailedWake(pid);
		}
		/* A quiet cold stream may never re-enter this effect. Even a watched
		   failure needs the deadline callback if the cold seed already moved
		   and history still needs checking. Don't re-arm after the deadline or
		   a verdict, and leave the callback with the tracker that scheduled it. */
		const tracked = wakingCommand.current;
		if (tracked === null || tracked.pid !== pid ||
			(tracked.failed && (!hasMovedColdTail || tracked.confirm !== undefined))) {
			clearWakeDeadline();
			return;
		}
		armWakeDeadline(tracked);
	}, [
		pid, projection.transcript, projection.transcript_head_pinned, projection.transcript_has_older,
		projection.pid, projection.ended, projection.wake_failed, wakeDeadlineTick, rejoined, armWakeDeadline, clearWakeDeadline,
	]);

	/* AN ENVELOPE THE TRANSCRIPT ALREADY CARRIES IS SETTLED, WHOEVER RETAINED IT.
	   `settleWakingContinuation` retires one only for the id the composer holds a
	   waking tracker for, and this composer rebuilds that tracker only while a
	   held row still says `waking` — which a reload wipes, and which an ambiguous
	   504 (the send may have landed) never had. So a message the session had
	   already written kept its "may have been delivered" card, its Retry and a
	   blocked send; and the failure the catch handed back kept that body in the
	   composer under a sentence offering to retry a message the session already
	   wrote — one tap from a duplicate under a fresh id. The row under the
	   envelope's id IS that message (same UUID), so the envelope, its echo, the
	   failure copy and the body it handed back all come down here.
	   The failure's sentence is cleared by the OCCURRENCE this composer recorded
	   when it raised it, never by its copy: an unrelated alert that replaced it
	   must survive, and so must a draft typed since — only the exact body the
	   failure restored is the envelope's. */
	useEffect(() => {
		const envelope = retryEnvelope;
		const failure = failedSend;
		const pendingId = envelope?.command_id ?? failure?.commandId ?? null;
		if (pendingId === null) return;
		if (!projectionCarriesCommand(projection.transcript, pendingId)) return;
		if (envelope !== null) {
			clearPendingContinuation(pid);
			setRetryEnvelope(null);
			/* The painted echo is filtered on the tail (m4, deferred): the projection
			   carrying the row is what makes it a twin, so its own filter is left to it. */
			withdrawPendingEcho(pid, envelope.command_id);
		}
		const deliveredReply = acceptReply(pendingId);
		if (failure !== null) {
			setFailedSend(null);
			setErrorOccurrence((current) =>
				current === failure.occurrence ? { message: "" } : current,
			);
			if (!deliveredReply && textRef.current.trim() === failure.text.trim()) clearDraft();
		}
	}, [pid, projection.transcript, retryEnvelope, failedSend]);

	const addFiles = async (files: File[]) => {
		/* Nothing silent: a file that cannot be attached (not an image, or one
		   the browser cannot decode — e.g. a HEIC this browser lacks a decoder
		   for) is named in the composer's alert instead of vanishing. */
		const failed: string[] = [];
		if (files.some(f => f.type.startsWith("image/"))) prewarm.nonText();
		for (const f of files) {
			const img = await fileToImage(f);
			if (img) setImages((cur) => [...cur, img]);
			else failed.push(f.name || "file");
		}
		if (failed.length > 0) {
			setError(`Couldn't attach ${failed.join(", ")}. Only images the browser can open are supported — try a JPEG or PNG.`);
		}
	};

	/* The attach button's file picker. The pipeline is image-only today
	   (paste/drop already are), so the input scopes to images; a non-image
	   pick is ignored rather than sent as a broken base64 block. */
	const onPickFiles = (list: FileList | null) => {
		if (!list) return;
		void addFiles(Array.from(list));
		/* Reset so picking the SAME file twice still fires change. */
		if (fileInputRef.current) fileInputRef.current.value = "";
	};

	const removeImage = (preview: string) => {
		setImages((cur) => {
			const hit = cur.find((i) => i.preview === preview);
			if (hit) URL.revokeObjectURL(hit.preview);
			return cur.filter((i) => i.preview !== preview);
		});
	};

	/* ---- the dictation state machine -------------------------------------- */

	const releaseDictationTracks = () => {
		streamRef.current?.getTracks().forEach((track) => track.stop());
		streamRef.current = null;
	};

	const clearDictationTimers = () => {
		if (dictationTimerRef.current) {
			clearInterval(dictationTimerRef.current);
			dictationTimerRef.current = null;
		}
		if (dictationCapRef.current) {
			clearTimeout(dictationCapRef.current);
			dictationCapRef.current = null;
		}
		if (dictationRotateRef.current) {
			clearTimeout(dictationRotateRef.current);
			dictationRotateRef.current = null;
		}
	};

	const setStreamTracksEnabled = (enabled: boolean) => {
		streamRef.current?.getTracks().forEach((track) => {
			if ("enabled" in track) {
				try {
					track.enabled = enabled;
				} catch {
					/* Stubbed tracks in tests may be read-only. */
				}
			}
		});
	};

	/** Append a dictated chunk or take into the active draft (never auto-sends). */
	const appendDictatedText = (rawTranscript: string, path: string): string | null => {
		const previous = displayRef.current;
		const cleaned = rawTranscript.trim();
		const joined = joinDraft(previous, rawTranscript);
		if (cleaned === "" || joined === previous) return null;
		provenanceRef.current = noteDictation(provenanceRef.current, {
			start: joined.length - cleaned.length,
			end: joined.length,
			path,
		});
		revealAppendRef.current = true;
		// Keep refs synchronous so consecutive background chunks never clobber each other.
		displayRef.current = joined;
		if (reply) {
			reply.change(joined);
		} else {
			textRef.current = joined;
			setText(joined);
		}
		setCaret(null);
		return joined;
	};

	const recordSilenceSkipped = (res: {
		silence_skipped_secs?: number;
		silence_skipped_secs_total?: number;
		total_silence_skipped_secs?: number;
	}) => {
		const total =
			typeof res.silence_skipped_secs_total === "number" &&
			Number.isFinite(res.silence_skipped_secs_total) &&
			res.silence_skipped_secs_total >= 0
				? res.silence_skipped_secs_total
				: typeof res.total_silence_skipped_secs === "number" &&
					  Number.isFinite(res.total_silence_skipped_secs) &&
					  res.total_silence_skipped_secs >= 0
					? res.total_silence_skipped_secs
					: null;
		if (total !== null) {
			setSilenceSkippedSecs(total);
		} else if (
			typeof res.silence_skipped_secs === "number" &&
			Number.isFinite(res.silence_skipped_secs) &&
			res.silence_skipped_secs > 0
		) {
			setSilenceSkippedSecs((prev) => prev + res.silence_skipped_secs!);
		}
	};

	const waitForPendingSegmentStops = (take: SessionTake): Promise<void> => {
		if (take.pendingStops <= 0) return Promise.resolve();
		return new Promise((resolve) => {
			take.pendingStopWaiters.push(resolve);
		});
	};

	const noteSegmentStopped = (take: SessionTake) => {
		take.pendingStops = Math.max(0, take.pendingStops - 1);
		if (take.pendingStops === 0 && take.pendingStopWaiters.length > 0) {
			const waiters = take.pendingStopWaiters.splice(0);
			waiters.forEach((resolve) => resolve());
		}
	};

	/** The pending "Send recording" is over and NOTHING is sent: a failure, an
	    empty or edited-over transcript, a discarded take. The words, if any, are
	    already in the box as an ordinary dictation. */
	const endDictatedSend = () => {
		sendRecordingRef.current = null;
		setSendRecording((phase) => sendRecordingNext(phase, { type: "discarded" }));
	};

	/** Stop the in-flight dictation and DISCARD it: tracks released, timers
	    cleared, any in-flight result dropped when it lands. Idempotent, and
	    safe while the permission prompt is still up (the epoch refuses the
	    stream when it resolves). */
	const cancelDictation = () => {
		prewarm.cancel();
		dictationActiveRef.current = false;
		dictationEpochRef.current++;
		clearDictationTimers();
		/* A take thrown away sends nothing: the pending "Send recording" ends with it
		   (the status row's cancel, a typed send, an unmount), or slot B would hold
		   its busy face for good. */
		endDictatedSend();
		const activeSessionTake = sessionTakeRef.current;
		sessionTakeRef.current = null;
		if (activeSessionTake) {
			activeSessionTake.cancelled = true;
			activeSessionTake.controller.abort();
			const knownId = activeSessionTake.sessionId;
			if (knownId) {
				void cancelTranscriptionSession(knownId).catch(() => {});
			} else {
				void activeSessionTake.createPromise
					.then((createdId) => {
						if (createdId) void cancelTranscriptionSession(createdId).catch(() => {});
					})
					.catch(() => {});
			}
		}
		/* U5: a transcription in flight is cancelled for REAL — the abort reaches
		   the request, not just the UI. A no-op when nothing is in flight. */
		transcribeAbortRef.current?.abort();
		transcribeAbortRef.current = null;
		const recorder = recorderRef.current;
		recorderRef.current = null;
		if (recorder && recorder.state !== "inactive") {
			try {
				recorder.stop();
			} catch {
				/* Already stopping. */
			}
		}
		releaseDictationTracks();
		chunksRef.current = [];
		/* A cancel is a discard: the retained take goes with it. */
		lastTakeRef.current = null;
		setSessionModeActive(false);
		setSilenceSkippedSecs(0);
		setDictationFailure(null);
		setDictation("idle");
		setRecordSeconds(0);
		setDictationNotice(null);
		setDictationLiveAnnouncement("");
	};

	/** Drain queued chunks sequentially (chunk_index 0, 1, 2, ...) with up to 2
	    transient retries per chunk. Progressive transcript streaming appends
	    each voiced chunk into the draft without EVER auto-sending. */
	const drainSessionUploads = (take: SessionTake): Promise<void> => {
		if (take.drainPromise) return take.drainPromise;
		const run = async () => {
			take.draining = true;
			try {
				const sessionId = take.sessionId ?? (await take.createPromise);
				if (!sessionId || take.cancelled || take.fallbackToSingleShot || take.uploadHalted) return;
				while (take.uploadQueue.length > 0) {
					if (take.cancelled || take.fallbackToSingleShot || take.uploadHalted) return;
					const item = take.uploadQueue.shift()!;
					let response: Awaited<ReturnType<typeof appendTranscriptionSessionChunk>> | null = null;
					let lastErr: unknown = null;
					for (let attempt = 0; attempt <= SESSION_CHUNK_RETRY_DELAYS_MS.length; attempt++) {
						if (take.cancelled || take.controller.signal.aborted) return;
						try {
							response = await appendTranscriptionSessionChunk(sessionId, item.blob, {
								chunkIndex: item.index,
								idempotencyKey: item.idempotencyKey,
								chatSessionId: projection.session_id,
								signal: take.controller.signal,
							});
							lastErr = null;
							break;
						} catch (err) {
							if (take.cancelled || take.controller.signal.aborted) return;
							lastErr = err;
							const delayMs = SESSION_CHUNK_RETRY_DELAYS_MS[attempt];
							if (delayMs === undefined || !isTransientChunkError(err)) break;
							await abortableDelay(delayMs, take.controller.signal);
						}
					}
					if (take.cancelled || take.controller.signal.aborted) return;
					if (response !== null) {
						take.appendedChunkIndices.add(item.index);
						if (typeof response.chunk_index === "number") {
							take.appendedChunkIndices.add(response.chunk_index);
						}
						recordSilenceSkipped(response);
						const chunkText = (response.text ?? "").trim();
						if (chunkText !== "" && !response.skipped_silence) {
							const previousBeforeAppend = displayRef.current;
							const joined = appendDictatedText(
								chunkText,
								response.path || "provider_stt_radient",
							);
							if (joined !== null) {
								take.hadVoicedText = true;
								take.emittedTakeText = joinDraft(take.emittedTakeText, chunkText);
								// Keep Send recording's intact-draft baseline aligned with our own
								// progressive appends only if the user hasn't edited the draft.
								if (
									sendRecordingRef.current !== null &&
									take.sendRecordingExpectedDraft === previousBeforeAppend
								) {
									take.sendRecordingExpectedDraft = joined;
								}
							}
						}
						continue;
					}

					// Chunk upload failed after retries (or non-retryable refusal).
					take.hadChunkFailure = true;
					if (
						lastErr instanceof HttpError &&
						FATAL_SESSION_CHUNK_STATUSES.has(lastErr.status)
					) {
						// Fatal session refusal (quota, forbidden, closed, conflict, or expired 410):
						// stop recording cleanly while keeping everything already transcribed.
						clearDictationTimers();
						const activeRec = recorderRef.current;
						recorderRef.current = null;
						if (activeRec && activeRec.state !== "inactive") {
							try {
								activeRec.stop();
							} catch {
								/* Already stopping. */
							}
						}
						releaseDictationTracks();
						take.cancelled = true;
						take.uploadHalted = true;
						take.uploadQueue.length = 0;
						sessionTakeRef.current = null;
						dictationActiveRef.current = false;
						endDictatedSend();
						setSessionModeActive(false);
						setDictationNotice(null);
						setDictationLiveAnnouncement("");
						setDictationFailure(dictationFailureFor(lastErr, item.blob));
						setDictation("idle");
						setRecordSeconds(0);
						return;
					}
					// MAJOR-3: Never advance chunk_index past an uncommitted chunk into a
					// guaranteed 409 chunk_out_of_order crash. Halt further uploads on this
					// remote session, keep all appended text intact, pause cleanly if still
					// recording, and surface the live warning immediately.
					take.uploadHalted = true;
					take.uploadQueue.length = 0;
					setDictationNotice({ text: messageRuntime.t("relay.composer.dictation.chunk_failed") });
					setDictationLiveAnnouncement("Recording warning: a segment failed to transcribe");
					if (!take.completing && dictationRef.current === "recording") {
						clearDictationTimers();
						const activeRec = recorderRef.current;
						recorderRef.current = null;
						if (activeRec && activeRec.state !== "inactive") {
							take.pendingStops++;
							try {
								activeRec.stop();
							} catch {
								noteSegmentStopped(take);
							}
						}
						setStreamTracksEnabled(false);
						setDictation("paused");
					}
					return;
				}
			} finally {
				take.draining = false;
				take.drainPromise = null;
			}
		};
		take.drainPromise = run();
		return take.drainPromise;
	};

	/** Transcribe multiple intact container blobs sequentially during 501/404 fallback
	    so separate MP4/WebM headers are never concatenated into a corrupt blob. */
	const transcribeFallbackBlobs = async (blobs: Blob[], take: SessionTake) => {
		setDictationFailure(null);
		setDictation("transcribing");
		setDictationLiveAnnouncement("Transcribing audio");
		setRecordSeconds(0);
		const controller = new AbortController();
		transcribeAbortRef.current = controller;
		let anyAppended = false;
		let anyDegraded = false;
		try {
			for (const blob of blobs) {
				if (controller.signal.aborted || take.cancelled || take.epoch !== dictationEpochRef.current) {
					return;
				}
				let result: TranscribeAudioResult;
				try {
					result = await transcribeAudio(blob, {
						signal: controller.signal,
						sessionId: projection.session_id,
					});
				} catch (e) {
					if (controller.signal.aborted || take.cancelled || take.epoch !== dictationEpochRef.current) {
						return;
					}
					dictationActiveRef.current = false;
					endDictatedSend();
					const failure = dictationFailureFor(e, blob);
					if (!anyAppended) {
						lastTakeRef.current = blob;
						setDictationNotice(null);
						setDictationLiveAnnouncement("");
						setDictationFailure(failure);
					} else {
						setDictationNotice({ text: failure.message });
						setDictationLiveAnnouncement("Recording ended with transcription error");
					}
					setDictation("idle");
					setRecordSeconds(0);
					return;
				}
				if (controller.signal.aborted || take.cancelled || take.epoch !== dictationEpochRef.current) {
					return;
				}
				if (
					result.speaker_isolation?.degraded === true ||
					result.speaker_isolation?.outcome === "degraded_passthrough"
				) {
					anyDegraded = true;
				}
				const previousBeforeAppend = displayRef.current;
				const joined = appendDictatedText(result.text, result.path ?? "");
				if (joined !== null) {
					anyAppended = true;
					if (
						sendRecordingRef.current !== null &&
						take.sendRecordingExpectedDraft === previousBeforeAppend
					) {
						take.sendRecordingExpectedDraft = joined;
					}
				}
			}
		} finally {
			if (transcribeAbortRef.current === controller) transcribeAbortRef.current = null;
		}
		if (controller.signal.aborted || take.cancelled || take.epoch !== dictationEpochRef.current) {
			return;
		}
		dictationActiveRef.current = false;
		lastTakeRef.current = null;
		const pressed = sendRecordingRef.current;
		const currentDraft = displayRef.current;
		const dictatedSend =
			!anyDegraded &&
			pressed !== null &&
			anyAppended &&
			currentDraft.trim() !== "" &&
			take.sendRecordingExpectedDraft === currentDraft &&
			pressed.draft.images === imagesRef.current;
		if (dictatedSend && pressed) {
			pressed.expected = currentDraft;
			setSendRecording((phase) => sendRecordingNext(phase, { type: "transcript", usable: true }));
		} else {
			endDictatedSend();
			if (anyAppended && anyDegraded) {
				setDictationNotice({ text: DICTATION_DEGRADED, warning: true });
				setDictationLiveAnnouncement("");
			} else if (anyAppended) {
				setDictationNotice({ text: DICTATION_ADDED });
				setDictationLiveAnnouncement("Voice transcript added");
			} else {
				setDictationNotice({ text: DICTATION_EMPTY });
				setDictationLiveAnnouncement("No speech detected");
			}
		}
		setDictation("idle");
		setRecordSeconds(0);
	};

	/** Finalize a chunked session take after all segments have stopped:
	    handles 501/404 fallback seamlessly, drains pending chunks, calls
	    `/complete` for the trailing VAD flush, and honours explicit Send recording. */
	const finalizeSessionTake = async (take: SessionTake) => {
		await waitForPendingSegmentStops(take);
		if (take.cancelled || take.epoch !== dictationEpochRef.current) return;
		releaseDictationTracks();

		const sessionId = take.sessionId ?? (await take.createPromise);
		if (take.cancelled || take.epoch !== dictationEpochRef.current) return;

		if (take.fallbackToSingleShot) {
			const blobs = [
				...take.fallbackBlobs,
				...take.uploadQueue.splice(0).map((item) => item.blob),
			].filter((b) => b.size > 0);
			take.fallbackBlobs = [];
			sessionTakeRef.current = null;
			setSessionModeActive(false);
			if (blobs.length === 0) {
				dictationActiveRef.current = false;
				endDictatedSend();
				setDictation("idle");
				setRecordSeconds(0);
				return;
			}
			if (blobs.length === 1) {
				await transcribeTake(blobs[0]!);
				return;
			}
			await transcribeFallbackBlobs(blobs, take);
			return;
		}

		if (!sessionId) {
			const blobs = [
				...take.fallbackBlobs,
				...take.uploadQueue.splice(0).map((item) => item.blob),
			].filter((b) => b.size > 0);
			take.fallbackBlobs = [];
			// Never concatenate multiple container blobs; retain only when a single intact clip exists.
			const singleBlob = blobs.length === 1 ? blobs[0]! : new Blob([], { type: take.mimeType });
			sessionTakeRef.current = null;
			dictationActiveRef.current = false;
			endDictatedSend();
			setSessionModeActive(false);
			if (blobs.length === 1 && singleBlob.size > 0) lastTakeRef.current = singleBlob;
			const failure = dictationFailureFor(take.createError, singleBlob);
			setDictationNotice(null);
			setDictationLiveAnnouncement("");
			setDictationFailure({
				message: failure.message,
				retry: blobs.length === 1 ? failure.retry : false,
			});
			setDictation("idle");
			setRecordSeconds(0);
			return;
		}

		await drainSessionUploads(take);
		if (take.cancelled || take.epoch !== dictationEpochRef.current) return;

		let completeResult: Awaited<ReturnType<typeof completeTranscriptionSession>> | null = null;
		try {
			completeResult = await completeTranscriptionSession(sessionId, {
				chatSessionId: projection.session_id,
				signal: take.controller.signal,
			});
		} catch (err) {
			if (take.cancelled || take.controller.signal.aborted || take.epoch !== dictationEpochRef.current) {
				return;
			}
			sessionTakeRef.current = null;
			dictationActiveRef.current = false;
			endDictatedSend();
			setSessionModeActive(false);
			const failure = dictationFailureFor(err, new Blob([], { type: take.mimeType }));
			if (!take.hadVoicedText) {
				setDictationNotice(null);
				setDictationLiveAnnouncement("");
				setDictationFailure({ message: failure.message, retry: false });
			} else {
				// D2: Never tell the user to "Keep dictating" after recording has already stopped.
				setDictationNotice({ text: failure.message });
				setDictationLiveAnnouncement("Recording ended with transcription error");
			}
			setDictation("idle");
			setRecordSeconds(0);
			return;
		}
		if (take.cancelled || take.epoch !== dictationEpochRef.current) return;

		if (completeResult) {
			recordSilenceSkipped(completeResult);
			const flushText = extractCompleteSessionFlushText(
				completeResult,
				take.appendedChunkIndices,
				take.emittedTakeText,
			);
			if (flushText !== "") {
				const previousBeforeAppend = displayRef.current;
				const joined = appendDictatedText(
					flushText,
					completeResult.path || "provider_stt_radient",
				);
				if (joined !== null) {
					take.hadVoicedText = true;
					take.emittedTakeText = joinDraft(take.emittedTakeText, flushText);
					if (
						sendRecordingRef.current !== null &&
						take.sendRecordingExpectedDraft === previousBeforeAppend
					) {
						take.sendRecordingExpectedDraft = joined;
					}
				}
			}
		}

		sessionTakeRef.current = null;
		dictationActiveRef.current = false;
		setSessionModeActive(false);

		const pressed = sendRecordingRef.current;
		const currentDraft = displayRef.current;
		const dictatedSend =
			pressed !== null &&
			take.hadVoicedText &&
			currentDraft.trim() !== "" &&
			take.sendRecordingExpectedDraft === currentDraft &&
			pressed.draft.images === imagesRef.current;

		if (dictatedSend && pressed) {
			pressed.expected = currentDraft;
			setSendRecording((phase) => sendRecordingNext(phase, { type: "transcript", usable: true }));
		} else {
			endDictatedSend();
			if (take.hadVoicedText) {
				if (!take.hadChunkFailure) {
					setDictationNotice({ text: DICTATION_ADDED });
					setDictationLiveAnnouncement("Voice transcript added");
				} else {
					// D2: Post-stop idle notice must not tell the user to keep dictating.
					setDictationNotice({ text: DICTATION_ADDED });
					setDictationLiveAnnouncement("Voice transcript added");
				}
			} else if (!take.hadChunkFailure) {
				setDictationNotice({ text: DICTATION_EMPTY });
				setDictationLiveAnnouncement("No speech detected");
			} else {
				setDictationNotice({ text: DICTATION_FAILED });
				setDictationLiveAnnouncement("Recording ended with transcription error");
			}
		}
		setDictation("idle");
		setRecordSeconds(0);
	};

	/** Construct one segment MediaRecorder on the live MediaStream with its OWN
	    chunk array so rotating produces complete MP4/WebM containers with zero
	    cross-segment byte collision. */
	const spawnSessionSegmentRecorder = (stream: MediaStream, take: SessionTake): MediaRecorder => {
		const segChunks: Blob[] = [];
		const recorder = take.mimeType
			? new MediaRecorder(stream, { mimeType: take.mimeType })
			: new MediaRecorder(stream);
		recorder.ondataavailable = (event) => {
			if (take.cancelled || take.epoch !== dictationEpochRef.current) return;
			if (event.data && event.data.size > 0) segChunks.push(event.data);
		};
		recorder.onstop = () => {
			if (recorderRef.current === recorder) recorderRef.current = null;
			if (take.cancelled || take.epoch !== dictationEpochRef.current) {
				noteSegmentStopped(take);
				return;
			}
			const blob = new Blob(segChunks, { type: recorder.mimeType || take.mimeType });
			if (blob.size > 0) {
				if (take.fallbackToSingleShot) {
					take.fallbackBlobs.push(blob);
				} else if (!take.uploadHalted) {
					const idx = take.nextChunkIndex++;
					take.uploadQueue.push({
						index: idx,
						blob,
						idempotencyKey: `${take.takeId}-${idx}`,
					});
					void drainSessionUploads(take);
				}
			}
			noteSegmentStopped(take);
		};
		return recorder;
	};

	const rotateSessionSegmentNow = (take: SessionTake) => {
		if (
			take.cancelled ||
			take.completing ||
			take.fallbackToSingleShot ||
			take.epoch !== dictationEpochRef.current ||
			dictationRef.current !== "recording"
		) {
			return;
		}
		if (take.sessionId === null) {
			// Avoid splitting segment 0 before createTranscriptionSession settles so a
			// slow 501/404 fallback always yields a single intact container blob.
			void take.createPromise.then((id) => {
				if (id && !take.cancelled && !take.completing && dictationRef.current === "recording") {
					rotateSessionSegmentNow(take);
				}
			});
			return;
		}
		const oldRecorder = recorderRef.current;
		const stream = streamRef.current;
		if (!oldRecorder || oldRecorder.state === "inactive" || !stream) return;
		// Stop current segment to finalize its container headers, then immediately
		// start a fresh MediaRecorder on the SAME live MediaStream (tracks stay open).
		recorderRef.current = null;
		take.pendingStops++;
		try {
			oldRecorder.stop();
		} catch {
			noteSegmentStopped(take);
		}
		if (
			take.cancelled ||
			take.completing ||
			take.fallbackToSingleShot ||
			take.epoch !== dictationEpochRef.current ||
			dictationRef.current !== "recording"
		) {
			return;
		}
		try {
			const nextRecorder = spawnSessionSegmentRecorder(stream, take);
			nextRecorder.start();
			recorderRef.current = nextRecorder;
			armSessionRotation(take);
		} catch {
			// If rotation cannot spawn a fresh recorder, finish cleanly with what we have.
			stopDictation();
		}
	};

	const armSessionRotation = (take: SessionTake) => {
		if (dictationRotateRef.current) {
			clearTimeout(dictationRotateRef.current);
			dictationRotateRef.current = null;
		}
		dictationRotateRef.current = setTimeout(() => {
			dictationRotateRef.current = null;
			rotateSessionSegmentNow(take);
		}, take.chunkRotationMs);
	};

	/** Open a remote Radient transcription session for ``take`` (initial start or
	    fresh recovery session after a chunk-failure halt). */
	const beginRemoteTranscriptionSession = (take: SessionTake, idempotencyKey: string) => {
		take.createPromise = createTranscriptionSession({
			idempotencyKey,
			sessionId: projection.session_id,
			signal: take.controller.signal,
		})
			.then((res) => {
				if (take.cancelled || take.epoch !== dictationEpochRef.current) {
					if (res.session_id) {
						void cancelTranscriptionSession(res.session_id).catch(() => {});
					}
					return null;
				}
				take.sessionId = res.session_id;
				// Session is live: release pre-session fallback buffer to keep RAM flat over hours.
				take.fallbackBlobs = [];
				return res.session_id;
			})
			.catch((err) => {
				if (take.cancelled || take.controller.signal.aborted || take.epoch !== dictationEpochRef.current) {
					return null;
				}
				if (shouldFallbackFromSessionError(err)) {
					// Dark-flag (501) or older relay (404): seamlessly degrade to single-shot
					// on the ALREADY-OPEN recording stream with zero lost audio.
					take.fallbackToSingleShot = true;
					if (take.uploadQueue.length > 0) {
						take.fallbackBlobs.push(...take.uploadQueue.splice(0).map((item) => item.blob));
					}
					setSessionModeActive(false);
					if (dictationRotateRef.current) {
						clearTimeout(dictationRotateRef.current);
						dictationRotateRef.current = null;
					}
					if (dictationCapRef.current) {
						clearTimeout(dictationCapRef.current);
						dictationCapRef.current = null;
					}
					if (!take.completing) {
						if (dictationRef.current === "paused") {
							// User paused before 501 landed: transcribe what was already captured.
							stopDictation();
						} else {
							const remainingMs = Math.max(
								0,
								MAX_RECORDING_MS - (Date.now() - take.startedAtMs),
							);
							dictationCapRef.current = setTimeout(() => {
								if (sessionTakeRef.current === take) stopDictation();
							}, remainingMs);
						}
					}
					return null;
				}
				take.createError = err;
				if (!take.completing) {
					clearDictationTimers();
					const activeRec = recorderRef.current;
					recorderRef.current = null;
					if (activeRec && activeRec.state !== "inactive") {
						take.pendingStops++;
						try {
							activeRec.stop();
						} catch {
							noteSegmentStopped(take);
						}
					}
					void waitForPendingSegmentStops(take).then(() => {
						if (take.cancelled || take.epoch !== dictationEpochRef.current) return;
						releaseDictationTracks();
						const blobs = [
							...take.fallbackBlobs,
							...take.uploadQueue.map((q) => q.blob),
						].filter((b) => b.size > 0);
						const singleBlob =
							blobs.length === 1 ? blobs[0]! : new Blob([], { type: take.mimeType });
						sessionTakeRef.current = null;
						dictationActiveRef.current = false;
						endDictatedSend();
						setSessionModeActive(false);
						if (blobs.length === 1 && singleBlob.size > 0) lastTakeRef.current = singleBlob;
						const failure = dictationFailureFor(err, singleBlob);
						setDictationNotice(null);
						setDictationLiveAnnouncement("");
						setDictationFailure({
							message: failure.message,
							retry: blobs.length === 1 ? failure.retry : false,
						});
						setDictation("idle");
						setRecordSeconds(0);
					});
				}
				return null;
			});
	};

	const startDictation = async () => {
		/* The UI stays idle until capture actually starts. Let the FIRST tap own
		   the permission request; restarting it would throw away the faster grant. */
		if (dictationActiveRef.current || dictationRef.current !== "idle" || !micAvailable) return;
		/* A fresh take replaces a failed one: the retained blob is released, so a
		   Retry can never resend speech the user has already moved past. */
		lastTakeRef.current = null;
		setDictationFailure(null);
		setSilenceSkippedSecs(0);
		setError("");
		setNotice("");
		setDictationNotice(null);
		setDictationLiveAnnouncement("");
		const epoch = ++dictationEpochRef.current;
		dictationActiveRef.current = true;
		let stream: MediaStream;
		try {
			stream = await navigator.mediaDevices.getUserMedia({
				audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
			});
		} catch (e) {
			if (epoch !== dictationEpochRef.current) return;
			dictationActiveRef.current = false;
			setError(
				e instanceof DOMException && e.name === "NotAllowedError"
					? "Microphone access is blocked for this site. Allow it in your browser settings and try again."
					: "Couldn't start recording. Check your microphone and try again.",
			);
			return;
		}
		if (epoch !== dictationEpochRef.current) {
			/* A cancel (or a send) resolved while the permission prompt was up. */
			stream.getTracks().forEach((track) => track.stop());
			return;
		}

		const mimeType = pickRecorderMime((mime) => MediaRecorder.isTypeSupported(mime));
		const sttSessionsCap = capabilities?.stt_sessions;
		const useChunkedSession = sttSessionsCap?.available === true;

		if (useChunkedSession) {
			const takeId = randomTakeId();
			const controller = new AbortController();
			transcribeAbortRef.current = controller;
			const take: SessionTake = {
				epoch,
				takeId,
				mimeType,
				chunkRotationMs: resolveChunkRotationMs(sttSessionsCap?.chunk_rotation_s),
				startedAtMs: Date.now(),
				sessionId: null,
				createPromise: Promise.resolve(null),
				createError: null,
				fallbackToSingleShot: false,
				nextChunkIndex: 0,
				appendedChunkIndices: new Set<number>(),
				emittedTakeText: "",
				uploadQueue: [],
				fallbackBlobs: [],
				pendingStops: 0,
				pendingStopWaiters: [],
				draining: false,
				drainPromise: null,
				uploadHalted: false,
				completing: false,
				cancelled: false,
				hadVoicedText: false,
				hadChunkFailure: false,
				controller,
				sendRecordingExpectedDraft: null,
			};

			let recorder: MediaRecorder;
			try {
				recorder = spawnSessionSegmentRecorder(stream, take);
				recorder.start();
				streamRef.current = stream;
				recorderRef.current = recorder;
				sessionTakeRef.current = take;
			} catch {
				stream.getTracks().forEach((track) => track.stop());
				dictationActiveRef.current = false;
				transcribeAbortRef.current = null;
				setError("Couldn't start recording. Check your microphone and try again.");
				return;
			}

			setSessionModeActive(true);
			setRecordSeconds(0);
			setDictation("recording");
			setDictationLiveAnnouncement("Recording started");
			dictationTimerRef.current = setInterval(() => setRecordSeconds((s) => s + 1), 1000);
			armSessionRotation(take);
			dictationCapRef.current = setTimeout(() => {
				if (sessionTakeRef.current === take) stopDictation();
			}, MAX_SESSION_RECORDING_MS);

			beginRemoteTranscriptionSession(take, takeId);
			return;
		}

		// Legacy single-shot path (relays without `capabilities.stt_sessions.available === true`).
		let recorder: MediaRecorder;
		try {
			recorder = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream);
			chunksRef.current = [];
			/* A cancelled recorder can still deliver its final data and stop events
			   AFTER a retry has taken ownership of the refs. */
			recorder.ondataavailable = (event) => {
				if (recorderRef.current !== recorder) return;
				if (event.data && event.data.size > 0) chunksRef.current.push(event.data);
			};
			recorder.onstop = () => {
				if (recorderRef.current === recorder) void finishDictation(recorder);
			};
			/* start() itself can throw. Publish ownership only after it succeeds;
			   recorder events are delivered in subsequent tasks. */
			recorder.start(1000);
			streamRef.current = stream;
			recorderRef.current = recorder;
		} catch {
			stream.getTracks().forEach((track) => track.stop());
			dictationActiveRef.current = false;
			setError("Couldn't start recording. Check your microphone and try again.");
			return;
		}
		setRecordSeconds(0);
		setDictation("recording");
		setDictationLiveAnnouncement("Recording started");
		dictationTimerRef.current = setInterval(() => setRecordSeconds((s) => s + 1), 1000);
		/* The 120 s cap stops the recorder and TRANSCRIBES what it has — the cap
		   is a bound on the recording, not a discard. */
		dictationCapRef.current = setTimeout(() => {
			if (recorderRef.current === recorder) stopDictation();
		}, MAX_RECORDING_MS);
	};

	const pauseDictation = () => {
		const take = sessionTakeRef.current;
		if (!take || take.fallbackToSingleShot || take.completing || dictationRef.current !== "recording") {
			return;
		}
		clearDictationTimers();
		const recorder = recorderRef.current;
		recorderRef.current = null;
		if (recorder && recorder.state !== "inactive") {
			take.pendingStops++;
			try {
				recorder.stop();
			} catch {
				noteSegmentStopped(take);
			}
		}
		setStreamTracksEnabled(false);
		setDictation("paused");
		setDictationLiveAnnouncement("Recording paused");
		/* D4: Move focus to the persistent status row when Pause unmounts, never textarea. */
		dictationRowRef.current?.focus();
	};

	const resumeDictation = () => {
		const take = sessionTakeRef.current;
		const stream = streamRef.current;
		if (!take || take.fallbackToSingleShot || take.completing || dictationRef.current !== "paused" || !stream) {
			return;
		}
		if (take.uploadHalted) {
			// Recover cleanly onto a fresh remote session starting at chunk_index 0 so
			// resuming after an uncommitted chunk never triggers 409 chunk_out_of_order.
			const oldId = take.sessionId;
			if (oldId) void cancelTranscriptionSession(oldId).catch(() => {});
			take.takeId = randomTakeId();
			take.sessionId = null;
			take.nextChunkIndex = 0;
			take.appendedChunkIndices.clear();
			take.emittedTakeText = "";
			take.uploadQueue.length = 0;
			take.uploadHalted = false;
			setDictationNotice(null);
			beginRemoteTranscriptionSession(take, take.takeId);
		}
		setStreamTracksEnabled(true);
		try {
			const nextRecorder = spawnSessionSegmentRecorder(stream, take);
			nextRecorder.start();
			recorderRef.current = nextRecorder;
		} catch {
			setError("Couldn't start recording. Check your microphone and try again.");
			return;
		}
		setDictation("recording");
		setDictationLiveAnnouncement("Recording resumed");
		dictationRowRef.current?.focus();
		dictationTimerRef.current = setInterval(() => setRecordSeconds((s) => s + 1), 1000);
		armSessionRotation(take);
		const remainingCap = Math.max(1000, MAX_SESSION_RECORDING_MS - (Date.now() - take.startedAtMs));
		dictationCapRef.current = setTimeout(() => {
			if (sessionTakeRef.current === take) stopDictation();
		}, remainingCap);
	};

	const stopDictation = () => {
		const take = sessionTakeRef.current;
		if (take) {
			if (take.completing || take.cancelled) return;
			take.completing = true;
			clearDictationTimers();
			setDictation("transcribing");
			setDictationLiveAnnouncement("Transcribing audio");
			dictationRowRef.current?.focus();
			const recorder = recorderRef.current;
			recorderRef.current = null;
			if (recorder && recorder.state !== "inactive") {
				take.pendingStops++;
				try {
					recorder.stop();
				} catch {
					noteSegmentStopped(take);
				}
			}
			void finalizeSessionTake(take);
			return;
		}
		const recorder = recorderRef.current;
		if (!recorder || recorder.state === "inactive") return;
		clearDictationTimers();
		setDictation("transcribing");
		setDictationLiveAnnouncement("Transcribing audio");
		dictationRowRef.current?.focus();
		try {
			recorder.stop();
		} catch {
			/* Racing the cap timer's own stop. */
		}
	};

	/* ENTER DURING A TAKE IS "INSERT TRANSCRIPT", AS ON DESKTOP: stop the take,
	   transcribe it, put the words in the box, send nothing. It is a window-level
	   key (the mic or Cancel the user just tapped holds focus, not the box), claimed
	   only while a take is RECORDING: while it is transcribing there is no recorder
	   left to stop, and `dictation !== "recording"` leaves the key inert, so the take
	   in flight is neither discarded nor sent (the Send recording phase is also
	   transcribing, so its busy disc is covered by the same rule). A focused button
	   keeps its own native Enter (Cancel cancels, the Send recording disc sends the
	   take); Shift+Enter stays the box's newline, and an IME owns Enter while it
	   composes a candidate. */
	useEffect(() => {
		if (dictation !== "recording") return undefined;
		prewarm.nonText();
		const onKey = (event: KeyboardEvent) => {
			if (event.key !== "Enter" || event.shiftKey || event.isComposing) return;
			const target = event.target;
			if (target instanceof Element && target !== textareaRef.current && target.closest("button, a, input, select, textarea, summary, [role='dialog']")) return;
			event.preventDefault();
			stopDictation();
		};
		window.addEventListener("keydown", onKey);
		return () => window.removeEventListener("keydown", onKey);
		// eslint-disable-next-line react-hooks/exhaustive-deps -- `stopDictation` reads refs and stable setters only
	}, [dictation]);

	const finishDictation = async (recorder: MediaRecorder) => {
		clearDictationTimers();
		releaseDictationTracks();
		if (recorderRef.current === recorder) recorderRef.current = null;
		const chunks = chunksRef.current;
		chunksRef.current = [];
		if (chunks.length === 0) {
			dictationActiveRef.current = false;
			endDictatedSend();
			setDictation("idle");
			setRecordSeconds(0);
			return;
		}
		await transcribeTake(new Blob(chunks, { type: recorder.mimeType }));
	};

	/** Transcribe ONE complete take and put its words in the box.

	    The single path a fresh recording AND a Retry run: the blob is the only
	    input, so a retry resends the same bytes through the same append, the same
	    provenance note and the same completion notice. The per-request signal
	    stays aborted even if another press has already started a new take. */
	const transcribeTake = async (blob: Blob) => {
		setDictationFailure(null);
		setDictation("transcribing");
		setDictationLiveAnnouncement("Transcribing audio");
		setRecordSeconds(0);
		/* U5: the request is abortable, so the status row's own cancel reaches
		   the network rather than only hiding the wait. */
		const controller = new AbortController();
		transcribeAbortRef.current = controller;
		let result: TranscribeAudioResult;
		try {
			result = await transcribeAudio(blob, {
				signal: controller.signal,
				sessionId: projection.session_id,
			});
		} catch (e) {
			if (controller.signal.aborted) return;
			dictationActiveRef.current = false;
			endDictatedSend();
			/* KEEP THE TAKE: a refusal that answers the same way twice still gets
			   a Discard, and the transient classes get a Retry that resends these
			   exact bytes. The blob is released by success, Discard, a new take,
			   a cancel, a route change or unmount — never left to linger. */
			lastTakeRef.current = blob;
			setDictationNotice(null);
			setDictationLiveAnnouncement("");
			setDictationFailure(dictationFailureFor(e, blob));
			setDictation("idle");
			setRecordSeconds(0);
			return;
		} finally {
			/* Only THIS attempt's controller is unmounted; the cancel or a fresher
			   attempt may already own the ref. */
			if (transcribeAbortRef.current === controller) transcribeAbortRef.current = null;
		}
		/* A send (or unmount) may have cancelled while the request was out: the
		   result is DISCARDED — appending it after the draft moved out would be
		   a clobber by another name. */
		if (controller.signal.aborted) return;
		dictationActiveRef.current = false;
		/* The take is spent: the words are in the box, so there is nothing left
		   for a Retry to resend. */
		lastTakeRef.current = null;
		const previous = displayRef.current;
		const joined = joinDraft(previous, result.text);
		const cleaned = result.text.trim();
		const isDegraded =
			result.speaker_isolation?.degraded === true ||
			result.speaker_isolation?.outcome === "degraded_passthrough";
		/* A "Send recording" press sends ONLY when Voice Lock did not degrade
		   to unverified passthrough (S-1), the box is still what the press saw
		   (same text, same attachments), and the transcript has words. Degraded
		   passthrough speech stays in the draft box with a visible warning so
		   the user explicitly reviews it before sending. */
		const pressed = sendRecordingRef.current;
		const dictatedSend =
			!isDegraded &&
			pressed !== null &&
			cleaned !== "" &&
			dictatedDraftIntact(pressed.draft, { text: previous, images: imagesRef.current });
		if (cleaned !== "" && joined !== previous) {
			provenanceRef.current = noteDictation(provenanceRef.current, {
				start: joined.length - cleaned.length,
				end: joined.length,
				path: result.path ?? "",
			});
			/* U1: the [text] layout effect reveals the appended span after React
			   commits it — scroll, never focus. */
			revealAppendRef.current = true;
			displayRef.current = joined;
			if (reply) reply.change(joined);
			else {
				textRef.current = joined;
				setText(joined);
			}
			setCaret(null);
			if (dictatedSend && pressed) {
				pressed.expected = joined;
				setSendRecording((phase) => sendRecordingNext(phase, { type: "transcript", usable: true }));
			} else if (isDegraded) {
				setDictationNotice({ text: DICTATION_DEGRADED, warning: true });
				setDictationLiveAnnouncement("");
			} else {
				/* U3: a polite completion line, the announcement a screen reader was
				   missing; see the DICTATION_ADDED comment for the focus tradeoff. */
				setDictationNotice({ text: DICTATION_ADDED });
				setDictationLiveAnnouncement("Voice transcript added");
			}
		} else if (cleaned === "") {
			/* D2: silence (or a cut-off) is answered instead of the silent
			   return to idle the design review caught. */
			setDictationNotice({ text: DICTATION_EMPTY });
			setDictationLiveAnnouncement("No speech detected");
		}
		/* Empty, degraded, or the box changed under the wait: the words (if any)
		   stay in the box for the user to read, and nothing is sent. */
		if (!dictatedSend) endDictatedSend();
		setDictation("idle");
		setRecordSeconds(0);
	};

	/** Resend the retained take through the SAME path a fresh one uses.

	    It NEVER sends, even when the take came from a "Send recording" press:
	    the press is dropped first (`endDictatedSend`, idempotent), so a retry
	    after a failed send APPENDS the words and the user reviews them. A retry
	    of a failed send must not turn into the message they thought had failed. */
	const retryDictation = () => {
		const take = lastTakeRef.current;
		if (take === null || dictationRef.current !== "idle") return;
		dictationActiveRef.current = true;
		endDictatedSend();
		setDictationNotice(null);
		void transcribeTake(take);
		/* The Retry button unmounts with the failure row: hand focus to the status
		   row that outlives it, or the browser drops focus to <body> and a hardware
		   keyboard loses its place in the form. The row, not the field: focusing
		   the textarea here would raise the soft keyboard over the wait. */
		dictationRowRef.current?.focus();
	};

	/** Throw the failed take away. Quiet, like every other deliberate discard:
	    the user knows what they tapped, and the words are gone by design. */
	const discardDictationTake = () => {
		lastTakeRef.current = null;
		setDictationFailure(null);
		dictationActiveRef.current = false;
		setDictation("idle");
		setRecordSeconds(0);
	};

	/** "SEND RECORDING": stop the take, transcribe it and submit the words in one
	    press. Only the PRESS lives here; the send is the effect below, run against
	    the render in which the transcript is in the box. */
	const sendRecordingPress = () => {
		if (
			(dictationRef.current !== "recording" && dictationRef.current !== "paused") ||
			sendRecordingRef.current !== null
		) {
			return;
		}
		if (sending || retryPending || disabled) return;
		const take = sessionTakeRef.current;
		if (take) {
			if (take.completing || take.cancelled) return;
			sendRecordingRef.current = {
				draft: { text: textRef.current, images: imagesRef.current },
				expected: null,
			};
			take.sendRecordingExpectedDraft = displayRef.current;
			setSendRecording((phase) => sendRecordingNext(phase, { type: "press" }));
			stopDictation();
			return;
		}
		/* A recorder that is already stopping (the 120 s cap fired between the render
		   and this tap) has its own transcribe-and-insert in flight, and no `onstop`
		   is left to answer this press: entering the phase would hold slot B for
		   good. The take is inserted, not sent. */
		const recorder = recorderRef.current;
		if (!recorder || recorder.state === "inactive") return;
		sendRecordingRef.current = { draft: { text: textRef.current, images: imagesRef.current }, expected: null };
		setSendRecording((phase) => sendRecordingNext(phase, { type: "press" }));
		stopDictation();
	};

	/** Clear the draft AND its provenance window: a fresh message starts clean. */
	const clearDraft = () => {
		draftProvenance.current = emptyProvenance();
		setLongDraftExpanded(false);
		setText("");
		setCaret(null);
	};

	/** Classify one USER-driven draft change (typing, a slash fill): sticky
	    `sawTyping`, spans trimmed, reset when the draft empties. */
	const applyUserEdit = (value: string) => {
		const edit = computeEdit(displayRef.current, value);
		if (edit) provenanceRef.current = applyEdit(provenanceRef.current, edit);
		if (value.trim() === "") {
			provenanceRef.current = emptyProvenance();
			setLongDraftExpanded(false);
		}
	};

	/* A route change can reuse this composer. Cancel the old conversation's
	   permission prompt, live recorder, upload or retained take just as on unmount. */
	useEffect(() => {
		setLongDraftExpanded(false);
		return () => cancelDictation();
		// eslint-disable-next-line react-hooks/exhaustive-deps -- refs + stable setters only
	}, [pid]);

	// A microphone permission prompt or a late transcript belongs only to the
	// exact target that began it, even across dismissal and immediate reopening.
	const destination = reply?.target;
	useLayoutEffect(() => {
		if (dictationActiveRef.current || lastTakeRef.current) cancelDictation();
		if (destination?.mode === "text") textareaRef.current?.focus({ preventScroll: true });
	}, [destination]);
	useLayoutEffect(() => {
		replyProvenance.current = emptyProvenance();
		setLongDraftExpanded(false);
	}, [destination?.key]);
	useEffect(() => {
		replies?.setBusy(sending || retryPending || !!wakingCommand.current || dictation !== "idle" ||
			sendRecording !== "idle" || !!dictationFailure);
	});

	const send = async (raw: string, op?: "prompt" | "steer") => {
		const retryingReply = !!retryEnvelope && replyDelivery.current?.id === retryEnvelope.command_id;
		const inline = !!reply || retryingReply;
		if (inline && (editingField || replies?.blocked || dictation !== "idle" ||
			(!retryingReply && getPendingContinuation(pid)))) return;
		/* SEND CANCELS AN IN-FLIGHT DICTATION: tracks released and a result still
		   in the air discarded (aborted, U5). A transcript landing after this
		   message left the composer is a clobber by another name — the
		   transcript belongs to the NEXT message, and the next tap of the mic
		   starts one. THE DROP IS SAID (U2): a brief line in the status row,
		   because speech the user just gave otherwise vanishes with nothing said,
		   and send/steer is not a deliberate cancel. */
		setDictationNotice(null);
		setDictationLiveAnnouncement("");
		if (dictationActiveRef.current) {
			cancelDictation();
			setDictationNotice({ text: DICTATION_DISCARDED });
			setDictationLiveAnnouncement("Voice input discarded");
		}
		const trimmed = raw.trim();
		if ((!trimmed && (inline || images.length === 0) && !retryPending) || sending || disabled) return;
		const sameScope = capturePrivateScope();
		setSending(true);
		setError("");
		setNotice("");
		skipNoticeRef.current = false;
		/* The echo the prompt branch paints, held so the failure branch can take it
		   back down and hand the text over again. A HOLDER rather than a plain
		   local because the callback that fills it runs in a closure TS's
		   control-flow analysis cannot follow — a `let x: T | null = null` reads as
		   permanently `null` at the catch. `null` on every other route: a slash
		   command paints no row. */
		const submitted: { echo: { commandId: string; text: string } | null } = { echo: null };
		/* A refused COMMAND and a failed CONTINUATION need different words: the first
		   carries the runtime's own refusal sentence, the second is the retry copy. */
		// A retry targets the retained instruction, not a newer slash draft.
		const isSlash = !retryPending && !inline && isSlashDraft(raw, images.length);
		try {
			/* Slash input routes to the slash op rather than prompt — and only
			   when there is no attachment, since a "/…" caption with an image
			   is a prompt, not a command. */
			if (isSlash) {
				const space = trimmed.indexOf(" ");
				const command =
					space === -1 ? trimmed.slice(1) : trimmed.slice(1, space);
				const args = space === -1 ? "" : trimmed.slice(space + 1);
				if (command === "usage" && !args) {
					setUsageOpen(true);
					setText("");
					setCaret(null);
					return;
				}
				/* THE ROUTED OP, not `slash`. `slash` is the owner's off-terminal subset
				   (`/goal`, `/compact`) and refuses every other word with "terminal-only
				   here"; `slash_result` is the seam the runtime's dispatcher answers for
				   everything the sheet offers (the daemon builds that catalogue from the
				   same scope table, so the two cannot disagree), and the one the gate
				   sheet already uses. Plain `sendCommand`, not the proof variant: only
				   `/approvals auto|off|yolo` is authority-increasing, and its signed path
				   lives in the gate sheet — typed here it is REFUSED with the runtime's own
				   sentence, which `humanizeGateError` carries to the alert below. */
				const receipt = await sendCommand(pid, {
					op: "slash_result",
					command,
					args,
					images: [],
				});
				/* THE DRAFT IS KEPT WHEN THE RUNTIME REFUSED THE ARGUMENT (UX round 1,
				   U3). `/model nonexistent` answers 200 with "usage: /model <provider>/
				   <model-id>" — the command ran and declined — and clearing the field
				   there cost the reader the whole line to fix one word, while the 422
				   path keeps it. One rule, both paths: keep what the user typed until
				   the command actually did something. */
				if (!receipt.refused) clearDraft();
				/* What the command DID, in the runtime's words — a run that says nothing
				   reads as a dead tap. */
				setNotice(receipt.detail);
				setNoticeTone(receipt.tone === "success" ? "success" : "neutral");
				return;
			} else {
				const chosen =
					op ?? (projection.streaming ? "steer" : "prompt");
				const payloadImages = !inline && images.length
					? images.map(({ data_b64, mime_type }) => ({ data_b64, mime_type }))
					: undefined;
				/* A retry's operation belongs to the immutable envelope. Streaming may
				   change between admission and acknowledgement, so neither transport nor
				   correlation may derive prompt/steer from the current repaint. */
				const submittedEnvelope = retryEnvelope ?? {
					op: chosen,
					text: trimmed,
					images: payloadImages,
				};
				/* The busy-send delivery mode is pinned into the envelope for a FRESH
				   send only (a retained retry replays its stored mode, never the
				   composer's current preference). `deliveryForSend` keeps `steer`,
				   idle and unsupported sends byte-identical to the legacy frame. */
				const deliveryPin = deliveryForSend(delivery, projection.streaming, busyDeliverySupported(capabilities));
				/* A new attempt supersedes any failure this route last reported: from
				   here the receipt (or this send's own error) is the answer. */
				forgetFailedWake(pid);
				setFailedSend(null);
				const receipt = await submitContinuation(
					pid,
					submittedEnvelope.op,
					trimmed,
					payloadImages,
					/* The annotation is consulted only for a FRESH send (a retry replays
					   the stored envelope's own bytes, annotation included). */
					{ ...annotationForSend(provenanceRef.current), ...(deliveryPin && deliveryPin !== "steer" ? { delivery: deliveryPin } : {}) },
					/* The user's message leaves the composer HERE, into a row of its own,
					   before the daemon has answered — the whole point of the optimistic
					   path. It is painted under the ENVELOPE's id rather than a fresh one,
					   because that id is also the id the session will write the real row
					   under, which is what reconciles the two. */
					(envelope) => {
						if (reply) replyDelivery.current = { id: envelope.command_id, accepted: reply.accepted };
						/* A retry of an envelope the session already wrote paints nothing:
						   the projection owns that row and a second one under the same id is
						   the duplicate this reconciliation exists to prevent. Defensive
						   today — the retirement effect retires a carried envelope before its
						   Retry is on screen (m2) — but it makes the paint rule total at the
						   one moment the id is issued, which is what the next caller needs. */
						if (projectionCarriesCommand(projection.transcript, envelope.command_id)) return;
						registerPendingEcho(pid, {
							commandId: envelope.command_id,
							text: envelope.text,
							imageCount: envelope.images?.length ?? 0,
							/* Previews from the ENVELOPE's own bytes, so the row paints what the
							   session will write on its first frame — and a retried envelope with no
							   composer thumbnail any more previews the same. */
							attachments: envelope.images
								?.map(pendingEchoAttachment)
								.filter((item): item is PendingEchoAttachment => item !== null),
							/* The envelope's op, not the local `chosen`: they agree today, and the
							   envelope is the immutable identity the row is painted for. */
							op: envelope.op,
							accepted: false,
						});
						submitted.echo = { commandId: envelope.command_id, text: envelope.text };
						/* The draft leaves the composer only when the envelope IS the body it
						   holds. A retry replays the RETAINED envelope, whose body can differ
						   from a draft typed since — the exact case `RETRY_ACK_NOTICE` exists
						   for — and clearing the composer there would discard that draft, the
						   loss `action_stop` forbids. */
						if (
							!inline && envelope.text === trimmed &&
							(JSON.stringify(envelope.images) === JSON.stringify(payloadImages) ||
								// Rejoined photos live behind Retry, not in the new thumbnail strip.
								(!payloadImages && wasRefused(pid, envelope.command_id)))
						) {
							clearDraft();
						}
					},
					/* The expansion request rides the FRESH envelope only (a retry
					   replays the stored body's own flag). Gated on the capability
					   AND on a `$`: a message without one asks the relay for nothing,
					   and an older relay never sees a flag it would drop. */
					!inline && skillCapability && trimmed.includes("$"),
					// The unmounted screen can't hand a refused caption/photo back
					// to its draft. Keep it separately for an explicit retry.
					() => !mounted.current || errorRoute.current !== pid,
				);
				if (!sameScope()) return;
				setRetryEnvelope(null);
				if (receipt.waking) {
					/* A COLD PROMPT THE RELAY IS STILL WAKING A RUNTIME FOR: not admitted
					   yet, so the row keeps saying it is going out and the envelope stays
					   retained until the stream settles it (the effect on
					   `wakingCommand` below). The draft already moved into the row. */
					/* `sawLive` starts false whatever the screen shows: the frame on screen
					   predates this boot, and only a running owner's frame AFTER the answer
					   makes a later `ended` this boot's end (the settle effect). A retry
					   that joins the same wake keeps what the stream already showed. */
					const prior = wakingCommand.current;
					/* M1's baseline, only from a durable rebuild: a live frame can end in
					   a transient notice row whose id no rebuild reproduces. */
					const coldTail = projection.pid === 0 ? transcriptTailId(projection.transcript) : undefined;
					const joined =
						prior !== null &&
						prior.pid === pid &&
						prior.commandId === receipt.envelope.command_id &&
						!prior.failed
							? prior
							: null;
					wakingCommand.current = {
						pid,
						commandId: receipt.envelope.command_id,
						text: receipt.envelope.text,
						sawLive: joined?.sawLive ?? false,
						failed: false,
						/* EVERY `waking` answer restarts the clock (m1 on PR #4584), a
						   joining one too: "joined" means same id and not failed, not
						   same relay task. A retry after a failure nobody saw starts a
						   new task with a fresh deadline, and the latest receipt is the
						   conservative bound for either. */
						startedAt: Date.now(),
						/* The baseline stays the FIRST answer's (see `tailId`). */
						tailId: joined ? joined.tailId : coldTail,
					};
					/* The row says the session is booting, not just "sending…" (D2). */
					markPendingEchoWaking(pid, receipt.envelope.command_id, true, wakingCommand.current.tailId);
					/* A retry replaces the old timer even when the stream sends no
					   subsequent frame (R5-M1 on PR #4584). */
					armWakeDeadline(wakingCommand.current);
					/* A NEW draft that rode along (R2-2): the send replayed the retained
					   earlier instruction, which is still waking, and the composer kept
					   what the user just typed. Say so — the tap otherwise looked dead. */
					if (inline) {
						reply?.close();
						return;
					}
					const draft = textRef.current.trim();
					if (draft !== "" && draft !== receipt.envelope.text.trim()) {
						setNoticeTone("neutral");
						setNotice(RETRY_WAKING_NOTICE);
					}
					return;
				}
				/* The session admitted this command — the receipt IS that fact, and it is
				   what lets the row stop saying it is still going out. A no-op when the
				   projection already answered the echo, or when none was painted. */
				markPendingEchoAccepted(pid, receipt.envelope.command_id);
				// The old hook still writes through to localStorage after unmount.
				if (!mounted.current || errorRoute.current !== pid) return;
				if (acceptReply(receipt.envelope.command_id)) return;
				const currentPayloadImages = imagesRef.current.length
					? imagesRef.current.map(({ data_b64, mime_type }) => ({ data_b64, mime_type }))
					: undefined;
				const acknowledgedCurrentDraft =
					receipt.envelope.op === submittedEnvelope.op &&
					/* An EMPTY composer is covered by any acknowledgement — there is nothing
					   left in it for the ACK to be behind. That is the ordinary path now, the
					   send having moved the draft into its own row; the comparison is what is
					   left of the original predicate and it still catches the case it was
					   written for, a message typed while this one was in flight. */
					(textRef.current.trim() === "" ||
						receipt.envelope.text === textRef.current.trim()) &&
					JSON.stringify(receipt.envelope.images) === JSON.stringify(currentPayloadImages);
				if (acknowledgedCurrentDraft) {
					imagesRef.current.forEach((i) => URL.revokeObjectURL(i.preview));
					setImages([]);
					clearDraft();
				} else {
					/* The acknowledged envelope covers the submission, but NOT everything
					   the user is looking at: they started another message while this one was
					   in flight, or attached something to it. Keep that as the next command
					   rather than presenting an idempotent ACK as delivery of content the
					   owner never received. This is a positive outcome, so it renders in the
					   success notice, not the danger alert (D11). The pending row stays up
					   either way — it is a row the session genuinely owes. The tone is
					   set, not inherited: the waking branch's neutral line may precede it. */
					setNoticeTone("success");
					setNotice(RETRY_ACK_NOTICE);
				}
				/* A skill the relay could not attach is SAID (SKM-D4): the message
				   did send, and a silent skip would read as an invocation that ran
				   when nothing was attached. One keyed line, neutral rather than
				   success — it reports what did not happen. Last write wins on
				   purpose: this fact changes what the message the user just sent
				   CONTAINS, where the retry acknowledgement is about their next
				   draft. */
				const skippedSkills = receipt.skills?.skipped ?? [];
				if (skippedSkills.length > 0) {
					setNoticeTone("neutral");
					/* Marked so the next draft's first keystroke clears it (U5). */
					skipNoticeRef.current = true;
					setNotice(
						messageRuntime.t("relay.skills.skipped", {
							names: skippedSkills.map((name) => isolate(`$${name}`)).join(", "),
							count: skippedSkills.length,
						}),
					);
				}
				return;
			}
			clearDraft();
		} catch (failure) {
			if (!sameScope()) return;
			if (isSlash) {
				/* The runtime's refusal (a bad argument, `/approvals auto` without a
				   signature) is the answer — the daemon sends it as a 422 whose message is its
				   own sentence; anything else (a dropped connection) gets the one retry
				   line, never the raw fetch string. The draft stays so it can be
				   corrected. There is no envelope, echo or retry to unwind here. */
				setError(
					failure instanceof HttpError && failure.status === 422 ? failure.message : SLASH_ERROR,
				);
				return;
			}
			/* Previous conversations can fail at every layer between fetch and
			   provider construction. Those mechanics are intentionally invisible:
			   retain the exact draft, images, and command id for a safe retry while
			   giving every failure one actionable, USER-facing product message.
			   The raw fetch string ("Load failed") must never surface — that was
			   the developer-worded first impression of U3. Every non-streaming
			   send, tui-originated or daemon, reads as "couldn't send/continue";
			   only a live steer uses the steer copy.

			   The pending row comes DOWN with it. A row left standing would be a
			   message the user believes went — the phantom this path exists to
			   refuse — and the composer's alert below is the honest state from here:
			   it names the failure and offers the retry under the SAME envelope id,
			   which is also what keeps an ambiguous 408/502/504 from being reported as
			   a refusal. The text goes back with it, because the submit moved it out
			   of the composer and this is the only copy the user has left. */
			if (submitted.echo) withdrawPendingEcho(pid, submitted.echo.commandId);
			if (!mounted.current || errorRoute.current !== pid) {
				if (!inline && submitted.echo && !getDraft(pid)) setDraft(pid, submitted.echo.text);
				return;
			}
			/* Only into an empty composer, on the same reading the acknowledgement
			   uses: text the user has typed since is theirs, and the retained envelope
			   behind the retry button still carries the body this submit sent. */
			if (!inline && submitted.echo && textRef.current.trim() === "") {
				/* A restored draft opens a FRESH provenance window: the retained
				   envelope behind the retry button still carries the failed send's own
				   annotation, which is what a retry replays. */
				provenanceRef.current = emptyProvenance();
				setText(submitted.echo.text);
				setCaret(null);
			}
			const retained = getPendingContinuation(pid);
			if (inline && retained) reply?.close();
			if (inline && !retained) replyDelivery.current = null;
			setRetryEnvelope(retained);
			const message =
				/* A 400 that names the delivery modes is a REFUSAL with a remedy,
				   rendered verbatim rather than swallowed as a generic retry line:
				   the relay could not honour queue/both for this owner, and the
				   user must see that sentence. Any other 400 keeps the generic
				   copy below. Keyed on status + message shape so no mode string
				   is special-cased. */
				failure instanceof HttpError && failure.status === 400 && failure.message.includes("delivery")
					? failure.message
					: /* A skill set over the relay's body budget is a REFUSAL WITH A REMEDY,
				   not a transient failure: retrying the same draft is refused again,
				   so the one retry sentence pointed at an action that cannot work and
				   hid the cause (UX review U6). Keyed on the wire's typed code, so the
				   sentence survives the relay rewording its own prose. */
				failure instanceof HttpError && failure.code === "skills_too_large"
					? messageRuntime.t("relay.skills.too_large")
					: ended
						/* U15's other half (UX round 1, U20; issue #1875): on an ENDED
						   session `Try again.` is not the whole story. A send to an ended
						   session is itself resume-then-send (the daemon wakes a host for
						   a prompt with no live entry), so a send that FAILED here means
						   that wake failed, and the honest remedies are the two that
						   exist: send again under the same envelope, or Resume. #3008
						   review U5: Resume now lives behind the header's "Ended" control
						   (and the ⋮ menu) — the sessions list never offered it. Keyed,
						   unlike its neighbours, because it is new copy. (The composer is
						   NOT disabled for an ended session: sending is a real way back.) */
						? messageRuntime.t("relay.health.ended_send_failed")
						: projection.streaming
							? STEER_ERROR
							: CONTINUATION_ERROR;
			/* WHICH failure this is, not which copy: the occurrence is recorded
			   with the id it submitted, so the row that proves delivery clears
			   this exact sentence and the draft it handed back — an unrelated
			   alert of any wording, and text typed since, stay. P3's retry has no
			   card left by then; the record is what still ties the catch to its row. */
			const occurrence = { message };
			setErrorOccurrence(occurrence);
			setFailedSend(
				submitted.echo === null
					? null
					: { commandId: submitted.echo.commandId, text: submitted.echo.text, occurrence },
			);
		} finally {
			setSending(false);
		}
	};

	/* Both Stop positions use the same latch. If the primary role flips while
	   the abort is pending, the other position still shows Stopping and cannot
	   send a second abort. Stop never edits the draft or the current take. */
	const abort = async () => {
		const failure = await stopTurn(pid);
		if (failure !== null) setError(failure);
	};

	/* THE SEND HALF OF "SEND RECORDING", run against the render in which the
	   transcript is in the box (the handlers' closures are older). It sends only the
	   text this press produced, never a slash command (a transcript that starts
	   with "/" stays in the box for the user to read), and not while another send
	   or a pending retry owns the composer. Every refusal ends the phase and leaves
	   the words in the box. `submitting` holds slot B inert until the send settles,
	   so the disc cannot flip to Stop under the finger. */
	useEffect(() => {
		if (sendRecording === "ready-to-submit") {
			const pending = sendRecordingRef.current;
			sendRecordingRef.current = null;
			const entered =
				pending !== null &&
				pending.expected !== null &&
				text === pending.expected &&
				images === pending.draft.images &&
				!sending &&
				!retryPending &&
				!disabled &&
				!isSlashDraft(text, images.length);
			if (entered) void send(text);
			else setDictationNotice({ text: DICTATION_ADDED });
			setSendRecording((phase) => sendRecordingNext(phase, { type: "checked", entered }));
			return;
		}
		if (sendRecording === "submitting" && !sending) {
			setSendRecording((phase) => sendRecordingNext(phase, { type: "settled", sending: false }));
		}
		// eslint-disable-next-line react-hooks/exhaustive-deps -- `send` is this render's; the phase is the trigger
	}, [sendRecording, sending, text, images]);

	const onChange = (value: string, caretAt: number | null) => {
		applyUserEdit(value);
		if (reply) {
			reply.change(value);
			setDictationNotice(null);
			return;
		}
		setText(value);
		prewarm.edit();
		/* Every keystroke re-decides the tray, composing or not: `selectionStart`
		   is the caret the user sees, which is the caret the parse needs (M1). */
		setCaret(caretAt);
		/* An edit is a fresh gesture: a tray the user dismissed, or that a restored
		   draft never opened, is allowed back the moment they type (U1/U2) — and
		   the edit invalidates the parse the dismissal recorded, because the
		   text it was taken from no longer exists. */
		closedAtRef.current = null;
		setSkillDismissed(false);
		/* The skipped-skill receipt described the message that was SENT. The moment
		   the user starts another one it reads as a statement about the new draft,
		   so it goes (U5). */
		if (skipNoticeRef.current) {
			skipNoticeRef.current = false;
			setNotice("");
		}
		/* Typing is the next action: a lingering dictation outcome line is done
		   being useful. */
		setDictationNotice(null);
	};

	/* The sheet ALSO watches the value, because driver/IME paths set it without
	   an onChange. The only piece of retained state is the DISMISSAL: a draft
	   that stops being a slash draft at all (emptied, or the slash deleted)
	   clears it, and so does a bare `/` — while within one slash draft, closing
	   the sheet (Escape, scrim, ✕, a pick, the filter's space hand-off) keeps
	   it closed (U5).

	   THE BARE SLASH IS A FRESH QUERY (batch 2, agent review MINOR 2). The
	   dismissal used to outlive the draft's own token: after a pick or Escape
	   on `/delete`, backspacing `/delete` → `/` left the sheet shut, so wanting
	   a different command meant deleting the slash itself. Deciding this
	   together with U13 settled it: the space hand-off parks arguments in the
	   composer for the CURRENT command, and the moment that draft returns to
	   just `/` the reader is starting over — which is what typing `/` fresh
	   does. Mid-token drafts stay dismissed (the strict half U5 pinned). */
	useEffect(() => {
		const q = slashQuery(text);
		if (q === null || q === "") setSlashDismissed(false);
	}, [text]);


	const onSlashPick = (fill: string, submit: boolean) => {
		applyUserEdit(fill);
		setText(fill);
		setCaret(null);
		/* The pick CLOSES the sheet for this draft: an argument-taking command
		   lands mid-edit ("/rename ") and the sheet must not come back while the
		   arguments are typed (U5). */
		setSlashDismissed(true);
		if (submit) {
			void send(fill);
		} else {
			textareaRef.current?.focus();
		}
	};

	/* U13 (batch 2): a space typed while the FILTER has focus hands the composed
	   line back to the composer. The filter holds the command as typed
	   (`delete`), so the composed draft is `/` + that value including the space
	   the reader just typed; focus returns to the field they will keep typing
	   in, and the dismissal covers the backspace that removes the space again
	   (no mid-edit re-open) until the draft is a bare `/`. */
	const onSlashSpace = (value: string) => {
		const composed = `/${value}`;
		applyUserEdit(composed);
		setText(composed);
		setCaret(null);
		setSlashDismissed(true);
		textareaRef.current?.focus();
	};

	/** Accept one skill row: replace ONLY the token's span (SKM-D5, the TUI's
	    `_skill_span_replacement` arithmetic), then let the [text] layout effect
	    put the caret one cell past the separator. */
	const onSkillPick = (name: string) => {
		if (!activeSkillToken) return;
		const next = skillSpanReplacement(text, activeSkillToken, name);
		applyUserEdit(next.text);
		setText(next.text);
		pendingCaretRef.current = next.caret;
		setCaretTick((tick) => tick + 1);
	};

	/* Arrow keys BETWEEN the rows (UX round 3 U7, agent review M3), handled at
	   the composer so `SkillTray` stays a pure list. A row is a real button:
	   Enter and Space are its NATIVE activation and arrive in `onClick` with
	   `detail === 0`, so no key is duplicated here. ArrowUp at the first row
	   goes back to the field — the list must not be a keyboard dead end. */
	const onTrayKeyDown = (event: ReactKeyboardEvent<HTMLDivElement>) => {
		if (event.key !== "ArrowDown" && event.key !== "ArrowUp") return;
		if (event.nativeEvent.isComposing) return;
		/* Only a BARE arrow: with Shift it extends a selection, and with
		   Alt/Ctrl/Meta it moves by word or paragraph — gestures the field (or
		   the row) still owns. */
		if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
		const target = event.target;
		if (!(target instanceof Element)) return;
		const row = target.closest("[data-skill-tray] button");
		if (!row) return;
		const rows = trayRows();
		const at = rows.indexOf(row as HTMLButtonElement);
		if (at < 0) return;
		event.preventDefault();
		const next = event.key === "ArrowDown" ? rows[at + 1] : rows[at - 1];
		if (next) next.focus();
		else if (event.key === "ArrowUp") textareaRef.current?.focus();
	};

	/* `display: contents` is load-bearing, not decoration: the tray has to be a
	   SIBLING of the composer card (a picker above the field) while this
	   component stays one element in its parent's flex column, and re-indenting
	   the whole card behind a fragment would bury every future diff. The wrapper
	   itself paints nothing and has no layout box. */
	/* SLOT A: the voice mic, the same 44 px round control as every other disc. Drawn
	   iff the daemon advertised a path that can run AND this browser can record
	   (`micSlot`); `sending`/`retryPending` do NOT disable it, the draft stays
	   editable while a send is in flight. It is never guarded: dictation is never
	   refused or greyed (a mic that is held back is a mic that reads as broken). */
	const micButton = micAvailable ? (
	<button
		type="button"
		onClick={() => {
			if (dictationRef.current === "recording" || dictationRef.current === "paused") stopDictation();
			else if (dictationRef.current === "idle") void startDictation();
		}}
		disabled={dictation === "transcribing" || reviewing || (!!reply && sending)}
		aria-label={
			dictation === "recording" || dictation === "paused"
				? "stop and transcribe"
				: dictation === "transcribing"
					? "transcribing"
					: "start voice input"
		}
		className={cn(
			"flex size-11 shrink-0 items-center justify-center rounded-full active:bg-elevated disabled:opacity-50",
			dictation === "recording"
				? "bg-danger-wash text-danger"
				: dictation === "paused"
					? "border border-control bg-sunken text-ink-muted"
					: "text-ink-muted",
		)}
	>
		{dictation === "transcribing" ? (
			<span aria-hidden className="text-meta">…</span>
		) : (
			<svg width="18" height="18" viewBox="0 0 24 24" fill={dictation === "recording" ? "currentColor" : "none"} stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
				<path d="M12 1a3 3 0 0 0-3 3v8a3 3 0 0 0 6 0V4a3 3 0 0 0-3-3z" />
				<path d="M19 10v2a7 7 0 0 1-14 0v-2" />
				<line x1="12" y1="19" x2="12" y2="22" />
			</svg>
		)}
	</button>
				) : null;

	return (
		<div className="contents" ref={trayRootRef} onKeyDown={onTrayKeyDown}>
			{/* The `$skill` list, in the above-composer region with the slot's own
			    numbers (see skill-tray.tsx for why it is not inside the slot's
			    scroller). Rendered by the composer because the draft, the caret and
			    the insert all live here; the tray is a pure list. */}
			{skillTrayOpen ? (
				<SkillTray
					rows={skillRows}
					onPick={onSkillPick}
					/* TWO ROWS WHEN ANYTHING ABOVE THE COMPOSER DRAWS (design D5,
					   QA round 4 Q-R4-1). `blockingPending` alone answered "no card"
					   for a queued ask the runtime also mirrors into `pending` —
					   correct as far as it goes, except that same state draws the
					   32 px dock in the slot. The cap therefore reads the ONE
					   predicate for "the slot has something in it": the blocking
					   card OR the dock (`aboveComposerOccupied`, whose dock half is
					   the `outstandingAsks` gate `AskDock` draws behind). An EMPTY
					   mirror still keeps the 45 % cap, so a slot with nothing in it
					   costs the list no height (m8/U8). */
					questionPending={aboveComposerOccupied(projection.pending, projection.asks)}
				/>
			) : null}
			<div className={COMPOSER_SHELL}>
			{showResume && !projection.streaming && !disabled ? (
				<button
					type="button"
					onClick={() => void send("continue", "prompt")}
					className="flex min-h-11 items-center justify-center rounded-sm bg-surface text-body-sm text-ink active:bg-elevated"
				>
					{resumeLabel}
				</button>
			) : null}

			{sending ? (
				<p role="status" aria-live="polite" className="text-body-sm text-ink-muted">
					{text.trim() ? SENDING_HINT : CONNECTING_STATUS}
				</p>
			) : null}

			{sessionSettings.refusal ? (
				/* Wraps, never truncates: the reason is the only place the user
				   learns WHY (a provider without a credential), and the desktop's
				   clipped reason was a design MAJOR (local-operator-ui#1823 D1). */
				<div className="rounded-sm bg-danger-wash px-3 py-2 text-body-sm text-danger">
					<div className="flex items-start gap-2">
						<p role="alert" aria-live="assertive" className="min-w-0 flex-1 break-words py-2">
							{messageRuntime.t("relay.session.model.refused", {
								model: sessionSettings.refusal.label,
								reason: sessionSettings.refusal.reason,
							})}
						</p>
						<button type="button" onClick={() => dismissSettingsRefusal(pid)}
							aria-label={messageRuntime.t("relay.chrome.snackbar.dismiss")}
							className="flex size-11 shrink-0 items-center justify-center rounded-md text-ink-muted active:bg-surface">×</button>
					</div>
				</div>
			) : settingsPending && projection.streaming ? (
				/* Only while a turn runs: then the pick genuinely waits for the
				   next step. Idle, it lands at once and the repaint is the answer;
				   saying "queued" there would claim a wait that is not happening. */
				<p role="status" aria-live="polite" className="text-body-sm text-ink-muted">
					{messageRuntime.t("relay.session.model.queued")}
				</p>
			) : null}

			{notice ? (
				/* D11: a delivered acknowledgement is a success — neutral/success
				   token, never the danger container the failure alert uses. D1: a
				   COMMAND RECEIPT is not a success — the runtime marks a refusal and
				   a report the same way it marks a completed write, so a receipt
				   paints in the neutral surface unless the daemon named it a real
				   mutation. The distinction is then carried by the surface rather
				   than by colour alone. */
				<div
					className={cn(
						"rounded-sm px-3 py-2 text-body-sm",
						noticeTone === "success"
							? "bg-success-wash text-success"
							: "bg-elevated text-ink",
					)}
				>
					<p role="status" aria-live="polite">{notice}</p>
				</div>
			) : null}

			{error || retryPending ? (
				<div className={cn("rounded-sm px-3 py-2 text-body-sm", error ? "bg-danger-wash text-danger" : "bg-elevated text-ink")}>
					{error ? (
						<div className="flex items-start gap-2">
							<p role="alert" aria-live="assertive" className="min-w-0 flex-1 py-2">{error}</p>
							<button type="button" onClick={dismissError}
								aria-label={messageRuntime.t("relay.chrome.snackbar.dismiss")}
								className="flex size-11 shrink-0 items-center justify-center rounded-md text-ink-muted active:bg-surface">×</button>
						</div>
					) : null}
					{retryPending ? (
						<>
							{retainedPreview || retainedMedia ? (
								<div className="mt-2 flex gap-2 text-body-sm text-ink-muted">
									{retainedPreview ? <p dir={contentDir(retainedPreview)} className="truncate">{retainedPreview}</p> : null}
									{retainedMedia && (!retainedPreview || !images.length) ? <span className="shrink-0">{retainedMedia}</span> : null}
								</div>
							) : null}
							<button
								type="button"
								onClick={() => void send(text)}
								className="mt-2 min-h-11 rounded-sm px-3"
							>
								{RETRY_BUTTON_LABEL}
							</button>
							{/* U4: name why the primary send is dead while the retry is
							    unresolved, so the disabled ↑ reads as intentional. */}
							<p className="mt-2 text-meta text-ink-muted">{RETRY_DISABLED_HINT}</p>
						</>
					) : null}
				</div>
			) : null}

			{!reply && images.length > 0 ? (
				<div className="flex flex-wrap gap-1.5">
					{images.map((img) => (
						<button
							key={img.preview}
							type="button"
							onClick={() => removeImage(img.preview)}
							aria-label="remove attachment"
							className="relative size-14 overflow-hidden rounded-sm border-control"
						>
							<img
								src={img.preview}
								alt=""
								className="size-full object-cover"
							/>
							<span className="absolute inset-0 flex items-center justify-center bg-scrim text-meta text-on-accent opacity-0 active:opacity-100">
								remove
							</span>
						</button>
					))}
				</div>
			) : null}

			{/* The dictation status row: recording shows a live dot + elapsed time and
			    a cancel; transcribing shows the wait and its own cancel (U5); the
			    outcome lines (added / empty / discarded) reuse the row, so one
			    `min-h-11` height covers every state and stopping a recording does not
			    move the line (design round 1, D3). `role="status"` (polite) so a
			    screen reader hears the state without stealing focus; colour is never
			    the only carrier (dot + word + timer). */}
			{dictation !== "idle" || dictationFailure !== null || dictationNotice !== null ? (
				<div
					ref={dictationRowRef}
					/* Focusable by script only, for the row's WHOLE life: the state
					   change that REMOVES the focused Retry button hands focus here, or
					   the browser drops it to <body> and a hardware keyboard loses its
					   place in the form. The attribute must outlive the failure row:
					   Retry clears `dictationFailure` while this same row stays (the
					   transcribing line, then the outcome notice), and Chrome resets
					   activeElement to <body> the moment the FOCUSED element loses its
					   tabIndex — Gecko keeps it, so only a real Chrome shows it. */
					tabIndex={-1}
					className={cn(
						"flex min-h-11 items-center gap-2 px-0.5",
						/* A long sentence and two 44 px actions cannot share one line at
						   200% text: unwrapped, the message was squeezed to one letter per
						   line at 320 px (Q1/Q2/D5). Wrapped, the actions move to a second
						   line, right-aligned, only when they do not fit on the first. */
						(dictationFailure !== null || sessionModeActive || dictation === "paused") && "flex-wrap",
					)}
				>
					{dictationFailure === null && dictationLiveAnnouncement ? (
						/* D4: Dedicated sr-only polite live region announcing ONLY discrete
						   dictation transitions (never the 1 Hz elapsed timer tick). */
						<p
							role="status"
							aria-live="polite"
							aria-atomic="true"
							data-dictation-live
							className="sr-only"
						>
							{dictationLiveAnnouncement}
						</p>
					) : null}
					{dictationFailure !== null ? (
						<>
							{/* The failed take is recoverable IN PLACE: the row keeps the same
							    min-h-11 line the live states use (D3), so retrying does not move
							    anything, and role="alert" is preserved from the alert row this
							    moved out of. */}
							{/* `flex-auto` (auto basis), not `flex-1` (zero basis): a zero basis
							    fits itself beside the actions and then grows, so the row would
							    ALWAYS wrap onto two lines. Auto basis lets a short sentence keep
							    one line at 100%, and the min-width forces the wrap before the
							    message can be squeezed narrow. `min()` keeps that floor inside
							    the row when 200% text grows 12rem past a 320 px viewport. */}
							<p
								role="alert"
								aria-live="assertive"
								className="min-w-[min(12rem,100%)] flex-auto break-words text-body-sm text-danger"
							>
								{dictationFailure.message}
							</p>
							{/* One group for both actions (D1/D3/D6): `gap-4` keeps Retry and Discard
							    apart, `ms-auto` end-aligns the group in LTR and RTL, and
							    `self-end` bottoms it against a multi-line message. */}
							<div className="ms-auto flex flex-wrap items-end justify-end gap-4 self-end">
								{dictationFailure.retry ? (
									/* A quiet bordered pill (D1): the retry is the row's only
									   positive action, so it reads as a control without the accent
									   fill of Send. */
									<button
										type="button"
										onClick={retryDictation}
										aria-label="retry transcription"
										className={cn(
											"flex min-h-11 min-w-11 shrink-0 items-center justify-center rounded-full border border-control px-3 text-body-sm text-ink active:bg-elevated",
											DICTATION_ACTION_FOCUS,
										)}
									>
										Retry
									</button>
								) : null}
								<button
									type="button"
									onClick={discardDictationTake}
									aria-label="discard recording"
									className={cn(
										"flex min-h-11 min-w-11 shrink-0 items-center justify-center rounded-sm px-2 text-body-sm text-ink-muted active:text-ink",
										DICTATION_ACTION_FOCUS,
									)}
								>
									Discard
								</button>
							</div>
						</>
					) : dictation === "recording" ? (
						<>
							<p
								role="timer"
								aria-live="off"
								className="flex items-center gap-1.5 text-body-sm tabular-nums text-ink-muted"
							>
								<span aria-hidden className="lo-dictation-dot size-2 rounded-full bg-danger" />
								Recording {formatDuration(recordSeconds)}
							</p>
							{sessionModeActive && silenceSkippedSecs >= 5 ? (
								<span
									data-silence-saved
									className="rounded-full bg-sunken px-2 py-0.5 text-meta tabular-nums text-ink-muted"
								>
									{messageRuntime.t("relay.composer.dictation.silence_saved", {
										seconds: Math.round(silenceSkippedSecs),
									})}
								</span>
							) : null}
							{sessionModeActive ? (
								<div className="ms-auto flex flex-wrap items-center justify-end gap-3">
									<div className="flex flex-wrap items-center gap-1.5">
										<button
											type="button"
											onClick={pauseDictation}
											aria-label={messageRuntime.t("relay.composer.dictation.pause_aria")}
											className={cn(
												"flex min-h-11 min-w-11 items-center justify-center rounded-sm px-2 text-body-sm text-ink active:bg-elevated",
												DICTATION_ACTION_FOCUS,
											)}
										>
											{messageRuntime.t("relay.composer.dictation.pause")}
										</button>
										<button
											type="button"
											onClick={stopDictation}
											aria-label={messageRuntime.t("relay.composer.dictation.finish_aria")}
											className={cn(
												"flex min-h-11 min-w-11 items-center justify-center rounded-sm px-2 text-body-sm text-ink active:bg-elevated",
												DICTATION_ACTION_FOCUS,
											)}
										>
											{messageRuntime.t("relay.composer.dictation.finish")}
										</button>
									</div>
									<button
										type="button"
										onClick={cancelDictation}
										aria-label={messageRuntime.t("relay.composer.dictation.discard_aria")}
										className={cn(
											"flex min-h-11 min-w-11 items-center justify-center rounded-sm px-2 text-body-sm text-ink-muted active:text-ink",
											DICTATION_ACTION_FOCUS,
										)}
									>
										{messageRuntime.t("relay.composer.dictation.discard")}
									</button>
								</div>
							) : (
								<button
									type="button"
									onClick={cancelDictation}
									aria-label="cancel recording"
									className={cn(
										"ms-auto flex min-h-11 min-w-11 items-center justify-center rounded-sm px-2 text-body-sm text-ink-muted active:text-ink",
										DICTATION_ACTION_FOCUS,
									)}
								>
									cancel
								</button>
							)}
							{dictationNotice ? (
								<p data-dictation-warning className="basis-full text-meta text-warning">
									{dictationNotice.text}
								</p>
							) : null}
						</>
					) : dictation === "paused" ? (
						<>
							<p className="flex items-center gap-1.5 text-body-sm text-ink-muted">
								<span
									data-dictation-paused-badge
									className="rounded-full bg-sunken px-2 py-0.5 text-meta tabular-nums text-ink"
								>
									{messageRuntime.t("relay.composer.dictation.paused", {
										duration: formatDuration(recordSeconds),
									})}
								</span>
							</p>
							{silenceSkippedSecs >= 5 ? (
								<span
									data-silence-saved
									className="rounded-full bg-sunken px-2 py-0.5 text-meta tabular-nums text-ink-muted"
								>
									{messageRuntime.t("relay.composer.dictation.silence_saved", {
										seconds: Math.round(silenceSkippedSecs),
									})}
								</span>
							) : null}
							<div className="ms-auto flex flex-wrap items-center justify-end gap-3">
								<div className="flex flex-wrap items-center gap-1.5">
									<button
										type="button"
										onClick={resumeDictation}
										aria-label={messageRuntime.t("relay.composer.dictation.resume_aria")}
										className={cn(
											"flex min-h-11 min-w-11 items-center justify-center rounded-full border border-control px-3 text-body-sm text-ink active:bg-elevated",
											DICTATION_ACTION_FOCUS,
										)}
									>
										{messageRuntime.t("relay.composer.dictation.resume")}
									</button>
									<button
										type="button"
										onClick={stopDictation}
										aria-label={messageRuntime.t("relay.composer.dictation.finish_aria")}
										className={cn(
											"flex min-h-11 min-w-11 items-center justify-center rounded-sm px-2 text-body-sm text-ink active:bg-elevated",
											DICTATION_ACTION_FOCUS,
										)}
									>
										{messageRuntime.t("relay.composer.dictation.finish")}
									</button>
								</div>
								<button
									type="button"
									onClick={cancelDictation}
									aria-label={messageRuntime.t("relay.composer.dictation.discard_aria")}
									className={cn(
										"flex min-h-11 min-w-11 items-center justify-center rounded-sm px-2 text-body-sm text-ink-muted active:text-ink",
										DICTATION_ACTION_FOCUS,
									)}
								>
									{messageRuntime.t("relay.composer.dictation.discard")}
								</button>
							</div>
							{dictationNotice ? (
								<p data-dictation-warning className="basis-full text-meta text-warning">
									{dictationNotice.text}
								</p>
							) : null}
						</>
					) : dictation === "transcribing" ? (
						<>
							<p className="text-body-sm text-ink-muted">
								Transcribing…
							</p>
							{/* U5: the wait has an exit. It discards what was recorded (the same
							    deal as cancelling a recording) and says nothing extra — a
							    deliberate cancel needs no notice. */}
							<button
								type="button"
								onClick={cancelDictation}
								aria-label="cancel transcription"
								className={cn(
									"ms-auto flex min-h-11 min-w-11 items-center justify-center rounded-sm px-2 text-body-sm text-ink-muted active:text-ink",
									DICTATION_ACTION_FOCUS,
								)}
							>
								cancel
							</button>
						</>
					) : dictationNotice?.warning ? (
						<p
							role="alert"
							aria-live="assertive"
							className="w-full rounded-sm border border-warning-border/40 bg-warning-wash px-2.5 py-1.5 text-body-sm text-warning"
						>
							{dictationNotice.text}
						</p>
					) : (
						<p className="text-body-sm text-ink-muted">
							{dictationNotice?.text}
						</p>
					)}
				</div>
			) : null}

			{showLongTranscriptCard ? (
				<div
					data-long-transcript-card
					className="mb-1.5 rounded-sm border border-hairline bg-surface px-3 py-1.5 text-body-sm"
				>
					<div className={cn("flex items-center gap-2", longDraftCollapsed && "mb-1.5")}>
						<span className="min-w-0 flex-1 font-medium text-ink">
							{messageRuntime.t("relay.composer.dictation.long_transcript_words", {
								count: longTranscriptSummary.wordCount,
							})}
						</span>
						<button
							type="button"
							aria-expanded={!longDraftCollapsed}
							onClick={() => setLongDraftExpanded((open) => !open)}
							className={cn(
								"flex min-h-11 min-w-11 shrink-0 items-center justify-center rounded-sm px-2 text-body-sm text-accent active:bg-elevated",
								DICTATION_ACTION_FOCUS,
							)}
						>
							{messageRuntime.t(
								longDraftCollapsed
									? "relay.composer.dictation.expand"
									: "relay.composer.dictation.collapse",
							)}
						</button>
					</div>
					{longDraftCollapsed ? (
						<p
							dir={contentDir(longTranscriptSummary.preview)}
							data-long-transcript-preview
							className="truncate text-body-sm text-ink-muted"
						>
							{longTranscriptSummary.preview}
						</p>
					) : null}
				</div>
			) : null}

			{reply && <div className="flex min-w-0 items-center gap-2 border-b border-hairline text-body-sm" data-reply-mode={reply.target.mode}>
				<span role="status" className="line-clamp-2 min-w-0 flex-1 wrap-anywhere text-accent">{reply.title}</span>
				{editingField && <button type="button" onClick={reply.review} disabled={!reply.canReview || replies?.busy}
					className="min-h-11 max-w-1/2 rounded-sm px-2 wrap-anywhere text-ink disabled:text-ink-dim focus-visible:outline-accent">
					{messageRuntime.t("relay.composer.inline_reply.review")}
				</button>}
				<button type="button" onClick={reply.close} disabled={sending}
					aria-label={messageRuntime.t("relay.composer.inline_reply.close")}
					className="size-11 shrink-0 rounded-sm text-ink-muted active:bg-elevated focus-visible:outline-accent">×</button>
			</div>}
			<div
				className={COMPOSER_INPUT_ROW}
				onDragOver={(e) => {
					e.preventDefault();
					if (!disabled && !reply) setDragOver(true);
				}}
				onDragLeave={() => setDragOver(false)}
				onDrop={(e) => {
					e.preventDefault();
					setDragOver(false);
					if (!disabled && !reply) void addFiles(Array.from(e.dataTransfer.files));
				}}
			>
				<input
					ref={fileInputRef}
					type="file"
					accept="image/*"
					multiple
					className="hidden"
					onChange={(e) => onPickFiles(e.target.files)}
				/>
				<button
					type="button"
					onClick={() => fileInputRef.current?.click()}
					disabled={disabled || !!reply}
					aria-label="attach image"
					className={cn(
						COMPOSER_ROUND,
						COMPOSER_LEADING,
						"text-ink-muted active:bg-elevated disabled:opacity-50",
					)}
				>
					<PaperclipGlyph />
				</button>
				<div
					className={cn(
						COMPOSER_FIELD_BOX,
						dragOver ? "outline-2 outline-accent" : "",
						longDraftCollapsed && "hidden",
					)}
				>
					<textarea
						ref={textareaRef}
						value={displayText}
						/* Keep the field inert but blur-able for the preemption layout
						   pass. A disabled control can ignore blur and retain focus. */
						readOnly={replies?.preempted || reviewing || (!!reply && sending)}
						onFocus={() => setTextareaFocused(true)}
						onChange={(e) => onChange(e.target.value, e.target.selectionStart)}
						/* The caret the `$` parse reads. `onSelect` also covers a tap
						   that moves it without a change; `onChange` alone would leave a
						   stale position after any selection move. */
						onSelect={(e) => {
							if (reply) return;
							/* Also covers a tap that moves the caret without a change, and
							   re-opens a tray the user dismissed (U1) — but only for a
							   parse that differs from the one the dismissal recorded. The
							   `select` the same Escape press produces is the tail of a
							   gesture already taken (Q-R2-1). */
							const at = e.currentTarget.selectionStart;
							setCaret(at);
							const token = skillToken(text, at);
							const mark = token ? `${token.start}:${token.end}:${token.query}` : null;
							const closed = closedAtRef.current;
							if (closed && closed.caret === at && closed.token === mark) return;
							closedAtRef.current = null;
							setSkillDismissed(false);
						}}
						onCompositionEnd={(e) => {
							/* The settled caret after an IME composition — the one report a
							   browser is guaranteed to make (M1). */
							setCaret(e.currentTarget.selectionStart);
						}}
						onBlur={(e) => {
							setTextareaFocused(false);
							/* Focus moving INTO the list is not a dismissal (U7). The
							   keyboard's route there is the arrow keys just above, which
							   call `row.focus()`: that focus move blurs this field with the
							   row as `relatedTarget`, and closing here would unmount the
							   target before the browser could focus it. Sequential focus
							   cannot enter the list at all — the tray precedes the card's
							   attach/mic in DOM order — which is why the arrow route exists
							   (agent review M3). React's `onBlur` is the bubbling
							   `focusout`, so `relatedTarget` is the control about to
							   receive focus. Anything else — the keyboard going away,
							   another control, the page — still closes it (U1). */
							const next = e.relatedTarget;
							if (next instanceof Element && next.closest("[data-skill-tray]")) return;
							dismissSkillTray();
						}}
						onPointerDown={() => {
							/* A tap in the field is an explicit gesture, even when it lands on
							   the caret already there: a restored draft's first tap reports a
							   new caret anyway, but a return from another app taps where it
							   left off and `select` alone stays quiet (review round 2 m7). */
							closedAtRef.current = null;
							setSkillDismissed(false);
						}}
						onPaste={(e) => {
							const files = Array.from(e.clipboardData.files);
							if (files.length > 0) {
								e.preventDefault();
								if (!reply) void addFiles(files);
							}
						}}
						placeholder={placeholder}
						aria-label={reply?.title ?? messageRuntime.t("relay.chrome.composer.label")}
						dir={textDirection(displayText || placeholder)}
						disabled={disabled}
						rows={1}
						enterKeyHint={reply ? "enter" : "send"}
						onKeyDown={(e) => {
							// Return stays a newline while editing a suggestion or field.
							// Only the primary button can submit a generated reply.
							if (reply) {
								if (e.key === "Escape" && !e.nativeEvent.isComposing && !sending && dictation === "idle") reply.close();
								return;
							}
							/* Hardware keyboards: Enter sends, Shift+Enter
							   newline. Touch keyboards use the button. Escape closes the
							   `$skill` tray without touching the draft (U1); with the tray
							   closed it is not this field's key. */
							if (e.key === "Escape" && skillTrayOpen) {
								dismissSkillTray();
								return;
							}
							/* THE KEYBOARD'S ROUTE INTO THE LIST (U7/M3). DOM order puts
							   the tray before the card's attach/mic controls, so neither
							   Tab nor Shift+Tab can reach a row — the field's blur closes
							   the tray on the way out. ArrowDown enters at the first row
							   and ArrowUp at the last, as a combobox does; the wrapper's
							   handler then walks the rows. `preventDefault` keeps the
							   caret where it is, and composition owns every key while an
							   IME is composing (the arrows pick candidates there). */
							if (
								(e.key === "ArrowDown" || e.key === "ArrowUp") &&
								skillTrayOpen &&
								!e.nativeEvent.isComposing &&
								!e.altKey &&
								!e.ctrlKey &&
								!e.metaKey &&
								!e.shiftKey
							) {
								const rows = trayRows();
								if (rows.length > 0) {
									e.preventDefault();
									(e.key === "ArrowDown" ? rows[0] : rows[rows.length - 1]).focus();
									return;
								}
							}
							if (e.key === "Enter" && !e.shiftKey) {
								e.preventDefault();
								/* While a take is recording or transcribing, Enter must not send the
								   typed draft: `send` discards the take, and the words the user just
								   spoke vanish. The desktop composer refuses it the same way. During
								   a RECORDING the window-level handler above turns this same key
								   into Insert transcript; here it only keeps the newline out. */
								if (dictationRef.current !== "idle" || sendRecording !== "idle") return;
								void send(text);
							}
						}}
						className={
							showLongTranscriptCard && !longDraftCollapsed
								? COMPOSER_FIELD_LONG_EXPANDED
								: COMPOSER_FIELD
						}
					/>
				</div>

				{/* A single meta cluster replaces two 44 px bands. Each reading keeps
				    its real picker; only the presentation changes, never send/retry
				    routing or the pending-envelope lifetime. */}
				<div ref={foot.rowRef} data-foot-level={foot.level} data-short={short ? "" : undefined} className={COMPOSER_CHIP_ROW}>
					{/* THE COUNT IS WHOLE OR ELSEWHERE, never a fragment (design D8):
					    `shrink-0 whitespace-nowrap`, so its box is its intrinsic width
					    and the fit counts it as pressure. When even the last level cannot
					    seat it beside the folder and the model's floor (L4: 320 + mic),
					    it moves whole to the ⋮ menu and stays here as screen-reader text,
					    so the count is still announced with the composer. */}
					{queuedLabel && foot.level < 4 ? (
						<span data-foot="queued" className="flex min-h-11 shrink-0 items-center whitespace-nowrap text-meta tabular-nums text-ink-dim">
							{queuedLabel}
						</span>
					) : queuedLabel ? <span data-queued-moved className="sr-only">{queuedLabel}</span> : null}
					<div data-foot="cwd" className={COMPOSER_CWD_ROW}><WorkingDirectoryChip sessionId={pid} cwd={shownCwd} onMoved={requestMove} /></div>
					{/* The model chip is the model sheet's only door, so it never
					   yields, and it never shows a bare glyph either: a lone ◇ did not
					   say "model" (design D10), the label's first characters (`Cl…`)
					   do. L3 pins it at its 44 px floor (`w-11 shrink-0`; without the
					   width a `shrink-0` chip would take the whole label's width); every
					   other level lets it grow into what is left. The mic is an action
					   and keeps its full touch target at every level. */}
					<button data-foot="model" type="button" onClick={onOpenModels} className={cn(COMPOSER_CHIP(false), foot.level === 3 ? "w-11 shrink-0" : "min-w-0 flex-1 truncate", "active:text-ink")}
						aria-label={messageRuntime.t("relay.chrome.composer.model_label", { label: [projection.model_label, projection.effort].filter(Boolean).join(" · ") })}>
						<span data-ltr className="truncate">{projection.model_label || "model"}{projection.effort ? ` · ${projection.effort}` : ""}</span>
					</button>
					{/* The busy-send delivery-mode chips (busy-delivery-v1) render AFTER
					   the model chip (D5): a streaming-only chip ahead of the model
					   pushed its left edge from x=64 idle to x=170 streaming at
					   375 px and clipped the label to `claude-sonne…` at 280 px;
					   after the model, the label keeps its edge and the chips take
					   what is left. Visible ONLY
					   while the agent is working AND the relay advertised the feature:
					   an older relay or an idle session never offers a control whose
					   send would be refused. One tap cycles steer → queue → both and
					   persists per device. The worded options are the sheet, opened by
					   a second visible affordance — the sheet button beside the chip
					   is the door, never a hidden gesture. */}
					{projection.streaming && busyDeliverySupported(capabilities) ? (
						<>
							<button
								type="button"
								onClick={() => {
									const next = nextDeliveryMode(delivery);
									setDelivery(next);
									setDeliveryMode(next);
								}}
								aria-label={deliveryAriaLabel}
								className={cn(COMPOSER_CHIP(delivery !== "steer"), "shrink-0 gap-1 px-2")}
							>
									<span aria-hidden data-delivery-glyph>‹</span>
									<span>{deliveryVisibleText}</span>
								</button>
								<button
									type="button"
									onClick={() => setDeliveryOpen(true)}
									aria-label={messageRuntime.t("relay.composer.delivery.label")}
									className={cn(COMPOSER_CHIP(false), "shrink-0 px-1")}
								>
									<span aria-hidden>⋯</span>
								</button>
							</>
					) : null}
					<SessionStatus projection={projection} compact short={short} mode={foot.level >= 2 ? "hidden" : foot.level === 1 ? "short" : "full"} />
				</div>

				{/* Show exactly one Stop while streaming. When the pinned primary
				    slot has another job, Stop grows the cluster to its leading side.
				    Keep the primary keyed so a press cannot finish on another role. */}
				<div className={COMPOSER_ACTION_CLUSTER} data-testid="composer-actions">
					{showSecondaryStop ? (
						<TurnStopButton
							secondary
							busy={stopping}
							arrivedAt={() => secondaryArrivalRef.current}
							onStop={() => void abort()}
							onFocusChange={onActionFocus}
						/>
					) : null}
					{micSlotState === "reserved" ? (
						/* The daemon has not said whether dictation exists yet. The box is
						   held, empty and inert, so the answer arriving moves nothing. */
						<span aria-hidden data-mic-reserve className="size-11 shrink-0" />
					) : null}
					{micButton}
					<PrimaryButton
						key={`${role}:${reply?.target.mode ?? "draft"}`}
						role={role}
						arrivedAt={() => arrivalRef.current?.arrivedAt ?? 0}
						canSend={
							reply ? !editingField && !sending && !retryPending && !disabled && dictation === "idle" && !!displayText.trim()
							: role === "send-recording"
								? !retryPending && !sending && !disabled
								: /* A plain Send or Steer is inert while the take is being transcribed:
								     a press would abort the request and send the OLD draft, the same
								     discard `send` makes of a live take. */
									!retryPending && dictation !== "transcribing" && (text.trim() !== "" || images.length > 0) && !disabled
						}
						onSend={() => (role === "send-recording" ? sendRecordingPress() : void send(displayText))}
						onStop={() => void abort()}
						onFocusChange={onActionFocus}
					/>
				</div>
			</div>


			<SlashSheet
				open={slashOpen && !disabled}
				onClose={() => setSlashDismissed(true)}
				onPick={onSlashPick}
				onSpace={onSlashSpace}
				query={slashQuery(text) ?? ""}
			/>
			<DeliverySheet
				open={deliveryOpen}
				onClose={() => setDeliveryOpen(false)}
				value={delivery}
				onChoose={(mode) => { setDelivery(mode); setDeliveryMode(mode); }}
			/>
			<UsageSheet open={usageOpen} onClose={() => setUsageOpen(false)} />
			<EffortSheet
				open={effortOpen}
				onClose={onCloseEffort}
				onBack={() => { onCloseEffort(); onReturnToModels(); }}
				pid={pid}
				projection={projection}
			/>
			</div>
		</div>
	);
}
