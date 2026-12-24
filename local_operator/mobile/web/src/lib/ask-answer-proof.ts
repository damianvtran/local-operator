/**
 * Signed queued-ask answers — the phone's half of docs/mobile.md "Signed ask
 * answers" (`asks/answer_proof.py`, `operator/verify.py:ask_answer_message`).
 *
 * WHY A SIGNATURE AT ALL. A phone answer reaches the runtime through this
 * machine's own relay, so nothing about the connection can say a person sent
 * it. The paired phone holds the one thing the machine does not — the private
 * half of its operator-certified device key — so a signature over the exact
 * question, the exact answer and a single-use challenge is evidence the relay
 * cannot invent, and the runtime records the answer as `phone` instead of
 * `remote`, which the delete guard accepts as consent.
 *
 * A PROOF DECIDES THE LABEL AND NEVER DELIVERY. Everything that goes wrong
 * here (no challenge, no pairing, a slow wake, a signature the runtime
 * refuses) still sends the answer plain, exactly as before; the reply's
 * `answer_proof` then says it did not count. Losing somebody's answer because
 * a signature would not work is worse than not counting it.
 *
 * THE BYTES ARE THE RUNTIME'S, BYTE FOR BYTE. `lp(s)` is a 4-byte big-endian
 * UTF-8 length then the bytes; every digest is lowercase hex SHA-256 over the
 * length-prefixed fields (`_digest`). The golden vectors in
 * `tests/fixtures/ask_answer_proof_vectors.json` were produced by the Python
 * side and are pinned by this module's test, so a drift fails in CI rather
 * than as a "not authorised" refusal on a real phone.
 */

import { HttpError } from "../api";
import type { Capabilities } from "../types";
import {
	CHALLENGE_HEX_CHARS,
	NotPairedError,
	bytesToHex,
	lengthPrefix,
	loadOrCreateDeviceKey,
	rawSignatureToDer,
	reconcileDeviceKey,
	storedCertificate,
} from "./operator-device";

/** The domain tag prefixing every ask-answer message (`ASK_ANSWER_DOMAIN`). */
export const ASK_ANSWER_DOMAIN = "lop-ask-answer-v1\u0000";

/** The `operator_challenge` action word for an ask answer. Its own word, so a
    challenge for an answer can never be spent on a tool approval. */
export const ASK_ANSWER_CHALLENGE_ACTION = "answer" as const;

export type AskAnswerAct = "respond" | "revise" | "decline";

/** Where the answer ends up: the op names the frame, the act names the signed
    word (`answer_proof.OP_TO_ACT`). */
export const ASK_ANSWER_ACT_BY_OP = {
	ask_respond: "respond",
	ask_revise: "revise",
	ask_decline: "decline",
} as const;

export type AskAnswerOp = keyof typeof ASK_ANSWER_ACT_BY_OP;

/** One question of the row as received — every field a phone card can draw is
    signed, and an absent optional field signs as its default (`""`, `"0"`, an
    empty list, or no recommendation). Extra wire fields (`command_target`,
    `human_required`, `question_id`, `bridge`, `site`) are deliberately not
    read here: the runtime does not sign them either. */
export interface AskQuestionLike {
	id: unknown;
	question: unknown;
	options?: ReadonlyArray<{ label?: unknown; description?: unknown }> | null;
	command?: unknown;
	multi?: unknown;
	secret?: unknown;
	persist?: unknown;
	recommended?: unknown;
	recommended_all?: unknown;
}

export interface AskAnswerImage {
	question_id: unknown;
	mime_type: unknown;
	data_b64: unknown;
}

export interface AskAnswerDigests {
	questions: string;
	answers: string;
	images: string;
}

export interface AskAnswerMessageInput {
	sessionId: string;
	askId: string;
	act: AskAnswerAct;
	questions: readonly AskQuestionLike[];
	/** The EXACT answers sent (`ask_respond` / `ask_revise`); ignored for a
	    decline, which signs zero answers per the contract. */
	answers?: Readonly<Record<string, readonly string[]>> | null;
	/** Ignored for a decline, which signs zero images. */
	images?: readonly AskAnswerImage[] | null;
	challenge: string;
}

export interface AskProofFields {
	operator_sig: string;
	operator_key_id: string;
	operator_cert: string;
}

const textEncoder = new TextEncoder();

function concatBytes(parts: readonly Uint8Array[]): Uint8Array {
	const total = parts.reduce((sum, part) => sum + part.length, 0);
	const out = new Uint8Array(total);
	let offset = 0;
	for (const part of parts) {
		out.set(part, offset);
		offset += part.length;
	}
	return out;
}

/** Refused rather than coerced: `String(5)` and `"5"` would sign alike. */
function text(value: unknown, field: string): string {
	if (typeof value !== "string") throw new Error(`a signed ask ${field} must be a string`);
	return value;
}

/** Python truthiness for the optional string fields (`value or ""`). */
function optionalText(value: unknown): string {
	return value ? text(value, "field") : "";
}

/** `answer_proof._is_index`: an integer and not a boolean. */
function isIndex(value: unknown): value is number {
	return typeof value === "number" && Number.isInteger(value);
}

async function sha256Hex(bytes: Uint8Array): Promise<string> {
	const digest = await crypto.subtle.digest("SHA-256", bytes as unknown as ArrayBuffer);
	return bytesToHex(new Uint8Array(digest));
}

async function digestFields(fields: readonly string[]): Promise<string> {
	return sha256Hex(concatBytes(fields.map((field) => lengthPrefix(field))));
}

function base64ToBytes(data: string): Uint8Array {
	/* Python's `base64.b64decode(data, validate=True)` rejects anything outside
	   the alphabet and requires on-grid padding; atob alone is laxer, so the
	   shape is checked first. */
	if (data.length % 4 !== 0 || !/^[A-Za-z0-9+/]*={0,2}$/.test(data)) {
		throw new Error("a signed image must carry valid base64 bytes");
	}
	const binary = atob(data);
	const out = new Uint8Array(binary.length);
	for (let index = 0; index < binary.length; index += 1) out[index] = binary.charCodeAt(index);
	return out;
}

/** `answer_proof.questions_digest`: what the phone displayed, over the stored
    questions, in the ask's own order. */
export async function questionsDigest(
	questions: readonly AskQuestionLike[],
): Promise<string> {
	const fields: string[] = ["lop-ask-questions-v1", String(questions.length)];
	for (const question of questions) {
		const options = question.options || [];
		const every = question.recommended_all || [];
		if (!Array.isArray(every)) throw new Error("recommended_all must be a list of indexes");
		const recommended = question.recommended;
		fields.push(
			text(question.id, "question id"),
			text(question.question, "question"),
			optionalText(question.command),
			question.multi ? "1" : "0",
			question.secret ? "1" : "0",
			question.persist ? "1" : "0",
			isIndex(recommended) ? String(recommended) : "",
			String(every.length),
		);
		for (const row of every) {
			if (!isIndex(row)) throw new Error("a recommended row must be an index");
			fields.push(String(row));
		}
		fields.push(String(options.length));
		for (const option of options) {
			const entry = option ?? {};
			fields.push(text(entry.label, "option label"), optionalText(entry.description));
		}
	}
	return digestFields(fields);
}

/** `answer_proof.answers_digest`: the exact answers, in the ASK's question
    order. Every question must be present (a skipped one as `[]`). */
export async function answersDigest(
	questions: readonly AskQuestionLike[],
	answers: Readonly<Record<string, readonly string[]>> | null | undefined,
): Promise<string> {
	if (answers === null || typeof answers !== "object" || Array.isArray(answers)) {
		throw new Error("answers must be a map");
	}
	const ids = questions.map((question) => text(question.id, "question id"));
	const answerKeys = Object.keys(answers);
	const idSet = new Set(ids);
	if (
		answerKeys.length !== idSet.size ||
		answerKeys.some((key) => !idSet.has(key))
	) {
		throw new Error("answers must name every question and nothing else");
	}
	const fields: string[] = ["lop-ask-answers-v1", String(ids.length)];
	for (const id of ids) {
		const cells = answers[id];
		if (!Array.isArray(cells)) throw new Error("each answer must be a list of strings");
		fields.push(id, String(cells.length));
		for (const cell of cells) fields.push(text(cell, "answer"));
	}
	return digestFields(fields);
}

/** `answer_proof.images_digest`: each image's question, declared type and the
    SHA-256 of its DECODED bytes, in the order sent. */
export async function imagesDigest(
	images: readonly AskAnswerImage[] | null | undefined,
): Promise<string> {
	if (images !== null && images !== undefined && !Array.isArray(images)) {
		throw new Error("images must be a list");
	}
	const list = images || [];
	const fields: string[] = ["lop-ask-images-v1", String(list.length)];
	for (const image of list) {
		if (image === null || typeof image !== "object" || Array.isArray(image)) {
			throw new Error("each image must be an object");
		}
		const data = text(image.data_b64, "image");
		if (!data) throw new Error("a signed image must carry its bytes");
		fields.push(
			text(image.question_id, "image question id"),
			text(image.mime_type, "image mime type"),
			await sha256Hex(base64ToBytes(data)),
		);
	}
	return digestFields(fields);
}

/** The three digests the message binds. A decline signs zero answers and zero
    images whatever its frame carries, because the decline op reads neither. */
export async function askAnswerDigests(
	input: Omit<AskAnswerMessageInput, "sessionId" | "askId" | "challenge">,
): Promise<AskAnswerDigests> {
	const declined = input.act === "decline";
	return {
		questions: await questionsDigest(input.questions),
		answers: declined
			? await answersDigest([], {})
			: await answersDigest(input.questions, input.answers ?? {}),
		images: await imagesDigest(declined ? null : input.images ?? null),
	};
}

/** The exact bytes a phone signs: the domain tag then the seven
    length-prefixed fields (`verify.py:ask_answer_message`). */
export async function askAnswerMessageBytes(
	input: AskAnswerMessageInput,
): Promise<Uint8Array> {
	const digests = await askAnswerDigests(input);
	return concatBytes([
		textEncoder.encode(ASK_ANSWER_DOMAIN),
		lengthPrefix(input.sessionId),
		lengthPrefix(input.askId),
		lengthPrefix(input.act),
		lengthPrefix(digests.questions),
		lengthPrefix(digests.answers),
		lengthPrefix(digests.images),
		lengthPrefix(input.challenge),
	]);
}

/** Sign one ask answer with this device's non-extractable key: the fields a
    signed command carries (`operator_sig` DER hex, `operator_key_id`,
    `operator_cert`), the same shape `operatorFieldsFor` sends for a tool
    approval. Raises `NotPairedError` when there is no paired key to sign
    with — the caller then sends the answer plain. */
export async function signAskAnswer(
	input: AskAnswerMessageInput,
): Promise<AskProofFields> {
	/* A certificate whose key was evicted would otherwise sign with a freshly
	   minted key and be refused as a forgery; reconcile first, like the tool
	   approval path (`signChallenge`). */
	if (await reconcileDeviceKey()) throw new NotPairedError();
	const stored = storedCertificate();
	if (stored === null) throw new NotPairedError();
	if (input.challenge.length !== CHALLENGE_HEX_CHARS) {
		throw new Error("the runtime sent a challenge this build cannot sign");
	}
	const message = await askAnswerMessageBytes(input);
	const key = await loadOrCreateDeviceKey();
	const raw = new Uint8Array(
		await crypto.subtle.sign(
			{ name: "ECDSA", hash: "SHA-256" },
			key.privateKey,
			message as unknown as ArrayBuffer,
		),
	);
	return {
		operator_sig: bytesToHex(rawSignatureToDer(raw)),
		operator_key_id: stored.keyId,
		operator_cert: stored.certificate,
	};
}

// ---------------------------------------------------------------------------
// Would a proof count here? (decided up front, before the person answers)
// ---------------------------------------------------------------------------

/** Why a proof would not count here, as a wire-ish token. `ok` alone means it
    would count. */
export interface AskProofMode {
	counts: boolean;
	reason: string;
}

/** This phone's half of the pairing state the forecast reads. `key_lost` is a
    certificate whose private key the browser evicted — the pairing screen's
    "pair again" state, never silently a new key. */
export type AskPairingState = "paired" | "unpaired" | "key_lost";

/** Read the live pairing state, reconciling a certificate whose key is gone
    (the same U16 check `signChallenge` runs at signing time). */
export async function readAskPairingState(): Promise<AskPairingState> {
	if (await reconcileDeviceKey()) return "key_lost";
	return storedCertificate() === null ? "unpaired" : "paired";
}

/** Whether the relay advertises the ask-answer proof contract this build
    speaks (`capabilities.ask_answer_proof = {"available": true, "version": 1}`). */
export function relaySupportsAskProof(capabilities: Capabilities | null | undefined): boolean {
	const block = capabilities?.ask_answer_proof;
	return block?.available === true && block.version === 1;
}

/** The forecast the card renders before the person sends and that decides
    whether the answer tap signs at all. */
export function askProofForecast(input: {
	capabilities: Capabilities | null | undefined;
	askProof: { counts?: unknown; reason?: unknown } | null | undefined;
	pairing: AskPairingState;
}): AskProofMode {
	if (!relaySupportsAskProof(input.capabilities)) {
		return { counts: false, reason: "relay_unsupported" };
	}
	const block = input.askProof;
	if (block === null || block === undefined || typeof block !== "object") {
		// Absent with asks present: the session's runtime predates signed answers.
		return { counts: false, reason: "runtime_unsupported" };
	}
	if (block.counts !== true) {
		const reason = typeof block.reason === "string" && block.reason ? block.reason : "not_counted";
		return { counts: false, reason };
	}
	if (input.pairing === "key_lost") return { counts: false, reason: "key_lost" };
	if (input.pairing !== "paired") return { counts: false, reason: "unpaired" };
	return { counts: true, reason: "ok" };
}

// ---------------------------------------------------------------------------
// Sending the answer: signed when it counts, plain when it cannot, never twice
// ---------------------------------------------------------------------------

/** The reply shape read here — a `CommandReceipt` with the additive
    `answer_proof` block. */
export interface AskAnswerReplyLike {
	ok?: boolean;
	detail?: string;
	answer_proof?: { counted?: boolean; surface?: string; reason?: string } | null;
}

export interface AskAnswerSenders {
	/** `POST /api/sessions/{id}/operator/challenge` with
	    `{action: "answer", request_id: <ask id>}`. */
	requestChallenge: (
		sessionId: string,
		input: { action: "answer"; request_id: string },
	) => Promise<{ challenge: string }>;
	/** Sign the message with this device's key. */
	sign: (input: AskAnswerMessageInput) => Promise<AskProofFields>;
	/** The plain answer, exactly as it was sent before signed answers. */
	sendPlain: (sessionId: string, command: Record<string, unknown>) => Promise<AskAnswerReplyLike>;
	/** The answer plus the three signature fields. */
	sendWithProof: (
		sessionId: string,
		command: Record<string, unknown> & AskProofFields,
	) => Promise<AskAnswerReplyLike>;
	/** Injected by tests so retry waits settle without real timers. */
	delay?: (ms: number) => Promise<void>;
}

export interface DeliverAskAnswerInput {
	sessionId: string;
	askId: string;
	act: AskAnswerAct;
	/** The EXACT command body to send (`op`, `ask_id`, `answers`, `images`) —
	    the same object goes out plain or with the proof fields added. */
	command: Record<string, unknown>;
	questions: readonly AskQuestionLike[];
	answers?: Readonly<Record<string, readonly string[]>> | null;
	images?: readonly AskAnswerImage[] | null;
	mode: AskProofMode;
	senders: AskAnswerSenders;
	/** Called when a stopped session's wake answered `retryable: true`: the
	    answer is still waiting on the computer, so the card shows its wait. */
	onWaking?: () => void;
	/** How many challenge attempts before giving up and sending plain. */
	maxChallengeAttempts?: number;
	/** How long to wait between retryable challenge attempts. */
	retryDelayMs?: number;
}

/** What the card keeps after an answer or decline: the reply's `answer_proof`
    reading, or the local reason the answer went plain. */
export interface AskAnswerOutcome {
	counted: boolean;
	reason: string;
}

export interface DeliveredAskAnswer {
	reply: AskAnswerReplyLike;
	/** The reply's `answer_proof.counted`; false when it said nothing. */
	counted: boolean;
	/** The reason token for wording the outcome: the reply's own when it named
	    one, else the local reason the answer went plain. */
	reason: string;
	signed: boolean;
}

/** A stopped session's challenge can wait 30 s for the wake; the wake itself
    continues up to 180 s and a repeat request joins it. Bounded retries keep
    the operator from waiting forever before the plain fallback sends. */
export const ASK_CHALLENGE_ATTEMPTS = 5;
export const ASK_CHALLENGE_RETRY_MS = 1500;

function defaultDelay(ms: number): Promise<void> {
	return new Promise((resolve) => setTimeout(resolve, ms));
}

function isRetryableWake(failure: unknown): boolean {
	return (
		failure instanceof HttpError &&
		failure.status === 503 &&
		failure.code === "session_not_running" &&
		failure.body.retryable === true
	);
}

function isAskRefusal(failure: unknown): boolean {
	// A 409 (`ask_not_answerable`, or a session that is gone) is the queue's
	// real refusal: nothing was sent, and the card shows the daemon's sentence.
	return failure instanceof HttpError && failure.status === 409;
}

function challengeFailureReason(failure: unknown): string {
	if (failure instanceof HttpError && failure.code === "session_not_running") {
		return "session_not_running";
	}
	return "proof_unavailable";
}

async function requestChallengeBounded(
	input: DeliverAskAnswerInput,
): Promise<string> {
	const { senders } = input;
	const attempts = Math.max(1, input.maxChallengeAttempts ?? ASK_CHALLENGE_ATTEMPTS);
	const retryDelayMs = input.retryDelayMs ?? ASK_CHALLENGE_RETRY_MS;
	const delay = senders.delay ?? defaultDelay;
	for (let attempt = 1; ; attempt += 1) {
		try {
			const reply = await senders.requestChallenge(input.sessionId, {
				action: ASK_ANSWER_CHALLENGE_ACTION,
				request_id: input.askId,
			});
			if (!reply || typeof reply.challenge !== "string" || !reply.challenge) {
				throw new Error("the session sent no challenge");
			}
			return reply.challenge;
		} catch (failure) {
			if (!isRetryableWake(failure) || attempt >= attempts) throw failure;
			input.onWaking?.();
			await delay(retryDelayMs);
		}
	}
}

function finish(
	reply: AskAnswerReplyLike,
	fallbackReason: string,
	signed: boolean,
): DeliveredAskAnswer {
	const proof = reply?.answer_proof;
	if (proof && typeof proof === "object") {
		if (proof.counted === true) {
			return { reply, counted: true, reason: "ok", signed };
		}
		const wireReason = typeof proof.reason === "string" ? proof.reason : "";
		/* The reply is what happened; when it only says `unsigned`, the local
		   reason is the more useful honest one (why this answer went plain). */
		const reason =
			(!wireReason || wireReason === "unsigned") && fallbackReason && fallbackReason !== "ok"
				? fallbackReason
				: wireReason || fallbackReason || "unsigned";
		return { reply, counted: false, reason, signed };
	}
	return {
		reply,
		counted: false,
		reason: fallbackReason && fallbackReason !== "ok" ? fallbackReason : "runtime_unsupported",
		signed,
	};
}

/**
 * Send one ask answer, signing it only when a proof would count here.
 *
 * THE ORDER IS THE CONTRACT:
 *  1. Not countable (forecast `counts: false`): no challenge is requested; the
 *     plain answer goes out exactly as it always did.
 *  2. Countable: request the challenge (retrying only the challenge while a
 *     wake answers `retryable: true`), sign the runtime's exact bytes, then
 *     send the answer once with the three proof fields.
 *  3. Challenge or signing failed for any reason except a 409 refusal: send
 *     the plain answer so the answer still arrives; the reply's `answer_proof`
 *     reports it did not count. A 409 is rethrown for the card's error line.
 *  4. The answer command itself is NEVER retried and never re-sent plain after
 *     it was sent: an answer must not reach the queue twice.
 */
export async function deliverAskAnswer(
	input: DeliverAskAnswerInput,
): Promise<DeliveredAskAnswer> {
	const { senders } = input;
	if (!input.mode.counts) {
		const reply = await senders.sendPlain(input.sessionId, input.command);
		return finish(reply, input.mode.reason, false);
	}

	let challenge: string;
	try {
		challenge = await requestChallengeBounded(input);
	} catch (failure) {
		if (isAskRefusal(failure)) throw failure;
		const reply = await senders.sendPlain(input.sessionId, input.command);
		return finish(reply, challengeFailureReason(failure), false);
	}

	let proof: AskProofFields;
	try {
		proof = await senders.sign({
			sessionId: input.sessionId,
			askId: input.askId,
			act: input.act,
			questions: input.questions,
			answers: input.answers ?? null,
			images: input.images ?? null,
			challenge,
		});
	} catch (failure) {
		const fallback = failure instanceof NotPairedError ? "unpaired" : "proof_unavailable";
		const reply = await senders.sendPlain(input.sessionId, input.command);
		return finish(reply, fallback, false);
	}

	const reply = await senders.sendWithProof(input.sessionId, {
		...input.command,
		...proof,
	});
	return finish(reply, "ok", true);
}

// ---------------------------------------------------------------------------
// Wording the outcome, and the notice shown before answering
// ---------------------------------------------------------------------------

/** The outcome-copy categories the reply/notice reasons fold into. Only the
    honest, actionable distinctions get their own sentence; everything else
    shares the plain "does not count" sentence. */
export type AnswerProofCopy =
	| "unpaired"
	| "file_only"
	| "no_key"
	| "not_running"
	| "not_counted";

export function answerProofCopy(reason: string): AnswerProofCopy {
	switch (reason) {
		case "unpaired":
		case "key_lost":
		case "device_refused":
			return "unpaired";
		case "operator_key_file_only":
			return "file_only";
		case "no_operator_key":
			return "no_key";
		case "session_not_running":
			return "not_running";
		default:
			return "not_counted";
	}
}
