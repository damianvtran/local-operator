/**
 * Signed ask answers, pinned against the runtime's own bytes.
 *
 * The golden vectors in `tests/fixtures/ask_answer_proof_vectors.json` are the
 * runtime's own (`asks/answer_proof.py` + `operator/verify.py`). They are
 * produced by the Python side, so a drift in a length prefix, a field order
 * or a default fails HERE rather than as a refused signature on a real phone.
 *
 * The delivery flow is exercised with injected senders so every branch the
 * card can hit is checked without a network: counted, not counted, unpaired,
 * a retryable wake, a failing challenge, a plain fallback, and proof that the
 * answer is never sent twice.
 */
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it, vi } from "vitest";
import { HttpError } from "../api";
import {
	ASK_CHALLENGE_ATTEMPTS,
	answerProofCopy,
	ASK_CHALLENGE_RETRY_MS,
	answersDigest,
	askAnswerDigests,
	askAnswerMessageBytes,
	askProofForecast,
	deliverAskAnswer,
	imagesDigest,
	questionsDigest,
	signAskAnswer,
	type AskAnswerImage,
	type AskAnswerMessageInput,
	type AskAnswerReplyLike,
	type AskAnswerSenders,
	type AskProofFields,
	type AskQuestionLike,
} from "./ask-answer-proof";
import {
	bytesToHex,
	derSignatureToRaw,
	forgetCertificate,
	hexToBytes,
	lengthPrefix,
	loadOrCreateDeviceKey,
	storeCertificate,
} from "./operator-device";

interface Vector {
	name: string;
	session_id: string;
	ask_id: string;
	act: AskAnswerMessageInput["act"];
	challenge: string;
	questions: AskQuestionLike[];
	answers: Record<string, string[]> | null;
	images: AskAnswerImage[] | null;
	expected: {
		questions_sha256: string;
		answers_sha256: string;
		images_sha256: string;
		message_hex: string;
	};
	signature_der_hex: string;
}

interface Fixture {
	domain_utf8: string;
	public_point_hex: string;
	vectors: Vector[];
}

const HERE = dirname(fileURLToPath(import.meta.url));
const fixture = JSON.parse(
	readFileSync(join(HERE, "../../../../../tests/fixtures/ask_answer_proof_vectors.json"), "utf-8"),
) as Fixture;

function inputFor(vector: Vector): AskAnswerMessageInput {
	return {
		sessionId: vector.session_id,
		askId: vector.ask_id,
		act: vector.act,
		questions: vector.questions,
		answers: vector.answers ?? null,
		images: vector.images ?? null,
		challenge: vector.challenge,
	};
}

describe("the ask-answer bytes agree with the runtime's golden vectors", () => {
	it("carries the same domain tag as the runtime", () => {
		const [beforeNull] = fixture.domain_utf8.split("\u0000");
		expect(beforeNull).toBe("lop-ask-answer-v1");
		expect(
			bytesToHex(
				new Uint8Array([...lengthPrefix(beforeNull)].slice(4)),
			),
		).toBe("6c6f702d61736b2d616e737765722d7631");
	});

	it.each(fixture.vectors.map((vector) => [vector.name, vector] as const))(
		"%s: digests and message bytes match exactly",
		async (_name, vector) => {
			const digests = await askAnswerDigests(inputFor(vector));
			expect(digests.questions).toBe(vector.expected.questions_sha256);
			expect(digests.answers).toBe(vector.expected.answers_sha256);
			expect(digests.images).toBe(vector.expected.images_sha256);
			const message = await askAnswerMessageBytes(inputFor(vector));
			expect(bytesToHex(message)).toBe(vector.expected.message_hex);
		},
	);

	it.each(fixture.vectors.map((vector) => [vector.name, vector] as const))(
		"%s: the fixture's Python-made signature verifies over our message bytes",
		async (_name, vector) => {
			const message = await askAnswerMessageBytes(inputFor(vector));
			const publicKey = await crypto.subtle.importKey(
				"raw",
				hexToBytes(fixture.public_point_hex) as unknown as ArrayBuffer,
				{ name: "ECDSA", namedCurve: "P-256" },
				false,
				["verify"],
			);
			const raw = derSignatureToRaw(hexToBytes(vector.signature_der_hex));
			expect(
				await crypto.subtle.verify(
					{ name: "ECDSA", hash: "SHA-256" },
					publicKey,
					raw as unknown as ArrayBuffer,
					message as unknown as ArrayBuffer,
				),
			).toBe(true);
		},
	);

	it("refuses an answer map that does not name every question and nothing else", async () => {
		const questions: AskQuestionLike[] = [{ id: "q1", question: "Ship it?" }];
		await expect(answersDigest(questions, {})).rejects.toThrow(/every question/);
		await expect(answersDigest(questions, { q1: ["yes"], q2: ["no"] })).rejects.toThrow(/every question/);
	});

	it("treats a non-index recommended as no recommendation, but refuses a bad recommended_all row and empty image bytes", async () => {
		/* Python's `_is_index` contract: `recommended` that is not an index signs as
		   its default (no recommendation), while a row inside `recommended_all` that
		   is not an index raises. */
		expect(
			await questionsDigest([{ id: "q1", question: "?", recommended: "0" }]),
		).toBe(await questionsDigest([{ id: "q1", question: "?" }]));
		await expect(
			questionsDigest([{ id: "q1", question: "?", recommended_all: [true] }]),
		).rejects.toThrow(/index/);
		await expect(
			imagesDigest([{ question_id: "q1", mime_type: "image/png", data_b64: "" }]),
		).rejects.toThrow(/bytes/);
	});
});

describe("whether a proof would count here (the up-front forecast)", () => {
	const capable = { ask_answer_proof: { available: true, version: 1 } };
	const counting = { counts: true, reason: "ok" };

	it("counts only with the relay capability, a runtime forecast of counts: true, and a paired phone", () => {
		expect(
			askProofForecast({ capabilities: capable, askProof: counting, pairing: "paired" }),
		).toEqual({ counts: true, reason: "ok" });
	});

	it("does not count on an older relay (no capability, or a version this build does not speak)", () => {
		expect(
			askProofForecast({ capabilities: null, askProof: counting, pairing: "paired" }),
		).toEqual({ counts: false, reason: "relay_unsupported" });
		expect(
			askProofForecast({
				capabilities: { ask_answer_proof: { available: true, version: 2 } },
				askProof: counting,
				pairing: "paired",
			}),
		).toEqual({ counts: false, reason: "relay_unsupported" });
	});

	it("does not count when the projection has no ask_proof (runtime predates signed answers)", () => {
		expect(
			askProofForecast({ capabilities: capable, askProof: null, pairing: "paired" }),
		).toEqual({ counts: false, reason: "runtime_unsupported" });
	});

	it("forwards the runtime's reason when counts is false", () => {
		expect(
			askProofForecast({
				capabilities: capable,
				askProof: { counts: false, reason: "operator_key_file_only" },
				pairing: "paired",
			}),
		).toEqual({ counts: false, reason: "operator_key_file_only" });
	});

	it("does not count when this phone is unpaired or lost its key", () => {
		expect(
			askProofForecast({ capabilities: capable, askProof: counting, pairing: "unpaired" }),
		).toEqual({ counts: false, reason: "unpaired" });
		expect(
			askProofForecast({ capabilities: capable, askProof: counting, pairing: "key_lost" }),
		).toEqual({ counts: false, reason: "key_lost" });
	});

	it("maps reasons to the honest outcome-copy categories without exposing tokens", () => {
		expect(answerProofCopy("unpaired")).toBe("unpaired");
		expect(answerProofCopy("device_refused")).toBe("unpaired");
		expect(answerProofCopy("operator_key_file_only")).toBe("file_only");
		expect(answerProofCopy("no_operator_key")).toBe("no_key");
		expect(answerProofCopy("session_not_running")).toBe("not_running");
		expect(answerProofCopy("signature_mismatch")).toBe("not_counted");
		expect(answerProofCopy("anything_else")).toBe("not_counted");
	});
});

describe("deliverAskAnswer", () => {
	const questions: AskQuestionLike[] = [
		{
			id: "q1",
			question: "Delete ~/scratch/build?",
			options: [{ label: "Yes", description: "" }, { label: "No", description: "" }],
		},
	];
	const command = { op: "ask_respond", ask_id: "ask-1", answers: { q1: ["Yes"] } };
	const proof: AskProofFields = {
		operator_sig: "30440220aa",
		operator_key_id: "kid-1",
		operator_cert: "cert-1",
	};
	const counting = { counts: true, reason: "ok" };

	function senders(overrides: Partial<AskAnswerSenders> = {}) {
		const base = {
			requestChallenge: vi.fn(async () => ({ challenge: "ab".repeat(32) })),
			sign: vi.fn(async () => proof),
			sendPlain: vi.fn(
				async (): Promise<AskAnswerReplyLike> => ({
					ok: true,
					detail: "answered",
					answer_proof: { counted: false, surface: "remote", reason: "unsigned" },
				}),
			),
			sendWithProof: vi.fn(
				async (): Promise<AskAnswerReplyLike> => ({
					ok: true,
					detail: "answered",
					answer_proof: { counted: true, surface: "phone", reason: "ok" },
				}),
			),
			delay: vi.fn(async () => {}),
		};
		return { ...base, ...overrides };
	}

	const baseInput = {
		sessionId: "s1",
		askId: "ask-1",
		act: "respond" as const,
		command,
		questions,
		answers: { q1: ["Yes"] },
		images: null,
	};

	it("requests an answer challenge, signs the exact content, and sends the three proof fields once", async () => {
		const s = senders();
		const result = await deliverAskAnswer({ ...baseInput, mode: counting, senders: s });
		expect(s.requestChallenge).toHaveBeenCalledTimes(1);
		expect(s.requestChallenge).toHaveBeenCalledWith("s1", {
			action: "answer",
			request_id: "ask-1",
		});
		expect(s.sign).toHaveBeenCalledTimes(1);
		expect(
			(s.sign as unknown as ReturnType<typeof vi.fn>).mock.calls[0][0],
		).toMatchObject({
			sessionId: "s1",
			askId: "ask-1",
			act: "respond",
			questions,
			answers: { q1: ["Yes"] },
			images: null,
			challenge: "ab".repeat(32),
		});
		expect(s.sendWithProof).toHaveBeenCalledTimes(1);
		expect(s.sendWithProof).toHaveBeenCalledWith("s1", { ...command, ...proof });
		expect(s.sendPlain).not.toHaveBeenCalled();
		expect(result).toMatchObject({ counted: true, reason: "ok", signed: true });
	});

	it("does not request a challenge when the forecast says no proof would count, and sends plain", async () => {
		const s = senders();
		const result = await deliverAskAnswer({
			...baseInput,
			mode: { counts: false, reason: "unpaired" },
			senders: s,
		});
		expect(s.requestChallenge).not.toHaveBeenCalled();
		expect(s.sign).not.toHaveBeenCalled();
		expect(s.sendWithProof).not.toHaveBeenCalled();
		expect(s.sendPlain).toHaveBeenCalledTimes(1);
		expect(s.sendPlain).toHaveBeenCalledWith("s1", command);
		/* The reply's "unsigned" is replaced by the local reason the answer went plain. */
		expect(result).toMatchObject({ counted: false, reason: "unpaired", signed: false });
	});

	it("reports the reply's own reason when the signed answer was not counted", async () => {
		const s = senders({
			sendWithProof: vi.fn(async () => ({
				ok: true,
				detail: "answered",
				answer_proof: { counted: false, surface: "remote", reason: "device_refused" },
			})),
		});
		const result = await deliverAskAnswer({ ...baseInput, mode: counting, senders: s });
		expect(result).toMatchObject({ counted: false, reason: "device_refused", signed: true });
	});

	it("retries the challenge while a wake answers retryable, then signs and sends once", async () => {
		const retryable = () =>
			new HttpError(503, "this conversation could not be woken to sign the answer", "session_not_running", {
				retryable: true,
			});
		const requestChallenge = vi
			.fn()
			.mockRejectedValueOnce(retryable())
			.mockRejectedValueOnce(retryable())
			.mockResolvedValueOnce({ challenge: "ab".repeat(32) });
		const s = senders({ requestChallenge });
		const onWaking = vi.fn();
		const result = await deliverAskAnswer({
			...baseInput,
			mode: counting,
			senders: s,
			onWaking,
			retryDelayMs: ASK_CHALLENGE_RETRY_MS,
		});
		expect(requestChallenge).toHaveBeenCalledTimes(3);
		expect(onWaking).toHaveBeenCalledTimes(2);
		expect(s.delay).toHaveBeenCalledTimes(2);
		expect((s.delay as ReturnType<typeof vi.fn>).mock.calls.map((call) => call[0])).toEqual([
			ASK_CHALLENGE_RETRY_MS,
			ASK_CHALLENGE_RETRY_MS * 2,
		]);
		expect(s.sign).toHaveBeenCalledTimes(1);
		expect(s.sendWithProof).toHaveBeenCalledTimes(1);
		expect(s.sendPlain).not.toHaveBeenCalled();
		expect(result).toMatchObject({ counted: true, reason: "ok" });
	});

	it("sends plain after the bounded challenge retries are exhausted, never the answer twice", async () => {
		const requestChallenge = vi.fn(async () => {
			throw new HttpError(503, "could not wake", "session_not_running", { retryable: true });
		});
		const s = senders({ requestChallenge });
		const result = await deliverAskAnswer({
			...baseInput,
			mode: counting,
			senders: s,
		});
		expect(requestChallenge).toHaveBeenCalledTimes(ASK_CHALLENGE_ATTEMPTS);
		expect(s.sendPlain).toHaveBeenCalledTimes(1);
		expect(s.sendWithProof).not.toHaveBeenCalled();
		expect(result).toMatchObject({ counted: false, reason: "session_not_running", signed: false });
	});

	it("falls back to the plain answer when the challenge fails for a non-409 reason", async () => {
		const s = senders({
			requestChallenge: vi.fn(async () => {
				throw new HttpError(502, "bad gateway");
			}),
		});
		const result = await deliverAskAnswer({ ...baseInput, mode: counting, senders: s });
		expect(s.sendPlain).toHaveBeenCalledTimes(1);
		expect(s.sendWithProof).not.toHaveBeenCalled();
		expect(result.counted).toBe(false);
	});

	it("does not retry a non-retryable 503 wake and falls back to the plain answer", async () => {
		const s = senders({
			requestChallenge: vi.fn(async () => {
				throw new HttpError(503, "could not wake", "session_not_running", { retryable: false });
			}),
		});
		const result = await deliverAskAnswer({ ...baseInput, mode: counting, senders: s });
		expect(s.requestChallenge).toHaveBeenCalledTimes(1);
		expect(s.delay).not.toHaveBeenCalled();
		expect(s.sendPlain).toHaveBeenCalledTimes(1);
		expect(s.sendWithProof).not.toHaveBeenCalled();
		expect(result).toMatchObject({
			counted: false,
			reason: "session_not_running",
			signed: false,
		});
	});

	it("surfaces a 409 refusal and sends nothing", async () => {
		const s = senders({
			requestChallenge: vi.fn(async () => {
				throw new HttpError(409, "already answered", "ask_not_answerable");
			}),
		});
		await expect(
			deliverAskAnswer({ ...baseInput, mode: counting, senders: s }),
		).rejects.toMatchObject({ status: 409, code: "ask_not_answerable" });
		expect(s.sendPlain).not.toHaveBeenCalled();
		expect(s.sendWithProof).not.toHaveBeenCalled();
	});

	it("falls back to the plain answer for a plain 409 (session not connected) without a code", async () => {
		const s = senders({
			requestChallenge: vi.fn(async () => {
				throw new HttpError(409, "session not connected");
			}),
		});
		const result = await deliverAskAnswer({ ...baseInput, mode: counting, senders: s });
		expect(s.sendPlain).toHaveBeenCalledTimes(1);
		expect(s.sendWithProof).not.toHaveBeenCalled();
		expect(result).toMatchObject({ counted: false, reason: "proof_unavailable", signed: false });
	});

	it("falls back to the plain answer when signing fails (e.g. the key was lost)", async () => {
		const s = senders({
			sign: vi.fn(async () => {
				throw new Error("not paired");
			}),
		});
		const result = await deliverAskAnswer({ ...baseInput, mode: counting, senders: s });
		expect(s.sendPlain).toHaveBeenCalledTimes(1);
		expect(s.sendWithProof).not.toHaveBeenCalled();
		expect(result).toMatchObject({ counted: false, reason: "proof_unavailable" });
	});

	it("never sends the answer twice when the signed send itself fails", async () => {
		const s = senders({
			sendWithProof: vi.fn(async () => {
				throw new Error("connection dropped");
			}),
		});
		await expect(
			deliverAskAnswer({ ...baseInput, mode: counting, senders: s }),
		).rejects.toThrow("connection dropped");
		expect(s.sendPlain).not.toHaveBeenCalled();
		expect(s.sendWithProof).toHaveBeenCalledTimes(1);
	});

	it("signs a decline with zero answers and zero images", async () => {
		const declineQuestions: AskQuestionLike[] = [{ id: "q1", question: "Delete?" }];
		const s = senders();
		const declineCommand = { op: "ask_decline", ask_id: "ask-1" };
		await deliverAskAnswer({
			sessionId: "s1",
			askId: "ask-1",
			act: "decline",
			command: declineCommand,
			questions: declineQuestions,
			answers: null,
			images: [{ question_id: "q1", mime_type: "image/png", data_b64: "aGk=" }],
			mode: counting,
			senders: s,
		});
		const signedInput = (s.sign as unknown as ReturnType<typeof vi.fn>).mock
			.calls[0][0] as AskAnswerMessageInput;
		expect(signedInput.act).toBe("decline");
		expect(signedInput.answers).toBeNull();
		const digests = await askAnswerDigests(signedInput);
		expect(digests.answers).toBe(await answersDigest([], {}));
		expect(digests.images).toBe(await imagesDigest(null));
		expect(s.sendWithProof).toHaveBeenCalledWith("s1", { ...declineCommand, ...proof });
	});
});

describe("signAskAnswer", () => {
	it("signs the exact ask-answer bytes with this device's key, verifiable by WebCrypto", async () => {
		localStorage.clear();
		try {
			/* happy-dom/node has no IndexedDB, so the key lives in the module's
			   memory slot: create it BEFORE the certificate exists, exactly as a
			   paired browser has both halves present. */
			const key = await loadOrCreateDeviceKey();
			storeCertificate("operator-signed-cert", "0123456789abcdef0123456789abcdef");
			const vector = fixture.vectors[0];
			const input = inputFor(vector);
			const fields = await signAskAnswer(input);
			expect(fields.operator_key_id).toBe("0123456789abcdef0123456789abcdef");
			expect(fields.operator_cert).toBe("operator-signed-cert");
			expect(fields.operator_sig).toMatch(/^[0-9a-f]+$/);

			const message = await askAnswerMessageBytes(input);
			expect(bytesToHex(message)).toBe(vector.expected.message_hex);
			const publicKey = await crypto.subtle.importKey(
				"raw",
				key.point as unknown as ArrayBuffer,
				{ name: "ECDSA", namedCurve: "P-256" },
				false,
				["verify"],
			);
			const raw = derSignatureToRaw(hexToBytes(fields.operator_sig));
			expect(
				await crypto.subtle.verify(
					{ name: "ECDSA", hash: "SHA-256" },
					publicKey,
					raw as unknown as ArrayBuffer,
					message as unknown as ArrayBuffer,
				),
			).toBe(true);
		} finally {
			forgetCertificate();
		}
	});
});
