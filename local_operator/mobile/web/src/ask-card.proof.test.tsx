// @vitest-environment happy-dom
//
// The ask card's signed-answer flow: the notice before answering, the silent
// signature when a proof would count, the plain fallback when it cannot, and
// the honest outcome sentence after the reply.
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { HttpError } from "./api";
import { AskCard } from "./components/ask-card";
import type { AskQuestion, PendingAsk, SessionProjection } from "./types";

const mocks = vi.hoisted(() => ({
	sendCommand: vi.fn(),
	sendCommandWithProof: vi.fn(),
	requestOperatorChallenge: vi.fn(),
	signAskAnswer: vi.fn(),
	readAskPairingState: vi.fn(),
	retainProjectionStream: vi.fn(() => () => {}),
	slot: { capabilities: null as unknown, projection: null as unknown, connected: true },
}));

vi.mock("./api", async (importOriginal) => {
	const actual = await importOriginal<typeof import("./api")>();
	return {
		...actual,
		sendCommand: mocks.sendCommand,
		sendCommandWithProof: mocks.sendCommandWithProof,
		requestOperatorChallenge: mocks.requestOperatorChallenge,
	};
});

vi.mock("./lib/ask-answer-proof", async (importOriginal) => {
	const actual = await importOriginal<typeof import("./lib/ask-answer-proof")>();
	return {
		...actual,
		signAskAnswer: mocks.signAskAnswer,
		readAskPairingState: mocks.readAskPairingState,
	};
});

vi.mock("./lib/operator-device", async (importOriginal) => {
	const actual = await importOriginal<typeof import("./lib/operator-device")>();
	return {
		...actual,
		storedCertificate: () => ({ certificate: "cert-1", keyId: "kid-1" }),
	};
});

vi.mock("./store", async (importOriginal) => {
	const actual = await importOriginal<typeof import("./store")>();
	return {
		...actual,
		useCapabilities: () => mocks.slot.capabilities,
		useProjection: () => ({ projection: mocks.slot.projection, connected: mocks.slot.connected }),
		retainProjectionStream: mocks.retainProjectionStream,
	};
});

const PROOF_FIELDS = {
	operator_sig: "30440220aa",
	operator_key_id: "kid-1",
	operator_cert: "cert-1",
};

function question(): AskQuestion {
	return {
		id: "q1",
		question: "Delete ~/scratch/build?",
		options: [
			{ label: "Yes, delete it", description: "" },
			{ label: "No, keep it", description: "" },
		],
		multi: false,
		secret: false,
		persist: false,
	};
}

function ask(patch: Partial<PendingAsk> = {}): PendingAsk {
	return {
		ask_id: "ask-1",
		created_at: 1,
		expires_at: Date.now() + 900_000,
		timeout_s: 900,
		urgent: false,
		status: "open",
		delivered: false,
		questions: [question()],
		...patch,
	};
}

function projectionWith(ask_proof: SessionProjection["ask_proof"]): SessionProjection {
	return { ask_proof } as unknown as SessionProjection;
}

const CAPABLE = { ask_answer_proof: { available: true, version: 1 } };

function renderCard(onSettled?: (...args: unknown[]) => void) {
	return render(
		<AskCard row={ask()} sessionId="s1" nowMs={Date.now()} onSettled={onSettled} retainProjection />
	);
}

function pickYesAndSend() {
	fireEvent.click(screen.getByRole("radio", { name: /Yes, delete it/ }));
	fireEvent.click(screen.getByRole("button", { name: /Send answer/ }));
}

beforeEach(() => {
	localStorage.clear();
	vi.clearAllMocks();
	mocks.slot.capabilities = CAPABLE;
	mocks.slot.connected = true;
	mocks.slot.projection = projectionWith({ counts: true, reason: "ok" });
	mocks.readAskPairingState.mockResolvedValue("paired");
	mocks.requestOperatorChallenge.mockResolvedValue({
		challenge: "ab".repeat(32),
		expires_s: 30,
		session_id: "s1",
		action: "answer",
		request_id: "ask-1",
	});
	mocks.signAskAnswer.mockResolvedValue(PROOF_FIELDS);
	mocks.sendCommand.mockResolvedValue({
		ok: true,
		detail: "answered",
		answer_proof: { counted: false, surface: "remote", reason: "unsigned" },
	});
	mocks.sendCommandWithProof.mockResolvedValue({
		ok: true,
		detail: "answered",
		answer_proof: { counted: true, surface: "phone", reason: "ok" },
	});
});

afterEach(() => {
	cleanup();
});

describe("AskCard signed answers", () => {
	it("shows no notice when a signature would count, and signs the answer silently", async () => {
		const settled = vi.fn();
		renderCard(settled);
		expect(mocks.retainProjectionStream).toHaveBeenCalledWith("s1");
		expect(screen.queryByTestId("ask-approval-notice")).toBeNull();
		const send = screen.getByRole("button", { name: /Send answer/ });
		expect(send.getAttribute("aria-describedby")).toBeNull();

		pickYesAndSend();
		await waitFor(() => expect(mocks.sendCommandWithProof).toHaveBeenCalledTimes(1));
		expect(mocks.requestOperatorChallenge).toHaveBeenCalledWith("s1", {
			action: "answer",
			request_id: "ask-1",
		});
		expect(mocks.signAskAnswer).toHaveBeenCalledWith(
			expect.objectContaining({
				sessionId: "s1",
				askId: "ask-1",
				act: "respond",
				challenge: "ab".repeat(32),
				answers: { q1: ["Yes, delete it"] },
			}),
		);
		expect(mocks.sendCommandWithProof).toHaveBeenCalledWith("s1", {
			op: "ask_respond",
			ask_id: "ask-1",
			answers: { q1: ["Yes, delete it"] },
			...PROOF_FIELDS,
		});
		expect(mocks.sendCommand).not.toHaveBeenCalled();
		await waitFor(() => expect(settled).toHaveBeenCalled());
		/* Counted: no "did not count" sentence is drawn. */
		expect(screen.queryByTestId("ask-answer-outcome")).toBeNull();
	});

	it("does not flash the notice before the retained projection's first snapshot", () => {
		mocks.slot.projection = null;
		mocks.slot.connected = false;
		renderCard();
		expect(screen.queryByTestId("ask-approval-notice")).toBeNull();
	});

	it("shows the notice before answering when ask_proof says counts false, and sends plain", async () => {
		mocks.slot.projection = projectionWith({ counts: false, reason: "operator_key_file_only" });
		renderCard();
		const notice = await screen.findByTestId("ask-approval-notice");
		expect(notice.textContent).toContain(
			"Your answer will reach the agent, but it won't count as approval to delete or move files. To approve that, answer on your computer.",
		);
		expect(notice.textContent).toContain(
			"Won't count as approval to delete or move files. Approve on your computer.",
		);
		const send = screen.getByRole("button", { name: /Send answer/ });
		expect(send.getAttribute("aria-describedby")).toBe(notice.id);
		const decline = screen.getByRole("button", { name: /Decline/ });
		expect(decline.getAttribute("aria-describedby")).toBe(notice.id);

		pickYesAndSend();
		await waitFor(() => expect(mocks.sendCommand).toHaveBeenCalledTimes(1));
		expect(mocks.requestOperatorChallenge).not.toHaveBeenCalled();
		expect(mocks.sendCommandWithProof).not.toHaveBeenCalled();
		await waitFor(() =>
			expect(screen.getByTestId("ask-answer-outcome").textContent).toContain(
				"doesn't count as approval to delete or move files",
			),
		);
		/* D3: once the after-send outcome exists the pre-answer notice is gone. */
		expect(screen.queryByTestId("ask-approval-notice")).toBeNull();
	});

	it("shows the notice when the projection has no ask_proof (runtime predates signed answers)", async () => {
		mocks.slot.projection = projectionWith(undefined);
		renderCard();
		expect(await screen.findByTestId("ask-approval-notice")).toBeTruthy();
	});

	it("shows the notice when this phone is not paired even if the computer would count it", async () => {
		mocks.readAskPairingState.mockResolvedValue("unpaired");
		renderCard();
		expect(await screen.findByTestId("ask-approval-notice")).toBeTruthy();
	});

	it("sends plain when unpaired and states that the answer did not count", async () => {
		mocks.readAskPairingState.mockResolvedValue("unpaired");
		const settled = vi.fn();
		renderCard(settled);
		await screen.findByTestId("ask-approval-notice");
		pickYesAndSend();
		await waitFor(() => expect(mocks.sendCommand).toHaveBeenCalledTimes(1));
		expect(mocks.requestOperatorChallenge).not.toHaveBeenCalled();
		expect(mocks.sendCommand).toHaveBeenCalledWith("s1", {
			op: "ask_respond",
			ask_id: "ask-1",
			answers: { q1: ["Yes, delete it"] },
		});
		await waitFor(() =>
			expect(screen.getByTestId("ask-answer-outcome").textContent).toContain(
				"this phone isn't paired for signed answers",
			),
		);
		expect(screen.getByTestId("ask-answer-outcome").textContent).toContain(
			"doesn't count as approval to delete or move files",
		);
		await waitFor(() =>
			expect(settled).toHaveBeenCalledWith("respond", {
				counted: false,
				reason: "unpaired",
			}),
		);
	});

	it("shows a waiting state while a retryable wake answers and completes the signed answer when it succeeds", async () => {
		mocks.requestOperatorChallenge
			.mockRejectedValueOnce(
				new HttpError(503, "could not wake", "session_not_running", { retryable: true }),
			)
			.mockResolvedValueOnce({
				challenge: "ab".repeat(32),
				expires_s: 30,
				session_id: "s1",
				action: "answer",
				request_id: "ask-1",
			});
		renderCard();
		pickYesAndSend();
		expect(
			await screen.findByText("Bringing the conversation up. This can take up to 30 s."),
		).toBeTruthy();
		const waitingSend = screen.getByRole("button", { name: /Send answer/ });
		expect((waitingSend as HTMLButtonElement).disabled).toBe(true);
		expect(waitingSend.className).toContain("bg-sunken");
		expect(waitingSend.className).not.toContain("bg-accent");
		await waitFor(() => expect(mocks.sendCommandWithProof).toHaveBeenCalledTimes(1), {
			timeout: 8000,
		});
		expect(mocks.requestOperatorChallenge).toHaveBeenCalledTimes(2);
		expect(mocks.sendCommand).not.toHaveBeenCalled();
	});

	it("falls back to the plain answer when the challenge fails, and states the outcome honestly", async () => {
		mocks.requestOperatorChallenge.mockRejectedValue(new HttpError(502, "bad gateway"));
		renderCard();
		for (let i = 0; i < 20 && !screen.queryByTestId("ask-approval-notice"); i += 1) {
			await Promise.resolve();
		}
		pickYesAndSend();
		await waitFor(() => expect(mocks.sendCommand).toHaveBeenCalledTimes(1));
		expect(mocks.sendCommandWithProof).not.toHaveBeenCalled();
		/* No raw engine text, no ReferenceError, no fake in-flight state. */
		expect(screen.queryByText(/HttpError is not defined/)).toBeNull();
		expect(screen.queryByText(/bad gateway/)).toBeNull();
		await waitFor(() =>
			expect(screen.getByTestId("ask-answer-outcome").textContent).toContain(
				"doesn't count as approval to delete or move files",
			),
		);
	});

	it("sends plain without retrying when the wake answers a non-retryable 503", async () => {
		mocks.requestOperatorChallenge.mockRejectedValue(
			new HttpError(503, "could not wake", "session_not_running", { retryable: false }),
		);
		renderCard();
		pickYesAndSend();
		await waitFor(() => expect(mocks.sendCommand).toHaveBeenCalledTimes(1));
		expect(mocks.requestOperatorChallenge).toHaveBeenCalledTimes(1);
		expect(mocks.sendCommandWithProof).not.toHaveBeenCalled();
		expect(screen.queryByText(/could not wake/)).toBeNull();
		await waitFor(() =>
			expect(screen.getByTestId("ask-answer-outcome").textContent).toContain(
				"doesn't count as approval to delete or move files",
			),
		);
	});

	it("falls back to the plain answer for a plain 409 challenge refusal with no code", async () => {
		mocks.requestOperatorChallenge.mockRejectedValue(
			new HttpError(409, "session not connected"),
		);
		renderCard();
		pickYesAndSend();
		await waitFor(() => expect(mocks.sendCommand).toHaveBeenCalledTimes(1));
		expect(mocks.requestOperatorChallenge).toHaveBeenCalledTimes(1);
		expect(mocks.sendCommandWithProof).not.toHaveBeenCalled();
		expect(screen.queryByText(/session not connected/)).toBeNull();
		await waitFor(() =>
			expect(screen.getByTestId("ask-answer-outcome").textContent).toContain(
				"doesn't count as approval to delete or move files",
			),
		);
	});

	it("surfaces a 409 refusal as the card's error and sends nothing", async () => {
		mocks.requestOperatorChallenge.mockRejectedValue(
			new HttpError(409, "already answered on another device", "ask_not_answerable"),
		);
		renderCard();
		pickYesAndSend();
		expect(await screen.findByText("already answered on another device")).toBeTruthy();
		expect(mocks.sendCommand).not.toHaveBeenCalled();
		expect(mocks.sendCommandWithProof).not.toHaveBeenCalled();
	});

	it("states honestly that the answer was sent but did not count when the reply says so", async () => {
		mocks.sendCommandWithProof.mockResolvedValue({
			ok: true,
			detail: "answered",
			answer_proof: { counted: false, surface: "remote", reason: "session_not_running" },
		});
		renderCard();
		pickYesAndSend();
		await waitFor(() =>
			expect(screen.getByTestId("ask-answer-outcome").textContent).toContain(
				"doesn't count as approval to delete or move files",
			),
		);
	});
});
