// @vitest-environment happy-dom
//
// The cross-conversation asks sheet and the after-send note: an ask opened the
// way notifications open it (currentSessionId "") retains its own session's
// projection and takes the signed path when that projection says a proof would
// count; the non-counted outcome note is cleared when the sheet closes.
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AsksSheet } from "./components/asks-sheet";
import type { PendingAsk, SessionProjection, SessionSummary } from "./types";

const mocks = vi.hoisted(() => ({
	getAsks: vi.fn(async () => ({ asks: [] as PendingAsk[] })),
	sendCommand: vi.fn(),
	sendCommandWithProof: vi.fn(),
	requestOperatorChallenge: vi.fn(),
	signAskAnswer: vi.fn(),
	readAskPairingState: vi.fn(async () => "paired"),
	retainProjectionStream: vi.fn(() => () => {}),
	projection: null as SessionProjection | null,
	capabilities: { ask_answer_proof: { available: true, version: 1 } } as unknown,
}));

vi.mock("./api", async (importOriginal) => {
	const actual = await importOriginal<typeof import("./api")>();
	return {
		...actual,
		getAsks: mocks.getAsks,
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
		useCapabilities: () => mocks.capabilities,
		useProjection: (sessionId: string) => ({
			projection: sessionId === "other-session" ? mocks.projection : null,
			connected: true,
		}),
		retainProjectionStream: mocks.retainProjectionStream,
		useSessions: () => ({ sessions: [] as SessionSummary[], connected: true, revision: 0 }),
		useAsksRevision: () => 0,
	};
});

function ask(patch: Partial<PendingAsk> = {}): PendingAsk {
	return {
		ask_id: "ask-1",
		session_id: "other-session",
		cwd: "/tmp/w",
		created_at: 1,
		expires_at: Date.now() + 600_000,
		timeout_s: 900,
		urgent: false,
		status: "open",
		delivered: false,
		questions: [
			{
				id: "q1",
				question: "ship the fix?",
				options: [
					{ label: "Yes", description: "" },
					{ label: "No", description: "" },
				],
				multi: false,
				secret: false,
				persist: false,
			},
		],
		...patch,
	};
}

beforeEach(() => {
	localStorage.clear();
	vi.clearAllMocks();
	mocks.projection = { ask_proof: { counts: true, reason: "ok" } } as unknown as SessionProjection;
	mocks.getAsks.mockResolvedValue({ asks: [ask()] });
	mocks.requestOperatorChallenge.mockResolvedValue({
		challenge: "ab".repeat(32),
		expires_s: 30,
		session_id: "other-session",
		action: "answer",
		request_id: "ask-1",
	});
	mocks.signAskAnswer.mockResolvedValue({
		operator_sig: "30440220aa",
		operator_key_id: "kid-1",
		operator_cert: "cert-1",
	});
	mocks.sendCommandWithProof.mockResolvedValue({
		ok: true,
		detail: "answered",
		answer_proof: { counted: true, surface: "phone", reason: "ok" },
	});
	mocks.sendCommand.mockResolvedValue({
		ok: true,
		detail: "answered",
		answer_proof: { counted: false, surface: "remote", reason: "unpaired" },
	});
});

afterEach(() => {
	cleanup();
});

describe("cross-conversation asks sheet signed answers", () => {
	it("retains the row's own projection and signs when it says a proof would count", async () => {
		render(<AsksSheet open onClose={() => {}} currentSessionId="" />);
		await screen.findByText("ship the fix?");
		expect(mocks.retainProjectionStream).toHaveBeenCalledWith("other-session");
		expect(screen.queryByTestId("ask-approval-notice")).toBeNull();
		fireEvent.click(screen.getByRole("radio", { name: /^Yes/ }));
		fireEvent.click(screen.getByRole("button", { name: /Send answer/ }));
		await waitFor(() => expect(mocks.sendCommandWithProof).toHaveBeenCalledTimes(1));
		expect(mocks.requestOperatorChallenge).toHaveBeenCalledWith("other-session", {
			action: "answer",
			request_id: "ask-1",
		});
		expect(mocks.signAskAnswer).toHaveBeenCalledWith(
			expect.objectContaining({
				sessionId: "other-session",
				askId: "ask-1",
				act: "respond",
				challenge: "ab".repeat(32),
			}),
		);
		expect(mocks.sendCommand).not.toHaveBeenCalled();
	});

	it("clears the non-counted outcome note when the sheet closes and reopens", async () => {
		mocks.projection = null;
		mocks.getAsks.mockResolvedValue({ asks: [ask({ session_id: "mine", ask_id: "a1" })] });
		const view = render(<AsksSheet open onClose={() => {}} currentSessionId="mine" />);
		await screen.findByText("ship the fix?");
		fireEvent.click(screen.getByRole("radio", { name: /^Yes/ }));
		fireEvent.click(screen.getByRole("button", { name: /Send answer/ }));
		await waitFor(() => expect(mocks.sendCommand).toHaveBeenCalledTimes(1));
		await waitFor(() => expect(screen.getByTestId("ask-answer-outcome-note")).toBeTruthy(), {
			timeout: 4000,
		});
		view.rerender(<AsksSheet open={false} onClose={() => {}} currentSessionId="mine" />);
		mocks.getAsks.mockResolvedValue({
			asks: [ask({ session_id: "mine", ask_id: "a2", questions: [{ ...ask().questions[0], question: "next question?" }] })],
		});
		view.rerender(<AsksSheet open onClose={() => {}} currentSessionId="mine" />);
		await screen.findByText("next question?");
		expect(screen.queryByTestId("ask-answer-outcome-note")).toBeNull();
		expect(screen.queryByText(/Your answer was sent, but it doesn't count/)).toBeNull();
	});
});
