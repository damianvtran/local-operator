// @vitest-environment happy-dom
//
// The composer's voice mic against a stubbed recorder + transcription endpoint:
// visibility from capabilities, record → stop → APPEND (no clobber), cancel
// (no request), the permission-denied copy, the failure-copy split, Enter and
// Send inert while a take is live, and the send envelope carrying the
// provenance. happy-dom has no MediaRecorder or getUserMedia, so both are
// stubbed here — which is exactly the seam the design says cannot be
// unit-proven end to end (QA owns the real-engine cell).
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { useState } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import * as api from "./api";
import { Composer } from "./components/composer";
import type { Capabilities, SessionProjection } from "./types";

vi.mock("./api", async (importOriginal) => {
	const actual = await importOriginal<typeof import("./api")>();
	return {
		...actual,
		getCommands: vi.fn(async () => ({ commands: [] })),
		getSkills: vi.fn(async () => ({ skills: [] })),
		getModels: vi.fn(async () => ({ models: [] })),
		// The composer's working-directory chip asks for the home path on every
		// mount. Unmocked, that was a real fetch to happy-dom's localhost:3000
		// (the ECONNREFUSED noise in every run of this file).
		getDirectories: vi.fn(async () => ({ home: "/home/test", recent: [] })),
		sendCommand: vi.fn(async (_sessionId: string, _op: Record<string, unknown>) => ({
			ok: true,
			detail: "",
		})),
		transcribeAudio: vi.fn(async (_blob: Blob) => ({
			text: "",
			provider: "",
			model: null as string | null,
			path: "",
		})),
		createTranscriptionSession: vi.fn(async () => ({
			session_id: "tsess_1111-2222",
			status: "open",
		})),
		appendTranscriptionSessionChunk: vi.fn(async () => ({
			session_id: "tsess_1111-2222",
			chunk_index: 0,
			text: "",
			skipped_silence: false,
			silence_skipped_secs: 0,
			path: "provider_stt_radient",
		})),
		completeTranscriptionSession: vi.fn(async () => ({
			session_id: "tsess_1111-2222",
			status: "completed",
			text: "",
			path: "provider_stt_radient",
		})),
		cancelTranscriptionSession: vi.fn(async () => ({
			session_id: "tsess_1111-2222",
			status: "cancelled",
		})),
	};
});

const mockedSendCommand = vi.mocked(api.sendCommand);
const mockedTranscribe = vi.mocked(api.transcribeAudio);
const mockedCreateSession = vi.mocked(api.createTranscriptionSession);
const mockedAppendChunk = vi.mocked(api.appendTranscriptionSessionChunk);
const mockedCompleteSession = vi.mocked(api.completeTranscriptionSession);
const mockedCancelSession = vi.mocked(api.cancelTranscriptionSession);

let capabilitySlot: Capabilities | null = null;
vi.mock("./store", async (importOriginal) => {
	const actual = await importOriginal<typeof import("./store")>();
	return {
		...actual,
		useDraft: () => useState(""),
		useCapabilities: () => capabilitySlot,
	};
});

class FakeRecorder {
	static instances: FakeRecorder[] = [];
	static supported = ["audio/webm;codecs=opus"];

	state: "inactive" | "recording" = "inactive";
	mimeType: string;
	ondataavailable: ((event: { data: Blob }) => void) | null = null;
	onstop: (() => void) | null = null;

	constructor(
		readonly stream: unknown,
		options?: { mimeType?: string },
	) {
		this.mimeType = options?.mimeType ?? "";
		FakeRecorder.instances.push(this);
	}

	static isTypeSupported(mime: string): boolean {
		return FakeRecorder.supported.includes(mime);
	}

	start(): void {
		this.state = "recording";
	}

	stop(): void {
		this.state = "inactive";
		this.onstop?.();
	}

	/** Simulate the timeslice's buffered data arriving. */
	emitChunk(text: string): void {
		this.ondataavailable?.({ data: new Blob([text], { type: this.mimeType }) });
	}
}

let trackStop: ReturnType<typeof vi.fn>;
const getUserMedia = vi.fn();

function projection(): SessionProjection {
	return {
		session_id: "s1",
		pid: 1,
		kind: "tui",
		conversation_name: "Voice",
		cwd: "",
		model_label: "",
		model_selector: "",
		effort: "",
		effort_ladder: [],
		streaming: false,
		activity: "",
		activity_started_s: 0,
		stop_reason: "completed",
		queued_count: 0,
		ended: false,
		degraded: false,
		transcript: [],
		todos: [],
		subagents: [],
		pending: null,
		pending_count: 0,
		usage: {},
		version: 1,
	} as unknown as SessionProjection;
}

function composer(pid = "p1") {
	return (
		<Composer
			ended={false}
			pid={pid}
			projection={projection()}
			onOpenModels={() => {}}
			onReturnToModels={() => {}}
			onOpenEffort={() => {}}
			effortOpen={false}
			onCloseEffort={() => {}}
		/>
	);
}

function renderComposer() {
	return render(composer());
}

function field(): HTMLTextAreaElement {
	return screen.getByPlaceholderText("Ask anything…") as HTMLTextAreaElement;
}

function availableCapability(): Capabilities {
	return { stt: { available: true, path: "provider_stt_radient", reason: "" } };
}

/** React's scheduler runs passive effects from a setImmediate task queued at commit; a task queued now runs after it. */
function flushPassiveEffects(): Promise<void> {
	return new Promise((resolve) => setImmediate(resolve));
}

/** Click the mic and wait for the recording state; returns the live recorder. */
async function startRecording(): Promise<FakeRecorder> {
	fireEvent.click(screen.getByRole("button", { name: "start voice input" }));
	await waitFor(() => expect(screen.getByRole("button", { name: "stop and transcribe" })).toBeTruthy());
	// The button is in the DOM at COMMIT; the window-level Enter listener is a
	// passive effect that runs a scheduler task later. A key sent in that gap is
	// lost, so let React flush before the test acts.
	await flushPassiveEffects();
	return FakeRecorder.instances.at(-1)!;
}

async function dictate(
	transcript: { text: string; path: string },
	chunk = "audio-bytes",
): Promise<void> {
	mockedTranscribe.mockResolvedValueOnce({
		text: transcript.text,
		provider: "radient",
		model: null,
		path: transcript.path,
	});
	const recorder = await startRecording();
	recorder.emitChunk(chunk);
	fireEvent.click(screen.getByRole("button", { name: "stop and transcribe" }));
}

beforeEach(() => {
	FakeRecorder.instances = [];
	capabilitySlot = availableCapability();
	trackStop = vi.fn();
	getUserMedia.mockResolvedValue({ getTracks: () => [{ stop: trackStop }] });
	vi.stubGlobal("MediaRecorder", FakeRecorder);
	vi.stubGlobal("isSecureContext", true);
	Object.defineProperty(navigator, "mediaDevices", {
		configurable: true,
		value: { getUserMedia },
	});
});

afterEach(() => {
	cleanup();
	localStorage.clear();
	vi.clearAllMocks();
	// clearAllMocks keeps the mockResolvedValueOnce queue, so a test that fails
	// before consuming its queued reply would hand it to the NEXT test: one
	// flake became eleven red tests (CI run 45130125496). Reset drops the
	// queue and restores the factory reply.
	mockedTranscribe.mockReset();
	mockedSendCommand.mockReset();
	vi.unstubAllGlobals();
	Object.defineProperty(navigator, "mediaDevices", { configurable: true, value: undefined });
});

describe("mic visibility", () => {
	it("is hidden when the daemon sends no capabilities (an older daemon)", () => {
		capabilitySlot = null;
		renderComposer();
		expect(screen.queryByRole("button", { name: "start voice input" })).toBeNull();
	});

	it("is hidden when the daemon says no path is available", () => {
		capabilitySlot = { stt: { available: false, path: null, reason: "no key" } };
		renderComposer();
		expect(screen.queryByRole("button", { name: "start voice input" })).toBeNull();
	});

	it("is hidden in an insecure context", () => {
		vi.stubGlobal("isSecureContext", false);
		renderComposer();
		expect(screen.queryByRole("button", { name: "start voice input" })).toBeNull();
	});

	it("is shown when a path is available and the browser can record", () => {
		renderComposer();
		expect(screen.getByRole("button", { name: "start voice input" })).toBeTruthy();
	});
});

describe("microphone acquisition", () => {
	function holdPermission() {
		let grant!: (stream: unknown) => void;
		getUserMedia.mockReturnValueOnce(new Promise((resolve) => { grant = resolve; }));
		return grant;
	}

	it("keeps the first request and its first chunk when tapped again during startup", async () => {
		const grant = holdPermission();
		renderComposer();
		const mic = screen.getByRole("button", { name: "start voice input" });
		expect(getUserMedia).not.toHaveBeenCalled();
		fireEvent.click(mic);
		expect(getUserMedia).toHaveBeenCalledOnce();
		fireEvent.click(mic);
		const stream = { getTracks: () => [{ stop: trackStop }] };
		grant(stream);
		await screen.findByRole("button", { name: "stop and transcribe" });
		expect(getUserMedia).toHaveBeenCalledOnce();
		expect(FakeRecorder.instances[0].stream).toBe(stream);
		FakeRecorder.instances[0].emitChunk("first");
		fireEvent.click(screen.getByRole("button", { name: "stop and transcribe" }));
		await waitFor(() => expect(mockedTranscribe).toHaveBeenCalledOnce());
		expect(await mockedTranscribe.mock.calls[0][0].text()).toBe("first");
		expect(trackStop).toHaveBeenCalledOnce();
	});

	it.each(["unmount", "conversation switch"])("releases a late grant after %s without starting capture", async (action) => {
		const grant = holdPermission();
		const view = renderComposer();
		fireEvent.click(screen.getByRole("button", { name: "start voice input" }));
		if (action === "unmount") view.unmount();
		else view.rerender(composer("p2"));
		grant({ getTracks: () => [{ stop: trackStop }] });
		await waitFor(() => expect(trackStop).toHaveBeenCalledOnce());
		expect(FakeRecorder.instances).toHaveLength(0);
	});

	it("discards a late grant after a send without disturbing the retry", async () => {
		const grant = holdPermission();
		renderComposer();
		fireEvent.change(field(), { target: { value: "typed" } });
		fireEvent.click(screen.getByRole("button", { name: "start voice input" }));
		fireEvent.click(screen.getByRole("button", { name: "send" }));
		const current = await startRecording();
		const lateStop = vi.fn();
		grant({ getTracks: () => [{ stop: lateStop }] });
		await waitFor(() => expect(lateStop).toHaveBeenCalledOnce());
		expect(FakeRecorder.instances).toEqual([current]);
		expect(trackStop).not.toHaveBeenCalled();
	});

	it("releases a failed recorder start and permits another press", async () => {
		const start = vi.spyOn(FakeRecorder.prototype, "start").mockImplementationOnce(() => {
			throw new DOMException("start failed", "NotSupportedError");
		});
		try {
			renderComposer();
			fireEvent.click(screen.getByRole("button", { name: "start voice input" }));
			await waitFor(() => expect(trackStop).toHaveBeenCalledOnce());
			expect(mockedTranscribe).not.toHaveBeenCalled();
			expect((await startRecording()).state).toBe("recording");
		} finally {
			start.mockRestore();
		}
	});

	it("ignores a cancelled recorder's queued events after a retry", async () => {
		renderComposer();
		const old = await startRecording();
		const queuedStop = old.onstop;
		old.onstop = null;
		fireEvent.click(screen.getByRole("button", { name: "cancel recording" }));
		const current = await startRecording();
		current.emitChunk("new");
		old.emitChunk("discarded");
		queuedStop?.();
		expect(trackStop).toHaveBeenCalledOnce();
		expect(mockedTranscribe).not.toHaveBeenCalled();
		fireEvent.click(screen.getByRole("button", { name: "stop and transcribe" }));
		await waitFor(() => expect(mockedTranscribe).toHaveBeenCalledOnce());
		expect(await mockedTranscribe.mock.calls[0][0].text()).toBe("new");
	});
});

describe("record → transcribe → append", () => {
	it("appends a dictation into an empty draft and sends it as dictated", async () => {
		renderComposer();
		await dictate({ text: "hello world", path: "provider_stt_radient" });

		await waitFor(() => expect(field().value).toBe("hello world"));
		const blob = mockedTranscribe.mock.calls[0]![0] as Blob;
		expect(blob.type).toBe("audio/webm;codecs=opus");

		fireEvent.click(screen.getByRole("button", { name: "send" }));
		await waitFor(() => expect(mockedSendCommand).toHaveBeenCalledOnce());
		const envelope = mockedSendCommand.mock.calls[0]![1] as Record<string, unknown>;
		expect(envelope.input_mode).toBe("dictated");
		expect(envelope.input_path).toBe("provider_stt_radient");
	});

	it("appends into a TYPED draft and sends it as mixed", async () => {
		renderComposer();
		fireEvent.change(field(), { target: { value: "note:" } });
		await dictate({ text: "spoken words", path: "provider_stt_radient" });

		await waitFor(() => expect(field().value).toBe("note: spoken words"));

		fireEvent.click(screen.getByRole("button", { name: "send" }));
		await waitFor(() => expect(mockedSendCommand).toHaveBeenCalledOnce());
		const envelope = mockedSendCommand.mock.calls[0]![1] as Record<string, unknown>;
		expect(envelope.input_mode).toBe("mixed");
		expect(envelope.input_path).toBe("provider_stt_radient");
	});

	it("a reopened window after clearing the draft annotates as typed", async () => {
		renderComposer();
		await dictate({ text: "hello", path: "provider_stt_radient" });
		await waitFor(() => expect(field().value).toBe("hello"));

		// The user clears the box: the provenance window ends with the draft.
		fireEvent.change(field(), { target: { value: "" } });
		fireEvent.change(field(), { target: { value: "fresh typing" } });

		fireEvent.click(screen.getByRole("button", { name: "send" }));
		await waitFor(() => expect(mockedSendCommand).toHaveBeenCalledOnce());
		const envelope = mockedSendCommand.mock.calls[0]![1] as Record<string, unknown>;
		expect(envelope.input_mode).toBe("typed");
		expect(envelope.input_path).toBeUndefined();
	});

	it("reveals the appended span without focusing the field (U1)", async () => {
		renderComposer();
		fireEvent.change(field(), { target: { value: "line one\nline two" } });
		const ta = field();
		// happy-dom computes no layout, so give the field the geometry a long draft
		// has in the browser: the append must scroll the appended span into view.
		Object.defineProperty(ta, "scrollHeight", { configurable: true, value: 480 });
		const focusSpy = vi.spyOn(ta, "focus");

		await dictate({ text: "tail words", path: "provider_stt_radient" });

		await waitFor(() => expect(ta.scrollTop).toBe(480));
		expect(focusSpy).not.toHaveBeenCalled();
		expect(document.activeElement).not.toBe(ta);
	});

	it("announces the append politely without stealing focus (U3)", async () => {
		renderComposer();
		await dictate({ text: "hello world", path: "provider_stt_radient" });

		await waitFor(() => expect(field().value).toBe("hello world"));
		expect(screen.getByText("Transcript added")).toBeTruthy();
		expect(document.activeElement).not.toBe(field());
	});
});

describe("cancel, refusal and failure", () => {
	it("cancel releases the tracks, discards the result and makes no request", async () => {
		renderComposer();
		const recorder = await startRecording();
		recorder.emitChunk("audio-bytes");

		fireEvent.click(screen.getByRole("button", { name: "cancel recording" }));

		await waitFor(() => expect(screen.getByRole("button", { name: "start voice input" })).toBeTruthy());
		expect(trackStop).toHaveBeenCalled();
		expect(mockedTranscribe).not.toHaveBeenCalled();
		expect(field().value).toBe("");
	});

	it("names the browser-settings fix when the microphone is blocked", async () => {
		getUserMedia.mockRejectedValueOnce(new DOMException("denied", "NotAllowedError"));
		renderComposer();

		fireEvent.click(screen.getByRole("button", { name: "start voice input" }));

		await waitFor(() =>
			expect(
				screen.getByText(
					"Microphone access is blocked for this site. Allow it in your browser settings and try again.",
				),
			).toBeTruthy(),
		);
		expect(mockedTranscribe).not.toHaveBeenCalled();
	});

	it("shows the daemon's own sentence for an actionable refusal", async () => {
		mockedTranscribe.mockRejectedValueOnce(
			new (await import("./api")).HttpError(422, "Unsupported audio format: audio/x-garbage."),
		);
		renderComposer();
		const recorder = await startRecording();
		recorder.emitChunk("audio-bytes");
		fireEvent.click(screen.getByRole("button", { name: "stop and transcribe" }));

		await waitFor(() =>
			expect(screen.getByText("Unsupported audio format: audio/x-garbage.")).toBeTruthy(),
		);
		// The mic is usable again — a failed attempt is not a disabled control.
		expect(screen.getByRole("button", { name: "start voice input" })).toBeTruthy();
	});

	it("offers Retry for an upstream/transient failure instead of a bare try-again line", async () => {
		mockedTranscribe.mockRejectedValueOnce(
			new (await import("./api")).HttpError(502, "Transcription failed upstream."),
		);
		renderComposer();
		const recorder = await startRecording();
		recorder.emitChunk("audio-bytes");
		fireEvent.click(screen.getByRole("button", { name: "stop and transcribe" }));

		await waitFor(() => expect(screen.getByText("Transcription failed")).toBeTruthy());
		expect(screen.getByRole("button", { name: "retry transcription" })).toBeTruthy();
		expect(screen.getByRole("button", { name: "discard recording" })).toBeTruthy();
		/* The server's upstream prose belongs in the daemon log, not on the phone. */
		expect(screen.queryByText("Transcription failed upstream.")).toBeNull();
	});
});

describe("interaction with send", () => {
	/* Before the Send recording slot, the disc at the Send spot (and Enter) sent the
	   typed draft and THREW THE TAKE AWAY. The disc now sends the take
	   (composer.send-recording.test.tsx); Enter during a take is the desktop's
	   "Insert transcript": stop, transcribe, put the words in the box, send nothing. */
	it("Enter while recording stops the take and inserts the transcript without sending", async () => {
		renderComposer();
		fireEvent.change(field(), { target: { value: "typed text" } });
		mockedTranscribe.mockResolvedValueOnce({ text: "spoken", provider: "radient", model: null, path: "provider_stt_radient" });
		const recorder = await startRecording();
		recorder.emitChunk("audio-bytes");

		fireEvent.keyDown(field(), { key: "Enter" });

		await waitFor(() => expect(field().value).toBe("typed text spoken"));
		expect(recorder.state).toBe("inactive");
		expect(mockedTranscribe).toHaveBeenCalledOnce();
		expect(mockedSendCommand).not.toHaveBeenCalled();
	});

	it("Enter with focus outside the box (window level) also inserts the transcript", async () => {
		renderComposer();
		mockedTranscribe.mockResolvedValueOnce({ text: "spoken", provider: "radient", model: null, path: "provider_stt_radient" });
		const recorder = await startRecording();
		recorder.emitChunk("audio-bytes");

		fireEvent.keyDown(document.body, { key: "Enter" });

		await waitFor(() => expect(field().value).toBe("spoken"));
		expect(recorder.state).toBe("inactive");
		expect(mockedSendCommand).not.toHaveBeenCalled();
	});

	it("Enter on a focused button keeps that button's own action (Enter on cancel is not Insert)", async () => {
		renderComposer();
		const recorder = await startRecording();
		recorder.emitChunk("audio-bytes");

		fireEvent.keyDown(screen.getByRole("button", { name: "cancel recording" }), { key: "Enter" });
		await new Promise((r) => setTimeout(r, 0));

		expect(mockedTranscribe).not.toHaveBeenCalled();
		expect(recorder.state).toBe("recording");
	});

	it("Shift+Enter during a take is not claimed (it stays the box's newline key)", async () => {
		renderComposer();
		const recorder = await startRecording();
		recorder.emitChunk("audio-bytes");

		fireEvent.keyDown(field(), { key: "Enter", shiftKey: true });
		await new Promise((r) => setTimeout(r, 0));

		expect(mockedTranscribe).not.toHaveBeenCalled();
		expect(recorder.state).toBe("recording");
	});

	it("Enter when not recording is not claimed: it still sends the typed draft", async () => {
		renderComposer();
		fireEvent.change(field(), { target: { value: "typed text" } });
		fireEvent.keyDown(field(), { key: "Enter" });
		await waitFor(() => expect(mockedSendCommand).toHaveBeenCalledOnce());
		expect(mockedTranscribe).not.toHaveBeenCalled();
	});

	it("the 120 s cap stops the recorder rather than discarding", async () => {
		vi.useFakeTimers();
		try {
			renderComposer();
			mockedTranscribe.mockResolvedValueOnce({
				text: "capped",
				provider: "radient",
				model: null,
				path: "provider_stt_radient",
			});
			fireEvent.click(screen.getByRole("button", { name: "start voice input" }));
			// Flush the getUserMedia microtask chain without running the clock.
			await vi.advanceTimersByTimeAsync(0);
			const recorder = FakeRecorder.instances.at(-1)!;
			expect(recorder.state).toBe("recording");
			recorder.emitChunk("audio-bytes");

			// The cap fires stopDictation — NOT a discard: the recorder stops and
			// the clip is transcribed.
			await vi.advanceTimersByTimeAsync(120_000);
			await vi.advanceTimersByTimeAsync(0);

			expect(recorder.state).toBe("inactive");
			expect(mockedTranscribe).toHaveBeenCalledOnce();
			expect(field().value).toBe("capped");
		} finally {
			vi.useRealTimers();
		}
	});
});

describe("empty transcript, discards and cancels", () => {
	it("answers an empty transcript with one non-alarming sentence (D2)", async () => {
		renderComposer();
		await dictate({ text: "", path: "provider_stt_radient" });

		await waitFor(() =>
			expect(screen.getByText("Didn't catch that — try again.")).toBeTruthy(),
		);
		expect(field().value).toBe("");
	});

	it("Enter while transcribing sends nothing: the old draft cannot overtake the words in flight", async () => {
		renderComposer();
		fireEvent.change(field(), { target: { value: "typed text" } });
		let held:
			| ((v: { text: string; provider: string; model: string | null; path: string }) => void)
			| undefined;
		mockedTranscribe.mockImplementationOnce(
			() => new Promise((resolve) => { held = resolve; }),
		);
		const recorder = await startRecording();
		recorder.emitChunk("audio-bytes");
		fireEvent.click(screen.getByRole("button", { name: "stop and transcribe" }));
		await screen.findByText("Transcribing…");

		fireEvent.keyDown(field(), { key: "Enter" });
		fireEvent.keyDown(document.body, { key: "Enter" });
		/* The disc is inert too: a press would abort the request and send the old draft. */
		expect((screen.getByRole("button", { name: "send" }) as HTMLButtonElement).disabled).toBe(true);
		expect(mockedSendCommand).not.toHaveBeenCalled();

		held!({ text: "more", provider: "radient", model: null, path: "provider_stt_radient" });
		await waitFor(() => expect(field().value).toBe("typed text more"));
		expect(mockedSendCommand).not.toHaveBeenCalled();
		/* Enter did not stop or discard the take: the one request was the tap's. */
		expect(mockedTranscribe).toHaveBeenCalledOnce();
	});

	it("cancels an in-flight transcription from the status row (U5)", async () => {
		renderComposer();
		let held:
			| ((v: { text: string; provider: string; model: string | null; path: string }) => void)
			| undefined;
		mockedTranscribe.mockImplementationOnce(
			() =>
				new Promise((resolve) => {
					held = resolve;
				}),
		);
		const recorder = await startRecording();
		recorder.emitChunk("audio-bytes");
		fireEvent.click(screen.getByRole("button", { name: "stop and transcribe" }));

		const cancel = await screen.findByRole("button", { name: "cancel transcription" });
		expect(screen.getByText("Transcribing…")).toBeTruthy();
		const signal = (mockedTranscribe.mock.calls[0]![1] as { signal: AbortSignal }).signal;
		expect(signal.aborted).toBe(false);

		fireEvent.click(cancel);

		expect(signal.aborted).toBe(true);
		await waitFor(() =>
			expect(screen.getByRole("button", { name: "start voice input" })).toBeTruthy(),
		);

		// The late answer is still dropped after the next take has started.
		const current = await startRecording();
		await act(async () => {
			held!({ text: "too late", provider: "radient", model: null, path: "provider_stt_radient" });
		});
		expect(field().value).toBe("");
		expect(current.state).toBe("recording");
		expect(screen.getByRole("button", { name: "stop and transcribe" })).toBeTruthy();
	});
});

/** One recording whose transcription fails with `error`. */
async function failTake(error: unknown, chunk = "audio-bytes"): Promise<void> {
	mockedTranscribe.mockRejectedValueOnce(error);
	const recorder = await startRecording();
	recorder.emitChunk(chunk);
	fireEvent.click(screen.getByRole("button", { name: "stop and transcribe" }));
	await screen.findByRole("alert");
}

const retryControl = () => screen.getByRole("button", { name: "retry transcription" });
const discardControl = () => screen.getByRole("button", { name: "discard recording" });

/* The failed take is KEPT in place (design: a refused recording is recoverable)
   rather than dropped with the alert row's dismiss. These pin the four things
   that must stay true of that state: the same bytes go back, a retry never
   sends, the take outlives one failed retry, and every release path frees it. */
describe("a failed take: Retry, Discard, and what cannot be retried", () => {
	it("resends THE SAME blob through the success path on Retry, and never sends", async () => {
		renderComposer();
		await failTake(new api.HttpError(502, "Transcription failed upstream."));
		expect(screen.getByText("Transcription failed")).toBeTruthy();

		mockedTranscribe.mockResolvedValueOnce({
			text: "hello",
			provider: "radient",
			model: null,
			path: "provider_stt_radient",
		});
		fireEvent.click(retryControl());

		await waitFor(() => expect(field().value).toBe("hello"));
		expect(mockedTranscribe).toHaveBeenCalledTimes(2);
		const first = mockedTranscribe.mock.calls[0]!;
		const second = mockedTranscribe.mock.calls[1]!;
		/* The take itself, not a re-recording; a FRESH controller for the retry. */
		expect(second[0]).toBe(first[0]);
		expect((second[1] as { signal: AbortSignal }).signal).not.toBe(
			(first[1] as { signal: AbortSignal }).signal,
		);
		/* The success path ran — the completion line, no auto-send. */
		expect(screen.getByText("Transcript added")).toBeTruthy();
		expect(mockedSendCommand).not.toHaveBeenCalled();
		expect(screen.queryByText("Transcription failed")).toBeNull();
	});

	it("keeps the take and still offers Retry when the retry fails too", async () => {
		renderComposer();
		await failTake(new api.HttpError(502, "Transcription failed upstream."));
		mockedTranscribe.mockRejectedValueOnce(new api.HttpError(502, "Transcription failed upstream."));
		fireEvent.click(retryControl());

		await waitFor(() => expect(mockedTranscribe).toHaveBeenCalledTimes(2));
		await waitFor(() => expect(screen.getByText("Transcription failed")).toBeTruthy());
		expect(retryControl()).toBeTruthy();
	});

	it("offers Retry for a tunnel 5xx too: every 5xx is transient, as on the desktop", async () => {
		renderComposer();
		/* A tunnel's own 504 is the class the old [500, 502] pair dropped: it is
		   an upstream wait, not an answer to the request, so the same bytes are
		   worth sending again. */
		await failTake(new api.HttpError(504, "gateway timeout"));

		expect(screen.getByText("Transcription failed")).toBeTruthy();
		expect(retryControl()).toBeTruthy();
	});

	it("an unknown non-5xx status keeps Discard alone and does not promise 'Try again'", async () => {
		renderComposer();
		await failTake(new api.HttpError(418, "I'm a teapot"));

		expect(screen.getByText("Transcription failed")).toBeTruthy();
		/* The row draws no Retry here, so its copy must not offer one. */
		expect(screen.queryByText(/Try again/)).toBeNull();
		expect(screen.queryByRole("button", { name: "retry transcription" })).toBeNull();
		expect(discardControl()).toBeTruthy();
	});

	it("hands focus to the status row and the row STAYS focusable while it is rendered", async () => {
		renderComposer();
		await failTake(new api.HttpError(502, "Transcription failed upstream."));
		const row = screen.getByRole("alert").parentElement as HTMLElement;
		/* Script-focusable only, and already so while the failure is shown. */
		expect(row.getAttribute("tabindex")).toBe("-1");
		const retry = retryControl();
		retry.focus();
		/* Registered BEFORE the click: the Retry press calls the endpoint
		   synchronously, so a later `mockResolvedValueOnce` would arrive after the
		   retry already took the default (empty) answer. */
		mockedTranscribe.mockResolvedValueOnce({
			text: "hello",
			provider: "radient",
			model: null,
			path: "provider_stt_radient",
		});
		fireEvent.click(retry);

		await waitFor(() => expect(screen.getByText("Transcribing…")).toBeTruthy());
		/* A real browser drops focus to <body> when the focused button unmounts;
		   that strands a hardware keyboard's place in the form. */
		expect(document.activeElement).not.toBe(document.body);
		expect(document.activeElement).toBe(row);

		/* THE HANDOFF TARGET MUST OUTLIVE THE FAILURE STATE. Retry clears
		   `dictationFailure`, and Chrome resets activeElement to <body> the instant
		   the focused element loses its tabIndex (Gecko keeps it, so this is
		   invisible outside a real Chrome). happy-dom never moves focus for a
		   removed tabIndex, so the attribute IS the check that discriminates:
		   conditional tabIndex fails the two assertions below on the Retry render. */
		expect(row.getAttribute("tabindex")).toBe("-1");

		await waitFor(() => expect(field().value).toBe("hello"));
		/* Past the transcribing state, the row is still the same element and still
		   holds focus: the outcome notice keeps it mounted. */
		expect(screen.getByText("Transcript added")).toBeTruthy();
		expect(document.activeElement).toBe(row);
		expect(row.getAttribute("tabindex")).toBe("-1");
	});

	it("rings both actions for a keyboard and keeps them 44 px apart", async () => {
		renderComposer();
		await failTake(new api.HttpError(502, "Transcription failed upstream."));

		for (const control of [retryControl(), discardControl()]) {
			expect(control.className).toContain("focus-visible:outline-2");
			expect(control.className).toContain("min-h-11");
		}
		/* D1: Retry is a quiet bordered pill, Discard bare, and the pair reads as
		   two targets rather than one run of text. */
		expect(retryControl().className).toContain("rounded-full");
		expect(retryControl().parentElement?.className).toContain("gap-4");
	});

	it("Discard frees the take: no request, no row, nothing left to retry", async () => {
		renderComposer();
		await failTake(new api.HttpError(502, "Transcription failed upstream."));
		fireEvent.click(discardControl());

		expect(screen.queryByText("Transcription failed")).toBeNull();
		expect(screen.queryByRole("button", { name: "retry transcription" })).toBeNull();
		expect(mockedTranscribe).toHaveBeenCalledOnce();
	});

	it("a 402 keeps the daemon's own sentence and offers Discard alone", async () => {
		renderComposer();
		const sentence =
			"Transcription is unavailable: your Radient credit balance is too low. Add credits to continue.";
		await failTake(new api.HttpError(402, sentence));

		expect(screen.getByText(sentence)).toBeTruthy();
		expect(screen.queryByRole("button", { name: "retry transcription" })).toBeNull();
		expect(discardControl()).toBeTruthy();
	});

	it("a 503 (no executable path) offers Discard alone: a retry answers the same way", async () => {
		renderComposer();
		await failTake(new api.HttpError(503, "Voice input isn't available on this machine."));

		expect(screen.getByText("Voice input isn't available on this machine.")).toBeTruthy();
		expect(screen.queryByRole("button", { name: "retry transcription" })).toBeNull();
	});

	it("a 413 explains the tunnel's cap and refuses to retry", async () => {
		renderComposer();
		await failTake(new api.HttpError(413, "request exceeds 10 MiB"));

		expect(
			screen.getByText("That recording is too long to send. Discard it and record a shorter one."),
		).toBeTruthy();
		expect(screen.queryByRole("button", { name: "retry transcription" })).toBeNull();
		expect(discardControl()).toBeTruthy();
	});

	it("a retained take over the tunnel's 10 MiB cap is not retried, whatever the refusal says", async () => {
		renderComposer();
		/* The daemon's own cap is 20 MiB, so this take passed the client's checks and
		   the gateway's 413 is the only bound that can stop it — retrying would ask
		   the user to wait for the same answer. */
		await failTake(new api.HttpError(502, "Transcription failed upstream."), "x".repeat(10 * 1024 * 1024 + 1));

		expect(
			screen.getByText("That recording is too long to send. Discard it and record a shorter one."),
		).toBeTruthy();
		expect(screen.queryByRole("button", { name: "retry transcription" })).toBeNull();
	});

	it("a new take releases the failed one", async () => {
		renderComposer();
		await failTake(new api.HttpError(502, "Transcription failed upstream."));

		fireEvent.click(screen.getByRole("button", { name: "start voice input" }));
		await waitFor(() => expect(screen.getByRole("button", { name: "stop and transcribe" })).toBeTruthy());

		expect(screen.queryByText("Transcription failed")).toBeNull();
		expect(screen.queryByRole("button", { name: "retry transcription" })).toBeNull();
	});

	it("a route change (another conversation) releases the failed take", async () => {
		const { rerender } = renderComposer();
		await failTake(new api.HttpError(502, "Transcription failed upstream."));

		rerender(
			<Composer
				ended={false}
				pid="p2"
				projection={projection()}
				onOpenModels={() => {}}
				onReturnToModels={() => {}}
				onOpenEffort={() => {}}
				effortOpen={false}
				onCloseEffort={() => {}}
			/>,
		);

		expect(screen.queryByText("Transcription failed")).toBeNull();
		expect(screen.queryByRole("button", { name: "retry transcription" })).toBeNull();
	});

	it("announces the failure as an alert and keeps the controls path-sized", async () => {
		renderComposer();
		await failTake(new api.HttpError(502, "Transcription failed upstream."));

		const alert = screen.getByRole("alert");
		expect(alert.textContent).toContain("Transcription failed");
		expect(retryControl().className).toContain("min-h-11");
		expect(discardControl().className).toContain("min-h-11");
	});
});

describe("long-form chunked transcription sessions", () => {
	function sessionCapability(overrides: Partial<NonNullable<Capabilities["stt_sessions"]>> = {}): Capabilities {
		return {
			stt: { available: true, path: "provider_stt_radient", reason: "" },
			stt_sessions: {
				available: true,
				max_chunk_bytes: 20 * 1024 * 1024,
				chunk_rotation_s: 30,
				...overrides,
			},
		};
	}

	beforeEach(() => {
		capabilitySlot = sessionCapability();
		mockedCreateSession.mockReset();
		mockedAppendChunk.mockReset();
		mockedCompleteSession.mockReset();
		mockedCancelSession.mockReset();
		mockedCreateSession.mockResolvedValue({
			session_id: "tsess_1111-2222",
			state: "open",
		});
		mockedAppendChunk.mockResolvedValue({
			session_id: "tsess_1111-2222",
			chunk_index: 0,
			text: "",
			skipped_silence: false,
			silence_skipped_secs: 0,
			path: "provider_stt_radient",
		});
		mockedCompleteSession.mockResolvedValue({
			session_id: "tsess_1111-2222",
			state: "completed",
			text: "",
			chunks: [],
			path: "provider_stt_radient",
		});
		mockedCancelSession.mockResolvedValue({
			session_id: "tsess_1111-2222",
			status: "cancelled",
		});
	});

	afterEach(() => {
		vi.useRealTimers();
	});

	it("stays on single-shot /api/transcribe when capabilities.stt_sessions.available is false", async () => {
		capabilitySlot = sessionCapability({ available: false });
		mockedTranscribe.mockResolvedValueOnce({
			text: "Single shot only.",
			provider: "radient",
			model: null,
			path: "provider_stt_radient",
		});

		renderComposer();
		const recorder = await startRecording();
		recorder.emitChunk("single-shot");
		fireEvent.click(screen.getByRole("button", { name: "stop and transcribe" }));

		await waitFor(() => expect(field().value).toBe("Single shot only."));
		expect(mockedCreateSession).not.toHaveBeenCalled();
		expect(mockedTranscribe).toHaveBeenCalledOnce();
	});

	it("rotates fresh MediaRecorders every 30 s past 2 minutes on ONE live stream and streams chunks without duplicating PR #782 /complete text", async () => {
		vi.useFakeTimers();
		mockedAppendChunk
			.mockResolvedValueOnce({ chunk_index: 0, text: "Minute zero." })
			.mockResolvedValueOnce({ chunk_index: 1, text: "Half minute." })
			.mockResolvedValueOnce({ chunk_index: 2, text: "One minute." })
			.mockResolvedValueOnce({ chunk_index: 3, text: "Ninety seconds." })
			.mockResolvedValueOnce({ chunk_index: 4, text: "Past two minutes." });
		mockedCompleteSession.mockResolvedValueOnce({
			session_id: "tsess_1111-2222",
			state: "completed",
			text: "Minute zero. Half minute. One minute. Ninety seconds. Past two minutes. Final words.",
			billed_secs_total: 148,
			cost_usd_total: 0.0082,
			silence_skipped_secs_total: 12,
			chunks: [
				{ chunk_index: 0, is_flush: false, text: "Minute zero." },
				{ chunk_index: 1, is_flush: false, text: "Half minute." },
				{ chunk_index: 2, is_flush: false, text: "One minute." },
				{ chunk_index: 3, is_flush: false, text: "Ninety seconds." },
				{ chunk_index: 4, is_flush: false, text: "Past two minutes." },
				{ chunk_index: 5, is_flush: true, text: "Final words." },
			],
		});

		renderComposer();
		await act(async () => {
			fireEvent.click(screen.getByRole("button", { name: "start voice input" }));
			await Promise.resolve();
			await Promise.resolve();
		});

		expect(mockedCreateSession).toHaveBeenCalledOnce();
		expect(getUserMedia).toHaveBeenCalledOnce();
		expect(FakeRecorder.instances).toHaveLength(1);

		// Simulate 4 rotations -> 2 min 30 s (150 s, well beyond the 120 s legacy ceiling!).
		for (let i = 0; i < 4; i++) {
			const live = FakeRecorder.instances.at(-1)!;
			live.emitChunk(`container-${i}`);
			await act(async () => {
				vi.advanceTimersByTime(30_000);
				await Promise.resolve();
				await Promise.resolve();
			});
		}

		// Still ONE getUserMedia stream, 5 distinct MediaRecorder instances, zero track stops yet.
		expect(getUserMedia).toHaveBeenCalledOnce();
		expect(FakeRecorder.instances).toHaveLength(5);
		expect(trackStop).not.toHaveBeenCalled();
		// Progressive streaming populated the draft AND NEVER auto-sent!
		expect(field().value).toContain("Minute zero.");
		expect(field().value).toContain("Ninety seconds.");
		expect(mockedSendCommand).not.toHaveBeenCalled();
		// Elapsed timer reflects >2:00 cleanly with role="timer", aria-live="off", tabular-nums.
		const timer = screen.getByRole("timer");
		expect(timer.textContent).toContain("Recording 2:00");
		expect(timer.getAttribute("aria-live")).toBe("off");
		expect(timer.className).toContain("tabular-nums");

		// Finish recording on chunk 4 (at 2:30).
		FakeRecorder.instances.at(-1)!.emitChunk("container-4");
		await act(async () => {
			vi.advanceTimersByTime(30_000);
			await Promise.resolve();
			await Promise.resolve();
		});
		await act(async () => {
			fireEvent.click(screen.getByRole("button", { name: "finish recording" }));
			await Promise.resolve();
			await Promise.resolve();
			await Promise.resolve();
		});

		expect(mockedAppendChunk).toHaveBeenCalledTimes(5);
		expect(mockedCompleteSession).toHaveBeenCalledWith(
			"tsess_1111-2222",
			expect.objectContaining({ chatSessionId: "s1" }),
		);
		// ZERO duplication of chunks 0..4, ONLY flush chunk 5 appended!
		expect(field().value).toBe(
			"Minute zero. Half minute. One minute. Ninety seconds. Past two minutes. Final words.",
		);
		expect(mockedSendCommand).not.toHaveBeenCalled();
		expect(trackStop).toHaveBeenCalledOnce();
	});

	it("does not duplicate already-streamed chunks when PR #782 /complete has NO trailing flush and honours chunk_rotation_s", async () => {
		vi.useFakeTimers();
		capabilitySlot = sessionCapability({ chunk_rotation_s: 15 });
		mockedAppendChunk
			.mockResolvedValueOnce({ chunk_index: 0, text: "First fifteen seconds.", silence_skipped_secs_total: 6 })
			.mockResolvedValueOnce({ chunk_index: 1, text: "Second segment." });
		mockedCompleteSession.mockResolvedValueOnce({
			session_id: "tsess_1111-2222",
			state: "completed",
			text: "First fifteen seconds. Second segment.",
			silence_skipped_secs_total: 10,
			chunks: [
				{ chunk_index: 0, is_flush: false, text: "First fifteen seconds." },
				{ chunk_index: 1, is_flush: false, text: "Second segment." },
			],
		});

		renderComposer();
		await act(async () => {
			fireEvent.click(screen.getByRole("button", { name: "start voice input" }));
			await Promise.resolve();
			await Promise.resolve();
		});

		FakeRecorder.instances.at(-1)!.emitChunk("seg-15s");
		await act(async () => {
			vi.advanceTimersByTime(15_000);
			await Promise.resolve();
			await Promise.resolve();
		});
		expect(FakeRecorder.instances).toHaveLength(2);
		expect(screen.getByText("6s silence skipped")).toBeTruthy();

		FakeRecorder.instances.at(-1)!.emitChunk("seg-final");
		await act(async () => {
			fireEvent.click(screen.getByRole("button", { name: "finish recording" }));
			await Promise.resolve();
			await Promise.resolve();
			await Promise.resolve();
		});

		expect(field().value).toBe("First fifteen seconds. Second segment.");
	});

	it("supports Pause and Resume with distinct paused mic styling, WCAG 2.5.3 Finish labels, and keyboard focus retention", async () => {
		mockedAppendChunk
			.mockResolvedValueOnce({ chunk_index: 0, text: "Before pause." })
			.mockResolvedValueOnce({ chunk_index: 1, text: "After resume." });
		mockedCompleteSession.mockResolvedValueOnce({
			state: "completed",
			text: "Before pause. After resume.",
			chunks: [
				{ chunk_index: 0, is_flush: false, text: "Before pause." },
				{ chunk_index: 1, is_flush: false, text: "After resume." },
			],
		});

		renderComposer();
		const first = await startRecording();
		first.emitChunk("seg-0");

		// D5: Finish visible text matches accessible name "finish recording" in recording state too.
		const finishWhileRecording = screen.getByRole("button", { name: "finish recording" });
		expect(finishWhileRecording.textContent).toBe("Finish");
		expect(finishWhileRecording.className).toContain("min-w-11");
		const pauseBtn = screen.getByRole("button", { name: "pause recording" });
		expect(pauseBtn.className).toContain("min-w-11");
		// D4: Dedicated sr-only live region exists and announced recording start.
		const liveRegion = document.querySelector("[data-dictation-live]");
		expect(liveRegion?.getAttribute("role")).toBe("status");
		expect(liveRegion?.getAttribute("aria-live")).toBe("polite");
		expect(liveRegion?.textContent).toBe("Recording started");

		pauseBtn.focus();
		fireEvent.click(pauseBtn);
		await waitFor(() => expect(screen.getByText(/Paused /)).toBeTruthy());
		await waitFor(() => expect(field().value).toBe("Before pause."));
		expect(trackStop).not.toHaveBeenCalled();

		// D4: Focus moves to the persistent dictation status row (never <body> or <textarea>).
		const statusRow = document.querySelector("[data-dictation-paused-badge]")?.closest("[tabindex='-1']");
		expect(document.activeElement).toBe(statusRow);
		expect(document.activeElement).not.toBe(field());
		// D7: Paused badge carries tabular-nums.
		expect(document.querySelector("[data-dictation-paused-badge]")?.className).toContain("tabular-nums");
		// D5: Mic button in paused state is calm neutral (NOT danger-red).
		const pausedMic = screen.getByRole("button", { name: "stop and transcribe" });
		expect(pausedMic.className).not.toContain("bg-danger-wash");
		expect(pausedMic.className).toContain("bg-sunken");
		// D6: No ml-auto on action container (uses ms-auto).
		const resumeBtn = screen.getByRole("button", { name: "resume recording" });
		expect(resumeBtn.closest(".ms-auto")).toBeTruthy();
		expect(document.querySelector(".ml-auto")).toBeNull();

		fireEvent.click(resumeBtn);
		await waitFor(() => expect(screen.getByRole("button", { name: "pause recording" })).toBeTruthy());
		expect(document.activeElement).toBe(statusRow);
		expect(getUserMedia).toHaveBeenCalledOnce();
		expect(FakeRecorder.instances).toHaveLength(2);

		FakeRecorder.instances.at(-1)!.emitChunk("seg-1");
		fireEvent.click(screen.getByRole("button", { name: "finish recording" }));
		expect(document.activeElement).toBe(statusRow);

		await waitFor(() => expect(field().value).toBe("Before pause. After resume."));
		expect(mockedCompleteSession).toHaveBeenCalledOnce();
		expect(mockedSendCommand).not.toHaveBeenCalled();
		expect(trackStop).toHaveBeenCalledOnce();
	});

	it("handles 410 session_expired and 403 forbidden fatally while preserving already-appended draft text", async () => {
		mockedAppendChunk
			.mockResolvedValueOnce({ chunk_index: 0, text: "Saved text." })
			.mockRejectedValueOnce(new api.HttpError(410, "Transcription session expired.", "session_expired"));

		renderComposer();
		const first = await startRecording();
		first.emitChunk("seg-0");
		fireEvent.click(screen.getByRole("button", { name: "pause recording" }));
		await waitFor(() => expect(field().value).toBe("Saved text."));

		fireEvent.click(screen.getByRole("button", { name: "resume recording" }));
		await waitFor(() => expect(screen.getByRole("button", { name: "pause recording" })).toBeTruthy());
		FakeRecorder.instances.at(-1)!.emitChunk("seg-1");
		fireEvent.click(screen.getByRole("button", { name: "pause recording" }));

		await waitFor(() => expect(screen.getByText("Transcription session expired.")).toBeTruthy());
		expect(field().value).toBe("Saved text.");
		expect(screen.queryByRole("button", { name: "retry transcription" })).toBeNull();
		expect(trackStop).toHaveBeenCalledOnce();
	});

	it("handles 403 forbidden chunk refusal fatally while preserving draft text", async () => {
		mockedAppendChunk.mockRejectedValueOnce(
			new api.HttpError(403, "Transcription access denied.", "forbidden"),
		);

		renderComposer();
		fireEvent.change(field(), { target: { value: "Existing notes." } });
		const first = await startRecording();
		first.emitChunk("seg-0");
		fireEvent.click(screen.getByRole("button", { name: "pause recording" }));

		await waitFor(() => expect(screen.getByText("Transcription access denied.")).toBeTruthy());
		expect(field().value).toBe("Existing notes.");
		expect(screen.queryByRole("button", { name: "retry transcription" })).toBeNull();
		expect(trackStop).toHaveBeenCalledOnce();
	});

	it("halts uploads cleanly on exhausted transient chunk retries without advancing into 409 and shows live warning immediately", async () => {
		vi.useFakeTimers();
		mockedAppendChunk
			.mockResolvedValueOnce({ chunk_index: 0, text: "Chunk zero preserved." })
			.mockRejectedValueOnce(new api.HttpError(502, "upstream fail"))
			.mockRejectedValueOnce(new api.HttpError(502, "upstream fail"))
			.mockRejectedValueOnce(new api.HttpError(502, "upstream fail"));
		mockedCompleteSession.mockResolvedValueOnce({
			state: "completed",
			text: "Chunk zero preserved.",
			chunks: [{ chunk_index: 0, is_flush: false, text: "Chunk zero preserved." }],
		});

		renderComposer();
		await act(async () => {
			fireEvent.click(screen.getByRole("button", { name: "start voice input" }));
			await Promise.resolve();
			await Promise.resolve();
		});

		// Chunk 0 succeeds at 30 s.
		FakeRecorder.instances.at(-1)!.emitChunk("seg-0");
		await act(async () => {
			vi.advanceTimersByTime(30_000);
			await Promise.resolve();
			await Promise.resolve();
		});
		expect(field().value).toBe("Chunk zero preserved.");

		// Chunk 1 rotates at 60 s and fails all 3 attempts (500 ms + 1500 ms backoff).
		FakeRecorder.instances.at(-1)!.emitChunk("seg-1");
		await act(async () => {
			vi.advanceTimersByTime(30_000);
			await Promise.resolve();
		});
		// Emit data on the active recorder 2 too, proving it will NEVER be uploaded as chunk_index 2!
		FakeRecorder.instances.at(-1)!.emitChunk("seg-2-must-not-409");
		await act(async () => {
			await vi.advanceTimersByTimeAsync(2_500);
		});

		// Chunk 1 tried 3 times (total 4 append calls: 1 for chunk 0 + 3 for chunk 1), ZERO calls with chunkIndex 2!
		expect(mockedAppendChunk).toHaveBeenCalledTimes(4);
		expect(
			mockedAppendChunk.mock.calls.some(([, , opts]) => (opts as { chunkIndex: number }).chunkIndex === 2),
		).toBe(false);
		// Paused cleanly with live warning immediately visible and NO fatal alert crash.
		expect(screen.queryByRole("alert")).toBeNull();
		expect(document.querySelector("[data-dictation-warning]")?.textContent).toBe(
			"A segment failed to transcribe. Keep dictating or stop to review.",
		);
		expect(field().value).toBe("Chunk zero preserved.");

		// Finish stops cleanly with zero 409 error and keeps the draft intact.
		await act(async () => {
			fireEvent.click(screen.getByRole("button", { name: "finish recording" }));
			await Promise.resolve();
			await Promise.resolve();
			await Promise.resolve();
		});
		expect(field().value).toBe("Chunk zero preserved.");
		expect(screen.queryByRole("alert")).toBeNull();
	});

	it("shows a post-stop error (not 'Keep dictating...') when /complete fails after voiced chunks", async () => {
		mockedAppendChunk.mockResolvedValueOnce({ chunk_index: 0, text: "Already captured." });
		mockedCompleteSession.mockRejectedValueOnce(new api.HttpError(502, "gateway error"));

		renderComposer();
		const first = await startRecording();
		first.emitChunk("seg-0");
		fireEvent.click(screen.getByRole("button", { name: "finish recording" }));

		await waitFor(() => expect(screen.getByText("Transcription failed")).toBeTruthy());
		expect(screen.queryByText(/Keep dictating/)).toBeNull();
		expect(field().value).toBe("Already captured.");
	});

	it("gracefully degrades to single-shot /api/transcribe on 501 transcription_sessions_disabled with zero lost audio", async () => {
		mockedCreateSession.mockRejectedValueOnce(
			new api.HttpError(501, "Sessions disabled", "transcription_sessions_disabled"),
		);
		mockedTranscribe.mockResolvedValueOnce({
			text: "Fallback worked cleanly.",
			provider: "radient",
			model: null,
			path: "provider_stt_radient",
		});

		renderComposer();
		const recorder = await startRecording();
		// Wait for 501 fallback to settle while the user is still speaking.
		await waitFor(() => expect(screen.getByRole("button", { name: "cancel recording" })).toBeTruthy());
		expect(screen.queryByRole("alert")).toBeNull();

		recorder.emitChunk("single-shot-audio");
		fireEvent.click(screen.getByRole("button", { name: "stop and transcribe" }));

		await waitFor(() => expect(field().value).toBe("Fallback worked cleanly."));
		expect(mockedTranscribe).toHaveBeenCalledOnce();
		expect(mockedAppendChunk).not.toHaveBeenCalled();
		expect(screen.queryByRole("alert")).toBeNull();
	});

	it("transcribes each intact segment blob sequentially when paused/resumed before 501 fallback settles (never concatenates containers)", async () => {
		let rejectCreate!: (err: unknown) => void;
		mockedCreateSession.mockImplementationOnce(
			() => new Promise((_resolve, reject) => { rejectCreate = reject; }),
		);
		mockedTranscribe
			.mockResolvedValueOnce({
				text: "First intact segment.",
				provider: "radient",
				model: null,
				path: "provider_stt_radient",
			})
			.mockResolvedValueOnce({
				text: "Second intact segment.",
				provider: "radient",
				model: null,
				path: "provider_stt_radient",
			});

		renderComposer();
		const first = await startRecording();
		first.emitChunk("container-header-0");
		fireEvent.click(screen.getByRole("button", { name: "pause recording" }));
		await waitFor(() => expect(screen.getByRole("button", { name: "resume recording" })).toBeTruthy());

		fireEvent.click(screen.getByRole("button", { name: "resume recording" }));
		await waitFor(() => expect(screen.getByRole("button", { name: "pause recording" })).toBeTruthy());
		const second = FakeRecorder.instances.at(-1)!;
		second.emitChunk("container-header-1");

		// Now 501 settles while segment 1 is active (segment 0 is already queued).
		await act(async () => {
			rejectCreate(new api.HttpError(501, "Sessions disabled", "transcription_sessions_disabled"));
			await Promise.resolve();
			await Promise.resolve();
		});

		fireEvent.click(screen.getByRole("button", { name: "stop and transcribe" }));

		await waitFor(() => expect(field().value).toBe("First intact segment. Second intact segment."));
		expect(mockedTranscribe).toHaveBeenCalledTimes(2);
		expect(await (mockedTranscribe.mock.calls[0]![0] as Blob).text()).toBe("container-header-0");
		expect(await (mockedTranscribe.mock.calls[1]![0] as Blob).text()).toBe("container-header-1");
		expect(mockedAppendChunk).not.toHaveBeenCalled();
	});

	it("handles pure-silence chunks smoothly and displays the silence-saved pill with bg-sunken when >= 5s skipped", async () => {
		vi.useFakeTimers();
		mockedAppendChunk
			.mockResolvedValueOnce({
				chunk_index: 0,
				text: "",
				skipped_silence: true,
				silence_skipped_secs: 28,
			})
			.mockResolvedValueOnce({
				chunk_index: 1,
				text: "Now speaking.",
				skipped_silence: false,
				silence_skipped_secs: 2,
			});

		renderComposer();
		await act(async () => {
			fireEvent.click(screen.getByRole("button", { name: "start voice input" }));
			await Promise.resolve();
			await Promise.resolve();
		});

		FakeRecorder.instances.at(-1)!.emitChunk("silent-chunk");
		await act(async () => {
			vi.advanceTimersByTime(30_000);
			await Promise.resolve();
			await Promise.resolve();
		});

		expect(screen.queryByRole("alert")).toBeNull();
		const silencePill = screen.getByText("28s silence skipped");
		expect(silencePill).toBeTruthy();
		expect(silencePill.className).toContain("bg-sunken");
		expect(field().value).toBe("");

		FakeRecorder.instances.at(-1)!.emitChunk("voiced-chunk");
		await act(async () => {
			fireEvent.click(screen.getByRole("button", { name: "finish recording" }));
			await Promise.resolve();
			await Promise.resolve();
			await Promise.resolve();
		});

		expect(field().value).toBe("Now speaking.");
		expect(screen.queryByRole("alert")).toBeNull();
	});

	it("renders a single bounded editable long-transcript card (hides textarea when collapsed, never duplicates <p>, never auto-collapses while focused)", async () => {
		const bigText = Array.from({ length: 400 }, (_, i) => `meetingword${i}`).join(" ");
		expect(bigText.length).toBeGreaterThan(2_000);
		mockedAppendChunk.mockResolvedValueOnce({ chunk_index: 0, text: bigText });
		mockedCompleteSession.mockResolvedValueOnce({
			state: "completed",
			text: bigText,
			chunks: [{ chunk_index: 0, is_flush: false, text: bigText }],
		});

		renderComposer();
		const recorder = await startRecording();
		recorder.emitChunk("long-chunk");
		fireEvent.click(screen.getByRole("button", { name: "finish recording" }));

		await waitFor(() => expect(screen.getByText("400 words dictated")).toBeTruthy());
		// Collapsed: shows 1-line preview + Expand, hides the full-height textarea wrapper.
		const toggle = screen.getByRole("button", { name: "Expand" });
		expect(toggle.getAttribute("aria-expanded")).toBe("false");
		expect(toggle.className).toContain("min-w-11");
		expect(document.querySelector("[data-long-transcript-preview]")).toBeTruthy();
		expect(field().parentElement?.className).toContain("hidden");

		// Expanded: ONE editable textarea bounded to --lo-vvh, ZERO duplicate <p data-long-transcript-full>.
		fireEvent.click(toggle);
		const collapse = screen.getByRole("button", { name: "Collapse" });
		expect(collapse.getAttribute("aria-expanded")).toBe("true");
		expect(document.querySelector("[data-long-transcript-full]")).toBeNull();
		expect(document.querySelector("[data-long-transcript-preview]")).toBeNull();
		expect(field().parentElement?.className).not.toContain("hidden");
		expect(field().className).toContain("--lo-vvh");
		expect(field().value).toBe(bigText);

		// Collapse again hides textarea cleanly.
		fireEvent.click(collapse);
		expect(screen.getByRole("button", { name: "Expand" }).getAttribute("aria-expanded")).toBe("false");
		expect(field().parentElement?.className).toContain("hidden");
	});

	it("keys long-transcript card directly on draft length (D10) and never auto-collapses while the textarea has focus", () => {
		const bigText = Array.from({ length: 400 }, (_, i) => `typedword${i}`).join(" ");
		renderComposer();

		// Focus the textarea and enter >2,000 chars: card appears expanded and textarea stays visible.
		const ta = field();
		fireEvent.focus(ta);
		fireEvent.change(ta, { target: { value: bigText } });

		expect(screen.getByText("400 words dictated")).toBeTruthy();
		expect(screen.getByRole("button", { name: "Collapse" }).getAttribute("aria-expanded")).toBe("true");
		expect(ta.parentElement?.className).not.toContain("hidden");
		expect(document.querySelector("[data-long-transcript-full]")).toBeNull();
	});

	it("cancels the server session and releases the mic when Discard is pressed", async () => {
		renderComposer();
		await startRecording();
		await waitFor(() => expect(mockedCreateSession).toHaveBeenCalledOnce());

		fireEvent.click(screen.getByRole("button", { name: "discard recording" }));
		await waitFor(() => expect(mockedCancelSession).toHaveBeenCalledWith("tsess_1111-2222"));
		expect(trackStop).toHaveBeenCalledOnce();
		expect(mockedCompleteSession).not.toHaveBeenCalled();
	});
});
