// @vitest-environment happy-dom
//
// "SEND RECORDING" on the phone, driven through the real Composer with a stubbed
// recorder and transcription endpoint: while the mic records, slot B is a Send
// recording disc (never Stop, never a Send that throws the take away); one press
// stops, transcribes and submits the words; and every way the words must NOT go
// out (empty, edited meanwhile, slash, cancel, failure, a pending retry) leaves
// them in the box and slot B back to its ordinary role.
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { useState } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import * as api from "./api";
import { Composer } from "./components/composer";
import { resetTurnStopForTests } from "./lib/turn-stop";
import type { Capabilities, SessionProjection } from "./types";

vi.mock("./api", async (importOriginal) => {
	const actual = await importOriginal<typeof import("./api")>();
	return {
		...actual,
		getCommands: vi.fn(async () => ({ commands: [] })),
		getSkills: vi.fn(async () => ({ skills: [] })),
		getModels: vi.fn(async () => ({ models: [] })),
		sendCommand: vi.fn(async (_sessionId: string, _op: Record<string, unknown>) => ({ ok: true, detail: "" })),
		transcribeAudio: vi.fn(async (_blob: Blob, _signal?: AbortSignal) => ({ text: "", provider: "", model: null as string | null, path: "" })),
	};
});

const mockedSendCommand = vi.mocked(api.sendCommand);
const mockedTranscribe = vi.mocked(api.transcribeAudio);

let capabilitySlot: Capabilities | null = null;
vi.mock("./store", async (importOriginal) => {
	const actual = await importOriginal<typeof import("./store")>();
	return { ...actual, useDraft: () => useState(""), useCapabilities: () => capabilitySlot };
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

function projection(streaming: boolean): SessionProjection {
	return {
		session_id: "s1", pid: 1, kind: "tui", conversation_name: "Voice", cwd: "", model_label: "",
		model_selector: "", effort: "", effort_ladder: [], streaming, activity: "", activity_started_s: 0,
		stop_reason: "completed", queued_count: 0, ended: false, degraded: false, transcript: [],
		todos: [], subagents: [], pending: null, pending_count: 0, usage: {}, version: 1,
	} as unknown as SessionProjection;
}

function renderComposer(streaming = false) {
	return render(
		<Composer
			ended={false} pid="p1" projection={projection(streaming)} onOpenModels={() => {}}
			onReturnToModels={() => {}} onOpenEffort={() => {}} effortOpen={false} onCloseEffort={() => {}}
		/>,
	);
}

const field = () => screen.getByPlaceholderText("Ask anything…") as HTMLTextAreaElement;
const roles = () => [...screen.getByTestId("composer-actions").querySelectorAll("[data-role]")].map((el) => el.getAttribute("data-role"));
const sendRecordingDisc = () => screen.getByRole("button", { name: "send recording" }) as HTMLButtonElement;

/* Live `window` keydown listeners (added minus removed), tracked by wrapping the real methods.
   WHY: Enter-while-recording is handled by a window listener the composer installs in a passive
   `useEffect(..., [dictation])`. React commits the "stop and transcribe" button to the DOM
   BEFORE that passive effect flushes (it runs after paint on the Scheduler), so a test that
   waits only on the button can dispatch Enter into a window with no listener yet. SUSPECTED cause
   of one hosted failure (NOT reproduced locally; an inference, see Q-CI-MOBILE-ENTER): the one
   Enter was dropped (DOM stayed Recording, box stayed "typed"). The `act` flush below is the
   synchronization; the `waitFor` after it is only a guard that names the missing listener.
   CONSTRAINT: the barrier waits on the listener itself, never on a delay, and the test still
   dispatches exactly ONE Enter. If the product stops installing the listener the barrier times
   out naming it, instead of passing vacuously. */
let liveWindowKeydown: Set<EventListenerOrEventListenerObject> = new Set();
let restoreWindowListeners: (() => void) | null = null;
function trackWindowKeydownListeners() {
	liveWindowKeydown = new Set();
	const add = window.addEventListener;
	const remove = window.removeEventListener;
	window.addEventListener = function (this: Window, type: string, listener: EventListenerOrEventListenerObject, ...rest: unknown[]) {
		if (type === "keydown") liveWindowKeydown.add(listener);
		return (add as (...a: unknown[]) => void).call(this, type, listener, ...rest);
	} as typeof window.addEventListener;
	window.removeEventListener = function (this: Window, type: string, listener: EventListenerOrEventListenerObject, ...rest: unknown[]) {
		if (type === "keydown") liveWindowKeydown.delete(listener);
		return (remove as (...a: unknown[]) => void).call(this, type, listener, ...rest);
	} as typeof window.removeEventListener;
	restoreWindowListeners = () => { window.addEventListener = add; window.removeEventListener = remove; };
}

/** Flush passive effects, then require the recording-Enter window listener to be installed. Built into `startRecording`, so every test that records and then sends Enter gets it; no separate call is needed. */
async function awaitRecordingEnterListenerInstalled(baseline: number) {
	await act(async () => {});
	await waitFor(() => {
		if (liveWindowKeydown.size <= baseline) throw new Error("recording-Enter window keydown listener was never installed (useEffect on dictation === 'recording' did not register)");
	});
}

async function startRecording(): Promise<FakeRecorder> {
	const baseline = liveWindowKeydown.size;
	fireEvent.click(screen.getByRole("button", { name: "start voice input" }));
	await waitFor(() => expect(screen.getByRole("button", { name: "stop and transcribe" })).toBeTruthy());
	await awaitRecordingEnterListenerInstalled(baseline);
	const recorder = FakeRecorder.instances.at(-1)!;
	recorder.emitChunk("audio-bytes");
	return recorder;
}

type Transcript = api.TranscribeAudioResult;
const transcript = (
	text: string,
	speaker_isolation?: api.SpeakerIsolationOutcome,
): Transcript => ({
	text,
	provider: "radient",
	model: null,
	path: "provider_stt_radient",
	...(speaker_isolation ? { speaker_isolation } : {}),
});

/** A transcription that stays in flight until the test settles it. */
function holdTranscription() {
	let resolve!: (v: Transcript) => void;
	let reject!: (e: unknown) => void;
	mockedTranscribe.mockImplementationOnce(() => new Promise<Transcript>((res, rej) => { resolve = res; reject = rej; }));
	return { resolve: (v: Transcript) => resolve(v), reject: (e: unknown) => reject(e) };
}

beforeEach(() => {
	trackWindowKeydownListeners();
	FakeRecorder.instances = [];
	/* Once-queues survive `clearAllMocks`: a test that leaves one unspent would feed the next. */
	mockedTranscribe.mockReset();
	mockedTranscribe.mockResolvedValue(transcript(""));
	mockedSendCommand.mockReset();
	mockedSendCommand.mockResolvedValue({ ok: true, detail: "" } as Awaited<ReturnType<typeof api.sendCommand>>);
	capabilitySlot = { stt: { available: true, path: "provider_stt_radient", reason: "" } };
	trackStop = vi.fn();
	getUserMedia.mockResolvedValue({ getTracks: () => [{ stop: trackStop }] });
	vi.stubGlobal("MediaRecorder", FakeRecorder);
	vi.stubGlobal("isSecureContext", true);
	Object.defineProperty(navigator, "mediaDevices", { configurable: true, value: { getUserMedia } });
});
afterEach(() => {
	cleanup();
	restoreWindowListeners?.();
	restoreWindowListeners = null;
	resetTurnStopForTests();
	localStorage.clear();
	vi.useRealTimers();
	vi.clearAllMocks();
	vi.unstubAllGlobals();
	Object.defineProperty(navigator, "mediaDevices", { configurable: true, value: undefined });
});

describe("slot B while recording", () => {
	it("is Send recording, enabled, with an empty box and no turn (it was a dead Send)", async () => {
		renderComposer();
		expect(roles()).toEqual(["send"]);
		await startRecording();
		expect(roles()).toEqual(["send-recording"]);
		expect(sendRecordingDisc().disabled).toBe(false);
	});

	it("keeps Send recording in slot B and can stop the turn without stopping the take", async () => {
		renderComposer(true);
		expect(roles()).toEqual(["stop"]);
		const recorder = await startRecording();
		expect(roles()).toEqual(["stop", "send-recording"]);
		const send = sendRecordingDisc();
		await act(async () => { fireEvent.click(screen.getByRole("button", { name: "stop" })); });
		expect(mockedSendCommand).toHaveBeenCalledExactlyOnceWith("p1", { op: "abort" });
		expect(recorder.state).toBe("recording");
		expect(mockedTranscribe).not.toHaveBeenCalled();
		expect(sendRecordingDisc()).toBe(send);
		expect(send.disabled).toBe(false);
		expect(roles()).toEqual(["stopping", "send-recording"]);
	});

	it("goes back to the ordinary role when the take is cancelled", async () => {
		renderComposer();
		await startRecording();
		fireEvent.click(screen.getByRole("button", { name: "cancel recording" }));
		await waitFor(() => expect(roles()).toEqual(["send"]));
		expect(mockedTranscribe).not.toHaveBeenCalled();
	});
});

describe("Send recording: stop, transcribe and submit in one press", () => {
	it("sends the transcript as a dictated message and never inserts a second copy", async () => {
		renderComposer();
		mockedTranscribe.mockResolvedValueOnce(transcript("hello world"));
		await startRecording();

		fireEvent.click(sendRecordingDisc());

		await waitFor(() => expect(mockedSendCommand).toHaveBeenCalledOnce());
		const envelope = mockedSendCommand.mock.calls[0]![1] as Record<string, unknown>;
		expect(envelope.op).toBe("prompt");
		expect(envelope.text).toBe("hello world");
		expect(envelope.input_mode).toBe("dictated");
		expect(envelope.input_path).toBe("provider_stt_radient");
		await waitFor(() => expect(field().value).toBe(""));
		expect(screen.queryByText("Voice input discarded.")).toBeNull();
	});

	it("joins the draft typed before the press with the transcript, in one message", async () => {
		renderComposer();
		fireEvent.change(field(), { target: { value: "please" } });
		mockedTranscribe.mockResolvedValueOnce(transcript("fix the build"));
		await startRecording();

		fireEvent.click(sendRecordingDisc());

		await waitFor(() => expect(mockedSendCommand).toHaveBeenCalledOnce());
		const envelope = mockedSendCommand.mock.calls[0]![1] as Record<string, unknown>;
		expect(envelope.text).toBe("please fix the build");
		expect(envelope.input_mode).toBe("mixed");
	});

	it("steers while a turn runs, through the same path as a plain Send", async () => {
		renderComposer(true);
		mockedTranscribe.mockResolvedValueOnce(transcript("actually use the other file"));
		await startRecording();

		fireEvent.click(sendRecordingDisc());

		await waitFor(() => expect(mockedSendCommand).toHaveBeenCalledOnce());
		expect((mockedSendCommand.mock.calls[0]![1] as Record<string, unknown>).op).toBe("steer");
	});

	it("holds slot B as a static, inert, busy disc while the transcript is in flight", async () => {
		renderComposer(true);
		const held = holdTranscription();
		await startRecording();

		fireEvent.click(sendRecordingDisc());

		await waitFor(() => expect(roles()).toEqual(["stop", "send-recording-busy"]));
		const disc = screen.getByRole("button", { name: "send recording" });
		expect(disc.getAttribute("aria-busy")).toBe("true");
		/* A second tap is a no-op: one transcription request, no abort, no send, and
		   the slot never becomes Stop (the box is empty and a turn is running). */
		fireEvent.click(disc);
		fireEvent.click(disc);
		expect(mockedTranscribe).toHaveBeenCalledOnce();
		expect((mockedTranscribe.mock.calls[0]![1] as { signal: AbortSignal }).signal.aborted).toBe(false);
		expect(roles()).toEqual(["stop", "send-recording-busy"]);
		expect(mockedSendCommand).not.toHaveBeenCalled();
		/* The mic is the one spinner and cannot start a second take. */
		expect((screen.getByRole("button", { name: "transcribing" }) as HTMLButtonElement).disabled).toBe(true);

		// The separate Stop must not cancel or replace the in-flight transcription.
		await act(async () => { fireEvent.click(screen.getByRole("button", { name: "stop" })); });
		expect(mockedSendCommand).toHaveBeenCalledExactlyOnceWith("p1", { op: "abort" });
		expect((mockedTranscribe.mock.calls[0]![1] as { signal: AbortSignal }).signal.aborted).toBe(false);
		expect(roles()).toEqual(["stopping", "send-recording-busy"]);
		await act(async () => held.resolve(transcript("go")));
		await waitFor(() => expect(mockedSendCommand).toHaveBeenCalledTimes(2));
		expect(mockedSendCommand.mock.lastCall?.[1]).toMatchObject({ op: "steer", text: "go" });
		await waitFor(() => expect(roles()).not.toContain("send-recording-busy"));
	});

	it("Enter while recording inserts the transcript (as Insert transcript on desktop) and sends nothing", async () => {
		renderComposer();
		fireEvent.change(field(), { target: { value: "typed" } });
		mockedTranscribe.mockResolvedValueOnce(transcript("spoken"));
		const recorder = await startRecording();
		fireEvent.keyDown(field(), { key: "Enter" });
		await waitFor(() => expect(field().value).toBe("typed spoken"));
		expect(recorder.state).toBe("inactive");
		await new Promise((r) => setTimeout(r, 0));
		expect(mockedSendCommand).not.toHaveBeenCalled();
		expect(roles()).not.toContain("send-recording-busy");
	});

	it("Enter while Send recording is busy is inert: no extra command, the take is not discarded", async () => {
		renderComposer();
		const held = holdTranscription();
		await startRecording();
		fireEvent.click(sendRecordingDisc());
		await waitFor(() => expect(roles()).toEqual(["send-recording-busy"]));

		fireEvent.keyDown(field(), { key: "Enter" });
		fireEvent.keyDown(document.body, { key: "Enter" });
		await new Promise((r) => setTimeout(r, 0));
		expect(mockedSendCommand).not.toHaveBeenCalled();
		expect(mockedTranscribe).toHaveBeenCalledOnce();
		expect((mockedTranscribe.mock.calls[0]![1] as { signal: AbortSignal }).signal.aborted).toBe(false);

		/* The take still goes out once, as the Send recording press asked. */
		await act(async () => held.resolve(transcript("go")));
		await waitFor(() => expect(mockedSendCommand).toHaveBeenCalledOnce());
	});

	it("Enter on the focused Send recording disc keeps its own action: it sends the take", async () => {
		renderComposer();
		mockedTranscribe.mockResolvedValueOnce(transcript("go"));
		await startRecording();
		/* A keyboard Enter on a focused button arrives as a click (detail 0) AND a keydown. */
		const disc = sendRecordingDisc();
		fireEvent.keyDown(disc, { key: "Enter" });
		await new Promise((r) => setTimeout(r, 0));
		expect(mockedTranscribe).not.toHaveBeenCalled();
		fireEvent.click(disc, { detail: 0 });
		await waitFor(() => expect(mockedSendCommand).toHaveBeenCalledOnce());
	});
});

describe("Send recording: when nothing is sent, the words stay in the box", () => {
	it("an empty transcript sends nothing and says so", async () => {
		renderComposer();
		mockedTranscribe.mockResolvedValueOnce(transcript("   "));
		await startRecording();
		fireEvent.click(sendRecordingDisc());
		await waitFor(() => expect(screen.getByText("Didn't catch that — try again.")).toBeTruthy());
		expect(mockedSendCommand).not.toHaveBeenCalled();
		expect(roles()).toEqual(["send"]);
		expect(field().value).toBe("");
	});

	it("a failed transcription sends nothing, keeps the take for a Retry, and frees the slot", async () => {
		renderComposer();
		mockedTranscribe.mockRejectedValueOnce(new api.HttpError(502, "Transcription failed upstream."));
		await startRecording();
		fireEvent.click(sendRecordingDisc());
		await waitFor(() => expect(screen.getByText("Transcription failed")).toBeTruthy());
		expect(mockedSendCommand).not.toHaveBeenCalled();
		expect(roles()).toEqual(["send"]);
		expect(screen.getByRole("button", { name: "start voice input" })).toBeTruthy();
		expect(screen.getByRole("button", { name: "retry transcription" })).toBeTruthy();
	});

	it("a Retry after a failed SEND inserts the words and never sends, even unfailed", async () => {
		/* The press asked to send. The send did not happen, the take failed, and the
		   retry must not turn into the message the user believed had failed: it runs
		   the insert path (append + review), so what goes out is a separate Send. */
		renderComposer();
		mockedTranscribe.mockRejectedValueOnce(new api.HttpError(502, "Transcription failed upstream."));
		await startRecording();
		fireEvent.click(sendRecordingDisc());
		await screen.findByRole("alert");

		mockedTranscribe.mockResolvedValueOnce(transcript("fix the build"));
		fireEvent.click(screen.getByRole("button", { name: "retry transcription" }));

		await waitFor(() => expect(field().value).toBe("fix the build"));
		expect(mockedSendCommand).not.toHaveBeenCalled();
		expect(screen.getByText("Transcript added")).toBeTruthy();
	});

	it("typing during the wait sends nothing; the transcript joins what is in the box for review", async () => {
		renderComposer();
		const held = holdTranscription();
		await startRecording();
		fireEvent.click(sendRecordingDisc());
		await waitFor(() => expect(roles()).toEqual(["send-recording-busy"]));

		fireEvent.change(field(), { target: { value: "wait, also" } });
		await act(async () => held.resolve(transcript("do this")));

		await waitFor(() => expect(field().value).toBe("wait, also do this"));
		expect(mockedSendCommand).not.toHaveBeenCalled();
		expect(roles()).toEqual(["send"]);
		expect(screen.getByText("Transcript added")).toBeTruthy();
	});

	it("S-1: degraded passthrough transcript NEVER auto-submits; stays in draft with a visible warning", async () => {
		renderComposer();
		mockedTranscribe.mockResolvedValueOnce(
			transcript("delete production database", {
				applied: false,
				mode: "voiceprint",
				outcome: "degraded_passthrough",
				degraded: true,
				degraded_reason: "verifier_unavailable",
			}),
		);
		await startRecording();
		fireEvent.click(sendRecordingDisc());
		await waitFor(() => expect(field().value).toBe("delete production database"));
		await waitFor(() => expect(roles()).toEqual(["send"]));
		expect(mockedSendCommand).not.toHaveBeenCalled();
		const alert = screen.getByRole("alert");
		expect(alert.textContent).toContain("Voice Lock couldn't verify your voice");
	});

	it("S-1: outcome='degraded_passthrough' blocks auto-submit even if degraded boolean is omitted", async () => {
		renderComposer();
		mockedTranscribe.mockResolvedValueOnce(
			transcript("run terraform destroy", {
				applied: false,
				mode: "voiceprint",
				outcome: "degraded_passthrough",
			}),
		);
		await startRecording();
		fireEvent.click(sendRecordingDisc());
		await waitFor(() => expect(field().value).toBe("run terraform destroy"));
		await waitFor(() => expect(roles()).toEqual(["send"]));
		expect(mockedSendCommand).not.toHaveBeenCalled();
		expect(screen.getByRole("alert").textContent).toContain("Voice Lock couldn't verify your voice");
	});

	it("S-1 positive control: verified voiceprint transcript still auto-submits on Send recording", async () => {
		renderComposer();
		mockedTranscribe.mockResolvedValueOnce(
			transcript("ship the release", {
				applied: true,
				mode: "voiceprint",
				outcome: "matched",
				degraded: false,
			}),
		);
		await startRecording();
		fireEvent.click(sendRecordingDisc());
		await waitFor(() => expect(mockedSendCommand).toHaveBeenCalledOnce());
		expect(mockedSendCommand.mock.calls[0]?.[1]).toMatchObject({
			op: "prompt",
			text: "ship the release",
		});
	});

	it("a transcript that is a slash command is left in the box, never run", async () => {
		renderComposer();
		mockedTranscribe.mockResolvedValueOnce(transcript("/usage"));
		await startRecording();
		fireEvent.click(sendRecordingDisc());
		await waitFor(() => expect(field().value).toBe("/usage"));
		await waitFor(() => expect(roles()).toEqual(["send"]));
		expect(mockedSendCommand).not.toHaveBeenCalled();
	});

	it("cancelling the transcription from the status row aborts it, sends nothing and frees the slot", async () => {
		renderComposer();
		const held = holdTranscription();
		await startRecording();
		fireEvent.click(sendRecordingDisc());
		const cancel = await screen.findByRole("button", { name: "cancel transcription" });
		const signal = (mockedTranscribe.mock.calls[0]![1] as { signal: AbortSignal }).signal;

		fireEvent.click(cancel);

		expect(signal.aborted).toBe(true);
		await waitFor(() => expect(roles()).toEqual(["send"]));
		await act(async () => held.resolve(transcript("too late")));
		await new Promise((r) => setTimeout(r, 0));
		expect(field().value).toBe("");
		expect(mockedSendCommand).not.toHaveBeenCalled();
	});

	it("a press on a recorder that already stopped (the 120 s cap) does not enter the phase: the slot is not stuck", async () => {
		renderComposer();
		const recorder = await startRecording();
		/* The cap's stop has happened but React has not repainted: the disc is still on screen. */
		recorder.state = "inactive";

		fireEvent.click(sendRecordingDisc());
		await new Promise((r) => setTimeout(r, 0));

		expect(roles()).toEqual(["send-recording"]);
		expect(mockedTranscribe).not.toHaveBeenCalled();
		expect(mockedSendCommand).not.toHaveBeenCalled();
	});

	it("leaving the page mid-transcription sends nothing", async () => {
		const view = renderComposer();
		const held = holdTranscription();
		await startRecording();
		fireEvent.click(sendRecordingDisc());
		await waitFor(() => expect(roles()).toEqual(["send-recording-busy"]));
		view.unmount();
		await act(async () => held.resolve(transcript("too late")));
		await new Promise((r) => setTimeout(r, 0));
		expect(mockedSendCommand).not.toHaveBeenCalled();
	});
});

describe("a send that is NOT Send recording still discards a live take, and says so", () => {
	it("tapping a no-argument slash command from the tray while recording runs it and drops the take", async () => {
		vi.mocked(api.getCommands).mockResolvedValue({
			commands: [{ name: "compact", description: "Compact the conversation context", aliases: [], arguments: "none" }],
		} as Awaited<ReturnType<typeof api.getCommands>>);
		renderComposer();
		const recorder = await startRecording();
		fireEvent.change(field(), { target: { value: "/" } });

		fireEvent.click(await screen.findByRole("button", { name: /\/compact/ }));

		await waitFor(() => expect(mockedSendCommand).toHaveBeenCalledOnce());
		expect(screen.getByText("Voice input discarded.")).toBeTruthy();
		expect(mockedTranscribe).not.toHaveBeenCalled();
		expect(recorder.state).toBe("inactive");
		await waitFor(() => expect(roles()).toEqual(["send"]));
	});
});

describe("a plain Send is inert while the take is being transcribed", () => {
	it("the disc is disabled (a press would abort the request and send the old draft)", async () => {
		renderComposer();
		fireEvent.change(field(), { target: { value: "typed" } });
		const held = holdTranscription();
		await startRecording();
		fireEvent.click(screen.getByRole("button", { name: "stop and transcribe" }));
		await screen.findByText("Transcribing…");
		expect((screen.getByRole("button", { name: "send" }) as HTMLButtonElement).disabled).toBe(true);
		await act(async () => held.resolve(transcript("more")));
		await waitFor(() => expect(field().value).toBe("typed more"));
		expect((screen.getByRole("button", { name: "send" }) as HTMLButtonElement).disabled).toBe(false);
	});
});
