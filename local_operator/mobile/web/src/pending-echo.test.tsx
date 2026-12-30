// @vitest-environment happy-dom
//
// The optimistic pending row: the message the user just sent, painted before
// the daemon has answered and reconciled against the receipt.
//
// What these cells pin, and why each one has to be able to fail:
//
//   - the row exists BEFORE the receipt resolves. Without the optimistic path
//     the user's text is only ever in the composer's textarea, which is the
//     reported "I tap send and nothing happens" — so this cell holds the
//     receipt open and reads the screen.
//   - exactly ONE row survives resolution. The pending row and the real row are
//     two renderings of one message, so a reconciliation that failed to drop
//     the pending one would show the user their own sentence twice. Counted at
//     the moment the projection carries the id — the frame a "which one wins"
//     bug would paint.
//   - a failure leaves NO row behind. A row that outlives a failed send is a
//     phantom message the user believes was delivered, and the honest state is
//     the composer's own alert with its same-envelope retry.
//   - the retry path paints no second row for a command the session already
//     wrote, and does not throw away a draft typed since. That command's retry
//     is not offered at all any more (the stream's row under the same id IS its
//     acknowledgement), so the roll below reads the retention itself.
//
// The render site is the REAL `SessionScreen` and the REAL `Composer`, with
// only the projection slot and the network faked, because the reconciliation
// lives in the wiring between them (who registers the echo, who reads the
// transcript) rather than inside any one component.

import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { SessionScreen } from "./screens/session-view";
import * as api from "./api";
import {
	clearPendingEchoes,
	markPendingEchoAccepted,
	markPendingEchoWaking,
	pendingEchoAttachment,
	registerPendingEcho,
} from "./pending-echo";
import type { SessionProjection, TranscriptEntry } from "./types";

vi.mock("./api", async (importOriginal) => ({
	...(await importOriginal<typeof api>()),
	getHistory: vi.fn(async () => ({ entries: [], has_more: false })),
	getSubagentHistory: vi.fn(async () => ({ entries: [], has_more: false })),
	getSubagentDetail: vi.fn(async () => null),
	imageUrl: vi.fn((pid: string, entryId: string, index: number) => `/api/sessions/${pid}/image?entry=${entryId}&i=${index}`),
	getCommands: vi.fn(async () => ({ commands: [] })),
	getSkills: vi.fn(async () => ({ skills: [] })),
	getModels: vi.fn(async () => ({ models: [] })),
	sendCommand: vi.fn(),
	markSessionSeen: vi.fn(async () => ({ ok: true })),
}));

/* The id the composer mints. It is also the id the session writes the user row
   under (`message_id=command.command_id` → `Message.id` → the fold's entry id),
   which is the whole basis of the reconciliation under test: the projection
   carries the SAME string. */
const COMMAND_ID = "12345678-1234-4678-9234-567812345678";
const SENT = "hello from the phone";

let slot: { projection: SessionProjection | null; connected: boolean } = {
	projection: null,
	connected: true,
};

/* Only the projection slot and the streams are faked; the rest of the store is
   real, so `useDraft` is the production draft store the composer types into.

   BOTH streams: `SessionScreen` mounts the session-LIST stream as well as the
   projection's (#1477), and an unstubbed one reaches for a real `EventSource`,
   which this environment does not provide. That is what the other screens' tests
   stub, and the `./store` factory here has to keep step with the app. */
vi.mock("./store", async (importOriginal) => {
	const actual = await importOriginal<typeof import("./store")>();
	return {
		...actual,
		useProjection: vi.fn(() => slot),
		retainProjectionStream: vi.fn(() => () => {}),
		retainSessionListStream: vi.fn(() => () => {}),
	};
});

function userRow(
	id: string,
	text: string,
	kind: TranscriptEntry["kind"] = "user",
	images?: TranscriptEntry["images"],
): TranscriptEntry {
	return {
		id,
		kind,
		text,
		...(images ? { images } : {}),
		tool_call_id: "",
		tool_name: "",
		tool_state: "done",
		summary: "",
		intent: "",
		diff_added: 0,
		diff_removed: 0,
		elapsed_s: 0,
		error: "",
		details: {},
		final: true,
	};
}

function projection(transcript: TranscriptEntry[], streaming = false): SessionProjection {
	return {
		session_id: "s1",
		pid: 1,
		kind: "tui",
		conversation_name: "Echo",
		cwd: "",
		model_label: "",
		model_selector: "",
		effort: "",
		effort_ladder: [],
		streaming,
		activity: "",
		activity_started_s: 0,
		stop_reason: "",
		queued_count: 0,
		ended: false,
		degraded: false,
		transcript,
		todos: [],
		subagents: [],
		pending: null,
		pending_count: 0,
		usage: {},
		version: 1,
	};
}

afterEach(() => {
	cleanup();
	localStorage.clear();
	/* The store is module state, which the suite shares across cells: a leaked
	   echo would make the next cell's "no row" assertion read someone else's. */
	clearPendingEchoes();
	vi.unstubAllGlobals();
	vi.restoreAllMocks();
});

beforeEach(() => {
	/* No queued reply survives into the next cell: a send left to fall through to
	   no implementation at all would fail for a reason this file is not about. */
	vi.mocked(api.sendCommand).mockReset();
});

function open(transcript: TranscriptEntry[] = [], streaming = false) {
	slot = { projection: projection(transcript, streaming), connected: true };
	const view = render(<SessionScreen sessionId="s1" />);
	return {
		...view,
		/** Publish a new projection snapshot, as the SSE repaint would. */
		publish(next: TranscriptEntry[], nextStreaming = false) {
			slot = { projection: projection(next, nextStreaming), connected: true };
			view.rerender(<SessionScreen sessionId="s1" />);
		},
	};
}

async function type(text: string) {
	/* The field's accessible name, not its placeholder: these cases type both
	   while idle ("Ask anything…") and mid-turn ("Steer the agent…"), and the
	   placeholder is pinned by session-view.status-dot.test.tsx. */
	const composer = (await screen.findByRole("textbox", {
		name: "Message",
	})) as HTMLTextAreaElement;
	fireEvent.change(composer, { target: { value: text } });
	return composer;
}

function send() {
	fireEvent.click(screen.getByRole("button", { name: "send" }));
}

/** The pending rows on screen, by the row's own identity rather than by its
 *  class names — and NOT by `getByText`, which also matches a textarea's value
 *  and so cannot tell a row from the draft handed back into the composer. */
function pendingRows(view: { container: HTMLElement }, commandId = COMMAND_ID): Element[] {
	return Array.from(view.container.querySelectorAll(`[data-pending-echo="${commandId}"]`));
}

/** A promise the test releases by hand, so "before the receipt" is a state the
 *  screen can be READ in rather than a race the assertion has to win. */
function heldReceipt() {
	let release!: (value: { ok: boolean; detail: string }) => void;
	const promise = new Promise<{ ok: boolean; detail: string }>((resolve) => {
		release = resolve;
	});
	return { promise, release };
}

describe("optimistic pending echo", () => {
	it("paints the message as a pending row before the receipt, and moves it out of the composer", async () => {
		const receipt = heldReceipt();
		vi.mocked(api.sendCommand).mockReturnValueOnce(receipt.promise);
		vi.stubGlobal("crypto", { randomUUID: () => COMMAND_ID });
		const view = open();

		const composer = await type(SENT);
		send();

		/* The daemon has NOT answered — `sendCommand` is still holding — and the
		   user's message is already in the conversation, as its own pending row. */
		await waitFor(() => expect(pendingRows(view)).toHaveLength(1));
		expect(pendingRows(view)[0]?.textContent).toContain(SENT);
		expect(screen.getByText("sending…")).toBeTruthy();
		expect(screen.getAllByText(SENT)).toHaveLength(1);
		/* The draft MOVED rather than being copied: the same words in the textarea
		   and in a row would be the double display the row exists to remove. */
		expect(composer.value).toBe("");
		/* And nothing about it claims an outcome: no failure alert, and the
		   request really is in flight. */
		expect(screen.queryByRole("alert")).toBeNull();
		expect(vi.mocked(api.sendCommand)).toHaveBeenCalledOnce();
		expect(vi.mocked(api.sendCommand).mock.calls[0]?.[1]).toMatchObject({
			op: "prompt",
			command_id: COMMAND_ID,
			text: SENT,
		});

		receipt.release({ ok: true, detail: "prompt admitted" });
		await waitFor(() => expect(pendingRows(view)).toHaveLength(1));
	});

	it("resolves to exactly one row once the projection writes it", async () => {
		vi.mocked(api.sendCommand).mockResolvedValueOnce({ ok: true, detail: "prompt admitted" });
		vi.stubGlobal("crypto", { randomUUID: () => COMMAND_ID });
		const view = open();

		await type(SENT);
		send();

		/* The receipt has landed, but the projection has not carried the row yet
		   — the window in which a "drop the pending row on the ACK" rule would
		   leave the user with nothing at all. The row stays, and there is one. */
		await waitFor(() => expect(pendingRows(view)).toHaveLength(1));
		expect(screen.getAllByText(SENT)).toHaveLength(1);
		/* And it no longer claims the message is still going out: an admitted
		   command is the session's, so the word is `sent` (U2's other half — a
		   prompt is not queued behind anything). */
		await waitFor(() => expect(screen.getByText("sent")).toBeTruthy());
		expect(screen.queryByText("sending…")).toBeNull();

		view.publish([userRow(COMMAND_ID, SENT)]);

		await waitFor(() => expect(pendingRows(view)).toHaveLength(0));
		/* ONE row, not two: the projection's own row under the same id is the
		   only one left, and the pending row beside it is gone. */
		expect(screen.getAllByText(SENT)).toHaveLength(1);
	});

	it("takes the row down on failure and hands the text back for retry", async () => {
		vi.mocked(api.sendCommand).mockRejectedValueOnce(new Error("response lost"));
		vi.stubGlobal("crypto", { randomUUID: () => COMMAND_ID });
		const view = open();

		const composer = await type(SENT);
		send();

		await waitFor(() => expect(screen.getByRole("alert")).toBeTruthy());
		/* No phantom: the row is gone, because the message never went. */
		expect(pendingRows(view)).toHaveLength(0);
		expect(screen.queryByText("sending…")).toBeNull();
		/* The text is back where the user can act on it — it was moved out of the
		   composer at submit, so this is the only copy left. */
		expect(composer.value).toBe(SENT);
		/* And the retry is offered under the SAME envelope id, which is what keeps
		   a possibly-delivered instruction from being sent twice. */
		expect(screen.getByRole("button", { name: "Retry earlier instruction" })).toBeTruthy();
	});

	it("retires a retained retry for a command the session already wrote", async () => {
		/* The session already has the row — the acknowledgement-loss case, where
		   the first attempt landed and only its reply was lost — and the immutable
		   envelope for that command is what the composer's mount restores. The row
		   under the SAME id is the definitive acknowledgement, so nothing is sent
		   again and no retry is offered: a resend of a written instruction is the
		   duplicate the retained envelope existed to prevent. */
		localStorage.setItem(
			"lo-mobile-command:s1",
			JSON.stringify({
				version: 1,
				saved_at: Date.now(),
				envelope: { command_id: COMMAND_ID, op: "prompt", text: SENT },
			}),
		);
		open([userRow(COMMAND_ID, SENT)]);

		await screen.findByRole("textbox", { name: "Message" });
		await waitFor(() => expect(localStorage.getItem("lo-mobile-command:s1")).toBeNull());
		expect(screen.queryByRole("button", { name: "Retry earlier instruction" })).toBeNull();
		expect(vi.mocked(api.sendCommand)).not.toHaveBeenCalled();
		/* ONE row throughout — the projection's, never a pending twin of it. */
		expect(screen.getAllByText(SENT)).toHaveLength(1);
		expect(screen.queryByText("sending…")).toBeNull();
	});

	it("states an attachment count on the pending row when it has no previewable bytes", async () => {
		/* The FALLBACK state: an echo registered without `attachments` (no bytes on
		   the envelope, or an attachment kind the row cannot render) still states
		   the count, like the TUI's own prompt receipt. The previewable path is
		   covered by the attachment-previews describe below. Registered directly
		   because the composer's attach path needs `createImageBitmap`, which the
		   test environment does not have; what is under test here is the row's
		   rendering of a count, not the downscale in front of it. */
		registerPendingEcho("s1", {
			commandId: COMMAND_ID,
			text: SENT,
			imageCount: 2,
			op: "prompt",
			accepted: false,
		});
		const view = open([], true);

		await waitFor(() => expect(pendingRows(view)).toHaveLength(1));
		expect(screen.getByText("2 images attached")).toBeTruthy();
	});

	it("reconciles a STEER against the row the fold writes for it", async () => {
		/* B-1 / D1 / Q-1, the blocker. A phone steer is written as
		   `kind: "steer"` under the SAME command id — `note_user_message(steer=True,
		   message_id=command_id)` → `kind="steer" if steer else "user"` — and the
		   composer picks `op="steer"` by itself whenever the turn is streaming, so
		   matching on `kind === "user"` left the one flow that exists ONLY while a
		   turn runs unreconciled: the message rendered twice and the phantom
		   claimed `sending…` for the life of the tab (QA measured 2224 of 2224
		   consecutive DOM samples showing both, against one row on base).

		   This publishes the row the real fold writes for the op the composer
		   chose, which is the cell whose absence let the suite stay green. */
		vi.mocked(api.sendCommand).mockResolvedValueOnce({ ok: true, detail: "steering queued" });
		vi.stubGlobal("crypto", { randomUUID: () => COMMAND_ID });
		const view = open([], true);

		await type(SENT);
		fireEvent.click(screen.getByRole("button", { name: "steer" }));

		await waitFor(() => expect(pendingRows(view)).toHaveLength(1));
		view.publish([userRow(COMMAND_ID, SENT, "steer")], true);

		await waitFor(() => expect(pendingRows(view)).toHaveLength(0));
		expect(screen.getAllByText(SENT)).toHaveLength(1);
	});

	it("reconciles a row the fold rewrote into a parent message", async () => {
		/* The third kind a user-authored row can be written under: a phone row whose
		   text turned out to be a hub envelope is REWRITTEN to `parent_message` by
		   `absorb_user_event` — still under the same id. Left out of the set, the
		   phantom B-1 removes comes back by a rarer door. */
		registerPendingEcho("s1", {
			commandId: COMMAND_ID,
			text: SENT,
			imageCount: 0,
			op: "prompt",
			accepted: true,
		});
		const view = open([userRow(COMMAND_ID, SENT, "parent_message")]);

		expect(pendingRows(view)).toHaveLength(0);
		expect(screen.getAllByText(SENT)).toHaveLength(1);
	});

	it("says queued, not sending, for a steer the session has admitted", async () => {
		/* U2: the row sat captioned `sending…` for the whole remainder of a turn —
		   measured still unchanged at +12s, and a turn is minutes — while the
		   composer's own footer read `1 queued` 600px below it. Two words for one
		   message, and `sending…` is the one that invites a re-send. */
		vi.mocked(api.sendCommand).mockResolvedValueOnce({ ok: true, detail: "steering queued" });
		vi.stubGlobal("crypto", { randomUUID: () => COMMAND_ID });
		const view = open([], true);

		await type(SENT);
		fireEvent.click(screen.getByRole("button", { name: "steer" }));

		await waitFor(() =>
			expect(screen.getByText("queued — sends when this step finishes")).toBeTruthy(),
		);
		expect(screen.queryByText("sending…")).toBeNull();
		/* And the steer's pending row takes the STEER row's box, not the prompt
		   bubble's (D2): the `surface` ground is what used to settle away at receipt,
		   which made reconciliation read as a row changing rather than a caption
		   leaving. */
		expect(pendingRows(view)[0]?.querySelector(".bg-surface")).toBeNull();
	});

	it("shows the retained instruction the retry would resend", async () => {
		/* U1. Park a send, type a follow-up while it is in flight, drop the link:
		   the row is withdrawn (correct), the follow-up stays in the composer, and
		   the only affordance is `Retry earlier instruction` — while the sent words
		   appeared on NO surface and the empty state said "no messages yet". The
		   restore is gated on an empty field, so exactly the operator who carried on
		   typing was asked to retry a message they could not read. */
		let rejectSend!: (reason: Error) => void;
		vi.mocked(api.sendCommand).mockReturnValueOnce(
			new Promise((_resolve, reject) => {
				rejectSend = reject;
			}),
		);
		vi.stubGlobal("crypto", { randomUUID: () => COMMAND_ID });
		const view = open();

		const composer = await type("first line of the sent message\nand a second");
		send();
		await waitFor(() => expect(pendingRows(view)).toHaveLength(1));

		fireEvent.change(composer, { target: { value: "a second thought" } });
		rejectSend(new Error("response lost"));

		await waitFor(() => expect(screen.getByRole("alert")).toBeTruthy());
		/* Their follow-up survived, untouched... */
		expect(composer.value).toBe("a second thought");
		/* ...and the message the button will resend is readable again, by its first
		   line, right above that button. */
		expect(screen.getByText("first line of the sent message")).toBeTruthy();
		expect(screen.queryByText(/and a second/)).toBeNull();
	});

	it("drops echoes when authentication changes ownership", async () => {
		/* Direct: the purge is called by `clearPrivateSessionStorage`, which both
		   the 401 handler and the login page's sweep reach. A row left standing
		   would show the next user at this device what the last one typed. */
		registerPendingEcho("s1", {
			commandId: COMMAND_ID,
			text: SENT,
			imageCount: 0,
			op: "prompt",
			accepted: false,
		});
		const view = open([], true);
		await waitFor(() => expect(pendingRows(view)).toHaveLength(1));

		clearPendingEchoes();

		await waitFor(() => expect(pendingRows(view)).toHaveLength(0));
		view.publish([], true);
		expect(pendingRows(view)).toHaveLength(0);
	});
});

describe("a pending row for a session that is still waking (design round 1, D2)", () => {
	/* A cold prompt's boot runs for seconds; a bare `sending…` over that wait
	   read as stuck. The flag is the row's own, set and cleared through the
	   store, so the caption follows it on the rendered row. */
	it("says `waking session…` while flagged, and `sending…` once cleared", async () => {
		registerPendingEcho("s1", {
			commandId: COMMAND_ID,
			text: SENT,
			imageCount: 0,
			op: "prompt",
			accepted: false,
		});
		const view = open();
		await waitFor(() => expect(pendingRows(view)).toHaveLength(1));
		expect(pendingRows(view)[0]?.textContent).toContain("sending…");

		markPendingEchoWaking("s1", COMMAND_ID, true);
		await waitFor(() => expect(pendingRows(view)[0]?.textContent).toContain("waking session…"));
		expect(pendingRows(view)[0]?.textContent).not.toContain("sending…");

		markPendingEchoWaking("s1", COMMAND_ID, false);
		await waitFor(() => expect(pendingRows(view)[0]?.textContent).toContain("sending…"));
		expect(pendingRows(view)[0]?.textContent).not.toContain("waking session…");
	});

	it("lets an acceptance outrank the waking flag", async () => {
		registerPendingEcho("s1", {
			commandId: COMMAND_ID,
			text: SENT,
			imageCount: 0,
			op: "prompt",
			accepted: false,
			waking: true,
		});
		const view = open();
		await waitFor(() => expect(pendingRows(view)[0]?.textContent).toContain("waking session…"));

		markPendingEchoAccepted("s1", COMMAND_ID);
		await waitFor(() => expect(pendingRows(view)[0]?.textContent).toContain("sent"));
		expect(pendingRows(view)[0]?.textContent).not.toContain("waking session…");
	});
});

describe("attachments painted in the optimistic pending row", () => {
	/* The operator's report: a photo attached on the phone did not appear in the
	   pending row at all — only a count line — and the picture showed up only
	   when the backend synced the authoritative row. The row now paints the
	   envelope's own bytes immediately, so these cells read the REAL composer
	   attach path (file input → downscale → send) and the rendered DOM before
	   and after the server row lands. */
	function stubAttachPipeline() {
		/* What `fileToImage` needs that happy-dom lacks: object URLs, a bitmap
		   decoder and a canvas that produces a PNG blob for a "png" file. */
		vi.spyOn(URL, "createObjectURL").mockReturnValue("blob:attachment");
		vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => {});
		vi.stubGlobal("createImageBitmap", vi.fn(async () => ({ width: 10, height: 10 })));
		vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue({
			drawImage: vi.fn(),
		} as unknown as CanvasRenderingContext2D);
		vi.spyOn(HTMLCanvasElement.prototype, "toBlob").mockImplementation((callback) =>
			callback(new Blob(["png"], { type: "image/png" })),
		);
	}
	/* btoa("png") — the data URL the stubbed pipeline's bytes produce. */
	const PNG_DATA_URL = "data:image/png;base64,cG5n";

	it("paints the attached photo before the receipt and settles into one server image", async () => {
		stubAttachPipeline();
		const receipt = heldReceipt();
		vi.mocked(api.sendCommand).mockReturnValueOnce(receipt.promise);
		vi.stubGlobal("crypto", { randomUUID: () => COMMAND_ID });
		const view = open();

		const fileInput = view.container.querySelector('input[type="file"]') as HTMLInputElement;
		fireEvent.change(fileInput, {
			target: { files: [new File(["png"], "photo.png", { type: "image/png" })] },
		});
		await screen.findByRole("button", { name: "remove attachment" });
		await type(SENT);
		send();

		/* The daemon has NOT answered, and the photo is already in the row. */
		await waitFor(() => expect(pendingRows(view)).toHaveLength(1));
		const pendingImage = () => pendingRows(view)[0]?.querySelector("img");
		expect(pendingImage()?.getAttribute("src")).toBe(PNG_DATA_URL);
		expect(pendingImage()?.getAttribute("alt")).toBe("attachment");
		expect(screen.queryByText("1 image attached")).toBeNull();
		expect(vi.mocked(api.sendCommand).mock.calls[0]?.[1]).toMatchObject({
			op: "prompt",
			command_id: COMMAND_ID,
			images: [{ data_b64: "cG5n", mime_type: "image/png" }],
		});

		/* The preview really decodes (the tap-to-enlarge control only appears
		   once the image has loaded), so this is a painted photo, not a box. */
		await waitFor(() =>
			expect(pendingRows(view)[0]?.querySelector('[role="button"][aria-haspopup="dialog"]')).toBeTruthy(),
		);

		/* The receipt lands: the composer revokes its own blob thumbnails (the
		   remove-attachment control goes), and the pending row's photo must NOT
		   go dark in the gap before the projection carries the row — the exact
		   window the report called "doesn't appear until the backend syncs". */
		receipt.release({ ok: true, detail: "prompt admitted" });
		await waitFor(() => expect(pendingRows(view)[0]?.textContent).toContain("sent"));
		await waitFor(() => expect(screen.queryByRole("button", { name: "remove attachment" })).toBeNull());
		expect(pendingRows(view)).toHaveLength(1);
		expect(pendingImage()?.getAttribute("src")).toBe(PNG_DATA_URL);

		/* The authoritative row arrives carrying the photo's ref: the pending row
		   clears and the transcript shows exactly ONE image, the server row's. */
		view.publish([userRow(COMMAND_ID, SENT, "user", [{ index: 0, mime_type: "image/png" }])]);
		await waitFor(() => expect(pendingRows(view)).toHaveLength(0));
		const rendered = Array.from(view.container.querySelectorAll('img[alt="attachment"]'));
		expect(rendered).toHaveLength(1);
		expect(rendered[0]?.closest("[data-pending-echo]")).toBeNull();
		/* The survivor is the SERVER row's image, addressed by the command id the
		   session wrote it under — not a leftover of the local preview. */
		expect(rendered[0]?.getAttribute("src")).toBe(
			`/api/sessions/s1/image?entry=${COMMAND_ID}&i=0`,
		);
	});

	it("renders every previewable attachment kind, and falls back to the count without bytes", async () => {
		/* No MIME allowlist: the type rides through from the envelope verbatim,
		   so every kind the composer can attach previews the same way, and an
		   attachment with no bytes still states its count. */
		const png = pendingEchoAttachment({ data_b64: "cG5n", mime_type: "image/png" });
		const jpeg = pendingEchoAttachment({ data_b64: "anBn", mime_type: "image/jpeg" });
		const webp = pendingEchoAttachment({ data_b64: "d2VicA==", mime_type: "image/webp" });
		expect(png).toEqual({ mimeType: "image/png", src: "data:image/png;base64,cG5n" });
		expect(jpeg).toEqual({ mimeType: "image/jpeg", src: "data:image/jpeg;base64,anBn" });
		expect(pendingEchoAttachment({ data_b64: "", mime_type: "image/png" })).toBeNull();
		expect(pendingEchoAttachment({ mime_type: "image/png" })).toBeNull();

		registerPendingEcho("s1", {
			commandId: COMMAND_ID,
			text: SENT,
			imageCount: 3,
			attachments: [png!, jpeg!, webp!],
			op: "steer",
			accepted: false,
		});
		const view = open([], true);
		await waitFor(() => expect(pendingRows(view)).toHaveLength(1));
		const sources = Array.from(pendingRows(view)[0]!.querySelectorAll("img")).map((img) =>
			img.getAttribute("src"),
		);
		expect(sources).toEqual([
			"data:image/png;base64,cG5n",
			"data:image/jpeg;base64,anBn",
			"data:image/webp;base64,d2VicA==",
		]);
		/* Previews REPLACE the count line rather than stacking with it, and the
		   steer's pending box carries them like the prompt bubble does. */
		expect(screen.queryByText("3 images attached")).toBeNull();
		expect(pendingRows(view)[0]?.querySelector(".bg-surface")).toBeNull();

		/* Tap-to-enlarge works on the local source too (the viewer takes the
		   same src, no transcript route needed for a pending message). */
		const openViewers = screen.getAllByRole("button", { name: "open image attachment full screen" });
		expect(openViewers).toHaveLength(3);
		fireEvent.click(openViewers[0]!);
		expect(screen.getByAltText("attachment full size").getAttribute("src")).toBe(
			"data:image/png;base64,cG5n",
		);
		fireEvent.click(screen.getByRole("dialog"));
		expect(screen.queryByRole("dialog")).toBeNull();
	});

	it("drops the preview with the echo — no state outlives the row", async () => {
		const png = pendingEchoAttachment({ data_b64: "cG5n", mime_type: "image/png" });
		registerPendingEcho("s1", {
			commandId: COMMAND_ID,
			text: SENT,
			imageCount: 1,
			attachments: [png!],
			op: "prompt",
			accepted: false,
		});
		const view = open([], true);
		await waitFor(() => expect(pendingRows(view)).toHaveLength(1));
		expect(pendingRows(view)[0]?.querySelector("img")?.getAttribute("src")).toBe(PNG_DATA_URL);

		clearPendingEchoes();
		await waitFor(() => expect(pendingRows(view)).toHaveLength(0));
		expect(view.container.querySelector('img[alt="attachment"]')).toBeNull();
	});
});
