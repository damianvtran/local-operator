/**
 * The answer card's rules, pure (PR 3c of the ask revamp: the relay twin of
 * `src/features/session/ask-answer.ts` in local-operator-mobile, #535; design spec
 * §4 and §5; the operator's rulings of 2026-12-17). No React, no strings: the card
 * draws what these return and the words come from the catalogue.
 *
 * THE LATE-ANSWER RULING. A timed-out ask can still be answered from this page and
 * is then recorded `late` ("Answered late — the agent was told"). The computer
 * already takes it (`AskQueue.respond` accepts a `timed_out` ask, and the relay's
 * `ask_respond` forwards the answer without looking at the status). Nothing else
 * is accepted: a withdrawn, answered, declined, dismissed or expired ask refuses.
 * So only `timed_out` offers Send late, and every other over-for-answering state
 * keeps the typed draft for Copy my answer.
 *
 * This REVERSES the rule `isLapsed` used to state ("a lapsed ask is shown, not
 * offered", Ben's report of 2026-10-15): the operator decided on 2026-12-17 that a
 * late answer is allowed and marked late.
 */
import { HttpError } from "../api";
import type { AskDraft } from "../store";
import type { AskQuestion } from "../types";
import { type AskStateReading, type AskStateRow, askStateReading } from "./ask-state";

/** Whether a card may still send something past its deadline. */
export const isLateAnswerable = (status: string): boolean => status === "timed_out";

/** What a card is, by status and by whether the reader has a draft to keep.
 *
 *  - `answer`: waiting. Editable, Send.
 *  - `late`: timed out. Editable, Send late.
 *  - `kept`: the ask is over for answering (withdrawn, answered elsewhere, ...) but
 *    the reader typed something: it stays visible, read-only, with "Your answer was
 *    not sent. It is kept below." and Copy my answer.
 *  - `expired`: too old, nothing typed.
 *  - `receipt`: settled, nothing typed: the questions and the recorded answers. */
export type CardMode = "answer" | "late" | "kept" | "expired" | "receipt";

export function cardMode(input: { status: string; hasDraft: boolean }): CardMode {
	if (input.status === "open") return "answer";
	if (isLateAnswerable(input.status)) return "late";
	/* A late answer WAS sent: whatever is still in the draft store went to the agent,
	   so it is the receipt, not "kept". */
	if (input.hasDraft && input.status !== "late") return "kept";
	return input.status === "expired" ? "expired" : "receipt";
}

/** Whether a draft says anything: a tick, typed text, or a skip. `secretIds`: a
 *  secret's value lives in the card's memory but is NEVER "kept" (the draft store
 *  drops it), so a card that held only a secret must not say "Your answer ... is
 *  kept below" or offer to copy what is not there. */
export function draftHasContent(draft: AskDraft | null, secretIds: ReadonlySet<string> = new Set()): boolean {
	if (draft === null) return false;
	if (draft.skipped.some((id) => !secretIds.has(id))) return true;
	return Object.entries(draft.answers).some(
		([id, cell]) => !secretIds.has(id) && cell.some((value) => value.trim() !== ""),
	);
}

export type SendLabel =
	| { key: "send_answer" }
	| { key: "send_answers" }
	| { key: "send_late" }
	/** "Answer N more to send": says WHY the button is grey. Only where there is more
	 *  than one question; one question's reason is the line under the bar. */
	| { key: "send_more"; count: number };

/** The Send button's words. A multi-question ask that is not complete names how many
 *  answers are missing; a late send keeps "Send late" whenever it could go, so the
 *  word that says the ask is late never disappears. */
export function sendLabel(input: { mode: CardMode; total: number; unfilled: number }): SendLabel {
	if (input.total > 1 && input.unfilled > 0) return { key: "send_more", count: input.unfilled };
	if (input.mode === "late") return { key: "send_late" };
	return { key: input.total > 1 ? "send_answers" : "send_answer" };
}

/** Which of a multi-question ask's fields fold into a one-line chip. Only while the
 *  keyboard is up (the question being edited needs the room) and only for a question
 *  that is already answered or skipped and is not the one being edited; the chip
 *  reopens it. */
export function foldedQuestions(input: {
	keyboardUp: boolean;
	editing: string | null;
	questions: readonly { id: string; filled: boolean }[];
}): ReadonlySet<string> {
	if (!input.keyboardUp || input.questions.length < 2) return new Set();
	return new Set(
		input.questions.filter((q) => q.filled && q.id !== input.editing).map((q) => q.id),
	);
}

const CHIP_MAX = 28;

/** The words that stand for a question's answer in its chip: the ticked labels and
 *  the typed text, cut to one short line; `null` for a skipped question (the chip
 *  then says "skipped"). A secret shows that it is done, never what it holds. */
export function chipAnswer(input: { question: AskQuestion; cell: readonly string[]; skipped: boolean }): string | null {
	if (input.skipped) return null;
	if (input.question.secret === true) return "••••";
	const joined = input.cell
		.map((value) => value.replace(/\s+/g, " ").trim())
		.filter((value) => value !== "")
		.join(", ");
	return joined.length > CHIP_MAX ? `${joined.slice(0, CHIP_MAX - 1).trimEnd()}…` : joined;
}

/** The question the "Skip" in the ⋯ menu applies to: the one being edited if it can
 *  be skipped, else the first unfilled one that can. A question can be skipped where
 *  it cannot be sent empty: free text, or any question of a multi-question ask (the
 *  rule the in-card button follows). `null` when there is none. */
export function skippableQuestion(input: {
	questions: readonly AskQuestion[];
	editing: string | null;
	filled: (question: AskQuestion) => boolean;
	skipped: (question: AskQuestion) => boolean;
}): AskQuestion | null {
	const can = (q: AskQuestion) => input.questions.length > 1 || (q.options ?? []).length === 0;
	const open = input.questions.filter((q) => can(q) && !input.skipped(q) && !input.filled(q));
	return open.find((q) => String(q.id) === input.editing) ?? open[0] ?? null;
}

/** The text "Copy my answer" puts on the clipboard: each question and what the reader
 *  typed for it, secrets excluded (a secret is never kept, so it is never here).
 *  Empty when nothing was typed. */
export function copyableAnswer(input: { questions: readonly AskQuestion[]; draft: AskDraft }): string {
	const blocks: string[] = [];
	for (const question of input.questions) {
		if (question.secret === true) continue;
		const value = (input.draft.answers[String(question.id)] ?? []).filter((entry) => entry.trim() !== "");
		if (value.length === 0) continue;
		blocks.push((input.questions.length > 1 ? `${question.question}\n` : "") + value.join("\n"));
	}
	return blocks.join("\n\n");
}

/* --------------------------------------------------------- refused answers */

/** A refusal said by what is true NOW, not by the computer's own sentence.
 *
 *  `offline`: nothing reached the computer (or whether it did is unknown), so the
 *  reading is the shared "Not sent — you're offline. Retry".
 *  `state`: the computer answered no, and the ask as it now stands says why in the
 *  shared vocabulary ("Answered on your desktop", "Withdrawn — ..."), which also
 *  names the surface, as the operator asked.
 *  `open`: it refused while the ask still reads waiting or late-answerable; this
 *  page cannot name a reason it was not told. */
export type Refusal =
	| { kind: "offline"; reading: AskStateReading }
	| { kind: "state"; reading: AskStateReading }
	| { kind: "open" };

/** Whether a failure is a definitive "no" from the computer: an HTTP refusal below
 *  the 5xx band. A 5xx, a dropped request or a timeout may or may not have landed,
 *  so it is "not sent", never a verdict. */
const definitive = (failure: unknown): boolean =>
	failure instanceof HttpError && failure.status >= 400 && failure.status < 500;

export function refusalFor(input: { failure: unknown; row: AskStateRow | null; now: number }): Refusal {
	if (!definitive(input.failure)) {
		return { kind: "offline", reading: askStateReading(input.row ?? {}, { now: input.now, notSent: true }) };
	}
	if (input.row === null) return { kind: "open" };
	const status = String(input.row.status || "open");
	if (status === "open" || isLateAnswerable(status)) return { kind: "open" };
	return { kind: "state", reading: askStateReading(input.row, { now: input.now }) };
}
