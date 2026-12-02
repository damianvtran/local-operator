/**
 * Ask response row — the transcript card for a queued ask SETTLING
 * (`ask_response`) and for its deadline passing (`ask_timeout`), design §4/§5.
 *
 * WHY A CARD AND NOT A NOTICE LINE. Both kinds land in the same place the
 * notices do, and both are one line at rest — but they are the only rows in the
 * transcript that carry the structured Q&A that produced them, and the design's
 * rule is that no surface re-derives Q&A from the sentence (`asks/render.py`).
 * So the disclosure shows the questions and the answers the runtime recorded,
 * which is also what makes a LATE answer readable: the reader can see what they
 * answered and what the agent had already been told.
 *
 * ONE LINE AT REST (§7.4), and the line is the runtime's own — `entry.text` is
 * the shared `harness/rows.py` copy (`a-745e · "Which region?" — Answered,
 * delivering`; the timeout reads `… — Timed out after 42m, the agent goes ahead
 * without your answer`), the same sentence the TUI prints. Re-authoring it here
 * would be a second wording of one rule, which is exactly what that shared
 * function exists to prevent.
 *
 * THE DISCLOSURE IS THE RECORD. `ask_response` expands to the question/answer
 * pairs; `ask_timeout` expands to the notice the MODEL was given, labelled as
 * such — "Proceed without it: use your recommended option" is an instruction to
 * the agent, not to the reader, and a user who saw it unlabelled would read it
 * as advice to themselves.
 */
import { useId, useState } from "react";
import { cn } from "../lib/cn";
import { messageRuntime } from "../store";
import type { TranscriptEntry } from "../types";
import { InlineChevron } from "./condense-rows";

const GLYPH: Record<string, string> = {
	answered: "✓",
	late: "✓",
	declined: "✕",
	timed_out: "!",
};

/** Inline Lucide `clock` (ISC) matching the relay's zero-icon-dependency convention. */
function ClockIcon() {
	return (
		<svg
			width={12}
			height={12}
			viewBox="0 0 24 24"
			fill="none"
			stroke="currentColor"
			strokeWidth="2"
			strokeLinecap="round"
			strokeLinejoin="round"
			aria-hidden="true"
			focusable="false"
			className="pointer-events-none shrink-0"
		>
			<circle cx="12" cy="12" r="10" />
			<polyline points="12 6 12 12 16 14" />
		</svg>
	);
}

/** Safely extract a single trimmed question string from either a plain string or `{ question }` object, never coercing objects to `"[object Object]"`. */
function extractQuestionText(item: unknown): string {
	if (typeof item === "string") return item.trim();
	if (item && typeof item === "object" && !Array.isArray(item)) {
		const raw = (item as Record<string, unknown>).question;
		if (typeof raw === "string") return raw.trim();
	}
	return "";
}

function normalizeCopy(value: string): string {
	return value.replace(/\s+/g, " ").trim();
}

function isPrivateTimeoutQuestion(item: unknown): boolean {
	if (!item || typeof item !== "object" || Array.isArray(item)) return false;
	const { secret, question_id: questionId } = item as Record<string, unknown>;
	// Match Core's case-sensitive site-id predicate; these prompts are ours.
	// A populated non-site id (including a malformed one) stays private.
	const site = typeof questionId === "string" && questionId.startsWith("site:v1:");
	return Boolean(secret || (questionId && !site));
}

function timeoutQuestionTexts(raw: unknown): string[] {
	if (!Array.isArray(raw)) {
		const question = typeof raw === "string" ? raw.trim() : "";
		return question ? [question] : [];
	}
	// Some Relay versions sent entire question mappings. A private member
	// protects the entire ask; filtering only that member would still leak it.
	return raw.some(isPrivateTimeoutQuestion) ? [] : raw.map(extractQuestionText).filter(Boolean);
}

export function AskRow({ entry }: { entry: TranscriptEntry }) {
	const [open, setOpen] = useState(false);
	const detailId = useId();
	const details = entry.details ?? {};
	const timeout = entry.kind === "ask_timeout";
	const status = String(details.status || (timeout ? "timed_out" : "answered"));
	const rawDetail = timeout && typeof details.text === "string" ? details.text.trim() : "";
	const summaryNorm = normalizeCopy(typeof entry.text === "string" ? entry.text : "");
	const detail =
		rawDetail !== "" && normalizeCopy(rawDetail) !== summaryNorm ? rawDetail : "";

	if (timeout) {
		const timeoutQuestions = timeoutQuestionTexts(details.questions);
		return (
			<div
				data-testid="ask-row"
				data-ask-id={details.ask_id}
				data-ask-status={status}
				data-ask-timeout-card=""
				className="flex min-w-0 flex-col gap-2 rounded-lg border border-hairline bg-surface/50 px-3 py-2.5"
			>
				{timeoutQuestions.length > 0 ? (
					<div className="flex flex-col gap-1" data-ask-timeout-questions="">
						{timeoutQuestions.map((question, index) => (
							<div key={index} className="flex items-baseline gap-2">
								{timeoutQuestions.length > 1 ? (
									<span className="shrink-0 font-mono text-mono-sm text-ink-dim">
										{index + 1}/{timeoutQuestions.length}
									</span>
								) : null}
								<p className="min-w-0 flex-1 text-body-sm font-medium text-ink break-words whitespace-pre-line">
									<bdi dir="auto">{question}</bdi>
								</p>
							</div>
						))}
					</div>
				) : null}
				<div className="flex flex-wrap items-center gap-x-2 gap-y-1">
					<span
						data-ask-timeout-badge=""
						className="inline-flex shrink-0 items-center gap-1 rounded-sm border border-warning-border/40 bg-warning-wash px-1.5 py-0.5 text-meta font-medium text-warning"
					>
						<ClockIcon />
						<span>{messageRuntime.t("relay.asks.card.timed_out_badge")}</span>
					</span>
					{entry.text ? (
						<span className="min-w-0 flex-1 text-meta text-ink-muted break-words">
							<bdi dir="auto">{entry.text}</bdi>
						</span>
					) : null}
				</div>
				{detail ? (
					<div className="border-t border-hairline/60 pt-1">
						<button
							type="button"
							aria-expanded={open}
							aria-controls={detailId}
							onClick={() => setOpen((was) => !was)}
							className="group -mx-1.5 -mb-1 flex min-h-11 w-[calc(100%+0.75rem)] items-center gap-1.5 rounded-md px-1.5 py-2 text-start text-meta text-ink-dim transition-colors select-none hover:bg-surface hover:text-ink active:bg-surface focus-visible:text-ink focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent"
						>
							<span className="min-w-0 truncate">{messageRuntime.t("relay.asks.row.told")}</span>
							<InlineChevron
								open={open}
								className="text-ink-dim group-hover:text-ink-muted group-focus-visible:text-ink-muted"
							/>
						</button>
						{open ? (
							<div
								id={detailId}
								data-ask-timeout-told=""
								className="mt-1.5 border-s border-hairline ps-2.5 py-0.5"
							>
								<p className="text-body-sm text-ink-muted whitespace-pre-wrap break-words">
									<bdi dir="auto">{detail}</bdi>
								</p>
							</div>
						) : null}
					</div>
				) : null}
			</div>
		);
	}

	const pairs = pairAnswers(entry);
	const hasDetails = pairs.length > 0;
	const tone =
		details.severity === "warning"
			? "text-warning"
			: status === "declined"
				? "text-ink-muted"
				: "text-success";

	return (
		<div
			data-testid="ask-row"
			data-ask-id={details.ask_id}
			data-ask-status={status}
			className="rounded-sm bg-surface px-1.5"
		>
			<button
				type="button"
				onClick={() => hasDetails && setOpen(!open)}
				className="flex min-h-11 w-full items-center gap-1.5 text-start select-none"
			>
				<span aria-hidden className={cn("w-4 shrink-0 text-center font-mono text-mono-sm", tone)}>
					{GLYPH[status] ?? "•"}
				</span>
				<span className="min-w-0 flex-1 text-body-sm text-ink-muted">{entry.text}</span>
				{hasDetails ? (
					<span aria-hidden className="lo-directional shrink-0 text-ink-dim">
						{open ? "▾" : "▸"}
					</span>
				) : null}
			</button>
			{open ? (
				<div className="flex flex-col gap-1.5 pb-1.5 ps-5">
					{pairs.length > 0 ? (
						<dl className="flex flex-col gap-1.5">
							{pairs.map((pair, index) => (
								<div key={index} className="flex flex-col">
									<dt className="text-body-sm text-ink-muted">{pair.question}</dt>
									<dd className="text-body-sm text-ink">{pair.answer || "—"}</dd>
								</div>
							))}
						</dl>
					) : null}
				</div>
			) : null}
		</div>
	);
}

/** The row's structured Q&A, as `ask_response` details carry it.
 *
 *  The answer map holds a secret answer as the KEY the runtime stored, never the
 *  value — so a secret's row shows the key name, which is the strongest honest
 *  statement this surface can make about it. */
function pairAnswers(entry: TranscriptEntry): { question: string; answer: string }[] {
	const details = entry.details ?? {};
	const questions = Array.isArray(details.questions) ? details.questions : [];
	const answers = details.answers ?? {};
	return questions.map((question) => {
		const chosen = answers[String(question?.id || "")];
		const labels = Array.isArray(chosen) ? chosen.map((value) => String(value)) : [];
		return {
			question: extractQuestionText(question),
			answer: labels
				.map((label) => {
					const option = (question?.options ?? []).find((opt) => opt.label === label);
					return option?.description ? `${label} — ${option.description}` : label;
				})
				/* THE SAME SEPARATOR AS THE CARD'S RECEIPT (`lib/asks.ts`
				   `answeredPairs`): an option's `label — description` must not run
				   into a typed answer with a comma that could belong to either. */
				.join(" · "),
		};
	});
}
