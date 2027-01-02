import { useScrollCues } from "../lib/use-scroll-cues";
/**
 * The transcript: user bubbles, assistant prose (markdown), one-line tool
 * rows, quiet notices and compaction markers. Rendered as a tail window of
 * the projection's array — ~120 entries — with a "load earlier" affordance
 * at the top that pages the SAME array client-side; the daemon's snapshot
 * already caps the history it sends.
 *
 * Auto-scroll: the view follows the tail only while the user is already at
 * the bottom. Scrolling up to read must never be yanked back by a repaint.
 */
import { useEffect, useId, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from "react";
import type { AssistantPart, InlineUiMessages, ReplyCard } from "../inline-ui-parts";
import { replyKey, usePublishReplies } from "./inline-replies";
import { AssistantContent } from "./inline-ui";
import { AskRow } from "./ask-row";
import { useAskChipHost } from "./ask-id";
import { useCurrentSessionId } from "./session-mention-pill";
import { BridgeCardBodyPanel, isBridgeCardNotice } from "./bridge-card-body";
import { AttachmentImage } from "./attachment-image";
import { ImageGenCard } from "./image-gen-card";
import { SupplementBlock } from "./supplement-block";
import { hasToolRowDetails, ToolRow, ToolRowDetails } from "./tool-row";
import { RowBoundary } from "./row-boundary";
import { JumpToLatest } from "./jump-to-latest";
import { Disclosure } from "./ui/disclosure";
import { Button } from "./ui/button";
import { CONTENT_RESIZED_EVENT } from "../lib/content-resized";
import { MESSAGE_PRESSED_EVENT } from "../lib/message-fold";
import { followScrollTop, jumpOffered, newCommandIds } from "../lib/scroll-follow";
import { readSavedScrollOffset, writeSavedScrollOffset } from "../lib/scroll-memory";
import { getHistory, getSubagentHistory, sessionChecklist, type TranscriptPage } from "../api";
import { ChecklistContext, createChecklist } from "../checklist";
import { messageRuntime, useCapabilities } from "../store";
import { cn } from "../lib/cn";
import { isPrivateAskQuestion } from "../lib/asks";
import { hasVideoReceiptDetails } from "../lib/condense-predicates";
import { IMAGE_GEN_TOOLS } from "../lib/image-gen";
import {
	hubReceiptLabel,
	isHubReceipt,
	quietGroupClauseFacts,
	quietGroupLabel,
	type QuietGroup,
} from "../lib/quiet-groups";
import { beatLive, type SupplementBeat } from "../lib/supplement";
import { pendingEchoCaption, type PendingEcho } from "../pending-echo";
import type { TodoPhase, TranscriptEntry } from "../types";
import { useInlineTodos } from "./inline-todos";
import {
	bridgeReceiptSenderOf,
	certifiedPeerCycleMemberIds,
	cleanReceiptSender,
	isEphemeralNestedEvalTool,
	isTransientLiveEntry,
	outerEvalCallId,
	peerPrimaryNameOf,
	peerSenderNameOf,
	positivePidLabel,
	rowKey,
} from "../lib/condense-records";
import { firstHistoryCursor, projectionHeadPinned } from "../lib/history-cursor";
import { UserText } from "./user-text";
import {
	canonicalQuietGroupsOf,
	composeCondensedEntries,
	isCalmAskTool,
	probeNewestTurn,
	stepPendingClock,
	type CondenseEntry,
	type PendingTurnClock,
} from "../lib/condense-view";
import { CalmReceiptBar, InlineChevron, PendingTurnBar, TurnBar } from "./condense-rows";
import { listenForRevealInterrupts, revealRow, settleReveals } from "../lib/stream-reveal";

const PAGE = 120;

/* Severity glyphs, matching the TUI's NOTICE_GLYPHS exactly (transcript.py).
   Severity was HUE-ONLY on this surface: measured against the theme tokens,
   `danger` and `ink-dim` sit at 1.30:1, and across all 31 themes those two are
   within 1.6:1 on 30 of them (exactly 1.00:1 on six). Desaturated — grayscale,
   a cheap screen, low vision, bright sun — "turn failed", "compaction failed"
   and a routine wake receipt collapsed into one indistinguishable grey, while
   the TUI stayed readable because it fronts every notice with a symbol.

   The glyph is the redundant channel that makes the distinction survive losing
   colour, and `tool-row.tsx` already leads with a state glyph (✓/✗), so
   without this the surface was speaking two visual languages for one idea. */
const NOTICE_GLYPHS = {
	error: "✗",
	warning: "!",
	info: "·",
} as const;

function NoticeRow({
	entry,
	insideGroup = false,
	onSwitchModel,
}: {
	entry: TranscriptEntry;
	insideGroup?: boolean;
	onSwitchModel?: () => void;
}) {
	const severity = entry.details.severity;
	const isWake = entry.details.notice_kind === "wake";
	/* A wake is a DELIVERY RECEIPT, not a failure or a warning, so it takes a
	   neutral marker rather than a severity one — but it still gets one,
	   because a row with no glyph in a column of glyphed rows reads as a
	   rendering bug.

	   `○` is the TUI's own ASCII wake glyph (`glyphs.py`, "a clock face"),
	   deliberately not the ⏰ emoji: an emoji renders from the colour font, so
	   it keeps its hue under the grayscale test this glyph exists to pass and
	   carries far more visual weight than the ✗/!/· it sits beside — two
	   inks and two weights for one column. */
	const glyph = isWake ? "○" : severity ? NOTICE_GLYPHS[severity] : NOTICE_GLYPHS.info;
	const customType = entry.custom_type || entry.details?.custom_kind;
	// Admitted media `job_result` receipts (video/music) can carry empty prose;
	// synthesize a visible fallback so they never render a blank `·` ghost dot.
	let noticeBody: ReactNode = entry.text;
	if (!entry.text.trim() && customType === "job_result") {
		const fallbackJobName = jobResultLabelOf(entry);
		noticeBody = fallbackJobName ? (
			<bdi dir="auto">{fallbackJobName}</bdi>
		) : (
			messageRuntime.t("relay.transcript.label.job")
		);
	}
	const showSwitchModel =
		entry.kind === "notice" &&
		!insideGroup &&
		severity === "error" &&
		entry.details.provider_recovery?.switch_model === true &&
		Boolean(onSwitchModel);
	if (showSwitchModel) {
		return (
			<div className="text-meta flex items-start gap-1.5 break-words text-danger">
				<span aria-hidden="true" className="w-4 shrink-0 text-center font-mono">
					{glyph}
				</span>
				<div className="flex min-w-0 flex-col items-start gap-2 text-start">
					<p className="min-w-0 text-start">
						<bdi dir="auto">{noticeBody}</bdi>
					</p>
					<Button
						variant="tonal"
						className="min-h-11 self-start border border-control"
						onClick={onSwitchModel}
					>
						<bdi dir="auto">
							{messageRuntime.t("relay.transcript.notice.switch_model")}
						</bdi>
					</Button>
				</div>
			</div>
		);
	}
	return (
		/* Severity ink mirrors the TUI's NoticeBlock kind. A refusal, a failed
		   turn and a failed compaction are things the user has to know
		   happened; an unattended gate timeout is something they may have to
		   act on. Everything else keeps the quiet default — the loudest ink in
		   the palette is worth nothing once routine receipts are wearing it. */
		<p
			className={cn(
				"text-meta flex gap-1.5 break-words",
				severity === "error" && "text-danger",
				severity === "warning" && "text-warning",
				/* `info` and absent are ONE case, not two. Written as three
				   branches this fell through all of them for an explicit
				   `severity: "info"` and rendered with no ink class at all —
				   while NOTICE_GLYPHS above does handle `info`, so the table
				   and the renderer disagreed about the same tier. Latent (no
				   producer emits it today) and exactly the shape of the
				   typed-but-unread field this delta exists to remove. */
				(!severity || severity === "info") && "text-ink-dim",
			)}
		>
			{/* aria-hidden: the glyph is a redundant encoding of the severity
			    already carried by the text, so announcing "✗" adds noise for a
			    screen reader rather than information. `shrink-0` keeps the
			    marker on the first line when the text wraps.

			    `w-4 text-center font-mono` is the glyph-column recipe
			    `tool-row.tsx` already uses, and it is what makes the column a
			    column: bare `shrink-0` sizes each marker to its own advance
			    width in the PROPORTIONAL body font, so the text beside it
			    started anywhere across a 7.6px range (21.6→29.1px) — worst on
			    the highest-severity rows, which are the ones the eye should
			    catch fastest. A fixed monospace box makes every notice's text
			    start on one edge. */}
			<span aria-hidden="true" className="w-4 shrink-0 text-center font-mono">
				{glyph}
			</span>
			<span className="min-w-0">{noticeBody}</span>
		</p>
	);
}

const JOB_RESULT_LINE_BREAK = /\r?\n/;
const JOB_RESULT_LABEL_RE =
	/^(?:background job|subagent)\s+(['"])([^\n]+?)\1(?:\s+(?:completed|failed|cancelled|paused|finished)\b|\s*[:.\u2014-]|$)/i;

/** Extract a clean job/subagent label from a `job_result` notice (`details.label`
    or first line `background job '<label>' ...`), handling CRLF and apostrophes. */
function jobResultLabelOf(entry: TranscriptEntry): string | null {
	const detailLabel = cleanReceiptSender(entry.details?.label);
	if (detailLabel) return detailLabel;
	const trimmed = entry.text.trim();
	if (!trimmed) return null;
	const firstLine = trimmed.split(JOB_RESULT_LINE_BREAK, 1)[0] ?? "";
	const match = JOB_RESULT_LABEL_RE.exec(firstLine);
	if (!match) return null;
	const parsed = cleanReceiptSender(match[2]);
	return parsed || null;
}

function isCalmJobResultNotice(entry: TranscriptEntry): boolean {
	const customType = entry.custom_type || entry.details?.custom_kind;
	if (customType !== "job_result") return false;
	if (
		entry.details?.severity === "error" ||
		entry.details?.severity === "warning" ||
		entry.terminal === true
	) {
		return false;
	}
	if (entry.details?.material === "music") return false;
	if (hasVideoReceiptDetails(entry.details)) return false;
	return true;
}

const RAW_ASK_ARG_RE = /^(?:questions?|timeout|relay)\s*=/i;
const RAW_COLLECTION_RE = /^(?:\[\s*[\[{'"]|\{\s*(?:['"]|[\w-]+\s*:)|\[\s*(?:object object|\.{3}|…)?\s*\]$|\{\s*\}$)/i;
const RAW_SCALAR_LIST_RE = /^\[\s*(?:[+-]?\d+(?:\.\d+)?|true|false|null|none)\s*(?:,|\]$)/i;
const BARE_ASK_WAIT_RE = /^(?:\d+(?:[.,]\d+)?\s*(?:ms|[smhdw]|secs?(?:onds?)?|mins?(?:utes?)?|hrs?|hours?|days?|weeks?)\s*)+$/i;

const isRawCollection = (text: string) => RAW_COLLECTION_RE.test(text) || RAW_SCALAR_LIST_RE.test(text);

function readableAskQuestion(value: unknown): string {
	const text = cleanReceiptSender(value);
	// Reject serialized arguments, not bracketed or duration-led human prose.
	return text.toLowerCase() === "ask" || RAW_ASK_ARG_RE.test(text) ||
		isRawCollection(text) || BARE_ASK_WAIT_RE.test(text)
		? "" : text;
}

function askToolQuestionSummary(entry: TranscriptEntry): string {
	if (entry.ask_caption_safe === false) return "";
	const raw = entry.details?.args;
	const args = raw && typeof raw === "object" && !Array.isArray(raw) ? raw : undefined;
	const questions: unknown = args?.questions;
	// An explicitly protected member wins even on mixed-version rows that also
	// carry a summary. Only Core can attest to compacted prose; a neutral
	// canonical summary must never fall through to the expansion arguments.
	if (args?.relay || isPrivateAskQuestion(args) ||
		(Array.isArray(questions) ? questions.some(isPrivateAskQuestion) : isPrivateAskQuestion(questions))) {
		return "";
	}
	if (entry.ask_caption_safe === true) return readableAskQuestion(entry.summary);
	// Older summaries have unknown provenance. Use only the legacy structured
	// form, never scalar `questions` (it may be a compacted collection).
	if (questions == null) return readableAskQuestion(args?.question);
	if (!Array.isArray(questions)) return "";
	let caption = "";
	for (const item of questions) {
		const prompt = item && typeof item === "object" && !Array.isArray(item)
			? (item as Record<string, unknown>).question : item;
		if (typeof prompt !== "string") return "";
		caption ||= readableAskQuestion(prompt);
	}
	return caption;
}

function isCalmWakeNotice(entry: TranscriptEntry): boolean {
	const customType = entry.custom_type || entry.details?.custom_kind;
	if (entry.details?.notice_kind !== "wake" && customType !== "wake_prompt") return false;
	if (
		entry.details?.severity === "error" ||
		entry.details?.severity === "warning" ||
		entry.terminal === true
	) {
		return false;
	}
	return true;
}

const WAKE_DIVIDER = " — ";
const WAKE_ALIAS_RE = /^(?:wake(?:[_ -]prompt)?|scheduled wake|\(alarm\))[.!]?$/i;
// Older Relay joins the schedule headline and the delivered prompt on one
// line. Only split a recognizable schedule headline, not an em dash in prose.
const LEGACY_WAKE_HEADLINE_RE = /^(?:[\w-]+|.+ \(\d+(?:\/\d+)?(?:, every [^)]+)?\)\.?)$/;

function wakeReceiptContent(entry: TranscriptEntry, label: string): { headline?: string; body?: string } {
	const text = typeof entry.text === "string" ? entry.text.trim() : "";
	const visibleHeadline = (value: string) => {
		const line = cleanReceiptSender(value);
		return WAKE_ALIAS_RE.test(line) || line.toLowerCase() === label.toLowerCase() ||
			isRawCollection(line) || /^\(alarm\)\s/i.test(line) ? "" : line;
	};
	if (!visibleHeadline(text)) return {};

	const split = entry.details?.wake_headline_chars;
	let head: string;
	let rest: string;
	if (split !== undefined) {
		// Core counts code points on the already-capped legacy line, so no
		// copy of the body is needed and astral characters do not move the cut.
		const chars = Array.from(text);
		if (!Number.isInteger(split) || split < 0 || split > chars.length) return {};
		head = chars.slice(0, split).join("");
		rest = chars.slice(split).join("");
	} else {
		const divider = text.indexOf(WAKE_DIVIDER);
		head = divider === -1 ? text : text.slice(0, divider);
		if (!LEGACY_WAKE_HEADLINE_RE.test(head)) return { body: text };
		if (divider === -1) return visibleHeadline(head) === head ? { headline: head } : { body: text };
		rest = text.slice(divider);
	}
	const headline = visibleHeadline(head);
	const body = rest.startsWith(WAKE_DIVIDER) ? rest.slice(WAKE_DIVIDER.length).trim() : "";
	return {
		headline,
		body: cleanReceiptSender(body) && body.replace(/\s+/g, " ") !== head.trim() ? body : undefined,
	};
}

/** Return an explicit advisory sender name for a hub receipt matching
    `singleReceiptSenderOf` (`label` -> `peerPrimaryNameOf(sender)` -> `job_id`),
    or null when unnamed (never inventing hardcoded English "Parent" / "Subagent"). */
function hubReceiptExplicitSender(entry: TranscriptEntry): string | null {
	const label = cleanReceiptSender(entry.details?.label);
	if (label) return label;
	const senderName = peerPrimaryNameOf(entry.details?.sender);
	if (senderName) return senderName;
	const jobId = cleanReceiptSender(entry.details?.job_id);
	return jobId || null;
}

function ForkPoint() {
	return (
		<div data-fork-point="" className="mb-2 flex min-w-0 items-center gap-2 text-meta text-ink-dim select-none">
			<span aria-hidden="true" className="flex-1 border-t border-hairline" />
			<span className="flex min-w-0 items-center gap-1.5">
				<svg aria-hidden="true" focusable="false" className="size-3.5 shrink-0" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
					<circle cx="5" cy="5" r="3" />
					<circle cx="19" cy="5" r="3" />
					<circle cx="12" cy="19" r="3" />
					<path d="M5 8v1a3 3 0 0 0 3 3h8a3 3 0 0 0 3-3V8M12 12v4" />
				</svg>
				<span className="min-w-0 text-center [overflow-wrap:anywhere]">{messageRuntime.t("relay.fork_point.label")}</span>
			</span>
			<span aria-hidden="true" className="flex-1 border-t border-hairline" />
		</div>
	);
}

function Entry({ entry, pid, condensed = false, liveText = false, insideGroup = false, overlay, onSwitchModel }: {
	entry: TranscriptEntry;
	pid: string;
	condensed?: boolean;
	liveText?: boolean;
	insideGroup?: boolean;
	overlay?: readonly AssistantPart[];
	onSwitchModel?: () => void;
}) {
	/* A CHIP NEEDS A SCREEN THAT OWNS ITS ASKS. The context is that screen's
	   opt-in: the session route wraps its transcript in `AskChipHostProvider`, so
	   an id here resolves against THIS conversation; a subagent transcript or any
	   other caller has no provider, and the assistant row there stays plain text.
	   The hook is unconditional — a branch would change the hook count. */
	const askChips = useAskChipHost() !== null;
	const sessionChips = useCurrentSessionId() !== null;
	switch (entry.kind) {
		case "user": {
			/* The user's own words. Right-aligned like the desktop app's bubble,
			   and edged like it: `border-control`, the 3:1-floor token. The agent
			   side has no bubble at all, and the surface ground is only 1.07:1 off
			   the canvas in both Local Operator themes, so this edge is the whole
			   visual difference between the two speakers (the desktop's
			   `UserRow` argues the same). A hairline is 1.25-1.41:1 and would not
			   be seen. */
			const images = entry.images ?? [];
			/* A condensed turn shows the first lines of the message beside its
			   outcome, with a chevron control when the text is very long (8+
			   wrapped lines; `UserText`). Opening the turn removes `condensed`, restoring
			   the identical full bubble and attachments rather than a separately
			   reconstructed row. */
			const bubble = (
				<div className="flex min-w-0 justify-end">
					<div className="flex max-w-[85%] flex-col gap-1.5 rounded-md border border-control bg-surface px-3 py-1.5">
						{/* Attachments render inline like the TUI's image block: the
						   picture the user sent is part of the turn, not a stripped
						   "[image attached]" note. AttachmentImage owns the loading
						   and failure states (reserved box, designed placeholder) so
						   a flaky-link 404 or a slow decode never shows a broken
						   glyph or reflows the bubble. */}
						{images.length > 0 ? (
							<div className="flex flex-wrap gap-1.5">
								{images.map((img) => (
									<AttachmentImage
										key={img.index}
										pid={pid}
										entryId={entry.id}
										index={img.index}
									/>
								))}
							</div>
						) : null}
						{entry.text ? <UserText entryId={entry.id} text={entry.text} folded={condensed} /> : null}
					</div>
				</div>
			);
			// Keep the divider with its row through paging, but outside the
			// selectable message and its fold. Pending echoes have no such fact.
			return <>{entry.fork_point === true ? <ForkPoint /> : null}{bubble}</>;
		}
		case "steer":
			return (
				<div className="flex min-w-0 justify-end">
					<div className="flex max-w-[85%] flex-col gap-1.5 rounded-md border border-control px-3 py-1 text-body-sm text-ink-muted break-words">
						{/* A steer can carry images exactly like a prompt (the composer
						   sends them on the steer op while a turn runs). Rendering only
						   the text left an image-only steer as an EMPTY bordered pill
						   and hid the thumbnails of a captioned one. */}
						{(entry.images ?? []).length > 0 ? (
							<div className="flex flex-wrap gap-1.5">
								{(entry.images ?? []).map((img) => (
									<AttachmentImage key={img.index} pid={pid} entryId={entry.id} index={img.index} />
								))}
							</div>
						) : null}
						{entry.text ? <div className="whitespace-pre-wrap">{entry.text}</div> : null}
					</div>
				</div>
			);
		case "parent_message":
		case "subagent_message": {
			// Media belongs to the entry, not its fold eligibility or group anchor.
			const media = (entry.images ?? []).map(img => <AttachmentImage key={img.index} pid={pid} entryId={entry.id} index={img.index} />);
			// The child launch/user task also uses this kind during loading/error.
			// Without producer facts it is a visible request boundary, not hub traffic.
			if (!isHubReceipt(entry)) return entry.kind === "parent_message" ? (
				<div className="flex min-w-0 justify-end"><div className="max-w-[85%] rounded-md border border-control bg-surface px-3 py-1.5"><span className="block text-meta text-ink-dim">Parent</span><p className="text-body-sm text-ink whitespace-pre-wrap break-words">{entry.text}</p>{media}</div></div>
			) : (
				<div className="min-w-0 rounded-sm border-s-2 border-s-hairline ps-3"><span className="block text-meta text-ink-dim">Subagent</span><p className="text-body-sm text-ink whitespace-pre-wrap break-words">{entry.text}</p>{media}</div>
			);
			// A receipt is internal traffic, not an end-aligned human turn.
			const label = hubReceiptLabel(entry);
			const intent = [entry.details?.expects_reply === true ? "Reply requested" : "", entry.details?.steer === true ? "Steered" : ""].filter(Boolean);
			const bodyText = typeof entry.details?.body === "string" ? entry.details.body : entry.text;
			const isOperatorHub =
				typeof entry.details?.actor === "string" && entry.details.actor.trim() === "operator";
			if (!insideGroup && !isOperatorHub) {
				const explicitSender = hubReceiptExplicitSender(entry);
				const barLabel = explicitSender
					? messageRuntime.t("relay.transcript.tool_group.message_from", { name: explicitSender })
					: messageRuntime.t("relay.transcript.label.peer");
				const cleanedLabel = cleanReceiptSender(entry.details?.label);
				const cleanedJobId = cleanReceiptSender(entry.details?.job_id);
				const metaParts = [
					explicitSender ?? "",
					entry.details?.direction ? `${entry.details.direction}` : "",
					cleanedJobId && cleanedLabel ? `Job ${cleanedJobId}` : "",
					...intent,
				].filter(Boolean);
				const hasBody = bodyText.trim().length > 0;
				const hasDetails = metaParts.length > 0 || hasBody || media.length > 0;
				return (
					<CalmReceiptBar label={barLabel} dataKind="hub">
						{hasDetails ? (
							<div className="flex flex-col gap-2">
								{metaParts.length > 0 ? (
									<p className="text-meta text-ink-muted">
										<bdi dir="auto">{metaParts.join(" · ")}</bdi>
									</p>
								) : null}
								{hasBody ? (
									<p className="text-body-sm text-ink whitespace-pre-wrap break-words">
										<bdi dir="auto">{bodyText}</bdi>
									</p>
								) : null}
								{media.length > 0 ? (
									<div className="flex flex-wrap gap-1.5">{media}</div>
								) : null}
							</div>
						) : undefined}
					</CalmReceiptBar>
				);
			}
			return <Disclosure header={<span className="text-meta text-ink-dim">Hub · From {label}{intent.length ? ` · ${intent.join(" · ")}` : ""}</span>}>
				<div className="flex flex-col gap-2 ps-3">
					<p className="text-meta text-ink-muted">{label}{entry.details?.direction ? ` · ${entry.details.direction}` : ""}{entry.details?.job_id && entry.details?.label ? ` · Job ${entry.details.job_id}` : ""}</p>
					<p className="text-body-sm text-ink whitespace-pre-wrap break-words">{bodyText}</p>
					{media}
				</div>
			</Disclosure>;
		}
		case "peer_message": {
			/* An inbound message from another local lop session (`lop send`).
			   Standalone receipts use the calm one-line disclosure; inside an
			   expanded tool/quiet group they keep the technical `↔` row. */
			const sender = entry.details?.sender ?? {};
			const primaryName = peerPrimaryNameOf(sender);
			const pidLabel = positivePidLabel(sender.pid);
			const modelLabel = cleanReceiptSender(sender.model_label);
			const parts: string[] = [];
			if (primaryName) parts.push(primaryName);
			if (pidLabel) parts.push(pidLabel);
			if (modelLabel) parts.push(modelLabel);
			const label = parts.length > 0 ? parts.join(" · ") : "Peer session";
			if (!insideGroup) {
				const senderName = peerSenderNameOf(sender);
				const barLabel = senderName
					? messageRuntime.t("relay.transcript.tool_group.message_from", { name: senderName })
					: messageRuntime.t("relay.transcript.label.peer");
				const hasBody = entry.text.trim().length > 0;
				const hasDetails = parts.length > 0 || hasBody;
				return (
					<CalmReceiptBar label={barLabel} dataKind="peer">
						{hasDetails ? (
							<>
								{parts.length > 0 ? (
									<span className="block text-meta text-ink-dim">
										<bdi dir="auto">{parts.join(" · ")}</bdi>
									</span>
								) : null}
								{hasBody ? (
									<p className="text-body-sm text-ink whitespace-pre-wrap break-words">
										<bdi dir="auto">{entry.text}</bdi>
									</p>
								) : null}
							</>
						) : undefined}
					</CalmReceiptBar>
				);
			}
			return (
				<div className="min-w-0 rounded-md bg-surface px-3 py-1.5">
					<span className="block text-meta text-ink-dim">↔ {label}</span>
					<p className="text-body-sm text-ink whitespace-pre-wrap break-words">{entry.text}</p>
				</div>
			);
		}
		case "assistant":
			/* No per-row caret: the aggregate WorkingLine at the foot of the
			   transcript is the turn's ONE in-progress indicator (branding §7 —
			   never two animations for the same thing). The streaming row just
			   grows; the working line says it's alive, what it's doing, and for
			   how long. min-w-0 + break-words keep a long URL/path/code span
			   from pushing the row past the viewport (the horizontal-scroll
			   report). */
			return (
				<div className="min-w-0 text-body leading-normal break-words">
					{/* entry.id is durable from the first streamed frame. Withhold messageId only
					    for frame-cap-truncated prefixes (text_complete === false) whose whole-message
					    candidate indices are not authoritative yet. */}
					<AssistantContent rowId={entry.id} messageId={entry.text_complete !== false ? entry.id : undefined} streaming={!entry.final} text={entry.text} overlay={overlay} live={liveText} askChips={askChips} sessionChips={sessionChips} sessionId={pid} />
					{entry.final && !!entry.images?.length && (
						<div className="flex flex-wrap gap-1.5 pt-2">
							{entry.images.map((img) => (
								<figure key={img.index} className="max-w-full">
									<AttachmentImage pid={pid} entryId={entry.id} index={img.index} name={img.name} />
									{img.name && (
										<figcaption dir="auto" className="w-0 min-w-full truncate pt-1 text-meta text-ink-dim">
											{img.name}
										</figcaption>
									)}
								</figure>
							))}
						</div>
					)}
				</div>
			);
		case "tool": {
			/* A flat Ask opens directly to tool details. Keep the technical
			   state cues for failed/interrupted calls and for every grouped row. */
			if (!insideGroup && isCalmAskTool(entry)) {
				const askLabel = messageRuntime.t("relay.transcript.label.ask");
				const question = askToolQuestionSummary(entry);
				const labelDetail = question.toLowerCase() === askLabel.toLowerCase() ? undefined : question;
				const images = entry.images ?? [];
				const showDetails = hasToolRowDetails(entry);
				const hasBody = showDetails || images.length > 0;
				return (
					<CalmReceiptBar label={askLabel} labelDetail={labelDetail} dataKind="ask">
						{hasBody ? (
							<div className="flex flex-col gap-1.5">
								{showDetails ? <ToolRowDetails entry={entry} /> : null}
								{images.length > 0 ? (
									<div className="flex flex-wrap gap-1.5" data-tool-images="">
										{images.map((img) => (
											<AttachmentImage
												key={img.index}
												pid={pid}
												entryId={entry.id}
												index={img.index}
											/>
										))}
									</div>
								) : null}
							</div>
						) : undefined}
					</CalmReceiptBar>
				);
			}
			/* Image-generation calls get the progress card; every other tool
			   keeps the plain one-line row. Picture-bearing `read` (or other
			   non-generator) calls render their full attachment images directly
			   beneath the row when expanded so the reader sees them inline with
			   tap-to-enlarge lightbox support. */
			return IMAGE_GEN_TOOLS.has(entry.tool_name.toLowerCase()) ? (
				<ImageGenCard entry={entry} pid={pid} />
			) : (
				<ToolRow entry={entry} sessionId={pid}>
					{(entry.images ?? []).length > 0 ? (
						<div className="flex flex-wrap gap-1.5 pb-1 ps-6" data-tool-images="">
							{(entry.images ?? []).map((img) => (
								<AttachmentImage
									key={img.index}
									pid={pid}
									entryId={entry.id}
									index={img.index}
								/>
							))}
						</div>
					) : null}
				</ToolRow>
			);
		}
		case "notice":
			/* An inbound Team Bridge card keeps its receipt line and, on a relay
			   that can answer bodies, gains the body panel under it. Standalone
			   cards sit behind the calm one-line disclosure so one tap expands
			   both metadata and the body panel; inside an expanded group they
			   keep the flat technical notice row. */
			if (isBridgeCardNotice(entry)) {
				const bridgeContent = (
					<div className="flex min-w-0 flex-col">
						<NoticeRow entry={entry} />
						<BridgeCardBodyPanel pid={pid} entryId={entry.id} />
					</div>
				);
				if (!insideGroup) {
					const sender = bridgeReceiptSenderOf(entry.details);
					const barLabel = sender
						? messageRuntime.t("relay.transcript.tool_group.message_from", { name: sender })
						: messageRuntime.t("relay.transcript.label.peer");
					return (
						<CalmReceiptBar label={barLabel} dataKind="bridge">
							{bridgeContent}
						</CalmReceiptBar>
					);
				}
				return bridgeContent;
			}
			if (!insideGroup && isCalmJobResultNotice(entry)) {
				const jobLabel = jobResultLabelOf(entry);
				const barLabel = jobLabel
					? messageRuntime.t("relay.transcript.tool_group.message_from", { name: jobLabel })
					: messageRuntime.t("relay.transcript.label.job");
				const hasBody = entry.text.trim().length > 0;
				return (
					<CalmReceiptBar label={barLabel} dataKind="job">
						{hasBody ? (
							<p className="text-body-sm text-ink whitespace-pre-wrap break-words">
								<bdi dir="auto">{entry.text}</bdi>
							</p>
						) : undefined}
					</CalmReceiptBar>
				);
			}
			if (!insideGroup && isCalmWakeNotice(entry)) {
				const wakeLabel = messageRuntime.t("relay.transcript.label.wake");
				const { headline, body } = wakeReceiptContent(entry, wakeLabel);
				return (
					<CalmReceiptBar label={wakeLabel} labelDetail={headline} dataKind="wake">
						{body ? (
							<p className="text-body-sm text-ink whitespace-pre-wrap break-words">
								<bdi dir="auto">{body}</bdi>
							</p>
						) : undefined}
					</CalmReceiptBar>
				);
			}
			return <NoticeRow entry={entry} insideGroup={insideGroup} onSwitchModel={onSwitchModel} />;
		case "compaction":
			return <NoticeRow entry={entry} />;
		/* THE QUEUED ASK SETTLING (design §4/§5). Both kinds carry structured
		   details — the Q&A for a response, the notice's own text for a deadline —
		   so they render through their own card rather than the notice row, which
		   has nowhere to put a disclosure. */
		case "ask_response":
		case "ask_timeout":
			return <AskRow entry={entry} />;
		default:
			return null;
	}
}

function CondensedRows({
	progress, items, pid, overlayFor, liveTextIds, supplements, supplementLive, openRuns, onToggle, activeFallbackElapsedS, pendingSeed = null, insideGroup = false, onSwitchModel,
}: {
	progress?: ReadonlyMap<string, ReactNode>;
	items: readonly CondenseEntry[];
	liveTextIds: ReadonlySet<string>;
	pid: string;
	overlayFor: (entry: TranscriptEntry) => readonly AssistantPart[] | undefined;
	supplements: Record<string, SupplementBeat>;
	supplementLive: (beat: SupplementBeat) => boolean;
	openRuns: ReadonlySet<string>;
	onToggle: (entry: Extract<CondenseEntry, { kind: "turn" }>, open: boolean) => void;
	activeFallbackElapsedS?: number | null;
	/** The pending bar's clock, for the ONE grouped bar that replaced it (`stepPendingClock`). */
	pendingSeed?: { key: string; elapsedS: number } | null;
	insideGroup?: boolean;
	onSwitchModel?: () => void;
}) {
	return items.map((item) => {
		if (item.kind === "row") {
			const beat = supplements[item.entry.id];
			const showBeat = beat && item.entry.kind === "assistant" && !item.condensed;
			return <RowBoundary key={item.key}>
				<div data-completion-anchor={item.entry.id} data-completion-complete={item.entry.final && item.entry.text_complete === true ? "true" : "false"}>
					<Entry entry={item.entry} pid={pid} condensed={item.condensed} insideGroup={insideGroup} overlay={overlayFor(item.entry)} liveText={liveTextIds.has(rowKey(item.entry))} onSwitchModel={onSwitchModel} />
				</div>
				{showBeat ? <SupplementBlock beat={beat} sessionId={pid} jobLive={supplementLive(beat)} /> : null}
				{progress?.get(rowKey(item.entry))}
			</RowBoundary>;
		}
		const children = <CondensedRows items={item.children} pid={pid} overlayFor={overlayFor} liveTextIds={liveTextIds} supplements={supplements}
			supplementLive={supplementLive} openRuns={openRuns} onToggle={onToggle} activeFallbackElapsedS={activeFallbackElapsedS} insideGroup onSwitchModel={onSwitchModel} />;
		const seeded = pendingSeed !== null && pendingSeed.key === item.key;
		return (
			<TurnBar
				key={item.key}
				entry={item}
				pid={pid}
				open={openRuns.has(item.segment.key)}
				activeFallbackElapsedS={seeded ? Math.max(activeFallbackElapsedS ?? 0, pendingSeed.elapsedS) : activeFallbackElapsedS}
				inheritsPendingClock={seeded}
				progress={progress?.size ? item.segment.segmentIds.map(id => progress.get(id)).find(Boolean) : null}
				onToggle={() => onToggle(item, !openRuns.has(item.segment.key))}
			>
				{children}
			</TurnBar>
		);
	});
}

/** The row for one command that is in flight — what the user just sent.
 *
 * It exists because the receipt is not instant: before it, the user's words were
 * only ever in the composer's textarea, so a send on a phone link looked like
 * nothing had happened until the daemon answered and the message appeared out of
 * nowhere. This row is painted at submit and replaced by the real one under the
 * same id (`pending-echo.ts`).
 *
 * It takes the box of the row its OP settles into — the user bubble for a
 * prompt, the quieter steer row for a steer — so that reconciliation is the
 * caption leaving rather than a row changing register. Before this, a steer's
 * pending row was the prompt bubble (surface ground, 14px, 77.4px tall) settling
 * into the steer row (no ground, 13px, 49.0px), which the design round measured
 * and refused (D2). The two deliberate departures from a settled row are the
 * same in both variants and both are the pending signal itself: dimmer ink and
 * the caption. The edge is the settled row's own, so reconciliation is the
 * caption leaving, not a box changing.
 *
 * It carries NO spinner and no shimmer. The turn bar (`PendingTurnBar`, then
 * the grouped bar) is a live main-session turn's ONE in-progress animation, and
 * a second one per row is exactly the competing-patterns defect that rule exists
 * for — so the pending state is said in words and ink, not in motion. */
function PendingEchoRow({ echo, streaming }: { echo: PendingEcho; streaming: boolean }) {
	const count = echo.imageCount;
	const previews = echo.attachments ?? [];
	/* Attachments render as the same thumbnails the settled row paints
	   (`AttachmentImage` over the echo's own local source), so the photo the
	   user just attached is IN the row from the first frame instead of a
	   caption that becomes a picture only when the server row lands. The count
	   line stays as the fallback for an echo with nothing previewable to
	   paint — no bytes on the envelope, or a kind this row cannot render — so
	   an attachment is never silently dropped from the row. */
	const attachments = previews.length > 0 ? (
		<div className="flex flex-wrap gap-1.5">
			{previews.map((attachment, index) => (
				<AttachmentImage key={index} src={attachment.src} />
			))}
		</div>
	) : count > 0 ? (
		<span className="text-meta text-ink-dim">
			{count === 1 ? "1 image attached" : `${count} images attached`}
		</span>
	) : null;
	const caption = pendingEchoCaption(echo, streaming);
	return (
		/* `data-pending-echo` is the row's identity for anything that needs to ask
		   "is this command's row still pending" from outside React — the same use
		   `data-completion-anchor` has below, and the only stable hook here that is
		   not a presentation class. */
		<div className="flex min-w-0 justify-end" data-pending-echo={echo.commandId}>
			{echo.op === "steer" ? (
				/* The steer row's own box: `transcript.tsx`'s `case "steer"`. */
				<div className="max-w-[85%] rounded-md border border-control px-3 py-1 text-body-sm text-ink-muted">
					{/* Attachments ride as the same local previews the prompt bubble uses. */}
					{attachments}
					{echo.text ? (
						<div className="break-words whitespace-pre-wrap">{echo.text}</div>
					) : null}
					<span className="text-meta text-ink-dim">{caption}</span>
				</div>
			) : (
				/* The user bubble's own box: `transcript.tsx`'s `case "user"`, edge
				   included (the same `border-control`, so settling never moves the
				   box), with `text-ink-muted` in place of the settled row's full ink. Its `gap-1.5` is the settled bubble's gap, matched
				   rather than harmonised to the 4px ramp, so the two agree (design D5). */
				<div className="flex max-w-[85%] flex-col gap-1.5 rounded-md border border-control bg-surface px-3 py-1.5 text-body">
					{attachments}
					{echo.text ? (
						<div className="leading-normal break-words whitespace-pre-wrap text-ink-muted">
							{echo.text}
						</div>
					) : null}
					<span className="text-meta text-ink-dim">{caption}</span>
				</div>
			)}
		</div>
	);
}

/** The bar of ONE quiet group and, when opened, the receipts it holds
 * (quiet-turn design §5, slice S4).
 *
 * A group is a client-derived fold of >= 2 delivery receipts — peer messages
 * and wake receipts on this wire (`lib/quiet-groups`, where the definition
 * lives). The bar states the family's word and the count; the press reveals
 * the receipts with their tool rows, exactly as they paint at top level, and
 * the expansion survives the open tail's appends because the group's key
 * (`qg:<first row id>`) never moves. `partial` is a group the window's top
 * edge cuts: its count is a minimum, so the line states `N+` and the "at
 * least" claim rides the title — the desktop's own reading of the same fact.
 *
 * The bar deliberately carries NO `data-completion-anchor`: it is not a
 * text-bearing row, so it stays out of the scroll-follow ledger. A reader
 * whose nearest row folded into a collapsed bar falls to the nearest
 * surviving row — the fallback the follow effect documents for every
 * vanished row.
 */
function QuietGroupRow({
	group,
	partial,
	children,
}: {
	group: QuietGroup;
	partial: boolean;
	children: ReactNode;
}) {
	const [open, setOpen] = useState(false);
	const bodyId = useId();
	const countTitle = partial
		? `At least ${group.count} messages — earlier rows are not loaded`
		: undefined;
	const clauses = quietGroupClauseFacts(group, { partial }).filter(
		(fact) => !fact.startsWith("count:"),
	);
	const label = quietGroupLabel(group.family);
	const countText = partial ? `${group.count}+` : `${group.count}`;
	const summaryText = [label, countText, ...clauses.map(clauseText)].join(" · ");
	const buttonTitle = countTitle ? `${summaryText} — ${countTitle}` : summaryText;
	return (
		<div data-quiet-group={group.key}>
			<button
				type="button"
				aria-expanded={open}
				aria-controls={bodyId}
				title={buttonTitle}
				onClick={() => setOpen((was) => !was)}
				className="group lo-tool-group-trigger flex min-h-11 w-full items-center gap-1.5 rounded-md px-2 py-2 text-start text-body-sm font-normal text-ink-dim transition-colors select-none hover:bg-surface hover:text-ink active:bg-surface focus-visible:text-ink"
			>
				{/* Block-level `truncate` (never `flex`) restores real CSS
				    `text-overflow: ellipsis` on narrow viewports; `<bdi dir="auto">`
				    keeps the English summary clause order natural under RTL locales. */}
				<span className="block min-w-0 truncate">
					<bdi dir="auto">
						<span>{label}</span>
						<span aria-hidden> · </span>
						<span title={countTitle} aria-label={countTitle}>
							{countText}
						</span>
						{/* The clause set (presence AND order) comes from the SHARED
						    derivation, never from inline conditions here: the desktop and
						    the phone disagreed for exactly as long as each decided its own
						    gate, so the one place that decides is `quietGroupClauseFacts`
						    - the same function the parity fixture pins. `count:` is the
						    line's leading number and is not rendered as a clause, so it is
						    filtered out rather than duplicated. */}
						{clauses.map((fact) => (
							<span key={fact}>
								{" "}
								<span>· {clauseText(fact)}</span>
							</span>
						))}
					</bdi>
				</span>
				<InlineChevron
					open={open}
					className="text-ink-dim group-hover:text-ink-muted group-focus-visible:text-ink-muted"
				/>
			</button>
			{open ? (
				<div
					id={bodyId}
					data-tool-group-rail=""
					className="mt-1 ms-1 flex flex-col gap-1 border-s border-hairline ps-3 py-1"
				>
					{children}
				</div>
			) : null}
		</div>
	);
}

/** A clause FACT rendered as this surface's words.
 *
 * The facts (the shared derivation) carry the identifier and its count; the
 * wording lives with the surface that says it, exactly as the family word does
 * (`quietGroupLabel`). The plural is handled HERE because the actions clause is
 * reachable at 1: the TUI says `1 action` / `2 actions`, and a bar that printed
 * `1 actions` would be the kind of copy defect the design round exists to
 * catch. The catalogue has no `tui.transcript.group_actions` string on this
 * wire, so the words are the module's own, matching `quietGroupLabel`'s
 * precedent rather than inventing a lookup path this surface does not have.
 */
function clauseText(fact: string): string {
	const [name, rawCount] = fact.split(":");
	const count = Number(rawCount);
	switch (name) {
		case "actions":
			return `${count} action${count === 1 ? "" : "s"}`;
		case "reply_requested":
			return `${count} reply requested`;
		case "steered":
			return `${count} steered`;
		default:
			return fact;
	}
}

/* THE SHAPE OF A CONVERSATION THAT HAS NOT ARRIVED. Bars, not text: the pane
   it stands in for has no content to sketch, so the bars only say "rows are
   coming here". `bg-elevated` because `bg-sunken` sits near 1.3:1 on the
   canvas and vanishes in a still (design D2); the pulse is `.lo-pulse`, whose
   keyframes end at full opacity, so reduced motion (capped globally in
   index.css) rests on a visible bar rather than a stranded frame. Decorative
   (`aria-hidden`): the sentence or the working line beside it is the
   announcement. Sized by its content, so the owner's box keeps its geometry. */
export function TranscriptSkeleton() {
	const bar = "lo-pulse h-3 rounded-full bg-elevated";
	return (
		<div aria-hidden data-transcript-skeleton="" className="flex flex-col gap-5">
			{[0, 1, 2].map((turn) => (
				<div key={turn} className="flex flex-col gap-3">
					<div className="flex justify-end">
						<span className="lo-pulse h-9 w-2/3 rounded-md bg-elevated" />
					</div>
					<div className="flex flex-col gap-2">
						<span className={cn(bar, "w-full")} />
						<span className={cn(bar, "w-5/6")} />
						<span className={cn(bar, "w-2/5")} />
					</div>
				</div>
			))}
		</div>
	);
}

/* THE ONE ROW AT THE TOP THAT SAYS WHAT IS HAPPENING TO THE HISTORY. It
   replaces a 2px loading bar and a 1px hairline: the bar was `flex h-0.5` with
   the default `flex-shrink` inside a scroll column and measured 0px (not one
   accent pixel in three frames), and the hairline said nothing at all. A long
   session's projection is the opening message plus the newest rows, so the
   reader needs to be told that more exists, that it is coming, that it failed,
   or that the top really is the start. Modelled on the desktop's
   `OlderHistorySlot`; count-free because the wire carries no count of what is
   missing and a guessed one would be a lie.

   ONE HEIGHT FOR EVERY STATE (44px, also the tap target of the two operable
   states) and `shrink-0`. The slot sits above the oldest row, so each pixel it
   changes by moves the whole conversation under the reader's thumb — and the
   anchor hold's compensating write fires `scroll`, which near the top used to
   fetch again (the 13-page cascade measured on the S6 deep cell). `justify-center`
   alignment, so nothing in it is left or right. */
type SlotState = "idle" | "loading" | "failed" | "start";
function HistorySlot({ state, onActivate }: { state: SlotState; onActivate: () => void }) {
	const box = "flex h-11 shrink-0 items-center justify-center gap-2 text-meta text-ink-dim";
	if (state === "idle") {
		return (
			<div data-history-slot="idle" className={box}>
				<button type="button" className="h-11 w-full truncate px-3 text-ink-muted" onClick={onActivate}>
					{messageRuntime.t("relay.transcript.older.load")}
				</button>
			</div>
		);
	}
	if (state === "failed") {
		return (
			<div data-history-slot="failed" className={box} role="status">
				<span className="min-w-0 truncate">{messageRuntime.t("relay.transcript.older.failed")}</span>
				<button type="button" className="h-11 shrink-0 px-1.5 text-ink-muted" onClick={onActivate}>
					{messageRuntime.t("relay.account_policy.retry")}
				</button>
			</div>
		);
	}
	if (state === "loading") {
		/* `.lo-spinner` is the ring itself; the `Spinner` component carries its own
		   "working" label, which would announce a second, wrong thing here. */
		return (
			<div data-history-slot="loading" className={box} role="status">
				<span aria-hidden className="lo-spinner inline-block size-3 shrink-0 rounded-full" />
				<span className="min-w-0 truncate">{messageRuntime.t("relay.transcript.older.loading")}</span>
			</div>
		);
	}
	return (
		<div data-history-slot="start" className={box} role="status">
			<span className="min-w-0 truncate">{messageRuntime.t("relay.transcript.older.start")}</span>
		</div>
	);
}

/* THE LINE WHERE ROWS ARE MISSING: directly under the pinned opening message,
   which sits against a disjoint tail. Without it the opener reads as the thing
   the tail's first row answers (and, being the first message, as the true
   start). Two kinds of rows can be missing here and they are the same place —
   rows not fetched yet, and rows fetched but outside the mounted window (the
   window drops the OLDEST). Decorative: the slot above says what is happening. */
function SeamLine() {
	return (
		<div aria-hidden data-history-seam="" className="flex h-4 shrink-0 items-center">
			<span className="w-full border-t border-dashed border-hairline" />
		</div>
	);
}

export function Transcript({
	pid,
	entries,
	todos,
	jobId,
	scrollKey = `${pid}:${jobId ?? "root"}`,
	pending = [],
	streaming = false,
	activeTurn,
	activeBlocked = false,
	activeFallbackElapsedS = null,
	liveThinkingBar = false,
	revealEpoch,
	journalArrivals,
	topInset = 0,
	inlineUi,
	supplements,
	projectionPid = 0,
	peerCycles = false,
	headPinned,
	hasOlder,
	renderTailContent,
	renderAfterScroller,
	emptyContent,
	onSwitchModel,
}: {
	pid: string;
	entries: TranscriptEntry[];
	todos?: TodoPhase[];
	inlineUi?: InlineUiMessages;
	jobId?: string;
	scrollKey?: string;
	/** Turn supplements ("Highlights", memo §3.1 row 18): the projection's
	 *  sibling `{anchor: beat}` map. The block renders under the answer row
	 *  whose `id` is the beat's anchor — outside the completion anchor div (the
	 *  block is the answer's supplement, not part of the message the completion
	 *  receipt samples), inside the same row boundary so one malformed beat
	 *  cannot blank the screen. Absent map = no blocks, which is what every
	 *  session without beats and every older daemon mean. */
	supplements?: Record<string, SupplementBeat>;
	/** The projection's own process identity, for the reader rule's `job_live`
	 *  (`lib/supplement.ts`, `beatLive`): 0 is a disk rebuild. */
	projectionPid?: number;
	/** Explicit owner-channel negotiation; never inferred from an entry. */
	peerCycles?: boolean;
	/** The projection's `transcript_head_pinned`: the head row is the opening
	 *  user message pinned ahead of a disjoint tail, so the first history cursor
	 *  must start below it. Absent on an older daemon — the length/kind fallback
	 *  then applies. */
	headPinned?: boolean;
	/** The projection's `transcript_has_older`: rows older than the frame exist
	 *  even though no opener is pinned (a compacted render opens at the marker,
	 *  so a short kept window seeds a few rows with a whole past behind it).
	 *  Makes the projection capped — slot and mount fetch — without pinning
	 *  `entries[0]`. Absent on an older daemon: the pin/length test alone. */
	hasOlder?: boolean;
	/** Commands this device sent that the session has not written a row for yet.
	 *  Rendered as the LAST rows of the conversation, which is where the real rows
	 *  will land, and boxed like the row each op settles into (`PendingEchoRow`)
	 *  — so reconciliation keeps the row where it is and drops its caption, rather
	 *  than moving it or changing its register (design round 1, D2). */
	pending?: PendingEcho[];
	/** Whether a turn is live, which the pending rows' caption's tense needs —
	 *  a steer queued when its turn has already ended is waiting for the NEXT
	 *  message rather than for the step running now. Defaults to false, which is
	 *  what the subagent transcript (no pending rows) means by it. */
	streaming?: boolean;
	/** Whether the enclosing turn is still open (defaults to `streaming`); a gate or outage only pauses activity. */
	activeTurn?: boolean;
	/** Whether active shimmer/timer is suppressed (e.g. waiting on a pending approval/ask or disconnected). */
	activeBlocked?: boolean;
	/** Optional live activity age (seconds) from the projection for rejoin timer seeding. */
	activeFallbackElapsedS?: number | null;
	/** Paint the turn bar's `Thinking` state while a live turn has no row that can
	 *  carry it yet (between submit and the first tool/text row). The MAIN session
	 *  opts in because nothing else says the agent is working there; a subagent's
	 *  read-only conversation keeps its own `WorkingLine` and leaves this off, so
	 *  the two never stack. */
	liveThinkingBar?: boolean;
	/** Present only for accepted live transport frames, never a history page. */
	revealEpoch?: object;
	/** Finalized arrivals proven by the selected child's newest journal poll. */
	journalArrivals?: ReadonlySet<string>;
	/** The height of anything OVERLAYING this scroller's top edge (the session
	 *  view's state ladder), reserved INSIDE the scroller so the first row can
	 *  never sit under a strip (round 2, U23 = D7). The strip is an overlay so
	 *  the column never jumps (round 1, U19/D4); the price was that the top of
	 *  the history was painted over, and on a transcript that does not scroll
	 *  there was no gesture that could reveal it — measured: 28 of the first
	 *  row's 35px hidden at 390, 38 of 56px at 320, in the exact shape that
	 *  says "its history is kept". The owner measures the strip and hands its
	 *  height here; zero (the default) means nothing overlays this scroller and
	 *  the spacer is not rendered at all. */
	topInset?: number;
	/** Lifecycle outcomes belong in the conversation's one discoverable scroll surface. */
	renderTailContent?: (hasActiveToolGroup: boolean) => ReactNode;
	/** Controls such as the main session's Stop stay reachable outside the scroller. */
	renderAfterScroller?: (hasActiveToolGroup: boolean) => ReactNode;
	emptyContent?: ReactNode;
	/** Opens the model picker sheet from a provider-failure error notice. Omitted on
	 *  subagent, ended, or disconnected views so the CTA stays hidden there. */
	onSwitchModel?: () => void;
}) {
	const [windowSize, setWindowSize] = useState(PAGE);
	/* The daemon's capability answer decides whether history pages may ask for
	   `?details=lazy` (``capabilities.lazy_tool_details``). An older daemon
	   advertises nothing and receives the request it always did. */
	const capabilities = useCapabilities();
	const lazyHistoryDetails = capabilities?.lazy_tool_details?.available === true;
	/* Older entries the daemon served, PREPENDED above the live window. The
	   live projection is a tail the fold caps, so a long session's history
	   never arrives over SSE — it is paged in from the transcript on disk as
	   the user scrolls up. */
	const [older, setOlder] = useState<TranscriptEntry[]>([]);
	const checklist = useMemo(() => jobId ? null : createChecklist(change => sessionChecklist(pid, change), undefined, `lop:checklist-live:${pid}`), [pid, jobId]);
	// A held overlay belongs to the actual row snapshot, not just its id.
	// A current live row lacking an overlay must not inherit one from a page,
	// while a settled row scrolling out of the live tail may keep its last view.
	const heldInlineUi = useRef(new WeakMap<TranscriptEntry, readonly AssistantPart[]>());
	const currentRows = useMemo(() => new Set(entries), [entries]);
	const overlayFor = useMemo(() => (entry: TranscriptEntry) => currentRows.has(entry)
		? inlineUi?.get(entry.id) : heldInlineUi.current.get(entry), [currentRows, inlineUi]);
	/* Retention is a merge input, not a second UI state update. The current
	   frame already owns the render; writing the same rows into state after
	   paint ran the folds and scroll geometry a second time on every delta. */
	const retained = useRef<{ scrollKey: string; rows: TranscriptEntry[] } | null>(null);
	const heldLive = useMemo(() => {
		const prior = retained.current?.scrollKey === scrollKey ? retained.current.rows : [];
		const certifiedPeerIds = certifiedPeerCycleMemberIds([...prior, ...entries]);
		const liveKeys = new Set(entries.map((entry) => rowKey(entry)));
		const next = new Map<string, TranscriptEntry>();
		// Never resurrect transient live-only rows (`attention="user_action"`
		// notices or ephemeral nested `eval` sub-calls) once the daemon retires
		// them from `entries`; while still present in `entries`, preserve their
		// `prior` Map slot so they stay in chronological order ahead of
		// subsequent rows (e.g. a mid-run steer or parallel tool call).
		for (const entry of prior) {
			const key = rowKey(entry);
			if (isTransientLiveEntry(entry, certifiedPeerIds) && !liveKeys.has(key)) continue;
			next.set(key, entry);
		}
		for (const entry of entries) next.set(rowKey(entry), entry);
		return [...next.values()].slice(-2000);
	}, [entries, scrollKey]);
	useLayoutEffect(() => { retained.current = { scrollKey, rows: heldLive }; }, [heldLive, scrollKey]);
	const [hasMore, setHasMore] = useState(true);
	const [loadingOlder, setLoadingOlder] = useState(false);
	const [olderError, setOlderError] = useState(false);
	const [openRunsMap, setOpenRunsMap] = useState<ReadonlyMap<string, readonly string[]>>(
		() => new Map(),
	);
	const heldRowsRef = useRef<import("../lib/condense-rows").Row[]>([]);
	/* The pre-first-row bar's clock and its one-shot hand-off latch, per turn
	   opener (see `stepPendingClock`). */
	const thinkingClockRef = useRef<PendingTurnClock | null>(null);
	const watchedRunRef = useRef<string | null>(null);
	const [watchedRunId, setWatchedRunId] = useState<string | null>(null);
	const latchSeenRef = useRef<{ seen: boolean; tailId: string | null }>({ seen: false, tailId: null });
	const headCompletionRef = useRef(0);
	const userPagedRef = useRef(false);
	const pressedHeaderRef = useRef<{ id: string; top: number; sel?: string } | null>(null);
	const scrollRef = useRef<HTMLDivElement>(null);
	const paintedFrame = useRef<{ entries: TranscriptEntry[]; epoch?: object; scrollKey: string; streaming: boolean } | null>(null);
	const motion = useMemo(() => {
		const prev = paintedFrame.current;
		const liveTextIds = new Set<string>();
		const arrivals: string[] = [];
		const rewritten: string[] = [];
		const settleRow: string[] = [];
		const finished = new Set<string>();
		const continuous = !!revealEpoch && prev?.epoch === revealEpoch && prev.scrollKey === scrollKey;
		const ending = continuous && prev?.streaming === true && !streaming;
		if (continuous && prev && (streaming || ending)) {
			const old = new Map(prev.entries.map((row) => [rowKey(row), row]));
			const tail = prev.entries.at(-1);
			const seam = tail ? entries.findIndex((row) => rowKey(row) === rowKey(tail)) : -1;
			entries.forEach((row, index) => {
				const key = rowKey(row);
				const before = old.get(key);
				if (row.kind === "assistant" && before) {
					const append = row.text.startsWith(before.text);
					if (ending) {
						if (row.final && append) finished.add(row.id);
					} else if (!append) rewritten.push(row.id);
					else if (!before.final) {
						if (!row.final) liveTextIds.add(key);
						if (row.final || row.text.length > before.text.length) settleRow.push(row.id);
					}
				}
				/* Unknown overlap is a replacement, not evidence of append. Ask,
				   error and command controls never enter an arrival animation. */
				if (streaming && !before && (!tail || (seam >= 0 && index > seam)) &&
					(row.kind === "tool" || (row.kind === "assistant" && !row.final && row.text))) arrivals.push(row.id);
			});
		}
		return { liveTextIds, arrivals, rewritten, settleRow, finished, continuous, ending };
	}, [entries, revealEpoch, scrollKey, streaming]);
	useLayoutEffect(() => {
		const root = scrollRef.current;
		paintedFrame.current = { entries, epoch: revealEpoch, scrollKey, streaming };
		if (!motion.continuous) settleReveals(root);
		else if (motion.ending) settleReveals(root, { keep: (target) => {
			// Only suffixes in a confirmed append-compatible final may finish
			// naturally. Row arrivals and interrupted/unknown rows still cancel.
			const row = target.closest<HTMLElement>("[data-completion-anchor]");
			const id = row?.dataset.completionAnchor;
			return id !== undefined && row !== target && motion.finished.has(id);
		} });
		if (!root) return;
		const anchor = (id: string) => root.querySelector<HTMLElement>(`[data-completion-anchor="${CSS.escape(id)}"]`);
		for (const id of motion.rewritten) settleReveals(anchor(id));
		// Don't multiply a suffix by the initial row fade or carry that row
		// effect past final. Already-started suffixes keep their own timing.
		for (const id of motion.settleRow) settleReveals(anchor(id), { subtree: false });
		for (const id of motion.arrivals) revealRow(anchor(id));
	}, [entries, motion, revealEpoch, scrollKey, streaming]);
	useLayoutEffect(() => {
		if (!streaming || !journalArrivals) return;
		for (const id of journalArrivals) {
			revealRow(scrollRef.current?.querySelector<HTMLElement>(`[data-completion-anchor="${CSS.escape(id)}"]`) ?? null);
		}
	}, [journalArrivals, streaming]);
	useLayoutEffect(() => listenForRevealInterrupts(() => scrollRef.current), []);

	const scrollCue = useScrollCues();
	const pinnedRef = useRef(true);
	/* Auto-load trigger guard: one in-flight page at a time. */
	const loadingRef = useRef(false);
	/* The pinned case's one mount-time fetch (see its effect). Per scroll key. */
	const mountFetchedRef = useRef(false);
	/* Each hash route owns its history and scroll position. Browser Back/Forward
	   remounts a route, so preserving it outside React state is what returns the
	   reader to the row they left instead of the latest token. */
	useEffect(() => {
		setOlder([]);
		setOpenRunsMap(new Map());
		watchedRunRef.current = null;
		setWatchedRunId(null);
		latchSeenRef.current = { seen: false, tailId: null };
		headCompletionRef.current = 0;
		userPagedRef.current = false;
		mountFetchedRef.current = false;
		heldRowsRef.current = [];
		setOlderError(false);
		setHasMore(true);
		setWindowSize(PAGE);
		/* Read synchronously BEFORE rAF: the mount bottom-pin effect and its
		   `onScroll` write the bottom offset with a fresh timestamp before the
		   frame callback runs, which would overwrite the saved position here. */
		const saved = readSavedScrollOffset(sessionStorage, scrollKey);
		requestAnimationFrame(() => {
			const el = scrollRef.current;
			if (el && saved !== null) el.scrollTop = saved;
		});
	}, [scrollKey]);

	/* Fire only on content growth, never on a same-content re-render. SSE
	   sends a fresh `entries` array identity on every repaint. Depending on
	   it let a tapped expansion snap the reader to the bottom and throw the
	   expanded row off-screen (read as "the screen went blank"). */
	const tail = entries[entries.length - 1];
	/* A tool can become the tail while the fold is still appending to the
	   assistant above it. Read just the latest assistant's length from this
	   snapshot, not held history. Keep it through finalization: an equal-text
	   final above the tool must not trigger another follow. */
	let assistantLength = 0;
	if (tail?.kind !== "assistant") {
		for (let i = entries.length - 2; i >= 0; i -= 1) {
			const entry = entries[i];
			if (entry.kind !== "assistant") continue;
			assistantLength = entry.text?.length ?? 0;
			break;
		}
	}
	/* The pending row is part of the tail for the SAME reason a new entry is: a
	   row that appeared below the fold with no scroll is a send the user watches
	   happen off-screen. Keyed by id, so resolution (which swaps the pending row
	   for the real one, one entry longer) is a change here too. */
	const pendingKey = pending.map((echo) => echo.commandId).join(",");
	const growthSignal = `${entries.length}:${tail?.id ?? ""}:${tail?.text?.length ?? 0}:${tail?.final ?? ""}:${assistantLength}:${pendingKey}`;
	/* THE WAY BACK TO THE TAIL, and the two states it is decided from. `seen` is
	   the content key at the reader's last pinned frame: the chip is offered when
	   `growthSignal` moves away from it while they are NOT pinned (`jumpOffered`,
	   `lib/scroll-follow`). `pendingIds` compares this device's own in-flight
	   sends by identity, so a message THE READER SENT can snap them back to the
	   tail without treating a streamed reply the same way. */
	const [jumpChip, setJumpChip] = useState(false);
	const pinnedGrowthRef = useRef(growthSignal);
	const pendingIdsRef = useRef(new Set(pending.map((echo) => echo.commandId)));
	/* A different conversation keeps nothing from the last one: its saved
	   `scrollTop` is restored below, which makes its tail position a fresh fact. */
	useEffect(() => {
		pinnedRef.current = true;
		pinnedGrowthRef.current = growthSignal;
		setJumpChip(false);
		// eslint-disable-next-line react-hooks/exhaustive-deps
	}, [scrollKey]);

	/* THE PIN COMES FROM THE WIRE WHEN THE DAEMON SAYS SO. `headPinned` is the
	   projection's own `transcript_head_pinned`; absent on an older daemon, where
	   the length-and-kind test is the only signal available. Any user-headed
	   projection is treated as pinned in that fallback: the opener is held either
	   way, so the cost of a false positive is one row of overlap in the next
	   page, which the merge's rowKey de-dup discards. */
	const pinnedHead = projectionHeadPinned(entries, headPinned);
	/* CAPPED IS WIDER THAN PINNED (PR #4521 QA Q3). A compacted render opens at
	   the marker and pins no opener, so a short kept window arrived as ~14 rows
	   with neither signal: no slot, no mount fetch, and nothing to scroll for
	   `onScroll`'s near-top fetch — every turn before the compaction was
	   unreachable. `hasOlder` turns on the paging half of "capped" only; the
	   opener detach and the cursor skip stay on the pin, because a kept-window
	   prompt at `entries[0]` is NOT the conversation's opener (QA Q1). */
	const cappedProjection = pinnedHead || hasOlder === true;
	/* A CONTIGUOUS SEED HAS NO HOLE TO FILL. `?tail=<N>` (`tail_slice_frame`) and a
	   compaction's kept window both arrive as the newest rows of ONE continuous
	   transcript: `transcript_has_older` says older rows exist, the head is NOT
	   pinned, and the oldest row on screen is the chronological neighbour of the
	   page behind it. The reader is already looking at the real end of the
	   conversation and the rows behind it are one upward scroll (`onScroll`'s
	   near-top fetch) or one top-slot tap away. Only a PINNED head — the opener
	   held above a disjoint tail — has a middle the seed cannot show, and that is
	   the whole case the gestureless mount fetch exists for. Preloading history
	   behind a contiguous seed cost every relay-web switch a second round trip (a
	   7 KB seed plus a 5–55 KB full-detail `/history` page) and, whenever the seed
	   began mid-turn, up to three more pages from the head-completion auto-fill. */
	const contiguousSeed = hasOlder === true && !pinnedHead;
	const pinnedOpener = pinnedHead && entries.length > 1 && entries[0]?.kind === "user" ? entries[0] : null;
	const openerJoined = pinnedOpener !== null && older.some((entry) => rowKey(entry) === rowKey(pinnedOpener));
	/* DETACHED FROM THE FIRST PAINT, not only once a page lands. Left in the merged
	   list the opener and the disjoint tail are ADJACENT rows, so the fold would
	   read the opener plus the tail's first rows as one turn and there would be no
	   place between them to say rows are missing. Out of it, the seam can sit
	   exactly where the hole is. */
	const detachedOpener = pinnedOpener && !openerJoined ? pinnedOpener : null;
	const merged = useMemo(() => {
		/* One ordered list upserted by live/replay-stable row identity. Keep
		   rows that slide out of the wire frame and all explicit history pages;
		   trimming either creates a hole or pins the cursor to the same page.
		   Guard against older pre-#5154 daemons that never retired ephemeral
		   nested `eval` sub-calls: drop any ephemeral nested row (including
		   stuck `running`/`composing`/`queued` or multi-level nested rows) once
		   any ancestor outer `eval` call has settled, while preserving
		   certified `peer_cycle` children. */
		const certifiedPeerIds = certifiedPeerCycleMemberIds([
			...older,
			...heldLive,
			...entries,
		]);
		const settledToolIds = new Set<string>();
		for (const list of [older, heldLive, entries]) {
			for (const entry of list) {
				if (
					entry.kind === "tool" &&
					entry.tool_call_id &&
					entry.tool_state !== "running" &&
					entry.tool_state !== "composing" &&
					entry.tool_state !== "queued"
				) {
					settledToolIds.add(entry.tool_call_id);
				}
			}
		}
		const isSettledEphemeralNested = (entry: TranscriptEntry): boolean => {
			if (!isEphemeralNestedEvalTool(entry, certifiedPeerIds)) return false;
			let outer = outerEvalCallId(entry.tool_call_id);
			while (outer !== null) {
				if (settledToolIds.has(outer)) return true;
				outer = outerEvalCallId(outer);
			}
			return false;
		};
		const heldMap = new Map<string, TranscriptEntry>();
		for (const entry of older) heldMap.set(rowKey(entry), entry);
		for (const entry of heldLive) {
			if (!isSettledEphemeralNested(entry)) heldMap.set(rowKey(entry), entry);
		}
		for (const entry of pinnedOpener ? entries.slice(1) : entries) {
			if (!isSettledEphemeralNested(entry)) heldMap.set(rowKey(entry), entry);
		}
		if (detachedOpener) heldMap.delete(rowKey(detachedOpener));
		return [...heldMap.values()];
	}, [older, heldLive, pinnedOpener, entries, detachedOpener]);
	// Use the very same live-over-history authority as the visible rows. The
	// reply picker also reaches cards outside the mounted transcript window.
	const publish = usePublishReplies();
	useLayoutEffect(() => {
		if (!publish) return;
		const cards = new Map<string, ReplyCard>();
		for (const entry of merged) {
			if (entry.kind !== "assistant") continue;
			const overlay = overlayFor(entry);
			if (!overlay) continue;
			let slot = 0;
			for (const part of overlay) {
				if (part.kind !== "ui") continue;
				if (part.value.type === "actions" || part.value.type === "preferences") {
					cards.set(replyKey(entry.id, slot, part.value), part.value);
				}
				slot++;
			}
		}
		publish(cards);
	}, [merged, overlayFor, publish]);
	useLayoutEffect(() => () => publish?.(new Map()), [publish]);
	/* Long projections pin the opening user row ahead of a disjoint tail. It is
	   already retained, but it is not the tail's chronological history cursor;
	   anchor at the next row so the API can return the missing middle. The
	   merge's id de-dup keeps the opener exactly once when that page reaches it.

	   ONCE A PAGE HAS BEEN FETCHED THE CURSOR IS THE OLDEST ROW HELD, not the
	   oldest row RENDERED. `visible[0]` is the oldest row inside the mounted
	   window, and that window only grows when the reader taps `show N more
	   loaded` — so while fetches outpace taps the cursor did not move and every
	   request returned the SAME page. Measured on the S6 fixture after deep
	   history became reachable: 40 taps produced 139 requests and 4,680 mounted
	   rows holding 240 distinct ones, twenty copies of one page, which the
	   reader then scrolls through as a conversation that repeats itself.
	   `older[0]` is the oldest row this view actually holds, so the next page is
	   the one immediately before it and paging is linear in the reader's taps. */
	/* THE FIRST CURSOR MUST NAME A JOURNAL ROW, and not every rendered row does.
	   The live fold mints ids the journal never holds — ``rz-`` reasoning, ``tc-``
	   tool rows, ``nt-``/``rt-``/``err-``/``rej-`` notices, ``cx-`` compaction —
	   and a served page names a tool row ``<message>:call_<call>``. The daemon
	   answers a cursor it cannot locate as END OF HISTORY
	   (``durable.py:_cursor_candidates`` / ``journal_rows_older_than``), so a
	   cursor taken from one of these rows stops back-filling for good: the reader
	   sees the pinned opening message, a gap, and the newest rows.

	   AND THE PINNED HEAD IS NOT THE CURSOR. The daemon pins the opening user
	   message ahead of a disjoint tail; paging from it asks for history older
	   than the conversation's first message. The projection states the pin
	   (``transcript_head_pinned``), which is the only reliable signal: the frame
	   cap can publish a pinned tail of 16 rows, so length cannot stand in for it.
	   Skipping the head costs at most one already-held row on a projection that
	   merely STARTS with a user turn, which the merge's rowKey de-dup discards.
	   A DETACHED opener is not in `merged` at all, so nothing is skipped then. */
	const cursorStart = pinnedHead && !detachedOpener ? 1 : 0;
	const oldestId =
		older.length > 0
			? older[0].id
			: firstHistoryCursor(merged, cursorStart === 1);

	/* The working lines read this same memoized plan below rather than
	   replanning the wire slice. Only this scroller knows about held/replayed
	   rows, the detached opener, and whether an older page remains. */
	const { groups, quietRowIds } = useMemo(
		() => canonicalQuietGroupsOf(merged, pid, peerCycles),
		[merged, pid, peerCycles],
	);
	const openRunsKeys = useMemo(() => new Set(openRunsMap.keys()), [openRunsMap]);
	const live = streaming || pending.length > 0;
	const effectiveActiveTurn = activeTurn ?? streaming;
	const condensed = useMemo(() => composeCondensedEntries(merged, {
		live,
		activeTurn: effectiveActiveTurn,
		activeBlocked,
		openRuns: openRunsKeys,
		olderRowsExist: hasMore || detachedOpener !== null,
		watchedRunId,
		previousRows: heldRowsRef.current,
		quietRowIds,
		quietGroups: groups,
	}), [merged, live, effectiveActiveTurn, activeBlocked, openRunsKeys, hasMore, detachedOpener, watchedRunId, quietRowIds, groups]);
	/* Overlap transfer for user-expanded bars (mirrors Desktop's
	   `internalEpisodeKeys` transfer): when an appendable live tool group
	   (`qg:<firstId>`) settles into `seg:<nextId>` (or a head-cut bar grows on
	   prepend), transfer its open state onto the overlapping new segment key in
	   the same render so an open bar never snaps shut, then persist the
	   reconciled map after commit. Scoped per `scrollKey` via the reset effect. */
	const openReconciled = useMemo(() => {
		if (openRunsMap.size === 0) {
			return {
				keys: new Set<string>(),
				nextMap: null as Map<string, readonly string[]> | null,
			};
		}
		const allSegments = condensed.runs.flatMap((run) => run.segments);
		const byKey = new Map(allSegments.map((seg) => [seg.key, seg]));
		const keys = new Set<string>();
		const nextMap = new Map<string, readonly string[]>();
		let changed = false;
		for (const [openedKey, memberIds] of openRunsMap.entries()) {
			const direct = byKey.get(openedKey);
			if (direct) {
				keys.add(openedKey);
				nextMap.set(openedKey, direct.segmentIds);
				if (
					direct.segmentIds.length !== memberIds.length ||
					direct.segmentIds.some((id, idx) => id !== memberIds[idx])
				) {
					changed = true;
				}
				continue;
			}
			const memberSet = new Set(memberIds);
			const matched = allSegments.filter((seg) =>
				seg.segmentIds.some((id) => memberSet.has(id)),
			);
			if (matched.length > 0) {
				changed = true;
				for (const seg of matched) {
					keys.add(seg.key);
					nextMap.set(seg.key, seg.segmentIds);
				}
			} else {
				keys.add(openedKey);
				nextMap.set(openedKey, memberIds);
			}
		}
		return { keys, nextMap: changed ? nextMap : null };
	}, [openRunsMap, condensed.runs]);
	const openRuns = openReconciled.keys;
	useLayoutEffect(() => {
		if (openReconciled.nextMap !== null) {
			setOpenRunsMap(openReconciled.nextMap);
		}
	}, [openReconciled.nextMap]);
	heldRowsRef.current = condensed.rows;
	/* THE ONE LIVE INDICATOR BEFORE THE FIRST ROW. A live turn with an opener and
	   nothing after it that can carry liveness shows the turn bar's own first
	   state (`PendingTurnBar`); the moment a tool/text row exists the real bar (or
	   the text) takes over in the same slot, and exactly one of them is mounted -
	   never both. It yields to a live grouped bar (e.g. above a delivered steer
	   row), pulsing OR stilled: `hasLiveToolGroup` keeps that answer through an
	   outage or approval, when `hasActiveToolGroup` reads false. It does NOT yield
	   to an outage or approval when there is no grouped bar: this bar stays
	   mounted and stilled there, as the grouped bar would (same box, shimmer
	   stopped, clock hidden). Unmounting it dropped 52 px out of the column and
	   brought them back on reconnect, which moved the user's bubble. */
	const newestTurn = liveThinkingBar ? probeNewestTurn(condensed.entries) : null;
	const showThinkingBar = newestTurn !== null && !newestTurn.hasCarrier && streaming && !condensed.hasLiveToolGroup;
	/* The clock must survive the handoff, to the ONE bar that replaces the pending
	   bar and to no other: see `stepPendingClock` for the latch and when it is
	   spent. Idempotent writes only: a re-render or a strict double render cannot
	   move it. */
	const pendingStep = stepPendingClock(thinkingClockRef.current, {
		newest: newestTurn,
		showBar: showThinkingBar,
		streaming,
		blocked: activeBlocked,
		phaseAgeS: activeFallbackElapsedS !== null && Number.isFinite(activeFallbackElapsedS) ? activeFallbackElapsedS : 0,
		nowMs: Date.now(),
		entries: condensed.entries,
	});
	thinkingClockRef.current = pendingStep.clock;
	const pendingSeed = pendingStep.seed;
	const visibleItems = condensed.entries.slice(-windowSize);
	const hiddenCount = Math.max(0, condensed.entries.length - visibleItems.length);
	const turnMemberIds = new Set<string>();
	for (const item of condensed.entries) {
		if (item.kind === "turn") {
			for (const id of item.segment.segmentIds) turnMemberIds.add(id);
		}
	}
	const groupsByFirstId = new Map(
		groups
			.filter((group) => !group.rowIds.some((id) => turnMemberIds.has(id)))
			.map((group) => [group.rowIds[0], group]),
	);
	const headCut = hiddenCount > 0 || hasMore;
	const renderItems: Array<CondenseEntry | { kind: "quiet"; key: string; group: QuietGroup }> = [];
	const claimedQuiet = new Set<string>();
	for (const item of condensed.entries) {
		if (item.kind === "row") {
			const group = groupsByFirstId.get(rowKey(item.entry));
			if (group && !claimedQuiet.has(group.key)) {
				claimedQuiet.add(group.key);
				for (const id of group.rowIds) claimedQuiet.add(id);
				renderItems.push({ kind: "quiet", key: group.key, group });
				continue;
			}
			if (claimedQuiet.has(rowKey(item.entry))) continue;
		}
		renderItems.push(item);
	}
	const pagedItems = renderItems.slice(-windowSize);
	const inline = useInlineTodos({
		entries: merged, todos, scope: scrollKey,
		complete: !cappedProjection || (!hasMore && !detachedOpener),
		live: effectiveActiveTurn && !pending.length, blocked: activeBlocked,
		onPress: button => {
			const el = scrollRef.current;
			if (!el) return;
			pressedHeaderRef.current = {
				id: button.id, sel: `#${CSS.escape(button.id)}`,
				top: button.getBoundingClientRect().top - el.getBoundingClientRect().top,
			};
			pinnedRef.current = false;
			// A step owns only its open state; the scroller must still get a
			// layout pass to hold that pressed row, just like a trace disclosure.
			setContentResized(n => n + 1);
		},
	});
	// Only a compact working bar follows the live plan. An open rail can
	// itself contain the newest visible update (including a peer message).
	const last = pagedItems.at(-1);
	const beforeBar = last?.kind === "turn" && !openRuns.has(last.segment.key) && !last.segment.focusHeld && (last.segment.active ||
		(last.segment.turnActive && last.segment.facts.activeTool !== null));
	/* THE SLOT AND THE SEAM. Rows the reader cannot see sit between the pinned
	   opener and the oldest MOUNTED row in two shapes: held but outside the window
	   (`windowHidden`) and not fetched yet (`hasMore`). Both are directly under the
	   opener, so one line marks them and the slot's tap acts in the order `onScroll`
	   already uses: reveal what is held, then fetch. The slot exists only where a
	   hole can exist — a capped projection, or a session whose older rows were
	   paged in — so a short session paints nothing new at its top. A FAILED page
	   is the one exception: without the row there would be no Try again, and
	   nothing left that re-requests (see `onScroll`). */
	const windowHidden = renderItems.length - pagedItems.length;
	const slotState: SlotState | null = !(cappedProjection || older.length > 0 || olderError)
		? null
		: loadingOlder
			? "loading"
			: olderError
				? "failed"
				: windowHidden > 0 || hasMore
					? "idle"
					: "start";
	const seamOpen = detachedOpener !== null && (windowHidden > 0 || hasMore);
	const onSlot = () => {
		/* A tap on the top slot is the reader driving paging, like a scroll to the
		   top: the head-completion auto-fill must not then run ahead of them. */
		userPagedRef.current = true;
		if (slotState === "idle" && windowHidden > 0) setWindowSize((n) => n + PAGE);
		else void loadOlder();
	};

	/* One row's box + anchor attrs, shared by the plain rows and a group's
	   receipts so the two can never disagree about the follow contract. A
	   boundary per row: one malformed entry must not unmount the whole app
	   (the "tap → blank screen" failure). The supplement seat rides HERE, at
	   the row renderer, so a grouped row and a plain row carry it by
	   construction — the fold (origin/main) and the quiet groups (S4) cannot
	   drift on where a beat paints. */
	const transcriptRow = (entry: TranscriptEntry, insideGroup = false) => (
		<RowBoundary key={entry.id}>
			<div data-completion-anchor={entry.id} data-completion-complete={entry.final && entry.text_complete === true}>
				<Entry entry={entry} pid={pid} insideGroup={insideGroup} overlay={overlayFor(entry)} liveText={motion.liveTextIds.has(rowKey(entry))} />
			</div>
			{(() => {
				/* The supplement block's seat: under the FINAL answer, outside
				   the completion-anchor div, inside the row boundary. The anchor
				   is the display entry id, so only the answer the beat names
				   renders it; the beat's own `beatLive` decides the stale rule. */
				const beat =
					entry.kind === "assistant" ? supplements?.[entry.id] : undefined;
				if (!beat) return null;
				return (
					<SupplementBlock
						beat={beat}
						sessionId={pid}
						jobLive={beatLive(beat, projectionPid)}
					/>
				);
			})()}
		</RowBoundary>
	);

	/* Follow the tail on new content, but only when already at the bottom. An
	   unpinned reader is offered the chip instead, and only once content has
	   actually moved since they left (`jumpOffered`). */
	useEffect(() => {
		const el = scrollRef.current;
		if (pinnedRef.current) {
			if (el) el.scrollTop = el.scrollHeight;
			pinnedGrowthRef.current = growthSignal;
			setJumpChip(false);
			return;
		}
		setJumpChip(jumpOffered({ pinned: false, growth: growthSignal, seen: pinnedGrowthRef.current }));
		// eslint-disable-next-line react-hooks/exhaustive-deps
	}, [growthSignal]);

	/* SENDING IS ASKING TO SEE WHAT YOU SENT. `pending` carries this device's
	   own echoes, so an id it is only now showing is a send from here — the one
	   content change allowed to move a reader who had scrolled up (design
	   request, shared across the three surfaces). It runs as a LAYOUT effect so
	   the snap happens in the same commit that painted the new row: as a passive
	   effect the follow effect above would run first, offer the chip and paint a
	   frame with the sent message below the fold. */
	useLayoutEffect(() => {
		const previous = pendingIdsRef.current;
		const next = new Set(pending.map((echo) => echo.commandId));
		pendingIdsRef.current = next;
		if (newCommandIds(previous, next).length === 0) return;
		pinnedRef.current = true;
		pinnedGrowthRef.current = growthSignal;
		setJumpChip(false);
		const el = scrollRef.current;
		if (el) el.scrollTop = el.scrollHeight;
		// eslint-disable-next-line react-hooks/exhaustive-deps
	}, [pendingKey]);

	/* Follow the tail when the SCROLLER ITSELF is resized, not just when content
	   arrives. The effect above triggers on new content, and a container that
	   shrinks under stationary content is not new content — so expanding a panel
	   beside the transcript silently cost the live tail: the scroller went from
	   612px to 274px and the newest messages slid 156px below the fold with no
	   scroll of the user's own, visible rows going [0..5] → [0..3] (U6).
	   Collapsing the panel restored it, which made "close the thing you opened"
	   the only way back to the conversation.

	   A ResizeObserver here rather than a callback from each panel: the panels
	   are one cause among several (the pending card claiming its space, the
	   working line appearing, the keyboard re-pinning the column), and a
	   per-caller notification fixes whichever cause someone remembered to wire.
	   Gated on `pinnedRef` exactly like the content path, so a user reading
	   history is never yanked to the bottom by a resize either. */
	const [contentResized, setContentResized] = useState(0);
	useEffect(() => {
		const el = scrollRef.current;
		if (!el || typeof ResizeObserver === "undefined") return;
		const ro = new ResizeObserver(() => {
			if (pinnedRef.current) el.scrollTop = el.scrollHeight;
		});
		ro.observe(el);
		/* A row that changes height after it painted (a mermaid fence replaced by its
		   drawing, `components/diagram-block.tsx`) says so with this event. It is
		   decided HERE, where the pin state lives: a pinned reader stays at the tail,
		   and a Markdown rendered in a page that is not the transcript has no
		   listener at all.

		   A reader in history is HELD, not merely left alone: with native anchoring
		   off, "leave scrollTop alone" lets their row slide down by the drawing's
		   growth (up to the inline cap plus tolerance, `lib/diagram-clip.ts`), and the next unrelated commit then
		   applied that stale delta and jumped them (PR #4149 R3 F1). The row's own
		   commit never re-runs the anchor-follow below, so this tick joins its deps
		   and the one existing measurement holds the row — no second mechanism. */
		const onContentResized = () => {
			if (pinnedRef.current) el.scrollTop = el.scrollHeight;
			else setContentResized((n) => n + 1);
		};
		el.addEventListener(CONTENT_RESIZED_EVENT, onContentResized);
		/* A message's own "Show more / Show less" is about to change that message's
		   height. Hold the PRESSED CONTROL, the way a condensed bar is held: read
		   its top now (the event's target is the control, still where the finger
		   is), unpin the tail so the resize signal that follows is not answered by
		   a jump to the bottom, and let the layout effect below move the scroller by
		   however far the control went. */
		const onMessagePressed = (event: Event) => {
			const control = event.target as HTMLElement | null;
			const id = (event as CustomEvent<{ id?: string }>).detail?.id;
			if (!control || !id) return;
			/* WHICH THING STAYS PUT depends on the direction. Opening ("Show more",
			   `aria-expanded` still false) grows the text DOWNWARD from its own top,
			   so holding the control (which sits at the foot) would push the new
			   lines UP under the header and hide the start of the message the
			   reader just asked to read (design review D1). Hold the message's own
			   top instead and the new lines fall below it. Closing ("Show less")
			   shrinks the text, so hold the control and it lands under the thumb. */
			const opening = control.getAttribute("aria-expanded") === "false";
			const sel = opening
				/* Any folding body that names itself: a user bubble
				   (`user-text.tsx`) or a Team Bridge card body
				   (`bridge-card-body.tsx`), which share this recipe. */
				? `[data-message-id="${CSS.escape(id)}"]`
				: `[data-message-toggle="${CSS.escape(id)}"]`;
			const anchor = opening ? el.querySelector(sel) : control;
			if (!anchor) return;
			pressedHeaderRef.current = {
				id,
				sel,
				top: anchor.getBoundingClientRect().top - el.getBoundingClientRect().top,
			};
			pinnedRef.current = false;
		};
		el.addEventListener(MESSAGE_PRESSED_EVENT, onMessagePressed);
		return () => {
			ro.disconnect();
			el.removeEventListener(CONTENT_RESIZED_EVENT, onContentResized);
			el.removeEventListener(MESSAGE_PRESSED_EVENT, onMessagePressed);
		};
	}, []);

	/* Prepending older rows must NOT move the viewport: the row the user was
	   reading stays put. That is now simply one case of the follow effect above
	   — rows inserted above the reader move the anchor row down and the write
	   follows it — so the rAF restore that used to live here is gone (round 4):
	   it was a second, blind hand on `scrollTop` (a `scrollHeight` delta that
	   also counted any tail growth in the same commit, at a frame's delay),
	   exactly the shape the opt-out exists to prevent. */
	const prependPage = (page: TranscriptEntry[]) => {
		setOlder((cur) => {
			const held = new Set([...cur, ...heldLive, ...entries].map(rowKey));
			return [...page.filter((entry) => !held.has(rowKey(entry)) ||
			(pinnedOpener !== null && rowKey(entry) === rowKey(pinnedOpener))), ...cur];
		});
	};

	// Retain the settled overlay in the same committed frame as the live tail.
	useLayoutEffect(() => {
		for (const entry of entries) {
			const parts = entry.final && inlineUi?.get(entry.id);
			if (parts) heldInlineUi.current.set(entry, parts);
			else heldInlineUi.current.delete(entry);
		}
	}, [entries, inlineUi]);

	const toggleCondensed = (item: Extract<CondenseEntry, { kind: "turn" }>, open: boolean) => {
		const id = item.segment.key;
		const memberSet = new Set(item.segment.segmentIds);
		const header = scrollRef.current?.querySelector(`[data-condense-header="${CSS.escape(item.key)}"]`);
		if (header && scrollRef.current) pressedHeaderRef.current = {
			id: item.key,
			top: header.getBoundingClientRect().top - scrollRef.current.getBoundingClientRect().top,
		};
		pinnedRef.current = false;
		setOpenRunsMap((current) => {
			const next = new Map(current);
			if (open) {
				next.set(id, item.segment.segmentIds);
			} else {
				next.delete(id);
				for (const [existingKey, existingMembers] of current.entries()) {
					if (existingMembers.some((member) => memberSet.has(member))) {
						next.delete(existingKey);
					}
				}
			}
			return next;
		});
	};

	const loadOlder = async () => {
		if (loadingRef.current || !hasMore || !oldestId) return;
		loadingRef.current = true;
		setLoadingOlder(true);
		setOlderError(false);
		try {
			const { entries: page, has_more, inline_ui: pageInlineUi }: TranscriptPage = jobId
				? await getSubagentHistory(pid, jobId, oldestId, PAGE)
				: lazyHistoryDetails
					? await getHistory(pid, oldestId, PAGE, { detailsLazy: true })
					: await getHistory(pid, oldestId, PAGE);
			if (page.length > 0) {
				if (pageInlineUi) {
					for (const row of page) {
						const parts = pageInlineUi.get(row.id);
						if (parts) heldInlineUi.current.set(row, parts);
					}
				}
				prependPage(page);
				/* A page that lands while the reader is parked at the top has to MOUNT
				   in the same commit, or they see the idle hairline and nothing else
				   until they gesture again — one extra flick per page, and the page is
				   already held (review round 2, R2-3). Growing by the page's own
				   length keeps one mechanism per gesture: this adds exactly what just
				   arrived, and `onScroll` still owns everything after that. */
				const el = scrollRef.current;
				if (el && el.scrollTop < 120) setWindowSize((n) => n + page.length);
			}
			setHasMore(has_more);
		} catch {
			/* Keep the cursor and hasMore intact: the explicit retry must request
			   the failed page, not skip it or silently strand the reader. */
			setOlderError(true);
		} finally {
			loadingRef.current = false;
			setLoadingOlder(false);
		}
	};

	useEffect(() => {
		const newest = condensed.runs.at(-1);
		if (!newest) return;
		const tailId = newest.recordIds.at(-1) ?? null;
		const seen = latchSeenRef.current;
		const grew = seen.seen && tailId !== null && tailId !== seen.tailId;
		latchSeenRef.current = { seen: true, tailId };
		if (live || (grew && newest.answerId === null)) {
			const id = condensed.rows[newest.run.openingIndex]?.record.id ?? null;
			watchedRunRef.current = id;
			setWatchedRunId((current) => current === id ? current : id);
		}
	}, [condensed, live]);

	const topRun = condensed.runs[0];
	const topHeadCut = topRun !== undefined && !topRun.run.opensWithUserRow;
	useEffect(() => {
		/* A contiguous seed's cut head IS the seed boundary, not a hole: the slot
		   states it and the reader pages past it on their own gesture, so the
		   auto-fill never reads ahead of a conversation switch. */
		if (!topHeadCut || contiguousSeed || live || !topRun?.collapses || !hasMore || loadingOlder || olderError || userPagedRef.current) return;
		if (headCompletionRef.current >= 3) return;
		const timer = window.setTimeout(() => {
			if (userPagedRef.current || loadingRef.current || headCompletionRef.current >= 3) return;
			headCompletionRef.current += 1;
			void loadOlder();
		}, 0);
		return () => window.clearTimeout(timer);
	}, [topHeadCut, contiguousSeed, live, topRun?.collapses, hasMore, loadingOlder, olderError, oldestId]);

	/* THE PINNED CASE FETCHES ITS MIDDLE WITHOUT A GESTURE. The list opens at the
	   bottom, so `onScroll`'s near-top trigger never fires for a reader who just
	   arrived, and the auto-fill above needs a head-cut run — with the opener
	   pinned the top run opens with a user row, so it never qualifies. One page,
	   once per scroll key (`mountFetchedRef`, not a timer or a cap): a failure
	   leaves the slot's Try again, and a live turn waits for it to settle so the
	   prepend does not land under a streaming tail. ONLY the pin asks for it: an
	   unpinned `hasOlder` seed is contiguous (`contiguousSeed`), so the rows it
	   cannot show are ordinary history the reader reaches by scrolling or tapping
	   the slot — a relay-web switch that seed opens is one request. */
	useEffect(() => {
		if (!pinnedHead || !hasMore || live || olderError || !oldestId || mountFetchedRef.current || loadingRef.current) return;
		mountFetchedRef.current = true;
		void loadOlder();
		// eslint-disable-next-line react-hooks/exhaustive-deps
	}, [pinnedHead, hasMore, live, olderError, oldestId]);

	const onScroll = () => {
		userPagedRef.current = true;
		const el = scrollRef.current;
		if (!el) return;
		// One row back in a plan is already deliberate reading. Use the same
		// subpixel tail tolerance as followScrollTop, not the normal 48px band.
		const gap = el.scrollHeight - el.scrollTop - el.clientHeight;
		pinnedRef.current = el.querySelector("[data-inline-todos], [data-todo-progress]") ? gap <= 1 : gap < 48;
		/* Back at the tail by ANY means — a flick, a drag, the chip's own jump,
		   the keyboard re-pinning — so the way back is no longer needed, and the
		   content key to measure new arrivals against is the one they are seeing. */
		if (pinnedRef.current) {
			pinnedGrowthRef.current = growthSignal;
			setJumpChip(false);
		}
		writeSavedScrollOffset(sessionStorage, scrollKey, el.scrollTop);
		/* Near the top: reveal what is already held, then fetch what is not.
		   ONE mechanism at a time, in that order, and no button.

		   The order is the fix for two rounds of the same complaint. A page
		   arriving while rows sat hidden behind `show N more loaded` fetched
		   further pages nobody could see (13 pages, 2.24 MB), and the button's
		   own label described a count it did not deliver (`show 1,425 more
		   loaded` revealed 120, with the next tap about 18 screens above the
		   reader). Growing first means the reader's upward gesture always moves
		   the transcript, and a fetch only ever happens once there is nothing
		   left held above them. */
		/* AFTER A FAILURE THE ONLY THING THAT RE-REQUESTS IS THE RETRY BUTTON. The
		   failed state's own row used to push `scrollTop` from 0 to ~53, which is
		   still under 120, so this handler fetched again, cleared the error and
		   repeated: 203 requests in 4 s against a dead server, with "Try again"
		   never tappable. Revealing rows already held is not a request and stays. */
		if (el.scrollTop < 120 && !loadingRef.current) {
			if (hiddenCount > 0) setWindowSize((n) => n + PAGE);
			else if (hasMore && !olderError) void loadOlder();
		}
	};

	/* THE READER'S ROW, HELD ACROSS EVERY CHANGE ABOVE THEM (round 3 fixed the
	   reserve's own edges; round 4 extends the same hand to every other row
	   change, because the opt-out means no other hand exists). The live window
	   drops its oldest row on each append at the cap (U28 — native anchoring
	   used to cover that removal silently), scrolling up expands the window
	   upward (the tap target that used to do it is gone — review round 1, D2/D3),
	   a page of older rows can prepend, and the reserve grows or clears. So rather than compensating one cause, this measures its EFFECT:
	   EVERY rendered row is remembered with its viewport offset, and the next
	   commit re-measures the row the reader was closest to — the first row at
	   the viewport's top edge — and follows how far it moved.

	   The row's own movement already has the reader's scrolling divided out: a
	   pure scroll moves the row and `scrollTop` by equal and opposite amounts
	   and the two terms cancel, so a streamed frame that lands after a drag
	   does not undo the drag. The write itself is `lib/scroll-follow`, where
	   the two positions that are NOT "hold this row" live: the tail (the
	   browser's clamp already followed a shrink — round 4, reviewer MAJOR 1 =
	   U29) and the top with the reserve's edge (the reveal — round 2, U23).

	   ALL rows are tracked, not just the visible ones, because the change being
	   measured can push the reader's row out of the viewport in the same commit
	   (a 30-row prepend) — a topmost-visible-only anchor would lose its row and
	   write nothing, which is the round-3 bug in a new costume (measured: a
	   34px rung insert changed the topmost visible row's identity and the
	   reader moved by the rung's height). When the row the reader was nearest
	   is gone (it was the one the window dropped), the next-nearest surviving
	   row answers instead; when nothing survives, nothing is written. */
	type AnchorRow = { id: string; top: number; bottom: number; step: boolean };
	const previousScrollMax = useRef(0);
	const anchorRows = useRef<AnchorRow[] | null>(null);
	const prevFollowScrollTop = useRef(0);
	const prevReserve = useRef(0);
	useLayoutEffect(() => {
		const el = scrollRef.current;
		if (!el) return;
		const box = el.getBoundingClientRect();
		const scrollTop = el.scrollTop;
		const max = el.scrollHeight - el.clientHeight;
		/* The reserve's size read off the DOM, not off `topInset`: the edge
		   belongs to the same two frames the delta is measured between, and a
		   prop can land in a commit the spacer has not moved in yet (measured:
		   a run flagged the edge, skipped the top guard, and a later frame then
		   carried the move as an un-edged delta through the guard). The spacer
		   is not the whole insertion — it is a flex child, so it also opens the
		   scroller's row gap before the next child — and both are read here. */
		let reserve = 0;
		const spacer = el.querySelector<HTMLElement>("[data-scroll-top-inset]");
		if (spacer) {
			const spacerBox = spacer.getBoundingClientRect();
			const next = spacer.nextElementSibling;
			reserve =
				spacerBox.height +
				(next ? Math.max(0, next.getBoundingClientRect().top - spacerBox.bottom) : 0);
		}
		const reserveEdge = reserve !== prevReserve.current;
		prevReserve.current = reserve;
		const rows: AnchorRow[] = [];
		const shiftRows = (shift: number) => {
			for (const row of rows) { row.top -= shift; row.bottom -= shift; }
		};
		// A reader inside a long plan is anchored to their step, not the
		// nearest prose outside it when an external update inserts text above.
		for (const candidate of el.querySelectorAll("[data-completion-anchor], [data-todo-anchor]")) {
			const rect = candidate.getBoundingClientRect();
			const id = candidate.getAttribute("data-completion-anchor") ?? `todo:${candidate.id}`;
			rows.push({ id, top: rect.top - box.top, bottom: rect.bottom - box.top, step: candidate.hasAttribute("data-todo-anchor") });
		}
		const pressed = pressedHeaderRef.current;
		if (pressed) {
			pressedHeaderRef.current = null;
			/* A bar answers to `data-condense-header`; a message's own control answers
			   with the exact selector it stored when pressed (`sel`). */
			const header = el.querySelector(pressed.sel ?? `[data-condense-header="${CSS.escape(pressed.id)}"]`);
			if (header) {
				const delta = header.getBoundingClientRect().top - box.top - pressed.top;
				if (Math.abs(delta) > 0) el.scrollTop = Math.max(0, Math.min(max, scrollTop + delta));
				/* The next render's generic follow uses these rows. Store them in
				   the corrected frame, not the pre-click frame, or that render
				   undoes this scroll and sends the pressed bar off-screen. Read the
				   actual displacement so boundary clamping stays honest. */
				const shift = el.scrollTop - scrollTop;
				shiftRows(shift);
			}
		}
		const prev = anchorRows.current;
		if (!pressed && prev) {
			const now = new Map(rows.map((r) => [r.id, r.top]));
			const scrolled = scrollTop - prevFollowScrollTop.current;
			// A tall answer can contain the reader even when the next tool's top
			// is closer. Rebase the stored interval for any intervening user scroll.
			const containing = !pinnedRef.current
				? prev.find((row) => row.top <= scrolled && row.bottom > scrolled && now.has(row.id))
				: undefined;
			const row = containing ?? [...prev].sort((a, b) => Math.abs(a.top) - Math.abs(b.top)).find((r) => now.has(r.id));
			if (row) {
				const top = now.get(row.id)!;
				const next = followScrollTop({
					domDelta: top - row.top + scrolled,
					scrollTop,
					max,
					reserveEdge,
				});
				if (next !== null) {
					// The working bar can vanish below the plan at the same time
					// prose lands above it. If holding the step would hit the end,
					// keep the reader's prior gap instead of re-enabling tail follow.
					const gap = previousScrollMax.current - scrollTop;
					el.scrollTop = row.step && !pinnedRef.current && gap > 1 && max - next <= 1
						? Math.max(0, max - gap) : next;
					/* The recorded offsets describe the frame the writer just
					   left: a scroll write moves every row by the same amount. */
					shiftRows(el.scrollTop - scrollTop);
				}
			}
		}
		// Holding a disclosure temporarily unpins the tail. A short plan can
		// expand or settle without a scroll event, leaving a stale jump button
		// over the answer. Reconcile only at the actual tail, not a line above.
		if (!pinnedRef.current && (inline.current || inline.receipts.size) && max - el.scrollTop <= 1) {
			pinnedRef.current = true;
			pinnedGrowthRef.current = growthSignal;
			setJumpChip(false);
		}
		anchorRows.current = rows;
		previousScrollMax.current = max;
		prevFollowScrollTop.current = el.scrollTop;
		// eslint-disable-next-line react-hooks/exhaustive-deps
	}, [topInset, older, windowSize, entries, pending, hasMore, loadingOlder, visibleItems, openRuns, inline.expanded, contentResized]);

	/* The chip's jump: back to the tail, re-engaging the follow exactly as a
	   flick to the bottom would — the scroller's own `onScroll` then keeps the
	   pin state in agreement with where the view actually is. */
	const jumpToLatest = () => {
		const el = scrollRef.current;
		pinnedRef.current = true;
		pinnedGrowthRef.current = growthSignal;
		setJumpChip(false);
		if (!el) return;
		el.scrollTop = el.scrollHeight;
		writeSavedScrollOffset(sessionStorage, scrollKey, el.scrollTop);
	};

	return (<ChecklistContext.Provider value={checklist}>
		{/* THE CHIP'S BOX. The scroller is the only child that scrolls; this
		   wrapper adds no padding and no gap, so the transcript's geometry is
		   exactly what it was, and the chip floats over the scroller's own
		   bottom-right corner without ever entering its flow. */}
		<div className="relative flex min-h-0 flex-1 flex-col">
			<div
				ref={node => { scrollRef.current = node; return scrollCue(node); }}
				onScroll={onScroll}
				/* THE TRANSCRIPT KEEPS ITS OWN MOMENTUM (the "two scroll bars"
				   report). `overscroll-behavior-y: contain` stops a drag that reaches
				   either end of the conversation from chaining to the document, which
				   is where a thumb on the composer or a flick at the top edge used to
				   move the whole page instead. The window is locked at the stylesheet
				   level too (`styles/index.css`, html/body); this is the half that
				   belongs to the scroller, so a future shell that forgets the lock
				   still cannot turn a conversation swipe into a page scroll.

				   Inline rather than a class for the reason `lib/column.ts` spells
				   out: the vitest layer has no stylesheet, so only an inline style
				   RESOLVES and a test can fail when the property is dropped.

				   `scrollbarGutter: stable` (design round 1, D2 on PR #4521): a
				   classic (non-overlay) scrollbar appearing as the conversation
				   outgrew the box took ~11 px from the content width, so the
				   right-aligned user bubbles jumped sideways. Reserved HERE and not
				   on every `.lo-scroll` (review round 1, m3 on PR #4584): the other
				   scrollers (composer textarea, pending card, trays) never had the
				   jump, and `pending-card.tsx` records a decision not to give up a
				   gutter's line length at 360 px. A no-op where the bar is an
				   overlay (phones). */
				style={{ overscrollBehaviorY: "contain", scrollbarGutter: "stable" }}
				className={cn(
					/* overflow-x-hidden as the backstop: break-words on the rows should
					   wrap everything, but a table or pre that still overflows scrolls
					   INSIDE itself, never the whole chat sideways. */
					"lo-scroll lo-fade-y flex min-h-0 flex-1 flex-col gap-2 overflow-y-auto overflow-x-hidden px-3 py-2",
					/* ONE HAND ON `scrollTop` (round 3; extended in round 4). The reserve,
					   the live window's oldest-row removal at the cap, a prepended page and
					   the window's own expansion are all "height above the reader" — and
					   both the platform and the follow effect above want to answer for each,
					   together moving a mid-history reader by a whole row per event. The
					   opt-out leaves the follow effect as the only hand: it holds the
					   reader's row structurally (see it above) instead of splitting the job
					   with native anchoring, which is Chrome-only — Safari has none, so the
					   manual path is the whole mechanism there. The session LIST keeps
					   anchoring ON (`screens/session-list.tsx`, QA round 4, Q6): it has no
					   manual path of its own and needs the platform for insertions from
					   other clients — the two answers differ on purpose. */
					"[overflow-anchor:none]",
				)}
			>
				{/* THE OVERLAY'S HEIGHT, RESERVED (round 2, U23 = D7). First child on
				    purpose: everything the reader can reach through this scroller —
				    the load indicator, the "show N more" control, the rows — has to
				    start below anything painted over the scroller's top edge. The
				    height is the owner's measurement of the rung (see `topInset`); it
				    is CONTENT and not padding, because `scrollHeight` has to carry it
				    or the reserved space itself could not be scrolled past. */}
				{topInset > 0 ? (
					<div
						aria-hidden
						data-scroll-top-inset=""
						className="shrink-0"
						style={{ height: `${topInset}px` }}
					/>
				) : null}
				{/* SHORT CONTENT SITS ON THE BOTTOM EDGE (design round 1, D1 on PR
				    #4521). A transcript shorter than the viewport used to stack from the
				    top, so the compacted seed's automatic earlier-page load pushed every
				    row ~231 px down when it landed. This spacer takes the free space
				    ABOVE the rows instead, the way the desktop UI and chat apps anchor:
				    a prepend shrinks the spacer and the newest row does not move; past
				    the viewport it is 0 px tall and the pinned/anchor-follow paths
				    above own `scrollTop` exactly as before.

				    WHY A SPACER and not `justify-content: flex-end` on the scroller: a
				    flex-end column that overflows pushes its excess out of the START
				    edge, where it cannot be scrolled to. And not `margin-top: auto` on
				    the first row: the first child varies (slot, opener, seam, row,
				    empty state). After the top-inset reserve so the reserve stays the
				    first child (anything under the overlay is still reserved).
				    `flex: 1 0 0` grows into free space only and never shrinks a row;
				    the -0.5rem bottom margin cancels the scroller's `gap-2` so a long
				    transcript's geometry is byte-for-byte what it was. Inline for the
				    `lib/column.ts` reason: only an inline style resolves under vitest. */}
				<div aria-hidden data-bottom-anchor="" style={{ flex: "1 0 0px", marginBottom: "-0.5rem" }} />
				{/* History loads automatically as the user scrolls up. The slot below is the
				   only chrome, and it is ONE height in every state (see `HistorySlot`):
				   the old 2px bar / 1px hairline pair moved the rows by a pixel per swap
				   and the anchor hold's compensating write re-fired `scroll` into a fetch. */}
				{slotState !== null ? <HistorySlot state={slotState} onActivate={onSlot} /> : null}
				{detachedOpener ? <div data-detached-opener="true"><Entry entry={detachedOpener} pid={pid} overlay={overlayFor(detachedOpener)} /></div> : null}
				{seamOpen ? <SeamLine /> : null}
				{/* One flat keyed list keeps the plan and existing work bars mounted
				    when a new paragraph or a working bar changes their order. */}
				{pagedItems.flatMap<ReactNode>((item) => {
					if (item.kind === "quiet") {
						const quiet = <RowBoundary key={item.key}>
							<QuietGroupRow group={item.group} partial={headCut && item.group.rowIds[0] === (merged[0] ? rowKey(merged[0]) : undefined)}>
								{item.group.rowIds.map((id) => {
									const member = merged.find((entry) => rowKey(entry) === id);
									return member ? transcriptRow(member, true) : null;
								})}
							</QuietGroupRow>
							{item.group.rowIds.map(id => inline.receipts.get(id))}
						</RowBoundary>;
						return item === last && inline.current ? [quiet, inline.current] : quiet;
					}
					const row = <CondensedRows progress={inline.receipts} liveTextIds={motion.liveTextIds} key={item.key} items={[item]} pid={pid} supplements={supplements ?? {}}
						supplementLive={(beat) => beatLive(beat, projectionPid ?? pid)} openRuns={openRuns} onToggle={toggleCondensed} overlayFor={overlayFor} activeFallbackElapsedS={activeFallbackElapsedS} pendingSeed={pendingSeed} onSwitchModel={onSwitchModel} />;
					if (item !== last || !inline.current) return row;
					return beforeBar ? [inline.current, row] : [row, inline.current];
				})}
				{showThinkingBar && thinkingClockRef.current ? <PendingTurnBar startedAtMs={thinkingClockRef.current.startMs} stilled={activeBlocked} /> : null}
				{pagedItems.length === 0 && pending.length === 0 ? emptyContent : null}
				{/* After the last projected row, because that is where the session will
				    write them. */}
				{pending.map((echo) => (
					<RowBoundary key={echo.commandId}>
						<PendingEchoRow echo={echo} streaming={streaming} />
					</RowBoundary>
				))}
				{renderTailContent?.(condensed.hasActiveToolGroup)}
			</div>
			{jumpChip ? <JumpToLatest onJump={jumpToLatest} /> : null}
		</div>
		{renderAfterScroller?.(condensed.hasActiveToolGroup)}
	</ChecklistContext.Provider>);
}
