/**
 * THE RECORD THE CONDENSATION MODEL READS, and the ONE place this surface's wire
 * is mapped onto it.
 *
 * WHY A DESKTOP-SHAPED RECORD AND NOT `TranscriptEntry` ITSELF. The model this
 * port carries (`condense-rows.ts`, `condense-segments.ts`, `condense-plan.ts`,
 * `condense-fold.ts`) is the desktop's, copied so its decisions can be checked
 * against the desktop's own generated fixture
 * (`fixtures/condense.parity.json`, produced by
 * `local-operator-ui/scripts/generate-condense-parity.mjs`). Every predicate in
 * it is written against that record's fields — `kind`, `streaming`,
 * `stopReason`, `callsTools`, `phase`, `isError`, `stopped`, `neverSent`,
 * `notRunReason`, `toolName`, `customType`, `level`, `complete`, `receipt`,
 * `text`, `durationS`. Rewriting them against `TranscriptEntry` would spread
 * relay knowledge across ~2k lines and turn every predicate into a fresh port
 * that can drift; mapping once, here, keeps the ported code diffable against the
 * desktop file it came from and makes the fixture replay run the SAME code the
 * screen runs.
 *
 * WHY THE WIRE CANNOT EXPRESS EVERYTHING (and what happens when it cannot).
 * Each gap below is decided here and nowhere else, and `condense.test.ts` names
 * the fixture cases that cannot replay because of it:
 *
 * - NO PER-ROW TIME (architect G1). `ts`/`startedAt`/`endedAt` are absent, so a
 *   fold's wall-clock span is null and a bar carries no stamp. The durable
 *   desktop rows have null stamps too, so settled parity is unaffected; `Took`
 *   still works because it sums durations, which `elapsed_s` supplies.
 * - NO QUIET `no_reply` ROW (G4). The relay never mints it, so a quiet-closed
 *   run reads as a STEERED run: its earlier exchange only condenses when the
 *   merged run settles and its bar says `Steered`. 2 calls in 1 of 102 journal
 *   copies, so this is recorded rather than fixed.
 * - NO TYPED ATTENTION MARKER (G5). The relay paints no
 *   `completion_attention` row; `terminal` on a notice is the only terminal
 *   fact, and it covers the `:stop` notice, the live error notice and a session
 *   incident.
 * - LIVE AND REPLAY TOOL IDS DIFFER (G9). Live rows are `tc-<call>`, durable
 *   rows `<msg>:<call>`, so identity is derived here (`rowKey`) instead of being
 *   taken from `id`.
 */
import type { TranscriptEntry } from "../types";
import { hasCompletedVideoStatusDetails, hasVideoReceiptDetails } from "./condense-predicates";

/**
 * Typed internal context/bookkeeping notices that must never paint or shift
 * turns (matching Core `is_internal_transcript_notice` and Desktop `#2340`).
 */
const INTERNAL_TRANSCRIPT_NOTICE_TYPES = new Set([
	"session_mcp_unavailable",
	"session_model_switch",
	"team_rederivation_notice",
]);

/** Keep the render fallback compatible with pre-filter relay frames/pages. */
export function isInternalTranscriptNotice(entry: TranscriptEntry): boolean {
	const customType = entry.custom_type || entry.details?.custom_kind;
	return (
		entry.kind === "notice" &&
		typeof customType === "string" &&
		INTERNAL_TRANSCRIPT_NOTICE_TYPES.has(customType)
	);
}

/** Backwards-compatible alias for earlier callers. */
export const isInternalMcpNotice = isInternalTranscriptNotice;

const EPHEMERAL_NESTED_TOOL_CALL_RE = /^(.+):([0-9a-f]{32})$/;

/**
 * Extract the outer call id from a live nested `eval` sub-call id
 * (`<outer_call_id>:<32-lowercase-hex>`, emitted by `harness/loop.py`).
 */
export function outerEvalCallId(toolCallId: string | undefined): string | null {
	if (typeof toolCallId !== "string") return null;
	const match = EPHEMERAL_NESTED_TOOL_CALL_RE.exec(toolCallId);
	return match && match[1].length > 0 ? match[1] : null;
}

/** Whether a notice entry is a transient `attention="user_action"` waiting notice. */
export function isUserActionNotice(entry: TranscriptEntry): boolean {
	return entry.kind === "notice" && entry.details?.attention === "user_action";
}

/**
 * Collect row ids owned by owner-certified `peer_cycle` disclosures so wrapped
 * `send` child rows inside `eval` are never treated as ephemeral.
 */
export function certifiedPeerCycleMemberIds(
	entries: readonly TranscriptEntry[],
): Set<string> {
	const ids = new Set<string>();
	for (const entry of entries) {
		if (entry.kind !== "peer_message") continue;
		const stamp = entry.details?.peer_cycle;
		if (
			stamp !== null &&
			typeof stamp === "object" &&
			!Array.isArray(stamp) &&
			Array.isArray((stamp as { member_ids?: unknown }).member_ids)
		) {
			for (const id of (stamp as { member_ids: unknown[] }).member_ids) {
				if (typeof id === "string" && id.length > 0) ids.add(id);
			}
		}
	}
	return ids;
}

/**
 * Whether `entry` is a live ephemeral nested `eval` sub-call that has no
 * durable transcript row of its own (excluding certified `peer_cycle` child
 * disclosure rows).
 */
export function isEphemeralNestedEvalTool(
	entry: TranscriptEntry,
	certifiedPeerMemberIds?: ReadonlySet<string>,
): boolean {
	if (entry.kind !== "tool") return false;
	if (outerEvalCallId(entry.tool_call_id) === null) return false;
	if (certifiedPeerMemberIds?.has(entry.id)) return false;
	return true;
}

/**
 * Whether `entry` is transient live-only state that must NOT survive in client
 * `heldLive` retention once the daemon retires it from `entries`.
 */
export function isTransientLiveEntry(
	entry: TranscriptEntry,
	certifiedPeerMemberIds?: ReadonlySet<string>,
): boolean {
	return (
		isUserActionNotice(entry) ||
		isEphemeralNestedEvalTool(entry, certifiedPeerMemberIds)
	);
}

/**
 * The record's discriminant, in the desktop's vocabulary.
 *
 * The relay's kinds map onto it like this (and only here):
 * `steer` -> `user` (a mid-run user row is a steer to `walkTurns`),
 * `reasoning` -> a streaming assistant with no text (it paints nothing, but it
 * keeps the run self-live: the model really is thinking),
 * `notice` + a receipt `custom_type` -> `custom`, `notice` + `terminal` ->
 * a complete notice, everything else keeps its own name.
 */
export type CondenseKind =
	| "user"
	| "assistant"
	| "tool"
	| "notice"
	| "custom"
	| "wake"
	| "peer"
	| "compaction"
	| "ask_response"
	| "ask_timeout";

/** A hub delivery's typed facts, as the desktop's reducer holds them. */
export type CondenseReceipt = {
	direction?: string;
	expectsReply?: boolean;
	steer?: boolean;
	label?: string;
	jobId?: string;
	actor?: string;
	sender?: Partial<CondenseSender>;
};

export type CondenseSender = {
	pid: string;
	conversationName: string;
	cwd: string;
	sessionId: string;
	modelLabel: string;
};

type Base = {
	/** Stable identity (see `rowKey` — never the raw `id` for a tool row). */
	id: string;
	/**
	 * Epoch ms, when the surface carries one. The relay does not (G1), so it is
	 * optional and the model's time readers answer null when it is absent.
	 */
	ts?: number;
	/**
	 * True when this non-user row opens a distinct agent invocation (wake,
	 * scheduled task, peer/monitor/job delivery, or post-`no_reply` resume).
	 * Sparse: omitted when false.
	 */
	invocationStart?: boolean;
	/** Existing admitted media stays owned by its wire row, never a receipt count. */
	images?: readonly unknown[];
	videos?: readonly unknown[];
};

export type CondenseRecord =
	| (Base & { kind: "user"; text: string })
	| (Base & {
			kind: "assistant";
			text: string;
			streaming: boolean;
			/** The provider's phase declaration (G2), absent when unknown. */
			stopReason?: string | null;
			/** This row carried calls of its own (G3). */
			callsTools?: boolean;
	  })
	| (Base & {
			kind: "tool";
			toolName: string;
			phase: "composing" | "queued" | "running" | "done";
			isError: boolean;
			stopped: boolean;
			/** Always false on this wire: a send mailbox is not modelled (G8). */
			neverSent: boolean;
			notRunKind?: string | null;
			notRunReason: null;
			durationS: number | null;
			startedAt?: number | null;
			endedAt?: number | null;
			intent?: string | null;
			summary?: string;
			args?: Record<string, unknown>;
			details?: Record<string, unknown>;
			video?: true;
	  })
	| (Base & {
			kind: "notice";
			text: string;
			level: string;
			complete: boolean;
			/** Present only while the named running tool is waiting on operator action. */
			userAction?: { tool_call_id: string };
	  })
	| (Base & {
			kind: "custom";
			text: string;
			customType: string;
			level: string;
			receipt?: CondenseReceipt;
			monitorAlert?: true;
			music?: true;
			video?: true;
			details?: Record<string, unknown>;
	  })
	| (Base & { kind: "wake"; text: string })
	| (Base & { kind: "peer"; body: string; sender: CondenseSender })
	| (Base & { kind: "compaction"; text: string; before: number | null })
	| (Base & { kind: "ask_response"; text: string; level: string })
	| (Base & { kind: "ask_timeout"; text: string; level: string });

/** The receipt families the fold groups by (G6). */
const RECEIPT_CUSTOM_TYPES = new Set(["job_result", "monitor_prompt", "hub_message", "team_bridge_message"]);

/**
 * The stable identity of a row, across the live/replay boundary (G9).
 *
 * A live tool row's id is `tc-<call>`, and the same call after a re-seed is
 * `<msg>:<call>`. The fold's latch, the open registry, dedup and the segment keys
 * all key on this, so a reconnect that re-keyed rows would close a group the
 * reader opened and let a merged history page duplicate it.
 */
export function rowKey(entry: Pick<TranscriptEntry, "id" | "kind" | "tool_call_id">): string {
	return entry.kind === "tool" && entry.tool_call_id
		? `call:${entry.tool_call_id}`
		: entry.id;
}

/** The empty sender shape the model's peer arms read fields off. */
const NO_SENDER: CondenseSender = {
	pid: "",
	conversationName: "",
	cwd: "",
	sessionId: "",
	modelLabel: "",
};

/** The tool phases the relay's wire carries, in the desktop's vocabulary. */
function phaseOf(entry: TranscriptEntry): "composing" | "queued" | "running" | "done" {
	switch (entry.tool_state) {
		case "composing":
		case "queued":
		case "running":
			return entry.tool_state;
		default:
			// `done`, `failed` and `interrupted` are all "settled": the desktop's
			// fold reads the outcome from `isError`/`stopped`, never from the phase.
			return "done";
	}
}

/**
 * One wire row as the model's record, or null when the row must not feed the
 * model at all.
 *
 * `steer` becomes a `user` row because that is what the desktop's `walkTurns`
 * reads a mid-run user row as; the surface still paints it as a steer, which is
 * a rendering decision this module deliberately does not make.
 */
export function toCondenseRecord(entry: TranscriptEntry): CondenseRecord | null {
	const mapped = mapCondenseRecord(entry);
	if (mapped === null) return null;
	if (entry.invocation_start === true && mapped.kind !== "user") {
		return { ...mapped, invocationStart: true };
	}
	return mapped;
}

function mapCondenseRecord(entry: TranscriptEntry): CondenseRecord | null {
	const id = rowKey(entry);
	/*
	 * NO PER-ROW TIME ON THIS WIRE (gap G1): `ts` stays absent, so every model
	 * reader of a time answers null and the fold states no wall-clock span. The
	 * field is left off rather than set to a placeholder, because "absent" is the
	 * desktop's own durable-row shape too.
	 */
	const ts: number | undefined = undefined;
	switch (entry.kind) {
		case "user":
		case "steer":
			return { kind: "user", id, ts, text: entry.text };
		case "assistant":
			return {
				kind: "assistant",
				id,
				ts,
				text: entry.text,
				streaming: entry.final === false,
				stopReason: entry.stop_reason || null,
				callsTools: entry.calls_tools === true,
			};
		case "reasoning":
			/*
			 * A transient thinking row: it paints nothing (`paintsSomething`), and
			 * it keeps the run self-live, which is the honest reading - the model
			 * really is thinking and the turn must not condense under the reader.
			 */
			return { kind: "assistant", id, ts, text: "", streaming: true };
		case "tool": {
			const rawFault = entry.details?.__fault;
			const notRunKind =
				rawFault === "skipped" || rawFault === "aborted" ? rawFault : null;
			const hasCompletedVideoStatus =
				entry.tool_name === "video_status" &&
				entry.tool_state !== "failed" &&
				entry.tool_state !== "interrupted" &&
				hasCompletedVideoStatusDetails(entry.details);
			return {
				kind: "tool",
				id,
				ts,
				toolName: entry.tool_name,
				images: entry.images,
				videos: entry.videos,
				phase: phaseOf(entry),
				isError: entry.tool_state === "failed",
				stopped: entry.tool_state === "interrupted",
				neverSent: false,
				...(notRunKind ? { notRunKind } : {}),
				notRunReason: null,
				// `0.0` means UNKNOWN on this wire, never "instant": the desktop
				// never claims `0s` (`factsOf`), so a zero becomes null here.
				durationS: entry.elapsed_s > 0 ? entry.elapsed_s : null,
				intent: entry.intent?.trim() ? entry.intent.trim() : null,
				summary: entry.summary,
				args: entry.details?.args as Record<string, unknown> | undefined,
				details: entry.details as Record<string, unknown> | undefined,
				...(hasCompletedVideoStatus ? { video: true as const } : {}),
			};
		}
		case "notice": {
			// Internal runtime notices are typed, so genuine warnings with the same text stay.
			if (isInternalTranscriptNotice(entry)) return null;
			const severity = String(entry.details?.severity ?? "info");
			const customType = entry.custom_type || (typeof entry.details?.custom_kind === "string" ? entry.details.custom_kind : "");
			// Durable music snapshots are observer bookkeeping, not result receipts.
			// Match the desktop's silent-custom predicate even if a producer adds
			// text; explicit job_result notices must remain visible and foldable.
			if (customType === "music_job_v1") return null;
			const isMusicReceiptNotice =
				customType === "job_result" &&
				entry.details?.material === "music" &&
				(entry.details?.tracks === undefined || Array.isArray(entry.details?.tracks));
			const isVideoReceiptNotice =
				customType === "job_result" &&
				!isMusicReceiptNotice &&
				hasVideoReceiptDetails(entry.details);
			// Empty bookkeeping notices have no renderable content; media
			// receipts carry their own visible body even without prose.
			if (!entry.text.trim() && !isMusicReceiptNotice && !isVideoReceiptNotice) return null;
			if (customType === "wake_prompt" || entry.details?.notice_kind === "wake")
				return { kind: "wake", id, ts, text: entry.text };
			if (customType === "session_incident")
				return { kind: "custom", id, ts, text: entry.text, customType, level: "error" };
			if (customType && RECEIPT_CUSTOM_TYPES.has(customType)) {
				const bridgeSender =
					customType === "team_bridge_message"
						? bridgeReceiptSenderOf(entry.details)
						: null;
				const label =
					bridgeSender ??
					(typeof entry.details?.label === "string" ? entry.details.label.trim() : "");
				const sender = entry.details?.sender ? senderOf(entry.details.sender) : undefined;
				const receipt =
					customType === "team_bridge_message" && (label || sender)
						? { ...(label ? { label } : {}), ...(sender ? { sender } : {}) }
						: undefined;
				const monitorKind = entry.details?.kind;
				const monitorAlert =
					customType === "monitor_prompt" &&
					(monitorKind === "disabled" ||
						monitorKind === "stalled" ||
						monitorKind === "blind");
				const details = entry.details as Record<string, unknown> | undefined;
				return {
					kind: "custom",
					id,
					ts,
					text: entry.text,
					customType,
					level: "info",
					...(receipt ? { receipt } : {}),
					...(monitorAlert ? { monitorAlert: true as const } : {}),
					...(isMusicReceiptNotice ? { music: true as const } : {}),
					...(isVideoReceiptNotice ? { video: true as const } : {}),
					...(details ? { details } : {}),
				};
			}
			const rawActionCallId =
				entry.details?.attention === "user_action" &&
				typeof entry.details?.tool_call_id === "string"
					? entry.details.tool_call_id.trim()
					: "";
			const userAction =
				rawActionCallId && entry.terminal !== true
					? { tool_call_id: rawActionCallId }
					: undefined;
			return {
				kind: "notice",
				id,
				ts,
				text: entry.text,
				level: severity,
				// A notice is COMPLETE only when it is terminal: the completion mark
				// is the desktop's `complete`, and the relay's terminal flag is the
				// only fact that says a turn ended here.
				complete: entry.terminal === true,
				...(userAction ? { userAction } : {}),
			};
		}
		case "compaction":
			return { kind: "compaction", id, ts, text: entry.text, before: null };
		case "peer_message":
			return {
				kind: "peer",
				id,
				ts,
				body: entry.text,
				sender: senderOf(entry.details?.sender),
			};
		case "parent_message":
		case "subagent_message": {
			/*
			 * A hub delivery. With a direction it is a typed receipt (the desktop's
			 * `custom` + `receipt`); WITHOUT one, `parent_message` is the desktop's
			 * "unstamped old-core hub user" - a user boundary - while an unstamped
			 * `subagent_message` stays a custom row with no receipt, so unknown
			 * intent stays visible (turn-collapse-model.ts:343-369).
			 */
			const direction =
				typeof entry.details?.direction === "string"
					? String(entry.details.direction)
					: "";
			const receipt: CondenseReceipt = {
				direction,
				expectsReply: entry.details?.expects_reply === true,
				steer: entry.details?.steer === true,
				...(typeof entry.details?.label === "string" && entry.details.label.trim()
					? { label: entry.details.label.trim() }
					: {}),
				...(typeof entry.details?.job_id === "string" && entry.details.job_id.trim()
					? { jobId: entry.details.job_id.trim() }
					: {}),
				...(typeof entry.details?.actor === "string" && entry.details.actor.trim()
					? { actor: entry.details.actor.trim() }
					: {}),
				...(entry.details?.sender ? { sender: senderOf(entry.details.sender) } : {}),
			};
			if (direction)
				return {
					kind: "custom",
					id,
					ts,
					text: entry.text,
					customType: "hub_message",
					level: "info",
					receipt,
				};
			return entry.kind === "parent_message"
				? { kind: "user", id, ts, text: entry.text }
				: { kind: "custom", id, ts, text: entry.text, customType: "hub_message", level: "info" };
		}
		case "ask_response":
			return {
				kind: "ask_response",
				id,
				ts,
				text: entry.text,
				level: String(entry.details?.severity ?? "info"),
			};
		case "ask_timeout":
			return {
				kind: "ask_timeout",
				id,
				ts,
				text: entry.text,
				level: String(entry.details?.severity ?? "warning"),
			};
		default:
			// Pending echoes and any future kind: the plan is not the place to
			// invent a row. The surface paints what the model does not claim.
			return null;
	}
}

const RECEIPT_LABEL_SPACE = /\s+/g;
const RECEIPT_LABEL_CONTROLS =
	/[\u0000-\u001f\u007f-\u009f\u061c\u200b-\u200f\u202a-\u202e\u2060-\u2069]/g;
const PEER_TRAILING_SEPARATORS = /[\\/]+$/;
const PEER_PATH_SEPARATOR = /[\\/]/;

/** Sanitize a single-line receipt sender name (controls/bidi stripped, bounded). */
export function cleanReceiptSender(value: unknown): string {
	if (typeof value !== "string") return "";
	return value
		.replace(RECEIPT_LABEL_CONTROLS, "")
		.replace(RECEIPT_LABEL_SPACE, " ")
		.trim()
		.slice(0, 120);
}

/** Format a positive integer PID as `"pid N"`, rejecting zero, negative, or non-numeric values. */
export function positivePidLabel(pid: unknown): string {
	if (typeof pid === "number") {
		return Number.isInteger(pid) && pid > 0 ? `pid ${pid}` : "";
	}
	if (typeof pid === "string") {
		const clean = cleanReceiptSender(pid);
		if (!/^\d+$/.test(clean)) return "";
		const parsed = Number(clean);
		return Number.isSafeInteger(parsed) && parsed > 0 ? `pid ${parsed}` : "";
	}
	return "";
}

type RawPeerSenderLike = {
	conversationName?: unknown;
	conversation_name?: unknown;
	sessionId?: unknown;
	session_id?: unknown;
	modelLabel?: unknown;
	model_label?: unknown;
	cwd?: unknown;
	pid?: unknown;
};

/**
 * Extract the primary sanitized peer identity matching Desktop `peerName` and
 * Core `peer_name`: `conversation_name` -> `cwd` basename + `/` -> `session_id[:8]`.
 * Sanitizing before checking truthiness prevents whitespace/bidi-only wire values
 * from shadowing a real fallback or leaking control characters.
 */
export function peerPrimaryNameOf(sender?: RawPeerSenderLike | null): string {
	if (!sender) return "";
	const conv =
		cleanReceiptSender(sender.conversationName) ||
		cleanReceiptSender(sender.conversation_name);
	if (conv) return conv;
	const cwd = cleanReceiptSender(sender.cwd).replace(PEER_TRAILING_SEPARATORS, "");
	if (cwd) {
		const base = cleanReceiptSender(cwd.split(PEER_PATH_SEPARATOR).pop() ?? "");
		if (base) return `${base}/`;
	}
	const sessionId =
		cleanReceiptSender(sender.sessionId) || cleanReceiptSender(sender.session_id);
	if (sessionId) return sessionId.slice(0, 8);
	return "";
}

/**
 * Full sanitized peer sender ladder shared by collapsed `TurnBar` and standalone
 * `peer_message` disclosures:
 * `conversation_name` -> `cwd` basename `/` -> `session_id[:8]` -> `model_label` -> `pid <N>`.
 */
export function peerSenderNameOf(sender?: RawPeerSenderLike | null): string {
	if (!sender) return "";
	const primary = peerPrimaryNameOf(sender);
	if (primary) return primary;
	const model =
		cleanReceiptSender(sender.modelLabel) || cleanReceiptSender(sender.model_label);
	if (model) return model;
	return positivePidLabel(sender.pid);
}

/** Extract the sender display name from a `team_bridge_message` details payload. */
export function bridgeReceiptSenderOf(details: unknown): string | null {
	if (details === null || typeof details !== "object" || Array.isArray(details)) {
		return null;
	}
	const map = details as Record<string, unknown>;
	const bridgeReceipt = map.bridge_receipt;
	if (
		bridgeReceipt !== null &&
		typeof bridgeReceipt === "object" &&
		!Array.isArray(bridgeReceipt)
	) {
		const brSender = (bridgeReceipt as Record<string, unknown>).sender;
		if (brSender !== null && typeof brSender === "object" && !Array.isArray(brSender)) {
			const name = cleanReceiptSender((brSender as Record<string, unknown>).name);
			if (name) return name;
		}
	}
	const sender = map.sender;
	if (sender !== null && typeof sender === "object" && !Array.isArray(sender)) {
		const rawSender = sender as Record<string, unknown>;
		const name =
			cleanReceiptSender(rawSender.name) ||
			cleanReceiptSender(rawSender.conversation_name) ||
			cleanReceiptSender(rawSender.conversationName);
		if (name) return name;
	}
	const label = cleanReceiptSender(map.label);
	return label || null;
}

function senderOf(value: unknown): CondenseSender {
	if (value === null || typeof value !== "object") return NO_SENDER;
	const raw = value as Record<string, unknown>;
	const read = (key: string): string =>
		typeof raw[key] === "string" ? (raw[key] as string) : "";
	return {
		pid: typeof raw.pid === "number" ? String(raw.pid) : read("pid"),
		conversationName: read("conversation_name") || read("conversationName"),
		cwd: read("cwd"),
		sessionId: read("session_id") || read("sessionId"),
		modelLabel: read("model_label") || read("modelLabel"),
	};
}

/** Every wire row the model takes, in wire order. */
export function toCondenseRecords(entries: readonly TranscriptEntry[]): CondenseRecord[] {
	const records: CondenseRecord[] = [];
	/*
	 * Forward a wire `invocation_start: true` across any entry that maps to no
	 * paintable row (blank/bookkeeping notices, `music_job_v1`, or transient
	 * `reasoning` rows) onto the first subsequent paintable non-user row so an
	 * invocation boundary is never dropped. A `user` row clears any pending
	 * carry because it already opens a new run on its own.
	 */
	let carryInvocationStart = false;
	for (const entry of entries) {
		if (isInternalTranscriptNotice(entry)) continue;
		if (entry.invocation_start === true) carryInvocationStart = true;
		let record = toCondenseRecord(entry);
		if (record === null) continue;
		if (record.kind === "user") {
			carryInvocationStart = false;
		} else if (carryInvocationStart) {
			const isBlankAssistant =
				record.kind === "assistant" && record.text.trim() === "";
			if (!isBlankAssistant) {
				if (record.invocationStart !== true) {
					record = { ...record, invocationStart: true };
				}
				carryInvocationStart = false;
			}
		}
		records.push(record);
	}
	return records;
}
