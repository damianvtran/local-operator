/**
 * REST client for the mobile daemon. Same-origin; the vite dev server
 * proxies /api to 127.0.0.1:4097.
 *
 * The 401 rule: the auth cookie has died and every further call will fail
 * the same way, so reload the page and let the server 303 to /login. There
 * is no client-side login form — login is server-rendered.
 */
import { readInlineUiMessages, type InlineUiMessages } from "./inline-ui-parts";
import { handoff } from "./handoff";
import { clearPrivateSessionStorage } from "./private-storage";
import type {
	AttentionUnread,
	Capabilities,
	CommandOp,
	CompletionAttention,
	Directories,
	ModelEntry,
	PastSession,
	PendingAsk,
	ProjectLinkedSession,
	ProjectSummary,
	ProjectView,
	LibraryAsset,
	LibraryChatLink,
	LibraryListing,
	LibraryTag,
	NotificationDetail,
	NotificationsPage,
	NotificationsReceipt,
	NotificationToken,
	SessionSummary,
	SessionTagsResponse,
	SkillExpansionReceipt,
	SkillsResponse,
	SlashCommand,
	SubagentDetail,
	TagsResponse,
	TemporaryInfo,
	TranscriptEntry,
} from "./types";

export class HttpError extends Error {
	/** The refusal's CATEGORY, when the far side sent one.

	    A refusal crosses as a typed code plus the copy, and callers that have to
	    DECIDE something (re-sign? offer pairing? name the install step?) key on the
	    code rather than on prose this repo has rewritten twice already. Absent for
	    every ordinary failure and for a runtime built before the field existed, so
	    a caller that needs it must have a copy-based fallback. */
	constructor(
		readonly status: number,
		message: string,
		readonly code = "",
		/** The refusal's other machine fields (`same_key`, `request_id`,
		    `retry_after_s` on the pairing routes). Kept whole rather than one
		    typed field per route so a caller that keys on `code` can read its
		    route's extras without this class learning every route. */
		readonly body: Readonly<Record<string, unknown>> = {},
		readonly retryAfterMs = 0,
	) {
		super(message);
		this.name = "HttpError";
	}
}

/** The two authority refusals, as the enumerated codes the wire carries.

    ONE definition, imported by everything that has to distinguish them from an
    ordinary failure — the card's re-sign decision, the gate sheet's copy, a test.
    Two lists would be two rules, and the whole reason the code exists is that the
    copy it rides beside has already been rewritten twice (UX round 6, U6). */
export const AUTHORITY_REFUSAL_CODES = [
	"operator_authority_required",
	"operator_authority_unconfigured",
] as const;

/** Whether a typed code names an authority refusal. */
export function isAuthorityRefusalCode(code: string): boolean {
	return (AUTHORITY_REFUSAL_CODES as readonly string[]).includes(code);
}

/** The 401 rule, shared by every transport in this module: the auth cookie is
    dead and every further call fails the same way, so the page reloads and the
    server 303s to /login. The multipart upload below is NOT the JSON helper but
    must not invent a second answer to this. */
let unauthorizedReloadStarted = false;
export function handleUnauthorized(): void {
	// List, projection and config requests can fail together. Cleanup/reload is
	// a page-wide transition, not one reload per concurrent unauthorized leg.
	if (unauthorizedReloadStarted) return;
	unauthorizedReloadStarted = true;
	/* A replaced/login-expired browser session must not expose drafts or
	   retry envelopes to whoever authenticates next on this device. */
	clearPrivateSessionStorage();
	location.reload();
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
	const res = await fetch(path, {
		credentials: "same-origin",
		...init,
	});
	if (res.status === 401) {
		handleUnauthorized();
		/* Never reached in practice; satisfies the type when reload is slow. */
		throw new Error("unauthorized");
	}
	if (!res.ok) {
		let detail = `${res.status}`;
		let code = "";
		let extras: Record<string, unknown> = {};
		try {
			const body = (await res.json()) as { error?: string; code?: string };
			if (body.error) detail = body.error;
			if (typeof body.code === "string") code = body.code;
			if (body && typeof body === "object") extras = body as Record<string, unknown>;
		} catch {
			/* A non-JSON error body carries no more than the status did. */
		}
		const after = res.headers?.get("retry-after");
		const delay = after && !Number.isFinite(Number(after)) ? Date.parse(after) - Date.now() : Number(after) * 1000;
		throw new HttpError(res.status, detail, code, extras, Number.isFinite(delay) ? delay : 0);
	}
	return (await res.json()) as T;
}

export type AccountRoutingPayload = {
	capability: "account-routing-v1";
	setting: {
		key: "retry.accountSelectionPolicy";
		label: string;
		help: string;
		kind: "enum";
		value: string;
		default: string;
		is_default: boolean;
		choices: { value: string; label: string; description: string }[];
	};
};

export function isAccountRoutingPayload(payload: unknown): payload is AccountRoutingPayload {
	if (!payload || typeof payload !== "object") return false;
	const result = payload as Partial<AccountRoutingPayload>;
	const row = result.setting;
	return result.capability === "account-routing-v1" && row?.key === "retry.accountSelectionPolicy" && row.kind === "enum"
		&& typeof row.label === "string" && typeof row.help === "string" && typeof row.value === "string"
		&& Array.isArray(row.choices) && row.choices.length > 0
		&& row.choices.every(choice => typeof choice?.value === "string" && typeof choice.label === "string" && typeof choice.description === "string")
		&& row.choices.some(choice => choice.value === row.value);
}

export function getAccountRouting(): Promise<AccountRoutingPayload> {
	return request("/api/settings/account-routing");
}

export function setAccountRouting(value: string): Promise<AccountRoutingPayload> {
	return request("/api/settings/account-routing", {
		method: "PATCH",
		headers: { "Content-Type": "application/json" },
		body: JSON.stringify({ value }),
	});
}

export function getSessions(): Promise<{
	sessions: SessionSummary[];
	capabilities?: Capabilities;
}> {
	return request("/api/sessions");
}

export type PhoneUsageTone = "ok" | "warning" | "exhausted" | "unknown";
export type PhoneUsageLimit = {
	/* Stable non-localized backend id (e.g. `openrouter:spend`, `radient:user-spend`)
	   so the sheet anchors run rates by id, never by translated label text. */
	id: string;
	amount: { used: number | null; limit: number | null; remaining: number | null;
		used_fraction: number | null; unit: string };
	paid_fallback: boolean;
	available: boolean | null;
	unlimited: boolean;
	supersedes_tiers: boolean;
	family_cap: boolean;
	shared: boolean;
	window: "5h" | "7d" | "1mo" | "lifetime" | "unknown";
	family: "opus" | "sonnet" | "fable" | "zread" | "unknown";
	resets_at_ms: number | null;
	payable: boolean;
	exhausted: boolean;
	/* Added with POST /api/usage/refresh. Optional because an older daemon
	   omits them; the sheet's model derives the same values from `amount`. */
	remaining_fraction?: number | null;
	tone?: PhoneUsageTone;
	/* Additive allowlisted local label from newer daemons (OpenRouter rows);
	   absent on older daemons, where rowLabel uses window/family fallbacks. */
	label?: string | null;
	/* Secondary composition/period detail from the daemon (null/absent on older
	   daemons or rows without a detail line). */
	detail?: string | null;
	/* Optional tooltip explanation for `detail` from newer daemons. */
	detail_hint?: string | null;
	/** Backend-computed run-out estimate on this window. Additive: older daemons
	 *  omit it (or send null when data is too thin or not at risk). Only rendered
	 *  inline when `surface` is true; clients never recompute burn or reset math. */
	quota_runout?: PhoneQuotaRunout | null;
};

export type PhoneQuotaRunout = {
	window_key: string;
	kind: string;
	used_ratio: number;
	burn_per_hour: number;
	eta_seconds: number | null;
	runout_at_ms: number | null;
	time_until_reset_seconds: number | null;
	will_exhaust_before_reset: boolean;
	depleted: boolean;
	surface: boolean;
	primary?: boolean;
	as_of_ms: number;
	samples_used?: number;
};
export type PhoneUsageReport = {
	provider: string; limits: PhoneUsageLimit[]; unavailable: boolean; fetched_at: number;
	/* Additive, optional for the same reason as the limit fields above. */
	provider_name?: string;
	/** Local daemon copy explaining passive allowance data, not provider prose. */
	notes?: string | null;
	account_index?: number;
	account_count?: number;
	state?: "available" | "partial" | "unavailable" | "reauth_required";
	credential_invalid?: boolean;
	/* Spendable reset credits: a non-negative count, or null/absent when the
	   vendor reported nothing trustworthy; only the count crosses the tunnel for
	   a row with nothing to spend. */
	resets_available?: number | null;
	/* Backend-computed run rate on this key/account's own USD spend. Additive
	   and optional: older daemons omit it (or send null when data is too thin).
	   Never org-wide spend and never a quota window. */
	spend_run_rate?: {
		daily_usd: number;
		monthly_usd: number;
		scope: string;
	} | null;
	/* An ALIAS for the one stored login this row describes: `r1:<hex>`, an HMAC
	   of the row's identity key under a secret the daemon never publishes.
	   Published ONLY on a row with a credit to spend. It names no person and is
	   not reversible without that secret (Q7); its whole job is to survive a
	   login churn: an index is a position, so a login removed and replaced
	   elsewhere would move a spend onto a sibling. Echo it back with the reset.
	   null/absent means the daemon offered no spend on this row at all -- do not
	   offer a badge for it, and do not send an index-only request (Q1). */
	credential_ref?: string | null;
};
export type PhoneUsageRefreshStatus = "ok" | "throttled" | "failed" | "timeout";
export type PhoneUsageEnvelope = {
	reports: PhoneUsageReport[];
	source: "cached" | "live";
	may_be_stale?: boolean;
	cached_at?: number | null;
	/* Present only on the refresh POST's answer. `refreshed_at` is the oldest
	   report THIS refresh fetched (null when it fetched nothing); `as_of` the
	   oldest report shown at all. `joined` marks a request that rode a refresh
	   already in flight; `forced` then says whether THAT refresh was forced. */
	refreshed_at?: number | null;
	as_of?: number | null;
	refresh?: { status: PhoneUsageRefreshStatus; forced: boolean; joined?: boolean; retry_after_ms: number | null };
};
/** The paired gate and persisted-account admission remain server-owned. */
export function getUsage(): Promise<PhoneUsageEnvelope> {
	return request("/api/usage");
}
/** Refresh stored logins' usage. `force` skips the 5-minute cache and is
    floored server-side (15 s); a floored request answers `throttled` with
    `retry_after_ms`. Timeouts/failures still answer 200 with cached data. */
export function refreshUsage(force: boolean): Promise<PhoneUsageEnvelope> {
	return request("/api/usage/refresh", {
		method: "POST",
		headers: { "Content-Type": "application/json" },
		body: JSON.stringify({ force }),
	});
}

/** The outcomes a reset credit's spend can report. `failed` is the honest
    "could not confirm" state: the attempt reached the vendor, so the credit may
    or may not be spent, and a retry MUST reuse the same `redeemRequestId`.
    `refused` is its opposite: the daemon decided before anything was sent, so
    nothing was spent and a retry is a NEW attempt. */
export type PhoneUsageResetOutcome =
	| "reset" | "nothing_to_reset" | "no_credit" | "already_redeemed" | "failed" | "refused";

/** The typed codes `POST /api/usage/reset` answers with, as a value so a caller
    decides on the code and never on prose. `in_flight` is listed because the
    daemon sends it, but it is NOT a "nothing was spent" refusal -- see
    `isUsageResetRefusal` and `isUsageResetInFlight`. */
export const USAGE_RESET_REFUSAL_CODES = ["accounts_changed", "in_flight", "not_supported"] as const;
export type UsageResetRefusalCode = (typeof USAGE_RESET_REFUSAL_CODES)[number];

/** Whether an error is a refusal of a reset attempt: a typed code, or any 4xx
    at all.

    The daemon answers 4xx only BEFORE it reaches a vendor -- a malformed body,
    the pairing gate, an account list that moved, a provider with no reset
    product -- so nothing was spent and the caller may drop the idempotency id.
    408 is the one exception: a request timeout can hide a 200, so it keeps the
    unknown-outcome treatment along with 5xx and transport errors.

    `in_flight` IS NOT COVERED, and must not be read through this predicate
    (R7): the daemon's single-flight claim is keyed by account, not by redeem
    id, so a 409 can mean an EARLIER request for that account is still spending.
    Dropping the id there mints a second credit on the next tap. Use
    `isUsageResetInFlight` first. */
export function isUsageResetRefusal(reason: unknown): reason is HttpError {
	if (!(reason instanceof HttpError)) return false;
	if (isUsageResetInFlight(reason)) return false;
	if ((USAGE_RESET_REFUSAL_CODES as readonly string[]).includes(reason.code)) return true;
	return reason.status >= 400 && reason.status < 500 && reason.status !== 408;
}

/** Whether the daemon's `409 in_flight` answered: the same account already has
    a reset running, and that request may still spend.

    Treated as the UNKNOWN outcome, not a refusal (R7). The pending id is kept
    so any retry is idempotent, and nothing claims "nothing was spent" about a
    request that is quite possibly still in the vendor call. */
export function isUsageResetInFlight(reason: unknown): boolean {
	return reason instanceof HttpError && reason.code === "in_flight";
}

/** One reset's answer: the outcome, plus the usage envelope the daemon could
    re-read. `reports` is absent when the post-spend refresh could not answer,
    in which case the sheet keeps the numbers it already shows. */
export type PhoneUsageResetEnvelope = Partial<PhoneUsageEnvelope> & {
	reset: { outcome: PhoneUsageResetOutcome; windows_reset: number };
};

/** Spend ONE reset credit on the account the phone named.

    `accountIndex`/`accountCount` are the pair the card displayed and the daemon
    re-checks them; `credentialRef` is the ALIAS the daemon published beside
    that row's count, and it is what actually names the login. When it is
    present the daemon resolves by ROW, so a login removed and replaced (count
    unchanged) is a 409 `accounts_changed` instead of a sibling's credit. When
    it is absent the daemon refuses: an index can only be resolved by position,
    which is how a shared-label card ends up spending a sibling's credit (Q1). */
export function resetUsage(input: {
	provider: string;
	accountIndex: number;
	accountCount: number;
	redeemRequestId: string;
	credentialRef?: string | null;
	signal?: AbortSignal;
}): Promise<PhoneUsageResetEnvelope> {
	return request("/api/usage/reset", {
		method: "POST",
		headers: { "Content-Type": "application/json" },
		body: JSON.stringify({
			provider: input.provider,
			account_index: input.accountIndex,
			account_count: input.accountCount,
			redeem_request_id: input.redeemRequestId,
			...(input.credentialRef ? { credential_ref: input.credentialRef } : {}),
		}),
		signal: input.signal,
	});
}

export function getCommands(): Promise<{ commands: SlashCommand[] }> {
	return request("/api/commands");
}

/** The `$name` vocabulary for ONE session (`GET /api/skills?session_id=`).

    SESSION-SCOPED because discovery walks up from the conversation's own
    directory: a relay serving two checkouts answers each conversation with the
    skills that checkout would see. Rows are sorted by name and capped at 500 by
    the relay; `description` is cut to 160 chars. Hidden skills are included
    with `hidden: true` — being typed is exactly the case `hide` leaves open,
    so the picker must offer them.

    A 404 means the session is unknown to this relay (start it here first); any
    failure simply leaves the picker closed, never a banner (SKM-D5). */
export function getSkills(sessionId: string): Promise<SkillsResponse> {
	const query = new URLSearchParams({ session_id: sessionId });
	return request(`/api/skills?${query}`);
}

/** Every queued ask worth showing, across conversations (design §4/§5.3).

    Index-backed on the daemon side and read on demand rather than fed: each row
    is the frozen `PendingAsk` shape plus `session_id` and `cwd`, because a row
    drawn under another conversation's name must be answerable against THAT
    conversation's route. An ask outlives the runtime that queued it, so this
    answer never needs one — but answering one sent to a session with no live
    runtime is a refusal naming the reason, not a silent failure. */
export function getAsks(signal?: AbortSignal): Promise<{ asks: PendingAsk[] }> {
	return request("/api/asks", { signal });
}

export function getModels(): Promise<{ models: ModelEntry[] }> {
	return request("/api/models");
}

export function getDirectories(): Promise<Directories> {
	return request("/api/directories");
}

export function getPastSessions(): Promise<{ sessions: PastSession[] }> {
	return request("/api/sessions/past");
}

/** The SHARED conversation-tag registry (`GET /api/tags`), read only.

    There is deliberately no catalogue write here: identity (create/rename) lives
    with the desktop app and agent callers, and a second implementation of it on
    the phone is how the two surfaces start disagreeing. `order` is the
    registry's own ordering field; the sheet renders rows in it. */
export function getTags(): Promise<TagsResponse> {
	return request("/api/tags");
}

export function sessionChecklist(sessionId: string, change?: import("./checklist").ChecklistChange): Promise<import("./checklist").ChecklistState> {
	return request(`/api/sessions/${encodeURIComponent(sessionId)}/checklist`, change ? {
		method: "PUT",
		headers: { "content-type": "application/json" },
		body: JSON.stringify(change),
	} : {cache: "no-store"});
}

/** Assign a conversation's tags as DESIRED STATE.

    `{tags, primary}` and nothing else: the relay refuses a body without
    `primary` (never a silent re-primary) or with an unknown key. Sending the
    state wanted rather than a delta is the property that makes a retry land on
    the same assignment, and `[]` + `null` is the clear. The answer is the store's
    canonical read-back — paint it rather than the request, because the store may
    have pruned a category deleted between the catalogue read and this write. */
export function setSessionTags(
	sessionId: string,
	tags: string[],
	primary: string | null,
): Promise<SessionTagsResponse> {
	return request(`/api/sessions/${encodeURIComponent(sessionId)}/tags`, {
		method: "PUT",
		headers: { "content-type": "application/json" },
		body: JSON.stringify({ tags, primary }),
	});
}

/** Search past sessions by name, id, or conversation body (the /resume
    picker's mechanism). Empty query returns the recent list. */
export function searchSessions(
	q: string,
	limit = 40,
): Promise<{ sessions: PastSession[]; query: string }> {
	const params = new URLSearchParams({ q, limit: String(limit) });
	return request(`/api/sessions/search?${params}`);
}

/** Reopen a past session as a new live session the phone attaches to. */
export function resumeSession(
	sessionId: string,
): Promise<{ ok: boolean; pid: number; session_id: string }> {
	return request("/api/sessions/resume", {
		method: "POST",
		headers: { "content-type": "application/json" },
		body: JSON.stringify({ session_id: sessionId }),
	});
}

/** A hint, never a Start: no draft, destination, retry envelope or route referrer. */
export function warmSession(signal: AbortSignal): Promise<{ ok: true }> {
	return request("/api/sessions/warm", {
		method: "POST",
		headers: { "content-type": "application/json" },
		body: "{}",
		// Do not suppress Origin: the relay checks it on cookie-authenticated POSTs.
		referrerPolicy: "origin",
		signal,
	});
}

/** Start a session, optionally in a named directory.

    THE WORKING DIRECTORY IS OPTIONAL, and that is the feature: the list's
    one-tap start posts no ``cwd`` at all, and the daemon resolves it
    server-side (``GET /api/directories`` publishes the same answer as
    ``default``).
    A caller with a directory in hand passes ``cwd``; nothing else about the
    request changes, so both callers share one route and one response shape. */
export function startSession(
	/* `temporary` is sent ONLY by a caller that saw `features.temporary_chats`
	   (lib/temporary): an older relay's start body is strict, so an ungated
	   key would be a refusal rather than a quietly retained chat. */
	input: { cwd?: string; provider?: string; model_id?: string; temporary?: boolean } = {},
	capability?: Capabilities["session_start"],
	createRequestId?: string,
): Promise<{ ok: boolean; pid?: number; session_id: string; starting?: boolean }> {
	// Unknown keys are silently ignored by some old relays. Never replay
	// their unkeyed Start or downgrade a lost keyed ack to another Start.
	const keyed = capability?.version === 1 && capability.durable_idempotency === true;
	const body = JSON.stringify(keyed ? {
		...input, create_request_id: createRequestId ?? crypto.randomUUID(),
		...(capability.accept_starting === true && { accept_starting: true }),
	} : input);
	return handoff(signal => request("/api/sessions/start", {
		method: "POST",
		headers: { "content-type": "application/json" },
		body, signal,
	}), keyed ? () => true : undefined);
}

/** Point a PRISTINE session at a different working directory.

    The session's identity does not change: the daemon retires the unused
    runtime and starts a successor in ``cwd`` under the SAME ``session_id``, so
    the route stays put and the transcript, the stream and the conversation the
    user is looking at are the same ones.

    A refusal carries a user-facing sentence in ``error`` (rendered verbatim by
    the phone) and a stable ``code`` the caller branches on — ``session_has_history``
    (a conversation with messages can never move), ``session_busy`` (a turn is in
    flight; retry when it lands) and ``move_unavailable`` (the fallback for
    transport, capability and too-old-owner cases). */
export function changeDirectory(
	sessionId: string,
	cwd: string,
): Promise<{ ok: boolean; pid: number; session_id: string }> {
	return request(`/api/sessions/${encodeURIComponent(sessionId)}/directory`, {
		method: "POST",
		headers: { "content-type": "application/json" },
		body: JSON.stringify({ cwd }),
	});
}

/**
 * A receipt names what was rendered, not whichever completion exists on arrival.
 *
 * The `attention` the daemon answers with is the whole verdict of the handshake,
 * so it is typed here rather than left for the caller to read out of an untyped
 * body: 2xx means the conversation is READ (`unseen: false`) and nothing else
 * does. An older daemon answered a superseded token with a 200 whose body still
 * said `unseen: true`, and a caller that took the resolved call for a read
 * latched on a completion that never cleared (see docs/ATTENTION.md).
 */
export function markSessionSeen(
	sessionId: string,
	completionToken: string,
	target?: "human_unread",
): Promise<{ ok: boolean; attention?: CompletionAttention }> {
	return request(`/api/sessions/${encodeURIComponent(sessionId)}/seen`, {
		method: "POST",
		headers: { "content-type": "application/json" },
		body: JSON.stringify({ completion_token: completionToken, target }),
	});
}

/** The unread badge, as ``GET /api/attention/unread`` serves it.

    Why the client wants it apart from the list frames: the summaries carry the
    ``unseen`` FLAG but never the completion TOKEN, and the one-gesture clear
    must name the completions it rendered (see ``markAllSeen``). Read at the
    moment of the press, so the pair the store compares is one read's set —
    listing and clearing are one set, the TUI's own rule. */
export function getAttentionUnread(): Promise<AttentionUnread> {
	return request("/api/attention/unread");
}

/** What the bulk seen route answers with: one entry per input item, bucketed.

    ``read`` entries are the store's own post-write states (the caller needs no
    second read to learn what its rows now say); ``superseded`` and ``unknown``
    name the two verdicts that mean "not cleared", by session id, so a caller
    can name the remainder instead of reporting a clean sweep it did not get. */
export type AttentionSeenManyReceipt = {
	ok: boolean;
	read: CompletionAttention[];
	superseded: string[];
	unknown: string[];
};

/** Clear several rendered completions in ONE write (issue #2016).

    The bulk half of ``markSessionSeen``, and the same receipt rule: each pair
    names a completion the caller actually RENDERED, and the daemon compares it
    against the conversation's CURRENT token inside one transaction, so a newer
    result stays unread (it answers ``superseded``). A batch that clears nothing
    is still a resolved 2xx — the three buckets ARE the answer — so callers must
    read the buckets rather than the status, exactly as the single call's caller
    reads ``attention.unseen`` rather than the resolution. Mirrors the desktop
    plane's ``POST /v1/desktop/attention/seen``. */
export function markAllSeen(
	items: { session_id: string; completion_token: string; target?: "human_unread" }[],
): Promise<AttentionSeenManyReceipt> {
	return request("/api/attention/seen", {
		method: "POST",
		headers: { "content-type": "application/json" },
		body: JSON.stringify({ items }),
	});
}

/** Pin or unpin a conversation in the SHARED durable store.

    Sends the DESIRED STATE rather than a toggle, matching the desktop route: a
    dropped response must not flip the pin back when the caller retries, so the
    body names the state wanted and a retry lands on the same one. The daemon
    stores it in `sidebar-pins.json`, the same file the terminal's F10 and the
    desktop app write, so a pin made here appears there and vice versa. */
export function setSessionPin(
	sessionId: string,
	pinned: boolean,
): Promise<{ ok: boolean; pinned: boolean }> {
	return request(`/api/sessions/${encodeURIComponent(sessionId)}/pin`, {
		method: "POST",
		headers: { "content-type": "application/json" },
		body: JSON.stringify({ pinned }),
	});
}

/** Mark or keep a chat (contract §2.3, `POST /api/sessions/{id}/temporary`).

    DESIRED STATE, like the pin: the body names the state wanted, so a retry
    after a dropped response lands on the same one. The reply is the mark the
    daemon READ BACK (`null` = kept). Refusals: 409 `session_pinned`,
    `session_in_project`, `session_not_user`; 404 `session_not_found` /
    `session_temporary_deleted`. */
export function setSessionTemporary(
	sessionId: string,
	temporary: boolean,
): Promise<{ session_id: string; temporary: TemporaryInfo | null }> {
	return request(`/api/sessions/${encodeURIComponent(sessionId)}/temporary`, {
		method: "POST",
		headers: { "content-type": "application/json" },
		body: JSON.stringify({ temporary }),
	});
}

/** What a control command answers with.

    ``tone`` and ``refused`` are ADDITIVE fields the daemon sends for a routed
    slash outcome (design round 1, D1; UX round 1, U3): the runtime gives a
    completed write and a plain report the same ``style``, so the container and
    the draft-keeping rule are decided where the outcome is read. Both are absent
    for every other op, and a caller that ignores them reads ``detail`` exactly as
    it always did. */
export type CommandReceipt = {
	ok: boolean;
	detail: string;
	tone?: "success" | "neutral";
	refused?: boolean;
	/** Present only when the relay expanded `$name` mentions
	    on this prompt/steer — additive, so a caller that ignores it reads
	    `detail` exactly as before. Absent on a relay that does not expand. */
	skills?: SkillExpansionReceipt;
	/** Which channel carried a live prompt/steer: a prompt sent while a turn
	    runs is steered into it under the same `command_id` instead of waiting
	    the turn out (which outlived the relay's ack and answered 504). Absent
	    on every other op, on a cold wake, on an "already admitted" retry (that
	    reply cannot say which channel the first attempt landed on), and on an
	    older relay. */
	delivered_as?: "prompt" | "steer";
	/** Present (true) only on a cold prompt sent with `accept_waking`: a
	    runtime is booting and the prompt is NOT admitted yet; the reply streams.
	    See `continuation-command.ts` for what the retry envelope does then. */
	waking?: boolean;
	/** What happened to a queued ask's answer (docs/mobile.md "Signed ask
	    answers"): whether the record carries the operator's consent label
	    (`surface` is the label recorded; `reason` a wire token such as "ok",
	    "unsigned", "operator_key_file_only", "session_not_running",
	    "device_refused"). Absent on every other op and on an older relay; an
	    absent block can never be read as counted. */
	answer_proof?: {
		counted?: boolean;
		surface?: string;
		reason?: string;
	} | null;
};

export function sendCommand(
	sessionId: string, op: CommandOp, stillPending?: () => boolean,
): Promise<CommandReceipt> {
	// Serialize once: even a multi-image retry uses the exact original frame.
	const continuation = op.op === "prompt" || op.op === "steer";
	const body = JSON.stringify(continuation ? { ...op, inline_ui: true } : op);
	const post = (signal?: AbortSignal) => request<CommandReceipt>(`/api/sessions/${encodeURIComponent(sessionId)}/command`, {
		method: "POST",
		headers: { "content-type": "application/json" },
		body, signal,
	});
	return continuation && stillPending ? handoff(post, stillPending) : post();
}

/** The recorder's media types → a suffix for the uploaded part's filename.
    The server allowlist is the authority on what is accepted; this only keeps
    the multipart part named like what it contains (a nameless part makes the
    upstream's own decoder guesses worse). */
const RECORDING_FILENAME_SUFFIX: Record<string, string> = {
	"audio/mp4": "m4a",
	"audio/x-m4a": "m4a",
	"audio/webm": "webm",
	"audio/ogg": "ogg",
	"audio/mpeg": "mp3",
	"audio/wav": "wav",
	"audio/aac": "aac",
};

function recordingFilename(blob: Blob): string {
	const bare = blob.type.split(";", 1)[0]?.trim().toLowerCase() ?? "";
	return `dictation.${RECORDING_FILENAME_SUFFIX[bare] ?? "bin"}`;
}

/** POST one recorded clip to the daemon; the transcript is the answer.

    Multipart, so this does NOT ride the JSON `request()` helper — but it keeps
    the same 401 rule (`handleUnauthorized`) and the same error contract: the
    body's `error` becomes the `HttpError` message (413/422/402/503 carry the
    daemon's own actionable copy) and `code` its typed category. `path` is the
    token that ACTUALLY ran — the caller stores it as the send envelope's
    `input_path` and must not re-derive it from a cached capability.

    `signal` is for U5's cancel: the composer's status row aborts an in-flight
    transcription rather than only hiding the wait; a fetch aborted through it
    rejects with an AbortError, which the caller already treats as a discard.

    `client`/`sessionId` are DIAGNOSTIC fields, not routing: the daemon logs
    which surface a refusal happened on and which conversation it belonged to,
    so a report ("transcription failed") can be found in `mobile.log` and the
    request log's `reason` stops being blank. The daemon drops anything that is
    not its own session-id shape, so a value from an unexpected route is safe. */
export type SpeakerIsolationOutcome = {
	applied?: boolean;
	mode?: string;
	degraded?: boolean;
	outcome?: string;
	degraded_reason?: string;
};

export type TranscribeAudioResult = {
	text: string;
	provider: string;
	model: string | null;
	path: string;
	speaker_isolation?: SpeakerIsolationOutcome;
};

const DEGRADED_REASON_RE = /^[a-z0-9_]{1,64}$/i;

function parseSpeakerIsolation(raw: unknown): SpeakerIsolationOutcome | undefined {
	if (raw === undefined || raw === null) return undefined;
	if (typeof raw !== "object" || Array.isArray(raw)) {
		// Fail safe for auto-submit: malformed non-null isolation metadata is
		// treated as degraded so the composer forces user review before sending.
		return { degraded: true, outcome: "degraded_passthrough" };
	}
	const obj = raw as Record<string, unknown>;
	const applied = typeof obj.applied === "boolean" ? obj.applied : undefined;
	const mode = typeof obj.mode === "string" && obj.mode.trim() ? obj.mode.trim() : undefined;
	const outcome =
		typeof obj.outcome === "string" && obj.outcome.trim() ? obj.outcome.trim() : undefined;
	const degraded =
		typeof obj.degraded === "boolean"
			? obj.degraded
			: obj.degraded !== undefined
				? true
				: undefined;
	const rawReason = obj.degraded_reason;
	const degraded_reason =
		degraded === true && typeof rawReason === "string" && DEGRADED_REASON_RE.test(rawReason)
			? rawReason.toLowerCase()
			: undefined;
	const parsed: SpeakerIsolationOutcome = {};
	if (applied !== undefined) parsed.applied = applied;
	if (mode !== undefined) parsed.mode = mode;
	if (degraded !== undefined) parsed.degraded = degraded;
	if (outcome !== undefined) parsed.outcome = outcome;
	if (degraded_reason !== undefined) parsed.degraded_reason = degraded_reason;
	return parsed;
}

export function transcribeAudio(
	blob: Blob,
	options: { signal?: AbortSignal; sessionId?: string } = {},
): Promise<TranscribeAudioResult> {
	const form = new FormData();
	form.append("audio", blob, recordingFilename(blob));
	form.append("client", "web");
	if (options.sessionId) form.append("session_id", options.sessionId);
	// The daemon normalises this to an ISO-639-1 code before it reaches Radient
	// or the client rules; an unmapped tag (e.g. fil-PH -> fil) is omitted, not
	// guessed. English-only cleanup on a Tagalog take is the failure direction
	// the cleanup design refuses.
	const language = typeof navigator !== "undefined" ? navigator.language : "";
	if (language) form.append("language", language);
	return fetch("/api/transcribe", { method: "POST", body: form, signal: options.signal }).then(async (res) => {
		if (res.status === 401) {
			handleUnauthorized();
			throw new Error("unauthorized");
		}
		if (!res.ok) {
			let detail = `${res.status}`;
			let code = "";
			try {
				const body = (await res.json()) as { error?: string; code?: string };
				if (body.error) detail = body.error;
				if (typeof body.code === "string") code = body.code;
			} catch {
				/* A non-JSON error body carries no more than the status did. */
			}
			throw new HttpError(res.status, detail, code);
		}
		const body = (await res.json()) as {
			text?: unknown;
			provider?: unknown;
			model?: unknown;
			path?: unknown;
			speaker_isolation?: unknown;
		};
		const speaker_isolation = parseSpeakerIsolation(body.speaker_isolation);
		const parsed: TranscribeAudioResult = {
			text: typeof body.text === "string" ? body.text : "",
			provider: typeof body.provider === "string" ? body.provider : "",
			model: typeof body.model === "string" ? body.model : null,
			path: typeof body.path === "string" ? body.path : "",
		};
		if (speaker_isolation !== undefined) parsed.speaker_isolation = speaker_isolation;
		return parsed;
	});
}

export interface TranscriptionSessionCreateResponse {
	session_id: string;
	state?: string;
	status?: string;
	idempotent?: boolean;
	provider?: string;
	model?: string | null;
	vad_mode?: string;
	expires_at?: string;
}

export interface TranscriptionSessionChunkResponse {
	session_id?: string;
	chunk_index?: number;
	is_flush?: boolean;
	idempotent?: boolean;
	text?: string;
	skipped_silence?: boolean;
	silence_skipped_secs?: number;
	silence_skipped_secs_total?: number;
	total_silence_skipped_secs?: number;
	voiced_secs?: number;
	billed_secs?: number;
	cost_usd?: number;
	provider?: string;
	model?: string | null;
	path?: string;
}

export interface TranscriptionSessionCompleteResponse {
	session_id?: string;
	state?: string;
	status?: string;
	idempotent?: boolean;
	text?: string;
	full_text?: string;
	chunks?: Array<TranscriptionSessionChunkResponse & { is_flush?: boolean }>;
	silence_skipped_secs?: number;
	silence_skipped_secs_total?: number;
	total_silence_skipped_secs?: number;
	billed_secs?: number;
	billed_secs_total?: number;
	total_billed_secs?: number;
	cost_usd?: number;
	cost_usd_total?: number;
	provider?: string;
	model?: string | null;
	path?: string;
}

export interface TranscriptionSessionCancelResponse {
	session_id?: string;
	status?: string;
}

async function parseRelayJson<T>(res: Response): Promise<T> {
	if (res.status === 401) {
		handleUnauthorized();
		throw new Error("unauthorized");
	}
	if (!res.ok) {
		let detail = `${res.status}`;
		let code = "";
		let extras: Record<string, unknown> = {};
		try {
			const body = (await res.json()) as { error?: string; code?: string };
			if (body.error) detail = body.error;
			if (typeof body.code === "string") code = body.code;
			if (body && typeof body === "object") extras = body as Record<string, unknown>;
		} catch {
			/* A non-JSON error body carries no more than the status did. */
		}
		throw new HttpError(res.status, detail, code, extras);
	}
	return (await res.json()) as T;
}

/** Create a chunked long-form transcription session through the local relay proxy. */
export function createTranscriptionSession(
	options: {
		idempotencyKey?: string;
		language?: string;
		provider?: string;
		model?: string;
		vadMode?: string;
		cleanup?: string;
		sessionId?: string;
		signal?: AbortSignal;
	} = {},
): Promise<TranscriptionSessionCreateResponse> {
	const language =
		options.language ?? (typeof navigator !== "undefined" ? navigator.language : "");
	const payload: Record<string, unknown> = {};
	if (options.provider) payload.provider = options.provider;
	if (options.model) payload.model = options.model;
	if (language) payload.language = language;
	if (options.vadMode) payload.vad_mode = options.vadMode;
	if (options.cleanup) payload.cleanup = options.cleanup;
	if (options.idempotencyKey) payload.idempotency_key = options.idempotencyKey;
	if (options.sessionId) payload.session_id = options.sessionId;
	const headers: Record<string, string> = { "Content-Type": "application/json" };
	if (options.idempotencyKey) headers["Idempotency-Key"] = options.idempotencyKey;
	return fetch("/api/transcribe/sessions", {
		method: "POST",
		headers,
		body: JSON.stringify(payload),
		signal: options.signal,
	}).then((res) => parseRelayJson<TranscriptionSessionCreateResponse>(res));
}

/** Upload one complete container audio chunk to an active transcription session. */
export function appendTranscriptionSessionChunk(
	transcriptionSessionId: string,
	blob: Blob,
	options: {
		chunkIndex: number;
		idempotencyKey: string;
		chatSessionId?: string;
		signal?: AbortSignal;
	},
): Promise<TranscriptionSessionChunkResponse> {
	const form = new FormData();
	form.append("audio", blob, recordingFilename(blob));
	form.append("chunk_index", String(options.chunkIndex));
	form.append("idempotency_key", options.idempotencyKey);
	form.append("client", "web");
	if (options.chatSessionId) form.append("chat_session_id", options.chatSessionId);
	return fetch(
		`/api/transcribe/sessions/${encodeURIComponent(transcriptionSessionId)}/chunks`,
		{
			method: "POST",
			body: form,
			signal: options.signal,
		},
	).then((res) => parseRelayJson<TranscriptionSessionChunkResponse>(res));
}

/** Finalize a transcription session and flush any trailing buffered speech. */
export function completeTranscriptionSession(
	transcriptionSessionId: string,
	options: { chatSessionId?: string; signal?: AbortSignal } = {},
): Promise<TranscriptionSessionCompleteResponse> {
	const query = options.chatSessionId
		? `?chat_session_id=${encodeURIComponent(options.chatSessionId)}`
		: "";
	return fetch(
		`/api/transcribe/sessions/${encodeURIComponent(transcriptionSessionId)}/complete${query}`,
		{
			method: "POST",
			signal: options.signal,
		},
	).then((res) => parseRelayJson<TranscriptionSessionCompleteResponse>(res));
}

/** Cancel a transcription session and release server-side buffers. */
export function cancelTranscriptionSession(
	transcriptionSessionId: string,
	options: { signal?: AbortSignal } = {},
): Promise<TranscriptionSessionCancelResponse> {
	return fetch(`/api/transcribe/sessions/${encodeURIComponent(transcriptionSessionId)}`, {
		method: "DELETE",
		signal: options.signal,
	}).then((res) => parseRelayJson<TranscriptionSessionCancelResponse>(res));
}

/** A command frame, plus the proof fields a paired phone adds to it.

    `operator_sig`/`operator_key_id`/`operator_cert` are SIGNATURE material the
    runtime checks against its pinned operator key, not the machine-held
    `operator_cap` (which the relay drops from any HTTP body, always). The two are
    different classes: a capability is proof material this machine can mint and a
    body carrying one can only be a forgery, while a signature is unforgeable and
    its challenge is single-use, so the relay carries it. */
export type SignedCommand = CommandOp & {
	operator_sig?: string;
	operator_key_id?: string;
	operator_cert?: string;
};

export function sendCommandWithProof(
	sessionId: string,
	op: SignedCommand,
): Promise<CommandReceipt> {
	return request(`/api/sessions/${encodeURIComponent(sessionId)}/command`, {
		method: "POST",
		headers: { "content-type": "application/json" },
		body: JSON.stringify(op),
	});
}

/** Ask the runtime to mint a per-action challenge for THIS session's connection.

    The relay forwards one ordinary frame and hands back the challenge; the phone
    signs it. A challenge is worth exactly one signature, so holding one lets
    nobody sign — and the signature is the only thing that ever carries authority
    here. `action` chooses what the signature will be accepted FOR, and the runtime
    derives the same field from the frame it is deciding, so a signature minted for
    one action cannot be presented as the other. */
export function requestOperatorChallenge(
	sessionId: string,
	/** `answer` is a queued ask's challenge (`request_id` = the ask id): its own
	    action word, so a signature minted for an answer can never approve a tool
	    call, and vice versa. */
	input: { action: "loosen" | "approve" | "answer"; request_id?: string },
): Promise<{
	challenge: string;
	expires_s: number;
	session_id: string;
	action: string;
	request_id: string;
}> {
	return request(`/api/sessions/${encodeURIComponent(sessionId)}/operator/challenge`, {
		method: "POST",
		headers: { "content-type": "application/json" },
		body: JSON.stringify({ request_id: "", ...input }),
	});
}

/** Claim a pairing code with this device's PUBLIC key. The private half never
    leaves the phone, so there is no field here for it. */
export function claimPairingCode(input: {
	code: string;
	spki: string;
	name: string;
}): Promise<{ ok: boolean; device_id: string }> {
	return request("/api/pair", {
		method: "POST",
		headers: { "content-type": "application/json" },
		body: JSON.stringify(input),
	});
}

/** Whether the operator has approved a claimed code yet, and the certificate they
    signed. The certificate is minted on the MACHINE by the operator's gesture, so
    this is the only way the phone ever learns the string it must present. */
export function pairingStatus(deviceId: string): Promise<{
	paired: boolean;
	device_id: string;
	certificate?: string;
	operator_key_id?: string;
	scope?: string[];
	exp?: number;
	name?: string;
	/** Whether the MACHINE can verify this device's signatures yet — see
	    `GateSheet`/`PairScreen`: false between `lop operator init` and
	    `lop operator install`, which is the state the old success box lied about. */
	authority_ready?: boolean;
	/** The installed operator key's public point (base64url SPKI) that signed
	    `certificate`, so the phone could verify its own certificate rather than
	    trust this answer. Empty when the installed anchor is not the signer (a
	    superseded or missing anchor). Not read by the phone yet. */
	operator_spki?: string;
}> {
	return request(`/api/pair/${encodeURIComponent(deviceId)}`);
}

// ---------------------------------------------------------------------------
// Terminal-free pairing (design v2 §2.2, A1): availability → claim → file →
// status → certificate. The routes sit behind the same relay gate as the rest of
// this module; every refusal is keyed on its `code` (see `HttpError.body` for the
// extras), never on the English `error` sentence.
// ---------------------------------------------------------------------------

export type PairAvailability = {
	available: boolean;
	reason: "ok" | "no_operator_authority" | "unsupported" | string;
};

/** Whether the computer can approve a phone right now. A 404 here means a daemon
    from before terminal-free pairing; the caller treats it as `unsupported`. */
export function pairAvailability(): Promise<PairAvailability> {
	return request("/api/pair/availability");
}

/** Step 1 (claim): the phone's public point plus `commit = sha256(np)`. The
    computer answers with ITS nonce before the phone reveals its own, which is
    what stops a relay from steering the six digits. */
export function pairClaim(input: { spki: string; commit: string }): Promise<{
	nd: string;
	computer_id_pub: string;
	anchor?: string;
	expires_at?: number;
}> {
	return request("/api/pair/request", {
		method: "POST",
		headers: { "content-type": "application/json" },
		body: JSON.stringify(input),
	});
}

/** The filed request record, as far as the phone reads it. */
export type PairRecord = {
	approval_id: string;
	request_id: string;
	state: string;
	expires_at?: number;
	device?: { device_id?: string };
	what?: {
		pair_phone?: {
			via?: { route?: string; account?: string; attested?: string };
			computer_id_pub?: string;
		};
	};
};

/** Step 2 (reveal + file). Idempotent for the same body, so a retry after a
    dropped response gets the same record back rather than a second request. */
export function pairFile(input: {
	request_id: string;
	spki: string;
	commit: string;
	np: string;
	name: string;
	platform: "web";
}): Promise<PairRecord> {
	return request("/api/pair/request", {
		method: "POST",
		headers: { "content-type": "application/json" },
		body: JSON.stringify(input),
	});
}

export type PairReason =
	| "waiting"
	| "signing"
	| "admin_prompt_open"
	| "failed_retryable"
	| "strikes_exhausted"
	| "denied_by_user"
	| "withdrawn"
	| "expired"
	| "paired";

export type PairRequestStatus = {
	state: string;
	reason: PairReason | string;
	mode?: "confirm" | "code";
	device_id?: string;
	expires_at?: number;
};

export function pairRequestStatus(requestId: string): Promise<PairRequestStatus> {
	return request(`/api/pair/request/${encodeURIComponent(requestId)}`);
}

/** Cancel the phone's own request. `sig` is the device key's DER signature (hex)
    over `"lop-pair-withdraw-v1" ‖ request_id`, so a relay cannot cancel a request
    it merely observed. */
export function pairWithdraw(requestId: string, sig: string): Promise<{ state: string }> {
	return request(`/api/pair/request/${encodeURIComponent(requestId)}/withdraw`, {
		method: "POST",
		headers: { "content-type": "application/json" },
		body: JSON.stringify({ sig }),
	});
}

/** URL for one image attachment on a user turn. The bytes are served lazily
    from the transcript (never carried in the projection), keyed by the entry
    id plus the image-only index the ref emitted. Same-origin, cacheable and
    immutable — a message's attachments never change — so an <img src> can use
    it directly. */
export function imageUrl(sessionId: string, entryId: string, index: number): string {
	const q = new URLSearchParams({ entry: entryId, i: String(index) });
	return `/api/sessions/${encodeURIComponent(sessionId)}/image?${q}`;
}

/** Local `image_grid` tile's bytes on the relay. Same-origin session-cookie auth
 *  (like `imageUrl`), URL-encoded once via URLSearchParams; the relay revalidates
 *  with ETag on every load because an agent can overwrite a cited file in place. */
export function inlineImageUrl(sessionId: string, src: string): string {
	const q = new URLSearchParams({ path: src });
	return `/api/sessions/${encodeURIComponent(sessionId)}/inline-image?${q}`;
}

/** One attachment artifact's bytes, keyed by the entry id plus the
    kind-scoped index the ref emitted. The one RANGE-CAPABLE data route:
    phone Safari will not play a <video> that arrives as a full-body 200, so
    the server answers byte-Range requests with 206 + Content-Range. Same
    content key as `imageUrl` (a message uuid plus the family index), so the
    same immutable caching applies. */
export function attachmentUrl(
	sessionId: string,
	entryId: string,
	index: number,
	kind: "image" | "video",
): string {
	const q = new URLSearchParams({ entry: entryId, i: String(index), kind });
	return `/api/sessions/${encodeURIComponent(sessionId)}/attachment?${q}`;
}

/** One supplement sound's bytes, keyed by the beat's own
    `sounds[].attachment` digest. A separate route from `attachmentUrl` on
    purpose: a turn's generated sound is a supplement artifact with no message
    block to index, so `(entry, kind, i)` cannot address it. Range-capable — the
    player's media element needs 206s — and the digest is the cache key. */
export function soundUrl(sessionId: string, digest: string): string {
	const q = new URLSearchParams({ digest });
	return `/api/sessions/${encodeURIComponent(sessionId)}/sound?${q}`;
}

/** The waveform sidecar for one supplement sound, keyed by the same digest.
    404 (never fabricated zeros) means "draw the flat scrubber". */
export function soundWaveformUrl(sessionId: string, digest: string): string {
	const q = new URLSearchParams({ digest });
	return `/api/sessions/${encodeURIComponent(sessionId)}/waveform?${q}`;
}

/* ---- turn supplements ("Highlights", memo §2.7) --------------------------- */

/** The component document route: `{html}` assembled server-side; the bytes
    NEVER load as a document from this URL — the block mounts them as a
    sandboxed `data:` frame instead, so nothing navigates a browsing context
    to the relay route (memo §4.1's relay row). */
export function getSupplementDocument(
	sessionId: string,
	digest: string,
): Promise<{ html: string }> {
	return request(
		`/api/sessions/${encodeURIComponent(sessionId)}/supplements/${encodeURIComponent(digest)}/document`,
	);
}

/** The file-callout route, addressed by the ROW'S OWN index — there is no
    path parameter by design, so this can only ask for a file the row already
    recorded. Bytes are fetched (never navigated to): the caller renders them
    in-app, and `Content-Disposition: attachment` on every non-image class
    means a navigation would download, not display, anyway. */
export function supplementFileUrl(sessionId: string, job: string, index: number): string {
	const q = new URLSearchParams({ i: String(index) });
	return `/api/sessions/${encodeURIComponent(sessionId)}/supplements/${encodeURIComponent(job)}/file?${q}`;
}

/** Fetch one callout's bytes. NOT the JSON helper: the success body is the
    file itself and the type is the response header's. The failure contract is
    the same one every transport in this module keeps — the 401 rule, and the
    daemon's own `error` sentence as the `HttpError` message (404 "no such
    file" covers a denylisted path and an out-of-range index alike by design;
    409 names a cold session's cwd-relative file; 413 a file over the preview
    cap). */
export function getSupplementFile(
	sessionId: string,
	job: string,
	index: number,
): Promise<{ blob: Blob; mime: string }> {
	return fetch(supplementFileUrl(sessionId, job, index), {
		credentials: "same-origin",
	}).then(async (res) => {
		if (res.status === 401) {
			handleUnauthorized();
			throw new Error("unauthorized");
		}
		if (!res.ok) {
			let detail = `${res.status}`;
			let code = "";
			try {
				const body = (await res.json()) as { error?: string; code?: string };
				if (body.error) detail = body.error;
				if (typeof body.code === "string") code = body.code;
			} catch {
				/* A non-JSON error body carries no more than the status did. */
			}
			throw new HttpError(res.status, detail, code);
		}
		return {
			blob: await res.blob(),
			mime: res.headers.get("content-type") ?? "",
		};
	});
}

/** The three supplement control ops, over the session command route the whole
    surface already mutates through (see `CommandOp`'s supplement family). The
    runtime's receipt travels in the answer's `detail` verbatim. */
export function supplementCancel(
	sessionId: string,
	anchor: string,
	job: string,
): Promise<CommandReceipt> {
	return sendCommand(sessionId, { op: "supplement_cancel", anchor, job });
}

export function supplementSteer(
	sessionId: string,
	anchor: string,
	job: string,
	text: string,
): Promise<CommandReceipt> {
	return sendCommand(sessionId, { op: "supplement_steer", anchor, job, text });
}

export function supplementRestart(
	sessionId: string,
	anchor: string,
	job: string,
): Promise<CommandReceipt> {
	return sendCommand(sessionId, { op: "supplement_restart", anchor, job });
}

/** The admitted body (or held/refused/pending state) behind one inbound Team
    Bridge card, keyed by the transcript row the phone already reads (design
    §4; `lib/bridge-card-body.ts` parses it). Ask only when the relay advertises
    `features.team_bridge_card_body`. The route answers `private, no-store` and
    this client keeps no copy either: a revoked body must disappear on the
    next read. */
export function getBridgeCardBody(sessionId: string, entryId: string, signal?: AbortSignal): Promise<unknown> {
	return request(
		`/api/sessions/${encodeURIComponent(sessionId)}/bridge-cards/${encodeURIComponent(entryId)}/body`,
		{ signal, cache: "no-store" },
	);
}

/** The full `details` payload of one transcript row the compact seed's
    `?details=lazy` stripped (`GET /api/sessions/{id}/entries/{entry}/details`,
    `capabilities.lazy_tool_details`). The route matches both the live row id
    (`tc-<call>`) and the durable one (`<msg>:<call>`); a 404 means neither the
    live tail nor the durable fold holds the row. */
export function getEntryDetails(
	sessionId: string,
	entryId: string,
	signal?: AbortSignal,
): Promise<{ entry_id?: string; details?: unknown }> {
	return request(`/api/sessions/${encodeURIComponent(sessionId)}/entries/${encodeURIComponent(entryId)}/details`, {
		signal,
	});
}

/** Older transcript entries for lazy loading. ``before`` is the id of the
    oldest entry the client already has; the daemon returns the page
    immediately older than it (chronological within the page) plus whether
    more history exists beyond. */
export interface TranscriptPage {
	entries: TranscriptEntry[];
	has_more: boolean;
	inline_ui?: InlineUiMessages;
}

export interface HistoryOptions {
	signal?: AbortSignal;
	/** Ask for `?details=lazy` (``capabilities.lazy_tool_details``): settled tool
	 *  rows arrive with their expand payload stripped and stamped
	 *  `details_lazy: true`, fetched on demand through `getEntryDetails`. An
	 *  older relay ignores the parameter and answers today's full page. */
	detailsLazy?: boolean;
}

export async function getHistory(
	sessionId: string,
	before: string | null,
	limit = 80,
	options: HistoryOptions = {},
): Promise<TranscriptPage> {
	const { signal, detailsLazy } = options;
	const q = new URLSearchParams({ limit: String(limit) });
	if (before) q.set("before", before);
	q.set("inline_ui", "1");
	q.set("inline_ui_image_grid", "1");
	if (detailsLazy) q.set("details", "lazy");
	const { inline_ui, ...page } = await request<Omit<TranscriptPage, "inline_ui"> & { inline_ui?: unknown }>(
		`/api/sessions/${encodeURIComponent(sessionId)}/history?${q}`,
		signal ? { signal } : undefined,
	);
	const messages = inline_ui !== undefined && Array.isArray(page.entries)
		? readInlineUiMessages(inline_ui, page.entries) : undefined;
	return messages ? { ...page, inline_ui: messages } : page;
}

export function getSubagentDetail(
	sessionId: string,
	jobId: string,
	signal?: AbortSignal,
): Promise<SubagentDetail> {
	return request(
		`/api/sessions/${encodeURIComponent(sessionId)}/agents/${encodeURIComponent(jobId)}`,
		{ signal },
	);
}

/** Child history has its own lineage-checked endpoint. Reusing the root route
    here was the paging bug: once a child scrolled above its live tail, root
    user/tool rows appeared inside the child's conversation. */
export function getSubagentHistory(
	sessionId: string,
	jobId: string,
	before: string | null,
	limit = 80,
	signal?: AbortSignal,
): Promise<{ entries: TranscriptEntry[]; has_more: boolean }> {
	const q = new URLSearchParams({ limit: String(limit) });
	if (before) q.set("before", before);
	return request(
		`/api/sessions/${encodeURIComponent(sessionId)}/agents/${encodeURIComponent(jobId)}/history?${q}`,
		{ signal },
	);
}

/* ---- projects ----------------------------------------------------------- */

/** The listing — every project as a summary, in the daemon's board order
    (status rank, then freshest). The Projects sheet's list and its
grouped board render this one array; neither re-sorts it. */
export function getProjects(): Promise<{ projects: ProjectSummary[] }> {
	return request("/api/projects");
}

/** One project plus its linked sessions — the detail sheet's read. */
export function getProject(
	key: string,
	signal?: AbortSignal,
): Promise<{ project: ProjectView; links: ProjectLinkedSession[] }> {
	return request(`/api/projects/${encodeURIComponent(key)}`, { signal });
}

/** Create one project. It starts UNLINKED by design (the desktop create body
    carries no sessions either): linking a session is a deliberate act, never
    a side effect of creating a row.

    The body is the desktop route's own create vocabulary
    (``ProjectCreate``): ``description``, ``status`` and ``tags`` are the four
    keys the daemon accepts beyond the name, and every one of them is optional
    — an absent key is a field the daemon leaves at its default, not one the
    client has to spell out. ``status`` defaults server-side to ``active``.

    The response is a SUMMARY, not a full view: a create has no milestones,
    no links and no history yet, so the caller that wants the view re-reads it.
    A refusal carries the daemon's sentence in ``error`` and a machine ``code``
    (``project_name_exists`` for a taken name — case-insensitively — and
    ``project_invalid`` for a name or tag the store's grammar refuses). */
export function createProject(input: {
	name: string;
	description?: string;
	status?: string;
	tags?: string[];
}): Promise<{ ok: boolean; project: ProjectSummary }> {
	return request("/api/projects", {
		method: "POST",
		headers: { "content-type": "application/json" },
		body: JSON.stringify(input),
	});
}

/** Partially edit one project. ONLY the keys carried are touched — the
    daemon forwards ``model_fields_set`` into the store, so an omitted key
    keeps its stored value while an explicit ``""`` CLEARS a date.

    THE ESTIMATE IS THE EXCEPTION, and it is the store's rule rather than this
    client's: ``update_project``'s apply arm is ``if "estimate" in supplied
    and fields.estimate is not None``, so an explicit ``null`` is a silent
    NO-OP that leaves the stored number in place (measured against the real
    daemon — a ``null`` estimate came back as ``3.0``). A caller that wants to
    leave an estimate alone must therefore OMIT the key; one that wants to
    clear it has no request at all. (An earlier revision of this comment
    claimed ``null`` cleared it, which was exactly the sort of unverified
    claim this file should not carry.)

    The tri-state is the whole reason the caller builds the body rather than
    posting a whole record: a form that re-sent every field it rendered would
    have to guess the ones it never loaded (``owner``, ``team``, ``progress``)
    and would clear them as a side effect of an edit that had nothing to do
    with them. */
export function patchProject(
	key: string,
	input: {
		name?: string;
		description?: string;
		status?: string;
		tags?: string[];
		start_date?: string;
		target_date?: string;
		estimate?: number | null;
		estimate_unit?: string;
	},
): Promise<{ ok: boolean; project: ProjectSummary }> {
	return request(`/api/projects/${encodeURIComponent(key)}`, {
		method: "PATCH",
		headers: { "content-type": "application/json" },
		body: JSON.stringify(input),
	});
}

/** Link one session to one project. The response is a SUMMARY (the write's
    own answer, the same shape every link mutation returns), so a caller
    showing the composed view re-reads it rather than patching one field of a
    document this route never returned. */
export function linkProjectSession(
	key: string,
	sessionId: string,
): Promise<{ ok: boolean; project: ProjectSummary }> {
	return request(`/api/projects/${encodeURIComponent(key)}/links`, {
		method: "POST",
		headers: { "content-type": "application/json" },
		body: JSON.stringify({ session_id: sessionId }),
	});
}

/** Unlink one session. The id travels in the path — the route carries no body
    — and the session id is percent-encoded because a hand-typed id is the one
    place a caller could hand one through with a character the path forbids. */
export function unlinkProjectSession(
	key: string,
	sessionId: string,
): Promise<{ ok: boolean; project: ProjectSummary }> {
	return request(
		`/api/projects/${encodeURIComponent(key)}/links/${encodeURIComponent(sessionId)}`,
		{ method: "DELETE" },
	);
}

/** Delete one project. The confirmation the daemon requires is the NAME it
    showed the reader — this call takes it from the same row the sheet rendered
    rather than reconstructing it, so a renamed project can never be deleted by
    a stale button. */
export function deleteProject(key: string, confirm: string): Promise<{ ok: boolean; deleted: boolean }> {
	return request(`/api/projects/${encodeURIComponent(key)}`, {
		method: "DELETE",
		headers: { "content-type": "application/json" },
		body: JSON.stringify({ confirm }),
	});
}

/** Add-or-update one milestone by name. ``completed`` is the detail sheet's
    toggle (true stamps today, false clears it); ``target_date: ""`` clears a
    date. Answered with the whole project view, so the sheet re-renders from
    the store's own answer rather than a local guess at what changed. */
export function setProjectMilestone(
	key: string,
	input: { name: string; target_date?: string; completed?: boolean },
): Promise<{ ok: boolean; project: ProjectView }> {
	return request(`/api/projects/${encodeURIComponent(key)}/milestones`, {
		method: "POST",
		headers: { "content-type": "application/json" },
		body: JSON.stringify(input),
	});
}

/** Remove one milestone by name (case-insensitively, the same key the
    add-or-update route uses). Answered with the whole project view, so a
    caller renders the store's own list rather than a locally filtered one.

    THE NAME TRAVELS IN THE PATH, and the route upstream is ``{name:str}``
    (``[^/]+``), so a name containing a slash can never be addressed here —
    measured: ``DELETE …/milestones/ship%2Fv2`` answers 404, even though the
    same name was accepted on create. Percent-encoding is not the defect and
    cannot fix it (the segment is decoded before routing). A caller must not
    create such a name, and must refuse the removal with that explanation
    rather than sending a request that cannot match. */
export function removeProjectMilestone(
	key: string,
	name: string,
): Promise<{ ok: boolean; project: ProjectView }> {
	return request(
		`/api/projects/${encodeURIComponent(key)}/milestones/${encodeURIComponent(name)}`,
		{ method: "DELETE" },
	);
}

/* ---------------------------------------------------------------------------
 * Library
 *
 * Every call is the relay's own `/api/library*`; ids are opaque `la_` values and
 * no caller can name a path. `bytes`/`thumb` are URLs rather than fetch wrappers
 * because the media elements and a download anchor need the URL itself.
 * ------------------------------------------------------------------------- */

export type LibraryQuery = {
	q?: string;
	categories?: string[];
	kinds?: string[];
	origin_groups?: string[];
	origins?: string[];
	tag?: string;
	tag_mode?: "all" | "any";
	highlighted?: boolean;
	organized?: boolean;
	favorite?: boolean;
	session?: string;
	sort?: "recent" | "name" | "kind" | "size" | "created" | "modified" | "organized";
	order?: "asc" | "desc";
	limit?: number;
	cursor?: string;
};

function libraryParams(query: LibraryQuery): string {
	const params = new URLSearchParams();
	for (const [key, value] of Object.entries(query)) {
		if (value === undefined || value === null || value === "") continue;
		if (Array.isArray(value)) {
			if (value.length) params.set(key, value.join(","));
			continue;
		}
		params.set(key, String(value));
	}
	return params.toString();
}

export function getLibrary(query: LibraryQuery = {}): Promise<LibraryListing> {
	const encoded = libraryParams(query);
	return request(`/api/library/assets${encoded ? `?${encoded}` : ""}`);
}

export function getLibraryAsset(assetId: string): Promise<LibraryAsset> {
	return request(`/api/library/assets/${encodeURIComponent(assetId)}`);
}

export function patchLibraryAsset(
	assetId: string,
	fields: Partial<Pick<LibraryAsset, "name" | "description" | "favorite" | "locked" | "archived">>,
): Promise<LibraryAsset> {
	return request(`/api/library/assets/${encodeURIComponent(assetId)}`, {
		method: "PATCH",
		headers: { "content-type": "application/json" },
		body: JSON.stringify(fields),
	});
}

export function getLibraryTags(): Promise<{ tags: LibraryTag[] }> {
	return request("/api/library/tags");
}

export function createLibraryTag(
	name: string,
	category = "custom",
): Promise<{ tag: LibraryTag }> {
	return request("/api/library/tags", {
		method: "POST",
		headers: { "content-type": "application/json" },
		body: JSON.stringify({ name, category }),
	});
}

export function renameLibraryTag(tagId: string, name: string): Promise<{ tag: LibraryTag }> {
	return request(`/api/library/tags/${encodeURIComponent(tagId)}`, {
		method: "PATCH",
		headers: { "content-type": "application/json" },
		body: JSON.stringify({ name }),
	});
}

export function mergeLibraryTag(tagId: string, into: string): Promise<{ tag: LibraryTag }> {
	return request(`/api/library/tags/${encodeURIComponent(tagId)}/merge`, {
		method: "POST",
		headers: { "content-type": "application/json" },
		body: JSON.stringify({ into }),
	});
}

export function setLibraryTags(
	assetId: string,
	tagIds: string[],
	primary?: string | null,
): Promise<LibraryAsset> {
	/* `primary` is OMITTED unless the caller states one. The relay (like the
	   desktop store) reads a present null as "clear the primary", so a metadata
	   save that only renamed a file must not send one — it silently dropped the
	   tag the reader had chosen elsewhere (review R-3). Passing an explicit
	   null still clears, for a caller that means it. */
	const body: { tags: string[]; primary?: string | null } = { tags: tagIds };
	if (primary !== undefined) body.primary = primary;
	return request(`/api/library/assets/${encodeURIComponent(assetId)}/tags`, {
		method: "PUT",
		headers: { "content-type": "application/json" },
		body: JSON.stringify(body),
	});
}

export function linkLibraryChat(
	assetId: string,
	sessionId: string,
): Promise<{ chat: LibraryChatLink }> {
	return request(`/api/library/assets/${encodeURIComponent(assetId)}/chat`, {
		method: "PUT",
		headers: { "content-type": "application/json" },
		body: JSON.stringify({ session_id: sessionId }),
	});
}

/** The preview URL for one asset. `download` flips the relay's disposition. */
export function libraryBytesUrl(assetId: string, download = false): string {
	const suffix = download ? "?download=1" : "";
	return `/api/library/assets/${encodeURIComponent(assetId)}/content${suffix}`;
}

export function libraryThumbUrl(assetId: string, width = 480): string {
	return `/api/library/assets/${encodeURIComponent(assetId)}/thumbnail?w=${width}`;
}

/** One audio asset's waveform payload (`no-store`). A 404 is the honest
    no-waveform state, which the player draws as a flat scrubber. */
export function libraryWaveformUrl(assetId: string): string {
	return `/api/library/assets/${encodeURIComponent(assetId)}/waveform`;
}

/* ------------------------------------------------------------------ */
/* Notifications inbox (#2939's relay routes, contract §5.4)            */
/* ------------------------------------------------------------------ */

/** One reel page. `through_seq` pins later pages to the FIRST page's
    `high_water`, so a bulk write over every loaded page names one consistent
    read rather than a moving one. */
export function getNotifications(query: {
	state: "unread" | "all";
	cursor?: string;
	through_seq?: number;
	/** Narrow to one conversation (the by-session dismiss reads its own set). */
	session_id?: string;
	limit?: number;
}): Promise<NotificationsPage> {
	const params = new URLSearchParams({ state: query.state });
	if (query.session_id) params.set("session_id", query.session_id);
	if (query.limit !== undefined) params.set("limit", String(query.limit));
	if (query.cursor) params.set("cursor", query.cursor);
	if (query.through_seq !== undefined) params.set("through_seq", String(query.through_seq));
	return request(`/api/notifications?${params.toString()}`);
}

export function getNotification(itemId: string): Promise<NotificationDetail> {
	return request(`/api/notifications/${encodeURIComponent(itemId)}`);
}

/** Typed inbox Open and every older page use the receipt, not a generic session ID. */
export function getNotificationHistory(itemId: string, before: string | undefined, signal: AbortSignal): Promise<TranscriptPage> {
	const path = `/api/notifications/${encodeURIComponent(itemId)}/history`;
	return request(before ? `${path}?${new URLSearchParams({ before })}` : path, { signal });
}

/** The ONE write door, token-bound (contract §5.2). Exactly one target:
    `ids` (each `{id, revision}` the reader rendered), or `session_id` +
    `through_seq` + `observed`, or `all` + `through_seq` + `observed`. A bulk
    write never discovers rows itself: an item published after the read is
    not in `observed` and is left untouched (the late-arrival rule). */
export type NotificationsPatchBody =
	| { op: "read" | "unread" | "dismiss" | "undismiss"; ids: NotificationToken[] }
	| { op: "read" | "dismiss"; session_id: string; through_seq: number; observed: NotificationToken[] }
	| { op: "read" | "dismiss"; all: true; through_seq: number; observed: NotificationToken[] };

export function patchNotifications(body: NotificationsPatchBody): Promise<NotificationsReceipt> {
	return request("/api/notifications", {
		method: "PATCH",
		headers: { "content-type": "application/json" },
		body: JSON.stringify(body),
	});
}
