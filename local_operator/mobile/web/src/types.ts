import type { InlineUiMessages } from "./inline-ui-parts";
import type { SettingsResultWire } from "./lib/settings-defer";
import type { SupplementBeat } from "./lib/supplement";

/**
 * Wire types for the mobile control plane.
 *
 * These mirror `local_operator/mobile/types.py` field-for-field: the daemon
 * serialises its dataclasses with `asdict`, so every field has a default and
 * always appears on the wire. The projection is a FULL snapshot on every push
 * (repaint, not deltas) — the client never merges.
 */

export type EntryKind =
	| "user"
	| "assistant"
	| "tool"
	| "notice"
	| "steer"
	| "compaction"
	| "parent_message"
	| "subagent_message"
	// An inbound message from another local lop session (`lop send`). Rendered
	// as a distinct cross-session card, never as the user's own turn.
	| "peer_message"
	// The model's own PRIVATE reasoning, streamed while it thinks. Transient by
	// construction: it never joins the durable transcript, so the row is gone
	// after the next sync, and it is never the assistant's answer. Listed here
	// because this union mirrors `local_operator/mobile/types.py` field-for-field
	// -- the client renders it through its unknown-kind path today, which is what
	// it rendered before the runtime emitted reasoning at all.
	| "reasoning"
	// A queued ask SETTLING (design docs/design/ask-nonblocking.md §4): one row
	// per answer/late answer/decline and one for the deadline that passed. Here
	// for the same mirror rule as `reasoning`; the ask sheet itself lands with
	// PR D, and an unrendered kind is a row the transcript skips rather than
	// crashes on (its unknown-kind path returns null).
	| "ask_response"
	| "ask_timeout";

export type ToolState =
	| "composing"
	/* Announced and finished being written, waiting for its turn to execute. The
	   producer's terminal dictation frame sets it; `composing` would claim the
	   model is still writing a call it finished minutes ago, and `running` would
	   claim execution nothing has started. */
	| "queued"
	| "running"
	| "done"
	| "failed"
	| "interrupted";

export type TodoStatus = "pending" | "done" | "blocked" | "dropped";

export type SubagentStatus =
	| "running"
	| "completed"
	| "failed"
	| "cancelled"
	| "parked"
	/** Waiting for a free slot in the parent's capacity. NOT running: a parked
	    child spends nothing, and the roster header counts the running lane. */
	| "queued";

export interface ProviderRecoveryDetails {
	switch_model: boolean;
	kind?: string;
	provider?: string;
}

export interface TranscriptEntryDetails {
	/** Older non-peer receipts carried this positive custom-type marker here. */
	custom_kind?: string;
	/** Owner-certified display context, never trusted without projection negotiation. */
	peer_cycle?: unknown;
	held?: boolean;
	/* The fold serializes these in the shape the tool produced, NOT always
	   strings: args rides through as a dict ({path, old_text, …}), diff as
	   a list of unified-diff lines. Callers must normalize (see toLines in
	   tool-row.tsx) — treating them as strings and calling .split() throws,
	   which unmounts the whole tree and reads as "tap → blank screen". */
	args?: string | Record<string, unknown>;
	/** Capped audit preview rather than an exact todo selector. */
	todo_phase_truncated?: boolean;
	output?: string;
	diff?: string | string[];
	partial?: string;
	/* Sender identity on a `peer_message` entry (`lop send`): pid /
	   conversation_name / model_label / session_id / cwd, all advisory. Rides
	   through the fold's `details` so the card can label who reached in. */
	sender?: PeerSender;
	/* Validated display receipt projected onto an inbound `team_bridge_message`
	   notice (`projected_display_receipt`). */
	bridge_receipt?: BridgeDisplayReceipt;
	/* Material family discriminator (e.g. `"music"` / `"video"` on media job receipts). */
	material?: string;
	/* Bounded job_result and detached media job facts. */
	job_status?: "completed" | "failed" | "cancelled" | "paused";
	media_result?: boolean;
	job_held?: boolean;
	job?: string;
	content_type?: string;
	stage?: string;
	state?: string;
	watcher_job_id?: string;
	digest?: string;
	digests?: string[];
	duration_s?: number;
	cost_usd?: number;
	estimated_cost_usd?: number;
	billing_basis?: string;
	__fault?: string;
	tracks?: unknown[];
	/* Monitor lifecycle alert kind (`"disabled" | "stalled" | "blind"`) and display name. */
	kind?: string;
	name?: string;
	/* Optional hub receipt facts. A requested agent reply is not operator
	   attention and cannot establish an outstanding-reply state. */
	body?: string;
	direction?: string;
	label?: string;
	job_id?: string;
	actor?: string;
	expects_reply?: boolean;
	steer?: boolean;
	/* Severity ink for a `notice` row, mirroring the TUI's NoticeBlock kind.
	   A refusal, a failed turn and a failed compaction are `error`; an
	   unattended gate timeout and a declined compaction are `warning`.
	   Absent means the quiet default — most notices are receipts nobody has
	   to read, and tinting those would spend the loudest ink in the palette
	   on routine chrome. */
	severity?: "info" | "warning" | "error";
	/** Structured recovery metadata for provider/model failure notices. */
	provider_recovery?: ProviderRecoveryDetails;
	/** Nonterminal handoff notice requiring operator action while a tool runs. */
	attention?: "user_action";
	/** Linked running tool call id for a transient `attention: "user_action"` notice. */
	tool_call_id?: string;
	/* A wake delivery, which the TUI gives its own affordance. Carried so
	   the phone can tell a wake receipt from an arbitrary notice rather
	   than flattening both into the same grey line. */
	notice_kind?: "wake";
	/** Length of the Wake headline in Unicode code points in the legacy notice text. */
	wake_headline_chars?: number;
	/* Bang-mode (`! cmd`): the user ran this command themselves, so its card
	   opens EXPANDED — they are waiting to read the output, not to be told a
	   command they typed has finished. Mirrors the TUI's ToolCard user_run. */
	user_run?: boolean;
	/* A queued ask SETTLING (design §4): the `ask_response` row carries the
	   structured Q&A the model's text was built from, so the response card
	   renders questions and answers rather than parsing a sentence. `answers`
	   holds a secret answer as the KEY the runtime stored, never a value. */
	ask_id?: string;
	status?: "answered" | "late" | "declined" | "timed_out";
	/* A timeout needs only display-safe prose; a response still carries the
	   full question for answer pairing. PendingAsk has its own full contract. */
	questions?: (Pick<AskQuestion, "question"> & Partial<AskQuestion>)[];
	answers?: Record<string, string[]>;
	at?: number;
	/* The row's own text, as the producer wrote it. For an `ask_timeout` this is
	   the notice the MODEL was given (it quotes the questions, or names a secret
	   ask's key and never its prompt); for an `ask_response` it is the injected
	   response text. The phone shows it as such rather than paraphrasing it. */
	text?: string;
	/* The `ask_timeout` row's own facts: how long the ask waited, whether it
	   was urgent (which changes what the model was told to do, not what the user
	   reads), and whether the deadline elapsed while the runtime was stopped.
	   `text` is the notice verbatim for both kinds. */
	waited_s?: number;
	urgent?: boolean;
	lapsed_while_stopped?: boolean;
	/* A `bridge` (Team Bridge) tool row's facts, composed server-side by the
	   shared `harness/rows.py::bridge_row` so the phone, desktop and TUI say the
	   same thing about one call. Absent on a frame whose details were shed;
	   the row then falls back to its summary alone. */
	bridge_row?: BridgeRowFacts;
	/* The bridge row's WORDS, rendered by the daemon from the shared
	   `wire.tool_rows.bridge` copy (`harness/bridge_copy.py`), so the phone
	   paints the TUI's strings in the daemon's locale. */
	bridge_copy?: BridgeRowCopy;
}

/** Display-ready bridge strings; every value is text, never an id. */
export interface BridgeRowCopy {
	/** The chip word (`not posted to a conversation`, `refused · not_member`); "" when plain. */
	outcome?: string;
	/** The expansion's who/where line (`Direct message to Priya Shah`). */
	headline?: string;
	/** The expansion's full outcome sentence. */
	outcome_sentence?: string;
}

/** The shared bridge-row contract (`harness/rows.py::bridge_row`). Every field
    is display-ready: `target.label` is a name, never a `bcv_`/`ep_` id. */
export interface BridgeRowFacts {
	op?: string;
	action?: string;
	target?: {
		kind?: "channel" | "dm" | "person" | "message" | "directory" | "none";
		label?: string;
	};
	preview?: string;
	count?: number | null;
	emoji?: string | null;
	/** null = an ordinary landed call; everything else is a caveat the row
	    must state (an inbox-only send is NOT a conversation post). */
	outcome?: null | "inbox_only" | "refused" | "failed" | "unconfirmed" | "awaiting_acceptance" | "skipped";
	code?: string | null;
}

export interface BridgeDisplayReceipt {
	v?: number;
	sender?: {
		name?: string;
		kind?: string;
		organization?: string;
	};
	conversation?: {
		kind?: string;
		label?: string;
	};
	attachment_count?: number;
}

export interface PeerSender {
	pid?: number;
	session_id?: string;
	conversation_name?: string;
	model_label?: string;
	cwd?: string;
	name?: string;
}

export interface TranscriptEntry {
	/** Explicitly true only when transport caps retained the real row ending. */
	text_complete?: boolean;
	id: string;
	kind: EntryKind;
	text: string;
	/** True only on the first visible user message unique to this fork. */
	fork_point?: boolean;
	/* tool rows */
	tool_call_id: string;
	tool_name: string;
	tool_state: ToolState;
	/** The one-line args summary (compacted path etc.). */
	summary: string;
	/** Ask caption classified by Core before arguments were compacted. */
	ask_caption_safe?: boolean;
	/** The model's own narration, when it gave one. */
	intent: string;
	diff_added: number;
	diff_removed: number;
	elapsed_s: number;
	error: string;
	details: TranscriptEntryDetails;
	/** The relay's `?details=lazy` compact seed stripped this settled tool row's
	    bulky detail fields (output, diff, partial, bulky args); the full payload
	    is one `GET /api/sessions/{id}/entries/{id}/details` away
	    (`lib/entry-details.ts`). Absent on every row the seed kept whole. */
	details_lazy?: boolean;
	/** Image attachments on a transcript row, as lightweight references (never the
	    bytes): each is `{index, mime_type, name?}`. The pixels are fetched lazily from
	    the image endpoint — see `imageUrl` in api.ts. */
	images?: TranscriptImageRef[];
	/** Video artifact refs — the parallel family to `images`, its own index
	    space; each is `{index, mime_type, duration_s?}`. Bytes come lazily
	    from the attachment route (see `attachmentUrl` in api.ts). */
	videos?: TranscriptVideoRef[];
	/** Assistant rows stream: `final` flips true on message_end. */
	final: boolean;
	/* --- CONDENSATION FACTS (sparse: absent unless set) ---------------------
	   Four facts the desktop's condensation model reads and this wire did not
	   carry. They are TOP LEVEL rather than in `details` because the frame cap
	   empties `details` under pressure, and the daemon omits each one at its
	   default, so absence is the normal case: every reader treats it as the
	   desktop's "unknown is absent" (see `lib/condense-records.ts`). */
	/** The provider's phase declaration on an assistant row (`toolUse`/`stop`/
	    `refusal`). Separates a lead-in frame from a settled answer. */
	stop_reason?: string;
	/** This assistant row carried tool calls of its own. Not derivable from the
	    rows around it: live tool ids are `tc-<call>`, durable ids `<msg>:<call>`,
	    and the fold legitimately drops some call rows. */
	calls_tools?: boolean;
	/** The verbatim `custom_type` of the `CustomMessage` this notice came from:
	    the receipt family the fold groups by (`job_result`, `monitor_prompt`,
	    `hub_message`, `wake_prompt`, `session_incident`). */
	custom_type?: string;
	/** This notice ENDS the turn (the `:stop` notice, a live error, a session
	    incident). An explicit flag, never inferred from severity. */
	terminal?: boolean;
	/** This non-user row opens a distinct agent invocation (wake, scheduled task,
	    peer/monitor/job delivery, or post-`no_reply` resume). Sparse: omitted
	    when false so non-opening rows carry zero extra bytes. */
	invocation_start?: boolean;
}

/** A reference to one image block on a transcript row. The bytes live in the
    on-disk transcript and are served on demand, keyed by the entry id plus
    this image-only index. */
export interface TranscriptImageRef {
	index: number;
	mime_type: string;
	/** The public link label on a cited answer photo, not a filename. */
	name?: string;
}

/** A reference to one video artifact on a tool row — the parallel family to
    `TranscriptImageRef`, with its OWN index space (a video artifact never
    shifts an image index and vice versa). The bytes live in the attachment
    store and come lazily from the attachment route, which is Range-capable
    because phone Safari will not play a <video> served as a full-body 200.
    `duration_s` rides only when the artifact carried one. */
export interface TranscriptVideoRef {
	index: number;
	mime_type: string;
	duration_s?: number;
}

export interface TodoItem {
	text: string;
	status: TodoStatus;
	reason: string;
	/** Explicit work selection, omitted for inactive and non-pending items. */
	active?: boolean;
}

/** One named group of todos. The server stores todos phased; a single
    implicit `"Todos"` phase carries a flat list and renders headerless (see
    `TodosPanel`). */
export interface TodoPhase {
	name: string;
	items: TodoItem[];
}

export interface SubagentRow {
	job_id: string;
	label: string;
	agent: string;
	status: SubagentStatus;
	/** Latest step line while running. */
	progress: string;
	/** The child's age in seconds, or `null` when this roster has no age for it.
	 *
	 * `null` is NOT `0`: the roster computes an age only for a child whose job row
	 * carries a start, and the drill-in renders whatever it gets through the
	 * `WorkingLine` gate — where a plain `0` from an ageless child used to license
	 * a `0s` clock counting from the viewer's own mount, while the TUI withholds
	 * that number (design round 3, D8). Withholding is now expressible. */
	elapsed_s: number | null;
	model_label: string;
	/** True while the child is off the pin its launch resolved: the projection
	 * composes `model_label` into the `A → B ⚠ fallback` badge on the SAME
	 * comparison (see `projection.py`), and the roster row paints its fallback
	 * line from THIS rather than parsing the badge back out of the string.
	 * Optional because a payload from a runtime that predates the field must
	 * read as "no substitution" — the historical behaviour — rather than fail. */
	model_fallback?: boolean;
	/** Settled outcome, one line. */
	result_text: string;
	error_text: string;
	parent_job_id: string | null;
	session_id: string | null;
	prompt: string;
	launch_message_id: string;
	effort: string;
	ancestors: string[];
	ancestor_ids: string[];
	child_ids: string[];
	peer_ids: string[];
	transcript: TranscriptEntry[];
	todos: TodoPhase[];
	activity: string;
}

/** Selected-child payload. Root snapshots remain compatible with the legacy
    aggregate shape, but current daemons leave transcript/todos empty there and
    serve these fields only for the active route. */
export interface SubagentDetail extends SubagentRow {
	version: number;
}

/** One selectable answer on an ask question. Carries the consequence line the
    terminal shows under each option so the phone user decides with the same
    information (U3). */
export interface AskOption {
	label: string;
	description: string;
}

/** One question of a queued ask, as `PendingAsk.questions` carries it
    (design §4's frozen contract, mirrored from
    `asks/queue._question_shape`). The FULL question rides the wire — options,
    `multi`, `secret`, `persist` — so the phone draws a picker without
    re-deriving the ask from the model's tool call. */
export interface AskQuestion {
	id: string;
	question: string;
	options: AskOption[];
	/** More than one option may be chosen; the answer map still holds a list. */
	multi: boolean;
	/** The model's recommendation, as an INDEX INTO `options` — the wire's own
	    shape (`asks/queue._question_shape` carries `raw["recommended"]` at the
	    question level and hoists that option to index 0, so on a normalised
	    question this is `0`). Reading a per-option boolean instead would have
	    been dead code against a real runtime: the harness `AskOption` model
	    serialises `{label, description}` and has no such field. `null`/absent
	    means no recommendation was stated. A multi-select may recommend several
	    rows: `recommended` is still the first (`0`) and `recommended_all` lists
	    the whole set (`[0..k-1]`, only when k >= 2) — read both through
	    `recommendedRows` in `lib/asks.ts`. */
	recommended?: number | null;
	/** Every recommended row, `[0..k-1]`; present only for a set of two or more
	    (`asks/queue._question_shape` omits it otherwise, and older runtimes never
	    send it, so an absent key means "just `recommended`"). */
	recommended_all?: number[] | null;
	/** The credential case: the answer is a masked paste field, and the answer
	    map holds the KEY the runtime stored, never the value (§4). */
	secret: boolean;
	/** For a secret question, save it to the operator's long-term store rather
	    than only session memory. The flag rides; the value never does. */
	persist: boolean;
	/** A suggested one-line terminal command (`AskQuestion.command`): present
	    only when the agent supplied one, never on a bridge row, and already
	    refused in core when it holds control/format characters. The phone has
	    no terminal, so it only SHOWS and copies it — running it is a desktop
	    action behind a confirmation. */
	command?: string;
	/** Which device `command` is meant for: `"agent"` (the machine the agent
	    works on, the default core stamps) or `"user"` (the operator's own
	    computer). Rides with `command`; the phone reads it for nothing yet. */
	command_target?: "agent" | "user";
}

/** The effective approval mode a conversation is running under. */
export type ApprovalMode = "ask" | "auto";

/** Where that mode came from. `global` is `tool_approval_mode` in the machine's
    config (every conversation that follows it); `session` is this
    conversation's own saved choice; `pin` is a `--yolo`-style flag on THIS run,
    which outlives no restart and outranks both. */
export type ApprovalProvenance = "global" | "session" | "pin";

export interface PendingRequest {
	request_id: string;
	kind: "approval" | "ask";
	title: string;
	detail: string;
	/** Ask pickers; empty means a free-text / secret paste field. */
	options: AskOption[];
	/** True when this ask requests a credential: the paste field is masked and
	    labelled as a secret (D1/U2). The value never rides the projection. */
	secret: boolean;
	/** Position of the current question within a multi-question ask, so the card
	    can show "Question 1 of 2" and the user knows more follow (U1). */
	question_index: number;
	question_total: number;
	/** The mode IN FORCE for this conversation, and where it came from. Both are
	    OPTIONAL and absent (or empty) on an older owner — a phone talking to a
	    runtime that predates them must render no policy line rather than a
	    guessed one (`lib/approval-policy.approvalPolicyLine`). They ride the
	    projection, so the card states the runtime's answer, never the phone's
	    memory of the last gesture it made from this screen. */
	approval_mode?: ApprovalMode | "";
	approval_provenance?: ApprovalProvenance | "";
	/** The MACHINE default (`tool_approval_mode`) as the runtime resolves it, so a
	    session override can state the mode it overrides without deriving it.
	    Optional/empty on an older owner; `approvalPolicyLine` then drops that
	    clause rather than negating the session mode into a claim about the
	    machine (UX round 2, U4: global=ask + a session `ask` override rendered
	    "overrides global Auto" because the runtime never sent this). */
	approval_global_mode?: ApprovalMode | "";
}

export interface HumanUnread {
	sequence: number;
	completion_token: string;
	anchor_id: string;
	kind: NonNullable<CompletionAttention["kind"]>;
	at_ms: number;
}

export interface CompletionAttention {
	human_unread?: HumanUnread | null;
	/** A pass-through human_unread alone is not a receipt capability. */
	human_unread_supported?: boolean;
	conversation_id: string;
	completion_token: string | null;
	anchor_id: string | null;
	kind: "complete" | "error" | "interrupted" | "closed" | "retired" | null;
	unseen: boolean;
	revision: [number, number];
}

/** One conversation with an unseen completion, as the unread badge
    (``GET /api/attention/unread``) enumerates it.

    THE TOKEN IS WHY THIS READ EXISTS, and the comment says so because a reader
    of the list payload will look for it there: a summary carries the ``unseen``
    FLAG and ``completion_kind`` but never the completion token, so a gesture
    that must name the completions it rendered (the mark-all clear) can only
    read them here. ``completion_token`` is null on a store row the daemon could
    not name, and such a row is simply not postable. */
export interface AttentionUnreadConversation {
	session_id: string;
	completion_token: string | null;
	kind: CompletionAttention["kind"];
	revision: [number, number];
	/** Push-delivery handle. Its PRESENCE is the capability proxy — absent on an
	    older daemon — exactly as the route's own docs state. */
	push_handle?: string;
}

/** ``GET /api/attention/unread``: the badge count over the same rows the list
    serves, plus the conversations behind it.

    ``count`` is ABSENT — never 0 — when a read behind the aggregate failed
    (``degraded`` names the sources): "we could not look" must not be served as
    "nothing unread". */
export interface AttentionUnread {
	count?: number;
	revision?: [number, number, number];
	degraded?: string[];
	conversations?: AttentionUnreadConversation[];
}

/** The runtime's forecast of whether a phone signature would count
    (`asks/answer_proof.py`: `{counts, reason}`). `reason` is a wire token
    ("ok", "no_operator_key", "operator_key_file_only",
    "session_on_other_device"); never shown as prose. */
export interface AskProofBlock {
	counts: boolean;
	reason?: string;
}

export interface PendingAsk {
	ask_id: string;
	/** The conversation the ask belongs to. Absent on the per-session projection
	    (the frame the phone is already addressing); PRESENT on every row of the
	    aggregate (`GET /api/asks`), because a row drawn under another
	    conversation's name must be answerable against that conversation's own
	    route. */
	session_id?: string;
	/** The owning conversation's working directory, aggregate rows only. */
	cwd?: string;
	/** Whether the relay can deliver an answer to this conversation RIGHT NOW
	    (design round 1, D1/D4 = UX U1/U3/U4). `GET /api/asks` computes it from
	    the relay's own dial table, so it is the one fact the index cannot carry:
	    an ask is durable, but answering it is a warm round trip when the
	    conversation is up and a ~30 s engage when it is not.

	    ABSENT is not `false`: an older daemon omits it, and a reader must then
	    promise nothing about the wait rather than promise the wrong one. */
	runtime_live?: boolean;
	/** Whether this ask's conversation still has a durable transcript for an
	    answer to land in (design round 2, D6). `runtime_live` answers "can the
	    relay deliver right now"; this answers "will anything EVER read this".
	    Both are false over a conversation whose transcript is gone, but only
	    this one tells a surface that the tap is a terminal refusal — the state
	    the daemon answers with `ask_session_gone`.

	    ABSENT is not `false` here either: an older daemon omits it, and a reader
	    must not withdraw an answer affordance it cannot vouch against. */
	durable?: boolean;
	/** Whether a paired phone's signed answer would count on THIS computer right
	    now (`asks/answer_proof.mode_for`), from this computer's current operator
	    anchor. Aggregate `GET /api/asks` rows only: a per-session projection
	    carries the same forecast once at `SessionProjection.ask_proof` instead.
	    Computed without waking or dialling the conversation, so a stopped row
	    with a presence-backed anchor still says `counts: true`.

	    ABSENT on an older daemon: read as UNKNOWN (`runtime_unsupported` when no
	    matching session projection `ask_proof` block is available either),
	    NEVER as `counts: true`. Still only a forecast — the reply's
	    `answer_proof` is what happened. */
	ask_proof?: AskProofBlock | null;
	created_at: number;
	expires_at: number;
	timeout_s: number;
	urgent: boolean;
	status:
		| "open"
		| "answered"
		| "declined"
		| "timed_out"
		| "late"
		| "dismissed"
		/* The agent retracted the question (design §12). Additive: an older daemon
		   never sends it, and an older reader treats it as unknown-but-renderable. */
		| "withdrawn"
		| "expired";
	delivered: boolean;
	questions: AskQuestion[];
	/** Secret answers hold the KEY ONLY (`[<key>]`), never a value. */
	answers?: Record<string, string[]>;
	/** Who settled it, when another surface beat this one to the answer. */
	answered_by?: { surface?: string } & Record<string, unknown>;
	answered_at?: number;
	/** Question ids the LEGACY incremental card has already taken in this runtime
	    (§4's A2 addendum). They are drafts, not settled answers: the card must
	    advance past them, and the log still holds nothing until the last question
	    lands. Absent on every ask answered the atomic way. */
	draft_question_ids?: string[];
	/** THE CARD'S CONTEXT LINE (SA-D7), the pair the ask card draws as
	    "3 messages from you since this was asked (last 19:36)": operator messages
	    admitted after this ask was raised, and when the latest one was (epoch ms).

	    ABSENT IS NOT ZERO. The runtime omits both when it cannot count them — an
	    older daemon, an ask older than its retained window — and the card then
	    draws no line at all. A present `0` is a fact (the ask is newer than every
	    message) and draws no line either: there is nothing stale to report. */
	user_messages_since?: number;
	last_user_message_at?: number;
	/** WHY and WHEN this ask was dismissed (SA-D8, design §17). `dismissed_at` is
	    the stamp the daemon's shared visibility rule reads — a dismissal BEFORE
	    the deadline keeps a settled row, one at or after it leaves — and
	    `dismissed_reason` is the operator's own word (`moot` |
	    `answered_in_chat`), which the settled card states under its badge.

	    ABSENT on every other status, and absent on a dismissal recorded by an
	    older runtime: the card then keeps the sentence it always had rather than
	    inventing a reason. */
	dismissed_at?: number;
	dismissed_reason?: string;
}

/** One aggregated row of the published `spend_channels` object
    (`session/frontend_state.py::FrontendSpendChannelRow`). Money is raw INTEGER
    micro-USD, like every money field on this wire; `amount_micro` null means
    the money could not be stated — never a zero. `label` is the inference
    by-identity bucket key (`provider/model`) and is empty on channel rows. */
export interface SpendChannelRow {
	channel: string;
	provider?: string;
	model?: string;
	label?: string;
	units?: number | null;
	unit?: string;
	amount_micro?: number | null;
	knowledge?: string;
	basis?: string[];
	price_versions?: string[];
}

/** The session's published per-channel spend (`FrontendSpendChannels`), already
    serialised and row-capped by the runtime
    (`FrontendStateStore.spend_channels_copy`): the ONE object every surface
    renders, so no client re-sums. Integer micro-USD throughout;
    `knowledge` is `CostKnowledge` (`spend-context.ts`). ABSENT means "this
    runtime publishes no channel ledger" — a null would instead claim an empty
    one — so an absence renders the legacy reading, never an empty breakdown. */
export interface SpendChannels {
	version: number;
	/** False for a session whose journal predates the channel ledger: the
	    totals are inference-only and a surface must say "channels not
	    tracked" rather than implying $0 of channel spend. */
	tracked: boolean;
	total_micro: number;
	knowledge?: string;
	/** Money per billing basis; the buckets reconcile to `total_micro`.
	    `billed`/`subscription_api_equivalent`/`estimated`/`not_tracked_micro`
	    are micro-USD SUMS (subscription dollars stay in their own bucket,
	    never added into `billed`), and `not_tracked_calls` is a COUNT of rows
	    whose amount could not be stated — a call count, not money. */
	by_basis?: Record<string, number>;
	rows?: SpendChannelRow[];
	children?: Record<string, unknown>;
	/** Present only when voice records exist in analytics but not in the fold
	    (§4.2's return-path fallback): the total then excludes them. */
	pending?: Record<string, unknown> | null;
}

export interface SessionProjection {
	/** Absent on old owners; raw entry metadata alone never enables this. */
	peer_cycles?: 1;
	/** The temporary mark on the session events frame, when the relay sends
	    it there (contract §2.3). Absent means "not said here": the screen then
	    reads the list row's field, which the same relay always carries. */
	temporary?: TemporaryInfo | null;
	attention?: CompletionAttention;
	session_id: string;
	pid: number;
	kind: string;
	conversation_name: string;
	cwd: string;
	model_label: string;
	/** provider/model_id — the model sheet's value. */
	model_selector: string;
	/** Current rung; "" when the model has no ladder. */
	effort: string;
	effort_ladder: string[];
	streaming: boolean;
	/** What the turn is doing right now, TUI-working-line style: "thinking",
	    "responding", or a running tool's intent. Empty when idle. */
	activity: string;
	/** Seconds since the activity began (server-computed), or `null` when the
	    server has no instant it can honestly date the phase from — a label the
	    fold joined mid-flight whose producer stated none. `null` means WITHHOLD
	    the digits, not `0`: a known zero is a real reading (`0.0`, the phase edge
	    the server watched begin) and paints `0s` and counts up. One nullable
	    number carries both because the client's only question is whether an
	    instant exists, and a value-plus-flag pair could disagree with itself. */
	activity_started_s: number | null;
	/** Why streaming last stopped — "completed" | "aborted" | "" before the
	    first turn ends. The resume affordance reads this, never an inference
	    from the streaming flag flipping. */
	stop_reason: string;
	/** True when that turn was CUT OFF by the harness rather than stopped on
	    purpose. The composer's word follows it, so the button agrees with the
	    danger notice above it. Optional because an older daemon omits the field
	    entirely; absent means false, which is also what a deliberate stop is. */
	cut_off?: boolean;
	/** User messages waiting for the turn boundary. */
	queued_count: number;
	/** Process gone; history still resumable. */
	ended: boolean;
	/** Set ONLY on the terminal frame the relay publishes when a cold prompt's
	    wake failed after it was answered `waking` (`daemon._publish_failed_wake`):
	    the failed command's id. The composer's ONE failure signal for that
	    pending send (agent review round 2, R2-1) — a cold session's health reads
	    `ended` from its pid-0 disk rebuild before, during and after a wake, so
	    health cannot say which boot failed. Absent on every other frame and from
	    an older relay. */
	wake_failed?: string;
	/** Record fresh but socket unreachable. */
	degraded: boolean;
	/** The relay's "owner has gone quiet" verdict (`SessionProjection.
	    heartbeat_stale` in `mobile/types.py`): true once BOTH the runtime's
	    heartbeat and its frames are older than the daemon's one health window
	    (`SESSION_HEALTH_WINDOW_S`), false while either is fresh. OPTIONAL and
	    absent on an older daemon and on a disk rebuild — absence is "not
	    reported", never stale (`lib/session-health.ts`). */
	heartbeat_stale?: boolean | null;
	/** Whether `transcript[0]` is the conversation's opening user message PINNED
	    ahead of a disjoint tail (`SessionProjection.transcript_head_pinned`).
	    The first history cursor must be the oldest TAIL row, and the pinned
	    opener is not it. OPTIONAL: absent on an older daemon and on an uncapped
	    projection, both of which mean false. Length is not a proxy — the frame
	    cap can publish a pinned tail of 16 rows. */
	transcript_head_pinned?: boolean;
	/** Rows OLDER than this transcript's oldest row exist in the journal
	    (`SessionProjection.transcript_has_older`): the render opens at a
	    compaction marker, or a cap trimmed its head. Independent of the pin —
	    a short compacted seed has older rows and no opener. OPTIONAL and
	    sparse: absent on an older daemon and on a complete transcript. */
	transcript_has_older?: boolean;
	transcript: TranscriptEntry[];
	/** Decoded from the negotiated sidecar, only for this snapshot's assistant rows. */
	inline_ui?: InlineUiMessages;
	/** Todos grouped into phases. One implicit `"Todos"` phase carries a flat
	    list and renders without a header. */
	todos: TodoPhase[];
	subagents: SubagentRow[];
	pending: PendingRequest | null;
	/** How many requests are waiting in total (>= 1 while `pending` is set).
	    A parallel tool batch can open several approvals at once; the card
	    shows "1 of N" so the user knows more follow this one. */
	pending_count: number;
	/** One queued ask as the runtime publishes it (design §4). */
	asks?: PendingAsk[];
	/** How many of `asks` are outstanding — the open ones (the runtime's
	    `OUTSTANDING_STATUSES`; a timed-out ask is settled, #2388, and rides
	    `asks` without being counted). ABSENT (not 0) while
	    the runtime does not publish asks at all — the field's presence is the
	    client-side capability proxy (N2), exactly as it is for `asks` itself. */
	asks_open?: number;
	/** True only when the attach frame's byte bound DROPPED ask rows (§4's A2
	    addendum). Absent when the list is complete, so a client can never draw a
	    prefix beside a full count and call it whole. */
	asks_truncated?: boolean;
	/** Whether a paired phone's signed answer to a queued ask would count here:
	    `{counts, reason}` (`asks/answer_proof.mode_for`). Stated by the runtime
	    that would verify it, only beside `asks`. Absent with asks present is a
	    runtime that predates signed answers. A FORECAST about the computer — the
	    reply's `answer_proof` is what actually happened. */
	ask_proof?: AskProofBlock | null;
	/** input/output tokens. */
	usage: Record<string, number>;
	/**
	 * The session's spend ledger, raw — the same inputs the desktop strip reads,
	 * spelled by `lib/spend-context.ts` (never a total on the wire). Optional
	 * because an older daemon omits the whole block, and absent means the
	 * defaults that module documents: no money stated, no children.
	 */
	cumulative_parent_cost?: number | null;
	child_costs?: Record<string, number> | null;
	subagent_cost?: number | null;
	subagent_cost_knowledge?: string | null;
	cost_knowledge?: string | null;
	/**
	 * The context reading: tokens in use, the window they are measured against
	 * (absent/0 = unknown, so no percentage is possible), and whether the token
	 * figure is the app's own estimate rather than a provider receipt.
	 */
	context_tokens?: number | null;
	context_window?: number | null;
	context_is_estimate?: boolean | null;
	/** The published per-channel spend object (PR-2). Raw micro-USD and the
	    backend's own knowledge rung; `lib/spend-context.ts` spells it. Absent
	    on an older daemon — the legacy `cumulative_parent_cost` block above
	    then renders exactly as it did before this field existed. */
	spend_channels?: SpendChannels | null;
	/** Projection epoch; drop stale repaints. */
	version: number;
	/**
	 * Turn supplements ("Highlights", memo §3.1 row 18): the newest beat per ANCHOR —
	 * the final assistant message's id, which is the `TranscriptEntry.id` the block
	 * hangs under. Absent when the daemon carries none: the daemon emits the key
	 * only when it has beats (an empty map is absence, and the off-loop frame pin
	 * holds a supplement-free frame to the parent's bytes), and an older daemon
	 * omits it entirely — both read as "no beats", never as "unknown". The
	 * projection's own `pid` carries the liveness the stale-row rule needs
	 * (`lib/supplement.ts`, `beatLive`): 0 means a disk rebuild.
	 */
	supplements?: Record<string, SupplementBeat>;
	/** The latest identified settings outcome per kind (`model`/`effort`/`fast`),
	    each keyed by the `request_id` a deferred pick sent. Absent on an older
	    owner and on a projection with no identified switch yet — both read as
	    "no outcome". Reconciled by `lib/settings-defer.ts` (PR #3697 R1-M2). */
	settings_results?: Record<string, SettingsResultWire>;
}

/** The opener of an agent workstream, mirroring the desktop contract
    (`SessionOpenedBy`, local-operator-ui `src/shared/desktop-session-contract.ts`)
    member for member: every member INDEPENDENTLY nullable — a requester's
    identity is a fact the backend may hold none of — so read each one
    separately and never require another. `label` is a conversation name (free
    text, arbitrarily long): a surface that prints it must bound and truncate
    it. `session` is the requester's id. */
export interface SessionOpenedBy {
	agent: string | null;
	label: string | null;
	session: string | null;
}

/** One category ASSIGNED to a conversation, as every local row carries it.
    The name comes from ONE registry snapshot per listing, so two rows in the
    same frame cannot spell one category two ways; `id` is what a write sends
    (desired state), and the pair is what a row renders. */
export interface TagRef {
	id: string;
	name: string;
}

/** One row of `GET /api/tags`, the SHARED registry (read only here).
    `order` is the registry's own ordering field and `conversations` its count
    of distinct existing session directories — the phone displays it but never
    derives it, and there is deliberately no catalogue write on this surface. */
export interface TagCatalogueEntry {
	id: string;
	name: string;
	order: number;
	conversations: number;
}

export interface TagsResponse {
	tags: TagCatalogueEntry[];
}

/** The canonical answer to `PUT /api/sessions/{id}/tags`: the state the store
    READ BACK, which is what a client paints rather than its own request. */
export interface SessionTagsResponse {
	session_id: string;
	tags: TagRef[];
	primary: string | null;
}

/** Why the temporary pass is holding a temporary chat's clock (closed enum,
    frozen wire, contract §2.2). The client keys its copy off these codes. */
export const TEMPORARY_HOLD_CODES = [
	"running",
	"on_screen",
	"open_ask",
	"armed_wake",
	"armed_monitor",
	"unread_mail",
	"operator_hold",
	"unseen_result",
	"unsaved_files",
	"linked",
	"cannot_verify",
] as const;
export type TemporaryHoldCode = (typeof TEMPORARY_HOLD_CODES)[number];

/** A temporary chat's state (contract §2.3, frozen). `deletes_at` is null
    while the pass holds the chat; `hold` names why. Epoch seconds. */
export interface TemporaryInfo {
	marked_at: number;
	idle_minutes: number;
	deletes_at: number | null;
	hold: TemporaryHoldCode | null;
}

export interface SessionSummary {
	session_id: string;
	section: "active" | "previous";
	/** ALWAYS PRESENT on a relay with `features.temporary_chats`: `null` is
	    the explicit "not temporary", the object the mark (contract §2.3). An
	    older relay omits it; a reader gates on the capability, never on this
	    key's presence (`lib/temporary.ts`). */
	temporary?: TemporaryInfo | null;
	/** True when this conversation is in the shared durable pin store
	    (`sidebar-pins.json`) — the SAME pin the terminal's F10 and the desktop
	    app's row action read and write, so the phone's ★ Pinned section and
	    theirs always agree. Additive and defaulted: an older daemon omits it, and
	    a reader must treat absence as `false`. */
	pinned?: boolean;
	pin_order?: number;
	running?: boolean;
	/** The peer attests to a queued question, not a gate or a count. */
	pending_queued?: boolean;
	/** Local broad receipt clock as rendered, absent on older relays. */
	completion_revision?: [number, number];
	background_work?: boolean;
	conversation_name: string;
	/** Live value, else the journal's record for a session with no attached
	    runtime; `""` only when neither knows. */
	cwd: string;
	model_label: string;
	/** Reasoning effort rung (the `/api/models` `efforts` vocabulary), from the
	    live projection or, with no runtime attached, the journal's newest model
	    selection. `null` when unknown or the model has no ladder; an older
	    daemon omits the key. */
	effort?: string | null;
	streaming: boolean;
	needs_attention: boolean;
	/** A turn finished while no relay client was viewing the session, and it
	    has not been opened since. Renders the calm accent "new" mark (never
	    danger, never a pulse — those are reserved for decisions); cleared by
	    POST /api/sessions/{id}/seen when the session is opened. Older daemons
	    omit the field entirely, so readers must treat absence as false. */
	unseen?: boolean;
	/** Independent of broad unread. Absent on older relays, null if read. */
	human_unread?: HumanUnread | null;
	agent_unread_at_ms?: number;
	/** Latest unread high-priority explicit agent notify timestamp (epoch ms). */
	agent_urgent_at_ms?: number;
	ask_opened_at_ms?: number;
	pending_kind: "approval" | "ask" | "" | null;
	/** Outstanding queued asks on this row (design §4/§5.0), from the runtime's
	    own count. ABSENT, never 0, while the runtime does not publish asks —
	    presence is the capability proxy. Distinct from `pending_kind`, which
	    stays the APPROVAL signal. */
	asks_open?: number;
	/** The record's own phrase when the runtime has been SIGNALLED and is
	    finishing the work in flight before it exits; `""` otherwise (an older
	    daemon omits it, so readers normalise with `?? ""`).

	    RANKED HERE RATHER THAN DRAWN, and that is the point: a draining session
	    has children still running, so a mark derived from the counts alone would
	    advertise delegated work for a row the list itself is about to describe as
	    leaving. The daemon already refuses to report counts for such an entry
	    (`_advertisable_counts`); this field is the second guard for a client
	    talking to a build that predates that refusal. */
	leaving?: string;
	/** The daemon's receipt that this session's process is GONE: the
	    conversation is over and its history stays resumable. Renders the row's
	    `ended` chip; the session view reads its own projection for the same
	    flag and offers resume there. Additive and defaulted — an older daemon
	    omits it, and absence is `false`, exactly like `unseen`. */
	ended?: boolean;
	/** The relay's own dial to this session is down: the record is fresh but
	    the socket is unreachable ("not answering"), so nothing this row shows
	    is being confirmed right now. Same additive/defaulted rule as `ended`.
	    The string `degraded` is the daemon's own name for the state
	    (`types.py`); the row renders it as the word the reader needs. */
	degraded?: boolean;
	/** Runtime liveness token (`"wedged" | "busy" | "attached" | "idle" | ""`),
	    emitted on both local and remote rows so clients detect wedged sessions. */
	live_state?: string;
	/** The categories assigned to this conversation, in ASSIGNMENT order, and
	    the one the row marks as primary. A relay that serves the routes always
	    sends both — untagged is `[]` and `null`, not an absence check. An OLDER
	    relay omits them, which this client reads as untagged; the capability
	    (`Capabilities.session_tags`) is what decides whether assignment controls
	    exist, so a missing field can never be mistaken for a writable empty
	    assignment. Remote/mesh rows carry them empty explicitly because their
	    assignment lives in the other device's store. */
	tags?: TagRef[];
	primary?: string | null;
	/** How many of this session's OWN delegated children are RUNNING. `null`
	    means the daemon did not report a count, and MUST NOT be read as zero: a
	    row that could not be asked must not be told "no subagents". The daemon
	    reports `null` for an entry it cannot vouch for (its dial is degraded, the
	    owner stopped beating, the runtime is leaving) as well as for a session
	    with no live record at all, and an older daemon omits the field — so
	    readers normalise with `typeof … === "number"`. */
	subagents_running?: number | null;
	/** Delegated children parked waiting for a capacity slot. Separate from the
	    running count for the reason the record keeps them apart: a parked child
	    spends nothing, but "queued with nothing running" is still not idle. The
	    two fields are declared on the same terms — both nullable AND optional —
	    because a reader that tolerates absence for one and not the other is a
	    reader whose two arms drift (review round 1, R2). */
	subagents_queued?: number | null;
	/** WHO opened this conversation when an AGENT did — the frozen three-key
	    object the desktop wire publishes (`resume.OPENED_BY_KEYS`), or
	    absent/null on every ordinary row. Present iff the session's marker
	    says `agent-workstream` (a listed workstream); the PRESENCE is the
	    fact the row's chip draws, not any member — a top-level requester's
	    object carries all three members null and the row is still not the
	    operator's own conversation. Additive and defaulted: an older daemon
	    omits it, and a reader must treat absence as "no opener". */
	opened_by?: SessionOpenedBy | null;
	/** The bound agent's registry id and its profile picture's sha256 (core
	    `agent_avatar` contract); the picture is `/v1/agents/{agent_id}/avatar?v=
	    <avatar_sha256>` on this relay. Both null on an unbound or pictureless
	    row; absent on an older daemon. Either missing means "draw the glyph". */
	agent_id?: string | null;
	avatar_sha256?: string | null;
	todos_open: number;
	mtime: number;
	/** Immutable conversation birth; absent on older daemons, never activity. */
	created_at?: number;
	/** Epoch seconds (same unit as `created_at`) of the person's own last
	    message — the Running section's order clock, as on the desktop sidebar,
	    which never moves while a reply streams. `null` when unknown: no user
	    message yet, or a row that is not running (only running rows pay the
	    transcript read). Absent on older daemons; fall back to `created_at`. */
	last_user_at?: number | null;
	/** Latest outcome; only unseen non-streaming outcomes affect list priority. */
	completion_kind?: string;
	/** Mesh locality fields published on remote rows (`mobile/mesh.py`). */
	locality?: "local" | "remote";
	owner_device?: string;
	owner_device_name?: string;
	reachable?: boolean;
	unreachable_reason?: string;
}

export interface SlashCommand {
	name: string;
	description: string;
	aliases: string[];
	arguments: "none" | "optional" | "required";
}

/** One row of the relay's `$name` catalogue (`GET /api/skills?session_id=`).

    `description` is the skill's one-line routing sentence, cut to 160 chars by
    the relay (`_SKILL_DESCRIPTION_CHARS`); `hidden` marks a skill whose `hide`
    frontmatter suppresses automatic selection. The picker still offers hidden
    skills: being typed is exactly the case `hide` leaves open. */
export interface SkillEntry {
	name: string;
	description: string;
	hidden: boolean;
}

/** What `GET /api/skills` answers. Sorted by name by the relay, so a picker
    that reorders under the finger is a client bug, not a server answer. */
export interface SkillsResponse {
	skills: SkillEntry[];
}

/** The additive `skills` block a prompt/steer receipt carries when the relay
    honoured `expand_skills` (SKM-D4): what attached to the message that was
    sent, and what did not (an empty or unreadable SKILL.md skips that skill
    and lets the message through). Both lists are names WITHOUT the `$`; the
    phone joins the skipped ones into its one keyed notice. Absent on a reply
    from a relay that does not expand — which is the capability's answer too. */
export interface SkillExpansionReceipt {
	attached: string[];
	skipped: string[];
}

/** One offerable model, as `GET /api/models` ranks it.
 *
 * The array order IS the ranking — direct-connected providers first, newest
 * version first, aggregators last — computed server-side by the same
 * `rank_rows` the desktop `/model` picker uses. Anything here that re-sorts or
 * regroups the array throws that away, which is the bug these fields were added
 * alongside: the sheet grouped by provider and put ~445 Radient rows ahead of
 * the first direct provider.
 *
 * The fields below `name` are additive; `selector`, `provider`, `model_id` and
 * `name` keep the meanings they always had, so a stale cached bundle still
 * renders against a current daemon.
 *
 * The field set is deliberately WHAT THE PHONE RENDERS. An earlier revision also
 * shipped `routed`, `context_window`, `input_price` and `output_price` as a
 * forward contract; no `.tsx` read any of them and they cost 159 KB of a 301 KB
 * response on a mobile link. Add a field back here and on the daemon's row when
 * a surface actually renders it — a payload is not free just because it is
 * additive. */
export interface ModelEntry {
	selector: string;
	provider: string;
	model_id: string;
	/** The model's display name — the listing's own, falling back to its id. */
	name: string;
	/** The picker's resolved label, exactly as the desktop spells it — equal to
	    `selector` when no name can be vouched for (always so for a reseller,
	    whose listing names cannot say which route is answering). This is the
	    parity contract, not a display string; render `name`. */
	label?: string;
	/** Whether the provider has a credential that can run this model now. */
	connected?: boolean;
	/** The provider RESELLS this model rather than serving it; the direct route
	    for the same model ranks ahead of it. */
	aggregated?: boolean;
}

export interface PastSession {
	id: string;
	name: string;
	mtime: number;
	/** True when this row matched only on what was SAID in the conversation,
	    not its name/id — the UI marks these so the hit doesn't look arbitrary. */
	body_match?: boolean;
	/** True while this session is a FORK still wearing the title it inherited
	    from its parent. Such a row is otherwise byte-identical to the parent's
	    — same name, same age — so the list tags it, exactly as the TUI's
	    /resume picker does. Clears the moment the fork names itself. */
	forked?: boolean;
	/** Same additive/defaulted contract as `SessionSummary.tags`/`primary`:
	    the relay always sends them, an older one omits them, and absence reads
	    as untagged. */
	tags?: TagRef[];
	primary?: string | null;
}

export interface Directories {
	home: string;
	recent: string[];
	/** The system temp dir, offered as a scratch start directory. */
	tmp?: string;
	/** Where a start with NO ``cwd`` lands, resolved by the daemon (the same
	    answer ``GET /api/directories`` publishes and ``POST
	    /api/sessions/start`` uses). The phone never derives this itself: a
	    second answer to "where does a one-tap start begin" is a second answer
	    that can drift from the one the start route actually honours. */
	default: string;
}

/* ---- command ops (POST /api/sessions/{session_id}/command) --------------- */

/** A pasted / dropped image, base64 — the wire form the handles decode. */
export interface PromptImage {
	data_b64: string;
	mime_type: string;
}

/** How a message was produced (mobile STT, input-mode-v1). Sent explicitly by
    clients that compute it; ABSENT is the legacy reading — a message whose
    producer did not know the vocabulary. The three values are pinned by the
    frozen interface, and a draft that saw both a dictation and a user edit is
    `mixed`. */
export type InputMode = "typed" | "dictated" | "mixed";

/** The busy-send delivery mode (busy-delivery-v1). Mirrors
    `DELIVERY_MODES` in `local_operator/mobile/types.py`: `steer` is today's
    urgent behaviour, `queue` waits without interrupting, `both` waits and
    escalates. Absent on the wire reads as `steer` (the legacy frame). */
export type DeliveryMode = "steer" | "queue" | "both";

/** The daemon's voice-input answer on the list payload (`capabilities.stt`).
    Absent (an older daemon) reads the same as `available: false`: hide the
    mic. `reason` is diagnostics for the operator, not copy for the screen. */
export interface SttCapability {
	available: boolean;
	path: string | null;
	reason?: string;
}

/** Relay capability for chunked long-form dictation (``/api/transcribe/sessions*``). */
export interface SttSessionsCapability {
	available?: boolean;
	max_chunk_bytes?: number;
	chunk_rotation_s?: number;
}

/** Server capabilities carried on `/api/sessions` and the `sessions` frame.
    Only `stt` is read by this build; `features` is the lifted feature-flag
    dict and stays `unknown` here so a reader cannot invent its keys. */
export interface Capabilities {
	human_unread?: number;
	features?: Record<string, unknown>;
	/** Separate routing capability: core features.i18n alone does not mean the
	    relay app serves catalogues. Consumers must require both bits. */
	i18n?: { catalogues: number };
	stt?: SttCapability;
	/** The relay serves ``/api/transcribe/sessions*`` for chunked long-form
	    dictation. Absent on older relays, which keep single-shot
	    ``/api/transcribe`` cleanly without probing a 404. */
	stt_sessions?: SttSessionsCapability;
	/** The relay serves `/api/library*` and the asset catalog. `1` when present;
	    absent on an older relay, which must hide the destination rather than
	    render a screen whose requests would 404. */
	library?: number;
	/** The organizing agent exists on this build. Additive to `library`. */
	librarian?: number;
	/** The relay serves the conversation-tag catalogue and the per-session
	    assignment route. A RELAY capability like `i18n`, deliberately not
	    `features.session_tags` (core's build fact, which is `1` on released
	    relays that have none of these routes). Absent on an older relay, which
	    must HIDE the action rather than offer a control whose request would 404. */
	session_tags?: { available: boolean };
	/** The relay can mint an ask-answer challenge and carry a paired phone's
	    signature on `ask_respond` / `ask_revise` / `ask_decline` (docs/mobile.md
	    "Signed ask answers"). Absent on an older relay, which keeps the answer
	    plain and records it `remote`. */
	ask_answer_proof?: { available?: boolean; version?: number };
	/** The relay serves `GET /api/skills`, and honours `expand_skills` on a
	    prompt/steer body with a `skills: {attached, skipped}` receipt. A RELAY
	    capability like `session_tags`: an older relay drops the flag silently,
	    which on the wire looks exactly like a skill that did not fire, so a
	    client must gate the `$` affordance on this key rather than on the
	    presence of the route. */
	skill_invocation?: { available: boolean };
	/** The relay honours `?details=lazy` on the events stream and `/history`,
	    stamping stripped tool rows `details_lazy: true` for on-demand expansion
	    through `GET /api/sessions/{id}/entries/{entry_id}/details`. Absent on an
	    older relay, which receives the same requests as before. */
	lazy_tool_details?: { available?: boolean; version?: number };
	/** Creation keys are safe to replay only when this versioned contract is
	    advertised. Older relays silently ignore unknown start-body fields. */
	session_start?: { version: number; durable_idempotency: boolean; receipt_capacity: number; accept_starting?: boolean; prewarm?: boolean };
	/** The relay serves `POST /api/interactions/receipt` and records
	    conversation-open receipts (`click_ms`/`routed_ms`/`parsed_ms`/
	    `painted_ms`) as `op:"receipt"` rows in `desktop-interactions.log`.
	    `surfaces` is the closed allowlist the route stamps (the browser path is
	    `relay-web`; `native` is derived from the native device credential).
	    Absent on an older relay: the store skips the post so no request is ever
	    sent to a route that would 404. */
	interaction_receipt?: { available?: boolean; version?: number; surfaces?: string[] };
}

export type CommandOp =
	| {
			op: "prompt" | "steer";
			command_id: string;
			text: string;
			images?: PromptImage[];
			/** The reserved annotation (input-mode-v1), omitted when absent. */
			input_mode?: InputMode;
			input_path?: string;
			/** The busy-send delivery mode (busy-delivery-v1). Omitted when
			    absent or `steer`, so a legacy send stays byte-identical on the
			    wire; a `queue`/`both` only ever rides when the relay advertised
			    `features.busy_delivery` (the refusal is the relay's 400, shown
			    to the reader, never silently downgraded). Part of the retry
			    envelope's identity: a retry replays the pinned mode. */
			delivery?: DeliveryMode;
			/** Ask the relay to expand `$name` mentions before delivery (SKM-D1).
			    Set only when this client saw `capabilities.skill_invocation` and
			    the text carries `$`; an older relay drops it silently, which is
			    why the capability — never this field — tells a phone the feature
			    exists. Part of the retry envelope's bytes: a replay asks for the
			    same expansion the first attempt asked for. */
			expand_skills?: boolean;
			/** The prompt-wake opt-in (capability `prompt_wake.request_flag`):
			    "answer a cold prompt `waking` once a runtime is booting; I keep
			    my retry envelope until the stream carries this id or `ended`".
			    A transport flag the relay pops, NOT part of the envelope. */
			accept_waking?: boolean;
		}
	| { op: "abort" }
	/* `defer_ok` + `request_id` (both optional): a busy session answers
	   `detail: "queued"` at once instead of holding the request for a whole
	   turn step; the change applies at the next step (QUEUED_DETAIL). */
	| { op: "set_model"; provider: string; model_id: string; defer_ok?: boolean; request_id?: string }
	| { op: "set_effort"; effort: string; defer_ok?: boolean; request_id?: string }
	| { op: "slash"; command: string; args: string }
	/* `slash_result` is the ROUTED slash op — the one the runtime's authority seam
	   was built for, and the one the desktop backend and the TUI's attached pane
	   already use. `slash` is the off-terminal SUBSET (`/goal`, `/compact`) and
	   answers `/approvals` with "terminal-only here", which is the dead end this
	   phone surface exists to remove: `/approvals auto` is authority-increasing and
	   only reaches a sink through this op. Typed here so the refusal cannot come
	   back through the client. */
	| { op: "slash_result"; command: string; args: string; images?: PromptImage[] }
	| { op: "new_conversation" }
	| { op: "resume_session"; session_id: string }
	| { op: "approval_answer"; request_id: string; approved: boolean; remember: boolean }
	| {
			op: "ask_answer";
			request_id: string;
			value: string;
			/** The question the card was showing when the user answered. The
			    daemon rejects the answer if the picker has advanced past it
			    (U8), so a tap in flight during a terminal advance is never
			    recorded against the wrong question. */
			question_index: number;
	  }
	/* THE QUEUED-ASK FAMILY (design §4). `ask_respond` is ATOMIC per ask: one map
	   of question id → chosen labels, so a partial map is refused rather than
	   half-applied, and a multi-question ask settles in a single write. It goes
	   down the ordinary session command route — the same one the desktop plane
	   uses — so the phone is not a second answering implementation. */
	| { op: "ask_respond"; ask_id: string; answers: Record<string, string[]> }
	| { op: "ask_decline"; ask_id: string }
	/* Dismiss is VIEW-ONLY: it removes the row from the queue's front end and asks
	   the model nothing — no turn is bought HERE. The one thing it can still owe is
	   the deadline notice that ask never got (design `ask-nonblocking.md` §14),
	   delivered on the conversation's next run.

	   `reason` (R5) is the operator's word for WHY an OPEN ask is going away:
	   `moot` says the question stopped mattering, `answered_in_chat` says it was
	   already answered in the conversation. It is OPTIONAL because a lapsed ask's
	   one-key door sends the body it always did — the queue then records its own
	   default, and an older daemon sees exactly the frame it always accepted. */
	| { op: "ask_dismiss"; ask_id: string; reason?: "moot" | "answered_in_chat" }
	| { op: "snapshot" }
	/* THE TURN-SUPPLEMENT FAMILY (memo §2.7). Additive ops the runtime's dispatch
	   answers with its own receipt (`cancelled` / `steering` / `restarting` / the
	   neutral `already finished`), carried over the SAME session command route
	   every other mutation uses — the relay scopes them to the session in the
	   URL and the anchor+job pair in the frame, and forwards them to the live
	   runtime. `anchor` is the answer the block hangs under; `job` is the id the
	   press names. Never authority-increasing: `cancel` cuts the session's own
	   background work, `steer`/`restart` inject only the instruction the next
	   attempt runs with. */
	| { op: "supplement_cancel"; anchor: string; job: string }
	| { op: "supplement_steer"; anchor: string; job: string; text: string }
	| { op: "supplement_restart"; anchor: string; job: string };

/* ---- projects (GET/POST/DELETE ``/api/projects…``) ------------------------ */

/* The wire shapes below mirror the daemon's project payloads, which are the
   desktop wire models (``local_operator/server/models/desktop_projects.py``)
   dumped to JSON — one derivation of derived status and staleness, shared by
   every surface. Two fields are worth naming:

   * ``milestones[].status`` is DERIVED server-side (``completed`` when
     ``completed_at`` is set, else ``overdue`` when the target date has passed,
     else ``upcoming``); the client never computes it, so a chip here and a line
     in a tool result cannot disagree about which milestone is late.
   * ``progress_stale`` is the server's one four-hour verdict, read only for
     in-flight records (`planning`/`active`/`qa`/`validation`; settled rows
     never read stale) — the same derivation the
     completion-time check reads, so the phone's badge and the agent's nudge can
     never disagree about one record. */

/** The project's status word; an unknown status from a newer build passes
    through as its own string (the union is the shipped vocabulary, not a
    parse bar). The seven words mirror `PROJECT_STATUSES` in
    `local_operator/projects.py` — keep in step with the daemon. */
export type ProjectStatus =
	| "planning"
	| "active"
	| "qa"
	| "validation"
	| "paused"
	| "done"
	| "archived";

/** One milestone, with its DERIVED status — see the note above. */
export interface ProjectMilestone {
	name: string;
	target_date: string | null;
	completed_at: string | null;
	status: "completed" | "overdue" | "upcoming";
}

/** One row of the listing / board — the fields those views paint. */
export interface ProjectSummary {
	id: string;
	name: string;
	description: string;
	status: string;
	tags: string[];
	start_date: string | null;
	target_date: string | null;
	completed_at: string | null;
	estimate: number | null;
	estimate_unit: string;
	milestones_completed: number;
	milestones_total: number;
	sessions: number;
	/** Live linked sessions, from one machine-wide runtime scan per listing. */
	live_sessions: number;
	progress_stale: boolean;
	progress_updated_at: number | null;
	updated_at: number;
}

/** The full record — the detail sheet's read. NOT an extension of
    ``ProjectSummary``: ``sessions`` changes MEANING between the two (a count on
    the summary, the id list on the view), so the two shapes are kept apart
    rather than made to lie in a hierarchy. */
export interface ProjectView {
	id: string;
	name: string;
	description: string;
	status: string;
	progress: string;
	progress_updated_at: number | null;
	progress_reported_by: string;
	progress_stale: boolean;
	tags: string[];
	sessions: string[];
	/** The "filed by" ids (schema 2) — provenance, never work, and never counted
	    by the `sessions` field or the live-session counts. Optional because an
	    older daemon omits it entirely; a reader normalises with `?? []`. The
	    sheet needs it for two things the work list alone cannot answer: whether
	    a candidate session is a FILED link (linking it again would move it into
	    the work set) and how much of the store's shared cap this project has
	    already spent. */
	coordination_sessions?: string[];
	created_at: number;
	updated_at: number;
	start_date: string | null;
	target_date: string | null;
	completed_at: string | null;
	estimate: number | null;
	estimate_unit: string;
	milestones: ProjectMilestone[];
}

export interface ProjectLinkedSession {
	session_id: string;
	/** ``work`` (the default, drives the stream and the liveness counts) or
	    ``coordination`` (a "filed by" id — provenance only, and the reason
	    ``runtime`` below is null). Optional because an older daemon omits it;
	    a reader normalises with ``?? "work"``. */
	role?: "work" | "coordination";
	exists: boolean;
	title: string | null;
	created_at: number | null;
	archived: boolean;
	/** The runtime facts for a WORK link; **null for a coordination row** — a
	    "filed by" id carries none of them, and the wire sends the key with a
	    null value rather than omitting it. A reader must test the role before
	    touching `runtime`: the field is not merely absent for a filing, and a
	    dereference is a crash (this rig caught one). */
	runtime: {
		/** ``live`` / ``wedged`` / ``stale`` / ``stopped`` — or an unknown word
		    from a newer build, which the row renders verbatim. */
		state: string;
		busy?: boolean | null;
		heartbeat_age_s?: number | null;
		pid?: number | null;
	} | null;
	/** ``null`` means UNKNOWN (no roster sidecar), never zero. */
	subagents: { running: number; settled: number; names: string[] } | null;
	/** ``null`` means UNKNOWN (no persisted snapshot), never zero. */
	todos: { open: number; total: number } | null;
}

/* ---------------------------------------------------------------------------
 * Library (design §6.3, frozen backend contract at 98d7d3471d)
 *
 * The wire row is the shared service's projection with `display=True`: `ref.path`
 * is always null on this plane and `display_path` is the only spelling the phone
 * ever sees. Types mirror the row exactly — the screen derives nothing the
 * service did not decide (ordering, origin group, effective name).
 * ------------------------------------------------------------------------- */

export type LibraryTag = {
	id: string;
	name: string;
	category: string;
	/** Assigned-asset count, present on the tag list but not on a row's tags. */
	count?: number;
};

export type LibraryOccurrence = {
	session_id: string;
	session_title: string;
	origin: string;
	tool: string;
	at: number;
	intent: string | null;
	first_seq: number;
	last_seq: number;
	child_id: string | null;
	label: string | null;
};

export type LibraryChatLink = {
	session_id: string;
	title: string;
	updated_at: number;
};

export type LibraryPreview = {
	state: "ready" | "unsupported";
	mime_type: string;
	pages: number | null;
};

export interface LibraryAsset {
	id: string;
	ref: {
		type: "path" | "artifact";
		/** Always null on the phone projection. Kept in the type so a bug that
		    starts serving it is visible rather than silently accepted. */
		path: string | null;
		display_path: string;
		digest: string | null;
		content_type: string;
	};
	name: string;
	derived_name: string;
	description: string;
	kind: string;
	category: string;
	origin: string;
	origin_group: "generated" | "created" | "mentioned";
	origins: string[];
	tags: LibraryTag[];
	primary_tag: string | null;
	size_bytes: number | null;
	width: number | null;
	height: number | null;
	duration_s: number | null;
	created_at: number;
	modified_at: number;
	last_seen_at: number;
	exists: boolean;
	highlighted: boolean;
	highlight_why: string | null;
	occurrences: LibraryOccurrence[];
	session_count: number;
	chat: LibraryChatLink | null;
	preview: LibraryPreview;
	organized: { at: number; by: string | null; confidence: number | null } | null;
	locked: boolean;
	favorite: boolean;
	archived: boolean;
}

export interface LibraryListing {
	state: "ready" | "building";
	revision: number;
	total: number;
	counts: {
		category: Record<string, number>;
		origin_group: Record<string, number>;
		kind: Record<string, number>;
	};
	tags: LibraryTag[];
	rows: LibraryAsset[];
	next_cursor: string | null;
	cursor_reset: boolean;
	scan: { sessions_total: number; sessions_scanned: number };
}

export interface LibraryFacets {
	state: "ready" | "building";
	revision: number;
	total: number;
	counts: LibraryListing["counts"];
	tags: LibraryTag[];
	scan: LibraryListing["scan"];
}

/* ------------------------------------------------------------------ */
/* Notifications inbox (docs/design/notifications-inbox.md §5.4)        */
/* ------------------------------------------------------------------ */

/** The list frame's `notifications` block: the inbox badge, read per frame.

    THREE STATES, and the difference is load-bearing (decision D16: "a missing
    or unknown count renders nothing, never 0"):
    - key ABSENT on the frame: this relay predates the inbox routes. The store
      keeps `undefined`, and the drawer offers no destination at all.
    - `{}`: the relay serves the inbox but could not read its store this frame.
      The destination stays (its screen says why), the badge shows nothing.
    - the four numbers: the desktop's own `notifications.items.counts`. */
export interface NotificationsBlock {
	unread_count?: number;
	waiting_count?: number;
	waiting_unread_count?: number;
	high_water?: number;
}

export interface NotificationSessionFacts {
	id: string;
	title: string;
	agent_id: string;
	live: boolean;
	live_state: string;
	/** Detail answers only. */
	cwd?: string;
}

export interface NotificationProjectFacts {
	key: string;
	name: string;
	status: string;
}

/** One reel row, the normalized item shape (contract §2.2) as #2939 serves it.
    Timestamps are epoch MILLISECONDS (unlike the session list's seconds). */
export interface NotificationItem {
	/** `n_<16 base32>` for a notify item, `ask:<session_id>:<ask_id>` for an ask. */
	id: string;
	source: "notify" | "ask";
	priority: "high" | "normal" | "low";
	title: string;
	excerpt: string;
	created_at: number;
	updated_at: number;
	seq: number;
	/** The ack token every write must echo (an ask is always 1). */
	revision: number;
	read: boolean;
	read_via: string | null;
	dismissed: boolean;
	repeat_count: number;
	key?: string;
	anchor_id?: string;
	session: NotificationSessionFacts | null;
	projects: NotificationProjectFacts[] | null;
	ask: {
		ask_id: string;
		status: string;
		deadline_at: number;
		question_count: number;
		dismissible: boolean;
	} | null;
	actions: { dismiss: boolean; answer: boolean; read: boolean };
	/** Relay-only, like `/api/asks`: local runtime and local transcript facts. */
	runtime_live?: boolean;
	durable?: boolean;
	/** Present only for typed receipts. Open must use their receipt-qualified reader. */
	receipt_open_available?: boolean;
	receipt_open_status?: "available" | "unverified" | "denied";
	/** Detail answers only. */
	body_md?: string;
	links?: { label: string; url: string }[];
}

/** A `{id, revision}` pair: what the reader saw, and so what a write may touch. */
export interface NotificationToken {
	id: string;
	revision: number;
}

export interface NotificationsPage {
	items: NotificationItem[];
	/** Live asks, first page only (asks are not paged). */
	waiting?: NotificationItem[];
	/** Every token this page rendered; bulk writes echo the union they loaded. */
	observed: NotificationToken[];
	next_cursor: string | null;
	unread_count: number;
	waiting_count: number;
	waiting_unread_count: number;
	/** The conservative `through_seq` boundary for a bulk write over this read. */
	high_water: number;
}

export interface NotificationDetail {
	item: NotificationItem;
	history: { revision: number; at: number; title: string; excerpt: string }[];
	session: NotificationSessionFacts;
	anchor: { id: string; excerpt: string } | null;
	projects: NotificationProjectFacts[] | null;
	asks: PendingAsk[];
}

export type NotificationSkipReason = "live_ask" | "stale_revision" | "unknown" | "already";

/** `PATCH /api/notifications`: per-id verdicts plus the badge after the write. */
export interface NotificationsReceipt extends NotificationsBlock {
	changed: string[];
	skipped: { id: string; reason: NotificationSkipReason | string }[];
}
