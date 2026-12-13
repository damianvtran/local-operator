/**
 * Inline session-mention pill (`[Name](session://<session_id>)`) and its
 * lazy-mounted hover card for the mobile relay web UI.
 *
 * PERFORMANCE
 * ===========
 * Each pill subscribes to ONE row via `useSessionSummary(sessionId)` (O(1) Map
 * lookup backed by structural row reuse in `store.ts`). Unrelated 30 Hz stream
 * ticks keep unchanged rows referentially identical, so unrelated pills do not
 * re-render. The hover card mounts into a portal ONLY while open (zero DOM
 * nodes and zero global listeners at rest).
 *
 * INTERACTION
 * ===========
 * - Click / tap navigates to `#/s/<sessionId>` (no-op if already viewing that
 *   session). Touch taps navigate directly with no hover-trap double tap.
 * - Non-touch pointer hover and keyboard focus open a viewport-clamped hover
 *   card with untruncated title, live status, model, folder, relative time,
 *   remote device (when remote), and mono session id with a Copy button.
 * - At most one hover card is open at a time (module-level coordinator), and
 *   scrolling, Escape, or blur dismisses it immediately.
 */
import {
	createContext,
	memo,
	useCallback,
	useContext,
	useEffect,
	useId,
	useLayoutEffect,
	useRef,
	useState,
	type ReactNode,
} from "react";
import { createPortal } from "react-dom";
import { formatEffort, formatRelative } from "../lib/format";
import {
	sessionMentionLabel,
	sessionMentionStatus,
	shortenMentionPath,
	type SessionMentionStatus,
} from "../lib/session-mentions";
import { navigate } from "../router";
import { messageRuntime, useSessionSummary } from "../store";
import type { SessionSummary } from "../types";
import { Spinner } from "./spinner";

/* ------------------------------------------------------------------ */
/* Current-session host context                                       */
/* ------------------------------------------------------------------ */

const CurrentSessionContext = createContext<string | null>(null);

export function SessionMentionProvider({
	currentSessionId,
	children,
}: {
	currentSessionId: string;
	children: ReactNode;
}) {
	return (
		<CurrentSessionContext.Provider value={currentSessionId}>
			{children}
		</CurrentSessionContext.Provider>
	);
}

export function useCurrentSessionId(): string | null {
	return useContext(CurrentSessionContext);
}

/* ------------------------------------------------------------------ */
/* Single-open-card coordinator (zero external deps)                  */
/* ------------------------------------------------------------------ */

let activeCardClose: (() => void) | null = null;

function claimOpenCard(close: () => void): void {
	if (activeCardClose && activeCardClose !== close) activeCardClose();
	activeCardClose = close;
}

function releaseOpenCard(close: () => void): void {
	if (activeCardClose === close) activeCardClose = null;
}

const HOVER_OPEN_MS = 120;
const HOVER_CLOSE_MS = 140;
const COPIED_MS = 2000;
const VIEWPORT_MARGIN = 8;
const CARD_GAP = 6;

async function copySessionId(sessionId: string): Promise<boolean> {
	try {
		await navigator.clipboard.writeText(sessionId);
		return true;
	} catch {
		try {
			const input = document.createElement("textarea");
			input.value = sessionId;
			input.setAttribute("readonly", "");
			input.style.position = "fixed";
			input.style.opacity = "0";
			document.body.appendChild(input);
			input.select();
			const ok = typeof document.execCommand === "function" && document.execCommand("copy");
			document.body.removeChild(input);
			return ok;
		} catch {
			return false;
		}
	}
}

function statusText(status: SessionMentionStatus): string | null {
	switch (status) {
		case "running":
			return messageRuntime.t("relay.chrome.session.subtitle.working_plain");
		case "attention":
			return messageRuntime.t("relay.chrome.session.subtitle.waiting");
		case "degraded":
			return messageRuntime.t("relay.chrome.session.subtitle.not_answering");
		case "error":
			return messageRuntime.t("relay.chrome.row.error");
		case "unread":
			return messageRuntime.t("relay.chrome.list.section.unread");
		case "ended":
			return messageRuntime.t("relay.chrome.session.subtitle.ended");
		case "idle":
			return messageRuntime.t("relay.chrome.session.subtitle.idle");
		case "unknown":
			return null;
	}
}

/** Distinct shape + semantic token per live status (survives greyscale/CVD). */
function StatusGlyph({ status }: { status: SessionMentionStatus }) {
	switch (status) {
		case "running":
			return (
				<span aria-hidden="true" className="inline-flex shrink-0 items-center">
					<Spinner />
				</span>
			);
		case "attention":
			return (
				<svg
					aria-hidden="true"
					viewBox="0 0 12 12"
					className="size-3 shrink-0 text-warning"
					fill="none"
					stroke="currentColor"
					strokeWidth={1.5}
					strokeLinecap="round"
					strokeLinejoin="round"
				>
					<path d="M6 1.5 10.8 10H1.2L6 1.5Z" />
					<path d="M6 5v2.2" />
					<circle cx="6" cy="8.6" r="0.4" fill="currentColor" stroke="none" />
				</svg>
			);
		case "degraded":
		case "error":
			return (
				<svg
					aria-hidden="true"
					viewBox="0 0 12 12"
					className="size-3 shrink-0 text-danger"
					fill="none"
					stroke="currentColor"
					strokeWidth={1.5}
					strokeLinecap="round"
					strokeLinejoin="round"
				>
					<circle cx="6" cy="6" r="4.5" />
					<path d="M4.4 4.4 7.6 7.6M7.6 4.4 4.4 7.6" />
				</svg>
			);
		case "unread":
			return <span aria-hidden="true" className="size-1.5 shrink-0 rounded-full bg-accent" />;
		case "idle":
		case "ended":
		case "unknown":
			return (
				<svg
					aria-hidden="true"
					viewBox="0 0 12 12"
					className="size-3 shrink-0 text-ink-dim"
					fill="none"
					stroke="currentColor"
					strokeWidth={1.3}
					strokeLinecap="round"
					strokeLinejoin="round"
				>
					<rect x="1.5" y="2.2" width="9" height="7.6" rx="1.6" />
					<path d="M3.6 5.2 5.2 6.5 3.6 7.8M6.2 7.8h2.2" />
				</svg>
			);
	}
}

function SessionHoverCard({
	cardId,
	sessionId,
	label,
	row,
	status,
	statusLabel,
	anchorRef,
	cardRef,
	onPointerEnter,
	onPointerLeave,
	onBlur,
	onEscape,
}: {
	cardId: string;
	sessionId: string;
	label: string;
	row: SessionSummary | undefined;
	status: SessionMentionStatus;
	statusLabel: string | null;
	anchorRef: React.RefObject<HTMLButtonElement | null>;
	cardRef: React.RefObject<HTMLDivElement | null>;
	onPointerEnter: (event: React.PointerEvent<HTMLDivElement>) => void;
	onPointerLeave: (event: React.PointerEvent<HTMLDivElement>) => void;
	onBlur: (event: React.FocusEvent<HTMLDivElement>) => void;
	onEscape: () => void;
}) {
	const [copied, setCopied] = useState(false);

	useEffect(() => {
		if (!copied) return;
		const timer = window.setTimeout(() => setCopied(false), COPIED_MS);
		return () => window.clearTimeout(timer);
	}, [copied]);

	const place = useCallback(() => {
		const anchor = anchorRef.current;
		const card = cardRef.current;
		if (!anchor || !card) return;
		const rect = anchor.getBoundingClientRect();
		const width = card.offsetWidth || 288;
		const height = card.offsetHeight || 96;
		const vw = window.innerWidth || 1024;
		const vh = window.innerHeight || 768;

		let left = rect.left + rect.width / 2 - width / 2;
		left = Math.max(VIEWPORT_MARGIN, Math.min(left, vw - width - VIEWPORT_MARGIN));

		let top = rect.top - CARD_GAP - height;
		if (top < VIEWPORT_MARGIN) top = rect.bottom + CARD_GAP;
		top = Math.max(VIEWPORT_MARGIN, Math.min(top, vh - height - VIEWPORT_MARGIN));

		card.style.left = `${Math.round(left)}px`;
		card.style.top = `${Math.round(top)}px`;
	}, [anchorRef, cardRef]);

	useLayoutEffect(() => {
		place();
	}, [place, label, row, status]);

	useEffect(() => {
		const onKey = (event: KeyboardEvent) => {
			if (event.key === "Escape") {
				event.stopPropagation();
				onEscape();
			}
		};
		const onScrollOrResize = () => onEscape();
		document.addEventListener("keydown", onKey);
		window.addEventListener("scroll", onScrollOrResize, true);
		window.addEventListener("resize", onScrollOrResize);
		return () => {
			document.removeEventListener("keydown", onKey);
			window.removeEventListener("scroll", onScrollOrResize, true);
			window.removeEventListener("resize", onScrollOrResize);
		};
	}, [onEscape]);

	const modelText = row?.model_label
		? row.effort
			? `${row.model_label} · ${formatEffort(row.effort)}`
			: row.model_label
		: "";
	const folderText = row?.cwd ? shortenMentionPath(row.cwd) : "";
	const updatedText = row && row.mtime > 0 ? formatRelative(row.mtime) : "";
	const remoteText =
		row?.locality === "remote" && row.owner_device_name
			? messageRuntime.t("relay.session_mentions.remote_device", {
					device: row.owner_device_name,
				})
			: "";

	const content = (
		<div
			ref={cardRef}
			id={cardId}
			data-session-mention-card={sessionId}
			aria-label={label}
			onPointerEnter={onPointerEnter}
			onPointerLeave={onPointerLeave}
			onBlur={onBlur}
			className="fixed top-0 left-0 z-50 w-72 max-w-[calc(100vw-16px)] rounded-md border border-hairline bg-elevated p-2.5 text-meta text-ink shadow-overlay"
		>
			<div className="flex items-start justify-between gap-2">
				<span className="line-clamp-2 min-w-0 text-body-sm font-medium break-words text-ink">
					<bdi>{label}</bdi>
				</span>
				{statusLabel ? (
					<span className="inline-flex shrink-0 items-center gap-1 rounded-full bg-surface px-1.5 py-0.5 text-meta leading-none text-ink-muted">
						<StatusGlyph status={status} />
						<span>{statusLabel}</span>
					</span>
				) : null}
			</div>

			{row ? (
				modelText || folderText || updatedText || remoteText ? (
					<div className="mt-1.5 flex flex-col gap-0.5 text-meta text-ink-muted">
						{modelText ? (
							<div className="flex min-w-0 items-center gap-1.5">
								<span className="min-w-0 truncate" dir="ltr">
									{modelText}
								</span>
							</div>
						) : null}
						{folderText ? (
							<div className="flex min-w-0 items-center gap-1.5">
								<span className="min-w-0 truncate font-mono text-mono-sm" dir="ltr">
									{folderText}
								</span>
							</div>
						) : null}
						{remoteText || updatedText ? (
							<div className="flex min-w-0 items-center gap-1.5 text-ink-dim">
								{remoteText ? (
									<span className="min-w-0 truncate">
										<bdi>{remoteText}</bdi>
									</span>
								) : null}
								{remoteText && updatedText ? <span aria-hidden="true">·</span> : null}
								{updatedText ? <span className="shrink-0">{updatedText}</span> : null}
							</div>
						) : null}
					</div>
				) : null
			) : (
				<p className="mt-1.5 text-meta text-ink-muted">
					{messageRuntime.t("relay.session_mentions.open_hint")}
				</p>
			)}

			<div className="mt-2 flex items-center justify-between gap-2 border-t border-hairline pt-1.5">
				<span dir="ltr" className="min-w-0 truncate font-mono text-mono-sm text-ink-dim">
					{sessionId}
				</span>
				<button
					type="button"
					data-testid="session-mention-copy-id"
					aria-label={messageRuntime.t("relay.session_mentions.copy_id_label", { id: sessionId })}
					onClick={(event) => {
						event.stopPropagation();
						void copySessionId(sessionId).then((ok) => {
							if (ok) setCopied(true);
						});
					}}
					className="shrink-0 cursor-pointer rounded-xs bg-surface px-1.5 py-0.5 text-meta text-ink-muted transition-colors hover:text-ink active:bg-sunken"
				>
					{copied
						? messageRuntime.t("relay.asks.id.copied")
						: messageRuntime.t("relay.asks.card.command.copy")}
				</button>
			</div>
			<span aria-live="polite" className="sr-only">
				{copied ? messageRuntime.t("relay.asks.id.copied_named", { id: sessionId }) : ""}
			</span>
		</div>
	);

	return typeof document !== "undefined" ? createPortal(content, document.body) : null;
}

export const SessionMentionPill = memo(function SessionMentionPill({
	sessionId,
	fallbackLabel,
}: {
	sessionId: string;
	fallbackLabel: string;
}) {
	const row = useSessionSummary(sessionId);
	const currentSessionId = useCurrentSessionId();
	const isCurrent = currentSessionId === sessionId;
	const label = sessionMentionLabel(sessionId, fallbackLabel, row?.conversation_name);
	const status = sessionMentionStatus(row);
	const statusLabel = statusText(status);

	const cardId = useId();
	const [open, setOpen] = useState(false);
	const pillRef = useRef<HTMLButtonElement>(null);
	const cardRef = useRef<HTMLDivElement>(null);
	const openTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
	const closeTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
	const lastPointerType = useRef<string>("");

	const clearTimers = useCallback(() => {
		if (openTimer.current !== null) {
			clearTimeout(openTimer.current);
			openTimer.current = null;
		}
		if (closeTimer.current !== null) {
			clearTimeout(closeTimer.current);
			closeTimer.current = null;
		}
	}, []);

	const closeNow = useCallback(() => {
		clearTimers();
		releaseOpenCard(closeNow);
		setOpen(false);
	}, [clearTimers]);

	const openNow = useCallback(() => {
		clearTimers();
		claimOpenCard(closeNow);
		setOpen(true);
	}, [clearTimers, closeNow]);

	const scheduleOpen = useCallback(() => {
		clearTimers();
		openTimer.current = setTimeout(openNow, HOVER_OPEN_MS);
	}, [clearTimers, openNow]);

	const scheduleClose = useCallback(() => {
		clearTimers();
		closeTimer.current = setTimeout(closeNow, HOVER_CLOSE_MS);
	}, [clearTimers, closeNow]);

	useEffect(() => closeNow, [closeNow]);

	const ariaLabel = isCurrent
		? messageRuntime.t("relay.session_mentions.pill_label_current", { name: label })
		: statusLabel
			? messageRuntime.t("relay.session_mentions.pill_label", {
					name: label,
					status: statusLabel,
				})
			: messageRuntime.t("relay.session_mentions.pill_label_unknown", { name: label });

	const handleBlur = (event: React.FocusEvent<HTMLElement>) => {
		const next = event.relatedTarget as Node | null;
		if (next && (pillRef.current?.contains(next) || cardRef.current?.contains(next))) return;
		closeNow();
	};

	return (
		<>
			<button
				ref={pillRef}
				type="button"
				data-testid="session-mention-pill"
				data-session-mention={sessionId}
				data-session-status={status}
				aria-label={ariaLabel}
				aria-describedby={open ? cardId : undefined}
				aria-current={isCurrent ? "page" : undefined}
				onPointerDown={(event) => {
					lastPointerType.current = event.pointerType;
					if (event.pointerType === "touch") closeNow();
				}}
				onPointerEnter={(event) => {
					if (event.pointerType === "touch") return;
					scheduleOpen();
				}}
				onPointerLeave={(event) => {
					if (event.pointerType === "touch") return;
					scheduleClose();
				}}
				onFocus={() => {
					/* Touch tap navigates directly without popping a hover card. */
					if (lastPointerType.current === "touch") return;
					let focusVisible = true;
					try {
						focusVisible = pillRef.current?.matches(":focus-visible") ?? true;
					} catch {
						focusVisible = true;
					}
					if (focusVisible) openNow();
				}}
				onBlur={handleBlur}
				onKeyDown={(event) => {
					if (event.key === "Escape" && open) {
						event.stopPropagation();
						closeNow();
					}
				}}
				onClick={() => {
					closeNow();
					if (isCurrent) return;
					navigate(`/s/${encodeURIComponent(sessionId)}`);
				}}
				className="inline-flex max-w-[12rem] cursor-pointer items-center gap-1 rounded-full border border-hairline bg-elevated px-1.5 py-[2px] align-baseline text-meta leading-none font-medium text-ink transition-colors hover:border-hairline-strong hover:bg-surface active:bg-surface"
			>
				<StatusGlyph status={status} />
				<span className="min-w-0 truncate">
					<bdi>{label}</bdi>
				</span>
			</button>
			{open ? (
				<SessionHoverCard
					cardId={cardId}
					sessionId={sessionId}
					label={label}
					row={row}
					status={status}
					statusLabel={statusLabel}
					anchorRef={pillRef}
					cardRef={cardRef}
					onPointerEnter={(event) => {
						if (event.pointerType === "touch") return;
						clearTimers();
					}}
					onPointerLeave={(event) => {
						if (event.pointerType === "touch") return;
						scheduleClose();
					}}
					onBlur={handleBlur}
					onEscape={closeNow}
				/>
			) : null}
		</>
	);
});
