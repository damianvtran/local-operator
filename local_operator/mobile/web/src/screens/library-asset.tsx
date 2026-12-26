/**
 * Library asset detail (`#/library/a/:assetId`).
 *
 * A full screen rather than a sheet, because the route is deep-linkable and the
 * composer at the bottom is a real destination: the phone can return here from
 * a session, and an in-app link can name one asset. The screen renders what the
 * relay knows, previews by kind, and keeps the one composer this surface has.
 *
 * PREVIEW HONESTY (design §6.3 / recon §5):
 * - image, audio, video → the bytes route (Range-capable, inline, nosniff);
 * - markdown / text / code → fetched text, the markdown renderer for `.md`;
 * - html → a fetched `data:` document in a `sandbox=""` frame (the page's CSP
 *   only allows `frame-src data:` and the relay also stamps `CSP: sandbox`);
 * - PDF / PPTX / spreadsheets / other → a genuine open/download row. No frame
 *   is promised that the CSP and `Content-Disposition` forbid.
 *
 * The composer sends the asset's identity as the first message, then the
 * reader's words, records the asset↔session link and navigates to the session.
 * If the send cannot be proven, the same text lands in that session's draft —
 * the app's existing convention — so nothing typed is lost.
 */
import { contentDir } from "../lib/content-direction";
import { useEffect, useRef, useState } from "react";
import {
	getLibraryAsset,
	libraryBytesUrl,
	libraryWaveformUrl,
	linkLibraryChat,
} from "../api";
import { useSessionStart } from "../lib/session-start";
import { useSessionPrewarm } from "../lib/session-prewarm";
import { hasPendingContinuation, submitContinuation } from "../continuation-command";
import { capturePrivateScope } from "../private-storage";
import { MetadataSheet } from "../components/library/metadata-sheet";
import { SoundPlayer, useWaveformPeaks } from "../components/sound-player";
import { Button } from "../components/ui/button";
import { Markdown } from "../components/markdown";
import { columnCap } from "../lib/column";
import { cn } from "../lib/cn";
import { assetPrompt, formatBytes, kindLabel, originLabel } from "../lib/library";
import { formatRelative } from "../lib/format";
import { navigate, navigateUp, useRouteGuard } from "../router";
import { getDraft, messageRuntime, retainSessionListStream, setDraft, useDraft, useLocaleSnapshot } from "../store";
import type { LibraryAsset } from "../types";

const TEXT_PREVIEW_LIMIT = 32_000;
const HTML_PREVIEW_LIMIT = 512_000;

type TextState = { state: "loading" } | { state: "error" } | { state: "ready"; text: string };

function useAssetText(asset: LibraryAsset | null, limit: number): TextState {
	const [value, setValue] = useState<TextState>({ state: "loading" });
	useEffect(() => {
		if (!asset) return;
		let live = true;
		const controller = new AbortController();
		setValue({ state: "loading" });
		fetch(libraryBytesUrl(asset.id), {
			credentials: "include",
			signal: controller.signal,
		})
			.then(async (response) => {
				if (!response.ok) throw new Error(String(response.status));
				const raw = await response.text();
				if (!live) return;
				setValue({ state: "ready", text: raw.slice(0, limit) });
			})
			.catch(() => {
				if (live) setValue({ state: "error" });
			});
		return () => {
			live = false;
			controller.abort();
		};
	}, [asset]);
	return value;
}

function Preview({ asset }: { asset: LibraryAsset }) {
	const text = useAssetText(
		["text", "markdown", "code", "html"].includes(asset.kind) ? asset : null,
		asset.kind === "html" ? HTML_PREVIEW_LIMIT : TEXT_PREVIEW_LIMIT,
	);
	/* The waveform is fetched only for an audio asset and only once the screen
	   mounted it (the screen IS the near-viewport gate: one asset, one view). */
	const peaks = useWaveformPeaks(libraryWaveformUrl(asset.id), asset.kind === "audio");

	if (!asset.exists) {
		return (
			<div className="rounded-md border border-hairline bg-sunken p-4 text-center text-body-sm text-ink-muted">
				The file this entry names is no longer on this machine.
			</div>
		);
	}

	if (asset.kind === "image") {
		return (
			<img
				src={libraryBytesUrl(asset.id)}
				alt={asset.name}
				className="w-full rounded-md bg-sunken object-contain"
				style={columnCap(0.55)}
			/>
		);
	}

	if (asset.kind === "video") {
		return (
			<video
				controls
				preload="metadata"
				src={libraryBytesUrl(asset.id)}
				className="w-full rounded-md bg-sunken"
				style={columnCap(0.55)}
			/>
		);
	}

	if (asset.kind === "audio") {
		/* THE shared mobile player, full variant: the asset screen is where the
		   sound gets the whole column. The old native `<audio controls>` is gone
		   — one player per platform, not a browser widget beside it. */
		return (
			<SoundPlayer
				variant="full"
				src={libraryBytesUrl(asset.id)}
				peaks={peaks}
				label={asset.name}
				durationHint={asset.duration_s ?? 0}
			/>
		);
	}

	if (asset.kind === "markdown" || asset.kind === "text" || asset.kind === "code") {
		if (text.state === "loading") return <p className="text-body-sm text-ink-dim">loading preview…</p>;
		if (text.state === "error") return <p className="text-body-sm text-danger">Couldn&apos;t load this file.</p>;
		return asset.kind === "markdown" ? (
			<div className="rounded-md border border-hairline bg-surface p-3">
				<Markdown text={text.text} />
			</div>
		) : (
			<pre dir="ltr" className="lo-scroll max-h-[50vh] overflow-auto rounded-md bg-sunken p-3 font-mono text-mono-sm whitespace-pre-wrap text-ink">
				{text.text}
			</pre>
		);
	}

	if (asset.kind === "html") {
		if (text.state === "loading") return <p className="text-body-sm text-ink-dim">loading preview…</p>;
		if (text.state === "error") return <p className="text-body-sm text-danger">Couldn&apos;t load this file.</p>;
		const frame = `data:text/html;charset=utf-8,${encodeURIComponent(text.text.slice(0, HTML_PREVIEW_LIMIT))}`;
		return (
			<iframe
				title={`${asset.name} preview`}
				sandbox=""
				src={frame}
				className="h-[50vh] w-full rounded-md border border-hairline bg-surface"
			/>
		);
	}

	/* Everything else is an honest fallback, not a failed preview. */
	const note =
		asset.kind === "pdf"
			? "PDF previews aren't rendered on this relay. Open or download it below."
			: asset.kind === "pptx"
				? "Slide rendering isn't available on this phone. Download it or open it on desktop."
				: "This kind has no in-app preview. Open or download it below.";
	return (
		<div className="flex flex-col items-center gap-2 rounded-md border border-hairline bg-sunken p-4 text-center">
			<span className="font-mono text-mono text-ink-muted">{kindLabel(asset.kind)}</span>
			<p className="text-body-sm text-ink-muted">{note}</p>
			<div className="flex gap-2">
				<a
					href={libraryBytesUrl(asset.id)}
					target="_blank"
					rel="noreferrer"
					className="inline-flex min-h-11 items-center rounded-md border border-control bg-surface px-3 text-body-sm text-ink active:bg-elevated"
				>
					open
				</a>
				<a
					href={libraryBytesUrl(asset.id, true)}
					className="inline-flex min-h-11 items-center rounded-md border border-control bg-surface px-3 text-body-sm text-ink active:bg-elevated"
				>
					download
				</a>
			</div>
		</div>
	);
}

// The work belongs to the asset, not a particular visit to the reader.
// Only the initiating visit may navigate; a rejoining visit observes the
// result and updates its draft and target without issuing a second Start.
interface AssetFlight {
	sameScope: ReturnType<typeof capturePrivateScope>;
	done: Promise<{ sessionId?: string; notice?: string }>;
}
const assetFlights = new Map<string, AssetFlight>();
function flightFor(id: string) {
	const flight = assetFlights.get(id);
	return flight?.sameScope(true) ? flight : undefined;
}

export function LibraryAssetScreen({ assetId }: { assetId: string }) {
	/* Repaint on a live language write (QA Q-1): `t()` alone never re-renders. */
	useLocaleSnapshot();
	const [asset, setAsset] = useState<LibraryAsset | null>(null);
	const [loading, setLoading] = useState(true);
	const [error, setError] = useState("");
	const [editOpen, setEditOpen] = useState(false);
	const draftKey = `library:${assetId}`;
	const [draft, setDraftText] = useDraft(draftKey);
	const [sending, setSending] = useState(() => !!flightFor(assetId));
	const [target, setTarget] = useState("");
	const [notice, setNotice] = useState("");
	const composerRef = useRef<HTMLTextAreaElement>(null);
	const { start: startSession, held, openHeld } = useSessionStart(draftKey);
	const stillHere = useRouteGuard();
	// A direct asset link need not have visited the list or paired for approvals.
	useEffect(() => retainSessionListStream(), []);
	const prewarm = useSessionPrewarm(!!asset && !sending && !held, asset?.chat?.session_id || target || undefined, composerRef);

	const load = async (id: string) => {
		setLoading(true);
		try {
			setAsset(await getLibraryAsset(id));
			setError("");
		} catch (e) {
			setError(String((e as Error).message ?? e));
		} finally {
			setLoading(false);
		}
	};

	useEffect(() => {
		void load(assetId);
	}, [assetId]);

	useEffect(() => {
		const flight = flightFor(assetId);
		if (!flight) return;
		let watching = true;
		void flight.done.then(result => {
			if (!watching || !flight.sameScope(true)) return;
			setSending(false);
			setTarget(result.sessionId ?? "");
			setNotice(result.notice ?? "");
			// Read through: the original visit only cleared its own submission.
			setDraftText(getDraft(draftKey));
		});
		return () => { watching = false; };
	}, [assetId]);

	const deliver = async (asset: LibraryAsset, sameScope: AssetFlight["sameScope"]) => {
		const text = assetPrompt(asset, draft.trim());
		let sessionId = asset.chat?.session_id || target;
		try {
			if (!sessionId) {
				sessionId = (await startSession()).session_id;
				if (!sameScope(true)) return { notice: messageRuntime.t("relay.pairing.error.network") };
			}
			// Library is always a fresh question, never consent to retry a
			// different instruction the chat composer retained.
			if (hasPendingContinuation(sessionId)) {
				if (!getDraft(sessionId)) setDraft(sessionId, text);
				return { sessionId };
			}
			await submitContinuation(sessionId, "prompt", text);
			if (!sameScope(true)) return {};
			if (!asset.chat) {
				/* The link is recorded only after a REAL session exists; a failure
				   here must not lose the conversation the reader is heading to. */
				void linkLibraryChat(asset.id, sessionId).catch(() => undefined);
			}
			if (getDraft(draftKey) === draft) setDraftText("");
			return { sessionId };
		} catch (e) {
			if (!sameScope(true)) return {};
			if (sessionId) {
				/* The composer's own convention: a send that cannot be proven leaves
				   the words in that session's draft rather than dropping them. */
				if (!getDraft(sessionId)) setDraft(sessionId, text);
				return { sessionId };
			}
			return { notice: String((e as Error).message ?? e) };
		}
	};

	const ask = async () => {
		if (!asset || !draft.trim() || sending || flightFor(assetId)) return;
		setSending(true);
		setNotice("");
		const sameScope = capturePrivateScope();
		const flight: AssetFlight = { sameScope, done: deliver(asset, sameScope) };
		assetFlights.set(assetId, flight);
		try {
			const result = await flight.done;
			if (!sameScope() || !stillHere()) return;
			if (result.sessionId) navigate(`/s/${encodeURIComponent(result.sessionId)}`);
			else setNotice(result.notice ?? "");
		} finally {
			if (assetFlights.get(assetId) === flight) assetFlights.delete(assetId);
			setSending(false);
		}
	};

	if (loading) {
		return (
			<div className="mx-auto flex h-dvh w-full max-w-[var(--lo-column-max,28rem)] flex-col px-3 pt-[max(env(safe-area-inset-top),0.75rem)]">
				<p className="text-body-sm text-ink-dim">loading asset…</p>
			</div>
		);
	}

	if (error || !asset) {
		return (
			<div className="mx-auto flex h-dvh w-full max-w-[var(--lo-column-max,28rem)] flex-col overflow-hidden">
				<header className="flex items-center gap-2 px-2 pt-[max(env(safe-area-inset-top),0.75rem)] pb-2">
					<button
						type="button"
						onClick={() => navigateUp("/library")}
						aria-label="back to library"
						className="flex min-h-11 min-w-11 items-center justify-center rounded-sm text-ink-muted active:bg-elevated"
					>
						<span aria-hidden dir="ltr" className="lo-directional">‹</span>
					</button>
					<h1 className="text-heading text-ink">asset</h1>
				</header>
				<div className="flex flex-col items-center gap-2 px-3 py-10">
					<p role="alert" className="text-center text-body-sm text-danger">
						{error || "Asset not found."}
					</p>
					<Button variant="tonal" onClick={() => void load(assetId)}>
						Try again
					</Button>
				</div>
			</div>
		);
	}

	return (
		<div className="mx-auto flex h-dvh w-full max-w-[var(--lo-column-max,28rem)] flex-col overflow-hidden">
			<header className="flex items-center gap-1 px-2 pt-[max(env(safe-area-inset-top),0.75rem)] pb-2">
				<button
					type="button"
					onClick={() => navigateUp("/library")}
					aria-label="back to library"
					className="flex min-h-11 min-w-11 items-center justify-center rounded-sm text-ink-muted active:bg-elevated"
				>
					<span aria-hidden dir="ltr" className="lo-directional">‹</span>
				</button>
				<h1 dir={contentDir(asset.name)} className="min-w-0 flex-1 truncate px-1 text-heading text-ink">{asset.name}</h1>
				<button
					type="button"
					onClick={() => setEditOpen(true)}
					className="flex min-h-11 items-center rounded-md border border-control bg-surface px-2 text-meta text-ink-muted active:bg-elevated"
				>
					edit
				</button>
			</header>

			<main className="lo-scroll flex min-h-0 flex-1 flex-col gap-3 overflow-y-auto px-3 pb-3">
				<Preview asset={asset} />

				<section className="flex flex-wrap items-center gap-1">
					<span className="rounded-xs bg-elevated px-1 text-meta text-ink-muted">
						{originLabel(asset.origin_group)}
					</span>
					<span className="text-meta text-ink-dim">
						{kindLabel(asset.kind)}
						{asset.size_bytes ? ` · ${formatBytes(asset.size_bytes)}` : ""}
					</span>
					{asset.highlighted ? <span className="text-meta text-accent">★ highlighted</span> : null}
					{asset.favorite ? <span className="text-meta text-accent">♥ favorite</span> : null}
					{asset.organized ? (
						<span className="text-meta text-ink-dim">
							organized {formatRelative(asset.organized.at)}
						</span>
					) : (
						<span className="text-meta text-ink-dim">unorganized</span>
					)}
				</section>

				{asset.description ? (
					<p className="text-body-sm text-ink">{asset.description}</p>
				) : null}

				{asset.ref.display_path ? (
					<p data-ltr className="truncate font-mono text-mono-sm text-ink-dim">{asset.ref.display_path}</p>
				) : null}

				{asset.tags.length ? (
					<div className="flex flex-wrap gap-1">
						{asset.tags.map((tag) => (
							<span
								key={tag.id}
								className="rounded-xs bg-elevated px-1.5 py-0.5 text-meta text-ink-muted"
							>
								{tag.name}
							</span>
						))}
					</div>
				) : null}

				{asset.occurrences.length ? (
					<section className="flex flex-col gap-1">
						<h2 className="text-meta text-ink-muted">source conversations</h2>
						{asset.occurrences.map((occurrence) => (
							<button
								key={`${occurrence.session_id}:${occurrence.child_id ?? ""}`}
								type="button"
								onClick={() => navigate(`/s/${encodeURIComponent(occurrence.session_id)}`)}
								className="flex min-h-11 items-center justify-between gap-2 rounded-sm border border-hairline bg-surface px-2 text-start active:bg-elevated"
							>
								<span dir={occurrence.session_title ? contentDir(occurrence.session_title) : "ltr"} className="min-w-0 flex-1 truncate text-body-sm text-ink">
									{occurrence.session_title || occurrence.session_id}
								</span>
								<span className="text-meta text-ink-dim">{occurrence.origin}</span>
							</button>
						))}
					</section>
				) : null}

				{asset.chat ? (
					<button
						type="button"
						onClick={() => navigate(`/s/${encodeURIComponent(asset.chat?.session_id ?? "")}`)}
						className="flex min-h-11 items-center gap-2 rounded-sm border border-info-border bg-info-wash px-2 text-start text-body-sm text-info active:bg-elevated"
					>
						<span aria-hidden className="lo-directional">↳</span>
						{/* The generated label must not pick the title's direction. */}
						<span className="shrink-0">chat:</span>
						<span dir={contentDir(asset.chat.title || asset.chat.session_id)} className="min-w-0 flex-1 truncate">
							{asset.chat.title || asset.chat.session_id}
						</span>
					</button>
				) : null}

				{notice ? (
					<p role="alert" className="text-body-sm text-danger">
						{notice}
					</p>
				) : null}
			</main>

			{/* Borderless by contract: no divider, no panel fill, safe-area aware.
			    The textarea grows to three rows, then scrolls. */}
			<div className="shrink-0 bg-canvas px-3 pb-[max(env(safe-area-inset-bottom),0.5rem)] pt-1">
				<div className="flex items-end gap-2">
					<textarea
						ref={composerRef}
						value={draft}
						onChange={(event) => {
							setDraftText(event.target.value);
							prewarm.edit();
						}}
						rows={1}
						placeholder="ask about this asset…"
						aria-label="ask about this asset"
						className="max-h-[66px] min-h-11 flex-1 resize-none border-0 bg-transparent px-1 py-2 text-body text-ink outline-none placeholder:text-ink-dim"
					/>
					<button
						type="button"
						onClick={held ? openHeld : () => void ask()}
						disabled={sending || (!held && !draft.trim())}
						aria-busy={sending}
						className={cn(
							"flex min-h-11 min-w-11 items-center justify-center rounded-md text-body-sm font-medium",
							sending || (!held && !draft.trim())
								? "bg-sunken text-ink-disabled"
								: "bg-accent text-on-accent active:bg-accent-active",
						)}
					>
						{sending ? "…" : held ? messageRuntime.t("relay.chrome.row.open") : "ask"}
					</button>
				</div>
			</div>

			<MetadataSheet
				open={editOpen}
				asset={asset}
				onClose={() => setEditOpen(false)}
				onSaved={(fresh) => setAsset(fresh)}
			/>
		</div>
	);
}
