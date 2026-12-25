/**
 * Model sheet: the server's ranked /api/models, filtered, current model marked.
 * Choosing POSTs set_model; the next projection repaint shows the truth, so
 * there is no local optimistic state. A `queued` answer (a current runtime
 * acks every deferred pick that way, before the switch runs) closes the sheet
 * too, and hands the pick to `lib/settings-defer`'s per-session store: the
 * composer shows "queued" while a turn runs and the refusal if the session
 * later rejects it — after this sheet is gone (PR #3697 review R1-M2).
 *
 * BROWSE IS PROVIDER GROUPS IN FIRST-SEEN SERVER ORDER, PLUS A TOP RECENTS RING.
 * The daemon's `rank_rows` payload already orders direct-connected providers
 * ahead of aggregators and keeps each provider's models in ranked wire order.
 * Grouping with a Map in first-seen insertion order keeps that server ranking:
 * we never sort providers alphabetically or by registry order — an earlier
 * grouping that re-sorted providers restored registry order and buried every
 * direct route behind ~445 aggregated Radient rows (~45 phone screens). Recents
 * (local frecency, at most 5 eligible rows) move out of their provider group so
 * a model renders once, with its provider slug in the subtitle.
 *
 * SEARCH IS ONE FLAT LIST IN SERVER RANK ORDER: no headers, no Recents, and the
 * provider slug rides on each row because a flat result mixes providers.
 */
import { useEffect, useId, useMemo, useState } from "react";
import { getModels, sendCommand } from "../api";
import {
	QUEUED_DETAIL,
	deferredSettingsFields,
	settleSettingsPick,
	trackSettingsPick,
} from "../lib/settings-defer";
import { filterModels } from "../lib/model-filter";
import {
	MODEL_RECENTS_SHOWN,
	readModelRecents,
	rememberModelSelector,
	type ModelRecentEntry,
} from "../lib/model-recents";
import { messageRuntime } from "../store";
import type { ModelEntry, SessionProjection } from "../types";
import { Sheet } from "./ui/sheet";

/** Disjoint from provider-slug section keys, and not a slug any provider uses. */
const RECENTS_SECTION_KEY = "__recents__";
/* Non-copy row placement tokens as constants: passing identifiers rather than
   string literals inside JSX keeps the i18n literal scanner's `jsx:expression`
   sink clear without exemptions (none of these are user-facing copy). */
const ROW_RECENTS = "recents";
const ROW_PROVIDER = "provider";
const ROW_SEARCH = "search";

interface BrowseSection {
	key: string;
	provider: string;
	isRecents: boolean;
	rows: ModelEntry[];
}

export function ModelSheet({
	open,
	onClose,
	pid,
	projection,
	onOpenEffort,
	query,
	onQuery,
}: {
	open: boolean;
	onClose: () => void;
	/** Route pid — the discovery record's, not the fold's (which stamps 0). */
	pid: string;
	projection: SessionProjection;
	onOpenEffort?: () => void;
	/** The filter, OWNED BY THE CALLER (UX review round 2, U5). It used to be
	    local state that every opening cleared, which is right for a fresh open and
	    wrong for the one path that is not fresh: returning from the effort view is
	    a step BACK inside the same sheet, so the query the user typed has to still
	    be there when they land. Ownership moves up one level, where "opening" and
	    "coming back" are different events; `resetFilter` below is the difference. */
	query?: string;
	onQuery?: (value: string) => void;
}) {
	/* `null` means NOT RESOLVED YET, which is a different fact from "resolved
	   and empty" and has to be told apart from it — see the render ladder below.
	   Spelled as a nullable list rather than a separate boolean because
	   `past-sessions.tsx` already states "still loading" that way; a second
	   spelling of one idea beside an established one is the defect. */
	const [models, setModels] = useState<ModelEntry[] | null>(null);
	const [ownFilter, setOwnFilter] = useState("");
	const filter = query ?? ownFilter;
	const setFilter = onQuery ?? setOwnFilter;
	const [loadError, setLoadError] = useState("");
	const [pickError, setPickError] = useState("");
	/* Recents order is FROZEN per open: read once in the open effect, never
	   re-ranked while the sheet is open (typing or a live catalogue refresh must
	   not make rows jump under a thumb). */
	const [visitRecents, setVisitRecents] = useState<ModelRecentEntry[]>([]);
	const headingBaseId = useId();

	useEffect(() => {
		if (!open) return;
		/* A reopened sheet starts from the FULL ranked list. The filter is
		   component state that used to survive a close, so selecting a model and
		   reopening restored the previous query and its short subset — which on a
		   phone reads as the very bug this surface exists to fix (a short,
		   unrepresentative list), arrived at by another route. */
		/* The caller resets it for a fresh open; here we only make sure a sheet
		   that has never been opened does not inherit a stale query. */
		if (!onQuery) setFilter("");
		setLoadError("");
		setPickError("");
		/* Back to unresolved on every open, because this sheet REFETCHES per open:
		   keeping the previous list would paint a stale catalogue as though it were
		   the answer to the request now in flight. */
		setModels(null);
		setVisitRecents(readModelRecents());
		getModels()
			.then((r) => {
				setModels(r.models);
			})
			.catch((e) => {
				/* The daemon's message, not an empty list. It composes a precise,
				   actionable one — "Model catalogue unavailable for Radient; retry
				   or log in again" — and discarding it rendered a 502 as "no
				   matching models", telling a user whose token expired that their
				   filter matched nothing. */
				setModels([]);
				setLoadError(String((e as Error).message ?? e));
			});
	}, [open]);

	/* Order-PRESERVING: `Array.filter` keeps the server's ranking, so the best
	   route for a query still leads. The predicate itself lives in
	   `lib/model-filter`, one implementation for every surface that filters the
	   catalogue. */
	const filtered = useMemo(
		() => filterModels(models ?? [], filter),
		[models, filter],
	);

	/* Browse sections in first-seen server provider order (`Map` insertion
	   order — NEVER sorted alphabetically or by registry). Recents promote at
	   most `MODEL_RECENTS_SHOWN` connected rows out of their provider group so
	   every `m.selector` appears once and every `key` is unique. */
	const browseSections = useMemo<BrowseSection[]>(() => {
		if (!models) return [];
		const bySelector = new Map<string, ModelEntry>();
		for (const m of models) {
			if (!bySelector.has(m.selector)) bySelector.set(m.selector, m);
		}
		const recentRows: ModelEntry[] = [];
		const placed = new Set<string>();
		for (const entry of visitRecents) {
			if (recentRows.length >= MODEL_RECENTS_SHOWN) break;
			const m = bySelector.get(entry.selector);
			if (!m || m.connected === false || placed.has(m.selector)) continue;
			placed.add(m.selector);
			recentRows.push(m);
		}
		/* Group over the WHOLE server array FIRST so each provider's first-seen
		   position comes from `models` itself, not from its first row that
		   survived promotion (promoting `xai`'s top row into Recents must not
		   move the `xai` header behind `anthropic`). Then remove promoted rows
		   and drop groups left with zero visible rows. */
		const groups = new Map<string, ModelEntry[]>();
		for (const m of models) {
			let rows = groups.get(m.provider);
			if (!rows) {
				rows = [];
				groups.set(m.provider, rows);
			}
			rows.push(m);
		}
		const sections: BrowseSection[] = [];
		if (recentRows.length > 0) {
			sections.push({ key: RECENTS_SECTION_KEY, provider: "", isRecents: true, rows: recentRows });
		}
		const seen = new Set(placed);
		for (const [provider, rows] of groups) {
			const remaining = rows.filter((m) => {
				if (seen.has(m.selector)) return false;
				seen.add(m.selector);
				return true;
			});
			if (remaining.length === 0) continue;
			sections.push({ key: provider, provider, isRecents: false, rows: remaining });
		}
		return sections;
	}, [models, visitRecents]);

	const choose = async (m: ModelEntry) => {
		const fields = deferredSettingsFields();
		/* Tracked BEFORE sending: the outcome can ride a repaint that lands
		   before this await resumes, and an untracked id would be ignored. */
		trackSettingsPick(pid, {
			requestId: fields.request_id,
			kind: "model",
			label: `${m.provider}/${m.model_id}`,
		});
		setPickError("");
		try {
			const receipt = await sendCommand(pid, {
				op: "set_model",
				provider: m.provider,
				model_id: m.model_id,
				...fields,
			});
			/* Recents only learn ACCEPTED picks (immediate or `queued` ack) —
			   never a refused send that lands in `catch`. */
			rememberModelSelector(m.selector);
			/* Anything but `queued` is an older runtime answering on landing:
			   its reply WAS the outcome, so nothing is left to wait for. */
			if (receipt.detail !== QUEUED_DETAIL) settleSettingsPick(pid, fields.request_id);
			onClose();
		} catch (e) {
			settleSettingsPick(pid, fields.request_id);
			setPickError(String((e as Error).message ?? e));
		}
	};

	const searching = filter.trim() !== "";
	const needsSignIn = messageRuntime.t("relay.session.model.needs_sign_in");

	const renderRow = (m: ModelEntry, kind: string) => {
		const current = m.selector === projection.model_selector;
		/* Route subtitle rule: Recents rows name their route (header is Recents),
		   flat search rows put their route in the right mono slot, and provider
		   rows sit under their provider header — only the `needs sign-in` caveat
		   appears in subtitles outside Recents. */
		const subtitle = kind === ROW_RECENTS
			? (m.connected === false ? `${m.provider} · ${needsSignIn}` : m.provider)
			: m.connected === false ? needsSignIn : null;
		return (
			<div key={m.selector} className="px-2">
				<button
					type="button"
					data-model-selector={m.selector}
					onClick={() => void choose(m)}
					aria-current={current ? "true" : undefined}
					className={`flex min-h-11 w-full scroll-mt-9 items-center gap-2 rounded-sm px-2 text-start active:bg-surface${subtitle !== null ? " py-1.5" : ""}`}
				>
					<span className="flex min-w-0 flex-1 flex-col">
						<span data-ltr className="truncate text-body text-ink">{m.name}</span>
						{/* Provider slugs share m.name's LTR leading axis under RTL chrome;
						    localized `needs sign-in` follows its own script via `dir="auto"`. */}
						{subtitle !== null ? (
							kind === ROW_RECENTS && m.connected !== false ? (
								<span data-ltr className="truncate text-meta text-ink-dim">{subtitle}</span>
							) : (
								<span dir="auto" className="truncate text-meta text-ink-dim">{subtitle}</span>
							)
						) : null}
					</span>
					{kind === ROW_SEARCH ? (
						<span className="max-w-[42%] shrink-0 truncate font-mono text-mono-sm text-ink-dim" title={m.provider}>
							{m.provider}
						</span>
					) : null}
					{current ? <span className="shrink-0 text-accent" aria-hidden="true">✓</span> : null}
				</button>
			</div>
		);
	};

	/* Pinned chrome OUTSIDE the scroller (`headerDetail`): always mounted on
	   open, loading and error included, so the filter box never jumps as the
	   catalogue resolves. Never autofocused: opening the virtual keyboard on
	   open would cover the browse list (default focus stays on ✕). */
	const headerDetail = (
		<div className="shrink-0 flex flex-col gap-2 px-2 pt-1 pb-2">
			{onOpenEffort && projection.effort_ladder.length > 0 ? (
				<button
					type="button"
					onClick={onOpenEffort}
					className="flex min-h-11 scroll-mt-9 items-center justify-between rounded-sm px-2 text-start text-body active:bg-surface"
				>
					{messageRuntime.t("relay.chrome.model.effort")}
					<span className="text-ink-dim">{projection.effort}</span>
				</button>
			) : null}
			<input
				value={filter}
				onChange={(e) => {
					setFilter(e.target.value);
					if (pickError) setPickError("");
				}}
				placeholder={messageRuntime.t("relay.session.model.filter_placeholder")}
				spellCheck={false}
				autoCapitalize="off"
				autoCorrect="off"
				aria-label={messageRuntime.t("relay.session.model.filter_placeholder")}
				className="min-h-11 w-full rounded-sm bg-canvas px-2 text-body text-ink outline-none placeholder:text-ink-dim"
			/>
		</div>
	);

	return (
		<Sheet
			open={open}
			onClose={onClose}
			title={messageRuntime.t("relay.session.model.sheet_title")}
			headerDetail={headerDetail}
			stickySections
			/* `fixedHeight` is a `min-height` floor (`columnFloor`) under the 0.85
			   `columnCap` ceiling, both in `--lo-vvh` column units: keyboard-pinned
			   height changes scale both together while `.lo-scroll`'s `min-h-0 flex-1`
			   scroller absorbs the difference. */
			fixedHeight={0.75}
		>
			{/* A pick-time refusal is an action error, not a load failure: it renders
			    ABOVE the resolved catalogue so rows stay mounted and tappable, never
			    discarding the list or stranding the user on an unrendered filter. */}
			{pickError ? <p role="alert" className="px-4 py-1 text-body-sm text-danger">{pickError}</p> : null}
			{/* ONE exclusive load/browse ladder: loadError → loading → empty-catalogue
			    → no-match → sections/rows. Only a load failure governs the exclusive
			    ladder (when there is no resolved catalogue); each rung replaces the
			    next so contradictory advice never stacks under an error. */}
			{loadError ? (
				<p role="alert" className="px-4 py-2 text-body-sm text-danger">{loadError}</p>
			) : models === null ? (
				<p className="px-4 py-2 text-body-sm text-ink-dim">{messageRuntime.t("relay.session.model.loading")}</p>
			) : models.length === 0 ? (
				/* Empty catalogue is a fact about the machine's credentials, not the
				   query — recovery lives on the runtime's providers. */
				<p className="px-4 py-2 text-body-sm text-ink-dim">{messageRuntime.t("relay.session.model.empty_catalogue")}</p>
			) : filtered.length === 0 && !pickError ? (
				/* Reachable only after a resolved non-empty catalogue excluded
				   everything via the user's filter, with no pick refusal showing. */
				<p className="px-4 py-2 text-body-sm text-ink-dim">{messageRuntime.t("relay.session.model.no_matches")}</p>
			) : searching ? (
				<div className="flex flex-col gap-0 pb-2">
					{filtered.map((m) => renderRow(m, ROW_SEARCH))}
				</div>
			) : (
				<div className="flex flex-col gap-0 pb-2">
					{browseSections.map((section, index) => {
						const headingId = `${headingBaseId}-${index}`;
						return (
							/* Top separation lives on the non-sticky group wrapper (`pt-4`),
							   never `mt-*` on `<h3>`: sticky offsets measure from the margin
							   box, so `mt-*` would leave a gap at the scroller top. */
							<div key={section.key} role="group" aria-labelledby={headingId} className={index > 0 ? "pt-4" : undefined}>
								<h3
									id={headingId}
									className="sticky top-0 z-10 flex h-8 items-end justify-between gap-2 bg-elevated px-4 pb-1 text-meta font-medium text-ink-muted"
								>
									<span className="min-w-0 truncate">
										{section.isRecents ? messageRuntime.t("relay.session.model.recents") : section.provider}
									</span>
									<span className="ms-2 shrink-0 tabular-nums text-ink-dim">{section.rows.length}</span>
								</h3>
								{section.rows.map((m) => renderRow(m, section.isRecents ? ROW_RECENTS : ROW_PROVIDER))}
							</div>
						);
					})}
				</div>
			)}
		</Sheet>
	);
}
