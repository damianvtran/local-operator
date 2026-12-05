/**
 * Phase-stable left-to-right text shimmer for the unified condensed tool-group bar.
 *
 * Architecture:
 * - One persistent outer `<span>` (`lo-intent-shimmer`) containing two
 *   `grid-area: 1 / 1` stacked layers:
 *   1. `.lo-intent-shimmer-base` — accessible real text node (`text-ink` while
 *      active as the reduced-motion / forced-colors fallback; `text-ink-dim`
 *      stepping to `text-ink` on hover/focus once settled).
 *   2. `.lo-intent-shimmer-wave` — `aria-hidden` `background-clip: text`
 *      highlight sweep (`::before` via `attr(data-shimmer-text)` so DOM
 *      `textContent`, copy/selection, and Find-in-page never see doubled text).
 * - Global monotonic phase anchor (`--lo-shimmer-phase` initialized once from
 *   `performance.now() % 1500` on mount / activation) keeps animation phase
 *   continuous across live stream updates and remounts.
 * - 150ms minimum dwell (`PROCESS_TITLE_MINIMUM_MS`) prevents sub-150ms tool
 *   bursts from strobing, bypassed immediately when settling (`active: true -> false`).
 * - 400ms thinking-gap grace (`THINKING_GAP_GRACE_MS`) holds the previous tool
 *   intent across brief pauses between consecutive tool calls before updating
 *   in-place to `"Thinking"`.
 * - 200ms exit cross-fade (`EXIT_FADE_MS`) keeps `data-run="true"` alive while
 *   the wave fades out (`opacity: 1 -> 0`) and base ink fades in, then stops
 *   the animation completely so settled bars carry zero active animations or timers.
 */
import { type CSSProperties, useEffect, useRef, useState } from "react";
import { cn } from "../lib/cn";
import { contentDir } from "../lib/content-direction";

/** Full sweep period matching `.lo-intent-shimmer-wave` in `styles/index.css`. */
export const SHIMMER_PERIOD_MS = 1500;

/** Minimum dwell before swapping an active intent phrase to another. */
export const PROCESS_TITLE_MINIMUM_MS = 150;

/** Grace window before swapping to `"Thinking"` between tool calls. */
export const THINKING_GAP_GRACE_MS = 400;

/** Cross-fade duration matching `.lo-intent-shimmer-base/wave` opacity transition. */
export const EXIT_FADE_MS = 200;

const MODULE_CLOCK_ORIGIN =
	typeof performance !== "undefined" ? performance.now() : 0;

function computeMonotonicPhaseDelay(): string {
	const elapsed =
		typeof performance !== "undefined"
			? Math.max(0, performance.now() - MODULE_CLOCK_ORIGIN)
			: 0;
	return `-${Math.round(elapsed % SHIMMER_PERIOD_MS)}ms`;
}

export function IntentShimmer({
	text,
	active,
	thinkingGap = false,
	detectContentDir = false,
	dir,
	className,
}: {
	text: string;
	active: boolean;
	thinkingGap?: boolean;
	/**
	 * When true (untranslated model intents), auto-detect `dir` from text
	 * content via `contentDir`. Leave false for localized catalogue strings
	 * (such as Urdu `"14s تک کام کیا"` or `"Alice کی طرف سے پیغام"`) so the
	 * active UI locale's `dir="rtl"` governs instead of flipping to LTR on a
	 * leading Latin digit or name.
	 */
	detectContentDir?: boolean;
	/** Optional explicit direction override; takes precedence over detection. */
	dir?: "ltr" | "rtl";
	className?: string;
}) {
	const [phaseDelay] = useState<string>(computeMonotonicPhaseDelay);
	const [displayed, setDisplayed] = useState<{
		text: string;
		useContentDir: boolean;
	}>(() => ({ text, useContentDir: detectContentDir }));
	const [running, setRunning] = useState<boolean>(active);
	const displayedAtRef = useRef<number>(
		typeof performance !== "undefined" ? performance.now() : 0,
	);
	const prevActiveRef = useRef<boolean>(active);

	// On settle (`active: true -> false`), flush the settled label immediately
	// without waiting for dwell or thinking-gap timers.
	if (
		!active &&
		(displayed.text !== text || displayed.useContentDir !== detectContentDir)
	) {
		setDisplayed({ text, useContentDir: detectContentDir });
	}

	// Keep the wave layer mounted through the 200ms opacity cross-fade on settle,
	// then drop `data-run` so settled bars carry zero running animations.
	useEffect(() => {
		if (active) {
			setRunning(true);
			return;
		}
		if (!running) return;
		const timer = window.setTimeout(() => setRunning(false), EXIT_FADE_MS);
		return () => window.clearTimeout(timer);
	}, [active, running]);

	// Dwell rapid active tool-to-tool intent swaps (150ms) and hold across brief
	// inter-tool thinking gaps (400ms) so consecutive tool calls feel calm.
	useEffect(() => {
		const now = typeof performance !== "undefined" ? performance.now() : 0;
		const wasActive = prevActiveRef.current;
		prevActiveRef.current = active;
		if (!active) {
			displayedAtRef.current = now;
			return;
		}
		if (!wasActive) {
			displayedAtRef.current = now;
			if (
				text !== displayed.text ||
				detectContentDir !== displayed.useContentDir
			) {
				setDisplayed({ text, useContentDir: detectContentDir });
			}
			return;
		}
		if (text === displayed.text) {
			if (detectContentDir !== displayed.useContentDir) {
				setDisplayed({ text, useContentDir: detectContentDir });
			}
			return;
		}
		const delay =
			thinkingGap && displayed.text.length > 0
				? THINKING_GAP_GRACE_MS
				: Math.max(
						0,
						PROCESS_TITLE_MINIMUM_MS - (now - displayedAtRef.current),
					);
		if (delay === 0) {
			setDisplayed({ text, useContentDir: detectContentDir });
			displayedAtRef.current = now;
			return;
		}
		const timer = window.setTimeout(() => {
			setDisplayed({ text, useContentDir: detectContentDir });
			displayedAtRef.current =
				typeof performance !== "undefined" ? performance.now() : 0;
		}, delay);
		return () => window.clearTimeout(timer);
	}, [text, active, thinkingGap, detectContentDir, displayed]);

	const style = {
		"--lo-shimmer-phase": phaseDelay,
	} as CSSProperties;
	const resolvedDir =
		dir ?? (displayed.useContentDir ? contentDir(displayed.text) : undefined);

	return (
		<span
			dir={resolvedDir}
			className={cn("lo-intent-shimmer", className)}
			data-active={active ? "true" : undefined}
			style={style}
		>
			<span
				className={cn(
					"lo-intent-shimmer-base",
					active ? "text-ink" : "text-ink-dim",
				)}
			>
				{displayed.text}
			</span>
			<span
				aria-hidden={true}
				className="lo-intent-shimmer-wave"
				data-run={running ? "true" : undefined}
				data-shimmer-text={running ? displayed.text : undefined}
			/>
		</span>
	);
}
