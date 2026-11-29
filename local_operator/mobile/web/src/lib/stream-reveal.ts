// The transport owns cadence. These are one-shot, paint-only effects on nodes
// React has already committed, not another flush, timer or source of text.
const REVEAL_ID = "lop-live-transcript";
const MOTION_QUERY = "(prefers-reduced-motion: no-preference)";
const revealed = new WeakSet<HTMLElement>();

export function allowsReveal(): boolean {
	return typeof window !== "undefined" && !!window.matchMedia?.(MOTION_QUERY).matches;
}

/** A whole arriving row (tool card, user echo): a light, quick settle. */
const ROW_FADE = { from: 0.65, duration: 120 } as const;
/**
 * Appended STREAMING TEXT: an opacity-only ramp (compositor-only: no layout, no
 * paint of its own) that starts clearly visible and settles fast. v3 releases
 * text at the stream's own rate, a few characters per frame, so consecutive
 * suffixes overlap heavily: each new span is the head of a ramp whose
 * predecessors are 20-60% through theirs, which is what makes a flow rather
 * than blocks. The ramp is deliberately short (170 ms = ~20 frames on a 120 Hz
 * display, ~10 on 60 Hz: enough steps that no single frame changes by more than
 * ~5% opacity) and starts at 0.2 so the head of a delta is legible on the first
 * frame it exists. The old 0.15 -> 1 over 240 ms made the tail of every chunk
 * read as dim for a quarter of a second. No fill mode: complete content is
 * always the element's natural resting style.
 */
const TEXT_FADE = { from: 0.2, duration: 170 } as const;
/**
 * STAGGER inside one suffix. When a frame releases several words at once (a lump
 * from an old daemon, a catch-up after a slow frame) their ramps start a few ms
 * apart instead of together, so the lump enters as a sweep. Bounded in total so a
 * large burst cannot delay its own tail: step * (n - 1) <= STAGGER_MAX_MS.
 */
const STAGGER_STEP_MS = 12;
const STAGGER_MAX_MS = 60;

function reveal(node: HTMLElement | null, fade: { from: number; duration: number }, settled?: () => void): void {
	if (!node || revealed.has(node)) return;
	revealed.add(node);
	if (!node.animate || !allowsReveal()) { settled?.(); return; }
	const animation = node.animate([{ opacity: fade.from }, { opacity: 1 }], {
		duration: fade.duration,
		easing: "ease-out",
	});
	animation.id = REVEAL_ID;
	// Cancellation (final, correction or reduced motion) retires the same
	// wrapper as a finished effect, so neither leaves a second text tree.
	if (settled) void animation.finished.then(settled, settled);
}

/**
 * Fade a streamed suffix. A suffix `Prose` rendered as several word spans
 * (`splitWords`) is faded word by word with a bounded stagger; the wrapper
 * itself then only holds the span's lifetime (`settled` must not fire, and the
 * wrapper be retired, while a staggered child is still on its way in).
 */
export function revealText(node: HTMLElement | null, settled?: () => void): void {
	const words = node ? Array.from(node.children).filter((child): child is HTMLElement => child instanceof HTMLElement) : [];
	if (!node || words.length < 2 || !node.animate || !allowsReveal() || revealed.has(node)) {
		reveal(node, TEXT_FADE, settled);
		return;
	}
	revealed.add(node);
	const step = Math.min(STAGGER_STEP_MS, STAGGER_MAX_MS / (words.length - 1));
	words.forEach((word, i) => {
		word.animate([{ opacity: TEXT_FADE.from }, { opacity: 1 }], {
			duration: TEXT_FADE.duration,
			delay: i * step,
			// Hold the pre-delay state: a word whose turn has not come is already at
			// the ramp's start, not at full ink for a frame.
			fill: "backwards",
			easing: "ease-out",
		}).id = REVEAL_ID;
	});
	const lifetime = node.animate([{ opacity: 1 }, { opacity: 1 }], {
		duration: TEXT_FADE.duration + step * (words.length - 1),
	});
	lifetime.id = REVEAL_ID;
	if (settled) void lifetime.finished.then(settled, settled);
}
export const revealRow = (node: HTMLElement | null) => reveal(node, ROW_FADE);

/**
 * Marks a message that turned final but is still draining its held-back tail
 * (`use-paced-text.ts`, design review D1). Every settle in the app (the
 * transcript's on a final row and on the end of the stream, the message's own)
 * answers "this row is complete, stop animating"; for a draining message that
 * would cancel the ramps still running on the words just before the tail, so
 * they jump to full ink in one frame. A fade under this marker is left to finish
 * (no fill mode: it ends in the element's natural style by itself).
 */
export const DRAINING_ATTRIBUTE = "data-paced-draining";

export function settleReveals(root: Element | null, subtree = true): void {
	for (const animation of root?.getAnimations?.({ subtree }) ?? []) {
		if (animation.id !== REVEAL_ID) continue;
		const target = (animation.effect as KeyframeEffect | null)?.target;
		if (target?.closest?.(`[${DRAINING_ATTRIBUTE}]`)) continue;
		animation.cancel();
	}
}

export function listenForReducedMotion(root: () => Element | null): (() => void) | undefined {
	const query = window.matchMedia?.(MOTION_QUERY);
	if (!query?.addEventListener) return;
	const change = () => { if (!query.matches) settleReveals(root()); };
	query.addEventListener("change", change);
	return () => query.removeEventListener("change", change);
}
