// The transport owns cadence. These are one-shot, paint-only effects on nodes
// React has already committed, not another flush, timer or source of text.
const REVEAL_ID = "lop-live-transcript";
const MOTION_QUERY = "(prefers-reduced-motion: no-preference)";
const revealed = new WeakSet<HTMLElement>();

export function allowsReveal(): boolean {
	return typeof window !== "undefined" && !document.hidden && !!window.matchMedia?.(MOTION_QUERY).matches;
}

/** A whole arriving row (tool card, user echo): a light, quick settle. */
const ROW_FADE = { from: 0.65, duration: 120 } as const;
/** Keep the existing depth and duration: successive snapshot suffixes can
 * overlap without scheduling text delivery. No fill mode: complete content
 * always returns to the element's natural resting style. */
const TEXT_FADE = { from: 0.15, duration: 240 } as const;

function reveal(node: HTMLElement | null, fade: { from: number; duration: number }, settled?: () => void): void {
	if (!node || revealed.has(node)) return;
	revealed.add(node);
	if (!node.animate || !allowsReveal()) { settled?.(); return; }
	const animation = node.animate([{ opacity: fade.from }, { opacity: 1 }], {
		duration: fade.duration,
		easing: "ease-out",
	});
	animation.id = REVEAL_ID;
	// A hard cancellation retires the same wrapper as a finished effect, so
	// neither leaves a second text tree.
	if (settled) void animation.finished.then(settled, settled);
}

export const revealText = (node: HTMLElement | null, settled?: () => void) => reveal(node, TEXT_FADE, settled);
export const revealRow = (node: HTMLElement | null) => reveal(node, ROW_FADE);

/** A material update to the same row, not a new React identity. Keep focus,
 * disclosure state and any unrelated child animations on the existing node. */
export function revealRowUpdate(node: HTMLElement) {
	settleReveals(node, { subtree: false });
	revealed.delete(node);
	revealRow(node);
}

/** No persistent opt-out marker: only the continuous stream-end commit may
 * spare known suffixes. Hard resets must still cancel those same effects. */
export function settleReveals(root: Element | null, { subtree = true, keep }: {
	subtree?: boolean;
	keep?: (target: Element) => boolean;
} = {}): void {
	for (const animation of root?.getAnimations?.({ subtree }) ?? []) {
		if (animation.id !== REVEAL_ID) continue;
		const target = (animation.effect as KeyframeEffect | null)?.target;
		if (!target || !keep?.(target)) animation.cancel();
	}
}

export function listenForRevealInterrupts(root: () => Element | null): () => void {
	const query = window.matchMedia?.(MOTION_QUERY);
	const change = () => { if (document.hidden || !query?.matches) settleReveals(root()); };
	query?.addEventListener?.("change", change);
	document.addEventListener("visibilitychange", change);
	return () => {
		query?.removeEventListener?.("change", change);
		document.removeEventListener("visibilitychange", change);
	};
}
