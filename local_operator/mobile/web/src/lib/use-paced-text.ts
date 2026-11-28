import { type RefObject, useEffect, useLayoutEffect, useReducer, useRef } from "react";
import { PACED_GROWTH_EVENT } from "./content-resized";
import { PacedReveal, TICK_MS } from "./paced-reveal";
import { allowsReveal } from "./stream-reveal";

const clock = (): number => (typeof performance !== "undefined" ? performance.now() : Date.now());

/** True while the reader has a range selected inside `root`. Text that grows
 *  under a live selection moves it; pacing steps aside rather than fight it
 *  (the existing `SelectionGuard` only protects the offsets of an append). */
function selectsWithin(root: Element | null): boolean {
	const selection = root?.ownerDocument.getSelection();
	if (!root || !selection || selection.isCollapsed || selection.rangeCount === 0) return false;
	for (let i = 0; i < selection.rangeCount; i++) {
		if (selection.getRangeAt(i).intersectsNode(root)) return true;
	}
	return false;
}

/**
 * Paced reveal of one streamed string, local to the ONE component that draws it.
 *
 * SCOPE IS THE POINT. The pacing state lives in the streaming message's own
 * `Markdown`, not in the transcript or the screen: a tick re-renders that
 * message (and, through `memo`, only its unsettled last block), never the
 * settled rows or the composer. There is ONE timer per streaming message and
 * only while something is still held back: a settled or caught-up answer holds
 * no timer.
 *
 * `paced` says whether this message is in a continuous live stream
 * (`Transcript`'s `motion`). When it is false (a reconnect seed, a correction,
 * reduced motion) the received text is returned unchanged and any held backlog
 * is released, so the settled text is byte-identical to what arrived.
 *
 * THE END OF AN ANSWER DRAINS TOO (design review D1). When a row turns final
 * with text still held back (76 chars typical, 210 worst on the bench), dumping
 * it at once made the last two lines the only text of the answer to appear
 * unfaded, and settling cancelled the fades still running on the words before
 * it. So a row that turns final KEEPS draining its backlog on the same pacer,
 * still bounded by `MAX_LAG_MS` from the snapshot that delivered each piece, and
 * `draining` tells `Markdown` to keep fading what it appends. The text still
 * converges on exactly what was received, and the timer stops when it does.
 * Reduced motion, a hidden tab and a selection still release at once: those
 * are correctness events with no one watching a ramp.
 *
 * `hold` initial text only on the FIRST render of an instance. A row that
 * appears with its stream is paced from its first word; a cell that mounts
 * mid-stream, or a `paced` that flips on later, shows what exists and paces only
 * what arrives afterwards (replaying text the reader has seen would be worse
 * than a chunk).
 *
 * SAFE TO LOSE THE TIMER: the interval is cleared on unmount and whenever the
 * backlog is empty; a hidden tab (timers throttle to ~1 Hz there) releases the
 * backlog at once on the next tick, and `MAX_LAG_MS` bounds any held text
 * regardless of how late a tick runs.
 */
export function usePacedText(text: string, paced: boolean, root: RefObject<Element | null>): { text: string; draining: boolean } {
	const [, render] = useReducer((version: number) => version + 1, 0);
	const held = useRef<PacedReveal | null>(null);
	const mounted = useRef(false);
	// RENDER COALESCING (<= 1 render per tick). A snapshot re-renders this
	// component with new text on its own schedule (the store's rAF flush), and a
	// tick then renders again ~34 ms later: ~75 + 30 renders/s stacked. `drawn` is
	// true when a render the PARENT caused has happened since the last tick
	// looked; the tick then advances the cursor but leaves the paint to the next
	// tick (`owed`) instead of stacking a second render in the same period.
	// `asked` marks the render the tick itself requested so it is not mistaken
	// for a parent's (which would make every other tick skip). Both are written
	// during render on purpose and are idempotent flags, so a discarded or
	// replayed render can at worst delay one paint by one tick.
	const drawn = useRef(false);
	const asked = useRef(false);
	const owed = useRef(false);
	if (asked.current) asked.current = false;
	else drawn.current = true;
	owed.current = false;
	// The commit that last drew text, to recognise the render that shows the
	// LAST piece of a final drain (the pacer is idle by then, but that tail is
	// still new on screen and must fade). Written after commit, never during
	// render, so a StrictMode replay of the render sees the same value.
	const drewLength = useRef(0);
	// Push BEFORE judging whether a final row still drains: the final snapshot
	// usually carries the answer's last lump itself, and an idle pacer that has
	// not seen it yet would read as "nothing held back". Idempotent: `push` is a
	// no-op for equal text and a PacedReveal only moves forward, so a discarded
	// or replayed render (StrictMode, concurrent) leaves it correct.
	held.current?.push(text, clock());
	const finishing = !paced && allowsReveal() && held.current !== null &&
		(!held.current.idle() || held.current.shown().length > drewLength.current);
	const enabled = (paced || finishing) && allowsReveal();
	if (enabled && held.current === null) {
		held.current = new PacedReveal(text, clock(), !mounted.current);
	}
	mounted.current = true;
	const reveal = held.current;
	if (reveal !== null && !enabled) reveal.flush();
	if (!enabled) held.current = null;
	const running = enabled && reveal !== null && !reveal.idle();
	const shown = reveal === null ? text : reveal.shown();
	// PINNED READERS FOLLOW PACED GROWTH. The transcript follows its tail on the
	// RECEIVED text's length, which moves once per snapshot; the rest of a lump
	// grows here, in this component's own commits between snapshots, where
	// nothing scrolled (`overflow-anchor: none`), so the newest lines sat below
	// the fold until the next snapshot (measured 49.5 px p95 / 89.5 px max from
	// the bottom). Say so after each commit that grew the text; the transcript
	// decides whether the reader is pinned (and does nothing otherwise).
	useLayoutEffect(() => {
		const grew = shown.length > drewLength.current;
		drewLength.current = shown.length;
		if (grew && reveal !== null) root.current?.dispatchEvent(new Event(PACED_GROWTH_EVENT, { bubbles: true }));
	}, [shown, reveal, root]);

	useEffect(() => {
		if (!running || reveal === null) return;
		// The render that started this timer is a whole tick old by the first tick.
		drawn.current = false;
		const timer = setInterval(() => {
			// A flush is a correctness event (hidden tab, selection): paint it now.
			if (document.hidden || selectsWithin(root.current)) {
				reveal.flush();
				asked.current = true;
				render();
				return;
			}
			const moved = reveal.tick(clock());
			if (moved || owed.current) {
				if (drawn.current) owed.current = true;
				else { owed.current = false; asked.current = true; render(); }
			}
			drawn.current = false;
		}, TICK_MS);
		return () => clearInterval(timer);
	}, [running, reveal, root]);

	return { text: shown, draining: finishing };
}
