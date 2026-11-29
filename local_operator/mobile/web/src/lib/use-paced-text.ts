import { type RefObject, useEffect, useLayoutEffect, useReducer, useRef } from "react";
import { PACED_GROWTH_EVENT } from "./content-resized";
import { PacedReveal } from "./paced-reveal";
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
 * Display gate for one streamed string, local to the ONE component that draws it.
 *
 * NO ARTIFICIAL LAG. Everything received is on screen in the frame that follows
 * its arrival: the render that receives new text ticks `PacedReveal`
 * (`paced-reveal.ts`), which holds back NOTHING for prose. It is not a smoother:
 * there is no rate estimate and no backlog tail (the operator's requirement; the
 * old 34 ms interval + whole-word + 300 ms cap pacer measured ~150 ms of display
 * lag p50). The smoothness is the staggered opacity fade (`stream-reveal.ts`).
 *
 * The few correctness holds that remain (a markup-only prefix, an open
 * inline-markup word, a table row not yet whole; bounded, see `paced-reveal.ts`)
 * are the only reason a loop exists at all: ONE rAF loop per streaming message,
 * running only while such a hold is open; a caught-up answer holds no timer and
 * no frame request. SCOPE: the state lives in the streaming message's own
 * `Markdown`, so a tick re-renders only that message (through `memo`, only its
 * unsettled last block), never settled rows or the composer.
 *
 * `paced` says whether this message is in a continuous live stream
 * (`Transcript`'s `motion`). When it is false (a reconnect seed, a correction,
 * reduced motion) the received text is returned unchanged and any hold is
 * released, so the settled text is byte-identical to what arrived.
 *
 * A row that turns final lifts the end-of-text holds on the same pacer and
 * `draining` keeps `Markdown` fading what that last step appends. Reduced
 * motion, a hidden tab and a selection release a hold at once: correctness
 * events with no one watching a ramp.
 *
 * `hold` initial text only on the FIRST render of an instance. A cell that
 * mounts mid-stream, or a `paced` that flips on later, shows what exists and
 * applies the holds only to what arrives afterwards.
 *
 * SAFE TO LOSE THE LOOP: the frame request is cancelled on unmount and as soon as
 * nothing is held; a hidden tab (rAF does not run there; the loop falls back to
 * a throttled timer) releases holds on the next step, and `MAX_LAG_MS` bounds any
 * held text regardless of how late a frame runs.
 */
export function usePacedText(text: string, paced: boolean, root: RefObject<Element | null>): { text: string; draining: boolean } {
	const [, render] = useReducer((version: number) => version + 1, 0);
	const held = useRef<PacedReveal | null>(null);
	const mounted = useRef(false);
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
	// PAINT THE HEAD OF A DELTA IN THE RENDER THAT RECEIVES IT. The store hands a
	// new text to this component from its rAF flush, so this render is already
	// inside the frame that will paint it: releasing the frame's share here puts
	// the head of a delta on screen in THAT frame instead of one rAF later. A
	// second tick in the same frame (the loop below) is a no-op by construction.
	if (paced) held.current?.tick(clock());
	if (!paced) held.current?.finish();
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
		let frame: FrameHandle | null = null;
		// ONE rAF LOOP while something is held back (a frame, not a 34 ms interval:
		// the display, not a timer, owns the cadence). Each frame releases its share
		// (`PacedReveal.tick`) and asks for ONE render when the visible text moved.
		const step = () => {
			frame = null;
			// A flush is a correctness event (hidden tab, selection): paint it now.
			if (document.hidden || selectsWithin(root.current)) {
				reveal.flush();
				render();
				return;
			}
			if (reveal.tick(clock())) render();
			if (!reveal.idle()) frame = schedule(step);
		};
		frame = schedule(step);
		return () => cancel(frame);
	}, [running, reveal, root]);

	return { text: shown, draining: finishing };
}

/* rAF where the display exists; a timer in the node-env unit suite and in a
   hidden tab (rAF does not run there, and `document.hidden` flushes on the
   timer's step, so a backgrounded tab still converges on the received text).
   The handle remembers WHICH it is: rAF ids and timer ids are separate number
   spaces, and `clearTimeout(<an rAF id>)` would cancel an unrelated timer. */
interface FrameHandle { raf: boolean; id: number }
const schedule = (callback: () => void): FrameHandle =>
	typeof requestAnimationFrame === "function" && !document.hidden
		? { raf: true, id: requestAnimationFrame(callback) }
		: { raf: false, id: setTimeout(callback, 16) as unknown as number };
const cancel = (handle: FrameHandle | null): void => {
	if (!handle) return;
	if (handle.raf) cancelAnimationFrame(handle.id);
	else clearTimeout(handle.id);
};
