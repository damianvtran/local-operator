import { useSyncExternalStore } from "react";

/**
 * The top of the VISIBLE viewport, in layout px.
 *
 * A `position: fixed` overlay resolves against the LAYOUT viewport, and an iOS
 * Safari keyboard shrinks and offsets only the VISUAL one, so an overlay pinned
 * to `top: 0` can sit above what the reader can see (the "user is typing" case:
 * the banner must still be on screen). The conversation column publishes the same
 * number as `--lo-vvh-top` on its own element, but an overlay mounted above the
 * routes is a sibling of that column and cannot read it, so it reads
 * `visualViewport` itself rather than depending on which screen is up.
 */
const subscribe = (notify: () => void): (() => void) => {
	const vv = window.visualViewport;
	if (!vv) return () => {};
	vv.addEventListener("resize", notify);
	vv.addEventListener("scroll", notify);
	return () => {
		vv.removeEventListener("resize", notify);
		vv.removeEventListener("scroll", notify);
	};
};

const read = (): number => Math.max(0, Math.round(window.visualViewport?.offsetTop ?? 0));

export function useVisualViewportTop(): number {
	return useSyncExternalStore(subscribe, read, () => 0);
}
