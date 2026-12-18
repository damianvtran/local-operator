import { useSyncExternalStore } from "react";

/**
 * Whether the reader has raised the text size far enough that a one-row card no
 * longer fits its words. The page's text size IS the root font size (every
 * `rem` follows the browser's text-size setting), so the scale is read from it.
 * 1.4 is the phone app's own `LARGE_TEXT_SCALE`: the page and the app change
 * shape at the same size.
 */
export const LARGE_TEXT_SCALE = 1.4;

const BASE_FONT_PX = 16;

export function rootTextScale(): number {
	if (typeof document === "undefined") return 1;
	const px = parseFloat(getComputedStyle(document.documentElement).fontSize);
	return Number.isFinite(px) && px > 0 ? px / BASE_FONT_PX : 1;
}

export const isLargeText = (): boolean => rootTextScale() > LARGE_TEXT_SCALE;

const subscribe = (notify: () => void): (() => void) => {
	window.addEventListener("resize", notify);
	return () => window.removeEventListener("resize", notify);
};

/** Read at every render (a snapshot is a cheap boolean), so a text-size change
 *  that lands without a resize still takes effect with the next frame. */
export function useLargeText(): boolean {
	return useSyncExternalStore(subscribe, isLargeText, () => false);
}
