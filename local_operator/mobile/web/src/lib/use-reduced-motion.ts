import { useSyncExternalStore } from "react";

const QUERY = "(prefers-reduced-motion: reduce)";

const subscribe = (notify: () => void): (() => void) => {
	const query = typeof window === "undefined" ? undefined : window.matchMedia?.(QUERY);
	query?.addEventListener?.("change", notify);
	return () => query?.removeEventListener?.("change", notify);
};

/** Whether the reader asked the page for less motion. Where `matchMedia` is
 *  absent (an old engine, a test environment) the answer is "no preference". */
export const prefersReducedMotion = (): boolean =>
	typeof window !== "undefined" && window.matchMedia?.(QUERY)?.matches === true;

export function useReducedMotion(): boolean {
	return useSyncExternalStore(subscribe, prefersReducedMotion, () => false);
}
