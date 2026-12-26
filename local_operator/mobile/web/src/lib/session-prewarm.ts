import { useLayoutEffect, useRef, type RefObject } from "react";
import { warmSession } from "../api";
import { capturePrivateScope } from "../private-storage";
import { canPrewarmSession, useCanPrewarmSession } from "../store";

/** Only real edits, recording and file selection call this, never restored drafts.
 * One leading frame, not a trailing debounce: continued typing cannot starve it.
 * The frame itself is still before paint, so defer even reading the field to a task. */
export function useSessionPrewarm(
	enabled: boolean, sessionId: string | undefined, field: RefObject<HTMLTextAreaElement | null>,
) {
	const available = useCanPrewarmSession(enabled, sessionId);
	const queue = useRef<((nonText: boolean) => void) | null>(null);
	const cancel = useRef<(() => void) | null>(null);
	useLayoutEffect(() => {
		if (!available) return;
		const sameScope = capturePrivateScope();
		const route = location.hash;
		let frame: number | undefined;
		let task: ReturnType<typeof setTimeout> | undefined;
		let request: AbortController | undefined;
		let otherIntent = false;
		const run = () => {
			frame = undefined;
			const intended = otherIntent || !!field.current?.value.trim();
			otherIntent = false;
			if (!intended || document.hidden || !navigator.onLine || location.hash !== route ||
				!canPrewarmSession(sessionId) || !sameScope(true)) return;
			// One attempt per composition, even if the relay refuses or times out.
			queue.current = null;
			const controller = new AbortController();
			request = controller;
			const timeout = setTimeout(() => controller.abort(), 3000);
			void warmSession(controller.signal).catch(() => {}).finally(() => clearTimeout(timeout));
		};
		queue.current = (nonText) => {
			otherIntent ||= nonText;
			if (frame === undefined) frame = requestAnimationFrame(() => { task = setTimeout(run, 0); });
		};
		const stop = () => {
			if (frame !== undefined) cancelAnimationFrame(frame);
			clearTimeout(task);
			frame = undefined;
			otherIntent = false;
			request?.abort();
		};
		cancel.current = stop;
		return () => {
			queue.current = cancel.current = null;
			stop();
		};
	}, [available, sessionId, field]);
	return {
		edit: () => queue.current?.(false),
		nonText: () => queue.current?.(true),
		cancel: () => cancel.current?.(),
	};
}
