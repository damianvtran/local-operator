/**
 * One inline attachment thumbnail with designed loading and failure states.
 *
 * A phone loads images over a flaky link, so the two off-happy-path states are
 * common, not edge cases, and both are designed rather than left to the
 * browser: a bare <img> would paint the native broken-image glyph on a 404
 * (which reads as a bug) and would reflow the bubble taller the instant bytes
 * decode (motion branding §7 rules out). Both are avoided by reserving a
 * fixed box up front and swapping a muted placeholder in on error.
 *
 * Lives in its own module because TWO paths render attachments now — the
 * transcript's user turn and the image-generation card's finished artifact —
 * and the frozen attachment contract says a finished image renders through
 * the surface's EXISTING image path. One component is that path; a copy in
 * the card would be a second implementation of the loading/error states
 * drifting from this one.
 *
 * The bytes are fetched lazily from the transcript keyed by the entry id
 * plus the image-only index (see `imageUrl` in api.ts) — never carried in
 * the projection. `pid` is the route param (the session id, despite the
 * name it keeps from the daemon's pid-keyed routes).
 *
 * A caller that ALREADY holds the bytes hands them in as `src` instead — the
 * pending echo's optimistic row, whose message the server has not written yet
 * so no transcript entry (and no image route key) exists for it yet. That is
 * the same thumbnail, loading box, error placeholder and tap-to-enlarge viewer
 * over a local source; only where the `src` comes from differs.
 */
import { useRef, useState } from "react";
import { createPortal } from "react-dom";
import { useModalLayer } from "./ui/use-modal-layer";
import { imageUrl } from "../api";
import { cn } from "../lib/cn";

/** Where one attachment's bytes come from: the transcript route (an owning
 *  row's entry id + index), or a self-contained source the caller already
 *  holds (the pending echo's local preview). */
type AttachmentImageSource =
	| { pid: string; entryId: string; index: number }
	| { src: string };

export function AttachmentImage(props: AttachmentImageSource & { name?: string }) {
	const { name } = props;
	const src = "src" in props ? props.src : imageUrl(props.pid, props.entryId, props.index);
	const [state, setState] = useState<"loading" | "loaded" | "error">("loading");
	/* Tap-to-enlarge, matching the desktop UI: the thumbnail is a 160px box, so
	   a phone user otherwise has no way to read a screenshot they sent. The
	   overlay is the same bytes at full size (the image route is immutable and
	   cached, so opening costs no second download). */
	const [open, setOpen] = useState(false);
	const thumbRef = useRef<HTMLSpanElement>(null);
	/* The reserved frame: a fixed height so the row never jumps when the
	   bytes arrive, capped width so a wide image cannot push the bubble past
	   the viewport. object-contain keeps aspect within the frame. */
	if (state === "error") {
		return (
			<div className="flex h-40 w-40 flex-col items-center justify-center gap-1 rounded-sm border border-hairline bg-sunken text-ink-dim">
				<span aria-hidden className="text-body">
					⊘
				</span>
				<span className="text-meta">image unavailable</span>
			</div>
		);
	}
	return (
		<>
		{open ? <Viewer src={src} name={name} onClose={() => setOpen(false)} returnFocusRef={thumbRef} /> : null}
		<span
			ref={thumbRef}
			role={state === "loaded" ? "button" : undefined}
			tabIndex={state === "loaded" ? 0 : undefined}
			aria-label={state === "loaded" ? name || "open image attachment full screen" : undefined}
			aria-haspopup={state === "loaded" ? "dialog" : undefined}
			onClick={() => state === "loaded" && setOpen(true)}
			onKeyDown={(e) => {
				if (state === "loaded" && (e.key === "Enter" || e.key === " ")) {
					e.preventDefault();
					setOpen(true);
				}
			}}
			className={cn(
				"relative block h-40 overflow-hidden rounded-sm border border-hairline",
				state === "loading" && "w-40 bg-sunken",
				state === "loaded" && "cursor-zoom-in",
			)}
		>
			{state === "loading" ? (
				<span
					aria-hidden
					className="absolute inset-0 flex items-center justify-center text-meta text-ink-dim"
				>
					loading…
				</span>
			) : null}
			<img
				src={src}
				alt={name || "attachment"}
				onLoad={() => setState("loaded")}
				onError={() => setState("error")}
				className={cn(
					"h-40 max-w-full rounded-sm object-contain",
					state === "loading" && "invisible",
				)}
			/>
		</span>
		</>
	);
}

/* The full-screen viewer.

   PORTALED TO <body>, deliberately: the thumbnail lives inside the transcript's
   scroller, whose fade mask and overflow clip a `fixed` child to the message
   band (measured on the real build: the overlay covered only the area between
   header and composer, and the ✕ landed under the header's session menu).
   Unlike Sheet — which stays in the phone column so the screenshot surface
   contains it — a photo viewer wants the whole screen.

   `useModalLayer` is the app's one modal contract: it makes every sibling of
   the dialog's ancestors inert (with the portal that is the whole app root),
   moves focus to the ✕, traps Tab, closes on Escape and returns focus to the
   thumbnail. */
function Viewer({ src, name, onClose, returnFocusRef }: {
	name?: string;
	src: string; onClose: () => void;
	returnFocusRef: React.RefObject<HTMLElement | null>;
}) {
	const { dialogRef, closeRef } = useModalLayer({ open: true, onClose, returnFocusRef });
	return createPortal(
		<div
			ref={dialogRef}
			role="dialog"
			aria-modal="true"
			aria-label={name || "Image attachment"}
			data-attachment-viewer
			onClick={onClose}
			className="fixed inset-0 z-[100] flex items-center justify-center bg-black/90 p-2"
		>
			<img src={src} alt={name || "attachment full size"} className="max-h-full max-w-full object-contain" />
			<button
				ref={closeRef}
				type="button"
				aria-label="close"
				onClick={onClose}
				style={{ top: "max(0.75rem, env(safe-area-inset-top))" }}
				className="absolute end-3 flex h-11 w-11 items-center justify-center rounded-full bg-black/60 text-white"
			>
				✕
			</button>
		</div>,
		document.body,
	);
}
