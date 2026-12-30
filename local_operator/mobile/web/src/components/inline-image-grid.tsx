/**
 * Labeled local image grid for the `image_grid` inline visual.
 *
 * Tiles fetch from the relay's `/inline-image` route (session-cookie auth via a
 * same-origin `<img src>`, revalidated by ETag so an overwritten `after.png` is
 * never served stale for a day). A fixed 4:3 well reserves layout height before
 * bytes arrive, `object-contain` never crops a screenshot's content, and an
 * errored tile keeps its `<figcaption>` beside a muted placeholder rather than
 * painting a browser broken-image glyph.
 *
 * Tap/Enter opens a full-viewport lightbox portaled to `<body>` (outside the
 * transcript scroller's overflow clip and fade mask, matching AttachmentImage's
 * Viewer) built on the app's one `useModalLayer` modal contract: inert siblings,
 * focus trap, Escape to close and focus return to the opening tile.
 */
import { useCallback, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { inlineImageUrl } from "../api";
import type { ImageGrid } from "../inline-ui-parts";
import { messageRuntime } from "../store";
import { cn } from "../lib/cn";
import { InlineMarkdown, inlinePlainText } from "./markdown";
import { useModalLayer } from "./ui/use-modal-layer";

// Static class names only so Tailwind's source scanner emits every branch
// (dynamic `grid-cols-${n}` strings are invisible to the compiler). Narrow phone
// containers keep 2 columns for 3- and 4-column grids; 2 stays 2 and 1 stays 1.
const GRID_CLASSES: Record<number, string> = {
	1: "grid grid-cols-1 gap-2",
	2: "grid grid-cols-2 gap-2",
	3: "grid grid-cols-2 gap-2 @[480px]:grid-cols-3",
	4: "grid grid-cols-2 gap-2 @[520px]:grid-cols-4",
};

export function imageBasename(src: string): string {
	return src.split("/").filter(Boolean).pop() || src;
}

function GridTile({
	item,
	sessionId,
	index,
	onOpen,
}: {
	item: ImageGrid["images"][number];
	sessionId: string;
	index: number;
	onOpen: (index: number, element: HTMLElement) => void;
}) {
	const [state, setState] = useState<"loading" | "loaded" | "error">("loading");
	const label = item.label;
	// Only an AUTHORED label is inline Markdown. The basename fallback is a
	// filename, not prose: it paints literally (no emphasis/code parsing of
	// `photo_album_final.png`) and names the tile verbatim.
	const fallback = imageBasename(item.src);
	const caption = label !== undefined ? inlinePlainText(label) : fallback;
	const url = inlineImageUrl(sessionId, item.src);
	return (
		<figure className="m-0 flex min-w-0 flex-col gap-1" data-image-tile={index}>
			<button
				type="button"
				aria-label={caption}
				aria-haspopup="dialog"
				data-image-state={state}
				onClick={(e) => onOpen(index, e.currentTarget)}
				className={cn(
					"relative flex aspect-[4/3] w-full items-center justify-center overflow-hidden rounded-md border border-hairline bg-sunken p-0",
					"focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent",
					state === "loaded" && "cursor-zoom-in",
				)}
			>
				{state === "error" ? (
					<span data-image-error="" className="flex flex-col items-center justify-center gap-1 text-ink-dim">
						<span aria-hidden className="text-body">⊘</span>
						<span className="text-meta">image unavailable</span>
					</span>
				) : (
					<>
						{state === "loading" ? (
							<span aria-hidden className="absolute inset-0 flex items-center justify-center text-meta text-ink-dim">
								⋯
							</span>
						) : null}
						<img
							src={url}
							alt={caption}
							loading="lazy"
							onLoad={() => setState("loaded")}
							onError={() => setState("error")}
							className={cn("h-full w-full object-contain", state === "loading" && "invisible")}
						/>
					</>
				)}
			</button>
			<figcaption
				title={caption}
				className="line-clamp-2 min-w-0 break-words text-meta leading-snug text-ink-muted"
			>
				<bdi dir="auto">{label !== undefined ? <InlineMarkdown text={label} /> : fallback}</bdi>
			</figcaption>
		</figure>
	);
}

export function InlineImageGrid({
	value,
	sessionId,
}: {
	value: ImageGrid;
	sessionId: string;
}) {
	const [activeIndex, setActiveIndex] = useState<number | null>(null);
	const returnFocusRef = useRef<HTMLElement | null>(null);
	const images = value.images;
	const openAt = useCallback((index: number, element: HTMLElement) => {
		returnFocusRef.current = element;
		setActiveIndex(index);
	}, []);
	const close = useCallback(() => setActiveIndex(null), []);
	const count = images.length;
	const step = useCallback(
		(delta: number) => {
			if (count <= 1) return;
			setActiveIndex((current) => (current === null ? 0 : (current + delta + count) % count));
		},
		[count],
	);

	return (
		<section className="@container min-w-0" data-inline-image-grid="" data-columns={value.columns} aria-label={inlinePlainText(value.title)}>
			<h3 className="mb-2 mt-0 min-w-0 text-body-sm font-medium text-ink">
				<bdi dir="auto"><InlineMarkdown text={value.title} /></bdi>
			</h3>
			<div
				className={GRID_CLASSES[value.columns] ?? GRID_CLASSES[2]}
				data-grid-columns={value.columns}
			>
				{images.map((item, index) => (
					<GridTile
						key={`${item.src}\u0000${index}`}
						item={item}
						sessionId={sessionId}
						index={index}
						onOpen={openAt}
					/>
				))}
			</div>
			{activeIndex !== null && images[activeIndex] ? (
				<ImageGridLightbox
					images={images}
					sessionId={sessionId}
					index={activeIndex}
					onStep={step}
					onClose={close}
					returnFocusRef={returnFocusRef}
				/>
			) : null}
		</section>
	);
}

function ImageGridLightbox({
	images,
	sessionId,
	index,
	onStep,
	onClose,
	returnFocusRef,
}: {
	images: ImageGrid["images"];
	sessionId: string;
	index: number;
	onStep: (delta: number) => void;
	onClose: () => void;
	returnFocusRef: React.RefObject<HTMLElement | null>;
}) {
	const current = images[index];
	// Only an authored label is inline Markdown; a basename fallback stays a
	// literal filename. Dialog name and image alt are always plain text.
	const authored = current.label;
	const fallback = imageBasename(current.src);
	const label = authored !== undefined ? inlinePlainText(authored) : fallback;
	const { dialogRef, closeRef } = useModalLayer({ open: true, onClose, returnFocusRef });
	const hasMany = images.length > 1;
	return createPortal(
		<div
			ref={dialogRef}
			role="dialog"
			aria-modal="true"
			aria-label={label}
			data-image-grid-viewer=""
			onClick={onClose}
			onKeyDown={(e) => {
				if (!hasMany) return;
				if (e.key === "ArrowRight") {
					e.preventDefault();
					onStep(1);
				} else if (e.key === "ArrowLeft") {
					e.preventDefault();
					onStep(-1);
				}
			}}
			className="fixed inset-0 z-[100] flex flex-col items-center justify-center bg-black/90 p-3"
		>
			<div
				className="flex min-h-0 w-full max-w-3xl flex-1 items-center justify-center"
				onClick={(e) => e.stopPropagation()}
			>
				<img
					key={current.src}
					src={inlineImageUrl(sessionId, current.src)}
					alt={label}
					className="max-h-full max-w-full object-contain"
				/>
			</div>
			<div
				className="flex w-full max-w-3xl items-center justify-between gap-2 pt-2 text-white"
				onClick={(e) => e.stopPropagation()}
			>
				<div className="min-w-0 flex-1">
					<p className="m-0 line-clamp-2 text-body-sm"><bdi dir="auto">{authored !== undefined ? <InlineMarkdown text={authored} /> : fallback}</bdi></p>
					{hasMany ? (
						<p className="m-0 text-meta text-white/75 tabular-nums" aria-live="polite">
							{messageRuntime.t("relay.chart.position", { index: String(index + 1), count: String(images.length) })}
						</p>
					) : null}
				</div>
				{hasMany ? (
					<div className="flex shrink-0 items-center gap-1">
						<button
							type="button"
							aria-label={messageRuntime.t("relay.chrome.list.section.previous")}
							onClick={() => onStep(-1)}
							className="flex h-11 w-11 items-center justify-center rounded-full bg-black/60 text-white focus-visible:outline-accent"
						>
							<span aria-hidden>‹</span>
						</button>
						<button
							type="button"
							aria-label="Next"
							onClick={() => onStep(1)}
							className="flex h-11 w-11 items-center justify-center rounded-full bg-black/60 text-white focus-visible:outline-accent"
						>
							<span aria-hidden>›</span>
						</button>
					</div>
				) : null}
			</div>
			<button
				ref={closeRef}
				type="button"
				aria-label={messageRuntime.t("relay.asks.arrival.close")}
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
