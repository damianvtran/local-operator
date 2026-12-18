/**
 * Segmented — a small two-or-more way switch for ONE region (the asks sheet's
 * Step | List). It is a tablist because choosing a segment swaps what the region
 * shows: each segment is a `tab` with `aria-selected`, the region it drives is
 * the caller's `tabpanel`, and the keys are the tablist keys (arrows move and
 * select, Home and End jump), with a roving tab stop so Tab passes over the
 * group once. Left and Right follow the reading direction.
 *
 * Every segment is a 44 px target, and the whole group goes inert while the
 * caller is busy (`disabled`): a disabled tab is dimmed and stays in the tree.
 */
import { useRef, type KeyboardEvent } from "react";
import { cn } from "../../lib/cn";

export interface SegmentedOption<T extends string> {
	value: T;
	label: string;
	/** The tab's DOM id, so the caller's `tabpanel` can name the selected one. */
	id: string;
}

export function Segmented<T extends string>({
	label,
	options,
	value,
	onChange,
	disabled = false,
	panelId,
}: {
	label: string;
	options: readonly SegmentedOption<T>[];
	value: T;
	onChange: (next: T) => void;
	disabled?: boolean;
	/** The `tabpanel` the group drives (`aria-controls` on each tab). */
	panelId?: string;
}) {
	const refs = useRef<(HTMLButtonElement | null)[]>([]);
	const move = (to: number) => {
		const next = options[(to + options.length) % options.length];
		if (!next) return;
		onChange(next.value);
		refs.current[options.indexOf(next)]?.focus();
	};
	const onKeyDown = (event: KeyboardEvent<HTMLButtonElement>, index: number) => {
		if (disabled) return;
		const rtl = getComputedStyle(event.currentTarget).direction === "rtl";
		const forward = rtl ? "ArrowLeft" : "ArrowRight";
		const back = rtl ? "ArrowRight" : "ArrowLeft";
		if (event.key === forward) move(index + 1);
		else if (event.key === back) move(index - 1);
		else if (event.key === "Home") move(0);
		else if (event.key === "End") move(options.length - 1);
		else return;
		event.preventDefault();
	};
	return (
		<div
			role="tablist"
			aria-label={label}
			data-testid="segmented"
			className="flex shrink-0 rounded-sm border border-control"
		>
			{options.map((option, index) => {
				const selected = option.value === value;
				return (
					<button
						key={option.value}
						ref={(node) => {
							refs.current[index] = node;
						}}
						id={option.id}
						type="button"
						role="tab"
						aria-selected={selected}
						aria-controls={panelId}
						aria-disabled={disabled || undefined}
						disabled={disabled}
						tabIndex={selected ? 0 : -1}
						data-testid={`segmented-${option.value}`}
						onClick={() => onChange(option.value)}
						onKeyDown={(event) => onKeyDown(event, index)}
						className={cn(
							"flex min-h-[44px] min-w-[44px] items-center justify-center border-b-2 px-[10px] text-body-sm",
							/* The selection is a fill, a weight AND an accent underline: a fill alone
							   was ~1.0:1 against the panel in the dark themes. */
							selected
								? "border-accent bg-accent-wash font-semibold text-ink"
								: "border-transparent text-ink-muted active:bg-surface",
							disabled && "opacity-60",
						)}
					>
						{option.label}
					</button>
				);
			})}
		</div>
	);
}
