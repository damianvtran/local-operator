/**
 * Vertical rail timeline for the `timeline` inline visual on the phone.
 *
 * Inherits page reading direction (never `dir="ltr"` — that is reserved for
 * SVG plot surfaces): flex rows and logical utilities mirror the rail to the
 * inline-start under RTL, while `<bdi>` inside `text-start` paragraphs isolates
 * mixed-script dates, labels and descriptions. Full descriptions stay readable
 * and every cell wraps anywhere, so 320px never scrolls sideways and
 * `ChartBlock`'s measured `wide` rail stays inactive.
 */
import { useId } from "react";
import type { Timeline } from "../inline-ui-parts";
import { messageRuntime, useLocaleSnapshot } from "../store";
import { ChartBlock, type DataTable } from "./inline-chart-frame";
import { InlineMarkdown, inlinePlainText } from "./markdown";

const t = messageRuntime.t;

export function InlineTimeline({ value }: { value: Timeline }) {
	const { uiLocale: locale } = useLocaleSnapshot();
	const hlSet = new Set(value.highlight ?? []);
	const highlightLabels = [...new Set(
		value.events.filter(e => hlSet.has(e.label.trim())).map(e => e.label),
	)];
	const hasMatchedHighlight = highlightLabels.length > 0;
	// `caption` names the highlighted milestones (never row keys, which are
	// dates here); `""` suppresses the generic caption when none matched. The
	// same summary also describes the rail `<ol>` directly, because `<caption>`
	// lives inside the collapsed `hidden` table panel where AT cannot reach it
	// as the list's own description unless referenced from outside it.
	const highlightSummary = hasMatchedHighlight
		? new Intl.ListFormat(locale, { type: "unit", style: "short" }).format(highlightLabels.map(inlinePlainText))
		: "";
	const hlSummaryId = useId();
	const table: DataTable = {
		corner: t("relay.chart.timeline_date"),
		columns: [t("relay.chart.timeline_event"), t("relay.chart.timeline_details")],
		textColumns: true,
		caption: highlightSummary,
		rows: value.events.map(e => ({
			label: e.date,
			cells: [e.label, e.description?.trim() ? e.description : ""],
			highlight: hlSet.has(e.label.trim()),
		})),
	};
	return (
		<ChartBlock title={value.title} toggleLabel={t("relay.chart.timeline_data")} table={table}>
			{({ titleId }) => (
				<>
					{hasMatchedHighlight ? <span id={hlSummaryId} className="sr-only">{highlightSummary}</span> : null}
					<ol aria-labelledby={titleId} aria-describedby={hasMatchedHighlight ? hlSummaryId : undefined} className="mt-2 min-w-0 list-none ps-0">
						{value.events.map((event, index) => {
							const hl = hlSet.has(event.label.trim());
							const last = index === value.events.length - 1;
							return (
								<li key={index} data-highlighted={hl ? "" : undefined} className="flex min-w-0 items-stretch gap-3">
									<div aria-hidden="true" className="flex w-4 shrink-0 flex-col items-center self-stretch">
										<div className="mt-[3px] flex size-3 shrink-0 items-center justify-center">
											<div className={hl ? "size-3 rounded-full bg-accent" : "size-2 rounded-full bg-ink-muted"} />
										</div>
										{last ? null : <div className="mt-1 w-px flex-1 bg-hairline" />}
									</div>
									{/* Spacing lives on the content column (never on `<li>`) so the
									    rail column stretches unbroken across the 20px inter-item gap. */}
									<div className={last ? "min-w-0 flex-1" : "min-w-0 flex-1 pb-5"}>
										<p className={hl ? "text-start text-meta font-medium text-ink wrap-anywhere" : "text-start text-meta text-ink-muted wrap-anywhere"}>
											<bdi><InlineMarkdown text={event.date} /></bdi>
										</p>
										<p className={hl ? "mt-0.5 text-start text-body-sm font-semibold text-accent wrap-anywhere" : "mt-0.5 text-start text-body-sm font-medium text-ink wrap-anywhere"}>
											<bdi><InlineMarkdown text={event.label} /></bdi>
										</p>
										{event.description?.trim() ? (
											<p className="mt-1 text-start text-body-sm text-ink-muted wrap-anywhere"><bdi><InlineMarkdown text={event.description} /></bdi></p>
										) : null}
									</div>
								</li>
							);
						})}
					</ol>
				</>
			)}
		</ChartBlock>
	);
}
