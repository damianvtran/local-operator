/**
 * The bell: the door to the inbox, with the page's ONE waiting count on it
 * (ask revamp, PR 3a; design spec §2 and §10 — "Bell on every screen of both.
 * Badge = waiting asks only, same number as everywhere").
 *
 * The number is the list stream's per-row `asks_open` summed over every
 * conversation (`useWaitingTotal`), so it is live without a read of its own and
 * is the same unit as the dock, the row chip and the sheet title: asks, with
 * timed-out ones left out. It is NOT the inbox's own unread badge (unread updates
 * plus unread asks, D16) — that stays on the list's drawer row, where the inbox
 * is listed.
 *
 * Absent when this relay serves no inbox (`inboxServed`): a bell with nowhere to
 * go would be a dead control.
 */
import { cn } from "../lib/cn";
import { badgeText, inboxServed } from "../lib/notifications";
import { navigate } from "../router";
import { messageRuntime, useCapabilities, useNotificationsBlock, useWaitingTotal } from "../store";
import { ChromeIcon } from "./ui/chrome-icon";

export function AskBell({ className }: { className?: string }) {
	const capabilities = useCapabilities();
	const block = useNotificationsBlock();
	const waiting = useWaitingTotal();
	if (!inboxServed(capabilities, block)) return null;
	const badge = badgeText(waiting);
	return (
		<button
			type="button"
			data-testid="ask-bell"
			onClick={() => navigate("/notifications")}
			aria-label={
				waiting > 0
					? messageRuntime.t("relay.asks.bell.waiting", { count: waiting })
					: messageRuntime.t("relay.notifications.title")
			}
			className={cn("relative", className)}
		>
			<ChromeIcon name="bell" />
			{badge !== undefined ? (
				<span
					aria-hidden
					className="absolute end-1 top-1.5 flex min-w-4 items-center justify-center rounded-full bg-accent px-1 text-meta font-semibold leading-4 text-on-accent tabular-nums"
				>
					{badge}
				</span>
			) : null}
		</button>
	);
}
