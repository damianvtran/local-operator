// Shared by the ask tests: the ⋯ menu beside Send holds Decline, Dismiss… and Skip
// (PR 3c, the app's Send bar), so a test reaches them by opening it first.
import { fireEvent, screen } from "@testing-library/react";

export const MORE_ACTIONS = /^More: decline, dismiss, skip$/;

/** The menu item, opening the menu if it is closed; `null` when there is no ⋯ (a
 *  timed-out or settled card) or no such item. */
export function menuItem(name: RegExp): HTMLElement | null {
	if (!screen.queryByRole("menu")) {
		const button = screen.queryByRole("button", { name: MORE_ACTIONS });
		if (!button) return null;
		fireEvent.click(button);
	}
	return screen.queryByRole("menuitem", { name });
}

export function chooseMenu(name: RegExp): void {
	const item = menuItem(name);
	if (!item) throw new Error(`no menu item ${String(name)}`);
	fireEvent.click(item);
}
