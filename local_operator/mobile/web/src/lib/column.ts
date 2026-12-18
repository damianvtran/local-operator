/**
 * The session column's height budget — the one place the phone's bounded
 * regions agree on what they are bounded BY.
 *
 * Every capped region in the session column (the pending card, the todos and
 * subagent panels) has to be measured against that column, and `dvh` is not
 * that column. `screens/session-view.tsx` pins the column to
 * `visualViewport.height` in px so the composer stays above the iOS keyboard,
 * while `dvh` follows the DYNAMIC viewport — and a virtual keyboard is an
 * overlay, so it shrinks the first and leaves the second alone (`index.html`
 * sets no `interactive-widget`, so the spec default `resizes-visual` applies).
 * The two agree only while no keyboard is open.
 *
 * That divergence is not theoretical. A `60dvh` card stayed 468px tall inside a
 * column that had fallen to 480px on a 360x780 phone with a 300px keyboard, and
 * `send` — the only way to submit a free-text or secret answer — went under the
 * column's clipped foot (the column is `overflow-hidden`) with no gesture that
 * recovered it. Same arithmetic at 390x844 with a 260px keyboard.
 *
 * So the caps are written against `--lo-vvh`, which the session view publishes
 * from the SAME `visualViewport` handler that pins the column — one number, one
 * writer, so a cap cannot drift from the box it bounds. `100dvh` is the
 * fallback for a browser without `visualViewport` and for a surface outside the
 * column, which is the pre-pin behaviour rather than a new one.
 *
 * These are inline styles rather than Tailwind arbitrary values on purpose.
 * The fraction is a layout contract shared by three components, so it belongs
 * in one named constant instead of being retyped as a class string in each —
 * and a class string is also unassertable: the vitest layer runs under
 * happy-dom with no stylesheet, so `getComputedStyle` on a Tailwind class
 * returns "". A round-1 review shipped a broken cap past four assertions that
 * only compared class names. An inline style resolves, so a cap that stops
 * tracking the column fails a test.
 */

/** The custom property the session view publishes its pinned height as. */
export const COLUMN_HEIGHT_VAR = "--lo-vvh";

/** The custom property the session view publishes its pinned TOP as.
 *
 *  Same writer, same handler, same instant as {@link COLUMN_HEIGHT_VAR}: an
 *  overlay that read one of them from somewhere else would drift from the pin
 *  the moment the other moved. */
export const COLUMN_TOP_VAR = "--lo-vvh-top";

/** The VISIBLE height at or below which the column takes its short layout.
 *
 *  Initialised from the visual viewport and committed as React state on the
 *  pinned column by the same handler that writes {@link COLUMN_HEIGHT_VAR}.
 *  It is read in CSS through the `short-column:` variant and passed to the
 *  footer fit in that same render. 480 px is the bound the short footer was designed against (commit 8e65fe84, measured at
 *  844x390 landscape) and it now also covers portrait phones with the keyboard
 *  up: 320x700 or 390x844 with a 260-300 px keyboard leaves 400-584 px, and the
 *  layouts that need the room (under ~480 px) are the ones that switch.
 *  A media query on the same number read the LAYOUT viewport, which a virtual
 *  keyboard does not shrink on iOS or Chrome for Android (review R1-1). */
export const SHORT_COLUMN_PX = 480;

/**
 * A question awaiting an answer outranks a task list (branding §7), so the
 * card may claim more of the column than the panels beside it. Fractions
 * rather than pixels because the bound has to hold on every phone, not on the
 * one it was measured on.
 */
export const PENDING_CARD_FRACTION = 0.6;
export const PANEL_FRACTION = 0.4;
/**
 * The share of the column one ask QUESTION's text may take in an `AskCard`
 * (asks sheet, notifications) before it scrolls inside itself. WHY: an agent
 * once put a whole proposed team brief in a question; the card's options and
 * free-text field then sat a screenful below it. Bounding the question text,
 * not the card, keeps the answer controls directly beneath a short visible
 * excerpt, whatever the question's length — the PendingCard lesson (content
 * may scroll, the control that answers may not) applied per question.
 */
export const ASK_QUESTION_FRACTION = 0.3;

/**
 * The `$skill` tray's share of the column.
 *
 * Shown while the keyboard is up by definition, so a `vh` cap measured the
 * wrong box: on a 390x844 phone the old `min(45vh, 22rem)` resolved to its
 * `22rem` term while the keyboard-shrunk column was 508 px, leaving the tray
 * 69 % of the column and the composer's send disc 12 of its 44 px on screen
 * (design D1 / agent review M2). 0.45 of the COLUMN leaves the composer's own
 * height plus the above-composer slot the rest at every keyboard size the
 * product supports, and the tray scrolls rather than growing.
 */
export const SKILL_TRAY_FRACTION = 0.45;

/** A sheet's pinned footer takes at most this share of the column and scrolls
 *  inside itself past it (design D1, QA Q-1): at 200% text on a 320x568 phone the
 *  uncapped bar, with the dismiss reasons open, left the reading area 0-14 px. */
export const SHEET_FOOTER_FRACTION = 0.4;

/** What a sheet's scroller keeps, as a share of the column, while a footer is
 *  present: footer cap + this + the header stays inside the sheet's own 0.85
 *  cap, so the question is always at least this tall. */
export const SHEET_READING_MIN_FRACTION = 0.28;

/** `min-height` in column units, the floor twin of `columnCap`. */
export function columnFloor(fraction: number): { minHeight: string } {
	return {
		minHeight: `calc(var(${COLUMN_HEIGHT_VAR}, 100dvh) * ${fraction})`,
	};
}

/** A panel that is exactly this share of the column, whatever it holds: the floor and
 *  the cap are the same number. Spelled as `min-height` + `max-height`, not `height`,
 *  because an inline `height: calc(var(...))` is dropped by the happy-dom layer and a
 *  test could not fail on it. */
export function columnHeight(fraction: number): { minHeight: string; maxHeight: string } {
	return { ...columnFloor(fraction), ...columnCap(fraction) };
}

/** `max-height` in column units — see the module docstring for why not `dvh`. */
export function columnCap(fraction: number): { maxHeight: string } {
	return {
		maxHeight: `calc(var(${COLUMN_HEIGHT_VAR}, 100dvh) * ${fraction})`,
	};
}

/**
 * The `$skill` tray's cap while a question is waiting — TWO rows, not a share
 * of the column (design D5).
 *
 * A question outranks a list (branding §7), and 45 % of the column did not
 * leave it room. Measured on this branch with a pending approval and the tray
 * at eight rows: the slot was 29.4 px at a 508 px column, 52.5 at 470, 54.2 at
 * 553 and 62.4 at 320x568, while the card's question needs ~114 px — so the
 * question started ABOVE the slot and only the green decision row stayed on
 * screen (at 508 even that row was 14.4 px clipped). The user was asked to
 * approve something they could not read.
 *
 * Two rows keep `$name` discoverable, the list scrolls inside them, and the
 * card gets the rest: the same columns then land at 162/168/207/222.
 *
 * Rows rather than a fraction because the bound is a COUNT. A row's floor is
 * the repo's 44 px touch target (`min-h-11`) and the tray adds `py-1`, so the
 * cap is `2 x 44 + 8` = 96 px — written in rem so a reader who scales the root
 * type still gets exactly two rows rather than two-and-a-bit.
 */
export const SKILL_TRAY_ASK_ROWS = 2;

/** `max-height` while an ask or approval is pending, else the usual fraction. */
export function skillTrayCap(questionPending: boolean): { maxHeight: string } {
	return questionPending
		? { maxHeight: `calc(${SKILL_TRAY_ASK_ROWS} * 2.75rem + 0.5rem)` }
		: columnCap(SKILL_TRAY_FRACTION);
}

/**
 * The box a VIEWPORT-anchored overlay must cover, in column units.
 *
 * `position: fixed` resolves against the LAYOUT viewport, and a virtual
 * keyboard does not shrink that one (`resizes-visual`) — it is the VISUAL
 * viewport that shrinks, which is the box the column is pinned to. So an
 * overlay that simply says `fixed inset-0` sits half under the keyboard on the
 * phone this surface exists for. Reading the pin's own two numbers
 * ({@link COLUMN_TOP_VAR} + {@link COLUMN_HEIGHT_VAR}) makes the overlay and
 * the column the same box by construction rather than by agreement.
 *
 * `0px`/`100dvh` is the fallback for a surface outside the session view — the
 * list and pair screens mount sheets too, publish no pin, and
 * their columns are `h-dvh` — and for a browser without `visualViewport`, where
 * the two viewports coincide anyway.
 *
 * WHY `position` IS RETURNED FROM HERE rather than left as a Tailwind class.
 * The anchoring is the half of this fix that a revert would silently undo: back
 * to `absolute` and the overlay is a child of whichever ancestor is positioned
 * again (measured on the real bundle: a 390x53 box, panel top -263). A class
 * string is unassertable at the happy-dom layer — it resolves no stylesheet —
 * while an inline declaration resolves, so the anchoring lives beside the rest
 * of the box and a test can fail on it.
 */
export function columnBox(): { position: "fixed"; top: string; height: string } {
	return {
		position: "fixed",
		top: `var(${COLUMN_TOP_VAR}, 0px)`,
		height: `var(${COLUMN_HEIGHT_VAR}, 100dvh)`,
	};
}
