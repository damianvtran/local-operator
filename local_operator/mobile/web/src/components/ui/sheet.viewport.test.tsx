// @vitest-environment happy-dom
//
// THE SHEET BELONGS TO THE PHONE'S VIEWPORT, NOT TO WHICHEVER ANCESTOR HAPPENS
// TO BE POSITIONED. This is the regression the operator hit on the approvals
// sheet.
//
// WHAT WENT WRONG. The overlay was `absolute inset-0`, which resolves against
// the nearest POSITIONED ancestor — and in the session view that is not the
// column. The header hangs inside a `relative` div (so the session-health ladder
// can anchor to that div's bottom) and `GateSheet` is mounted inside the header,
// so the dialog's box resolved to 390x53 — the header — and the bottom-anchored
// panel landed at top=-263 / bottom=53 on a 390x844 screen: a 53px sliver of the
// panel's own tail at the top of the display, cut mid-sentence, with the buttons
// and the ✕ 263px above a screen that cannot scroll up to them.
//
// The unit half is the same lesson `session-view.overflow.test` records for the
// ask card, and the sheet was the one bounded region still exempt from it:
// `max-h-[85dvh]` follows the DYNAMIC viewport while the column is pinned to
// `visualViewport.height`, and a virtual keyboard shrinks only the second. With
// the column at a 480px visual viewport the asks sheet's panel rendered 717px
// tall (85dvh of an 844px layout viewport), 237px of it above the screen.
//
// WHAT THIS LAYER CAN PROVE, AND WHAT IT CANNOT. happy-dom does no layout — every
// box is 0x0 — so "the panel is on screen" is unanswerable here, and it carries
// no viewport units either. Two things it DOES resolve, and both are asserted
// below: the panel's `max-height` (the cap that has to track the column) and the
// dialog's `position` (the anchoring that keeps the overlay off whatever ancestor
// happens to be positioned). They fail on a cap that stops tracking the pin, and
// on a revert to `absolute` — the revert that causes this whole ticket.
// The pixels are asserted on the real bundle: the capture rig measured the gate
// sheet's panel at top=-263/bottom=53 before the fix and top=528/bottom=844 after
// it, and the asks sheet's at 717px tall clipped in a 480px pinned column before
// it and 408px after — the frames and the numbers are on the PR.
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { useState, type CSSProperties } from "react";
import { afterEach, describe, expect, it } from "vitest";
import { COLUMN_HEIGHT_VAR, COLUMN_TOP_VAR } from "../../lib/column";
import { Sheet } from "./sheet";

afterEach(cleanup);

/** The REAL mount shape: a column that publishes the pin, the `relative` header
 *  wrapper the ladder hangs off, the header itself, and the sheet inside it —
 *  the arrangement that put the approvals panel 263px above a 390x844 screen. */
function mountInHeader(pinPx: number, offsetPx = 0) {
	const pin = {
		[COLUMN_HEIGHT_VAR]: `${pinPx}px`,
		[COLUMN_TOP_VAR]: `${offsetPx}px`,
	} as CSSProperties;
	const { container } = render(
		<div className="h-dvh" style={pin}>
			<div className="relative">
				<header data-testid="column-header">
					<Sheet open onClose={() => {}} title="Approvals in this session">
						<p>Ask parks every gated tool call until you answer its card.</p>
					</Sheet>
				</header>
			</div>
		</div>,
	);
	const dialog = screen.getByRole("dialog");
	const panel = dialog.querySelector<HTMLElement>(".lo-sheet-panel");
	if (!panel) throw new Error("no sheet panel");
	return { container, dialog, panel };
}

describe("the sheet overlay's box", () => {
	it("is anchored to the viewport, not to whichever ancestor is positioned", () => {
		// Mounted inside a POSITIONED wrapper on purpose: this is the real shape
		// (the session view's header sits in a `relative` div) and the shape in
		// which `absolute inset-0` resolved to a 390x53 box and put the panel
		// 263px above a 390x844 screen.
		const { dialog } = mountInHeader(844);
		expect(getComputedStyle(dialog).position).toBe("fixed");
	});

	it("reads the panel's cap from the column's pin, so it cannot be taller than the column", () => {
		const { panel } = mountInHeader(480);
		// Column units: the cap resolves against the pinned visual viewport the
		// column was pinned to, fraction and all. `85dvh` resolves to nothing
		// here, which is exactly how the divergence shipped.
		expect(getComputedStyle(panel).maxHeight).toContain("480px");
		expect(getComputedStyle(panel).maxHeight).toContain("0.85");
	});

	it("tightens with the pin instead of holding a second source of truth", () => {
		const tall = mountInHeader(844);
		expect(getComputedStyle(tall.panel).maxHeight).toContain("844px");
		cleanup();
		// A keyboard-sized visual viewport: the same fraction of a smaller box.
		const short = mountInHeader(300);
		expect(getComputedStyle(short.panel).maxHeight).toContain("300px");
	});

	it("stays in the phone column instead of becoming a body portal", () => {
		// The cmux screenshot surface IS this column, and a body portal paints
		// outside it — the reason the in-flow overlay exists at all. Whatever
		// anchors the overlay to the viewport, it must not be bought with a
		// portal: the node stays where the caller mounted it.
		const { container, dialog } = mountInHeader(844);
		expect(screen.getByTestId("column-header").contains(dialog)).toBe(true);
		expect(container.firstElementChild?.contains(dialog)).toBe(true);
	});

	it("keeps the panel's content scrollable inside whatever the cap allows", () => {
		// A cap is only a bound: the tail has to stay reachable through the
		// panel's own scroller, which is also what `min-h-0` is for — a flex
		// child defaults to `min-height: auto` and would refuse to shrink.
		const { panel } = mountInHeader(480);
		const scroller = panel.querySelector<HTMLElement>(".lo-scroll");
		expect(scroller).not.toBeNull();
		expect(scroller?.className).toContain("overflow-y-auto");
		expect(scroller?.className).toContain("min-h-0");
		expect(panel.contains(scroller)).toBe(true);
	});
});

describe("the sheet's pinned footer", () => {
	/* WHY THESE ARE CLASS/STYLE ASSERTIONS: happy-dom does no layout, so the
	   pixels (reading area >= 28% of the column at 200% text on 320x568) are
	   measured on the real bundle by `scripts/mobile_asks_capture.py`'s
	   `footer.readingShare`. Here: the cap that makes the footer scroll inside
	   itself, and the floor that stops it squeezing the reader out (QA Q-1). */
	function mountWithFooter(pinPx: number) {
		const pin = { [COLUMN_HEIGHT_VAR]: `${pinPx}px` } as CSSProperties;
		render(
			<div style={pin}>
				<Sheet open onClose={() => {}} title="Questions" footer={<div>bar</div>}>
					<p>body</p>
				</Sheet>
			</div>,
		);
		const dialog = screen.getByRole("dialog");
		return {
			dialog,
			footer: dialog.querySelector<HTMLElement>("[data-sheet-footer]"),
			scroller: dialog.querySelector<HTMLElement>(".lo-scroll"),
		};
	}

	it("caps the footer at 40% of the column and lets it scroll inside itself", () => {
		const { footer } = mountWithFooter(568);
		expect(footer).not.toBeNull();
		expect(footer?.className).toContain("overflow-y-auto");
		expect(footer?.className).toContain("overscroll-contain");
		expect(footer?.className).toContain("min-h-0");
		// NOT shrinkable (QA Q-3): the scroller's `flex-1` would otherwise take the
		// footer's height at default text. The cap bounds it instead.
		expect(footer?.className).toContain("shrink-0");
		expect(footer?.className.split(" ")).not.toContain("shrink");
		expect(getComputedStyle(footer as HTMLElement).maxHeight).toContain("568px");
		expect(getComputedStyle(footer as HTMLElement).maxHeight).toContain("0.4");
	});

	it("draws the top rule on the non-scrolling wrapper, and hides the wrapper while the bar is empty", () => {
		// On the wrapper, not the bar inside it: a rule on the scrolling content
		// scrolled away with it (design D9).
		const { footer } = mountWithFooter(568);
		expect(footer?.className).toContain("border-t");
		expect(footer?.className).toContain("border-hairline");
		expect(footer?.className).toContain("has-[>:empty]:hidden");
	});

	it("gives the reading area a floor of 28% of the column, only when a footer is present", () => {
		const { scroller } = mountWithFooter(568);
		expect(getComputedStyle(scroller as HTMLElement).minHeight).toContain("568px");
		expect(getComputedStyle(scroller as HTMLElement).minHeight).toContain("0.28");
		cleanup();
		render(
			<Sheet open onClose={() => {}} title="Plain">
				<p>body</p>
			</Sheet>,
		);
		const plain = screen.getByRole("dialog").querySelector<HTMLElement>(".lo-scroll") as HTMLElement;
		expect(plain.style.minHeight).toBe("");
	});

	it("keeps the title to two lines so large text cannot eat the header", () => {
		mountWithFooter(568);
		expect(screen.getByText("Questions").className).toContain("line-clamp-2");
	});
});

describe("modal background inertness on commit", () => {
	it("marks background siblings inert and aria-hidden before MutationObserver observes the dialog", async () => {
		// Regression for the notifications.round1.test.tsx RW2 flake on main:
		// when a sheet opens from an async handler (outside `act()`), React
		// commits the dialog DOM before flushing passive `useEffect` hooks.
		// Testing Library's `findBy*` wakes on the MutationObserver microtask
		// right after commit; if `useModalLayer` ran in `useEffect`, `<main>`
		// lacked `inert`/`aria-hidden="true"` on that tick and background
		// controls (e.g. a second "Dismiss" button) collided with the dialog.
		function Harness() {
			const [open, setOpen] = useState(false);
			return (
				<div>
					<main>
						<button type="button" onClick={() => void Promise.resolve().then(() => setOpen(true))}>
							Open sheet
						</button>
						<button type="button">Dismiss</button>
					</main>
					<Sheet open={open} onClose={() => setOpen(false)} title="Confirm dismiss">
						<button type="button" onClick={() => setOpen(false)}>
							Dismiss
						</button>
					</Sheet>
				</div>
			);
		}
		render(<Harness />);
		const main = document.querySelector("main") as HTMLElement;
		let observedInert: boolean | null = null;
		let observedAriaHidden: string | null = null;
		let dismissCountAtCommit = -1;
		const observer = new MutationObserver(() => {
			if (screen.queryByText("Confirm dismiss") && observedInert === null) {
				observedInert = main.hasAttribute("inert");
				observedAriaHidden = main.getAttribute("aria-hidden");
				dismissCountAtCommit = screen.getAllByRole("button", { name: "Dismiss" }).length;
			}
		});
		observer.observe(document.body, { childList: true, subtree: true });
		fireEvent.click(screen.getByRole("button", { name: "Open sheet" }));
		await screen.findByText("Confirm dismiss");
		observer.disconnect();

		expect(observedInert).toBe(true);
		expect(observedAriaHidden).toBe("true");
		expect(dismissCountAtCommit).toBe(1);
		// Clicking the uniquely resolved dialog Dismiss closes the sheet and
		// synchronously restores the background's inert/aria-hidden state.
		fireEvent.click(screen.getByRole("button", { name: "Dismiss" }));
		expect(screen.queryByRole("dialog")).toBeNull();
		expect(main.hasAttribute("inert")).toBe(false);
		expect(main.getAttribute("aria-hidden")).toBeNull();
	});
});

