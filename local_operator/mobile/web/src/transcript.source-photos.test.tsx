// @vitest-environment happy-dom
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, expect, it } from "vitest";
import { Transcript } from "./components/transcript";
import type { TranscriptEntry } from "./types";

afterEach(cleanup);

it("settles source photos under the answer using only its local, image-indexed viewer", () => {
	const answer: TranscriptEntry = {
		id: "answer", kind: "assistant", text: "[Blue](https://shop.example/blue) and [Tan](https://shop.example/tan)",
		tool_call_id: "", tool_name: "", tool_state: "done", summary: "", intent: "",
		diff_added: 0, diff_removed: 0, elapsed_s: 0, error: "", details: {}, final: true,
		images: ["Blue", "Tan"].map((name, index) => ({ index, mime_type: "image/jpeg", name })),
	};
	const view = render(<Transcript pid="session" entries={[{ ...answer, final: false }]} streaming />);
	expect(screen.queryAllByRole("img")).toHaveLength(0);
	view.rerender(<Transcript pid="session" entries={[answer]} />);
	expect(screen.getAllByRole("link")).toHaveLength(2);
	const pictures = Array.from(view.container.querySelectorAll("img"));
	const urls = [0, 1].map(index => `/api/sessions/session/image?entry=answer&i=${index}`);
	expect(pictures.map(img => img.getAttribute("src"))).toEqual(urls);
	expect(pictures.map(img => img.alt)).toEqual(["Blue", "Tan"]);
	for (const image of pictures) fireEvent.load(image);
	expect(view.container.querySelectorAll("figcaption")).toHaveLength(2);
	expect(screen.getByRole("button", { name: /Blue/ })).toBeTruthy();
	fireEvent.click(screen.getByRole("button", { name: /Tan/ }));
	const viewer = screen.getByRole("dialog").querySelector("img");
	expect(viewer?.getAttribute("src")).toBe(urls[1]);
	expect(viewer?.alt).toBe("Tan");
});
