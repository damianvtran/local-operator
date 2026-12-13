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
		images: [0, 1].map(index => ({ index, mime_type: "image/jpeg" })),
	};
	const view = render(<Transcript pid="session" entries={[{ ...answer, final: false }]} streaming />);
	expect(screen.queryAllByRole("img")).toHaveLength(0);
	view.rerender(<Transcript pid="session" entries={[answer]} />);
	expect(screen.getAllByRole("link")).toHaveLength(2);
	const pictures = Array.from(view.container.querySelectorAll("img"));
	const urls = [0, 1].map(index => `/api/sessions/session/image?entry=answer&i=${index}`);
	expect(pictures.map(img => img.getAttribute("src"))).toEqual(urls);
	fireEvent.load(pictures[1]);
	fireEvent.click(pictures[1]);
	expect(screen.getByRole("dialog").querySelector("img")?.getAttribute("src")).toBe(urls[1]);
});
