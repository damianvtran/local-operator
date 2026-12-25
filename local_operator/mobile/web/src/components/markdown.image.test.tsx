// @vitest-environment happy-dom
//
// Inline Markdown images on phone web. Phone web has no local-file-by-path
// image route (images reach the phone via `read` tool media and Highlights
// thumbnails), so a local `![caption](/abs/path.png)` must render its caption
// without the leading `!` that link parsing used to leave behind and without a
// broken `<img>`. Remote http(s) images render as ordinary safe links.
import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { AskChipHostProvider } from "./ask-id";
import { Markdown } from "./markdown";

afterEach(cleanup);

describe("Markdown inline images", () => {
	it("renders a local image as its caption with no `!` and no <img>", () => {
		const { container } = render(<Markdown text={"Before ![Flow](/abs/a.png) after"} />);
		expect(container.textContent).toBe("Before Flow after");
		expect(container.textContent).not.toContain("!");
		expect(container.querySelector("img")).toBeNull();
		expect(container.querySelector("a")).toBeNull();
	});

	it("renders an image on its own line without a stray exclamation mark", () => {
		const { container } = render(<Markdown text={"![Flow](/abs/a.png)"} />);
		expect(container.textContent).toBe("Flow");
		expect(container.querySelector("img")).toBeNull();
	});

	it("renders empty alt cleanly without `!` or <img>", () => {
		const { container } = render(<Markdown text={"a![](/abs/a.png)b"} />);
		expect(container.textContent).toBe("ab");
		expect(container.textContent).not.toContain("!");
		expect(container.querySelector("img")).toBeNull();
	});

	it("renders a remote image as a link with href, text, and safe props", () => {
		const { container } = render(<Markdown text={"![Chart](https://example.com/c.png)"} />);
		const links = container.querySelectorAll("a");
		expect(links).toHaveLength(1);
		expect(links[0].getAttribute("href")).toBe("https://example.com/c.png");
		expect(links[0].getAttribute("target")).toBe("_blank");
		expect(links[0].getAttribute("rel")).toBe("noopener noreferrer");
		expect(links[0].textContent).toBe("Chart");
		expect(container.textContent).toBe("Chart");
		expect(container.querySelector("img")).toBeNull();
	});

	it("falls back to src when a remote image has empty alt", () => {
		const { container } = render(<Markdown text={"![](http://127.0.0.1:1111/v1/static/images/x.png)"} />);
		const link = container.querySelector("a");
		expect(link?.getAttribute("href")).toBe("http://127.0.0.1:1111/v1/static/images/x.png");
		expect(link?.textContent).toBe("http://127.0.0.1:1111/v1/static/images/x.png");
		expect(container.textContent).not.toContain("!");
	});

	it("keeps inline code literal and does not parse images inside it", () => {
		const { container } = render(<Markdown text={"Use `![x](/abs/a.png)` here"} />);
		expect(container.querySelector("code")?.textContent).toBe("![x](/abs/a.png)");
		expect(container.querySelector("img")).toBeNull();
	});

	it("keeps fenced code literal too", () => {
		const { container } = render(<Markdown text={"```\n![x](/abs/a.png)\n```"} />);
		expect(container.querySelector("pre")?.textContent).toContain("![x](/abs/a.png)");
	});

	it("still renders ordinary links with their exact href", () => {
		const { container } = render(<Markdown text={"[Flow](/abs/a.png) and [Site](https://example.com/x)"} />);
		const links = container.querySelectorAll("a");
		expect(links).toHaveLength(1);
		expect(links[0].getAttribute("href")).toBe("https://example.com/x");
		expect(links[0].textContent).toBe("Site");
		expect(container.textContent).toContain("Flow");
		expect(container.textContent).not.toContain("!");
	});

	it("leaves bold, italic, and strike markup unaffected around images", () => {
		const { container } = render(<Markdown text={"**bold** *it* ~~gone~~ ![Pic](/abs/p.png)"} />);
		expect(container.querySelector("strong")?.textContent).toBe("bold");
		expect(container.querySelector("em")?.textContent).toBe("it");
		expect(container.querySelector("s")?.textContent).toBe("gone");
		expect(container.textContent).toBe("bold it gone Pic");
	});

	it("renders an image inside bold text", () => {
		const { container } = render(<Markdown text={"**![Step](/abs/s.png)**"} />);
		expect(container.querySelector("strong")?.textContent).toBe("Step");
		expect(container.textContent).toBe("Step");
	});

	it("keeps askChips and sessionChips working alongside images", () => {
		const open = vi.fn();
		const hostValue = {
			facts: new Map([["a-745e", { status: "open" as const, question: "Which region?" }]]),
			open,
		};
		const { container } = render(
			<AskChipHostProvider value={hostValue}>
				<Markdown
					text={"Ask a-745e then ![Flow](/abs/a.png) and [s](session:abc123)"}
					askChips
					sessionChips
				/>
			</AskChipHostProvider>,
		);
		expect(screen.getByRole("button", { name: /Ask a-745e, open/ })).toBeTruthy();
		expect(container.textContent).toContain("Flow");
		expect(container.textContent).toContain("s");
		expect(container.textContent).not.toContain("!");
		expect(container.querySelector("img")).toBeNull();
		// Malformed session: href under sessionChips degrades to a span, not a link.
		expect(container.querySelector("a")).toBeNull();
	});
});
