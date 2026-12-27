// @vitest-environment happy-dom
import { act, cleanup, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { SubagentRow } from "../types";

/**
 * Test-local override bundles for `relay.roles` (owned and bundled in production;
 * overridden here with sentinel copy to isolate the component subscription check),
 * resolved by a REAL `createMessageRuntime` (ICU + `uiLocale` bundle selection) over an
 * isolated store ingress. This proves the components' `useLocaleSnapshot()`
 * subscription: flipping `context.uiLocale` and notifying listeners — without
 * calling `rerender` — must repaint mounted role labels from French sentinel
 * copy to English, while task `label` strings stay literal.
 */
const context = vi.hoisted(() => ({
	backendLocale: "en" as string | null,
	uiLocale: "en",
	direction: "ltr" as "ltr" | "rtl",
	revision: 0,
}));

const testListeners = vi.hoisted(() => new Set<() => void>());

vi.mock("../store", async (importOriginal) => {
	const { useSyncExternalStore } = await import("react");
	const { BUNDLED_OWNED } = await import("../i18n/bundled.gen");
	const { createMessageRuntime } = await import("../i18n/runtime");
	const actual = await importOriginal<typeof import("../store")>();
	const runtime = createMessageRuntime(
		() => context,
		() => {
			context.revision += 1;
			for (const listener of testListeners) listener();
		},
		Object.keys(BUNDLED_OWNED),
	);
	return {
		...actual,
		messageRuntime: runtime,
		useLanguage: () => context.backendLocale,
		useLocaleSnapshot: () =>
			useSyncExternalStore(
				(listener: () => void) => {
					testListeners.add(listener);
					return () => {
						testListeners.delete(listener);
					};
				},
				() => context.revision,
			),
	};
});

import { messageRuntime } from "../store";
import { AgentHeader } from "../screens/agent-view";
import { AgentRow } from "./subagents-panel";

const EN_ROLES = {
	"relay.roles.qa_tester": "QA tester",
	"relay.roles.coder": "Coder",
	"relay.roles.tui_designer": "TUI Designer",
	"relay.roles.ux_reviewer": "UX Reviewer",
};

const AR_ROLES = {
	"relay.roles.qa_tester": "مُختبِر QA",
	"relay.roles.tui_designer": "مصمم TUI",
	"relay.roles.ux_reviewer": "مراجع UX",
	"relay.roles.designer": "المصمم",
};

const UR_ROLES = {
	"relay.roles.qa_tester": "ٹیسٹر QA",
	"relay.roles.tui_designer": "ڈیزائنر TUI",
	"relay.roles.ux_reviewer": "ریویور UX",
};

const ZH_ROLES = {
	"relay.roles.qa_tester": "QA测试员",
	"relay.roles.tui_designer": "TUI设计师",
	"relay.roles.ux_reviewer": "UX审查员",
};

const FR_SENTINEL_ROLES = {
	"relay.roles.qa_tester": "FR-SENTINEL-TESTEUR-QA",
	"relay.roles.coder": "FR-SENTINEL-DEV",
};

function switchUiLocale(locale: string): void {
	act(() => {
		context.backendLocale = locale;
		context.uiLocale = locale;
		context.direction = locale === "ar" || locale === "ur" ? "rtl" : "ltr";
		context.revision += 1;
		for (const listener of testListeners) listener();
	});
}

/** Match the full textContent of the outer metadata <span> or subtitle <p>
 * (whose role label lives inside a child <bdi>, so direct-text matching no
 * longer sees "<label> · <effort>" on one node). */
function byFullText(text: string): HTMLElement {
	return screen.getByText((_, el) =>
		!!el && (el.tagName === "SPAN" || el.tagName === "P") && el.textContent === text,
	);
}

function row(over: Partial<SubagentRow> = {}): SubagentRow {
	return {
		job_id: "job-qa-1",
		label: "investigate-flaky-login",
		agent: "qa-tester",
		status: "running",
		progress: "",
		elapsed_s: 12,
		model_label: "fixture/model",
		result_text: "",
		error_text: "",
		parent_job_id: null,
		session_id: "s1",
		prompt: "",
		launch_message_id: "",
		effort: "hi",
		ancestors: [],
		ancestor_ids: [],
		child_ids: [],
		peer_ids: [],
		transcript: [],
		todos: [],
		activity: "",
		...over,
	};
}

beforeEach(() => {
	context.backendLocale = "en";
	context.uiLocale = "en";
	context.direction = "ltr";
	context.revision = 0;
	messageRuntime.registerBundle("relay.roles", "en", { ...EN_ROLES });
	messageRuntime.registerBundle("relay.roles", "fr", { ...FR_SENTINEL_ROLES });
	messageRuntime.registerBundle("relay.roles", "ar", { ...AR_ROLES });
	messageRuntime.registerBundle("relay.roles", "ur", { ...UR_ROLES });
	messageRuntime.registerBundle("relay.roles", "zh-CN", { ...ZH_ROLES });
});

afterEach(() => {
	cleanup();
	switchUiLocale("en");
	testListeners.clear();
});

describe("built-in role labels on relay role surfaces", () => {
	it("renders English role labels from the catalogue in en while task labels stay literal", () => {
		render(<AgentRow sessionId="s1" agent={row()} showMetadata />);
		expect(byFullText("QA tester · hi")).toBeTruthy();
		expect(screen.getByText("investigate-flaky-login")).toBeTruthy();
		expect(screen.queryByText("qa-tester · hi")).toBeNull();
	});

	it("repaints AgentRow and AgentHeader on a live locale flip without rerender, keeping label literal", () => {
		const agent = row({ effort: "" });
		render(
			<>
				<AgentRow sessionId="s1" agent={agent} showMetadata />
				<AgentHeader
					detail={null}
					identity={{ label: "Task label stays literal", agent: "qa-tester", effort: "hi", status: "running" }}
					parentPath="/s/s1"
				/>
			</>,
		);
		expect(byFullText("QA tester")).toBeTruthy();
		expect(byFullText("QA tester · high")).toBeTruthy();

		switchUiLocale("fr");
		// Note: real `messageRuntime` selects `fr` for `relay.roles.*` via `uiLocale`,
		// and `registerBundle` notifies our isolated context channel.
		expect(byFullText(FR_SENTINEL_ROLES["relay.roles.qa_tester"])).toBeTruthy();
		expect(
			byFullText(`${FR_SENTINEL_ROLES["relay.roles.qa_tester"]} · high`),
		).toBeTruthy();
		// Task labels never translate and are never re-titled to the role label.
		expect(screen.getByText("investigate-flaky-login")).toBeTruthy();
		expect(screen.getByText("Task label stays literal")).toBeTruthy();

		switchUiLocale("en");
		expect(byFullText("QA tester")).toBeTruthy();
		expect(byFullText("QA tester · high")).toBeTruthy();
	});

	it("keeps custom profile names literal and un-isolated direction sensible on custom IDs", () => {
		render(
			<AgentRow
				sessionId="s1"
				agent={row({ agent: "changelog-writer", effort: "lo" })}
				showMetadata
			/>,
		);
		switchUiLocale("fr");
		expect(byFullText("changelog-writer · lo")).toBeTruthy();
	});

	it("wraps RTL role labels in <bdi> with outer dir=rtl so trailing QA/TUI/UX stays after the label (D1)", () => {
		const cases = [
			{
				locale: "ar",
				labels: { "qa-tester": AR_ROLES["relay.roles.qa_tester"], "tui-designer": AR_ROLES["relay.roles.tui_designer"], "ux-reviewer": AR_ROLES["relay.roles.ux_reviewer"] },
			},
			{
				locale: "ur",
				labels: { "qa-tester": UR_ROLES["relay.roles.qa_tester"], "tui-designer": UR_ROLES["relay.roles.tui_designer"], "ux-reviewer": UR_ROLES["relay.roles.ux_reviewer"] },
			},
		];
		for (const { locale, labels } of cases) {
			switchUiLocale(locale);
			for (const role of ["qa-tester", "tui-designer", "ux-reviewer"] as const) {
				const label = labels[role];
				const rowView = render(<AgentRow sessionId="s1" agent={row({ agent: role, effort: "hi" })} showMetadata />);
				const rowOuter = byFullText(`${label} · hi`);
				expect(rowOuter.tagName).toBe("SPAN");
				expect(rowOuter.getAttribute("dir")).toBe("rtl");
				const rowBdi = rowOuter.querySelector("bdi");
				expect(rowBdi?.textContent).toBe(label);
				expect(rowBdi?.nextSibling?.textContent).toBe(" · hi");
				rowView.unmount();

				const headView = render(
					<AgentHeader
						detail={null}
						identity={{ label: "Literal label", agent: role, effort: "hi", status: "running" }}
						parentPath="/s/s1"
					/>,
				);
				const headOuter = byFullText(`${label} · high`);
				expect(headOuter.tagName).toBe("P");
				expect(headOuter.getAttribute("dir")).toBe("rtl");
				const headBdi = headOuter.querySelector("bdi");
				expect(headBdi?.textContent).toBe(label);
				expect(headBdi?.nextSibling?.textContent).toBe(" · high");
				headView.unmount();
			}
		}

		// Pure-Arabic label (no Latin acronym inside it) and custom role ID under `ar`.
		switchUiLocale("ar");
		const pureArabic = render(<AgentRow sessionId="s1" agent={row({ agent: "designer", effort: "hi" })} showMetadata />);
		expect(byFullText(`${AR_ROLES["relay.roles.designer"]} · hi`).getAttribute("dir")).toBe("rtl");
		pureArabic.unmount();

		const custom = render(<AgentRow sessionId="s1" agent={row({ agent: "changelog-writer", effort: "lo" })} showMetadata />);
		const customOuter = byFullText("changelog-writer · lo");
		expect(customOuter.getAttribute("dir")).toBe("ltr");
		expect(customOuter.querySelector("bdi")?.textContent).toBe("changelog-writer");
		custom.unmount();
	});

	it("keeps LTR locale labels (en/fr/zh-CN) dir=ltr with unchanged text and <bdi> label (D1)", () => {
		act(() => {
			messageRuntime.registerBundle("relay.roles", "fr", {
				"relay.roles.qa_tester": "Testeur QA",
				"relay.roles.tui_designer": "Concepteur TUI",
				"relay.roles.ux_reviewer": "Relecteur UX",
			});
		});
		const cases = [
			{ locale: "en", labels: { "qa-tester": EN_ROLES["relay.roles.qa_tester"], "tui-designer": EN_ROLES["relay.roles.tui_designer"], "ux-reviewer": EN_ROLES["relay.roles.ux_reviewer"] } },
			{ locale: "fr", labels: { "qa-tester": "Testeur QA", "tui-designer": "Concepteur TUI", "ux-reviewer": "Relecteur UX" } },
			{ locale: "zh-CN", labels: { "qa-tester": ZH_ROLES["relay.roles.qa_tester"], "tui-designer": ZH_ROLES["relay.roles.tui_designer"], "ux-reviewer": ZH_ROLES["relay.roles.ux_reviewer"] } },
		];
		for (const { locale, labels } of cases) {
			switchUiLocale(locale);
			for (const role of ["qa-tester", "tui-designer", "ux-reviewer"] as const) {
				const label = labels[role];
				const rowView = render(<AgentRow sessionId="s1" agent={row({ agent: role, effort: "hi" })} showMetadata />);
				const rowOuter = byFullText(`${label} · hi`);
				expect(rowOuter.getAttribute("dir")).toBe("ltr");
				expect(rowOuter.querySelector("bdi")?.textContent).toBe(label);
				rowView.unmount();

				const headView = render(
					<AgentHeader
						detail={null}
						identity={{ label: "Literal label", agent: role, effort: "hi", status: "running" }}
						parentPath="/s/s1"
					/>,
				);
				const headOuter = byFullText(`${label} · high`);
				expect(headOuter.getAttribute("dir")).toBe("ltr");
				expect(headOuter.querySelector("bdi")?.textContent).toBe(label);
				headView.unmount();
			}
		}
	});
});
