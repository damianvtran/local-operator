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
};

const FR_SENTINEL_ROLES = {
	"relay.roles.qa_tester": "FR-SENTINEL-TESTEUR-QA",
	"relay.roles.coder": "FR-SENTINEL-DEV",
};

function switchUiLocale(locale: string): void {
	act(() => {
		context.backendLocale = locale;
		context.uiLocale = locale === "fr" ? "fr" : "en";
		context.direction = "ltr";
		context.revision += 1;
		for (const listener of testListeners) listener();
	});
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
});

afterEach(() => {
	cleanup();
	switchUiLocale("en");
	testListeners.clear();
});

describe("built-in role labels on relay role surfaces", () => {
	it("renders English role labels from the catalogue in en while task labels stay literal", () => {
		render(<AgentRow sessionId="s1" agent={row()} showMetadata />);
		expect(screen.getByText("QA tester · hi")).toBeTruthy();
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
		expect(screen.getByText("QA tester")).toBeTruthy();
		expect(screen.getByText("QA tester · high")).toBeTruthy();

		switchUiLocale("fr");
		// Note: real `messageRuntime` selects `fr` for `relay.roles.*` via `uiLocale`,
		// and `registerBundle` notifies our isolated context channel.
		expect(screen.getByText(FR_SENTINEL_ROLES["relay.roles.qa_tester"])).toBeTruthy();
		expect(
			screen.getByText(`${FR_SENTINEL_ROLES["relay.roles.qa_tester"]} · high`),
		).toBeTruthy();
		// Task labels never translate and are never re-titled to the role label.
		expect(screen.getByText("investigate-flaky-login")).toBeTruthy();
		expect(screen.getByText("Task label stays literal")).toBeTruthy();

		switchUiLocale("en");
		expect(screen.getByText("QA tester")).toBeTruthy();
		expect(screen.getByText("QA tester · high")).toBeTruthy();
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
		expect(screen.getByText("changelog-writer · lo")).toBeTruthy();
	});
});
