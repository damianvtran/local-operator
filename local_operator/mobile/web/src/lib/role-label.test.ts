import { describe, expect, it } from "vitest";
import type { MessageParams, Translator, WithParams, WithoutParams } from "../i18n/keys.gen";
import { roleLabel } from "./role-label";

function recordingTranslator(
	rendered: Record<string, string>,
	calls: string[],
): Translator {
	function fake<K extends WithParams>(key: K, params: MessageParams[K]): string;
	function fake(key: WithoutParams): string;
	function fake(key: string, _params?: unknown): string {
		calls.push(key);
		return rendered[key] ?? key;
	}
	return fake;
}

const EXPECTED_KEYS = [
	["task", "relay.roles.task", "Task"],
	["aida", "relay.roles.aida", "Aida"],
	["architect", "relay.roles.architect", "Architect"],
	["coder", "relay.roles.coder", "Coder"],
	["copy-reviewer", "relay.roles.copy_reviewer", "Copy Reviewer"],
	["designer", "relay.roles.designer", "Designer"],
	["librarian", "relay.roles.librarian", "Librarian"],
	["manager", "relay.roles.manager", "Manager"],
	["qa-tester", "relay.roles.qa_tester", "QA tester"],
	["reviewer", "relay.roles.reviewer", "Reviewer"],
	["scout", "relay.roles.scout", "Scout"],
	["tui-designer", "relay.roles.tui_designer", "TUI Designer"],
	["ux-reviewer", "relay.roles.ux_reviewer", "UX Reviewer"],
] as const;

describe("roleLabel", () => {
	it("maps all 13 built-in canonical IDs to exact snake_case relay.roles keys", () => {
		for (const [id, key] of EXPECTED_KEYS) {
			const calls: string[] = [];
			const t = recordingTranslator({ [key]: `sentinel:${id}` }, calls);
			expect(roleLabel(t, id)).toBe(`sentinel:${id}`);
			expect(calls).toEqual([key]);
		}
	});

	it("falls back to the canonical English label when t returns the bare key (defensive fallback when a key is absent)", () => {
		const calls: string[] = [];
		// Real messageRuntime.t returns the key itself when no bundle carries it.
		const t = recordingTranslator({}, calls);
		for (const [id, , english] of EXPECTED_KEYS) {
			expect(roleLabel(t, id)).toBe(english);
		}
		expect(calls).toEqual(EXPECTED_KEYS.map(([, key]) => key));
	});


	it("resolves bundled English and real translated relay.roles catalogues for all 13 roles", async () => {
		const { readFileSync } = await import("node:fs");
		const { BUNDLED_OWNED } = await import("../i18n/bundled.gen");
		const bundledEn = BUNDLED_OWNED["relay.roles"]?.en ?? {};
		const bundledT = recordingTranslator(bundledEn, []);
		for (const [id, key, english] of EXPECTED_KEYS) {
			expect(bundledEn[key]).toBe(english);
			expect(roleLabel(bundledT, id)).toBe(english);
		}
		for (const loc of ["fr", "zh-CN", "ar"]) {
			const raw = readFileSync(
				new URL(`../../../../i18n/catalogues/${loc}/relay.roles.json`, import.meta.url),
				"utf8",
			);
			const map = JSON.parse(raw) as Record<string, string>;
			const locT = recordingTranslator(map, []);
			for (const [id, key] of EXPECTED_KEYS) {
				const val = roleLabel(locT, id);
				expect(val).toBe(map[key]);
				expect(val).not.toBe(key);
			}
		}
	});

	it("passes custom, team, empty, case-variant and prototype-key IDs through without calling t", () => {
		const calls: string[] = [];
		const t = recordingTranslator({}, calls);
		const passThrough = [
			"changelog-writer",
			"team:research",
			"",
			"Coder",
			"QA-Tester",
			"qa_tester",
			"copy-reviewer-2",
			"constructor",
			"toString",
			"__proto__",
			"hasOwnProperty",
			" review ",
		];
		for (const id of passThrough) {
			expect(roleLabel(t, id)).toBe(id);
		}
		expect(calls).toEqual([]);
	});
});
