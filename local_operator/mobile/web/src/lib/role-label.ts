import type { Translator } from "../i18n/keys.gen";

/**
 * Built-in delegation role display labels for the relay SPA's own paint.
 *
 * Canonical role IDs stay English on the wire (`SubagentRow.agent`,
 * `SubagentDetail.agent`), in `task(agent=...)` and in slash tokens; only this
 * ephemeral browser render translates. Keys are exact `WithoutParams` literals
 * from a static map (never template-concatenated), looked up as own properties
 * only, and custom/unknown IDs pass through byte-identical without calling `t`.
 */
const BUILTIN_ROLES = {
	"task": { key: "relay.roles.task", english: "Task" },
	"aida": { key: "relay.roles.aida", english: "Aida" },
	"architect": { key: "relay.roles.architect", english: "Architect" },
	"coder": { key: "relay.roles.coder", english: "Coder" },
	"copy-reviewer": { key: "relay.roles.copy_reviewer", english: "Copy Reviewer" },
	"designer": { key: "relay.roles.designer", english: "Designer" },
	"librarian": { key: "relay.roles.librarian", english: "Librarian" },
	"manager": { key: "relay.roles.manager", english: "Manager" },
	"qa-tester": { key: "relay.roles.qa_tester", english: "QA tester" },
	"reviewer": { key: "relay.roles.reviewer", english: "Reviewer" },
	"scout": { key: "relay.roles.scout", english: "Scout" },
	"tui-designer": { key: "relay.roles.tui_designer", english: "TUI Designer" },
	"ux-reviewer": { key: "relay.roles.ux_reviewer", english: "UX Reviewer" },
} as const;

type BuiltinRoleId = keyof typeof BUILTIN_ROLES;

function isBuiltinRoleId(agentId: string): agentId is BuiltinRoleId {
	return Object.hasOwn(BUILTIN_ROLES, agentId);
}

export function roleLabel(t: Translator, agentId: string): string {
	if (!isBuiltinRoleId(agentId)) return agentId;
	const entry = BUILTIN_ROLES[agentId];
	const resolved = t(entry.key);
	// `t` degrades an unregistered key to the key code itself. `relay.roles` is an
	// owned namespace present in `BUNDLED_OWNED` for every shipped locale; keep
	// this guard so a key regression paints English rather than a code.
	return resolved === entry.key ? entry.english : resolved;
}
