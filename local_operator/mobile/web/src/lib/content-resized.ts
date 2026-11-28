/**
 * Fired (bubbling) on a row whose height changed AFTER it first painted, so the
 * scroller above it can decide whether to keep its reader at the tail. Only the
 * transcript listens; everywhere else it is a no-op.
 */
export const CONTENT_RESIZED_EVENT = "lo:content-resized";

/**
 * Fired (bubbling) by a streaming message after a commit that grew its PACED
 * text (`use-paced-text.ts`). Unlike `CONTENT_RESIZED_EVENT` it carries no
 * "scroll me" meaning for a reader in history and costs the transcript no
 * re-render: a pinned reader is kept at the tail, anyone else is left alone.
 */
export const PACED_GROWTH_EVENT = "lo:paced-growth";
