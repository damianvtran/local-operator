/**
 * Merge of streamed-text pieces into the phone's view of the streaming row.
 *
 * WHY THIS EXISTS. The relay sends the streaming assistant row's growth between
 * full snapshots (`local_operator/mobile/stream_text.py`, SSE `stream_text`
 * events) so the phone can show text at the model's own rate instead of in the
 * ~100 ms lumps the snapshot cap allows. A piece is an OPTIMISTIC EXTENSION of
 * the row text the latest snapshot gave; the snapshot stays the source of truth.
 * This module is the whole client half of that contract, pure so it can be
 * tested without a stream:
 *
 *  - IDEMPOTENT. A piece that overlaps text already held contributes only what
 *    extends it; the same piece twice, or a piece the snapshot already covers,
 *    changes nothing.
 *  - ORDER-TOLERANT. A piece that starts past the held text (a delta lost or not
 *    yet seen, a viewer that joined mid-row) waits as a `run`; the held text
 *    absorbs it the moment a snapshot (or a later piece) closes the gap. Until
 *    then the row stays at the snapshot's text: degraded to the old cadence,
 *    never wrong.
 *  - A SNAPSHOT SUPERSEDES. Snapshots lag the pieces (the runtime builds them
 *    off-loop after a 50 ms delay), so a snapshot shorter than what is held must
 *    not make the text go BACKWARDS: held text that extends the snapshot stays.
 *    A snapshot that is longer replaces held text; one that DISAGREES with it (a
 *    correction) wins outright; a FINAL row is always the snapshot's text, so the
 *    settled row is byte-identical to what the runtime ended on.
 *  - A RESET PIECE (the projected row was rewritten, not extended) replaces the
 *    held text.
 *
 * Offsets are UTF-16 code units: JavaScript's own `string.length`, converted by
 * the sender (the runtime counts code points), so no client-side conversion.
 */

export interface StreamTextPiece {
	id: string;
	offset: number;
	text: string;
	reset?: boolean;
}

interface RowState {
	/** What the row shows: the latest snapshot's text, extended by contiguous pieces. */
	best: string;
	/** Text received beyond a gap, waiting for the snapshot that closes it. */
	run: { offset: number; text: string } | null;
}

/** Rows tracked at once: a turn streams one row at a time; this is slack for a quick succession. */
const MAX_ROWS = 8;

export function readStreamTextPiece(data: string): StreamTextPiece | null {
	try {
		const piece: unknown = JSON.parse(data);
		if (!piece || typeof piece !== "object") return null;
		const { id, offset, text, reset } = piece as Record<string, unknown>;
		if (typeof id !== "string" || typeof text !== "string" || typeof offset !== "number" || !(offset >= 0)) return null;
		return { id, offset, text, ...(reset === true ? { reset: true } : {}) };
	} catch {
		return null;
	}
}

export class StreamTextMerge {
	private rows = new Map<string, RowState>();

	/** A new stream leg: pieces and snapshots of the previous one say nothing about this one. */
	clear(): void {
		this.rows.clear();
	}

	/** Whether pieces have been seen for this row (a snapshot only reconciles those). */
	known(id: string): boolean {
		return this.rows.has(id);
	}

	/**
	 * Apply one piece. `shown` is the text the store currently shows for the row
	 * (undefined while the row is not in a snapshot yet). Returns the row's new
	 * text, or undefined when the piece changed nothing.
	 */
	piece(piece: StreamTextPiece, shown: string | undefined): string | undefined {
		let state = this.rows.get(piece.id);
		if (!state) {
			state = { best: shown ?? "", run: null };
			this.rows.set(piece.id, state);
			while (this.rows.size > MAX_ROWS) this.rows.delete(this.rows.keys().next().value as string);
		}
		const before = state.best;
		if (piece.reset) {
			state.best = piece.text;
			state.run = null;
		} else {
			// The store may hold MORE than this module did (a snapshot landed): never go back.
			if (shown !== undefined && shown.length > state.best.length && shown.startsWith(state.best)) state.best = shown;
			this.extend(state, piece);
		}
		return state.best === before ? undefined : state.best;
	}

	/**
	 * Reconcile one snapshot row. Returns the text the row should show when it
	 * differs from the snapshot's (held text that extends it), else undefined.
	 */
	snapshot(id: string, text: string, final: boolean): string | undefined {
		const state = this.rows.get(id);
		if (!state) return undefined;
		if (final) {
			this.rows.delete(id);
			return undefined;
		}
		if (state.best.length > text.length && state.best.startsWith(text)) {
			// The snapshot lags what the pieces already delivered: keep the lead.
		} else if (text.startsWith(state.best)) {
			state.best = text;
		} else {
			// The snapshot disagrees with what was held: a correction; it wins.
			state.best = text;
			state.run = null;
		}
		this.absorb(state);
		return state.best === text ? undefined : state.best;
	}

	private extend(state: RowState, piece: StreamTextPiece): void {
		const held = state.best.length;
		const end = piece.offset + piece.text.length;
		if (piece.offset <= held) {
			if (end > held) state.best += piece.text.slice(held - piece.offset);
			this.absorb(state);
			return;
		}
		// A gap. Extend the waiting run when this piece continues or overlaps it;
		// otherwise the newest piece replaces it (the snapshot fills what is between).
		const run = state.run;
		if (run && piece.offset >= run.offset && piece.offset <= run.offset + run.text.length) {
			if (end > run.offset + run.text.length) run.text = run.text.slice(0, piece.offset - run.offset) + piece.text;
		} else {
			state.run = { offset: piece.offset, text: piece.text };
		}
	}

	private absorb(state: RowState): void {
		const run = state.run;
		if (!run) return;
		const held = state.best.length;
		if (run.offset > held) return;
		const end = run.offset + run.text.length;
		if (end > held) state.best += run.text.slice(held - run.offset);
		state.run = null;
	}
}
