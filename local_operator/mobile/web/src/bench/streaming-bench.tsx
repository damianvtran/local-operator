/**
 * Streaming render benchmark for the relay's live transcript.
 *
 * Drives the REAL path end to end: a stubbed `fetch` returns a genuine SSE byte
 * stream, so the store's SSE parser, its rAF-coalesced emit, `useProjection`,
 * `Transcript`, `Markdown` and the WAAPI reveal all run exactly as on a phone.
 * Only the daemon is replaced, by a deterministic recorded-style stream
 * (`synthetic-stream.ts`). It is built by `vite.bench.config.ts` and is NOT part
 * of the shipped bundle.
 *
 * Run: open `streaming.html?mode=perf|fade&speed=2&burn=0&seed=7&label=x`. The
 * page starts itself, writes the result JSON into `#result` and sets
 * `document.title` to `done` (or `error`). Read it with the harness browser
 * tool's `read`.
 *
 *   mode=perf  frame cadence, long tasks, LoAF scripting, React commits,
 *              first-text latency, reveal steadiness and display lag.
 *   mode=fade  additionally samples the computed opacity of every live reveal
 *              animation on every frame (the visible-fade proof). Kept out of
 *              `perf` because `getComputedStyle` per animation per frame is
 *              itself main-thread work that would colour the perf numbers.
 *   scroll=1   puts the transcript in a bounded 390x844 column (its real scroller,
 *              pinned at the tail) and samples, after every frame has painted, how
 *              far the newest text sits below the bottom edge. This is the check
 *              that a paced reveal keeps a pinned reader at the tail between
 *              snapshots (`scroll` in the result: px from the bottom p50/p95/max,
 *              samples over the 48 px pin threshold). Use rows=14 so the answer
 *              overflows the column.
 *   feed=chunk|old|new   WHICH TRANSPORT the page is fed through (default chunk):
 *              chunk  one full snapshot per model chunk (the historical bench: the
 *                     model's own cadence, no transport in between);
 *              old    the daemon's real cadence for snapshots: the runtime builds
 *                     one 50 ms after a change (`_push_later`) and the relay sends at
 *                     most one per 100 ms (`PROJECTION_FRAME_INTERVAL_S`), newest
 *                     wins, trailing frame always flushed. What an unpatched relay
 *                     delivers;
 *              new    `old` PLUS the relay's `stream_text` pieces of the streaming
 *                     row at <= one per 16 ms (`stream_text.py`), leading edge at
 *                     once, so a snapshot lags the pieces exactly as in production.
 *              Every feed counts the SSE bytes it writes (`bytes`): the tunnel cost.
 *   burn=N     busy-waits N ms inside every animation frame: a crude stand-in
 *              for a slower CPU, because the harness browser exposes no CDP
 *              `Emulation.setCPUThrottlingRate`. It adds a constant per frame;
 *              it does not scale the page's own work 4x. Report it as that.
 */
import { Profiler, useEffect } from "react";
import type { ProfilerOnRenderCallback } from "react";
import { createRoot } from "react-dom/client";
import { renderToStaticMarkup } from "react-dom/server";
import { Transcript } from "../components/transcript";
import { Markdown } from "../components/markdown";
import { projectionRevealEpoch, retainProjectionStream, useProjection } from "../store";
import { initTheme } from "../theme";
import type { TranscriptEntry } from "../types";
import { buildSyntheticStream } from "./synthetic-stream";
import "../styles/index.css";

const SID = "bench-session";
const params = new URLSearchParams(location.search);
const MODE = params.get("mode") === "fade" ? "fade" : "perf";
const SPEED = Number(params.get("speed") ?? 2);
/** Source length of the synthetic answer. speed=0.5 with chars=5000 is the
 *  realistic profile (~400 chars/s ~ 100 tokens/s, 100 ms-ish snapshot lumps);
 *  the default speed=2/14000 replays ~1500 chars/s, a deliberate stress profile
 *  roughly 4-5x faster than any model streams. */
const CHARS = Number(params.get("chars") ?? 14000);
const BURN = Number(params.get("burn") ?? 0);
const SEED = Number(params.get("seed") ?? 7);
const LABEL = params.get("label") ?? "";
/** Settled rows above the streaming one. 1 = the minimal page; 60 matches the
 *  mounted-cell count the native audit used to expose per-frame re-render of
 *  every settled row (hypothesis (c)). */
const ROWS = Math.max(1, Number(params.get("rows") ?? 1));
const REVEAL_ID = "lop-live-transcript";
const SCROLL = params.get("scroll") === "1";
const FEED = ((v) => (v === "old" || v === "new" ? v : "chunk"))(params.get("feed"));
/** freeze=<ms>: stop the replay at that point of the (speed-scaled) timeline and
 *  hold the picture mid-fade for a still: every live reveal animation is paused
 *  where it stands and every `setInterval` callback (the paced reveal's timer)
 *  goes inert, so what a screenshot shows is the frame a reader would see in
 *  motion. Not a measurement mode: no result JSON is produced. */
const FREEZE = Number(params.get("freeze") ?? 0);
let frozen = false;
const realSetInterval = window.setInterval.bind(window);
window.setInterval = ((handler: TimerHandler, ms?: number, ...args: unknown[]) =>
	realSetInterval((...a: unknown[]) => { if (!frozen && typeof handler === "function") handler(...a); }, ms, ...args)) as typeof setInterval;

const row = (id: string, text: string, final: boolean): TranscriptEntry => ({
	id, text, kind: "assistant", final, tool_call_id: "", tool_name: "", tool_state: "done",
	summary: "", intent: "", diff_added: 0, diff_removed: 0, elapsed_s: 0, error: "", details: {},
});

/* ---- the daemon stand-in: a real SSE byte stream behind fetch ----------- */
let sink: ReadableStreamDefaultController<Uint8Array> | null = null;
const encoder = new TextEncoder();
window.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
	const url = String(input instanceof Request ? input.url : input);
	if (!url.includes("/events")) return new Response("{}", { status: 404 });
	const body = new ReadableStream<Uint8Array>({ start: (c) => { sink = c; } });
	init?.signal?.addEventListener("abort", () => { try { sink?.close(); } catch { /* already closed */ } });
	return new Response(body, { headers: { "content-type": "text/event-stream" } });
}) as typeof fetch;

/** SSE bytes written to the stream: the tunnel's cost, per feed. */
const wire = { bytes: 0, snapshots: 0, pieces: 0 };
function emit(version: number, entries: TranscriptEntry[], streaming: boolean) {
	const data = JSON.stringify({ session_id: SID, pid: 42, version, streaming, transcript: entries });
	const chunk = encoder.encode(`event: projection\ndata: ${data}\n\n`);
	wire.bytes += chunk.length; wire.snapshots++;
	sink?.enqueue(chunk);
}
/** A `stream_text` piece, shaped exactly like the daemon's (`mobile/stream_text.py`). */
function emitPiece(offset: number, text: string) {
	const chunk = encoder.encode(`event: stream_text\ndata: ${JSON.stringify({ id: "answer", offset, text })}\n\n`);
	wire.bytes += chunk.length; wire.pieces++;
	sink?.enqueue(chunk);
}

/* ---- the page under test ------------------------------------------------ */
const commitMs: number[] = [];
const onRender: ProfilerOnRenderCallback = (_id, _phase, actual) => { commitMs.push(actual); };

function Probe() {
	const { projection, connected } = useProjection(SID);
	useEffect(() => retainProjectionStream(SID), []);
	return projection && (
		<Profiler id="transcript" onRender={onRender}>
			{/* Inline style, not Tailwind classes: `index.css` scans every tsx under src, so a
			    class named only here would add a rule to the SHIPPED stylesheet. */}
			<div style={SCROLL
				? { margin: "0 auto", width: 390, height: 844, display: "flex", flexDirection: "column", overflow: "hidden" }
				: { margin: "0 auto", maxWidth: 390, padding: "0 12px" }}>
				<Transcript pid={SID} entries={projection.transcript} streaming={projection.streaming}
					revealEpoch={projectionRevealEpoch(projection, connected)} />
			</div>
		</Profiler>
	);
}

/* ---- statistics --------------------------------------------------------- */
const sorted = (xs: number[]) => [...xs].sort((a, b) => a - b);
const pct = (xs: number[], p: number) => {
	if (!xs.length) return 0;
	const s = sorted(xs);
	return s[Math.min(s.length - 1, Math.floor((p / 100) * s.length))];
};
const sum = (xs: number[]) => xs.reduce((a, b) => a + b, 0);
const r1 = (n: number) => Math.round(n * 10) / 10;
const sleep = (ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms));
const nextFrame = () => new Promise<number>((resolve) => requestAnimationFrame(resolve));
const answer = () => document.querySelector<HTMLElement>('[data-completion-anchor="answer"]');

/** Rendered text length of a source prefix, via the same component, un-animated. */
function renderedLength(text: string): number {
	const html = renderToStaticMarkup(<Markdown text={text} />);
	return new DOMParser().parseFromString(html, "text/html").body.textContent?.length ?? 0;
}

interface Ramp { samples: { t: number; o: number }[]; done: boolean }

async function run() {
	initTheme();
	createRoot(document.getElementById("root")!).render(<Probe />);
	while (!sink) await sleep(5);

	const { text, chunks } = buildSyntheticStream(SEED, CHARS, SPEED);
	// Calibration happens BEFORE the clock starts: it is not part of the measurement.
	const rendered = chunks.map((chunk) => renderedLength(text.slice(0, chunk.length)));
	const finalRendered = renderedLength(text);
	const history = Array.from({ length: ROWS }, (_, i) => row(`history-${i}`,
		`Previous answer ${i}: **settled** prose with \`code\`, a [link](https://example.test/${i}) and enough words to wrap on a phone column.\n\n- first point\n- second point`, true));
	emit(1, history, true);
	await nextFrame(); await nextFrame(); await sleep(50);

	/* observers */
	const longTasks: number[] = [];
	const loaf = { frames: 0, duration: 0, blocking: 0, script: 0 };
	const observe = (type: string, handle: (entry: PerformanceEntry & Record<string, any>) => void) => {
		try {
			new PerformanceObserver((list) => list.getEntries().forEach((e) => handle(e as never))).observe({ type, buffered: false });
			return true;
		} catch { return false; }
	};
	const hasLongTask = observe("longtask", (e) => longTasks.push(e.duration));
	const hasLoaf = observe("long-animation-frame", (e) => {
		loaf.frames++; loaf.duration += e.duration; loaf.blocking += e.blockingDuration ?? 0;
		for (const s of e.scripts ?? []) loaf.script += s.duration;
	});

	/* per-frame sampling */
	const frameT: number[] = [];
	const frameShown: number[] = [];
	// The tail of the visible text, refreshed only when its length moves (a stalled
	// frame repeats it): lets `stalls` name WHAT the screen was waiting on.
	const frameTail: string[] = [];
	let lastShown = -1, lastTail = "";
	const ramps = new Map<Animation, Ramp>();
	let sampling = true;
	/* Distance below the bottom edge, read in a task queued from the frame so it
	   sees the PAINTED state (after React's commit, the layout effects and any
	   scroll write of that frame). */
	const scroller = SCROLL ? document.querySelector<HTMLElement>(".lo-scroll") : null;
	const drift: number[] = [];
	const channel = new MessageChannel();
	channel.port1.onmessage = () => { if (scroller) drift.push(scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight); };
	const sample = (now: number) => {
		if (!sampling) return;
		if (scroller) channel.port2.postMessage(0);
		if (BURN > 0) { const end = performance.now() + BURN; while (performance.now() < end) { /* busy */ } }
		frameT.push(now);
		const shownText = answer()?.textContent ?? "";
		frameShown.push(shownText.length);
		if (shownText.length !== lastShown) { lastShown = shownText.length; lastTail = shownText.slice(-48); }
		frameTail.push(lastTail);
		if (MODE === "fade") {
			for (const animation of document.getAnimations()) {
				if (animation.id !== REVEAL_ID) continue;
				const target = (animation.effect as KeyframeEffect | null)?.target as HTMLElement | null;
				if (!target) continue;
				let ramp = ramps.get(animation);
				if (!ramp) {
					ramp = { samples: [], done: false };
					ramps.set(animation, ramp);
					const mark = (ok: boolean) => { if (ramp) ramp.done = ok; };
					animation.finished.then(() => mark(true), () => mark(false));
				}
				ramp.samples.push({ t: now, o: Number(getComputedStyle(target).opacity) });
			}
		}
		requestAnimationFrame(sample);
	};

	const commitsBefore = commitMs.length;
	const t0 = performance.now();
	requestAnimationFrame(sample);

	/* replay. `events` is what the PAGE receives (a snapshot or a piece), each with
	   the model chunk its text ends on, so receipt-to-visible lag is measured on
	   the transport's own steps and generation-to-visible lag on the model's. */
	const emitAt: number[] = [];
	const events: { at: number; chunk: number }[] = [];
	let version = 2;
	const snapshotOf = (length: number) => emit(version++, [...history, row("answer", text.slice(0, length), false)], true);
	const SNAPSHOT_BUILD_MS = 50, SNAPSHOT_CAP_MS = 100, PIECE_MS = 16;
	await new Promise<void>((resolve) => {
		let i = 0;
		/* ---- feed=old|new transport state ---- */
		let generated = -1;           // newest model chunk index
		let building = false;         // the runtime's 50 ms coalescing window is open
		let built = -1;               // chunk the newest built snapshot ends on
		let lastSnapshot = -Infinity; // relay: when the last snapshot was sent
		let snapshotTimer = 0;
		let sentChunk = -1, sentLen = 0, lastPiece = -Infinity, pieceTimer = 0;
		const sendSnapshot = () => {
			snapshotTimer = 0;
			if (built < 0) return;
			snapshotOf(chunks[built].length);
			events.push({ at: performance.now(), chunk: built });
			lastSnapshot = performance.now();
		};
		const capSnapshot = () => {
			const wait = SNAPSHOT_CAP_MS - (performance.now() - lastSnapshot);
			if (snapshotTimer) return; // the newest build is read when it fires
			if (wait <= 0) sendSnapshot(); else snapshotTimer = window.setTimeout(sendSnapshot, wait);
		};
		const sendPiece = () => {
			pieceTimer = 0;
			if (generated <= sentChunk) return;
			const length = chunks[generated].length;
			emitPiece(sentLen, text.slice(sentLen, length));
			sentLen = length; sentChunk = generated;
			events.push({ at: performance.now(), chunk: generated });
			lastPiece = performance.now();
		};
		const onGenerated = (chunk: number) => {
			generated = chunk;
			if (FEED === "new" && !pieceTimer) {
				const wait = PIECE_MS - (performance.now() - lastPiece);
				if (wait <= 0) sendPiece(); else pieceTimer = window.setTimeout(sendPiece, wait);
			}
			if (!building) {
				building = true;
				window.setTimeout(() => { building = false; built = generated; capSnapshot(); }, SNAPSHOT_BUILD_MS);
			}
		};
		const pump = () => {
			const now = performance.now() - t0;
			while (i < chunks.length && chunks[i].atMs <= now) {
				if (FEED === "chunk") {
					snapshotOf(chunks[i].length);
					events.push({ at: performance.now(), chunk: i });
				} else onGenerated(i);
				emitAt[i++] = performance.now();
				if (FEED === "chunk" && FREEZE > 0 && chunks[i - 1].atMs >= FREEZE) {
					// 6 animation frames (~50-100 ms) after the burst that crossed the mark
					// the newest fades are mid-ramp. Counted in frames, not timeouts: a
					// throttled tab delays timers but the animation timeline moves with frames.
					let held = 0;
					const hold = () => {
						if (++held < 6) { requestAnimationFrame(hold); return; }
						frozen = true;
						const live = document.getAnimations();
						for (const animation of live) animation.pause();
						document.title = `frozen:${live.length}:${document.visibilityState}`;
					};
					requestAnimationFrame(hold);
					return;
				}
			}
			if (i < chunks.length) setTimeout(pump, Math.max(0, chunks[i].atMs - (performance.now() - t0)));
			else resolve();
		};
		pump();
	});
	// Let the transport drain its trailing snapshot/piece (the cap's flush) before
	// the final row: a real stream ends on the same trailing frame.
	if (FEED !== "chunk") await sleep(SNAPSHOT_BUILD_MS + SNAPSHOT_CAP_MS + 40);
	const lastEmit = performance.now();
	await sleep(20);
	const finalEmit = performance.now();
	emit(version++, [...history, row("answer", text, true)], false);

	/* wait for the display to settle on the full text (bounded) */
	let drained = 0;
	const deadline = performance.now() + 8000;
	while (performance.now() < deadline) {
		await nextFrame();
		if (frameShown.length && frameShown[frameShown.length - 1] >= finalRendered - 1) {
			await sleep(300); // let the last fades finish before sampling stops
			drained = frameT[frameT.length - 1];
			break;
		}
	}
	// `drained` above includes the 300 ms settle; the display-complete frame is earlier.
	const completeIdx = frameShown.findIndex((n) => n >= finalRendered - 1);
	const completeAt = completeIdx >= 0 ? frameT[completeIdx] : 0;
	sampling = false;
	void drained;

	/* ---- derive ---- */
	const deltas = frameT.slice(1).map((t, i) => t - frameT[i]);
	const firstEmit = emitAt[0];
	// first visible text: first frame whose shown length covers the first chunk.
	const firstIdx = frameShown.findIndex((n) => n >= Math.max(1, rendered[0] - 2));
	const firstVisible = firstIdx >= 0 ? frameT[firstIdx] : NaN;
	// first CHARACTER on screen, which is what the reader perceives as "it started".
	// (`firstChunkMs` above waits for the whole first lump, so a paced reveal that
	// shows the first word at once and the rest over the next ticks reads later.)
	const anyIdx = frameShown.findIndex((n) => n >= 1);
	const anyVisible = anyIdx >= 0 ? frameT[anyIdx] : NaN;

	// reveal steadiness: characters newly visible per frame while text is arriving
	const perFrame: number[] = [];
	for (let i = 1; i < frameShown.length; i++) {
		const d = frameShown[i] - frameShown[i - 1];
		if (d > 0) perFrame.push(d);
	}
	// RECEIPT -> VISIBLE: when did the text each event delivered become visible?
	// (running-max need, two pointers; `- 6` tolerates markup that renders to nothing)
	const lags: number[] = [];
	/** Events slower than 150 ms to appear, with the text they end on: the outliers a p95 hides. */
	const worst: { event: number; lagMs: number; chunk: number; tail: string }[] = [];
	const headLags: number[] = [];
	let f = 0;
	let need = 0;
	const frameAfter = (visible: number, from: number) => {
		let k = from;
		while (k < frameShown.length && frameShown[k] < visible) k++;
		return k;
	};
	for (let e = 0; e < events.length; e++) {
		need = Math.max(need, rendered[events[e].chunk] - 6);
		f = frameAfter(need, f);
		lags.push(Math.max(0, (f < frameT.length ? frameT[f] : frameT[frameT.length - 1]) - events[e].at));
		if (lags[e] > 150) worst.push({ event: e, lagMs: r1(lags[e]), chunk: events[e].chunk, tail: JSON.stringify(text.slice(Math.max(0, chunks[events[e].chunk].length - 40), chunks[events[e].chunk].length)) });
		// FADE-START LATENCY: the first frame in which anything of THIS event's delta
		// (its head) is on screen, i.e. shown exceeds what the previous event covered.
		const before = e > 0 ? rendered[events[e - 1].chunk] - 6 : 0;
		const h = frameAfter(before + 1, 0);
		if (rendered[events[e].chunk] > before + 6) headLags.push(Math.max(0, (h < frameT.length ? frameT[h] : frameT[frameT.length - 1]) - events[e].at));
	}
	// STALLS: runs of >= 15 frames (~125 ms at 120 Hz) where the screen is >= 7 chars
	// behind what the page had received. A p95 hides these; the PR reads them.
	const stalls: { fromMs: number; frames: number; shown: number; received: number; tail: string }[] = [];
	{
		let ev = 0, recv = 0, run = 0;
		for (let k = 0; k < frameT.length; k++) {
			while (ev < events.length && events[ev].at <= frameT[k]) recv = Math.max(recv, rendered[events[ev++].chunk]);
			if (recv - 6 > frameShown[k]) run++;
			else { if (run >= 15) stalls.push({ fromMs: r1(frameT[k - run] - t0), frames: run, shown: frameShown[k - run], received: recv, tail: frameTail[k - run] }); run = 0; }
		}
	}
	// GENERATION -> VISIBLE: from the model's own chunk to the screen, transport
	// included. This is the lag the reader perceives against the true emission.
	const genLags: number[] = [];
	let g = 0, genNeed = 0;
	for (let c = 0; c < chunks.length; c++) {
		genNeed = Math.max(genNeed, rendered[c] - 6);
		g = frameAfter(genNeed, g);
		genLags.push(Math.max(0, (g < frameT.length ? frameT[g] : frameT[frameT.length - 1]) - (t0 + chunks[c].atMs)));
	}

	// The suffix wrapper's [1, 1] "lifetime" animation holds a span alive while its
	// staggered words fade; it is not a fade, so it is not counted as one.
	const rampStats = [...ramps.values()].filter((r) => r.done && r.samples.length >= 1 && r.samples.some((s) => s.o < 0.97)).map((r) => {
		const os = r.samples.map((s) => s.o);
		return {
			frames: os.length,
			between: os.filter((o) => o > 0.03 && o < 0.97).length,
			start: os[0],
			monotonic: os.every((o, i) => i === 0 || o >= os[i - 1] - 0.005),
			spanMs: r.samples[r.samples.length - 1].t - r.samples[0].t,
		};
	});

	const streamMs = (completeAt || frameT[frameT.length - 1]) - t0;
	const slice = commitMs.slice(commitsBefore);
	const result = {
		label: LABEL, feed: FEED, mode: MODE, speed: SPEED, burn: BURN, seed: SEED, rows: ROWS,
		charsPerSec: Math.round(text.length / ((chunks[chunks.length - 1]?.atMs ?? 1) / 1000)),
		chars: text.length, events: chunks.length,
		frames: {
			n: deltas.length, p50: r1(pct(deltas, 50)), p95: r1(pct(deltas, 95)), max: r1(Math.max(0, ...deltas)),
			over20: deltas.filter((d) => d > 20).length, over33: deltas.filter((d) => d > 33).length,
			over50: deltas.filter((d) => d > 50).length,
		},
		longTasks: { supported: hasLongTask, count: longTasks.length, totalMs: r1(sum(longTasks)), maxMs: r1(Math.max(0, ...longTasks)) },
		loaf: { supported: hasLoaf, frames: loaf.frames, durationMs: r1(loaf.duration), blockingMs: r1(loaf.blocking), scriptMs: r1(loaf.script) },
		react: {
			commits: slice.length, perSec: r1(slice.length / (streamMs / 1000)), totalMs: r1(sum(slice)),
			p50: r1(pct(slice, 50)), p95: r1(pct(slice, 95)), max: r1(Math.max(0, ...slice)),
		},
		firstTextMs: r1(anyVisible - firstEmit),
		firstChunkMs: r1(firstVisible - firstEmit),
		// The first frames after the first snapshot: [ms since it, characters on screen].
		early: frameT.map((t, i) => [r1(t - firstEmit), frameShown[i]] as const).filter(([ms]) => ms >= -10).slice(0, 12),
		reveal: {
			steps: perFrame.length, charsPerStepP50: pct(perFrame, 50), charsPerStepP95: pct(perFrame, 95),
			charsPerStepMax: Math.max(0, ...perFrame), stepsOver40Chars: perFrame.filter((d) => d > 40).length,
		},
		lagMs: { p50: r1(pct(lags, 50)), p95: r1(pct(lags, 95)), max: r1(Math.max(0, ...lags)) },
		slowEvents: worst.slice(0, 8),
		stalls: stalls.slice(0, 8),
		genLagMs: { p50: r1(pct(genLags, 50)), p95: r1(pct(genLags, 95)), max: r1(Math.max(0, ...genLags)) },
		headMs: { p50: r1(pct(headLags, 50)), p95: r1(pct(headLags, 95)), max: r1(Math.max(0, ...headLags)) },
		wire: { ...wire, bytesPerSec: Math.round(wire.bytes / (streamMs / 1000)), events: events.length },
		scroll: scroller ? {
			samples: drift.length, p50: r1(pct(drift, 50)), p95: r1(pct(drift, 95)), max: r1(Math.max(0, ...drift)),
			over4px: drift.filter((d) => d > 4).length, over48px: drift.filter((d) => d > 48).length,
		} : undefined,
		completeAfterFinalMs: r1(completeAt ? completeAt - finalEmit : -1),
		completeAfterLastChunkMs: r1(completeAt ? completeAt - lastEmit : -1),
		fade: MODE === "fade" ? {
			animations: rampStats.length,
			cancelled: [...ramps.values()].filter((r) => !r.done).length,
			medianFrames: pct(rampStats.map((s) => s.frames), 50),
			medianFramesStrictlyBetween: pct(rampStats.map((s) => s.between), 50),
			p10FramesStrictlyBetween: pct(rampStats.map((s) => s.between), 10),
			minStartOpacity: Math.round(Math.min(...rampStats.map((s) => s.start), 1) * 100) / 100,
			monotonicPct: r1((rampStats.filter((s) => s.monotonic).length / Math.max(1, rampStats.length)) * 100),
			medianSpanMs: r1(pct(rampStats.map((s) => s.spanMs), 50)),
			ramps8PlusFrames: rampStats.filter((s) => s.between >= 8).length,
		} : undefined,
		// Nothing dropped: the settled DOM text length equals a fresh render of the full text.
		textIntact: Math.abs((answer()?.textContent?.length ?? 0) - finalRendered) <= 1,
	};
	document.getElementById("result")!.textContent = JSON.stringify(result);
	document.title = "done";
}

void run().catch((error) => {
	document.getElementById("result")!.textContent = `ERROR ${String(error?.stack ?? error)}`;
	document.title = "error";
});
