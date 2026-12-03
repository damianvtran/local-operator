"""Render the benchmark receipts as self-contained, reproducible SVG cards."""

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from statistics import mean, median
from typing import Any
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parent
BUNDLE = ROOT / "results/bedrock-sonnet-5-5-v0.117.5"
FIGURES = ROOT / "figures"
ARMS = ("lop", "cc")
NAMES = ("local-operator", "Claude Code")
INK, SLATE, MUTED, GRID = "#0f172a", "#475569", "#64748b", "#e2e8f0"
TEAL, PALE, BLUE, AMBER = "#0f766e", "#f0fdfa", "#3b82f6", "#d97706"
BUCKETS = {
    "cache_write_5m": ("5m cache writes", AMBER),
    "output": ("Output", TEAL),
    "cache_read": ("Cache reads", BLUE),
    "fresh_input": ("Fresh input", "#94a3b8"),
    "cache_write_1h": ("1h cache writes", "#7c3aed"),
}
STRATA = {
    "active-oss": ("Active OSS", TEAL),
    "legacy-archived": ("Legacy / archived", "#2563eb"),
    "commercial-or-sparse": ("Commercial / sparse", AMBER),
}
Row = dict[str, Any]


class Card:
    def __init__(self, height: int, title: str, subtitle: str):
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="960" height="{height}" '
            f'viewBox="0 0 960 {height}" role="img" aria-labelledby="title desc" '
            'font-family="Arial, Helvetica, sans-serif">',
            f'<title id="title">{escape(title)}</title><desc id="desc">{escape(subtitle)}</desc>',
            f'<rect x="0.5" y="0.5" width="959" height="{height-1}" fill="#ffffff" '
            'stroke="#d0d7de" stroke-width="1" rx="12"/>',
        ]
        self.text(32, 38, title, 25, INK, bold=True)
        self.text(32, 68, subtitle, 14)
        self.line(32, 90, 928, 90)

    def text(self, x, y, s, size=12, color=SLATE, anchor="start", bold=False):
        weight = "bold" if bold else "normal"
        self.parts.append(
            f'<text x="{x:.2f}" y="{y:.2f}" dy="0.35em" text-anchor="{anchor}" '
            f'font-size="{size}" font-weight="{weight}" fill="{color}">{escape(s)}</text>'
        )

    def heading(self, x, y, s):
        self.text(x, y, s, 16, INK, bold=True)

    def rect(self, x, y, w, h, fill, radius=0):
        self.parts.append(
            f'<rect x="{x:.3f}" y="{y:.3f}" width="{w:.3f}" height="{h:.3f}" '
            f'rx="{radius}" fill="{fill}"/>'
        )

    def line(self, x, y, x2, y2, color=GRID, dash=False, width=1):
        pattern = ' stroke-dasharray="4 4"' if dash else ""
        self.parts.append(
            f'<line x1="{x:.2f}" y1="{y:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
            f'stroke="{color}" stroke-width="{width}"{pattern}/>'
        )

    def marker(self, key, x, y):
        style = f'fill="{STRATA[key][1]}" stroke="#ffffff" stroke-width="1"'
        if key == "active-oss":
            shape = f'circle cx="{x:.2f}" cy="{y:.2f}" r="4.2"'
        elif key == "legacy-archived":
            shape = f'rect x="{x-4:.2f}" y="{y-4:.2f}" width="8" height="8"'
        else:
            shape = f'path d="M{x:.2f} {y-5:.2f} l5 9 h-10 Z"'
        self.parts.append(f"<{shape} {style}/>")

    def finish(self):
        return ("\n".join([*self.parts, "</svg>", ""])).encode("utf-8")


def ceiling(value: float, quantum: float, headroom: float = 1) -> float:
    return math.ceil(value * headroom / quantum) * quantum or quantum


def change(ratio):
    return f"{ratio-1:+.1%}".replace("-", "−")


def quality(p, grounded=False):
    keys = ("eligible_accuracy", "grounded_factual_fill")
    values = [p[a]["quality"][k] for a in ARMS for k in keys]
    if len(set(values)) == 1:
        fill = "grounded fill" if grounded else "fill"
        return f"{values[0]:.0%} accuracy & {fill}"
    return "Accuracy / fill (LOP vs CC): " + " vs ".join(
        " / ".join(f"{p[a]['quality'][k]:.1%}" for k in keys) for a in ARMS
    )


def overview(s: Row):
    p, m = s["primary"], s["meta"]
    n = p["pairs"]
    c = Card(
        440,
        "Model-token cost: local-operator vs Claude Code",
        f"{p['both_warm']} warm paired catalog extractions · {m['provider']} {m['model']} "
        f"({m['effort']}) · {quality(p)} both arms",
    )
    c.heading(32, 116, "Total cost by billing component")
    c.heading(470, 116, "Cost ratio vs 0.50× target (95% upper bounds)")
    limit = ceiling(max(p[a]["usd"] for a in ARMS), 0.2)
    base, height = 334, 168
    for i in range(4):
        y = base - height * i / 3
        c.line(81, y, 420, y)
        c.text(68, y, f"${limit*i/3:.2f}", anchor="end")
    buckets = [k for k in BUCKETS if any(p[a]["costs"][k] > 0 for a in ARMS)]
    for a, name, x in zip(ARMS, NAMES, (171, 342)):
        y = base
        for k in buckets:
            cost = p[a]["costs"][k]
            h = height * cost / limit
            c.rect(x - 41, y - h, 82, h, BUCKETS[k][1])
            if h >= 1 and y != base:
                c.line(x - 41, y, x + 41, y, "#ffffff")
            if h >= 26:
                c.text(x, y - h / 2, f"${cost:.3f}", 19, "#ffffff", "middle", True)
            y -= h
        c.text(x, y - 14, f"${p[a]['usd']:.3f}", 16, INK, "middle", True)
        c.text(x, 353, name, 13, INK, "middle")
    c.rect(86, 145, 171, 57, PALE, 8)
    c.text(171, 163, f"{change(p['ratio'])} total · {p['ratio']:.4f}×", 14, TEAL, "middle", True)
    writes = [p[a]["costs"]["cache_write_5m"] for a in ARMS]
    if writes[1]:
        c.text(171, 185, f"{change(writes[0]/writes[1])} cache writes", 12, TEAL, "middle")
    x = 32
    for k in buckets:
        label, color = BUCKETS[k]
        c.rect(x, 379, 9, 9, color, 2)
        c.text(x + 14, 383, label, 11)
        x += (19 if len(buckets) == 5 else 24) + len(label) * 5.7
    rows = [("Pooled", p), *((STRATA[k][0], s["by_stratum"][k]) for k in m["strata"])]
    xmax = ceiling(max(0.5, *(r["fieller_upper"] or r["ratio"] for _, r in rows)), 0.05, 1.2)
    width = 265
    target = 470 + width * 0.5 / xmax
    c.rect(470, 139, target - 470, 206, PALE)
    c.line(target, 139, target, 345, TEAL, True)
    for i, (name, r) in enumerate(rows):
        y = 153 + 52 * i
        c.text(476, y, f"{name} (n={r['pairs']})", 13, INK, bold=i == 0)
        ratio, upper = r["ratio"], r["fieller_upper"]
        point = 470 + width * ratio / xmax
        c.rect(470, y + 13, point - 470, 6, TEAL if i == 0 else MUTED, 3)
        bound = "no finite upper"
        if upper is not None:
            end = 470 + width * upper / xmax
            c.line(point, y + 16, end, y + 16, INK, width=2)
            c.line(end, y + 10, end, y + 22, INK, width=2)
            bound = f"≤{upper:.4f}×"
        c.parts.append(f'<circle cx="{point:.2f}" cy="{y+16}" r="4" fill="{INK}"/>')
        c.text(928, y + 9, f"{ratio:.4f}× ({bound})", 14, INK, "end", i == 0)
        if i == 0:
            c.line(470, y + 34, 928, y + 34)
    for v in (0, 0.25, 0.5, xmax):
        c.text(470 + width * v / xmax, 362, f"{v:.2f}×", 11, TEAL if v == 0.5 else MUTED, "middle")
    c.text(470, 383, "Dot: cost ratio   ·   Cap: one-sided Fieller upper bound", 11, MUTED)
    c.line(32, 401, 928, 401)
    boot = p["bootstrap_upper"]
    bootstrap = f"{boot:.4f}×" if boot is not None else "no finite upper"
    c.text(
        32,
        419,
        f"Warmup excluded · {p['wins_ties_losses']['cost'][0]}/{n} paired cost wins · "
        f"Bootstrap 95% upper: {bootstrap} · Derived from archived receipts (zero model spend)",
        12,
        MUTED,
    )
    return c.finish()


def paired(s: Row, records: list[Row]):
    p = s["primary"]
    n = len(records)
    orders = Counter(tuple(r["order"]) for r in records)
    design = (
        "counterbalanced pairs" if len(orders) == 2 and len(set(orders.values())) == 1 else "pairs"
    )
    halls = [sum(r[a]["score"]["hallucinations"] for r in records) for a in ARMS]
    errors = (
        f"{halls[0]} hallucinations on both arms"
        if halls[0] == halls[1]
        else f"Hallucinations: {halls[0]} vs {halls[1]}"
    )
    c = Card(
        460,
        "Every paired record: per-extraction cost & latency trade-off",
        f"All {n} {design} · {quality(p, True)} · {errors}",
    )
    c.heading(32, 116, "Paired cost per extraction (USD)")
    c.text(32, 143, "Y: local-operator USD", 12)
    c.text(244, 143, "1.00× parity", 11, MUTED)
    c.line(220, 143, 238, 143, MUTED, True)
    c.text(347, 143, "0.50× half cost", 11, TEAL)
    c.line(323, 143, 341, 143, TEAL, True)
    x, y, w, h = 86, 333, 322, 166
    limit = ceiling(max(r[a]["usd"] for r in records for a in ARMS), 0.005, 1.15)
    c.parts.append(f'<path d="M{x} {y} h{w} v{-h/2} Z" fill="{PALE}"/>')
    # Interior ticks are multiples of the axis quantum, not rounded fractional labels.
    step = ceiling(limit / 3, 0.005)
    for tick in [0, step, 2 * step, limit]:
        f = tick / limit
        c.line(x, y - h * f, x + w, y - h * f)
        c.line(x + w * f, y - h, x + w * f, y)
        c.text(x - 9, y - h * f, f"${limit*f:.3f}", 11, MUTED, "end")
        c.text(x + w * f, y + 15, f"${limit*f:.3f}", 11, MUTED, "middle")
    for scale, color in ((1, MUTED), (0.5, TEAL)):
        c.line(x, y, x + w, y - h * scale, color, True)
    for r in records:
        c.marker(
            r["record"]["stratum"], x + w * r["cc"]["usd"] / limit, y - h * r["lop"]["usd"] / limit
        )
    c.text(x + w / 2, 371, "X: Claude Code USD", 12, anchor="middle")
    strata = s["meta"]["strata"]
    for xx, k in zip((38, 140, 283), strata):
        c.marker(k, xx, 398)
        c.text(xx + 10, 398, STRATA[k][0], 11)
    ratios = [r["lop"]["usd"] / r["cc"]["usd"] for r in records]
    wins = sum(v < 1 for v in ratios)
    c.rect(32, 418, 395, 27, PALE, 6)
    c.text(
        45,
        432,
        f"{wins}/{n} LOP wins · range {min(ratios):.2f}×–{max(ratios):.2f}×",
        13,
        TEAL,
        bold=True,
    )
    for top, field, fn, title in (
        (116, "usd", mean, "Mean cost per record by stratum"),
        (286, "wall_s", median, "Median wall time — latency trade-off"),
    ):
        c.heading(470, top, title)
        for xx, name, color in zip((470, 592), NAMES, (TEAL, MUTED)):
            c.rect(xx, top + 19, 14, 5, color, 2)
            c.text(xx + 20, top + 21, name, 11)
        values = [
            [fn(r[a][field] for r in records if r["record"]["stratum"] == k) for a in ARMS]
            for k in strata
        ]
        maximum = max(max(v) for v in values)
        for i, (k, pair) in enumerate(zip(strata, values)):
            yy = top + 50 + 34 * i
            c.text(470, yy + 5, STRATA[k][0], 12)
            for j, v in enumerate(pair):
                length = 218 * v / maximum
                c.rect(601, yy - 5 + 12 * j, length, 7, (TEAL, MUTED)[j], 2)
                c.text(
                    838, yy - 2 + 13 * j, (f"${v:.4f}" if field == "usd" else f"{v:.2f}s"), 11, INK
                )
    c.line(470, 260, 928, 260)
    a, b = (median(r[arm]["wall_s"] for r in records) for arm in ARMS)
    c.text(470, 432, f"Overall median: {a:.2f}s vs {b:.2f}s ({a-b:+.2f}s incl. startup)", 13, INK)
    return c.finish()


def mechanism(s: Row, records: list[Row]):
    p = s["primary"]
    # Receipts identify the shared prefix by hash, not character count.
    prefix = s["meta"]["prefix_sha256"][:12]
    tools = {event["tool"] for r in records for a in ARMS for event in r[a]["audit"]}
    c = Card(
        400,
        f"Why costs drop {1-p['ratio']:.0%}: Turn-1 prompt caching & cumulative tokens",
        f"Shared prompt prefix ({prefix}) · {len(tools)} catalog tools observed · warmup excluded",
    )
    c.heading(32, 116, "Turn-1 input tokens (mean per extraction)")
    c.heading(476, 116, f"Cumulative tokens & cost across all {len(records)} records")
    keys = ("cache_read_tokens", "cache_write_5m_tokens")
    pairs = [[mean(r[a]["turns"][0][k] for r in records) for k in keys] for a in ARMS]
    maximum = ceiling(max(map(sum, pairs)), 2000)
    for i, (name, (reads, writes)) in enumerate(zip(NAMES, pairs)):
        y = 151 + i * 81
        c.text(32, y, name, 14, INK, bold=True)
        x = 32
        for v, color in ((reads, BLUE), (writes, AMBER)):
            length = 388 * v / maximum
            c.rect(x, y + 14, length, 18, color)
            x += length
        for xx, v, color, kind in ((32, reads, BLUE, "read"), (235, writes, AMBER, "write (5m)")):
            c.rect(xx, y + 45, 9, 9, color, 2)
            c.text(xx + 14, y + 49, f"{v:,.0f} {kind} · {v/(reads+writes):.1%}", 12, INK)
    c.line(32, 307, 420, 307)
    for i in range(4):
        xx = 32 + 388 * i / 3
        c.line(xx, 307, xx, 312)
        c.text(
            xx,
            325,
            f"{maximum*i/3000:g}k" if i else "0",
            11,
            MUTED,
            "start" if i == 0 else "end" if i == 3 else "middle",
        )
    c.text(32, 353, "SDK: the static prefix is cached across extractions.", 12)
    c.text(32, 374, "Claude Code: standard single-prompt --print invocation.", 12)
    c.text(476, 144, "Each bucket scaled to its row max", 12, MUTED)
    for i, (k, label) in enumerate(
        (
            ("cache_write_5m", "5m cache writes"),
            ("cache_read", "Cache reads"),
            ("output", "Output tokens"),
        )
    ):
        vals = [sum(turn[k + "_tokens"] for r in records for turn in r[a]["turns"]) for a in ARMS]
        y = 174 + i * 78
        c.text(476, y, label, 14, INK, bold=True)
        c.rect(855, y - 12, 73, 24, PALE if vals[0] <= vals[1] else "#f1f5f9", 6)
        delta = change(vals[0] / vals[1]) if vals[1] else "n/a"
        c.text(891, y, delta, 13, TEAL if vals[0] <= vals[1] else SLATE, "middle", True)
        for j, (a, v) in enumerate(zip(ARMS, vals)):
            yy = y + 23 + 18 * j
            c.text(476, yy, NAMES[j], 11)
            c.rect(563, yy - 4, 179 * v / (max(vals) or 1), 8, (TEAL, SLATE)[j], 2)
            c.text(928, yy, f"{v:,} tokens · ${p[a]['costs'][k]:.3f}", 12, INK, "end")
    return c.finish()


def render(bundle: Path) -> dict[str, bytes]:
    summary = json.loads((bundle / "summary.json").read_bytes())
    with (bundle / "records.jsonl").open(encoding="utf-8") as f:
        records = [r for line in f if (r := json.loads(line))["record"]["stratum"] != "warmup"]
    return {
        "cost-overview.svg": overview(summary),
        "paired-records.svg": paired(summary, records),
        "mechanism-cache.svg": mechanism(summary, records),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=BUNDLE)
    parser.add_argument("--out", type=Path, default=FIGURES)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Compare the exact directory and bytes without writing.",
    )
    args = parser.parse_args(argv)
    expected = render(args.bundle)
    if args.check:
        actual = {p.name for p in args.out.iterdir()} if args.out.is_dir() else set()
        failures = [f"unexpected: {name}" for name in sorted(actual - expected.keys())]
        for name, data in expected.items():
            path = args.out / name
            if name not in actual:
                failures.append(f"missing: {name}")
            elif not path.is_file() or path.read_bytes() != data:
                failures.append(f"mismatched: {name}")
        if failures:
            print("\n".join(failures), file=sys.stderr)
            return 1
        print(f"Verified {len(expected)} benchmark figures (byte-for-byte).")
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        for name, data in expected.items():
            (args.out / name).write_bytes(data)
        print(f"Generated {len(expected)} benchmark figures.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
