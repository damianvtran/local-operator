#!/usr/bin/env python3
"""Credential-free replay, exact paired statistics, and publication figure builder
for OSWorld 2.1 matched-harness evaluation (local-operator vs Claude Code & Codex CLI).

Implements every verification and figure requirement in
``docs/benchmarks/osworld_2/v2.1/matched-offline82/PROTOCOL.md``:
  - Verifies strict binary threshold handling (``0.99999`` is not ``1.0``).
  - Joins all 20 frozen stratified task IDs across all 6 arms (asserts 100% coverage,
    uniqueness, ``[0, 1]`` partial range, strict ``binary == int(partial == 1.0)``,
    and exact billing-component reconciliation across all primary and archived rows).
  - Exact two-sided McNemar test on discordant binary pairs, exact Wilcoxon signed-rank
    test on paired partial & USD deltas, and 10,000-resample paired bootstrap 95% CIs
    (deterministic ``seed=20261205``).
  - Controlled BEFORE vs AFTER ablation of PR #4826 on the 16 deterministic non-judge
    tasks across both frontier models (Claude Sonnet 5.5 and GPT-6.2 Sol).
  - Renders 5 deterministic vector SVG publication figures into ``figures/`` (with
    optional ``--also-png`` for 300-DPI raster copies).

Run from the repository root with zero credentials or flags::

    uv run --with matplotlib --with numpy python \
        docs/benchmarks/osworld_2/v2.1/matched-offline20/replay.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections.abc import Callable
from pathlib import Path
from statistics import mean, median
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

SEED = 20261205
N_BOOT = 10_000
SVG_HASH_SALT = "osworld21-matched20-v1"
JUDGE_TASK_IDS = frozenset({"031", "077", "082", "092"})
HERE = Path(__file__).resolve().parent


def strict_binary(partial: float) -> int:
    """Return strict binary pass indicator (1 iff exact evaluator 1.0)."""
    return int(partial == 1.0)


def verify_strict_threshold_contract() -> None:
    """Assert PROTOCOL.md strict binary threshold handling (0.99999 is not 1.0)."""
    assert int(0.99999 == 1.0) == 0
    assert int(1.0 == 1.0) == 1
    assert strict_binary(0.99999) == 0
    assert strict_binary(0.999999) == 0
    assert strict_binary(1.0) == 1


def exact_mcnemar_p(b_only: int, a_only: int) -> float:
    """Exact two-sided McNemar p-value via conditional binomial on discordant pairs."""
    n = b_only + a_only
    if n == 0:
        return 1.0
    k = min(b_only, a_only)
    prob = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * prob)


def exact_wilcoxon_p(diffs: list[float]) -> tuple[float, int]:
    """Two-sided Wilcoxon signed-rank p-value (exact over 2^n signs for n <= 20)."""
    nz = [d for d in diffs if abs(d) > 1e-12]
    n = len(nz)
    if n == 0:
        return 1.0, 0
    abs_vals = sorted((abs(d), i) for i, d in enumerate(nz))
    ranks = [0.0] * n
    idx = 0
    while idx < n:
        j = idx
        while j + 1 < n and abs(abs_vals[j + 1][0] - abs_vals[idx][0]) <= 1e-12:
            j += 1
        avg_rank = 0.5 * (idx + 1 + j + 1)
        for t in range(idx, j + 1):
            ranks[abs_vals[t][1]] = avg_rank
        idx = j + 1
    w_pos = sum(ranks[i] for i, d in enumerate(nz) if d > 0)
    w_neg = sum(ranks[i] for i, d in enumerate(nz) if d < 0)
    w_stat = min(w_pos, w_neg)
    if n <= 20:
        # Exact enumeration over all 2^n sign assignments (exact even with ties).
        total = 1 << n
        rank_sum = sum(ranks)
        count = 0
        for mask in range(total):
            s = 0.0
            for i in range(n):
                if (mask >> i) & 1:
                    s += ranks[i]
            if min(s, rank_sum - s) <= w_stat + 1e-9:
                count += 1
        return min(1.0, count / total), n
    # Normal approximation with continuity correction for n > 20.
    mu = n * (n + 1) / 4.0
    sigma = math.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
    z = (abs(w_stat - mu) - 0.5) / sigma if sigma > 0 else 0.0
    return math.erfc(z / math.sqrt(2.0)), n


def paired_bootstrap_ci(
    xs: list[float],
    ys: list[float],
    fn: Callable[[list[float], list[float]], float],
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> tuple[float, float]:
    """Return seeded percentile 95% CI from paired task resamples."""
    n = len(xs)
    rng = random.Random(seed)
    vals: list[float] = []
    for _ in range(n_boot):
        idxs = [rng.randrange(n) for _ in range(n)]
        vals.append(fn([xs[i] for i in idxs], [ys[i] for i in idxs]))
    vals.sort()
    lo = vals[int(0.025 * n_boot)]
    hi = vals[int(0.975 * n_boot)]
    return lo, hi


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Return 95% Wilson score interval for a binomial proportion."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)
    return max(0.0, center - half), min(1.0, center + half)


def verify_and_load_episodes(
    episodes_path: Path, manifest_path: Path
) -> tuple[list[str], dict[str, dict[str, dict[str, Any]]]]:
    """Verify schema, strict binary threshold, billing reconciliation, and 20/20 arm joins."""
    verify_strict_threshold_contract()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    raw_ids = manifest.get("run_order") or manifest.get("task_ids") or manifest.get("tasks")
    task_ids = [str(t).zfill(3) for t in raw_ids]
    assert (
        len(task_ids) == len(set(task_ids)) == 20
    ), f"Expected 20 unique task IDs, got {len(task_ids)}"

    by_arm: dict[str, dict[str, dict[str, Any]]] = {}
    for line in episodes_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        arm = row["arm_id"]
        tid = str(row["task_id"]).zfill(3)
        assert tid in task_ids, f"Unexpected task_id {tid} in arm {arm}"
        partial = float(row["partial"])
        binary = int(row["binary"])
        assert 0.0 <= partial <= 1.0, f"Out-of-range partial {partial} for {arm}/{tid}"
        assert binary == strict_binary(
            partial
        ), f"Binary threshold mismatch for {arm}/{tid}: partial={partial}, binary={binary}"
        # Billing reconciliation check across ALL archived + primary paid rows.
        comp = row["cost_components"]
        comp_sum = (
            float(comp["fresh_input_usd"])
            + float(comp["cache_read_usd"])
            + float(comp["cache_write_usd"])
            + float(comp["output_usd"])
        )
        eff = float(row["effective_usd"])
        assert abs(comp_sum - eff) <= 0.005, (
            f"Billing component sum mismatch on {arm}/{tid}: "
            f"sum={comp_sum:.6f} vs eff={eff:.6f}"
        )
        if int(row.get("attempt", 1)) != 1:
            continue
        by_arm.setdefault(arm, {})
        assert tid not in by_arm[arm], f"Duplicate primary (arm={arm}, task_id={tid})"
        by_arm[arm][tid] = row

    for arm, mapping in by_arm.items():
        missing = sorted(set(task_ids) - set(mapping.keys()))
        assert not missing, f"Arm {arm} missing tasks: {missing}"
    return task_ids, by_arm


def summarize_arm(task_ids: list[str], arm_rows: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Compute exact aggregate metrics for one arm over ``task_ids``."""
    rows = [arm_rows[t] for t in task_ids]
    n = len(rows)
    bins = [int(r["binary"]) for r in rows]
    parts = [float(r["partial"]) for r in rows]
    usds = [float(r["effective_usd"]) for r in rows]
    reqs = [int(r["requests"]) for r in rows]
    walls = [float(r["elapsed_s"]) for r in rows]
    wipes = [int((r.get("forensics") or {}).get("true_prefix_wipes", 0)) for r in rows]
    wipe_usds = [float((r.get("forensics") or {}).get("true_prefix_wipe_usd", 0.0)) for r in rows]
    tot_in = sum(int(r.get("total_input_tokens", 0)) for r in rows)
    tot_cr = sum(int(r.get("cached_input_tokens", 0)) for r in rows)
    b_sum = sum(bins)
    u_sum = sum(usds)
    lo_b, hi_b = wilson_ci(b_sum, n)
    return {
        "n": n,
        "binary_passes": b_sum,
        "binary_rate": b_sum / n,
        "binary_wilson_ci95": [round(lo_b, 4), round(hi_b, 4)],
        "partial_mean": round(mean(parts), 4),
        "partial_median": round(median(parts), 4),
        "total_usd": round(u_sum, 4),
        "mean_usd": round(mean(usds), 4),
        "median_usd": round(median(usds), 4),
        "usd_per_solved": round(u_sum / b_sum, 4) if b_sum > 0 else None,
        "mean_requests": round(mean(reqs), 2),
        "median_requests": round(median(reqs), 2),
        "mean_wall_s": round(mean(walls), 1),
        "median_wall_s": round(median(walls), 1),
        "total_true_prefix_wipes": sum(wipes),
        "total_true_prefix_wipe_usd": round(sum(wipe_usds), 4),
        "cache_read_share": round(tot_cr / tot_in, 4) if tot_in > 0 else 0.0,
        "cost_components_usd": {
            k: round(sum(float(r["cost_components"][k]) for r in rows), 4)
            for k in ("fresh_input_usd", "cache_read_usd", "cache_write_usd", "output_usd")
        },
        "termination_counts": {
            reason: sum(1 for r in rows if r["terminal_reason"] == reason)
            for reason in sorted({r["terminal_reason"] for r in rows})
        },
    }


def paired_comparison(
    task_ids: list[str],
    rows_a: dict[str, dict[str, Any]],
    rows_b: dict[str, dict[str, Any]],
    label_a: str,
    label_b: str,
) -> dict[str, Any]:
    """Compute exact paired statistics comparing ``rows_a`` minus ``rows_b``."""
    ba = [float(rows_a[t]["binary"]) for t in task_ids]
    bb = [float(rows_b[t]["binary"]) for t in task_ids]
    pa = [float(rows_a[t]["partial"]) for t in task_ids]
    pb = [float(rows_b[t]["partial"]) for t in task_ids]
    ua = [float(rows_a[t]["effective_usd"]) for t in task_ids]
    ub = [float(rows_b[t]["effective_usd"]) for t in task_ids]

    both_pass = sum(1 for x, y in zip(ba, bb) if x == 1.0 and y == 1.0)
    a_only = sum(1 for x, y in zip(ba, bb) if x == 1.0 and y == 0.0)
    b_only = sum(1 for x, y in zip(ba, bb) if x == 0.0 and y == 1.0)
    both_fail = sum(1 for x, y in zip(ba, bb) if x == 0.0 and y == 0.0)

    db_lo, db_hi = paired_bootstrap_ci(ba, bb, lambda x, y: mean(x) - mean(y))
    dp_lo, dp_hi = paired_bootstrap_ci(pa, pb, lambda x, y: mean(x) - mean(y))
    du_lo, du_hi = paired_bootstrap_ci(ua, ub, lambda x, y: mean(x) - mean(y))
    rc_lo, rc_hi = paired_bootstrap_ci(
        ua, ub, lambda x, y: sum(x) / sum(y) if sum(y) > 0 else float("inf")
    )

    w_p_part, nz_part = exact_wilcoxon_p([x - y for x, y in zip(pa, pb)])
    w_p_usd, nz_usd = exact_wilcoxon_p([x - y for x, y in zip(ua, ub)])

    return {
        "n": len(task_ids),
        "arm_a_label": label_a,
        "arm_b_label": label_b,
        "arm_a": summarize_arm(task_ids, rows_a),
        "arm_b": summarize_arm(task_ids, rows_b),
        "contingency": {
            "both_pass": both_pass,
            "a_only": a_only,
            "b_only": b_only,
            "both_fail": both_fail,
        },
        "delta_binary": {
            "mean": round(mean(ba) - mean(bb), 4),
            "ci95": [round(db_lo, 4), round(db_hi, 4)],
            "mcnemar_exact_p": round(exact_mcnemar_p(b_only, a_only), 6),
        },
        "delta_partial": {
            "mean": round(mean(pa) - mean(pb), 4),
            "ci95": [round(dp_lo, 4), round(dp_hi, 4)],
            "wilcoxon_exact_p": round(w_p_part, 6),
            "n_nonzero": nz_part,
        },
        "delta_usd": {
            "mean": round(mean(ua) - mean(ub), 4),
            "ci95": [round(du_lo, 4), round(du_hi, 4)],
            "wilcoxon_exact_p": round(w_p_usd, 6),
            "n_nonzero": nz_usd,
        },
        "pooled_cost_ratio": {
            "ratio_a_over_b": round(sum(ua) / sum(ub), 4) if sum(ub) > 0 else None,
            "ci95": [round(rc_lo, 4), round(rc_hi, 4)],
        },
    }


def _style_matplotlib() -> None:
    """Configure headless deterministic publication typography and SVG hash salt."""
    matplotlib.use("Agg")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "figure.facecolor": "white",
            "axes.facecolor": "#fafafa",
            # Pin SVG clipPath/glyph IDs so repeated runs are byte-for-byte identical.
            "svg.hashsalt": SVG_HASH_SALT,
        }
    )


def _fmt_signed_usd(val: float) -> str:
    """Format a signed dollar delta cleanly (e.g. ``+$0.47``, ``-$0.60``)."""
    sign = "+" if val >= 0 else "-"
    return f"{sign}${abs(val):.2f}"


def _fmt_p(p_val: float) -> str:
    """Format an exact p-value without printing misleading ``0.0000``."""
    if p_val < 0.0001:
        return "< 0.0001"
    return f"= {p_val:.4f}"


def _save_fig(
    fig: Figure,
    out_dir: Path,
    stem: str,
    *,
    rel_base: Path,
    also_png: bool = False,
) -> list[str]:
    """Save deterministic SVG (and optional 300-DPI PNG) and return portable paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    exts = ("svg", "png") if also_png else ("svg",)
    paths: list[str] = []
    for ext in exts:
        p = out_dir / f"{stem}.{ext}"
        if ext == "svg":
            # Omit timestamp metadata so SVG files reproduce byte-for-byte.
            fig.savefig(p, bbox_inches="tight", metadata={"Date": None})
        else:
            fig.savefig(p, dpi=300, bbox_inches="tight")
        try:
            rel = p.resolve().relative_to(rel_base.resolve()).as_posix()
        except ValueError:
            rel = p.name
        paths.append(rel)
    plt.close(fig)
    return paths


def _short_term(row: dict[str, Any]) -> str:
    """Compact termination tag shown beside each task in Figure 3."""
    r = str(row.get("terminal_reason") or row.get("status") or "")
    if r == "completed":
        return "ok"
    if "wall" in r:
        return "wall"
    if float(row.get("effective_usd") or 0.0) >= 5.95:
        return "cap"
    if "exit_code" in r:
        return "exit"
    return r[:4]


def render_all_figures(
    task_ids: list[str],
    by_arm: dict[str, dict[str, dict[str, Any]]],
    report: dict[str, Any],
    fig_dir: Path,
    *,
    rel_base: Path,
    also_png: bool = False,
) -> dict[str, list[str]]:
    """Render all 5 publication figures required by PROTOCOL.md + PR #4826 ablation."""
    _style_matplotlib()
    saved: dict[str, list[str]] = {}
    c_lop = "#1f6feb"
    c_lop_v1 = "#93b8f5"
    c_comp = "#e06c38"
    c_pos = "#1a7f37"
    c_neg = "#cf222e"
    c_neu = "#6e7781"

    pairs = [
        (
            "Claude Sonnet 5.5",
            "sonnet55_lop_v2",
            "sonnet55_lop_v1",
            "sonnet55_claude_code",
            "Claude Code 2.1.337",
            "sonnet55_v2_vs_cc",
        ),
        (
            "GPT-6.2 Sol",
            "sol62_lop_v2",
            "sol62_lop_v1",
            "sol62_codex_cli",
            "Codex CLI 0.174.0",
            "sol62_v2_vs_codex",
        ),
    ]

    # --- Fig 1: Primary 20/20 Same-Model Matched Accuracy ---
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.2))
    for col, (model_label, _a_v2, _a_v1, _b_comp, comp_label, rep_key) in enumerate(pairs):
        comp = report["comparisons"][rep_key]
        arm_a = comp["arm_a"]
        arm_b = comp["arm_b"]
        ct = comp["contingency"]

        ax = axes[0, col]
        labels = ["local-operator\n(v0.118 / #4825+#4826)", comp_label]
        rates = [100 * arm_a["binary_rate"], 100 * arm_b["binary_rate"]]
        cis = [arm_a["binary_wilson_ci95"], arm_b["binary_wilson_ci95"]]
        yerr_lo = [r - 100 * ci[0] for r, ci in zip(rates, cis)]
        yerr_hi = [100 * ci[1] - r for r, ci in zip(rates, cis)]
        bars = ax.bar(
            range(2), rates, color=[c_lop, c_comp], width=0.46, edgecolor="#222", linewidth=0.6
        )
        ax.errorbar(
            range(2),
            rates,
            yerr=[yerr_lo, yerr_hi],
            fmt="none",
            ecolor="#222",
            capsize=5,
            linewidth=1.25,
        )
        for idx, (bar, r, arm_obj) in enumerate(zip(bars, rates, (arm_a, arm_b))):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                r + yerr_hi[idx] + 2.2,
                f"{arm_obj['binary_passes']}/20\n({r:.1f}%)",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
            )
        ax.set_xticks(range(2))
        ax.set_xticklabels(labels, fontsize=9.2)
        ax.set_ylim(0, max(56, max(r + h for r, h in zip(rates, yerr_hi)) + 15))
        ax.set_ylabel("Exact Binary Pass Rate (%)")
        db = comp["delta_binary"]
        ax.set_title(
            f"{model_label} — Exact Binary Completion\n"
            f"Paired Δ = {100 * db['mean']:+.1f} pp "
            f"(95% CI [{100 * db['ci95'][0]:+.1f}, {100 * db['ci95'][1]:+.1f}], "
            f"McNemar p={db['mcnemar_exact_p']:.3f})\n"
            f"Discordant: lop-only={ct['a_only']}, comp-only={ct['b_only']}, "
            f"both={ct['both_pass']}",
            fontsize=9.5,
        )

        ax2 = axes[1, col]
        p_vals = [100 * arm_a["partial_mean"], 100 * arm_b["partial_mean"]]
        bars2 = ax2.bar(
            range(2), p_vals, color=[c_lop, c_comp], width=0.46, edgecolor="#222", linewidth=0.6
        )
        for bar, pv, arm_obj in zip(bars2, p_vals, (arm_a, arm_b)):
            ups = f"${arm_obj['usd_per_solved']:.2f}/solved" if arm_obj["usd_per_solved"] else "N/A"
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                pv + 2.0,
                f"{pv:.1f}%\n({ups})",
                ha="center",
                va="bottom",
                fontsize=9.3,
                fontweight="bold",
            )
        ax2.set_xticks(range(2))
        ax2.set_xticklabels(labels, fontsize=9.2)
        ax2.set_ylim(0, 92)
        ax2.set_ylabel("Mean Partial Score (%)")
        dp = comp["delta_partial"]
        ax2.set_title(
            f"{model_label} — Mean Partial Score & Cost per Solved Task\n"
            f"Paired Δ = {100 * dp['mean']:+.1f} pp "
            f"(95% CI [{100 * dp['ci95'][0]:+.1f}, {100 * dp['ci95'][1]:+.1f}], "
            f"Wilcoxon p={dp['wilcoxon_exact_p']:.3f})",
            fontsize=9.5,
        )

    fig.suptitle(
        "OSWorld 2.1 Stratified Offline-20: Same-Model Matched Harness Accuracy (n = 20 per arm)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    saved["fig1_binary_and_partial_paired"] = _save_fig(
        fig, fig_dir, "fig1_binary_and_partial_paired", rel_base=rel_base, also_png=also_png
    )

    # --- Fig 2: Paired Cost Scatter with Identity Line & Pooled Cost Ratio ---
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.4))
    for col, (model_label, a_v2, a_v1, b_comp, comp_label, rep_key) in enumerate(pairs):
        ax = axes[col]
        comp = report["comparisons"][rep_key]
        x_comp = [float(by_arm[b_comp][t]["effective_usd"]) for t in task_ids]
        y_v2 = [float(by_arm[a_v2][t]["effective_usd"]) for t in task_ids]
        y_v1 = [float(by_arm[a_v1][t]["effective_usd"]) for t in task_ids]
        lim = max(max(x_comp), max(y_v2), max(y_v1)) * 1.08
        ax.plot([0, lim], [0, lim], linestyle="--", color="#555", lw=1.1, label="Identity (y = x)")
        ax.scatter(
            x_comp, y_v1, color=c_lop_v1, alpha=0.55, s=42, marker="s", label="lop v1 (pre-#4826)"
        )
        ax.scatter(
            x_comp,
            y_v2,
            color=c_lop,
            alpha=0.92,
            s=58,
            edgecolor="#111",
            linewidth=0.5,
            label="lop v2 (post-#4826)",
        )
        for xc, y1, y2, tid in zip(x_comp, y_v1, y_v2, task_ids):
            if y1 - y2 >= 0.50:
                ax.annotate(
                    "",
                    xy=(xc, y2),
                    xytext=(xc, y1),
                    arrowprops={"arrowstyle": "->", "color": c_pos, "lw": 1.1, "alpha": 0.75},
                )
            if max(xc, y2) >= lim * 0.42 or abs(y2 - xc) >= 1.2:
                ax.text(xc + 0.06, y2 + 0.06, tid, fontsize=7.5, color="#222")
        rc = comp["pooled_cost_ratio"]
        du = comp["delta_usd"]
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        ax.set_xlabel(f"{comp_label} Wire Cost per Task (USD)")
        ax.set_ylabel("local-operator Wire Cost per Task (USD)")
        ax.set_title(
            f"{model_label}: Paired Task Cost\n"
            f"Pooled ratio (v2/comp) = {rc['ratio_a_over_b']:.2f}× "
            f"(95% CI [{rc['ci95'][0]:.2f}, {rc['ci95'][1]:.2f}])\n"
            f"Mean Δ = {_fmt_signed_usd(du['mean'])}/task "
            f"(Wilcoxon p {_fmt_p(du['wilcoxon_exact_p'])})",
            fontsize=9.5,
        )
        ax.legend(loc="lower right", fontsize=8.5, frameon=True)
    fig.suptitle(
        "OSWorld 2.1 Paired Wire Cost per Task "
        "(All 20 Tasks; Green Arrows = PR #4826 Savings ≥ $0.50)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    saved["fig2_paired_cost_scatter"] = _save_fig(
        fig, fig_dir, "fig2_paired_cost_scatter", rel_base=rel_base, also_png=also_png
    )

    # --- Fig 3: Per-Task Paired Partial-Score Delta with Termination Reasons ---
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 6.4), sharey=False)
    for col, (model_label, a_v2, _a_v1, b_comp, comp_label, _rep_key) in enumerate(pairs):
        ax = axes[col]
        items = []
        for t in task_ids:
            da = float(by_arm[a_v2][t]["partial"])
            db_val = float(by_arm[b_comp][t]["partial"])
            ra = _short_term(by_arm[a_v2][t])
            rb = _short_term(by_arm[b_comp][t])
            items.append((da - db_val, t, da, db_val, ra, rb))
        items.sort(key=lambda x: (x[0], x[1]))
        ys = np.arange(len(items))
        deltas = [100 * x[0] for x in items]
        colors = [c_pos if d > 0.01 else (c_neg if d < -0.01 else c_neu) for d in deltas]
        ax.barh(ys, deltas, color=colors, edgecolor="#222", linewidth=0.45, height=0.72)
        ax.axvline(0, color="#222", linewidth=0.9)
        ax.set_yticks(ys)
        ax.set_yticklabels([f"task_{x[1]} ({x[4]}/{x[5]})" for x in items], fontsize=8)
        ax.set_xlabel(f"Paired Partial Score Δ: local-operator v2 − {comp_label} (pp)")
        ax.set_title(f"{model_label} (20 tasks; labels show lop/comp termination)", fontsize=10)
        for y_i, (delta, _t, _da, _db, _ra, _rb) in enumerate(items):
            pp = 100 * delta
            if abs(pp) >= 0.5:
                off = 1.8 if pp > 0 else -1.8
                ha = "left" if pp > 0 else "right"
                ax.text(pp + off, y_i, f"{pp:+.0f}", va="center", ha=ha, fontsize=7.5)
        ax.set_xlim(-120, 120)
    fig.suptitle(
        "Per-Task Paired Partial-Score Differences Across All 20 Stratified Tasks "
        "(Zero Exclusions)",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    saved["fig3_partial_delta_and_termination"] = _save_fig(
        fig, fig_dir, "fig3_partial_delta_and_termination", rel_base=rel_base, also_png=also_png
    )

    # --- Fig 4: Cost Split (Fresh / Cache Read / Cache Write / Output) + Wall + Requests ---
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 5.2))
    arm_order = [
        ("sonnet55_lop_v1", "S5.5\nlop v1"),
        ("sonnet55_lop_v2", "S5.5\nlop v2"),
        ("sonnet55_claude_code", "S5.5\nClaude Code"),
        ("sol62_lop_v1", "Sol6.2\nlop v1"),
        ("sol62_lop_v2", "Sol6.2\nlop v2"),
        ("sol62_codex_cli", "Sol6.2\nCodex CLI"),
    ]
    xs = np.arange(len(arm_order))
    xlabels = [lbl for _, lbl in arm_order]

    ax = axes[0]
    comp_keys = [
        ("fresh_input_usd", "Fresh Input", "#4c78a8"),
        ("cache_read_usd", "Cache Read", "#72b7b2"),
        ("cache_write_usd", "Cache Write", "#f58518"),
        ("output_usd", "Output + Reasoning", "#e45756"),
    ]
    bottom = np.zeros(len(arm_order))
    for k, lbl, color in comp_keys:
        vals = np.array(
            [report["arms"][aid]["cost_components_usd"][k] / 20.0 for aid, _ in arm_order]
        )
        ax.bar(
            xs, vals, bottom=bottom, label=lbl, color=color, width=0.62, edgecolor="#222", lw=0.4
        )
        bottom += vals
    for i, tot in enumerate(bottom):
        ax.text(i, tot + 0.05, f"${tot:.2f}", ha="center", va="bottom", fontsize=8.5, weight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels(xlabels, fontsize=8.5)
    ax.set_ylim(0, float(np.max(bottom)) * 1.32)
    ax.set_ylabel("Mean Wire Cost per Task (USD)")
    ax.set_title("Wire Cost Split by Billing Component")
    ax.legend(fontsize=7.8, loc="upper left", ncol=2, frameon=True)

    ax = axes[1]
    means_w = [report["arms"][aid]["mean_wall_s"] / 60.0 for aid, _ in arm_order]
    meds_w = [report["arms"][aid]["median_wall_s"] / 60.0 for aid, _ in arm_order]
    w_colors = [c_lop_v1, c_lop, c_comp, c_lop_v1, c_lop, c_comp]
    ax.bar(xs, means_w, color=w_colors, width=0.6, edgecolor="#222", linewidth=0.4, label="Mean")
    ax.scatter(xs, meds_w, color="#111", zorder=5, s=36, label="Median")
    for i, mw in enumerate(means_w):
        ax.text(i, mw + 0.5, f"{mw:.1f}m", ha="center", va="bottom", fontsize=8.5, weight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels(xlabels, fontsize=8.5)
    ax.set_ylim(0, max(means_w) * 1.18)
    ax.set_ylabel("Wall-Clock Time per Task (min)")
    ax.set_title("Elapsed Wall-Clock Time (Mean Bar, Median Dot)")
    ax.legend(fontsize=8, loc="upper right")

    ax = axes[2]
    means_r = [report["arms"][aid]["mean_requests"] for aid, _ in arm_order]
    meds_r = [report["arms"][aid]["median_requests"] for aid, _ in arm_order]
    ax.bar(xs, means_r, color=w_colors, width=0.6, edgecolor="#222", linewidth=0.4, label="Mean")
    ax.scatter(xs, meds_r, color="#111", zorder=5, s=36, label="Median")
    for i, mr in enumerate(means_r):
        ax.text(i, mr + 3.0, f"{mr:.0f}", ha="center", va="bottom", fontsize=8.5, weight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels(xlabels, fontsize=8.5)
    ax.set_ylim(0, max(means_r) * 1.16)
    ax.set_ylabel("Wire API Requests per Task")
    ax.set_title("Wire API Requests (Mean Bar, Median Dot)")
    ax.legend(fontsize=8, loc="upper left")

    fig.suptitle(
        "Billing Composition, Elapsed Wall-Clock Time, and API Request Volume (n = 20 per arm)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    saved["fig4_cost_composition_and_latency"] = _save_fig(
        fig, fig_dir, "fig4_cost_composition_and_latency", rel_base=rel_base, also_png=also_png
    )

    # --- Fig 5: Controlled Single-Change Ablation of PR #4826 (16 deterministic tasks) ---
    det16_ids = [t for t in task_ids if t not in JUDGE_TASK_IDS]
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.6))
    ablation_pairs = [
        (
            "Claude Sonnet 5.5",
            "sonnet55_lop_v1",
            "sonnet55_lop_v2",
            "sonnet55_claude_code",
            "Claude Code",
            "sonnet55_ablation_det16",
        ),
        (
            "GPT-6.2 Sol",
            "sol62_lop_v1",
            "sol62_lop_v2",
            "sol62_codex_cli",
            "Codex CLI",
            "sol62_ablation_det16",
        ),
    ]
    for col, (mlbl, _a1, _a2, ac, clbl, rkey) in enumerate(ablation_pairs):
        ab = report["comparisons"][rkey]
        s1 = ab["arm_b"]  # v1 (pre-#4826)
        s2 = ab["arm_a"]  # v2 (post-#4826)
        sc = summarize_arm(det16_ids, by_arm[ac])

        ax = axes[0, col]
        cats = [
            "Total Spend\n(16 det. tasks, $)",
            "Cache-Write\nSpend ($)",
            "Direct Wipe\nSpend ($)",
        ]
        v1_vals = [
            s1["total_usd"],
            s1["cost_components_usd"]["cache_write_usd"],
            s1["total_true_prefix_wipe_usd"],
        ]
        v2_vals = [
            s2["total_usd"],
            s2["cost_components_usd"]["cache_write_usd"],
            s2["total_true_prefix_wipe_usd"],
        ]
        x = np.arange(len(cats))
        w = 0.34
        ax.bar(
            x - w / 2,
            v1_vals,
            width=w,
            color=c_lop_v1,
            edgecolor="#222",
            linewidth=0.5,
            label="lop v1 (pre-#4826)",
        )
        ax.bar(
            x + w / 2,
            v2_vals,
            width=w,
            color=c_lop,
            edgecolor="#222",
            linewidth=0.5,
            label="lop v2 (post-#4826)",
        )
        ymax = max(max(v1_vals), max(v2_vals), sc["total_usd"], 1.0)
        for i in range(len(cats)):
            pct = 100.0 * (v2_vals[i] - v1_vals[i]) / v1_vals[i] if v1_vals[i] > 0 else 0.0
            ax.text(
                x[i] - w / 2,
                v1_vals[i] + ymax * 0.02,
                f"${v1_vals[i]:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.3,
            )
            ax.text(
                x[i] + w / 2,
                v2_vals[i] + ymax * 0.02,
                f"${v2_vals[i]:.2f}\n({pct:+.0f}%)",
                ha="center",
                va="bottom",
                fontsize=8.3,
                fontweight="bold",
                color=c_pos if pct < 0 else c_neg,
            )
        ax.axhline(
            sc["total_usd"],
            xmin=0.0,
            xmax=0.33,
            color=c_comp,
            linestyle=":",
            linewidth=1.6,
            label=f"{clbl} 16-task (${sc['total_usd']:.2f})",
        )
        ax.set_xticks(x)
        ax.set_xticklabels(cats, fontsize=8.8)
        ax.set_ylabel("Wire USD ($)")
        ax.set_ylim(0, ymax * 1.28)
        ax.set_title(
            f"{mlbl}: PR #4826 Spend Ablation (16 det. tasks)\n"
            f"Paired Δ = {_fmt_signed_usd(ab['delta_usd']['mean'])}/task "
            f"(Wilcoxon p {_fmt_p(ab['delta_usd']['wilcoxon_exact_p'])})",
            fontsize=9.5,
        )
        ax.legend(fontsize=8.0, loc="upper right")

        ax2 = axes[1, col]
        w1_cnt = s1["total_true_prefix_wipes"]
        w2_cnt = s2["total_true_prefix_wipes"]
        w_pct = 100.0 * (w2_cnt - w1_cnt) / w1_cnt if w1_cnt > 0 else 0.0
        ax2.bar(
            [0, 1], [w1_cnt, w2_cnt], width=0.48, color=[c_lop_v1, c_lop], edgecolor="#222", lw=0.5
        )
        ymax2 = max(w1_cnt, w2_cnt, 5)
        ax2.text(
            0,
            w1_cnt + ymax2 * 0.03,
            f"{w1_cnt} wipes\n(cache hit {100 * s1['cache_read_share']:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8.6,
        )
        ax2.text(
            1,
            w2_cnt + ymax2 * 0.03,
            f"{w2_cnt} wipes ({w_pct:+.0f}%)\n(cache hit {100 * s2['cache_read_share']:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
            color=c_pos if w2_cnt <= w1_cnt else c_neg,
        )
        ax2.set_xticks([0, 1])
        ax2.set_xticklabels(["lop v1\n(pre-#4826)", "lop v2\n(post-#4826)"], fontsize=9)
        ax2.set_ylabel("True Mid-Episode Prefix Wipes")
        ax2.set_ylim(0, ymax2 * 1.32)
        ax2.set_title(f"{mlbl}: Mid-Episode Prefix Cache Wipes (n = 16 det. tasks)", fontsize=9.5)

    fig.suptitle(
        "Controlled Mechanism Ablation: PR #4826 "
        "(MCP Opaque PNG→JPEG + 0.65 Wire-Flush Share, 16 Deterministic Tasks)",
        fontsize=12.0,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    saved["fig5_pr4826_cache_ablation"] = _save_fig(
        fig, fig_dir, "fig5_pr4826_cache_ablation", rel_base=rel_base, also_png=also_png
    )

    return saved


def build_parser() -> argparse.ArgumentParser:
    """Build CLI parser with repository-relative defaults."""
    ap = argparse.ArgumentParser(
        description=(
            "Credential-free replay of OSWorld 2.1 matched-offline20 episodes: "
            "verifies joins/thresholds/billing, computes exact paired statistics, "
            "and regenerates summary.json + vector SVG figures."
        )
    )
    ap.add_argument(
        "--episodes",
        type=Path,
        default=HERE / "episodes.jsonl",
        help="Path to sanitized episodes.jsonl (default: %(default)s)",
    )
    ap.add_argument(
        "--manifest",
        type=Path,
        default=HERE.parent.parent / "offline20-v21-candidate.json",
        help="Path to frozen 20-task cohort manifest (default: %(default)s)",
    )
    ap.add_argument(
        "--out-json",
        type=Path,
        default=HERE / "summary.json",
        help="Output path for summary.json (default: %(default)s)",
    )
    ap.add_argument(
        "--fig-dir",
        type=Path,
        default=HERE / "figures",
        help="Output directory for SVG figures (default: %(default)s)",
    )
    ap.add_argument(
        "--also-png",
        action="store_true",
        help="Also emit 300-DPI PNG copies beside the default vector SVG figures.",
    )
    return ap


def main() -> None:
    """Run full verification, paired analysis, and deterministic figure generation."""
    args = build_parser().parse_args()

    task_ids, by_arm = verify_and_load_episodes(args.episodes, args.manifest)
    det16_ids = [t for t in task_ids if t not in JUDGE_TASK_IDS]
    report: dict[str, Any] = {
        "schema_version": "osworld21_matched20_replay.v1",
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "episodes_sha256": hashlib.sha256(args.episodes.read_bytes()).hexdigest(),
        "n_tasks": len(task_ids),
        "task_ids": task_ids,
        "deterministic_16_task_ids": det16_ids,
        "arms": {arm: summarize_arm(task_ids, rows) for arm, rows in sorted(by_arm.items())},
        "comparisons": {
            "sonnet55_v2_vs_cc": paired_comparison(
                task_ids,
                by_arm["sonnet55_lop_v2"],
                by_arm["sonnet55_claude_code"],
                "local-operator (v0.118 / PR #4825+#4826)",
                "Claude Code 2.1.337",
            ),
            "sonnet55_ablation_det16": paired_comparison(
                det16_ids,
                by_arm["sonnet55_lop_v2"],
                by_arm["sonnet55_lop_v1"],
                "local-operator (post-#4826)",
                "local-operator (pre-#4826)",
            ),
            "sol62_v2_vs_codex": paired_comparison(
                task_ids,
                by_arm["sol62_lop_v2"],
                by_arm["sol62_codex_cli"],
                "local-operator (v0.118 / PR #4825+#4826)",
                "Codex CLI 0.174.0",
            ),
            "sol62_ablation_det16": paired_comparison(
                det16_ids,
                by_arm["sol62_lop_v2"],
                by_arm["sol62_lop_v1"],
                "local-operator (post-#4826)",
                "local-operator (pre-#4826)",
            ),
        },
    }
    report["figures"] = render_all_figures(
        task_ids,
        by_arm,
        report,
        args.fig_dir,
        rel_base=args.out_json.parent,
        also_png=bool(args.also_png),
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"REPLAY_OK: verified 20/20 join across {len(by_arm)} arms -> {args.out_json}")
    for key in (
        "sonnet55_v2_vs_cc",
        "sol62_v2_vs_codex",
        "sonnet55_ablation_det16",
        "sol62_ablation_det16",
    ):
        c = report["comparisons"][key]
        nt = c["n"]
        print(
            f"  {key:24s} (n={nt:2d}): bin {c['arm_a']['binary_passes']}/{nt} vs "
            f"{c['arm_b']['binary_passes']}/{nt} "
            f"(Δ={100 * c['delta_binary']['mean']:+.1f}pp, "
            f"p={c['delta_binary']['mcnemar_exact_p']:.3f}) | "
            f"part {c['arm_a']['partial_mean']:.3f} vs {c['arm_b']['partial_mean']:.3f} "
            f"(Δ={100 * c['delta_partial']['mean']:+.1f}pp, "
            f"p={c['delta_partial']['wilcoxon_exact_p']:.3f}) | "
            f"usd ${c['arm_a']['total_usd']:.2f} vs ${c['arm_b']['total_usd']:.2f} "
            f"(ratio={c['pooled_cost_ratio']['ratio_a_over_b']:.2f}x, "
            f"p={c['delta_usd']['wilcoxon_exact_p']:.4f}) | "
            f"wipes {c['arm_a']['total_true_prefix_wipes']} vs "
            f"{c['arm_b']['total_true_prefix_wipes']}"
        )


if __name__ == "__main__":
    main()
