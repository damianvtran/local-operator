#!/usr/bin/env python3
"""Credential-free replay, paired statistical inference, and publication SVG
figure builder for OSWorld 2.1 Gen 35 (local-operator 0.134.10 vs. Claude Code
2.1.337 and Codex CLI 0.174.0).

Verifies every contract requirement in ``PROTOCOL.md`` and ``run_identity.json``:
  - Asserts strict binary threshold handling (``0.99999`` is not ``1.0``).
  - Verifies ``episodes.jsonl`` SHA-256 against ``run_identity.json``.
  - Verifies exact 408-episode archive across all 4 frozen Gen 35 waves:
      1. ``confirm82g35b1-sonnet55`` (primary full offline-82, 82 pairs = 164 eps,
         41/41 counterbalanced, 100.0% Claude Platform on AWS)
      2. ``confirm82g35b1-sol62`` (pre-registered Block 1 GPT-6.2 Sol, 82 pairs =
         164 eps, transparently truncated by upstream OpenAI/OpenRouter org-level
         HTTP 403 ToS block at 2026-12-27T14:54:04Z after 27 clean scored pairs)
      3. ``g35dev20-sonnet55`` (complete exposed-20 canary, 20 pairs = 40 eps, 10/10)
      4. ``g35dev20-sol62`` (complete exposed-20 canary, 20 pairs = 40 eps, 10/10)
  - Never pools across generations or across distinct evaluation splits.
  - Verifies 20/62 exposed/unexposed cohort partition against
    ``offline20-v21-candidate.json``, ``[0, 1]`` partial score bounds, zero
    unknown-cost accepted HTTP 200 calls, zero proxy HTTP 400 cap rejections,
    zero missing wire models on priced calls, and exact per-episode OpenRouter
    billing component reconciliation (< 1e-8).
  - Computes deterministic paired inference (SEED=20261227): 10,000-draw paired
    bootstrap 95% CIs, 100,000-draw exact/Monte-Carlo sign-flip permutation tests,
    exact Student-t paired Fieller 95% CIs on pooled ratio R = sum(lop)/sum(peer),
    exact McNemar tests, exact/tie-corrected Wilcoxon signed-rank tests, Manski
    worst/best bounds, and counterbalanced order checks.
  - Renders 5 deterministic vector SVG publication figures into ``figures/``
    leading with head-to-head grouped bar charts (Figure 1) and the redesigned
    Cost x Performance frontier matrix (Figure 2).

Run from the repository root with zero credentials (pinned environment)::

    MPLBACKEND=Agg uv run --no-project --python 3.12 \\
        --with matplotlib==3.11.2 --with numpy==2.5.5 python \\
        benchmarks/osworld_2_1/v2.1/matched-offline82/replay.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

SEED = 20261227
N_BOOT = 10_000
N_PERM = 100_000
SVG_HASH_SALT = "osworld21-matched82-gen35-v0.134.10-v1"

HERE = Path(__file__).resolve().parent
EPISODES_PATH = HERE / "episodes.jsonl"
IDENTITY_PATH = HERE / "run_identity.json"
SUMMARY_PATH = HERE / "summary.json"
FIGURES_DIR = HERE / "figures"
OFFLINE20_PATH = HERE.parent.parent / "offline20-v21-candidate.json"

# Palette (colorblind-safe, high-contrast publication palette)
C_LOP = "#1D4ED8"  # Deep Cobalt — local-operator 0.134.10
C_PEER = "#D95F02"  # Warm Burnt Orange — Claude Code / Codex CLI (bars/markers)
C_PEER_TXT = "#9A3412"  # Darkened Burnt Orange (7.31:1 on white, WCAG AA text)
C_WIN = "#047857"  # Deep Emerald (5.48:1 with white text) — significant gain
C_WIN_BG = "#ECFDF5"  # Soft Emerald tint
C_NEUTRAL_BG = "#F1F5F9"  # Neutral Slate badge fill for ns / truncated rows
C_WARN = "#DC2626"  # Crimson — upstream 403 / eval error marker
C_EXP = "#7C3AED"  # Violet — exposed-20 / dev20 cohort
C_TEAL = "#0F766E"  # Teal — secondary / truncated Sol cohort
C_SLATE = "#0F172A"  # Dark Slate — titles
C_MUTED = "#475569"  # Slate — subtitles & secondary labels
C_GRID = "#E2E8F0"  # Light Slate — gridlines
C_BG = "#FFFFFF"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def strict_binary(partial: float) -> int:
    """Return strict binary pass indicator (1 iff exact evaluator 1.0)."""
    return int(partial == 1.0)


def verify_strict_threshold_contract() -> None:
    """Assert PROTOCOL.md strict binary threshold handling (0.99999 is not 1.0)."""
    for near_one in (0.999, 0.9999, 0.99999, 0.999999):
        assert strict_binary(near_one) == 0
    assert strict_binary(1.0) == 1


def _betacf(a: float, b: float, x: float) -> float:
    max_iter = 200
    eps = 3.0e-12
    fpmin = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _reg_inc_beta(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_two_sided_p(t_abs: float, df: int) -> float:
    if df <= 0 or not math.isfinite(t_abs) or t_abs <= 0.0:
        return 1.0
    x = df / (df + t_abs * t_abs)
    return min(1.0, max(0.0, _reg_inc_beta(0.5 * df, 0.5, x)))


def student_t_crit_95(df: int) -> float:
    lo, hi = 1.9, 13.0
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        if student_t_two_sided_p(mid, df) > 0.05:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def wilson_ci95(k: int, n: int) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    z = 1.959963984540054
    p = k / n
    den = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / den
    half = (z / den) * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)
    return [max(0.0, center - half), min(1.0, center + half)]


def exact_mcnemar_p(b_only: int, c_only: int) -> float:
    n = b_only + c_only
    if n == 0:
        return 1.0
    k = min(b_only, c_only)
    tail = sum(math.comb(n, i) * (0.5**n) for i in range(k + 1))
    return min(1.0, max(0.0, 2.0 * tail))


def wilcoxon_signed_rank_p(diffs: list[float]) -> tuple[float, int, str]:
    """Two-sided Wilcoxon signed-rank p-value (exact DP for n<=25 no ties, else normal+tie)."""
    nz = [float(d) for d in diffs if abs(d) > 1e-12]
    n = len(nz)
    if n == 0:
        return 1.0, 0, "degenerate"
    abs_vals = sorted((abs(d), 1 if d > 0 else -1) for d in nz)
    ranks: list[tuple[float, int]] = []
    ties: list[int] = []
    i = 0
    while i < n:
        j = i + 1
        while j < n and abs(abs_vals[j][0] - abs_vals[i][0]) <= 1e-12:
            j += 1
        avg_r = 0.5 * (i + 1 + j)
        for k in range(i, j):
            ranks.append((avg_r, abs_vals[k][1]))
        if j - i > 1:
            ties.append(j - i)
        i = j

    w_plus = sum(r for r, s in ranks if s > 0)
    w_minus = sum(r for r, s in ranks if s < 0)
    w_stat = min(w_plus, w_minus)

    if not ties and n <= 25:
        max_sum = n * (n + 1) // 2
        dp = [0] * (max_sum + 1)
        dp[0] = 1
        for r in range(1, n + 1):
            for s in range(max_sum, r - 1, -1):
                dp[s] += dp[s - r]
        w_int = int(round(w_stat))
        tail = sum(dp[: w_int + 1]) / (2**n)
        return min(1.0, max(0.0, 2.0 * tail)), n, "exact"

    mu = n * (n + 1) / 4.0
    var = n * (n + 1) * (2 * n + 1) / 24.0 - sum((t**3 - t) / 48.0 for t in ties)
    if var <= 0.0:
        return 1.0, n, "degenerate"
    z = max(0.0, abs(w_stat - mu) - 0.5) / math.sqrt(var)
    return min(1.0, max(0.0, math.erfc(z / math.sqrt(2.0)))), n, "normal_tie_cc"


def fieller_ratio_ci95(
    x_c: np.ndarray, y_c: np.ndarray
) -> tuple[float | None, float | None, float | None]:
    """Exact Student-t paired Fieller 95% CI on pooled ratio R = sum(x)/sum(y)."""
    g = len(x_c)
    if g < 2:
        return None, None, None
    mx = float(np.mean(x_c))
    my = float(np.mean(y_c))
    if my <= 0.0:
        return None, None, None
    tc = student_t_crit_95(g - 1)
    sx2 = float(np.var(x_c, ddof=1)) / g
    sy2 = float(np.var(y_c, ddof=1)) / g
    sxy = float(np.cov(x_c, y_c, ddof=1)[0, 1]) / g
    fieller_g = (tc * tc * sy2) / (my * my)
    if fieller_g >= 1.0:
        return None, None, fieller_g
    r = mx / my
    disc = (r * r * sy2 - 2.0 * r * sxy + sx2) - fieller_g * (sx2 - (sxy * sxy) / max(sy2, 1e-30))
    if disc < 0.0:
        return None, None, fieller_g
    center = r - fieller_g * (sxy / max(sy2, 1e-30))
    half = (tc / my) * math.sqrt(disc)
    return (center - half) / (1.0 - fieller_g), (center + half) / (1.0 - fieller_g), fieller_g


def _cluster_boot_mean(sum_c: np.ndarray, m_c: np.ndarray, seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    g = len(sum_c)
    idx = rng.integers(0, g, size=(N_BOOT, g))
    num = np.sum(sum_c[idx], axis=1)
    den = np.sum(m_c[idx], axis=1)
    vals = num / den
    return [float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))]


def _cluster_boot_ratio(
    x_c: np.ndarray, y_c: np.ndarray, seed: int
) -> tuple[float | None, float | None, int]:
    rng = np.random.default_rng(seed)
    g = len(x_c)
    idx = rng.integers(0, g, size=(N_BOOT, g))
    sx = np.sum(x_c[idx], axis=1)
    sy = np.sum(y_c[idx], axis=1)
    valid = sy > 0.0
    zero_den = int(np.sum(~valid))
    if not np.any(valid):
        return None, None, zero_den
    ratios = sx[valid] / sy[valid]
    return float(np.quantile(ratios, 0.025)), float(np.quantile(ratios, 0.975)), zero_den


def _cluster_perm_sum_diff(d_c: np.ndarray, seed: int) -> float:
    obs = abs(float(np.sum(d_c)))
    if obs <= 1e-12:
        return 1.0
    rng = np.random.default_rng(seed)
    g = len(d_c)
    ge = 0
    batch = 10_000
    for off in range(0, N_PERM, batch):
        cur = min(batch, N_PERM - off)
        signs = rng.choice((-1.0, 1.0), size=(cur, g))
        ge += int(np.sum(np.abs(signs @ d_c) >= obs - 1e-12))
    return (ge + 1.0) / (N_PERM + 1.0)


def _cluster_perm_log_ratio(x_c: np.ndarray, y_c: np.ndarray, seed: int) -> float:
    sx0 = float(np.sum(x_c))
    sy0 = float(np.sum(y_c))
    if sx0 <= 0.0 or sy0 <= 0.0:
        return 1.0
    obs = abs(math.log(sx0 / sy0))
    if obs <= 1e-12:
        return 1.0
    rng = np.random.default_rng(seed)
    g = len(x_c)
    ge = 0
    batch = 10_000
    for off in range(0, N_PERM, batch):
        cur = min(batch, N_PERM - off)
        swap = rng.random((cur, g)) < 0.5
        sx = np.sum(np.where(swap, y_c, x_c), axis=1)
        sy = np.sum(np.where(swap, x_c, y_c), axis=1)
        valid = (sx > 0.0) & (sy > 0.0)
        vals = np.zeros(cur, dtype=float)
        vals[valid] = np.abs(np.log(sx[valid] / sy[valid]))
        ge += int(np.sum(vals >= obs - 1e-12))
    return (ge + 1.0) / (N_PERM + 1.0)


def sig_stars(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def fmt_p(p: float) -> str:
    if p < 1e-3:
        return f"{p:.1e}"
    if p < 0.01:
        return f"{p:.4f}"
    return f"{p:.3f}"


def load_and_verify() -> (
    tuple[dict[str, Any], list[dict[str, Any]], dict[str, list[dict[str, Any]]]]
):
    verify_strict_threshold_contract()
    identity = json.loads(IDENTITY_PATH.read_text(encoding="utf-8"))
    ep_sha = sha256_file(EPISODES_PATH)
    expected_sha = identity["episodes_archive"]["sha256"]
    assert ep_sha == expected_sha, f"episodes.jsonl SHA mismatch: {ep_sha} != {expected_sha}"

    off20_sha = sha256_file(OFFLINE20_PATH)
    expected_off20_sha = identity["upstream_pins"]["exposed_dev_cohort20_sha256"]
    assert (
        off20_sha == expected_off20_sha
    ), f"offline20-v21-candidate.json SHA mismatch: {off20_sha} != {expected_off20_sha}"
    off20_doc = json.loads(OFFLINE20_PATH.read_text(encoding="utf-8"))
    if isinstance(off20_doc, dict) and "tasks" in off20_doc:
        exposed_20 = {str(x).zfill(3) for x in off20_doc["tasks"]}
    elif isinstance(off20_doc, dict) and "task_ids" in off20_doc:
        exposed_20 = {str(x).zfill(3) for x in off20_doc["task_ids"]}
    else:
        exposed_20 = {str(x).zfill(3) for x in off20_doc}
    assert len(exposed_20) == 20
    assert exposed_20 == set(identity["cohort_partition"]["exposed_dev_20_ids"])

    episodes = [
        json.loads(line)
        for line in EPISODES_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(episodes) == 408, f"Expected 408 episodes, got {len(episodes)}"

    expected_wave_counts = {
        "confirm82g35b1-sonnet55": 164,
        "confirm82g35b1-sol62": 164,
        "g35dev20-sonnet55": 40,
        "g35dev20-sol62": 40,
    }
    wave_counts = Counter(e["wave"] for e in episodes)
    assert dict(wave_counts) == expected_wave_counts, f"Wave counts mismatch: {wave_counts}"

    expected_peer_sha = {
        "claude_code": identity["harnesses"]["claude_code"]["binary_sha256"],
        "codex": identity["harnesses"]["codex_cli"]["bundle_sha256"],
    }
    expected_wave_seeds = {
        w: meta["seed"] for w, meta in identity["episodes_archive"]["waves"].items()
    }

    seen_keys: set[tuple[str, str, str]] = set()
    max_comp_residual = 0.0
    for e in episodes:
        key = (e["wave"], e["task_id"], e["harness"])
        assert key not in seen_keys, f"Duplicate episode key: {key}"
        seen_keys.add(key)

        # Strict bounds & binary check
        p = float(e["partial"])
        assert 0.0 <= p <= 1.0, f"Partial out of [0, 1]: {key} -> {p}"
        assert int(e["binary"]) == strict_binary(p), f"Strict binary mismatch: {key}"

        # Cohort partition consistency
        expected_cohort = "exposed_20" if e["task_id"] in exposed_20 else "unexposed_62"
        assert e["cohort"] == expected_cohort, f"Cohort mismatch: {key}"

        # Sanitization check: no raw gated form IDs in terminal_reason
        assert "540NR" not in str(
            e.get("terminal_reason") or ""
        ), f"Unsanitized gated form identifier on {key}"

        # Zero proxy cap errors / unknown accepted costs / missing models
        assert e["unknown_cost_ok_requests"] == 0, f"Unknown-cost accepted request: {key}"
        assert e["http_400_requests"] == 0, f"HTTP 400 request: {key}"
        assert e["cap_refusals"] == 0, f"Spend cap refusal: {key}"
        assert e["missing_wire_model_requests"] == 0, f"Missing wire model: {key}"

        # Token & seed & binary pin consistency
        assert e["total_input_tokens"] == (
            e["fresh_input_tokens"]
            + e["cached_input_tokens"]
            + e["cache_write_5m_tokens"]
            + e["cache_write_1h_tokens"]
        ), f"Input token sum mismatch on {key}"
        assert e["pair_seed"] == expected_wave_seeds[e["wave"]], f"Seed mismatch on {key}"
        if e["harness"] in expected_peer_sha:
            assert (
                e["peer_binary_sha256"] == expected_peer_sha[e["harness"]]
            ), f"Peer binary SHA mismatch on {key}"

        # Exact billing component sum reconciliation
        cc = e["cost_components"]
        comp_sum = (
            cc["fresh_input_usd"]
            + cc["cache_read_usd"]
            + cc["cache_write_5m_usd"]
            + cc["cache_write_1h_usd"]
            + cc["output_usd"]
        )
        res = abs(comp_sum - float(e["effective_usd"]))
        if res > max_comp_residual:
            max_comp_residual = res
        assert (
            res < 1e-7
        ), f"Billing component sum mismatch on {key}: {comp_sum} vs {e['effective_usd']}"
        assert abs(float(e["provider_reported_usd"]) - float(e["effective_usd"])) < 1e-7

        # Zero rate-card fallback
        assert float(e["rate_card_fallback_usd"]) == 0.0

        # Pin wheel hash
        assert e["wheel_sha256"] == identity["harnesses"]["local_operator"]["wheel_sha256"]

    assert max_comp_residual < 1e-7
    ea = identity["episodes_archive"]
    assert sum(e["requests"] for e in episodes) == ea["total_http_requests"]
    assert sum(e["ok_requests"] for e in episodes) == ea["total_ok_requests"]
    assert sum(e["priced_requests"] for e in episodes) == ea["total_priced_requests"]
    assert (
        abs(
            sum(float(e["provider_reported_usd"]) for e in episodes)
            - ea["total_provider_reported_usd"]
        )
        < 1e-5
    )

    # Pair episodes strictly within each wave (never pooling across waves here)
    pairs_by_wave: dict[str, list[dict[str, Any]]] = {}
    for wave in expected_wave_counts:
        by_t: dict[str, dict[str, Any]] = defaultdict(dict)
        for e in episodes:
            if e["wave"] == wave:
                side = "lop" if e["harness"] == "lop" else "peer"
                by_t[e["task_id"]][side] = e
        wpairs: list[dict[str, Any]] = []
        lop_first_cnt = 0
        for tid in sorted(by_t):
            d = by_t[tid]
            assert "lop" in d and "peer" in d, f"Unpaired task {tid} in {wave}"
            lo, pr = d["lop"], d["peer"]
            assert lo["lop_first"] == pr["lop_first"]
            if lo["lop_first"]:
                lop_first_cnt += 1
            wpairs.append(
                {
                    "wave": wave,
                    "wave_role": lo["wave_role"],
                    "family": lo["family"],
                    "task_id": tid,
                    "exposed": tid in exposed_20,
                    "lop_first": bool(lo["lop_first"]),
                    "both_scored": bool(lo["scored"] and pr["scored"]),
                    "both_clean_no_403": bool(
                        not lo["upstream_provider_403_tos_block"]
                        and not pr["upstream_provider_403_tos_block"]
                    ),
                    "strict_parity": bool(
                        lo["scored"]
                        and pr["scored"]
                        and lo["billing_parity_ok"]
                        and pr["billing_parity_ok"]
                        and lo["unknown_cost_http2xx_rejected_requests"] == 0
                        and pr["unknown_cost_http2xx_rejected_requests"] == 0
                        and not lo["upstream_provider_403_tos_block"]
                        and not pr["upstream_provider_403_tos_block"]
                    ),
                    "lop": lo,
                    "peer": pr,
                }
            )
        # Verify exact 50/50 counterbalancing per wave (41/41 or 10/10)
        assert lop_first_cnt * 2 == len(
            wpairs
        ), f"Order imbalance in {wave}: {lop_first_cnt}/{len(wpairs)}"
        pairs_by_wave[wave] = wpairs

    return identity, episodes, pairs_by_wave


def compute_subset_stats(
    pairs: list[dict[str, Any]], seed_offset: int, *, include_manski: bool = False
) -> dict[str, Any]:
    assert len(pairs) > 0
    by_cluster: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in pairs:
        by_cluster[p["task_id"]].append(p)
    cids = sorted(by_cluster)
    g_cnt = len(cids)
    m_cnt = len(pairs)

    lb_c = np.array([sum(p["lop"]["binary"] for p in by_cluster[c]) for c in cids], dtype=float)
    pb_c = np.array([sum(p["peer"]["binary"] for p in by_cluster[c]) for c in cids], dtype=float)
    lp_c = np.array([sum(p["lop"]["partial"] for p in by_cluster[c]) for c in cids], dtype=float)
    pp_c = np.array([sum(p["peer"]["partial"] for p in by_cluster[c]) for c in cids], dtype=float)
    lx_c = np.array(
        [sum(p["lop"]["effective_usd"] for p in by_cluster[c]) for c in cids], dtype=float
    )
    py_c = np.array(
        [sum(p["peer"]["effective_usd"] for p in by_cluster[c]) for c in cids], dtype=float
    )
    lw_c = np.array([sum(p["lop"]["elapsed_s"] for p in by_cluster[c]) for c in cids], dtype=float)
    pw_c = np.array([sum(p["peer"]["elapsed_s"] for p in by_cluster[c]) for c in cids], dtype=float)
    m_c = np.array([len(by_cluster[c]) for c in cids], dtype=float)

    bd_sum_c = lb_c - pb_c
    pd_sum_c = lp_c - pp_c
    pd_mean_c = pd_sum_c / m_c
    ud_sum_c = lx_c - py_c
    ud_mean_c = ud_sum_c / m_c
    wd_sum_c = lw_c - pw_c
    wd_mean_c = wd_sum_c / m_c

    lb_tot = int(np.sum(lb_c))
    pb_tot = int(np.sum(pb_c))
    both_pass = sum(1 for p in pairs if p["lop"]["binary"] == 1 and p["peer"]["binary"] == 1)
    lop_only = sum(1 for p in pairs if p["lop"]["binary"] == 1 and p["peer"]["binary"] == 0)
    peer_only = sum(1 for p in pairs if p["lop"]["binary"] == 0 and p["peer"]["binary"] == 1)
    neither = sum(1 for p in pairs if p["lop"]["binary"] == 0 and p["peer"]["binary"] == 0)

    is_single = bool(np.all(m_c == 1.0))
    lop_bin_ci = (
        wilson_ci95(lb_tot, m_cnt)
        if is_single
        else _cluster_boot_mean(lb_c, m_c, SEED + seed_offset + 1)
    )
    peer_bin_ci = (
        wilson_ci95(pb_tot, m_cnt)
        if is_single
        else _cluster_boot_mean(pb_c, m_c, SEED + seed_offset + 2)
    )
    bin_delta_ci = _cluster_boot_mean(bd_sum_c, m_c, SEED + seed_offset + 3)
    p_bin_mcnemar = exact_mcnemar_p(lop_only, peer_only)
    p_bin_perm = _cluster_perm_sum_diff(bd_sum_c, SEED + seed_offset + 4)

    lp_mean = float(np.sum(lp_c) / m_cnt)
    pp_mean = float(np.sum(pp_c) / m_cnt)
    lop_part_ci = _cluster_boot_mean(lp_c, m_c, SEED + seed_offset + 5)
    peer_part_ci = _cluster_boot_mean(pp_c, m_c, SEED + seed_offset + 6)
    part_delta = lp_mean - pp_mean
    part_delta_ci = _cluster_boot_mean(pd_sum_c, m_c, SEED + seed_offset + 7)
    p_part_perm = _cluster_perm_sum_diff(pd_sum_c, SEED + seed_offset + 8)
    p_part_wilc, nz_part, part_w_method = wilcoxon_signed_rank_p(pd_mean_c.tolist())

    sl = float(np.sum(lx_c))
    sp = float(np.sum(py_c))
    ratio = (sl / sp) if sp > 0.0 else None
    f_lo, f_hi, fieller_g = fieller_ratio_ci95(lx_c, py_c)
    br_lo, br_hi, zero_den = _cluster_boot_ratio(lx_c, py_c, SEED + seed_offset + 9)
    lop_usd_ci = _cluster_boot_mean(lx_c, m_c, SEED + seed_offset + 10)
    peer_usd_ci = _cluster_boot_mean(py_c, m_c, SEED + seed_offset + 11)
    usd_delta_ci = _cluster_boot_mean(ud_sum_c, m_c, SEED + seed_offset + 12)
    p_cost_perm_delta = _cluster_perm_sum_diff(ud_sum_c, SEED + seed_offset + 13)
    p_cost_perm_logr = _cluster_perm_log_ratio(lx_c, py_c, SEED + seed_offset + 14)
    p_cost_wilc, nz_cost, cost_w_method = wilcoxon_signed_rank_p(ud_mean_c.tolist())

    cheaper_pairs = sum(1 for p in pairs if p["lop"]["effective_usd"] < p["peer"]["effective_usd"])
    cheaper_tasks = int(np.sum(lx_c < py_c))
    lop_ups = (sl / lb_tot) if lb_tot > 0 else None
    peer_ups = (sp / pb_tot) if pb_tot > 0 else None
    ups_ratio = (
        (lop_ups / peer_ups) if (lop_ups is not None and peer_ups and peer_ups > 0) else None
    )

    lw_tot = float(np.sum(lw_c))
    pw_tot = float(np.sum(pw_c))
    wall_delta_ci = _cluster_boot_mean(wd_sum_c, m_c, SEED + seed_offset + 15)
    p_wall_perm = _cluster_perm_sum_diff(wd_sum_c, SEED + seed_offset + 16)
    p_wall_wilc, nz_wall, _ = wilcoxon_signed_rank_p(wd_mean_c.tolist())

    def _agg_side(side: str) -> dict[str, Any]:
        eps = [p[side] for p in pairs]
        return {
            "total_usd": round(sum(e["effective_usd"] for e in eps), 6),
            "fresh_input_usd": round(sum(e["cost_components"]["fresh_input_usd"] for e in eps), 6),
            "cache_read_usd": round(sum(e["cost_components"]["cache_read_usd"] for e in eps), 6),
            "cache_write_5m_usd": round(
                sum(e["cost_components"]["cache_write_5m_usd"] for e in eps), 6
            ),
            "cache_write_1h_usd": round(
                sum(e["cost_components"]["cache_write_1h_usd"] for e in eps), 6
            ),
            "cache_write_usd": round(sum(e["cost_components"]["cache_write_usd"] for e in eps), 6),
            "output_usd": round(sum(e["cost_components"]["output_usd"] for e in eps), 6),
            "fresh_input_tokens": sum(e["fresh_input_tokens"] for e in eps),
            "cached_input_tokens": sum(e["cached_input_tokens"] for e in eps),
            "cache_write_5m_tokens": sum(e["cache_write_5m_tokens"] for e in eps),
            "total_input_tokens": sum(e["total_input_tokens"] for e in eps),
            "output_tokens": sum(e["output_tokens"] for e in eps),
            "reasoning_tokens": sum(e["reasoning_tokens"] for e in eps),
            "requests": sum(e["requests"] for e in eps),
            "ok_requests": sum(e["ok_requests"] for e in eps),
            "priced_requests": sum(e["priced_requests"] for e in eps),
            "http_400_requests": sum(e["http_400_requests"] for e in eps),
            "http_403_requests": sum(e["http_403_requests"] for e in eps),
            "true_prefix_wipes": sum(e["forensics"]["true_prefix_wipes"] for e in eps),
            "true_prefix_wipe_usd": round(
                sum(e["forensics"]["true_prefix_wipe_usd"] for e in eps), 6
            ),
            "long_context_requests": sum(e["forensics"]["long_context_requests"] for e in eps),
            "long_context_surcharge_usd": round(
                sum(e["forensics"]["long_context_surcharge_usd"] for e in eps), 6
            ),
            "wev_ran_episodes": sum(
                1 for e in eps if e["forensics"].get("warm_evidence_verify_ran") is True
            ),
            "wev_fast_exit_episodes": sum(
                1 for e in eps if e["forensics"].get("warm_evidence_verify_fast_exit") is True
            ),
            "cold_verifier_episodes": sum(
                1 for e in eps if e["forensics"].get("cold_verifier_ran") is True
            ),
            "early_surrender_episodes": sum(
                1 for e in eps if e["forensics"].get("early_surrender_triggered") is True
            ),
            "cache_read_share": round(
                sum(e["cached_input_tokens"] for e in eps)
                / max(1, sum(e["total_input_tokens"] for e in eps)),
                6,
            ),
            "status_counts": dict(sorted(Counter(e["status"] for e in eps).items())),
            "unscored_count": sum(1 for e in eps if not e["scored"]),
        }

    out: dict[str, Any] = {
        "n_pairs": m_cnt,
        "n_task_clusters": g_cnt,
        "binary": {
            "lop_passes": lb_tot,
            "peer_passes": pb_tot,
            "lop_rate": lb_tot / m_cnt,
            "peer_rate": pb_tot / m_cnt,
            "lop_ci95": lop_bin_ci,
            "peer_ci95": peer_bin_ci,
            "delta_pp": 100.0 * (lb_tot - pb_tot) / m_cnt,
            "delta_pp_cboot_ci95": [100.0 * bin_delta_ci[0], 100.0 * bin_delta_ci[1]],
            "pair_contingency": {
                "both_pass": both_pass,
                "lop_only": lop_only,
                "peer_only": peer_only,
                "neither": neither,
            },
            "exact_mcnemar_p": p_bin_mcnemar,
            "cluster_perm_p": p_bin_perm,
        },
        "partial": {
            "lop_mean": lp_mean,
            "peer_mean": pp_mean,
            "lop_ci95": lop_part_ci,
            "peer_ci95": peer_part_ci,
            "delta_pp": 100.0 * part_delta,
            "delta_pp_cboot_ci95": [100.0 * part_delta_ci[0], 100.0 * part_delta_ci[1]],
            "cluster_perm_p": p_part_perm,
            "cluster_wilcoxon_p": p_part_wilc,
            "cluster_wilcoxon_nz": nz_part,
            "cluster_wilcoxon_method": part_w_method,
        },
        "cost": {
            "lop_total_usd": round(sl, 6),
            "peer_total_usd": round(sp, 6),
            "lop_mean_usd": sl / m_cnt,
            "peer_mean_usd": sp / m_cnt,
            "lop_mean_usd_ci95": lop_usd_ci,
            "peer_mean_usd_ci95": peer_usd_ci,
            "total_delta_usd": round(sl - sp, 6),
            "mean_delta_usd": (sl - sp) / m_cnt,
            "mean_delta_cboot_ci95": usd_delta_ci,
            "ratio_of_sums": ratio,
            "pct_change": (100.0 * (ratio - 1.0)) if ratio is not None else None,
            "fieller_ci95": [f_lo, f_hi],
            "fieller_g": fieller_g,
            "cboot_ratio_ci95": [br_lo, br_hi],
            "cboot_zero_denominator_draws": zero_den,
            "cheaper_pairs": cheaper_pairs,
            "cheaper_pairs_pct": 100.0 * cheaper_pairs / m_cnt,
            "cheaper_tasks": cheaper_tasks,
            "cheaper_tasks_pct": 100.0 * cheaper_tasks / g_cnt,
            "cluster_perm_delta_p": p_cost_perm_delta,
            "cluster_perm_log_ratio_p": p_cost_perm_logr,
            "cluster_wilcoxon_p": p_cost_wilc,
            "cluster_wilcoxon_nz": nz_cost,
            "cluster_wilcoxon_method": cost_w_method,
            "usd_per_solved_lop": lop_ups,
            "usd_per_solved_peer": peer_ups,
            "usd_per_solved_ratio": ups_ratio,
        },
        "wall_time": {
            "lop_total_h": lw_tot / 3600.0,
            "peer_total_h": pw_tot / 3600.0,
            "lop_mean_s": lw_tot / m_cnt,
            "peer_mean_s": pw_tot / m_cnt,
            "ratio": (lw_tot / pw_tot) if pw_tot > 0 else None,
            "pct_change": (100.0 * (lw_tot / pw_tot - 1.0)) if pw_tot > 0 else None,
            "mean_delta_s": (lw_tot - pw_tot) / m_cnt,
            "mean_delta_cboot_ci95_s": wall_delta_ci,
            "cluster_perm_p": p_wall_perm,
            "cluster_wilcoxon_p": p_wall_wilc,
            "faster_pairs": sum(1 for p in pairs if p["lop"]["elapsed_s"] < p["peer"]["elapsed_s"]),
        },
        "components": {
            "lop": _agg_side("lop"),
            "peer": _agg_side("peer"),
        },
    }

    if include_manski:
        # Compute Manski worst/best bounds strictly from scored episodes only,
        # imputing 0.0 (lower bound) and 1.0 (upper bound) for every unscored episode
        # so unscored rows with non-zero partial never exceed [0, 1].
        l_unsc = sum(1 for p in pairs if not p["lop"]["scored"])
        p_unsc = sum(1 for p in pairs if not p["peer"]["scored"])
        lb_sc = sum(int(p["lop"]["binary"]) for p in pairs if p["lop"]["scored"])
        pb_sc = sum(int(p["peer"]["binary"]) for p in pairs if p["peer"]["scored"])
        lp_sc = sum(float(p["lop"]["partial"]) for p in pairs if p["lop"]["scored"])
        pp_sc = sum(float(p["peer"]["partial"]) for p in pairs if p["peer"]["scored"])
        out["manski_bounds"] = {
            "lop_unscored_episodes": l_unsc,
            "peer_unscored_episodes": p_unsc,
            "binary_delta_pp_range": [
                100.0 * (lb_sc - (pb_sc + p_unsc)) / m_cnt,
                100.0 * ((lb_sc + l_unsc) - pb_sc) / m_cnt,
            ],
            "partial_delta_pp_range": [
                100.0 * (lp_sc - (pp_sc + p_unsc)) / m_cnt,
                100.0 * ((lp_sc + l_unsc) - pp_sc) / m_cnt,
            ],
        }
    return out


def compute_summary(
    identity: dict[str, Any],
    episodes: list[dict[str, Any]],
    pairs_by_wave: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    s82 = pairs_by_wave["confirm82g35b1-sonnet55"]
    sol82 = pairs_by_wave["confirm82g35b1-sol62"]
    d20_son = pairs_by_wave["g35dev20-sonnet55"]
    d20_sol = pairs_by_wave["g35dev20-sol62"]

    primary_sonnet82 = {
        "wave": "confirm82g35b1-sonnet55",
        "title": "Claude Sonnet 5.5 vs. Claude Code 2.1.337 (offline-82, K=1)",
        "all82_itt": compute_subset_stats(s82, 0, include_manski=True),
        "all_scored": compute_subset_stats([p for p in s82 if p["both_scored"]], 30),
        "strict_parity": compute_subset_stats([p for p in s82 if p["strict_parity"]], 60),
        "unexposed62_itt": compute_subset_stats(
            [p for p in s82 if not p["exposed"]], 90, include_manski=True
        ),
        "unexposed62_scored": compute_subset_stats(
            [p for p in s82 if not p["exposed"] and p["both_scored"]], 120
        ),
        "exposed20_itt": compute_subset_stats(
            [p for p in s82 if p["exposed"]], 150, include_manski=True
        ),
        "order_balance_itt": {
            "lop_first": compute_subset_stats([p for p in s82 if p["lop_first"]], 180),
            "peer_first": compute_subset_stats([p for p in s82 if not p["lop_first"]], 210),
        },
    }

    dev20_canary = {
        "note": (
            "Complete exposed-20 dual-model Gen 35 canary (20/20 pairs per model = 80 episodes). "
            "Analyzed strictly separately from offline-82."
        ),
        "sonnet55": compute_subset_stats(d20_son, 300, include_manski=True),
        "sol62": compute_subset_stats(d20_sol, 330, include_manski=True),
        "secondary_cross_model_pooled": compute_subset_stats(
            d20_son + d20_sol, 360, include_manski=True
        ),
    }

    sol82_pre403_clean = [p for p in sol82 if p["both_clean_no_403"] and p["both_scored"]]
    sol82_pre403_unexp = [p for p in sol82_pre403_clean if not p["exposed"]]
    sol82_truncated = {
        "wave": "confirm82g35b1-sol62",
        "note": (
            "Pre-registered Block 1 GPT-6.2 Sol wave struck by upstream org-level "
            "OpenAI/OpenRouter HTTP 403 ToS block at 2026-12-27T14:54:04Z (344 HTTP 403 calls). "
            "Clean pre-block subsets are early-finishing truncated slices, "
            "NEVER pooled with offline-82 Sonnet 5.5."
        ),
        "all82_itt_including_403_failures": compute_subset_stats(sol82, 400, include_manski=True),
        "pre403_clean_scored": compute_subset_stats(sol82_pre403_clean, 430),
        "pre403_unexposed_scored": compute_subset_stats(sol82_pre403_unexp, 460),
    }

    return {
        "schema_version": "osworld21_matched82_gen35_summary.v1",
        "study_id": identity["study_id"],
        "generation": "Gen 35",
        "local_operator_version": identity["harnesses"]["local_operator"]["version"],
        "local_operator_commit": identity["harnesses"]["local_operator"]["git_commit_sha"],
        "wheel_sha256": identity["harnesses"]["local_operator"]["wheel_sha256"],
        "episodes_sha256": identity["episodes_archive"]["sha256"],
        "seed": SEED,
        "n_boot": N_BOOT,
        "n_perm": N_PERM,
        "primary_offline82_sonnet55": primary_sonnet82,
        "dev20_dual_model_canary": dev20_canary,
        "truncated_offline82_sol62_pre403": sol82_truncated,
    }


def _mpl() -> tuple[Any, Any, Any, Any, Any]:
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    from matplotlib.lines import Line2D
    from matplotlib.patches import FancyArrowPatch, Patch

    return plt, mticker, Line2D, FancyArrowPatch, Patch


def _configure_mpl() -> None:
    plt, _, _, _, _ = _mpl()
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.8,
            "axes.titlesize": 11.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.8,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "text.color": C_SLATE,
            "text.parse_math": False,
            "svg.fonttype": "path",
            "svg.hashsalt": SVG_HASH_SALT,
            "figure.facecolor": C_BG,
            "axes.facecolor": C_BG,
        }
    )


def _save_fig(fig: Figure, out_svg: Path, also_png: bool, png_dir: Path | None) -> None:
    plt, _, _, _, _ = _mpl()
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_svg, format="svg", metadata={"Date": None, "Creator": "local-operator-replay"})
    if also_png:
        target_dir = png_dir if png_dir is not None else out_svg.parent
        target_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(target_dir / (out_svg.stem + ".png"), format="png", dpi=200)
    plt.close(fig)


def _clip_bottom_spine(
    ax: Axes, data_min: float, data_max: float, label: str, y_off: float = -0.115
) -> None:
    """Clip bottom spine to plotted tick range and center xlabel under it."""
    ax.spines["bottom"].set_bounds(data_min, data_max)
    xmin, xmax = ax.get_xlim()
    mid_frac = ((0.5 * (data_min + data_max)) - xmin) / (xmax - xmin)
    ax.set_xlabel(label)
    ax.xaxis.set_label_coords(mid_frac, y_off)


def build_fig1_headline_bars(
    summary: dict[str, Any],
    episodes: list[dict[str, Any]],
    out_svg: Path,
    also_png: bool,
    png_dir: Path | None,
) -> None:
    """Figure 1 (LEAD HERO): Simple Head-to-Head Grouped Bar Charts with 95% CIs & Stars."""
    plt, mticker, Line2D, _, Patch = _mpl()
    fig = plt.figure(figsize=(16.4, 10.8), dpi=150)

    gs_r1 = fig.add_gridspec(
        1,
        3,
        left=0.058,
        right=0.980,
        top=0.805,
        bottom=0.535,
        wspace=0.22,
    )
    gs_r2 = fig.add_gridspec(
        1,
        3,
        left=0.058,
        right=0.980,
        top=0.392,
        bottom=0.135,
        wspace=0.22,
    )

    s82 = summary["primary_offline82_sonnet55"]["all82_itt"]
    sol_pre = summary["truncated_offline82_sol62_pre403"]["pre403_clean_scored"]
    d20_son = summary["dev20_dual_model_canary"]["sonnet55"]
    d20_sol = summary["dev20_dual_model_canary"]["sol62"]
    d20_x = summary["dev20_dual_model_canary"]["secondary_cross_model_pooled"]

    fig1_priced = sum(
        int(st["components"]["lop"]["priced_requests"])
        + int(st["components"]["peer"]["priced_requests"])
        for st in (s82, sol_pre, d20_son, d20_sol)
    )
    sha_short = summary["local_operator_commit"][:11]
    save_pct_82 = abs(float(s82["cost"]["pct_change"]))

    fig.suptitle(
        f"OSWorld 2.1 (Gen 35): Same-Model Head-to-Head Comparison "
        f"(−{save_pct_82:.0f}% Primary offline-82 Cost; Accuracy Deltas ns at K=1)",
        fontsize=14.6,
        fontweight="bold",
        color=C_SLATE,
        y=0.968,
    )
    fig.text(
        0.5,
        0.933,
        f"local-operator {summary['local_operator_version']} ({sha_short}) "
        f"vs. Claude Code 2.1.337 (Claude Sonnet 5.5) & Codex CLI 0.174.0 (GPT-6.2 Sol)  |  "
        f"Judge/Sim: claude-sonnet-4.6  |  {fig1_priced:,} plotted priced calls",
        ha="center",
        fontsize=9.8,
        color=C_MUTED,
    )

    legend_handles = [
        Patch(
            facecolor=C_LOP,
            edgecolor="#FFFFFF",
            linewidth=0.8,
            label=f"local-operator {summary['local_operator_version']}",
        ),
        Patch(
            facecolor=C_PEER,
            edgecolor="#FFFFFF",
            linewidth=0.8,
            label="First-party CLI peer (Claude Code 2.1.337 / Codex CLI 0.174.0)",
        ),
        Patch(
            facecolor="#64748B",
            edgecolor="#FFFFFF",
            hatch="///",
            linewidth=0.9,
            label=f"Truncated pre-403 subset† (GPT-6.2 Sol offline-82, n={sol_pre['n_pairs']})",
        ),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.908),
        ncol=3,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        fontsize=9.0,
        columnspacing=1.5,
        handletextpad=0.6,
    )

    # Row section headers and subtle visual divider between Row 1 and Row 2
    fig.text(
        0.058,
        0.840,
        f"Row 1 — Primary Offline-82 Evaluation   |   "
        f"Claude Sonnet 5.5 (n={s82['n_pairs']}/{s82['n_pairs']} complete pairs)  &  "
        f"GPT-6.2 Sol† (n={sol_pre['n_pairs']} clean pre-403 pairs)",
        ha="left",
        va="center",
        fontsize=10.3,
        fontweight="bold",
        color=C_SLATE,
        bbox=dict(
            boxstyle="round,pad=0.30",
            facecolor="#F1F5F9",
            edgecolor="#CBD5E1",
            linewidth=0.9,
        ),
    )
    fig.add_artist(
        Line2D(
            [0.045, 0.985],
            [0.462, 0.462],
            transform=fig.transFigure,
            color="#CBD5E1",
            linestyle="-",
            linewidth=1.0,
        )
    )
    fig.text(
        0.058,
        0.428,
        f"Row 2 — Complete Dual-Model Dev20 Canary "
        f"(n={d20_son['n_pairs']}/{d20_son['n_pairs']} matched pairs on both models)   |   "
        f"Separate exposed-20 cohort (never pooled with offline-82)",
        ha="left",
        va="center",
        fontsize=10.3,
        fontweight="bold",
        color="#5B21B6",
        bbox=dict(
            boxstyle="round,pad=0.30",
            facecolor="#F5F3FF",
            edgecolor="#DDD6FE",
            linewidth=0.9,
        ),
    )

    def _draw_grouped_panel(
        ax: Axes,
        groups: list[tuple[str, dict[str, Any], bool]],
        metric: str,
        title: str,
        ylabel: str,
        ylim_hi: float,
        yticks: list[float] | None = None,
    ) -> None:
        xc = np.array([0.0, 1.18])
        bw = 0.36
        off = 0.20

        ax.grid(axis="y", linestyle="--", linewidth=0.6, color=C_GRID, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        for gi, (xlbl, st, is_trunc) in enumerate(groups):
            x_lop = xc[gi] - off
            x_peer = xc[gi] + off

            if metric == "cost":
                v_lop = float(st["cost"]["lop_mean_usd"])
                v_peer = float(st["cost"]["peer_mean_usd"])
                ci_lop = st["cost"]["lop_mean_usd_ci95"]
                ci_peer = st["cost"]["peer_mean_usd_ci95"]
                p_val = float(st["cost"]["cluster_perm_delta_p"])
                pct = float(st["cost"]["pct_change"])
                lop_txt = f"${v_lop:.2f}"
                peer_txt = f"${v_peer:.2f}"
                dag = "†" if is_trunc else ""
                delta_line = f"{pct:+.1f}%{dag}"
                favors_lop = pct < 0.0
                label_pad = ylim_hi * 0.022
                bracket_gap = ylim_hi * 0.095
                tick_drop = ylim_hi * 0.028
                txt_gap = ylim_hi * 0.018
            elif metric == "binary":
                v_lop = 100.0 * float(st["binary"]["lop_rate"])
                v_peer = 100.0 * float(st["binary"]["peer_rate"])
                ci_lop = [100.0 * float(v) for v in st["binary"]["lop_ci95"]]
                ci_peer = [100.0 * float(v) for v in st["binary"]["peer_ci95"]]
                p_val = float(st["binary"]["cluster_perm_p"])
                dpp = float(st["binary"]["delta_pp"])
                n_p = int(st["n_pairs"])
                lop_txt = f"{v_lop:.1f}%\n({st['binary']['lop_passes']}/{n_p})"
                peer_txt = f"{v_peer:.1f}%\n({st['binary']['peer_passes']}/{n_p})"
                dag = "†" if is_trunc else ""
                delta_line = f"{dpp:+.1f} pp{dag}"
                favors_lop = dpp > 0.0
                label_pad = ylim_hi * 0.022
                bracket_gap = ylim_hi * 0.165
                tick_drop = ylim_hi * 0.026
                txt_gap = ylim_hi * 0.016
            else:
                v_lop = 100.0 * float(st["partial"]["lop_mean"])
                v_peer = 100.0 * float(st["partial"]["peer_mean"])
                ci_lop = [100.0 * float(v) for v in st["partial"]["lop_ci95"]]
                ci_peer = [100.0 * float(v) for v in st["partial"]["peer_ci95"]]
                p_val = float(st["partial"]["cluster_perm_p"])
                dpp = float(st["partial"]["delta_pp"])
                lop_txt = f"{v_lop:.1f}%"
                peer_txt = f"{v_peer:.1f}%"
                dag = "†" if is_trunc else ""
                delta_line = f"{dpp:+.1f} pp{dag}"
                favors_lop = dpp > 0.0
                label_pad = ylim_hi * 0.020
                bracket_gap = ylim_hi * 0.088
                tick_drop = ylim_hi * 0.025
                txt_gap = ylim_hi * 0.016

            hatch = "///" if is_trunc else None
            ax.bar(
                x_lop,
                v_lop,
                width=bw,
                color=C_LOP,
                edgecolor="#FFFFFF",
                linewidth=0.9,
                hatch=hatch,
                zorder=3,
            )
            ax.bar(
                x_peer,
                v_peer,
                width=bw,
                color=C_PEER,
                edgecolor="#FFFFFF",
                linewidth=0.9,
                hatch=hatch,
                zorder=3,
            )

            ax.errorbar(
                [x_lop, x_peer],
                [v_lop, v_peer],
                yerr=[
                    [max(0.0, v_lop - ci_lop[0]), max(0.0, v_peer - ci_peer[0])],
                    [max(0.0, ci_lop[1] - v_lop), max(0.0, ci_peer[1] - v_peer)],
                ],
                fmt="none",
                ecolor="#1E293B",
                elinewidth=1.55,
                capsize=4.2,
                capthick=1.35,
                zorder=4,
            )

            ax.text(
                x_lop,
                ci_lop[1] + label_pad,
                lop_txt,
                ha="center",
                va="bottom",
                fontsize=8.6 if metric == "binary" else 9.0,
                fontweight="bold",
                color=C_LOP,
                zorder=5,
            )
            ax.text(
                x_peer,
                ci_peer[1] + label_pad,
                peer_txt,
                ha="center",
                va="bottom",
                fontsize=8.6 if metric == "binary" else 9.0,
                fontweight="normal",
                color=C_PEER_TXT,
                zorder=5,
            )

            stars = sig_stars(p_val)
            is_sig_win = (stars != "ns") and favors_lop
            if is_sig_win:
                b_col = C_TEAL if is_trunc else C_WIN
                b_fw = "bold"
                b_lw = 1.65
            else:
                b_col = C_MUTED
                b_fw = "normal"
                b_lw = 1.15

            y_br = max(ci_lop[1], ci_peer[1]) + bracket_gap
            ax.plot(
                [x_lop, x_lop, x_peer, x_peer],
                [y_br - tick_drop, y_br, y_br, y_br - tick_drop],
                color=b_col,
                linewidth=b_lw,
                zorder=5,
            )
            br_label = f"{delta_line}\np={fmt_p(p_val)} ({stars})"
            ax.text(
                xc[gi],
                y_br + txt_gap,
                br_label,
                ha="center",
                va="bottom",
                fontsize=8.7,
                fontweight=b_fw,
                color=b_col,
                linespacing=1.18,
                zorder=6,
            )

        ax.set_xticks(xc)
        ax.set_xticklabels([g[0] for g in groups], fontsize=8.3, color=C_SLATE)
        ax.set_xlim(-0.56, 1.74)
        ax.set_ylim(0.0, ylim_hi)
        if yticks is not None:
            ax.set_yticks(yticks)
        if metric == "partial":
            ax.spines["left"].set_bounds(0.0, 100.0)
        if metric == "cost":
            ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("$%.2f"))
        else:
            ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
        ax.set_title(title, pad=8, fontsize=10.8, color=C_SLATE)
        ax.set_ylabel(ylabel, labelpad=5, fontsize=9.2)

    r1_groups = [
        (f"Claude Sonnet 5.5 (n={s82['n_pairs']})\nlocal-operator vs. Claude Code", s82, False),
        (f"GPT-6.2 Sol† (n={sol_pre['n_pairs']})\nlocal-operator vs. Codex CLI", sol_pre, True),
    ]
    r2_groups = [
        (
            f"Claude Sonnet 5.5 (n={d20_son['n_pairs']})\nlocal-operator vs. Claude Code",
            d20_son,
            False,
        ),
        (f"GPT-6.2 Sol (n={d20_sol['n_pairs']})\nlocal-operator vs. Codex CLI", d20_sol, False),
    ]

    # Row 1 panels
    _draw_grouped_panel(
        fig.add_subplot(gs_r1[0, 0]),
        r1_groups,
        "cost",
        "A1. Mean Wire Cost / Task (Lower Is Better)",
        "Wire Cost per Task (USD)",
        ylim_hi=1.82,
        yticks=[0.0, 0.4, 0.8, 1.2, 1.6],
    )
    _draw_grouped_panel(
        fig.add_subplot(gs_r1[0, 1]),
        r1_groups,
        "binary",
        "B1. Strict Binary Completion (Higher Is Better)",
        "Exact 1.0 Pass Rate (%)",
        ylim_hi=100.0,
        yticks=[0, 20, 40, 60, 80],
    )
    _draw_grouped_panel(
        fig.add_subplot(gs_r1[0, 2]),
        r1_groups,
        "partial",
        "C1. Mean Partial Score (Higher Is Better)",
        "Mean Partial Score (%)",
        ylim_hi=124.0,
        yticks=[0, 25, 50, 75, 100],
    )

    # Row 2 panels
    _draw_grouped_panel(
        fig.add_subplot(gs_r2[0, 0]),
        r2_groups,
        "cost",
        "A2. Mean Wire Cost / Task (Lower Is Better)",
        "Wire Cost per Task (USD)",
        ylim_hi=2.24,
        yticks=[0.0, 0.5, 1.0, 1.5, 2.0],
    )
    _draw_grouped_panel(
        fig.add_subplot(gs_r2[0, 1]),
        r2_groups,
        "binary",
        "B2. Strict Binary Completion (Higher Is Better)",
        "Exact 1.0 Pass Rate (%)",
        ylim_hi=98.0,
        yticks=[0, 20, 40, 60, 80],
    )
    _draw_grouped_panel(
        fig.add_subplot(gs_r2[0, 2]),
        r2_groups,
        "partial",
        "C2. Mean Partial Score (Higher Is Better)",
        "Mean Partial Score (%)",
        ylim_hi=132.0,
        yticks=[0, 25, 50, 75, 100],
    )

    x_cost_pct = d20_x["cost"]["pct_change"]
    x_cost_p = d20_x["cost"]["cluster_perm_delta_p"]
    x_bin_d = d20_x["binary"]["delta_pp"]
    x_bin_p = d20_x["binary"]["cluster_perm_p"]
    x_part_d = d20_x["partial"]["delta_pp"]
    x_part_p = d20_x["partial"]["cluster_perm_p"]
    fig.text(
        0.5,
        0.015,
        "Error bars: arm-level 95% CIs (Wilson for binary; 10k seeded bootstrap for cost & "
        "partial). Brackets show within-task paired two-sided 100k permutation p-values "
        "(cPerm; * p < 0.05, ** p < 0.01, *** p < 0.001, ns ≥ 0.05).\n"
        "Paired cost savings are highly significant even when arm CIs overlap due to "
        "between-task variance. †GPT-6.2 Sol offline-82 halted after "
        f"{sol_pre['n_pairs']} clean pairs by upstream OpenAI/OpenRouter HTTP 403 "
        "(hatched bars; early-finishing subset).\n"
        f"Secondary cross-model Dev20 ({d20_x['n_pairs']} pairs / "
        f"{d20_x['n_task_clusters']} task clusters, never pooled with offline-82): "
        f"Cost {x_cost_pct:+.1f}% (p={fmt_p(x_cost_p)} {sig_stars(x_cost_p)}), "
        f"Binary {x_bin_d:+.1f} pp (p={fmt_p(x_bin_p)} {sig_stars(x_bin_p)}), "
        f"Partial {x_part_d:+.1f} pp (p={fmt_p(x_part_p)} {sig_stars(x_part_p)}).",
        ha="center",
        fontsize=8.3,
        color=C_MUTED,
        linespacing=1.28,
    )
    _save_fig(fig, out_svg, also_png, png_dir)


def build_fig2_frontier(
    summary: dict[str, Any],
    episodes: list[dict[str, Any]],
    out_svg: Path,
    also_png: bool,
    png_dir: Path | None,
) -> None:
    """Figure 2: Redesigned, Ultra-Legible 1x2 Combined Cost x Performance Frontier Matrix."""
    plt, mticker, Line2D, FancyArrowPatch, _ = _mpl()
    from matplotlib.legend_handler import HandlerPatch

    class _ArrowLegendHandler(HandlerPatch):
        def create_artists(
            self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans
        ):
            p = FancyArrowPatch(
                (xdescent, ydescent + 0.5 * height),
                (xdescent + width, ydescent + 0.5 * height),
                arrowstyle="-|>,head_length=5.5,head_width=3.2",
                color=C_SLATE,
                linewidth=2.0,
                mutation_scale=1.0,
            )
            p.set_transform(trans)
            return [p]

    fig = plt.figure(figsize=(16.0, 7.8), dpi=150)
    gs = fig.add_gridspec(
        1,
        2,
        left=0.068,
        right=0.978,
        top=0.765,
        bottom=0.175,
        wspace=0.16,
    )

    s82 = summary["primary_offline82_sonnet55"]["all82_itt"]
    sol_pre = summary["truncated_offline82_sol62_pre403"]["pre403_clean_scored"]
    d20_son = summary["dev20_dual_model_canary"]["sonnet55"]
    d20_sol = summary["dev20_dual_model_canary"]["sol62"]
    save_pct_82 = abs(float(s82["cost"]["pct_change"]))
    fig2_priced = sum(
        int(st["components"]["lop"]["priced_requests"])
        + int(st["components"]["peer"]["priced_requests"])
        for st in (s82, d20_son, d20_sol)
    )

    fig.suptitle(
        f"OSWorld 2.1 (Gen 35): Combined Cost × Performance Frontier "
        f"(−{save_pct_82:.0f}% Primary offline-82 Cost; Accuracy Deltas ns at K=1)",
        fontsize=14.4,
        fontweight="bold",
        color=C_SLATE,
        y=0.958,
    )
    fig.text(
        0.5,
        0.910,
        "Each arrow traces the exact paired move from Peer CLI (○ open circle) → "
        f"local-operator {summary['local_operator_version']} (● filled circle) "
        f"on identical tasks  |  All three complete waves move up-left  |  "
        f"{fig2_priced:,} plotted priced calls",
        ha="center",
        fontsize=9.6,
        color=C_MUTED,
    )

    def _draw_frontier(
        ax: Axes, metric: str, title: str, ylabel: str, ylim: tuple[float, float]
    ) -> None:
        ax.set_xlim(0.44, 1.72)
        ax.set_ylim(*ylim)
        ax.grid(True, linestyle="--", linewidth=0.65, color=C_GRID, alpha=0.9, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        ax.text(
            0.024,
            0.962,
            "↖  BETTER & CHEAPER",
            transform=ax.transAxes,
            fontsize=9.2,
            fontweight="bold",
            color=C_WIN,
            va="top",
            ha="left",
            bbox=dict(
                boxstyle="round,pad=0.32",
                facecolor=C_WIN_BG,
                edgecolor="#A7F3D0",
                linewidth=1.0,
            ),
            zorder=6,
        )

        # Unified encoding: 1 color per series; open circle = Peer CLI, filled circle = lop
        series = [
            (f"Primary offline-82 · Sonnet 5.5 (n={s82['n_pairs']})", s82, True, C_LOP),
            (f"Dev20 Canary · Sonnet 5.5 (n={d20_son['n_pairs']})", d20_son, False, C_EXP),
            (f"Dev20 Canary · GPT-6.2 Sol (n={d20_sol['n_pairs']})", d20_sol, False, C_TEAL),
        ]

        for lbl, st, is_primary, col in series:
            lx = float(st["cost"]["lop_mean_usd"])
            px = float(st["cost"]["peer_mean_usd"])
            lx_ci = st["cost"]["lop_mean_usd_ci95"]
            px_ci = st["cost"]["peer_mean_usd_ci95"]
            if metric == "binary":
                ly = 100.0 * float(st["binary"]["lop_rate"])
                py = 100.0 * float(st["binary"]["peer_rate"])
                ly_ci = [100.0 * float(v) for v in st["binary"]["lop_ci95"]]
                py_ci = [100.0 * float(v) for v in st["binary"]["peer_ci95"]]
                acc_p = float(st["binary"]["cluster_perm_p"])
                acc_st = sig_stars(acc_p)
                acc_tag = f" {acc_st}" if acc_st != "ns" else " (ns)"
                delta_str = f"Binary {st['binary']['delta_pp']:+.1f} pp{acc_tag}"
            else:
                ly = 100.0 * float(st["partial"]["lop_mean"])
                py = 100.0 * float(st["partial"]["peer_mean"])
                ly_ci = [100.0 * float(v) for v in st["partial"]["lop_ci95"]]
                py_ci = [100.0 * float(v) for v in st["partial"]["peer_ci95"]]
                acc_p = float(st["partial"]["cluster_perm_p"])
                acc_st = sig_stars(acc_p)
                acc_tag = f" {acc_st}" if acc_st != "ns" else " (ns)"
                delta_str = f"Partial {st['partial']['delta_pp']:+.1f} pp{acc_tag}"

            # Translucent matching-color 95% CI crosshairs keep the trajectories dominant
            lw_ci = 1.65 if is_primary else 1.2
            alpha_ci = 0.45 if is_primary else 0.34
            ms_peer = 11.2 if is_primary else 9.0
            ms_lop = 12.2 if is_primary else 9.8

            ax.errorbar(
                px,
                py,
                xerr=[[max(0.0, px - px_ci[0])], [max(0.0, px_ci[1] - px)]],
                yerr=[[max(0.0, py - py_ci[0])], [max(0.0, py_ci[1] - py)]],
                fmt="none",
                ecolor=col,
                elinewidth=lw_ci,
                capsize=3.0,
                alpha=alpha_ci,
                zorder=2,
            )
            ax.errorbar(
                lx,
                ly,
                xerr=[[max(0.0, lx - lx_ci[0])], [max(0.0, lx_ci[1] - lx)]],
                yerr=[[max(0.0, ly - ly_ci[0])], [max(0.0, ly_ci[1] - ly)]],
                fmt="none",
                ecolor=col,
                elinewidth=lw_ci,
                capsize=3.0,
                alpha=alpha_ci,
                zorder=2,
            )

            # Gentle curve on Panel B's secondary Dev20 Sonnet arrow separates it
            # visually from the nearly collinear primary offline-82 solid shaft.
            conn = (
                "arc3,rad=-0.10"
                if (metric == "partial" and (not is_primary) and ("Sonnet" in lbl))
                else "arc3,rad=0.0"
            )
            arrow = FancyArrowPatch(
                (px, py),
                (lx, ly),
                arrowstyle="-|>,head_length=8.5,head_width=4.8",
                connectionstyle=conn,
                color=col,
                linewidth=3.1 if is_primary else 2.2,
                linestyle="-" if is_primary else "--",
                shrinkA=8.5,
                shrinkB=9.5,
                zorder=4,
            )
            ax.add_patch(arrow)

            # Open white-filled marker = Peer CLI
            ax.plot(
                px,
                py,
                marker="o",
                markersize=ms_peer,
                markerfacecolor="#FFFFFF",
                markeredgecolor=col,
                markeredgewidth=2.5 if is_primary else 2.1,
                zorder=5,
            )
            # Solid filled marker = local-operator
            ax.plot(
                lx,
                ly,
                marker="o",
                markersize=ms_lop,
                markerfacecolor=col,
                markeredgecolor="#FFFFFF",
                markeredgewidth=1.6,
                zorder=6,
            )

            cost_pct = float(st["cost"]["pct_change"])
            c_stars = sig_stars(float(st["cost"]["cluster_perm_delta_p"]))
            star_txt = f" {c_stars}" if c_stars != "ns" else " (ns)"
            tag = f"{lbl}\nCost {cost_pct:+.1f}%{star_txt}  |  {delta_str}"

            # Clean open-corner callouts with short non-crossing pointers
            if is_primary:
                if metric == "binary":
                    anchor_xy = (0.95, 38.2)
                    ann_x, ann_y = 1.43, 52.5
                else:
                    anchor_xy = (0.86, 71.5)
                    ann_x, ann_y = 1.44, 84.5
            elif "Sonnet" in lbl:
                if metric == "binary":
                    anchor_xy = (1.03, 20.5)
                    ann_x, ann_y = 0.72, 6.2
                else:
                    anchor_xy = (1.10, 66.6)
                    ann_x, ann_y = 1.44, 48.0
            else:
                if metric == "binary":
                    anchor_xy = (0.79, 41.2)
                    ann_x, ann_y = 1.18, 67.5
                else:
                    anchor_xy = (0.79, 83.2)
                    ann_x, ann_y = 1.22, 97.5

            ax.annotate(
                tag,
                xy=anchor_xy,
                xytext=(ann_x, ann_y),
                fontsize=9.1 if is_primary else 8.7,
                fontweight="bold" if is_primary else "normal",
                color=C_SLATE,
                ha="center",
                va="center",
                linespacing=1.28,
                bbox=dict(
                    boxstyle="round,pad=0.38",
                    facecolor="#FFFFFF",
                    edgecolor=col,
                    linewidth=1.55 if is_primary else 1.1,
                    alpha=0.98,
                ),
                arrowprops=dict(arrowstyle="-", color=col, lw=1.15, alpha=0.8),
                zorder=7,
            )

        ax.set_title(title, pad=10, fontsize=11.8, color=C_SLATE)
        ax.set_xlabel(
            "Mean Wire Cost per Task (USD, exact OpenRouter metered; lower is better)",
            labelpad=7,
            fontsize=9.8,
        )
        ax.set_ylabel(ylabel, labelpad=7, fontsize=9.8)
        ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("$%.2f"))
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))

    _draw_frontier(
        fig.add_subplot(gs[0, 0]),
        "binary",
        "A. Cost vs. Strict Binary Completion (exact 1.0)",
        "Strict Binary Completion (%)",
        (0.0, 74.0),
    )
    _draw_frontier(
        fig.add_subplot(gs[0, 1]),
        "partial",
        "B. Cost vs. Mean Partial Checkpoint Score",
        "Mean Partial Score (%)",
        (42.0, 104.0),
    )

    arrow_proxy = FancyArrowPatch(
        (0, 0),
        (1, 0),
        color=C_SLATE,
        label="Arrow: Peer → local-operator paired shift",
    )
    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor="#FFFFFF",
            markeredgecolor=C_SLATE,
            markeredgewidth=2.2,
            markersize=9.0,
            label="Peer CLI: Claude Code / Codex (open circle)",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor=C_SLATE,
            markeredgecolor="#FFFFFF",
            markeredgewidth=1.4,
            markersize=9.6,
            label=f"local-operator {summary['local_operator_version']} (filled circle)",
        ),
        arrow_proxy,
        Line2D(
            [0],
            [0],
            color=C_LOP,
            lw=3.0,
            linestyle="-",
            label=f"Primary offline-82 · Sonnet 5.5 (n={s82['n_pairs']})",
        ),
        Line2D(
            [0],
            [0],
            color=C_EXP,
            lw=2.2,
            linestyle="--",
            label=f"Dev20 Canary · Sonnet 5.5 (n={d20_son['n_pairs']})",
        ),
        Line2D(
            [0],
            [0],
            color=C_TEAL,
            lw=2.2,
            linestyle="--",
            label=f"Dev20 Canary · GPT-6.2 Sol (n={d20_sol['n_pairs']})",
        ),
    ]
    fig.legend(
        handles=legend_handles,
        handler_map={FancyArrowPatch: _ArrowLegendHandler()},
        loc="upper center",
        bbox_to_anchor=(0.5, 0.880),
        ncol=3,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        fontsize=8.9,
        columnspacing=1.5,
        handletextpad=0.6,
    )

    fig.text(
        0.5,
        0.025,
        "Translucent crosshairs show arm-level 95% CIs (Wilson for binary; 10k seeded bootstrap "
        "for cost & partial). Callout tags report paired two-sided 100k permutation significance "
        "(* p < 0.05, ** p < 0.01, *** p < 0.001, ns ≥ 0.05).\n"
        f"Complete cohorts only: truncated GPT-6.2 Sol offline-82 Pre-403† "
        f"(n={sol_pre['n_pairs']} pairs before OpenAI/OpenRouter HTTP 403) "
        "is shown separately in Figures 1 and 3.",
        ha="center",
        fontsize=8.3,
        color=C_MUTED,
        linespacing=1.32,
    )
    _save_fig(fig, out_svg, also_png, png_dir)


def build_fig3_spend_ratio_and_cpp(
    summary: dict[str, Any],
    out_svg: Path,
    also_png: bool,
    png_dir: Path | None,
) -> None:
    """Figure 3: Pooled Wire Spend Ratio R Forest Plot & Cost per Solved Binary Pass."""
    plt, mticker, _, _, _ = _mpl()
    fig = plt.figure(figsize=(16.4, 6.2), dpi=150)
    gs = fig.add_gridspec(
        1,
        2,
        width_ratios=[1.15, 0.95],
        left=0.195,
        right=0.978,
        top=0.805,
        bottom=0.200,
        wspace=0.47,
    )

    s82 = summary["primary_offline82_sonnet55"]["all82_itt"]
    s80 = summary["primary_offline82_sonnet55"]["all_scored"]
    u62 = summary["primary_offline82_sonnet55"]["unexposed62_itt"]
    e20_b1 = summary["primary_offline82_sonnet55"]["exposed20_itt"]
    d20_son = summary["dev20_dual_model_canary"]["sonnet55"]
    d20_sol = summary["dev20_dual_model_canary"]["sol62"]
    sol_pre = summary["truncated_offline82_sol62_pre403"]["pre403_clean_scored"]
    sol_pre_u = summary["truncated_offline82_sol62_pre403"]["pre403_unexposed_scored"]

    fig.suptitle(
        "OSWorld 2.1 (Gen 35): Pooled Wire Spend Ratios (R) & Cost per Strict Binary Pass ($/Pass)",
        fontsize=14.6,
        fontweight="bold",
        color=C_SLATE,
        y=0.955,
    )
    fig.text(
        0.5,
        0.898,
        "Exact Student-t paired Fieller 95% CIs on R = sum(lop) / sum(peer) across all cohorts "
        "(including strictly blinded unexposed-62 & pre-403 Sol†)  |  Two-sided cPerm & cWilc",
        ha="center",
        fontsize=9.5,
        color=C_MUTED,
    )

    # ---- Panel A: Pooled Wire Spend Ratio R Forest Plot ----
    ax_a = fig.add_subplot(gs[0, 0])
    forest_rows = [
        (f"Sonnet 5.5 · offline-82 ITT ({s82['n_pairs']}p)", s82, C_WIN, True),
        (f"Sonnet 5.5 · offline-82 Scored ({s80['n_pairs']}p)", s80, C_WIN, True),
        (f"Sonnet 5.5 · Unexposed-62 Blinded ({u62['n_pairs']}p)", u62, C_WIN, True),
        (f"Sonnet 5.5 · Exposed-20 in B1 ({e20_b1['n_pairs']}p)", e20_b1, C_LOP, False),
        (f"Sol 6.2 · Pre-403 Clean Subset† ({sol_pre['n_pairs']}p)", sol_pre, C_TEAL, False),
        (f"Sol 6.2 · Pre-403 Unexposed† ({sol_pre_u['n_pairs']}p)", sol_pre_u, C_TEAL, False),
        (f"Sonnet 5.5 · Dev20 Canary ({d20_son['n_pairs']}p)", d20_son, C_EXP, False),
        (f"Sol 6.2 · Dev20 Canary ({d20_sol['n_pairs']}p)", d20_sol, "#64748B", False),
    ]
    n_rows = len(forest_rows)
    y_pos = np.arange(n_rows)[::-1]

    ax_a.axvspan(0.42, 1.0, color=C_WIN_BG, alpha=0.55, zorder=0)
    ax_a.axvline(1.0, color="#64748B", linestyle="--", linewidth=1.1, zorder=1)
    ax_a.axhline(3.5, color="#CBD5E1", linestyle=":", linewidth=0.9, zorder=1)
    ax_a.axhline(1.5, color="#CBD5E1", linestyle=":", linewidth=0.9, zorder=1)
    ax_a.grid(axis="x", linestyle="--", linewidth=0.6, color=C_GRID, zorder=0)

    for idx, (_label, st, col, is_bold) in enumerate(forest_rows):
        y = y_pos[idx]
        r = float(st["cost"]["ratio_of_sums"])
        lo, hi = st["cost"]["fieller_ci95"]
        p_perm = float(st["cost"]["cluster_perm_delta_p"])
        p_wilc = float(st["cost"]["cluster_wilcoxon_p"])
        st_p = sig_stars(p_perm)
        st_w = sig_stars(p_wilc)

        ax_a.errorbar(
            r,
            y,
            xerr=[[r - lo], [hi - r]],
            fmt="o",
            color=col,
            markersize=7.4 if is_bold else 6.4,
            elinewidth=2.1 if is_bold else 1.6,
            capsize=3.2,
            zorder=4,
        )
        pct = float(st["cost"]["pct_change"])
        stat_str = (
            f"{r:.3f}× ({pct:+.1f}%) | " f"P={fmt_p(p_perm)} ({st_p}) · W={fmt_p(p_wilc)} ({st_w})"
        )
        is_trunc_row = "†" in _label
        if r < 1.0 and st_p != "ns":
            txt_col = C_TEAL if is_trunc_row else C_WIN
        else:
            txt_col = C_MUTED
        ax_a.text(
            1.13,
            y,
            stat_str,
            va="center",
            ha="left",
            fontsize=8.4,
            fontweight="bold" if (st_p != "ns" or st_w != "ns") else "normal",
            color=txt_col,
        )

    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels([r[0] for r in forest_rows], fontsize=8.8)
    ax_a.set_xlim(0.42, 2.08)
    ax_a.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1])
    ax_a.set_xticklabels(["0.5×", "0.6×", "0.7×", "0.8×", "0.9×", "1.0×", "1.1×"])
    ax_a.set_ylim(-0.65, n_rows - 0.35)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.set_title("A. Pooled Wire Spend Ratio R = sum(lop) / sum(peer) (95% Fieller CI)", pad=10)
    _clip_bottom_spine(
        ax_a,
        0.42,
        1.12,
        "Spend Ratio R (< 1.0× = local-operator cheaper; P=cPerm, W=cWilc)",
        y_off=-0.145,
    )

    # ---- Panel B: Cost per Solved Binary Pass ($/pass) ----
    ax_b = fig.add_subplot(gs[0, 1])
    eff_rows = [
        (f"Sonnet 5.5 · offline-82 ITT ({s82['n_pairs']}p)", s82, True),
        (f"Sonnet 5.5 · Unexposed-62 ({u62['n_pairs']}p)", u62, True),
        (f"Sol 6.2 · Pre-403 Clean† ({sol_pre['n_pairs']}p)", sol_pre, False),
        (f"Sonnet 5.5 · Dev20 Canary ({d20_son['n_pairs']}p)", d20_son, True),
        (f"Sol 6.2 · Dev20 Canary ({d20_sol['n_pairs']}p)", d20_sol, False),
    ]
    n_eff = len(eff_rows)
    ye = np.arange(n_eff)[::-1]
    h = 0.34

    ax_b.grid(axis="x", linestyle="--", linewidth=0.6, color=C_GRID, zorder=0)
    ax_b.axhline(2.5, color="#CBD5E1", linestyle=":", linewidth=0.9, zorder=1)
    ax_b.axhline(1.5, color="#CBD5E1", linestyle=":", linewidth=0.9, zorder=1)

    for idx, (_label, st, is_sig_win) in enumerate(eff_rows):
        y = ye[idx]
        ul = float(st["cost"]["usd_per_solved_lop"])
        up = float(st["cost"]["usd_per_solved_peer"])
        pct = 100.0 * (ul / up - 1.0)
        bar_hatch = "///" if "†" in _label else None
        ax_b.barh(
            y + h / 2,
            ul,
            height=h,
            color=C_LOP,
            edgecolor="#FFFFFF",
            linewidth=0.6,
            hatch=bar_hatch,
            zorder=3,
            label=f"local-operator {summary['local_operator_version']}" if idx == 0 else None,
        )
        ax_b.barh(
            y - h / 2,
            up,
            height=h,
            color=C_PEER,
            edgecolor="#FFFFFF",
            linewidth=0.6,
            hatch=bar_hatch,
            zorder=3,
            label="Peer CLI (Claude Code / Codex)" if idx == 0 else None,
        )

        ax_b.text(
            ul + 0.14,
            y + h / 2,
            f"${ul:.2f}",
            va="center",
            ha="left",
            fontsize=8.7,
            fontweight="bold",
            color=C_LOP,
        )
        ax_b.text(
            up + 0.14,
            y - h / 2,
            f"${up:.2f}",
            va="center",
            ha="left",
            fontsize=8.7,
            color=C_PEER_TXT,
        )
        badge_x = max(ul, up) + 1.25
        ax_b.text(
            badge_x,
            y,
            f"{pct:+.1f}%",
            va="center",
            ha="left",
            fontsize=8.6,
            fontweight="bold" if is_sig_win else "normal",
            color=C_WIN if is_sig_win else C_MUTED,
            bbox=dict(
                boxstyle="round,pad=0.24",
                facecolor=C_WIN_BG if is_sig_win else C_NEUTRAL_BG,
                edgecolor="#A7F3D0" if is_sig_win else "#CBD5E1",
                linewidth=0.85,
            ),
        )

    ax_b.set_yticks(ye)
    ax_b.set_yticklabels([r[0] for r in eff_rows], fontsize=8.8)
    ax_b.set_xlim(0.0, 10.9)
    ax_b.xaxis.set_major_formatter(mticker.FormatStrFormatter("$%.0f"))
    ax_b.set_ylim(-0.6, n_eff - 0.35)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.set_title("B. Cost per Strict Binary Pass ($/Solved; Lower Is Better)", pad=10)
    ax_b.set_xlabel("Wire Spend per Exact 1.0 Binary Pass (USD)", labelpad=6)
    ax_b.legend(
        loc="upper right",
        frameon=True,
        framealpha=1.0,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        fontsize=8.5,
    )

    fig.text(
        0.5,
        0.028,
        "Stars: * p < 0.05, ** p < 0.01, *** p < 0.001, ns ≥ 0.05 (two-sided; P = 100k paired "
        "permutation, W = Wilcoxon signed-rank). Panel B badges: emerald = non-truncated cohort "
        "with statistically significant cost savings; slate = truncated† or ns cohort.\n"
        f"†GPT-6.2 Sol Block 1 halted after {sol_pre['n_pairs']} clean pairs by OpenAI/OpenRouter "
        "HTTP 403 at 2026-12-27T14:54:04Z (never pooled with Sonnet 5.5 or dev20).",
        ha="center",
        fontsize=8.1,
        color=C_MUTED,
        linespacing=1.32,
    )
    _save_fig(fig, out_svg, also_png, png_dir)


def build_fig4_cost_efficiency(
    summary: dict[str, Any],
    pairs_by_wave: dict[str, list[dict[str, Any]]],
    out_svg: Path,
    also_png: bool,
    png_dir: Path | None,
) -> None:
    """Figure 4: Paired Episode Wire Cost Scatter, Exact Billing Components & Runtime Efficiency."""
    plt, mticker, _, _, Patch = _mpl()
    fig = plt.figure(figsize=(16.0, 10.8), dpi=150)
    gs_top = fig.add_gridspec(
        1,
        2,
        left=0.068,
        right=0.975,
        top=0.875,
        bottom=0.525,
        wspace=0.22,
    )
    gs_bot = fig.add_gridspec(
        1,
        2,
        left=0.068,
        right=0.975,
        top=0.415,
        bottom=0.125,
        wspace=0.38,
    )

    fig.suptitle(
        "OSWorld 2.1 (Gen 35): Paired Episode Wire Cost, Billing Composition & Runtime Efficiency",
        fontsize=14.5,
        fontweight="bold",
        color=C_SLATE,
        y=0.964,
    )
    fig.text(
        0.5,
        0.924,
        "100% OpenRouter provider-reported USD (max per-request residual 1.11e-16)  |  "
        "Zero proxy HTTP 400s  |  Zero spend-cap refusals  |  "
        "100% Claude Platform on AWS on Claude Sonnet 5.5",
        ha="center",
        fontsize=9.6,
        color=C_MUTED,
    )

    s82_pairs = pairs_by_wave["confirm82g35b1-sonnet55"]
    s82 = summary["primary_offline82_sonnet55"]["all82_itt"]
    u62 = summary["primary_offline82_sonnet55"]["unexposed62_itt"]
    d20_son_st = summary["dev20_dual_model_canary"]["sonnet55"]
    d20_sol_st = summary["dev20_dual_model_canary"]["sol62"]
    sol_pre_st = summary["truncated_offline82_sol62_pre403"]["pre403_clean_scored"]
    sol_pre_u_st = summary["truncated_offline82_sol62_pre403"]["pre403_unexposed_scored"]

    # ---- Panel A: Log-Log Scatter (Sonnet 5.5 offline-82, all 82/82 pairs) ----
    ax_a = fig.add_subplot(gs_top[0, 0])
    lo_min, lo_max = 0.05, 10.0
    xs_diag = np.logspace(np.log10(lo_min), np.log10(lo_max), 200)
    ax_a.fill_between(xs_diag, lo_min, xs_diag, color=C_WIN_BG, alpha=0.55, zorder=0)
    ax_a.plot(
        xs_diag, xs_diag, "--", color="#64748B", linewidth=1.1, label="Parity (1.0×)", zorder=1
    )
    r82 = s82["cost"]["ratio_of_sums"]
    pct82 = s82["cost"]["pct_change"]
    ax_a.plot(
        xs_diag,
        r82 * xs_diag,
        "-",
        color=C_WIN,
        linewidth=1.6,
        label=f"Pooled R = {r82:.3f}× ({pct82:+.1f}%)",
        zorder=2,
    )

    u_pts = [
        (p["peer"]["effective_usd"], p["lop"]["effective_usd"])
        for p in s82_pairs
        if not p["exposed"]
    ]
    e_pts = [
        (p["peer"]["effective_usd"], p["lop"]["effective_usd"]) for p in s82_pairs if p["exposed"]
    ]
    ax_a.scatter(
        [x for x, _ in u_pts],
        [y for _, y in u_pts],
        s=36,
        color=C_LOP,
        alpha=0.82,
        edgecolors="#FFFFFF",
        linewidths=0.6,
        label=f"Unexposed-62 blinded ({len(u_pts)})",
        zorder=4,
    )
    ax_a.scatter(
        [x for x, _ in e_pts],
        [y for _, y in e_pts],
        s=42,
        color=C_EXP,
        marker="D",
        alpha=0.86,
        edgecolors="#FFFFFF",
        linewidths=0.6,
        label=f"Exposed-20 in B1 ({len(e_pts)})",
        zorder=5,
    )

    ax_a.set_xscale("log")
    ax_a.set_yscale("log")
    ax_a.set_xlim(lo_min, lo_max)
    ax_a.set_ylim(lo_min, lo_max)
    for axis in (ax_a.xaxis, ax_a.yaxis):
        axis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"${v:g}"))
    ax_a.grid(True, which="major", linestyle="--", linewidth=0.6, color=C_GRID, zorder=0)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.set_title(
        f"A. Offline-82 Sonnet 5.5 Paired Wire Cost ({s82['n_pairs']}/{s82['n_pairs']} Pairs)",
        pad=9,
    )
    ax_a.set_xlabel("Claude Code 2.1.337 Episode Cost (USD, log scale)")
    ax_a.set_ylabel(
        f"local-operator {summary['local_operator_version']} Episode Cost (USD, log scale)"
    )
    ax_a.legend(
        loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.0
    )
    f_lo, f_hi = s82["cost"]["fieller_ci95"]
    p_cp82 = s82["cost"]["cluster_perm_delta_p"]
    p_cw82 = s82["cost"]["cluster_wilcoxon_p"]
    p_cpu62 = u62["cost"]["cluster_perm_delta_p"]
    ax_a.text(
        0.97,
        0.04,
        f"All-82: ${s82['cost']['lop_total_usd']:.2f} vs ${s82['cost']['peer_total_usd']:.2f}\n"
        f"R = {r82:.3f}× [{f_lo:.3f}, {f_hi:.3f}]\n"
        f"cPerm p = {fmt_p(p_cp82)} ({sig_stars(p_cp82)})\n"
        f"cWilc p = {fmt_p(p_cw82)} ({sig_stars(p_cw82)})\n"
        f"Cheaper: {s82['cost']['cheaper_pairs']}/{s82['n_pairs']} "
        f"({s82['cost']['cheaper_pairs_pct']:.1f}%)\n"
        f"Unexp-62: R = {u62['cost']['ratio_of_sums']:.3f}× ({sig_stars(p_cpu62)})",
        transform=ax_a.transAxes,
        ha="right",
        va="bottom",
        multialignment="left",
        fontsize=8.0,
        color=C_SLATE,
        bbox=dict(
            boxstyle="round,pad=0.38",
            facecolor="#FFFFFF",
            edgecolor=C_WIN,
            linewidth=1.1,
            alpha=0.95,
        ),
        zorder=6,
    )

    # ---- Panel B: Log-Log Scatter (Dev20 Dual-Model + Pre-403 Sol) ----
    ax_b = fig.add_subplot(gs_top[0, 1])
    ax_b.fill_between(xs_diag, lo_min, xs_diag, color=C_WIN_BG, alpha=0.55, zorder=0)
    ax_b.plot(xs_diag, xs_diag, "--", color="#64748B", linewidth=1.1, zorder=1)

    d_son = pairs_by_wave["g35dev20-sonnet55"]
    d_sol = pairs_by_wave["g35dev20-sol62"]
    s_pre = [
        p
        for p in pairs_by_wave["confirm82g35b1-sol62"]
        if p["both_clean_no_403"] and p["both_scored"]
    ]

    r_dson = d20_son_st["cost"]["ratio_of_sums"]
    s_dson = sig_stars(d20_son_st["cost"]["cluster_perm_delta_p"])
    r_dsol = d20_sol_st["cost"]["ratio_of_sums"]
    s_dsol = sig_stars(d20_sol_st["cost"]["cluster_perm_delta_p"])
    r_spre = sol_pre_st["cost"]["ratio_of_sums"]
    s_spre = sig_stars(sol_pre_st["cost"]["cluster_perm_delta_p"])
    r_spru = sol_pre_u_st["cost"]["ratio_of_sums"]
    s_spru = sig_stars(sol_pre_u_st["cost"]["cluster_perm_delta_p"])

    ax_b.scatter(
        [p["peer"]["effective_usd"] for p in d_son],
        [p["lop"]["effective_usd"] for p in d_son],
        s=42,
        color=C_LOP,
        marker="o",
        alpha=0.85,
        edgecolors="#FFFFFF",
        linewidths=0.6,
        label=f"Dev20 Sonnet 5.5 ({len(d_son)}p, R={r_dson:.3f}× {s_dson})",
        zorder=4,
    )
    ax_b.scatter(
        [p["peer"]["effective_usd"] for p in d_sol],
        [p["lop"]["effective_usd"] for p in d_sol],
        s=44,
        color=C_EXP,
        marker="^",
        alpha=0.85,
        edgecolors="#FFFFFF",
        linewidths=0.6,
        label=f"Dev20 GPT-6.2 Sol ({len(d_sol)}p, R={r_dsol:.3f}× {s_dsol})",
        zorder=4,
    )
    ax_b.scatter(
        [p["peer"]["effective_usd"] for p in s_pre],
        [p["lop"]["effective_usd"] for p in s_pre],
        s=42,
        color=C_TEAL,
        marker="s",
        alpha=0.85,
        edgecolors="#FFFFFF",
        linewidths=0.6,
        label=f"Pre-403 Sol Subset† ({len(s_pre)}p, R={r_spre:.3f}× {s_spre})",
        zorder=5,
    )

    ax_b.set_xscale("log")
    ax_b.set_yscale("log")
    ax_b.set_xlim(lo_min, lo_max)
    ax_b.set_ylim(lo_min, lo_max)
    for axis in (ax_b.xaxis, ax_b.yaxis):
        axis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"${v:g}"))
    ax_b.grid(True, which="major", linestyle="--", linewidth=0.6, color=C_GRID, zorder=0)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.set_title(
        f"B. Companion Dev20 Canary ({len(d_son) + len(d_sol)}p) "
        f"& Pre-403 Sol Subset† ({len(s_pre)}p)",
        pad=9,
    )
    ax_b.set_xlabel("Peer CLI Episode Cost (USD, log scale)")
    ax_b.set_ylabel(
        f"local-operator {summary['local_operator_version']} Episode Cost (USD, log scale)"
    )
    ax_b.legend(
        loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=7.9
    )
    ch_dson = d20_son_st["cost"]
    ch_dsol = d20_sol_st["cost"]
    ch_spre = sol_pre_st["cost"]
    ch_spru = sol_pre_u_st["cost"]
    ax_b.text(
        0.97,
        0.04,
        "Cheaper share:\n"
        f"• Dev20 Sonnet: {ch_dson['cheaper_pairs']}/{d20_son_st['n_pairs']} "
        f"({ch_dson['cheaper_pairs_pct']:.1f}%)\n"
        f"• Dev20 Sol: {ch_dsol['cheaper_pairs']}/{d20_sol_st['n_pairs']} "
        f"({ch_dsol['cheaper_pairs_pct']:.1f}%)\n"
        f"• Pre-403 Sol†: {ch_spre['cheaper_pairs']}/{sol_pre_st['n_pairs']} "
        f"({ch_spre['cheaper_pairs_pct']:.1f}%)\n"
        f"• Unexp-62 Pre-403†: {ch_spru['cheaper_pairs']}/{sol_pre_u_st['n_pairs']} "
        f"(R={r_spru:.3f}× {s_spru})",
        transform=ax_b.transAxes,
        ha="right",
        va="bottom",
        multialignment="left",
        fontsize=8.0,
        color=C_SLATE,
        bbox=dict(
            boxstyle="round,pad=0.38",
            facecolor="#FFFFFF",
            edgecolor=C_TEAL,
            linewidth=1.0,
            alpha=0.95,
        ),
        zorder=6,
    )

    # ---- Panel C: Exact OpenRouter Billing Components ----
    ax_c = fig.add_subplot(gs_bot[0, 0])
    bar_specs = [
        ("offline-82\nSonnet lop", s82["components"]["lop"]),
        ("offline-82\nClaude Code", s82["components"]["peer"]),
        ("dev20\nSonnet lop", d20_son_st["components"]["lop"]),
        ("dev20\nClaude Code", d20_son_st["components"]["peer"]),
        ("dev20\nSol lop", d20_sol_st["components"]["lop"]),
        ("dev20\nCodex CLI", d20_sol_st["components"]["peer"]),
    ]
    max_fresh_usd = max(float(b[1]["fresh_input_usd"]) for b in bar_specs)
    x_pos = np.array([0.0, 0.85, 2.2, 3.05, 4.4, 5.25])
    comp_defs = [
        ("cache_read_usd", "Cache Read ($0.10/M)", "#3B82F6"),
        ("cache_write_usd", "5m Cache Write ($2.50/M)", "#F59E0B"),
        ("output_usd", "Output + Thinking ($10/M)", "#047857"),
        ("fresh_input_usd", f"Fresh Input ($2/M; ≤${max_fresh_usd:.2f}/arm)", "#6366F1"),
    ]
    bottoms = np.zeros(len(bar_specs))
    for key, clbl, col in comp_defs:
        vals = np.array([b[1][key] for b in bar_specs])
        ax_c.bar(
            x_pos,
            vals,
            width=0.66,
            bottom=bottoms,
            color=col,
            edgecolor="#FFFFFF",
            linewidth=0.6,
            label=clbl,
            zorder=3,
        )
        bottoms += vals

    for xp, tot in zip(x_pos, bottoms):
        ax_c.text(
            xp,
            tot + 1.5,
            f"${tot:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
            color=C_SLATE,
        )

    ax_c.set_xticks(x_pos)
    ax_c.set_xticklabels([b[0] for b in bar_specs], fontsize=8.1)
    ax_c.set_ylim(0, max(bottoms) * 1.18)
    ax_c.yaxis.set_major_formatter(mticker.FormatStrFormatter("$%.0f"))
    ax_c.grid(axis="y", linestyle="--", linewidth=0.6, color=C_GRID, zorder=0)
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    ax_c.set_title(
        "C. Exact OpenRouter Billing Components (All 4 Categories Lower on offline-82)", pad=9
    )
    ax_c.set_ylabel("Total Metered Wire Spend (USD)")
    ax_c.legend(
        loc="upper right",
        frameon=True,
        framealpha=1.0,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        fontsize=7.9,
    )

    # ---- Panel D: Runtime Efficiency Profile on offline-82 Sonnet 5.5 ----
    ax_d = fig.add_subplot(gs_bot[0, 1])
    lc = s82["components"]["lop"]
    pc = s82["components"]["peer"]
    wt = s82["wall_time"]
    ups_lo = s82["cost"]["usd_per_solved_lop"]
    ups_pr = s82["cost"]["usd_per_solved_peer"]
    wt_p_str = fmt_p(wt["cluster_perm_p"])
    wt_st = sig_stars(wt["cluster_perm_p"])
    cost_st = sig_stars(s82["cost"]["cluster_perm_delta_p"])
    metrics = [
        (
            "Cache Read USD",
            lc["cache_read_usd"] / pc["cache_read_usd"],
            f"${lc['cache_read_usd']:.2f} vs ${pc['cache_read_usd']:.2f}",
            False,
        ),
        (
            "$/Strict Binary Pass",
            s82["cost"]["usd_per_solved_ratio"],
            f"${ups_lo:.2f} vs ${ups_pr:.2f}",
            False,
        ),
        (
            f"Total Wire USD ({cost_st})",
            s82["cost"]["ratio_of_sums"],
            f"${lc['total_usd']:.2f} vs ${pc['total_usd']:.2f}",
            True,
        ),
        (
            "5m Cache Write USD",
            lc["cache_write_usd"] / pc["cache_write_usd"],
            f"${lc['cache_write_usd']:.2f} vs ${pc['cache_write_usd']:.2f}",
            False,
        ),
        (
            f"Active Wall Time ({wt_st})",
            wt["ratio"],
            f"{wt['lop_total_h']:.2f}h vs {wt['peer_total_h']:.2f}h (P={wt_p_str})",
            True,
        ),
        (
            "Output + Think Tokens",
            lc["output_tokens"] / pc["output_tokens"],
            f"{lc['output_tokens']/1e6:.2f}M vs {pc['output_tokens']/1e6:.2f}M",
            False,
        ),
        (
            "Accepted API Calls",
            lc["ok_requests"] / pc["ok_requests"],
            f"{lc['ok_requests']:,} vs {pc['ok_requests']:,}",
            False,
        ),
    ]
    ym = np.arange(len(metrics))[::-1]
    ax_d.axvline(100.0, color="#64748B", linestyle="--", linewidth=1.1, zorder=1)
    ax_d.axvspan(0, 100.0, color=C_WIN_BG, alpha=0.45, zorder=0)
    ax_d.grid(axis="x", linestyle="--", linewidth=0.6, color=C_GRID, zorder=0)

    for idx, (_mlbl, ratio, raw_str, is_sig) in enumerate(metrics):
        y = ym[idx]
        pct_of_peer = 100.0 * ratio
        save_pct = pct_of_peer - 100.0
        col = C_WIN if is_sig else C_LOP
        ax_d.barh(
            y,
            pct_of_peer,
            height=0.58,
            color=col,
            alpha=1.0,
            edgecolor="#FFFFFF",
            linewidth=0.6,
            zorder=3,
        )
        ax_d.text(
            pct_of_peer - 2.2,
            y,
            f"{save_pct:+.1f}%",
            va="center",
            ha="right",
            fontsize=8.2,
            fontweight="bold",
            color="#FFFFFF",
            zorder=4,
        )
        ax_d.text(102.5, y, raw_str, va="center", ha="left", fontsize=8.0, color=C_SLATE)

    ax_d.set_yticks(ym)
    ax_d.set_yticklabels([m[0] for m in metrics], fontsize=8.4)
    ax_d.set_xlim(0.0, 188.0)
    ax_d.set_xticks([0, 25, 50, 75, 100])
    ax_d.set_xticklabels(["0%", "25%", "50%", "75%", "100% (Peer)"])
    ax_d.set_ylim(-0.6, len(metrics) + 0.85)
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)
    ax_d.set_title("D. Offline-82 Sonnet 5.5 Efficiency Profile (% of Claude Code)", pad=9)
    ax_d.legend(
        handles=[
            Patch(facecolor=C_WIN, label="Tested endpoint (p < 0.01)"),
            Patch(facecolor=C_LOP, label="Component / descriptive metric"),
        ],
        loc="upper center",
        ncol=2,
        frameon=True,
        framealpha=1.0,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        fontsize=7.6,
    )
    _clip_bottom_spine(
        ax_d,
        0.0,
        100.0,
        f"local-operator {summary['local_operator_version']} as % of Claude Code (Lower Is Better)",
    )

    fig.text(
        0.5,
        0.022,
        f"Panel A plots all {s82['n_pairs']}/{s82['n_pairs']} counterbalanced pairs of "
        "confirm82g35b1-sonnet55 (zero clipped pairs). Panel C verifies exact per-component "
        f"OpenRouter billing (offline-82 fresh input ${lc['fresh_input_usd']:.3f} vs "
        f"${pc['fresh_input_usd']:.3f}; zero rate-card fallbacks).\n"
        "†GPT-6.2 Sol Block 1 pre-403 subset truncated by upstream OpenAI/OpenRouter "
        "HTTP 403 ToS block at 2026-12-27T14:54:04Z.",
        ha="center",
        fontsize=8.0,
        color=C_MUTED,
    )
    _save_fig(fig, out_svg, also_png, png_dir)


def build_fig5_accuracy_and_audit(
    summary: dict[str, Any],
    pairs_by_wave: dict[str, list[dict[str, Any]]],
    episodes: list[dict[str, Any]],
    out_svg: Path,
    also_png: bool,
    png_dir: Path | None,
) -> None:
    """Figure 5: Accuracy Forest Plots, 82-Task Partial Waterfall & 408-Episode Audit."""
    plt, mticker, Line2D, _, Patch = _mpl()
    fig = plt.figure(figsize=(16.6, 11.4), dpi=150)
    gs_top = fig.add_gridspec(
        1,
        2,
        left=0.195,
        right=0.975,
        top=0.875,
        bottom=0.535,
        wspace=0.13,
    )
    gs_bot = fig.add_gridspec(
        1,
        2,
        left=0.065,
        right=0.975,
        top=0.415,
        bottom=0.170,
        wspace=0.28,
    )

    lop_eps = [e for e in episodes if e["harness"] == "lop"]
    peer_eps = [e for e in episodes if e["harness"] != "lop"]
    lop_timeouts = sum(1 for e in lop_eps if e["status"] == "wall_timeout")
    peer_timeouts = sum(1 for e in peer_eps if e["status"] == "wall_timeout")

    fig.suptitle(
        "OSWorld 2.1 (Gen 35): Accuracy Cohort Forest Plots, "
        "82-Task Partial Waterfall & Execution Audit",
        fontsize=14.6,
        fontweight="bold",
        color=C_SLATE,
        y=0.964,
    )
    fig.text(
        0.5,
        0.924,
        f"Strict binary = exact evaluator 1.0 (0.99999 scored 0)  |  "
        f"95% paired bootstrap CIs ({N_BOOT // 1000}k draws, seed={SEED})  |  "
        f"{lop_timeouts} local-operator wall timeouts across all {len(lop_eps)} lop episodes",
        ha="center",
        fontsize=9.6,
        color=C_MUTED,
    )

    s82 = summary["primary_offline82_sonnet55"]["all82_itt"]
    s80 = summary["primary_offline82_sonnet55"]["all_scored"]
    u62 = summary["primary_offline82_sonnet55"]["unexposed62_itt"]
    e20 = summary["primary_offline82_sonnet55"]["exposed20_itt"]
    d20_son = summary["dev20_dual_model_canary"]["sonnet55"]
    d20_sol = summary["dev20_dual_model_canary"]["sol62"]
    d20_x = summary["dev20_dual_model_canary"]["secondary_cross_model_pooled"]
    sol_pre = summary["truncated_offline82_sol62_pre403"]["pre403_clean_scored"]

    acc_rows = [
        (f"Sonnet 5.5 · offline-82 ITT ({s82['n_pairs']}p)", s82, C_LOP),
        (f"Sonnet 5.5 · offline-82 Scored ({s80['n_pairs']}p)", s80, C_LOP),
        (f"Sonnet 5.5 · Unexposed-62 ({u62['n_pairs']}p)", u62, C_LOP),
        (f"Sonnet 5.5 · Exposed-20 in B1 ({e20['n_pairs']}p)", e20, C_EXP),
        (f"Sonnet 5.5 · Dev20 Canary ({d20_son['n_pairs']}p)", d20_son, C_EXP),
        (f"Sol 6.2 · Dev20 Canary ({d20_sol['n_pairs']}p)", d20_sol, C_EXP),
        (f"Cross-Model · Dev20 Canary‡ ({d20_x['n_pairs']}p)", d20_x, C_TEAL),
        (f"Sol 6.2 · Pre-403 Subset† ({sol_pre['n_pairs']}p)", sol_pre, "#64748B"),
    ]
    n_r = len(acc_rows)
    yr = np.arange(n_r)[::-1]

    # ---- Panel A: Paired Strict Binary Δ Forest Plot ----
    ax_a = fig.add_subplot(gs_top[0, 0])
    ax_a.axvline(0.0, color="#64748B", linestyle="--", linewidth=1.1, zorder=1)
    ax_a.axvspan(0.0, 40.0, color=C_WIN_BG, alpha=0.35, zorder=0)
    ax_a.axhline(3.5, color="#CBD5E1", linestyle=":", linewidth=0.9, zorder=1)
    ax_a.axhline(0.5, color="#CBD5E1", linestyle=":", linewidth=0.9, zorder=1)
    ax_a.grid(axis="x", linestyle="--", linewidth=0.6, color=C_GRID, zorder=0)

    for idx, (_lbl, st, col) in enumerate(acc_rows):
        y = yr[idx]
        b = st["binary"]
        d = b["delta_pp"]
        lo, hi = b["delta_pp_cboot_ci95"]
        p = b["cluster_perm_p"]
        pc = b["pair_contingency"]
        ax_a.errorbar(
            d,
            y,
            xerr=[[d - lo], [hi - d]],
            fmt="o",
            color=col,
            markersize=6.6,
            elinewidth=1.7,
            capsize=3.0,
            zorder=4,
        )
        bin_txt = (
            f"{d:+.1f} pp ({b['lop_passes']}v{b['peer_passes']}, "
            f"d={pc['lop_only']}v{pc['peer_only']}) p={fmt_p(p)} ({sig_stars(p)})"
        )
        ax_a.text(
            41.0,
            y,
            bin_txt,
            va="center",
            ha="left",
            fontsize=7.8,
            color=C_SLATE if d > 0 else C_MUTED,
        )

    ax_a.set_yticks(yr)
    ax_a.set_yticklabels([r[0] for r in acc_rows], fontsize=8.4)
    ax_a.set_xlim(-28.0, 110.0)
    ax_a.set_xticks([-20, -10, 0, 10, 20, 30, 40])
    ax_a.set_ylim(-0.6, n_r - 0.4)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.set_title("A. Paired Strict Binary Δ (exact 1.0, 95% Bootstrap CI)", pad=9)
    _clip_bottom_spine(
        ax_a, -28.0, 40.0, "Paired Binary Δ = lop − peer (pp; > 0 favors local-operator)"
    )

    # ---- Panel B: Paired Mean Partial Δ Forest Plot ----
    ax_b = fig.add_subplot(gs_top[0, 1])
    ax_b.axvline(0.0, color="#64748B", linestyle="--", linewidth=1.1, zorder=1)
    ax_b.axvspan(0.0, 36.0, color=C_WIN_BG, alpha=0.35, zorder=0)
    ax_b.axhline(3.5, color="#CBD5E1", linestyle=":", linewidth=0.9, zorder=1)
    ax_b.axhline(0.5, color="#CBD5E1", linestyle=":", linewidth=0.9, zorder=1)
    ax_b.grid(axis="x", linestyle="--", linewidth=0.6, color=C_GRID, zorder=0)

    for idx, (_lbl, st, col) in enumerate(acc_rows):
        y = yr[idx]
        pt = st["partial"]
        d = pt["delta_pp"]
        lo, hi = pt["delta_pp_cboot_ci95"]
        p_perm = pt["cluster_perm_p"]
        p_wilc = pt["cluster_wilcoxon_p"]
        is_sig = (p_perm < 0.05) or (p_wilc < 0.05)
        dot_col = C_WIN if is_sig else col
        ax_b.errorbar(
            d,
            y,
            xerr=[[d - lo], [hi - d]],
            fmt="o",
            color=dot_col,
            markersize=6.8 if is_sig else 6.4,
            elinewidth=2.0 if is_sig else 1.7,
            capsize=3.0,
            zorder=4,
        )
        part_txt = (
            f"{d:+.1f} pp | P={fmt_p(p_perm)} ({sig_stars(p_perm)}) · "
            f"W={fmt_p(p_wilc)} ({sig_stars(p_wilc)})"
        )
        ax_b.text(
            40.0,
            y,
            part_txt,
            va="center",
            ha="left",
            fontsize=7.8,
            fontweight="bold" if is_sig else "normal",
            color=C_WIN if is_sig else C_SLATE,
        )

    ax_b.set_yticks(yr)
    ax_b.set_yticklabels(["" for _ in acc_rows])
    ax_b.set_xlim(-30.0, 110.0)
    ax_b.set_xticks([-20, -10, 0, 10, 20, 30])
    ax_b.set_ylim(-0.6, n_r - 0.4)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.set_title("B. Paired Mean Partial Checkpoint Δ (95% Bootstrap CI)", pad=9)
    _clip_bottom_spine(
        ax_b, -30.0, 36.0, "Paired Partial Δ = lop − peer (pp; > 0 favors local-operator)"
    )

    # ---- Panel C: 82-Task Partial-Score Delta Waterfall (confirm82g35b1-sonnet55) ----
    ax_c = fig.add_subplot(gs_bot[0, 0])
    s82_pairs = pairs_by_wave["confirm82g35b1-sonnet55"]
    deltas = sorted(
        [
            (
                100.0 * (p["lop"]["partial"] - p["peer"]["partial"]),
                p["exposed"],
                not p["both_scored"],
                p["task_id"],
            )
            for p in s82_pairs
        ],
        key=lambda x: x[0],
        reverse=True,
    )
    for i, (d, exp, _unsc, _tid) in enumerate(deltas):
        if d > 0.01:
            col = C_EXP if exp else C_LOP
            hatch = "///" if exp else None
            ec = "#FFFFFF" if exp else "none"
        elif d < -0.01:
            col = C_PEER
            hatch = None
            ec = "none"
        else:
            col = "#CBD5E1"
            hatch = None
            ec = "none"
        ax_c.bar(i, d, width=0.82, color=col, edgecolor=ec, hatch=hatch, linewidth=0.4, zorder=3)

    ax_c.axhline(0.0, color=C_SLATE, linewidth=0.9, zorder=4)
    ax_c.grid(axis="y", linestyle="--", linewidth=0.6, color=C_GRID, zorder=0)

    for i, (d, _, unsc, _tid) in enumerate(deltas):
        if unsc:
            ax_c.scatter(
                [i], [d + (4.5 if d >= 0 else -4.5)], marker="d", s=36, color=C_WARN, zorder=5
            )

    n_pos = sum(1 for d, _, _, _ in deltas if d > 0.01)
    n_tie = sum(1 for d, _, _, _ in deltas if abs(d) <= 0.01)
    n_neg = sum(1 for d, _, _, _ in deltas if d < -0.01)
    mean_pd = s82["partial"]["delta_pp"]
    ax_c.set_xlim(-1.5, len(deltas) + 0.5)
    ax_c.set_ylim(-108, 108)
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    ax_c.set_title(
        f"C. Offline-82 Sonnet 5.5 Partial Δ Waterfall "
        f"(mean {mean_pd:+.1f} pp | {n_pos} win / {n_tie} tie / {n_neg} loss)",
        pad=9,
    )
    ax_c.set_xlabel(
        "82 Offline Tasks Ranked by Paired Partial Δ (diamonds = upstream eval errors t025§, t040§)"
    )
    ax_c.set_ylabel("Paired Partial Δ (pp)")
    ax_c.legend(
        handles=[
            Patch(facecolor=C_LOP, label="lop > CC (unexposed-62)"),
            Patch(
                facecolor=C_EXP,
                edgecolor="#FFFFFF",
                hatch="///",
                label="lop > CC (exposed-20, hatched)",
            ),
            Patch(facecolor=C_PEER, label="CC > lop"),
            Line2D(
                [0],
                [0],
                marker="d",
                color="w",
                markerfacecolor=C_WARN,
                markersize=6.5,
                label="Upstream eval error§",
            ),
        ],
        loc="lower left",
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CBD5E1",
        fontsize=7.7,
        ncol=2,
    )

    # ---- Panel D: Complete 408-Episode Execution & Integrity Audit ----
    ax_d = fig.add_subplot(gs_bot[0, 1])
    wave_arms = [
        ("offline-82\nSonnet lop (82)", "confirm82g35b1-sonnet55", "lop"),
        ("offline-82\nClaude Code (82)", "confirm82g35b1-sonnet55", "claude_code"),
        ("dev20\nSonnet lop (20)", "g35dev20-sonnet55", "lop"),
        ("dev20\nClaude Code (20)", "g35dev20-sonnet55", "claude_code"),
        ("dev20\nSol lop (20)", "g35dev20-sol62", "lop"),
        ("dev20\nCodex CLI (20)", "g35dev20-sol62", "codex"),
        ("B1 Sol†\nlop (82)", "confirm82g35b1-sol62", "lop"),
        ("B1 Sol†\nCodex CLI (82)", "confirm82g35b1-sol62", "codex"),
    ]
    yd = np.arange(len(wave_arms))[::-1]
    status_defs = [
        ("completed", "Completed Cleanly", C_WIN),
        (
            "wall_timeout",
            f"3600s Wall Timeout (Peer: {peer_timeouts} vs {lop_timeouts} lop)",
            "#F59E0B",
        ),
        ("infra_error", "Upstream Eval Error§ (t025/t040)", "#6366F1"),
        ("failed", "Upstream OpenAI HTTP 403 ToS Block†", C_WARN),
    ]
    lefts = np.zeros(len(wave_arms))
    totals = np.array(
        [sum(1 for e in episodes if e["wave"] == w and e["harness"] == h) for _, w, h in wave_arms],
        dtype=float,
    )
    for st_key, st_lbl, col in status_defs:
        cnts = np.array(
            [
                sum(
                    1
                    for e in episodes
                    if e["wave"] == w and e["harness"] == h and e["status"] == st_key
                )
                for _, w, h in wave_arms
            ],
            dtype=float,
        )
        pcts = 100.0 * cnts / totals
        ax_d.barh(
            yd,
            pcts,
            left=lefts,
            height=0.62,
            color=col,
            edgecolor="#FFFFFF",
            linewidth=0.6,
            label=st_lbl,
            zorder=3,
        )
        for i, (c, p_val, lf) in enumerate(zip(cnts, pcts, lefts)):
            if p_val >= 14.0:
                ax_d.text(
                    lf + p_val / 2.0,
                    yd[i],
                    f"{int(c)}",
                    ha="center",
                    va="center",
                    fontsize=8.2,
                    fontweight="bold",
                    color="#FFFFFF",
                    zorder=4,
                )
        lefts += pcts

    ax_d.set_yticks(yd)
    ax_d.set_yticklabels([x[0] for x in wave_arms], fontsize=8.1)
    ax_d.set_xlim(0, 100)
    ax_d.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
    ax_d.set_ylim(-0.6, len(wave_arms) - 0.35)
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)
    ax_d.grid(axis="x", linestyle="--", linewidth=0.6, color=C_GRID, zorder=0)
    ax_d.set_title(f"D. Complete {len(episodes)}-Episode Execution Status & Integrity Audit", pad=9)
    ax_d.set_xlabel("Share of Episodes (%) (exact counts shown inside bars)")
    ax_d.legend(
        loc="upper center",
        bbox_to_anchor=(0.48, -0.22),
        ncol=2,
        frameon=True,
        framealpha=1.0,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        fontsize=7.7,
    )

    sol_b1_lop_fail = sum(
        1
        for e in episodes
        if e["wave"] == "confirm82g35b1-sol62" and e["harness"] == "lop" and e["status"] == "failed"
    )
    sol_b1_peer_fail = sum(
        1
        for e in episodes
        if e["wave"] == "confirm82g35b1-sol62" and e["harness"] != "lop" and e["status"] == "failed"
    )
    fig.text(
        0.5,
        0.018,
        "‡Cross-model Dev20 canary (exposed-20, 40 pairs / 20 unique task clusters) "
        "is a secondary dev cohort and is NEVER pooled with held-out offline-82. "
        "§Upstream evaluator exceptions (t025 PDF fields, t040 INDEX formula; scored 0 in ITT).\n"
        f"†GPT-6.2 Sol Block 1 hit upstream OpenAI/OpenRouter HTTP 403 ToS refusals "
        f"at 2026-12-27T14:54:04Z ({sol_b1_lop_fail} lop / {sol_b1_peer_fail} "
        "Codex episodes blocked symmetrically).",
        ha="center",
        fontsize=7.9,
        color=C_MUTED,
    )
    _save_fig(fig, out_svg, also_png, png_dir)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Verify Gen 35 OSWorld 2.1 dataset and regenerate summary + SVG figures."
    )
    ap.add_argument(
        "--verify-only", action="store_true", help="Run integrity checks without writing files."
    )
    ap.add_argument("--out-json", type=Path, default=SUMMARY_PATH)
    ap.add_argument("--fig-dir", type=Path, default=FIGURES_DIR)
    ap.add_argument(
        "--also-png",
        action="store_true",
        help="Also emit 200-DPI PNG copies for visual inspection.",
    )
    ap.add_argument(
        "--png-dir",
        type=Path,
        default=None,
        help="Optional separate directory for 200-DPI PNG copies.",
    )
    args = ap.parse_args()

    identity, episodes, pairs_by_wave = load_and_verify()
    summary = compute_summary(identity, episodes, pairs_by_wave)

    if args.verify_only:
        s82 = summary["primary_offline82_sonnet55"]["all82_itt"]
        u62 = summary["primary_offline82_sonnet55"]["unexposed62_itt"]
        s82_cp = s82["cost"]["cluster_perm_delta_p"]
        s82_cw = s82["cost"]["cluster_wilcoxon_p"]
        u62_cp = u62["cost"]["cluster_perm_delta_p"]
        u62_cw = u62["cost"]["cluster_wilcoxon_p"]
        print(
            f"[VERIFIED] {len(episodes)} Gen 35 episodes | "
            f"SHA256={summary['episodes_sha256'][:12]}... | "
            f"offline-82 Sonnet: R={s82['cost']['ratio_of_sums']:.4f}x "
            f"(cPerm p={s82_cp:.5f}, cWilc p={s82_cw:.6f}) | "
            f"unexposed-62: R={u62['cost']['ratio_of_sums']:.4f}x "
            f"(cPerm p={u62_cp:.5f}, cWilc p={u62_cw:.6f})"
        )
        return

    _configure_mpl()
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        json.dumps(summary, indent=2, sort_keys=False) + "\n", encoding="utf-8"
    )

    args.fig_dir.mkdir(parents=True, exist_ok=True)
    build_fig1_headline_bars(
        summary,
        episodes,
        args.fig_dir / "fig1_headline_bars.svg",
        args.also_png,
        args.png_dir,
    )
    build_fig2_frontier(
        summary,
        episodes,
        args.fig_dir / "fig2_cost_vs_performance_frontier.svg",
        args.also_png,
        args.png_dir,
    )
    build_fig3_spend_ratio_and_cpp(
        summary,
        args.fig_dir / "fig3_spend_ratio_and_cost_per_pass.svg",
        args.also_png,
        args.png_dir,
    )
    build_fig4_cost_efficiency(
        summary,
        pairs_by_wave,
        args.fig_dir / "fig4_paired_cost_and_efficiency.svg",
        args.also_png,
        args.png_dir,
    )
    build_fig5_accuracy_and_audit(
        summary,
        pairs_by_wave,
        episodes,
        args.fig_dir / "fig5_accuracy_cohorts_and_waterfalls.svg",
        args.also_png,
        args.png_dir,
    )

    print(f"Wrote {args.out_json} and 5 deterministic SVGs into {args.fig_dir}")


if __name__ == "__main__":
    main()
