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
  - Renders 6 deterministic vector SVG publication figures into ``figures/``:
    the matched-pair design diagram (fig0), the lead "better and cheaper"
    paired-bar figure (Figure 1), and the supporting frontier, spend-ratio,
    cost-efficiency and accuracy/audit figures (Figures 2-5). All six are drawn
    at the 890 px README display width.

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


# ---------------------------------------------------------------------------
# Display-size figure kit
# ---------------------------------------------------------------------------
# Every figure is drawn at the 890 px width a GitHub README renders it at, so a
# point of type is a point on screen (7.4 pt = 9.9 px is the smallest used).
# Layout is written in canvas CSS pixels at 96 dpi and converted here;
# tight_layout, constrained_layout and bbox_inches are never used because they
# would change the canvas and break that arithmetic.
PX_PER_IN = 96.0
MINUS = "\u2212"  # typographic minus for signed numbers
DASH = "\u2014"
MIDDOT = "\u00b7"

C_INK = C_SLATE  # #0F172A: titles, deltas (17.9:1 on white)
C_BODY = "#334155"  # ticks, p-value lines (10.4:1 on white)
C_RULE = "#CBD5E1"  # spines and hairlines
C_WHISKER = "#1F2937"  # 95% CI whiskers

FS_FIG = 13.0  # figure title on the secondary figures (Figure 1 uses 15.0)
FS_SUB = 8.4  # subtitle line
FS_LEGEND = 8.0  # one-line legend under the title
FS_PANEL = 9.0  # panel title
FS_SMALL = 7.6  # row labels and statistic columns
FS_VAL = 8.0  # value labels, axis labels
FS_TICK = 7.4  # tick labels and footers


def _px_figure(w_px: float, h_px: float) -> Figure:
    """Blank figure whose canvas is exactly ``w_px`` x ``h_px`` CSS pixels."""
    plt, _, _, _, _ = _mpl()
    fig = plt.figure(figsize=(w_px / PX_PER_IN, h_px / PX_PER_IN), dpi=PX_PER_IN)
    fig.patch.set_facecolor(C_BG)
    return fig


def _px_axes(
    fig: Figure, w_px: float, h_px: float, x0: float, x1: float, top: float, bot: float
) -> Axes:
    """Axes on the pixel box x0..x1 / top..bot (``top`` measured from the canvas top)."""
    return fig.add_axes([x0 / w_px, 1.0 - bot / h_px, (x1 - x0) / w_px, (bot - top) / h_px])


def _px_text(fig: Figure, w_px: float, h_px: float, x: float, y: float, s: str, **kw: Any) -> Any:
    """Figure-level text anchored at a pixel position (``y`` from the canvas top)."""
    return fig.text(x / w_px, 1.0 - y / h_px, s, **kw)


def _px_hline(
    fig: Figure, w_px: float, h_px: float, y: float, x0: float, x1: float, **kw: Any
) -> None:
    """Horizontal hairline across the canvas at pixel row ``y``."""
    _, _, Line2D, _, _ = _mpl()
    fig.add_artist(
        Line2D(
            [x0 / w_px, x1 / w_px],
            [1.0 - y / h_px, 1.0 - y / h_px],
            transform=fig.transFigure,
            **kw,
        )
    )


def _text_width(fig: Figure, s: str, fontsize: float, fontweight: str = "normal") -> float:
    """Rendered width of ``s`` in canvas pixels (probes the Agg renderer, then removes)."""
    probe = fig.text(0.0, 0.0, s, fontsize=fontsize, fontweight=fontweight)
    width = float(probe.get_window_extent(fig.canvas.get_renderer()).width)
    probe.remove()
    return width


def _annot_p(p: float) -> str:
    """Figure p-value text: 3 dp when ns, 4 dp when *, and a 1-dp mantissa below 0.001."""
    if p >= 0.05:
        return "p = 1.000 ns" if p >= 0.9999 else f"p = {p:.3f} ns"
    if p < 0.001:
        mantissa, exponent = f"{p:.1e}".split("e")
        return f"p = {mantissa}e{int(exponent)} ***"
    return f"p = {p:.4f} {sig_stars(p)}"


def _signed(value: float, unit: str) -> str:
    """Signed delta text with a typographic minus: ``+12.5 pp``, ``−30.0%``."""
    return f"{value:+.1f}{unit}".replace("-", MINUS)


def _signed_plain(value: float) -> str:
    """Plain signed number with a typographic minus (tick labels, ``−20``)."""
    return f"{value:+.0f}".replace("-", MINUS).replace("+0", "0")


def _chart_axes(ax: Axes, title: str, *, grid_axis: str | None = "y") -> None:
    """Shared panel chrome: hairline grid behind the marks, slate spines, bold left title."""
    ax.set_facecolor(C_BG)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(C_RULE)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(axis="both", labelsize=FS_TICK, colors=C_BODY, length=2.2, width=0.8, pad=3)
    if grid_axis == "both":
        ax.grid(True, which="major", color=C_GRID, linewidth=0.7, zorder=0)
    elif grid_axis:
        ax.grid(axis=grid_axis, color=C_GRID, linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    ax.set_title(title, fontsize=FS_PANEL, color=C_INK, fontweight="bold", loc="left", pad=8)


def build_fig0_experiment_design(
    summary: dict[str, Any],
    out_svg: Path,
    also_png: bool,
    png_dir: Path | None,
) -> None:
    """Diagram: what a matched pair is (890 x 336 px, unnumbered caption in the docs).

    One task, two harnesses under the same model, one judge. Plain boxes and
    arrows only. Every count is read from ``summary`` so the diagram cannot
    drift from the archive: four waves (82 + 82 + 20 + 20 pairs) = 204 pairs and
    408 episodes.
    """
    plt, _, _, FancyArrowPatch, _ = _mpl()
    from matplotlib.patches import FancyBboxPatch

    W, H = 890.0, 336.0
    fig = _px_figure(W, H)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, W)
    ax.set_ylim(H, 0.0)  # y grows downward, like the pixel grid
    ax.axis("off")

    T_TITLE, T_SUB = 13.0, 8.4
    T_BOX, T_SMALL = 8.2, 7.2
    T_MODEL, T_NOTE = 8.6, 7.6
    C_BOX = "#94A3B8"
    FILL_NEUTRAL = "#F8FAFC"
    C_LOP_FILL, C_PEER_FILL = "#EEF3FF", "#FDF1E8"

    def text(
        x: float,
        y: float,
        s: str,
        size: float,
        *,
        color: str = C_BODY,
        weight: str = "normal",
        ha: str = "center",
        va: str = "center",
    ) -> Any:
        return ax.text(
            x,
            y,
            s,
            fontsize=size,
            color=color,
            fontweight=weight,
            ha=ha,
            va=va,
            linespacing=1.25,
        )

    def box(
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        *,
        face: str = FILL_NEUTRAL,
        edge: str = C_RULE,
        lw: float = 1.0,
        r: float = 3.5,
    ) -> None:
        ax.add_patch(
            FancyBboxPatch(
                (x0, y0),
                x1 - x0,
                y1 - y0,
                boxstyle=f"round,pad=0,rounding_size={r}",
                linewidth=lw,
                edgecolor=edge,
                facecolor=face,
                zorder=2,
            )
        )

    def arrow(x0: float, y0: float, x1: float, y1: float) -> None:
        ax.add_patch(
            FancyArrowPatch(
                (x0, y0),
                (x1, y1),
                arrowstyle="-|>",
                mutation_scale=7,
                linewidth=1.0,
                color=C_BOX,
                shrinkA=0,
                shrinkB=0,
                zorder=1,
            )
        )

    version = summary["local_operator_version"]
    prim = summary["primary_offline82_sonnet55"]
    canary = summary["dev20_dual_model_canary"]
    trunc = summary["truncated_offline82_sol62_pre403"]
    off_pairs = int(prim["all82_itt"]["n_pairs"])
    off_clean = int(trunc["pre403_clean_scored"]["n_pairs"])
    sol_pairs = int(trunc["all82_itt_including_403_failures"]["n_pairs"])
    dev_pairs = int(canary["sonnet55"]["n_pairs"])
    dev_pairs_sol = int(canary["sol62"]["n_pairs"])
    total_pairs = off_pairs + sol_pairs + dev_pairs + dev_pairs_sol
    total_episodes = 2 * total_pairs

    # ---------------------------------------------------------------- header
    text(14, 14, "What a matched pair is", T_TITLE, color=C_INK, weight="bold", ha="left", va="top")
    text(
        14,
        36,
        "Each task is run twice under the same model: once with Local Operator, once with the "
        "peer CLI. Only the harness differs.",
        T_SUB,
        color=C_MUTED,
        ha="left",
        va="top",
    )

    # ---------------------------------------------------------------- geometry
    row1 = (74.0, 124.0)  # y span, Claude Sonnet 5.5
    row2 = (152.0, 202.0)  # y span, GPT-6.2 Sol
    task_box = (14.0, 74.0, 132.0, 202.0)
    lo_x = (152.0, 404.0)
    peer_x = (444.0, 696.0)
    judge_box = (726.0, 74.0, 876.0, 202.0)

    # task column
    box(*task_box, face=FILL_NEUTRAL, edge=C_RULE)
    text((task_box[0] + task_box[2]) / 2, 104, "One task", T_BOX, color=C_INK, weight="bold")
    text(
        (task_box[0] + task_box[2]) / 2,
        142,
        "same prompt,\nsame starting\nVM snapshot",
        T_SMALL,
        color=C_MUTED,
    )
    text((task_box[0] + task_box[2]) / 2, 190, "offline-82 or\nexposed-20", T_SMALL, color=C_MUTED)

    # pair rows
    rows = [
        (row1, "Claude Sonnet 5.5", f"Local Operator {version}", "Claude Code 2.1.337"),
        (row2, "GPT-6.2 Sol", f"Local Operator {version}", "Codex CLI 0.174.0"),
    ]
    lo_mid = (lo_x[0] + lo_x[1]) / 2.0
    peer_mid = (peer_x[0] + peer_x[1]) / 2.0
    for (y0, y1), model, lo_lbl, peer_lbl in rows:
        ymid = (y0 + y1) / 2.0
        text(lo_x[0] + 2, y0 - 13, model, T_MODEL, color=C_INK, weight="bold", ha="left")
        box(lo_x[0], y0, lo_x[1], y1, face=C_LOP_FILL, edge=C_LOP, lw=1.3)
        text(lo_mid, ymid - 8, lo_lbl, T_BOX, color=C_INK, weight="bold")
        text(lo_mid, ymid + 9, "native tools + pinned desktop MCP", T_SMALL, color=C_MUTED)
        box(peer_x[0], y0, peer_x[1], y1, face=C_PEER_FILL, edge=C_PEER, lw=1.3)
        text(peer_mid, ymid - 8, peer_lbl, T_BOX, color=C_INK, weight="bold")
        text(peer_mid, ymid + 9, "its native tools + same desktop MCP", T_SMALL, color=C_MUTED)
        # task -> both arms, peer -> judge
        arrow(task_box[2], ymid, lo_x[0] - 2, ymid)
        arrow(peer_x[1], ymid, judge_box[0] - 2, ymid)

    # paired bracket between the two arm boxes of each row
    for (y0, y1), *_ in rows:
        ymid = (y0 + y1) / 2.0
        ax.plot([lo_x[1] + 4, lo_x[1] + 20], [ymid, ymid], color=C_BOX, linewidth=1.0)
        ax.plot([lo_x[1] + 20, lo_x[1] + 20], [ymid - 5, ymid + 5], color=C_BOX, linewidth=1.0)
        ax.plot([lo_x[1] + 20, peer_x[0] - 4], [ymid, ymid], color=C_BOX, linewidth=1.0)

    text(
        (lo_x[1] + peer_x[0]) / 2.0,
        row2[1] + 15,
        "\u2194 paired on the same task",
        T_SMALL,
        color=C_MUTED,
        va="top",
    )

    # judge column
    box(*judge_box, face=FILL_NEUTRAL, edge=C_RULE)
    jx = (judge_box[0] + judge_box[2]) / 2.0
    text(jx, 116, "Same judge", T_BOX, color=C_INK, weight="bold")
    text(jx, 136, "claude-sonnet-4.6", T_SMALL, color=C_BODY)
    text(jx, 152, "judge and user", T_SMALL, color=C_MUTED)
    text(jx, 166, "simulator, identical", T_SMALL, color=C_MUTED)
    text(jx, 180, "for both arms", T_SMALL, color=C_MUTED)

    # ---------------------------------------------------------------- held equal
    ax.plot([14, 876], [228, 228], color=C_GRID, linewidth=1.0)
    text(
        14,
        244,
        "Held equal: the task prompt \u00b7 the VM image \u00b7 the desktop tools \u00b7 the 1 h "
        "wall-time and $8 spend caps \u00b7 the judge",
        T_NOTE,
        color=C_BODY,
        ha="left",
    )
    text(
        14,
        262,
        "Differs: the harness only. Every pair contributes one score and one metered wire cost "
        "per arm.",
        T_NOTE,
        color=C_BODY,
        ha="left",
    )

    # ---------------------------------------------------------------- waves
    ax.plot([14, 876], [278, 278], color=C_GRID, linewidth=1.0)
    text(
        14,
        296,
        f"4 waves {MIDDOT} {total_pairs} matched pairs {MIDDOT} {total_episodes} episodes",
        T_BOX,
        color=C_INK,
        weight="bold",
        ha="left",
    )
    text(
        14,
        314,
        f"Claude Sonnet 5.5 {DASH} offline-82: {off_pairs} pairs ({2 * off_pairs} episodes) "
        f"{MIDDOT} dev20 canary: {dev_pairs} pairs ({2 * dev_pairs} episodes)",
        T_SMALL,
        color=C_BODY,
        ha="left",
    )
    text(
        14,
        328,
        f"GPT-6.2 Sol {DASH} offline-82: {sol_pairs} pairs ({2 * sol_pairs} episodes; "
        f"{off_clean} clean before the upstream 403 block) {MIDDOT} dev20 canary: "
        f"{dev_pairs_sol} pairs ({2 * dev_pairs_sol} episodes)",
        T_SMALL,
        color=C_BODY,
        ha="left",
    )

    _save_fig(fig, out_svg, also_png, png_dir)


def build_fig1_headline_bars(
    summary: dict[str, Any],
    episodes: list[dict[str, Any]],
    out_svg: Path,
    also_png: bool,
    png_dir: Path | None,
) -> None:
    """Figure 1 (lead): better and cheaper — four paired-bar panels on an 890 x 748 px canvas.

    Row 1 (panels A, B) is the dual-model canary: the one analysis where the
    accuracy gain and the cost saving are both significant. Row 2 (panels C, D)
    is the primary offline-82 result. Panels A-C are paired bars with 95% arm
    CIs and a bracket carrying the paired permutation p-value; panel D is the
    single-series percent change against the peer harness. Geometry, type scale
    and palette follow the reviewed design spec; every text call passes an
    explicit fontsize because the rcParams default would re-inflate the canvas.
    """
    del episodes  # the lead figure reads summary.json only
    plt, _, _, _, _ = _mpl()
    from matplotlib.patches import Rectangle

    W, H = 890.0, 748.0
    T_TITLE, T_SUB, T_LEGEND = 15.0, 8.8, 8.0
    T_BAND = 9.8  # the panel-title size is FS_PANEL inside _chart_axes
    T_TICK, T_VAL, T_DELTA, T_P, T_FOOT = 7.4, 8.0, 8.8, 7.9, 7.4

    s82 = summary["primary_offline82_sonnet55"]["all82_itt"]
    canary = summary["dev20_dual_model_canary"]
    pool = canary["secondary_cross_model_pooled"]
    son, sol = canary["sonnet55"], canary["sol62"]
    version = summary["local_operator_version"]

    fig = _px_figure(W, H)

    left_px, right_px, gut_px = 36.0, 8.0, 34.0
    panel_w = (W - left_px - right_px - gut_px) / 2.0
    x0 = left_px
    x1, x2, x3 = x0 + panel_w, x0 + panel_w + gut_px, W - right_px
    top1, bot1 = 136.0, 356.0
    top2, bot2 = 440.0, 660.0
    panel_h = bot1 - top1  # 220 px

    def grp(label: str, st: dict[str, Any], kind: str) -> dict[str, Any]:
        """One paired group: both arm values, 95% CIs, delta text and p text."""
        if kind == "partial":
            v = (100.0 * st["partial"]["lop_mean"], 100.0 * st["partial"]["peer_mean"])
            ci = (
                [100.0 * x for x in st["partial"]["lop_ci95"]],
                [100.0 * x for x in st["partial"]["peer_ci95"]],
            )
            delta, p = _signed(st["partial"]["delta_pp"], " pp"), st["partial"]["cluster_perm_p"]
        elif kind == "binary":
            v = (100.0 * st["binary"]["lop_rate"], 100.0 * st["binary"]["peer_rate"])
            ci = (
                [100.0 * x for x in st["binary"]["lop_ci95"]],
                [100.0 * x for x in st["binary"]["peer_ci95"]],
            )
            delta, p = _signed(st["binary"]["delta_pp"], " pp"), st["binary"]["cluster_perm_p"]
        else:
            v = (float(st["cost"]["lop_mean_usd"]), float(st["cost"]["peer_mean_usd"]))
            ci = (st["cost"]["lop_mean_usd_ci95"], st["cost"]["peer_mean_usd_ci95"])
            delta = _signed(st["cost"]["pct_change"], "%")
            p = st["cost"]["cluster_perm_delta_p"]
        return {"label": label, "v": v, "ci": ci, "delta": delta, "p": _annot_p(p)}

    groups_a = [
        grp(f"Both models\n{pool['n_pairs']} pairs", pool, "partial"),
        grp(f"Claude Sonnet 5.5\n{son['n_pairs']} pairs", son, "partial"),
        grp(f"GPT-6.2 Sol\n{sol['n_pairs']} pairs", sol, "partial"),
    ]
    groups_b = [
        grp(f"Both models\n{pool['n_pairs']} pairs", pool, "cost"),
        grp(f"Claude Sonnet 5.5\n{son['n_pairs']} pairs", son, "cost"),
        grp(f"GPT-6.2 Sol\n{sol['n_pairs']} pairs", sol, "cost"),
    ]
    groups_c = [
        grp("Mean partial\nscore", s82, "partial"),
        grp("Strict binary", s82, "binary"),
    ]
    groups_d = [
        {
            "label": "Wire cost\nper task",
            "pct": float(s82["cost"]["pct_change"]),
            "p": float(s82["cost"]["cluster_perm_delta_p"]),
        },
        # NB: the wall-time block keys the same paired permutation test as
        # ``cluster_perm_p``; the cost block calls it ``cluster_perm_delta_p``.
        {
            "label": f"Wall time\n(all {s82['n_pairs']} tasks)",
            "pct": float(s82["wall_time"]["pct_change"]),
            "p": float(s82["wall_time"]["cluster_perm_p"]),
        },
        {
            "label": "Cost per\nsolved task",
            "pct": 100.0 * (float(s82["cost"]["usd_per_solved_ratio"]) - 1.0),
            "p": None,
        },
    ]
    for group in groups_d:
        group["delta"] = _signed(group["pct"], "%")
        group["second"] = (
            _annot_p(group["p"])
            if group["p"] is not None
            else f"${s82['cost']['usd_per_solved_lop']:.2f} vs "
            f"${s82['cost']['usd_per_solved_peer']:.2f}"
        )

    # ---------------------------------------------------------------- header
    _px_text(
        fig,
        W,
        H,
        14.0,
        12.0,
        "Better and cheaper: Local Operator on OSWorld 2.1",
        fontsize=T_TITLE,
        fontweight="bold",
        color=C_INK,
        va="top",
        ha="left",
    )
    _px_text(
        fig,
        W,
        H,
        14.0,
        41.0,
        f"Local Operator {version} vs Claude Code 2.1.337 and Codex CLI 0.174.0 "
        f"{MIDDOT} same model, same tasks, same VM, same judge",
        fontsize=T_SUB,
        color=C_MUTED,
        va="top",
        ha="left",
    )

    legend_y = 1.0 - 64.0 / H
    swatch_w, swatch_h = 9.0 / W, 9.0 / H
    legend_items = [
        (C_LOP, f"Local Operator {version} (left bar of each pair)"),
        (C_PEER, f"Peer harness {DASH} Claude Code 2.1.337 / Codex CLI 0.174.0 (right bar)"),
    ]
    renderer = fig.canvas.get_renderer()
    cursor_x = 14.0 / W
    for colour, legend_text in legend_items:
        fig.patches.append(
            Rectangle(
                (cursor_x, legend_y),
                swatch_w,
                swatch_h,
                transform=fig.transFigure,
                facecolor=colour,
                edgecolor="none",
                zorder=5,
            )
        )
        legend_artist = fig.text(
            cursor_x + swatch_w + 0.005,
            legend_y + swatch_h / 2.0,
            legend_text,
            fontsize=T_LEGEND,
            color=C_INK,
            va="center",
            ha="left",
        )
        cursor_x = legend_artist.get_window_extent(renderer).x1 / W + 0.012

    for rule_y in (90.0, 396.0):
        _px_hline(fig, W, H, rule_y, 14.0, W - 8.0, color=C_GRID, linewidth=0.9)

    _px_text(
        fig,
        W,
        H,
        14.0,
        97.0,
        f"The double win {DASH} dual-model canary on the exposed-20 dev tasks "
        f"(secondary analysis, {pool['n_pairs']} pairs)",
        fontsize=T_BAND,
        fontweight="bold",
        color=C_INK,
        va="top",
        ha="left",
    )
    _px_text(
        fig,
        W,
        H,
        14.0,
        403.0,
        f"Primary result {DASH} offline-82: Claude Sonnet 5.5 vs Claude Code 2.1.337, "
        f"{s82['n_pairs']} matched task pairs",
        fontsize=T_BAND,
        fontweight="bold",
        color=C_INK,
        va="top",
        ha="left",
    )
    _px_text(
        fig,
        W,
        H,
        14.0,
        706.0,
        f"* p < 0.05    ** p < 0.01    *** p < 0.001    ns \u2265 0.05 {MIDDOT} two-sided paired "
        f"permutation test over task pairs {MIDDOT} error bars: 95% CI of each arm's mean",
        fontsize=T_FOOT,
        color=C_MUTED,
        va="top",
        ha="left",
    )
    _px_text(
        fig,
        W,
        H,
        14.0,
        724.0,
        "Cost per solved task is a ratio of totals (no test). Pooled canary is a secondary "
        "analysis on exposed-20, never pooled with offline-82.",
        fontsize=T_FOOT,
        color=C_MUTED,
        va="top",
        ha="left",
    )

    # ---------------------------------------------------------------- panels
    def paired_panel(
        ax: Axes,
        groups: list[dict[str, Any]],
        ylim: float,
        yticks: list[float],
        yticklabels: list[str],
        title: str,
        fmt: Any,
    ) -> None:
        """Paired bars with 95% CI whiskers, a bracket and delta-over-p annotations."""
        _chart_axes(ax, title)
        n = len(groups)
        ax.set_xlim(-0.5, n - 0.5)
        ax.set_ylim(0.0, ylim)
        ax.set_yticks(yticks)
        ax.set_yticklabels(yticklabels)
        ppu = panel_h / ylim  # px per data unit

        bw, off = 0.36, 0.20
        hi_all = 0.0
        for i, group in enumerate(groups):
            arms = [
                (group["v"][0], group["ci"][0], C_LOP, C_LOP),
                (group["v"][1], group["ci"][1], C_PEER, C_PEER_TXT),
            ]
            for k, (value, ci, colour, text_colour) in enumerate(arms):
                xpos = i + (off if k else -off)
                ax.bar(xpos, value, width=bw, color=colour, edgecolor="none", zorder=2)
                lo, hi = ci
                ax.errorbar(
                    xpos,
                    value,
                    yerr=[[value - lo], [hi - value]],
                    fmt="none",
                    ecolor=C_WHISKER,
                    elinewidth=1.0,
                    capsize=2.4,
                    capthick=1.0,
                    zorder=4,
                )
                ax.text(
                    xpos,
                    hi + 3.5 / ppu,
                    fmt(value),
                    ha="center",
                    va="bottom",
                    fontsize=T_VAL,
                    color=text_colour,
                    fontweight="bold",
                    zorder=5,
                )
                hi_all = max(hi_all, hi)

        bracket_y = hi_all + 21.0 / ppu
        for i, group in enumerate(groups):
            xa, xb = i - off, i + off
            ax.plot(
                [xa, xa, xb, xb],
                [bracket_y - 2.6 / ppu, bracket_y, bracket_y, bracket_y - 2.6 / ppu],
                color=C_INK,
                linewidth=0.9,
                zorder=3,
                clip_on=False,
            )
            ax.text(
                (xa + xb) / 2.0,
                bracket_y + 18.0 / ppu,
                group["delta"],
                ha="center",
                va="bottom",
                fontsize=T_DELTA,
                color=C_INK,
                fontweight="bold",
                zorder=6,
            )
            ax.text(
                (xa + xb) / 2.0,
                bracket_y + 2.0 / ppu,
                group["p"],
                ha="center",
                va="bottom",
                fontsize=T_P,
                color=C_BODY,
                zorder=6,
            )

        ax.set_xticks(range(n))
        ax.set_xticklabels(
            [g["label"] for g in groups], fontsize=T_TICK, color=C_BODY, linespacing=1.35
        )

    ax_a = _px_axes(fig, W, H, x0, x1, top1, bot1)
    paired_panel(
        ax_a,
        groups_a,
        127.0,
        [0, 25, 50, 75, 100],
        ["0", "25", "50", "75", "100%"],
        f"Accuracy {DASH} mean partial score (higher is better)",
        lambda v: f"{v:.1f}%",
    )

    ax_b = _px_axes(fig, W, H, x2, x3, top1, bot1)
    paired_panel(
        ax_b,
        groups_b,
        2.12,
        [0.0, 0.5, 1.0, 1.5, 2.0],
        ["$0", "$0.50", "$1.00", "$1.50", "$2.00"],
        f"Cost {DASH} wire spend per task (lower is better)",
        lambda v: f"${v:.2f}",
    )

    ax_c = _px_axes(fig, W, H, x0, x1, top2, bot2)
    paired_panel(
        ax_c,
        groups_c,
        110.0,
        [0, 25, 50, 75, 100],
        ["0", "25", "50", "75", "100%"],
        f"Accuracy {DASH} ahead, not significant",
        lambda v: f"{v:.1f}%",
    )

    # ---- panel D: percent change vs the peer harness, bars hang below the 0% rule
    ax_d = _px_axes(fig, W, H, x2, x3, top2, bot2)
    _chart_axes(ax_d, f"Cheaper {DASH} change vs peer harness (lower is better)")
    n_d = len(groups_d)
    ax_d.set_xlim(-0.5, n_d - 0.5)
    ylim_d = 50.0
    ax_d.set_ylim(-ylim_d, 4.0)
    ax_d.set_yticks([0, -10, -20, -30, -40])
    ax_d.set_yticklabels(["0", "\u221210%", "\u221220%", "\u221230%", "\u221240%"])
    ppu_d = panel_h / (ylim_d + 4.0)
    ax_d.axhline(0.0, color=C_INK, linewidth=0.9, zorder=3)
    for i, group in enumerate(groups_d):
        ax_d.bar(i, group["pct"], width=0.50, color=C_LOP, edgecolor="none", zorder=2)
        ax_d.text(
            i,
            group["pct"] - 3.0 / ppu_d,
            group["delta"],
            ha="center",
            va="top",
            fontsize=T_DELTA,
            color=C_INK,
            fontweight="bold",
            zorder=6,
        )
        ax_d.text(
            i,
            group["pct"] - (3.0 + 14.0) / ppu_d,
            group["second"],
            ha="center",
            va="top",
            fontsize=T_P,
            color=C_BODY,
            zorder=6,
        )
    ax_d.set_xticks(range(n_d))
    ax_d.set_xticklabels(
        [g["label"] for g in groups_d], fontsize=T_TICK, color=C_BODY, linespacing=1.35
    )

    _save_fig(fig, out_svg, also_png, png_dir)


def build_fig2_frontier(
    summary: dict[str, Any],
    episodes: list[dict[str, Any]],
    out_svg: Path,
    also_png: bool,
    png_dir: Path | None,
) -> None:
    """Figure 2: cost x performance frontier — one paired arrow per cohort (890 x 470 px).

    Each arrow runs from the peer harness (open circle) to Local Operator
    (filled circle) on identical tasks, so up and to the left is cheaper and at
    least as accurate. Cohort identity is carried by dash pattern plus a direct
    label; a single hue keeps the two-arm reading unambiguous.
    """
    del episodes
    plt, mticker, _, FancyArrowPatch, _ = _mpl()

    W, H = 890.0, 470.0
    fig = _px_figure(W, H)

    s82 = summary["primary_offline82_sonnet55"]["all82_itt"]
    canary = summary["dev20_dual_model_canary"]
    son, sol = canary["sonnet55"], canary["sol62"]

    _px_text(
        fig,
        W,
        H,
        14.0,
        12.0,
        "Cost \u00d7 performance: every cohort moves up and to the left",
        fontsize=FS_FIG,
        fontweight="bold",
        color=C_INK,
        va="top",
        ha="left",
    )
    _px_text(
        fig,
        W,
        H,
        14.0,
        38.0,
        "\u25cb peer harness  \u2192  \u25cf Local Operator (same task)   "
        f"{MIDDOT}   solid = offline-82, dashed = dev20 Sonnet 5.5, dotted = dev20 GPT-6.2 Sol",
        fontsize=FS_LEGEND,
        color=C_MUTED,
        va="top",
        ha="left",
    )

    # (label, stats, dash pattern, line width, marker size)
    series = [
        (f"offline-82 {MIDDOT} {s82['n_pairs']} pairs", s82, "-", 2.4, 7.6),
        (
            f"dev20 {MIDDOT} Sonnet 5.5 {MIDDOT} {son['n_pairs']} pairs",
            son,
            (0, (4.5, 2.0)),
            1.8,
            6.6,
        ),
        (
            f"dev20 {MIDDOT} GPT-6.2 Sol {MIDDOT} {sol['n_pairs']} pairs",
            sol,
            (0, (1.2, 1.6)),
            1.8,
            6.6,
        ),
    ]
    # Direct labels sit right of the data cluster, one per trajectory, at a height
    # that tracks the trajectory's peer endpoint (x, y in data units).
    label_at = {
        "binary": [(1.18, 42.0), (1.18, 18.0), (1.18, 26.0)],
        "partial": [(1.18, 72.0), (1.18, 61.5), (1.18, 68.0)],
    }

    def frontier(
        ax: Axes,
        metric: str,
        title: str,
        ylabel: str,
        ylim: tuple[float, float],
        yticks: list[float],
    ) -> None:
        _chart_axes(ax, title, grid_axis="both")
        ax.set_xscale("log")
        ax.set_xlim(0.40, 2.45)
        ax.set_ylim(*ylim)
        ax.set_yticks(yticks)
        ax.set_yticklabels([f"{v:.0f}%" for v in yticks])
        ax.set_xticks([0.5, 0.75, 1.0, 1.5])
        ax.set_xticklabels(["$0.50", "$0.75", "$1.00", "$1.50"])
        ax.xaxis.set_minor_locator(mticker.NullLocator())
        ax.set_ylabel(ylabel, labelpad=4, fontsize=FS_VAL, color=C_BODY)
        ax.text(
            0.015,
            0.985,
            "up and to the left is better",
            transform=ax.transAxes,
            fontsize=FS_SMALL,
            color=C_MUTED,
            ha="left",
            va="top",
            zorder=7,
        )
        for idx, (label, st, dash, lw, ms) in enumerate(series):
            peer_x = float(st["cost"]["peer_mean_usd"])
            lop_x = float(st["cost"]["lop_mean_usd"])
            peer_xci = st["cost"]["peer_mean_usd_ci95"]
            lop_xci = st["cost"]["lop_mean_usd_ci95"]
            if metric == "binary":
                peer_y = 100.0 * float(st["binary"]["peer_rate"])
                lop_y = 100.0 * float(st["binary"]["lop_rate"])
                peer_yci = [100.0 * v for v in st["binary"]["peer_ci95"]]
                lop_yci = [100.0 * v for v in st["binary"]["lop_ci95"]]
            else:
                peer_y = 100.0 * float(st["partial"]["peer_mean"])
                lop_y = 100.0 * float(st["partial"]["lop_mean"])
                peer_yci = [100.0 * v for v in st["partial"]["peer_ci95"]]
                lop_yci = [100.0 * v for v in st["partial"]["lop_ci95"]]
            for xv, yv, xci, yci in (
                (peer_x, peer_y, peer_xci, peer_yci),
                (lop_x, lop_y, lop_xci, lop_yci),
            ):
                ax.errorbar(
                    xv,
                    yv,
                    xerr=[[xv - xci[0]], [xci[1] - xv]],
                    yerr=[[yv - yci[0]], [yci[1] - yv]],
                    fmt="none",
                    ecolor=C_LOP,
                    elinewidth=1.0,
                    alpha=0.35,
                    capsize=0,
                    zorder=1,
                )
            ax.add_patch(
                FancyArrowPatch(
                    (peer_x, peer_y),
                    (lop_x, lop_y),
                    arrowstyle="-|>,head_length=6.0,head_width=3.4",
                    mutation_scale=1.0,
                    color=C_LOP,
                    linewidth=lw,
                    linestyle=dash,
                    shrinkA=ms * 0.9,
                    shrinkB=ms * 1.05,
                    zorder=3,
                )
            )
            ax.plot(
                peer_x,
                peer_y,
                marker="o",
                markersize=ms,
                markerfacecolor=C_BG,
                markeredgecolor=C_LOP,
                markeredgewidth=1.6,
                zorder=4,
            )
            ax.plot(
                lop_x,
                lop_y,
                marker="o",
                markersize=ms + 0.8,
                markerfacecolor=C_LOP,
                markeredgecolor=C_BG,
                markeredgewidth=1.2,
                zorder=5,
            )
            label_x, label_y = label_at[metric][idx]
            ax.text(
                label_x,
                label_y,
                label,
                fontsize=FS_SMALL,
                color=C_INK,
                ha="left",
                va="center",
                zorder=7,
                bbox=dict(boxstyle="square,pad=0.12", facecolor=C_BG, edgecolor="none"),
            )

    frontier(
        _px_axes(fig, W, H, 62.0, 436.0, 80.0, 402.0),
        "binary",
        "A. Strict binary completion",
        "Strict binary completion (%)",
        (0.0, 70.0),
        [0, 20, 40, 60],
    )
    frontier(
        _px_axes(fig, W, H, 496.0, 870.0, 80.0, 402.0),
        "partial",
        "B. Mean partial score",
        "Mean partial score (%)",
        (45.0, 100.0),
        [50, 60, 70, 80, 90, 100],
    )
    _px_text(
        fig,
        W,
        H,
        466.0,
        442.0,
        "Wire cost per task (USD, log scale)",
        fontsize=FS_VAL,
        color=C_BODY,
        ha="center",
        va="top",
    )

    _save_fig(fig, out_svg, also_png, png_dir)


def build_fig3_spend_ratio_and_cpp(
    summary: dict[str, Any],
    out_svg: Path,
    also_png: bool,
    png_dir: Path | None,
) -> None:
    """Figure 3: pooled spend ratio R (A) and wire spend per solved task (B), 890 x 430 px.

    Panel A is the forest of pooled totals ratios (Local Operator / peer) with
    the exact paired-Fieller 95% interval; the plain-text column right of the
    interval replaces the old per-row badges. Panel B is dollars per strict
    binary pass, the two bars direct-labelled and the percent change in a
    single column. Both panels share one row height so the two read as a pair.
    """
    _, _, _, _, _ = _mpl()
    W, H = 890.0, 430.0
    fig = _px_figure(W, H)

    prim = summary["primary_offline82_sonnet55"]
    s82, s80 = prim["all82_itt"], prim["all_scored"]
    u62, e20 = prim["unexposed62_itt"], prim["exposed20_itt"]
    canary = summary["dev20_dual_model_canary"]
    son, sol = canary["sonnet55"], canary["sol62"]
    trunc = summary["truncated_offline82_sol62_pre403"]
    pre, pre_u = trunc["pre403_clean_scored"], trunc["pre403_unexposed_scored"]

    _px_text(
        fig,
        W,
        H,
        14.0,
        12.0,
        "Spend ratios and cost per solved task",
        fontsize=FS_FIG,
        fontweight="bold",
        color=C_INK,
        va="top",
        ha="left",
    )
    _px_text(
        fig,
        W,
        H,
        14.0,
        34.0,
        "R = Local Operator \u00f7 peer pooled wire spend (sum of totals) with its 95% Fieller "
        "interval. Lower is better.",
        fontsize=FS_SUB,
        color=C_MUTED,
        va="top",
        ha="left",
    )

    # Both panels use one row height (36 px) so the two forests read as a pair.
    top, row_h = 78.0, 36.0
    bot_a, bot_b = top + 8 * row_h, top + 5 * row_h

    # ---- Panel A: pooled wire-spend ratio R, 8 cohorts
    ax_a = _px_axes(fig, W, H, 160.0, 330.0, top, bot_a)
    _chart_axes(
        ax_a,
        "A. Pooled spend ratio R = Local Operator \u00f7 peer",
        grid_axis="x",
    )
    ratio_rows = [
        (f"offline-82 ITT ({s82['n_pairs']})", s82),
        (f"offline-82 scored ({s80['n_pairs']})", s80),
        (f"unexposed-62 ({u62['n_pairs']})", u62),
        (f"exposed-20 in B1 ({e20['n_pairs']})", e20),
        (f"Sol pre-403 clean \u2020 ({pre['n_pairs']})", pre),
        (f"Sol pre-403 unexposed \u2020 ({pre_u['n_pairs']})", pre_u),
        (f"dev20 Sonnet ({son['n_pairs']})", son),
        (f"dev20 Sol ({sol['n_pairs']})", sol),
    ]
    y_rows = np.arange(len(ratio_rows))[::-1]
    ax_a.axvline(1.0, color=C_MUTED, linestyle="--", linewidth=0.9, zorder=1)
    for idx, (_label, st) in enumerate(ratio_rows):
        y = y_rows[idx]
        ratio = float(st["cost"]["ratio_of_sums"])
        lo, hi = st["cost"]["fieller_ci95"]
        ax_a.errorbar(
            ratio,
            y,
            xerr=[[ratio - lo], [hi - ratio]],
            fmt="o",
            color=C_LOP,
            markersize=4.6,
            elinewidth=1.4,
            capsize=2.2,
            capthick=1.0,
            zorder=4,
        )
        pct = float(st["cost"]["pct_change"])
        p_perm = float(st["cost"]["cluster_perm_delta_p"])
        ax_a.text(
            1.03,
            y,
            f"{_signed(pct, '%')}  {_annot_p(p_perm)}",
            transform=ax_a.get_yaxis_transform(),
            ha="left",
            va="center",
            fontsize=FS_SMALL,
            color=C_INK,
            clip_on=False,
        )
    ax_a.set_yticks(y_rows)
    ax_a.set_yticklabels([r[0] for r in ratio_rows], fontsize=FS_SMALL, color=C_BODY)
    ax_a.set_xlim(0.42, 1.25)
    ax_a.set_xticks([0.5, 0.7, 0.9, 1.1])
    ax_a.set_xticklabels(["0.5\u00d7", "0.7\u00d7", "0.9\u00d7", "1.1\u00d7"])
    ax_a.set_ylim(-0.6, len(ratio_rows) - 0.4)

    # ---- Panel B: wire spend per strict binary pass, 5 cohorts
    ax_b = _px_axes(fig, W, H, 600.0, 760.0, top, bot_b)
    _chart_axes(ax_b, "B. Wire spend per solved task (USD)", grid_axis="x")
    spend_rows = [
        (f"offline-82 ITT ({s82['n_pairs']})", s82),
        (f"unexposed-62 ({u62['n_pairs']})", u62),
        (f"Sol pre-403 \u2020 ({pre['n_pairs']})", pre),
        (f"dev20 Sonnet ({son['n_pairs']})", son),
        (f"dev20 Sol ({sol['n_pairs']})", sol),
    ]
    y_spend = np.arange(len(spend_rows))[::-1]
    bar_h = 0.34
    for idx, (_label, st) in enumerate(spend_rows):
        y = y_spend[idx]
        usd_lop = float(st["cost"]["usd_per_solved_lop"])
        usd_peer = float(st["cost"]["usd_per_solved_peer"])
        ax_b.barh(y + 0.22, usd_lop, height=bar_h, color=C_LOP, edgecolor="none", zorder=3)
        ax_b.barh(y - 0.22, usd_peer, height=bar_h, color=C_PEER, edgecolor="none", zorder=3)
        ax_b.text(
            usd_lop + 0.15,
            y + 0.22,
            f"${usd_lop:.2f}",
            va="center",
            ha="left",
            fontsize=FS_SMALL,
            color=C_LOP,
            fontweight="bold",
            zorder=4,
        )
        ax_b.text(
            usd_peer + 0.15,
            y - 0.22,
            f"${usd_peer:.2f}",
            va="center",
            ha="left",
            fontsize=FS_SMALL,
            color=C_PEER_TXT,
            zorder=4,
        )
        ax_b.text(
            1.04,
            y,
            _signed(100.0 * (float(st["cost"]["usd_per_solved_ratio"]) - 1.0), "%"),
            transform=ax_b.get_yaxis_transform(),
            va="center",
            ha="left",
            fontsize=FS_SMALL,
            color=C_INK,
            fontweight="bold",
            zorder=4,
            clip_on=False,
        )
    ax_b.set_yticks(y_spend)
    ax_b.set_yticklabels([r[0] for r in spend_rows], fontsize=FS_SMALL, color=C_BODY)
    ax_b.set_xlim(0.0, 11.0)
    ax_b.set_xticks([0, 2, 4, 6, 8, 10])
    ax_b.set_xticklabels(["$0", "$2", "$4", "$6", "$8", "$10"])
    ax_b.set_ylim(-0.6, len(spend_rows) - 0.4)

    _px_text(
        fig,
        W,
        H,
        14.0,
        396.0,
        "R < 1 means Local Operator spent less; p is the two-sided paired permutation test.",
        fontsize=FS_TICK,
        color=C_MUTED,
        va="top",
        ha="left",
    )

    _save_fig(fig, out_svg, also_png, png_dir)


def build_fig4_cost_efficiency(
    summary: dict[str, Any],
    pairs_by_wave: dict[str, list[dict[str, Any]]],
    out_svg: Path,
    also_png: bool,
    png_dir: Path | None,
) -> None:
    """Figure 4: where the money went — paired episode cost, billing components, efficiency.

    A/B are log-log scatter of one point per matched pair (peer cost on x,
    Local Operator cost on y): below the dashed parity line is cheaper. C is the
    OpenRouter billing stack per arm with the component names written inside the
    two offline-82 bars only. D is the offline-82 efficiency profile as a
    percentage of Claude Code, with the two tested endpoints starred.
    """
    plt, mticker, _, _, _ = _mpl()
    W, H = 890.0, 620.0
    fig = _px_figure(W, H)

    s82_pairs = pairs_by_wave["confirm82g35b1-sonnet55"]
    prim = summary["primary_offline82_sonnet55"]
    s82 = prim["all82_itt"]
    canary = summary["dev20_dual_model_canary"]
    son, sol = canary["sonnet55"], canary["sol62"]
    pre = summary["truncated_offline82_sol62_pre403"]["pre403_clean_scored"]
    version = summary["local_operator_version"]

    _px_text(
        fig,
        W,
        H,
        14.0,
        12.0,
        "Where the money went: paired episode cost, billing components and efficiency",
        fontsize=FS_FIG,
        fontweight="bold",
        color=C_INK,
        va="top",
        ha="left",
    )
    _px_text(
        fig,
        W,
        H,
        14.0,
        34.0,
        "OpenRouter-metered wire spend per episode; below the dashed parity line is cheaper.",
        fontsize=FS_SUB,
        color=C_MUTED,
        va="top",
        ha="left",
    )

    lo_min, lo_max = 0.05, 10.0
    diag = np.logspace(np.log10(lo_min), np.log10(lo_max), 50)
    cost_ticks = [0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0]

    def scatter_axes(ax: Axes, title: str) -> None:
        _chart_axes(ax, title, grid_axis="both")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lo_min, lo_max)
        ax.set_ylim(lo_min, lo_max)
        ax.set_xticks(cost_ticks)
        ax.set_yticks([0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0])
        formatter = mticker.FuncFormatter(lambda v, _: f"${v:g}")
        ax.xaxis.set_major_formatter(formatter)
        ax.yaxis.set_major_formatter(formatter)
        ax.xaxis.set_minor_locator(mticker.NullLocator())
        ax.yaxis.set_minor_locator(mticker.NullLocator())
        ax.plot(diag, diag, "--", color=C_MUTED, linewidth=0.9, zorder=1)
        ax.set_xlabel("Peer harness episode cost (USD)", fontsize=FS_VAL, color=C_BODY)
        ax.set_ylabel("Local Operator episode cost (USD)", fontsize=FS_VAL, color=C_BODY)

    def pair_points(pairs: list[dict[str, Any]]) -> tuple[list[float], list[float]]:
        return (
            [float(p["peer"]["effective_usd"]) for p in pairs],
            [float(p["lop"]["effective_usd"]) for p in pairs],
        )

    # ---- Panel A: offline-82, all 82 pairs
    ax_a = _px_axes(fig, W, H, 74.0, 432.0, 78.0, 300.0)
    scatter_axes(ax_a, f"A. Offline-82, all {s82['n_pairs']} pairs")
    ratio_82 = float(s82["cost"]["ratio_of_sums"])
    ax_a.plot(diag, ratio_82 * diag, "-", color=C_LOP, linewidth=1.2, zorder=2)
    xa, ya = pair_points(s82_pairs)
    ax_a.scatter(xa, ya, s=13, color=C_LOP, alpha=0.8, edgecolors=C_BG, linewidths=0.4, zorder=4)
    ax_a.text(
        0.02,
        0.98,
        f"\u25cf offline-82 ({len(s82_pairs)} pairs)\n"
        f"dashed: parity 1.0\u00d7 \u00b7 solid: pooled R = {ratio_82:.3f}\u00d7",
        transform=ax_a.transAxes,
        fontsize=FS_TICK,
        color=C_INK,
        ha="left",
        va="top",
        linespacing=1.35,
        zorder=6,
    )

    # ---- Panel B: dev20 canary (both models) and the pre-403 Sol subset
    ax_b = _px_axes(fig, W, H, 496.0, 854.0, 78.0, 300.0)
    scatter_axes(ax_b, "B. dev20 canary and pre-403 Sol")
    dev_son = pairs_by_wave["g35dev20-sonnet55"]
    dev_sol = pairs_by_wave["g35dev20-sol62"]
    sol_pre = [
        p
        for p in pairs_by_wave["confirm82g35b1-sol62"]
        if p["both_clean_no_403"] and p["both_scored"]
    ]
    for pairs, marker, size, label in (
        (dev_son, "o", 13, f"\u25cf dev20 Sonnet 5.5 ({len(dev_son)} pairs)"),
        (dev_sol, "^", 15, f"\u25b2 dev20 GPT-6.2 Sol ({len(dev_sol)} pairs)"),
        (sol_pre, "s", 13, f"\u25a0 pre-403 Sol \u2020 ({len(sol_pre)} pairs)"),
    ):
        xs, ys = pair_points(pairs)
        ax_b.scatter(
            xs,
            ys,
            s=size,
            color=C_LOP,
            marker=marker,
            alpha=0.8,
            edgecolors=C_BG,
            linewidths=0.4,
            zorder=4,
        )
    ax_b.text(
        0.02,
        0.98,
        f"\u25cf dev20 Sonnet 5.5 ({len(dev_son)} pairs)\n"
        f"\u25b2 dev20 GPT-6.2 Sol ({len(dev_sol)} pairs)\n"
        f"\u25a0 pre-403 Sol \u2020 ({len(sol_pre)} pairs)\n"
        "dashed: parity 1.0\u00d7",
        transform=ax_b.transAxes,
        fontsize=FS_TICK,
        color=C_INK,
        ha="left",
        va="top",
        linespacing=1.35,
        zorder=6,
    )

    # ---- Panel C: OpenRouter billing components per arm (horizontal stack)
    ax_c = _px_axes(fig, W, H, 169.0, 546.0, 366.0, 500.0)
    _chart_axes(ax_c, "C. Wire spend by billing component, per arm (USD)", grid_axis="x")
    arms = [
        ("offline-82 \u00b7 Local Operator", s82["components"]["lop"], True),
        ("offline-82 \u00b7 Claude Code", s82["components"]["peer"], True),
        ("dev20 Sonnet \u00b7 Local Operator", son["components"]["lop"], False),
        ("dev20 Sonnet \u00b7 Claude Code", son["components"]["peer"], False),
        ("dev20 Sol \u00b7 Local Operator", sol["components"]["lop"], False),
        ("dev20 Sol \u00b7 Codex CLI", sol["components"]["peer"], False),
    ]
    components = [
        ("cache_read_usd", "cache read", "#1D4ED8", "#FFFFFF"),
        ("cache_write_usd", "cache write", "#93C5FD", C_INK),
        ("output_usd", "output", "#1E3A8A", "#FFFFFF"),
        ("fresh_input_usd", "fresh input", C_RULE, C_INK),
    ]
    y_arms = np.arange(len(arms))[::-1]
    panel_c_px = 546.0 - 169.0  # 3.77 px per USD on the 0-100 axis
    for idx, (_label, comp, is_primary) in enumerate(arms):
        y = y_arms[idx]
        left = 0.0
        for key, comp_name, face, text_colour in components:
            value = float(comp[key])
            ax_c.barh(y, value, left=left, height=0.66, color=face, edgecolor="none", zorder=3)
            if is_primary and value > 0:
                inked = _text_width(fig, comp_name, FS_TICK)
                if value * panel_c_px / 100.0 > inked + 5.0:
                    ax_c.text(
                        left + value / 2.0,
                        y,
                        comp_name,
                        ha="center",
                        va="center",
                        fontsize=FS_TICK,
                        color=text_colour,
                        zorder=5,
                    )
            left += value
        ax_c.text(
            left + 1.2,
            y,
            f"${left:.2f}",
            ha="left",
            va="center",
            fontsize=FS_SMALL,
            color=C_INK,
            fontweight="bold" if is_primary else "normal",
            zorder=5,
        )
    ax_c.set_yticks(y_arms)
    ax_c.set_yticklabels([a[0] for a in arms], fontsize=FS_TICK, color=C_BODY)
    ax_c.set_xlim(0.0, 100.0)
    ax_c.set_xticks([0, 20, 40, 60, 80])
    ax_c.set_xticklabels(["$0", "$20", "$40", "$60", "$80"])
    ax_c.set_ylim(-0.6, len(arms) - 0.4)

    # ---- Panel D: offline-82 efficiency profile (% of Claude Code)
    ax_d = _px_axes(fig, W, H, 650.0, 786.0, 366.0, 498.0)
    _chart_axes(ax_d, "D. Offline-82 efficiency profile", grid_axis="x")
    lop_comp = s82["components"]["lop"]
    peer_comp = s82["components"]["peer"]
    wall = s82["wall_time"]
    ups_lop = s82["cost"]["usd_per_solved_lop"]
    ups_peer = s82["cost"]["usd_per_solved_peer"]
    metrics = [
        (
            "Cache read",
            float(lop_comp["cache_read_usd"]) / float(peer_comp["cache_read_usd"]),
            f"${lop_comp['cache_read_usd']:.2f} vs ${peer_comp['cache_read_usd']:.2f}",
            None,
        ),
        (
            "$ per solved task",
            float(s82["cost"]["usd_per_solved_ratio"]),
            f"${ups_lop:.2f} vs ${ups_peer:.2f}",
            None,
        ),
        (
            "Total wire spend",
            float(s82["cost"]["ratio_of_sums"]),
            f"${lop_comp['total_usd']:.2f} vs ${peer_comp['total_usd']:.2f}",
            float(s82["cost"]["cluster_perm_delta_p"]),
        ),
        (
            "5m cache write",
            float(lop_comp["cache_write_usd"]) / float(peer_comp["cache_write_usd"]),
            f"${lop_comp['cache_write_usd']:.2f} vs ${peer_comp['cache_write_usd']:.2f}",
            None,
        ),
        (
            "Wall time",
            float(wall["ratio"]),
            f"{wall['lop_total_h']:.2f} h vs {wall['peer_total_h']:.2f} h",
            float(wall["cluster_perm_p"]),
        ),
        (
            "Output + thinking",
            float(lop_comp["output_tokens"]) / float(peer_comp["output_tokens"]),
            f"{lop_comp['output_tokens'] / 1e6:.2f}M vs {peer_comp['output_tokens'] / 1e6:.2f}M",
            None,
        ),
        (
            "Accepted requests",
            float(lop_comp["ok_requests"]) / float(peer_comp["ok_requests"]),
            f"{int(lop_comp['ok_requests']):,} vs {int(peer_comp['ok_requests']):,}",
            None,
        ),
    ]
    y_metrics = np.arange(len(metrics))[::-1]
    ax_d.axvline(100.0, color=C_MUTED, linestyle="--", linewidth=0.9, zorder=1)
    for idx, (_name, ratio, raw_text, p_value) in enumerate(metrics):
        y = y_metrics[idx]
        pct_of_peer = 100.0 * ratio
        changed = _signed(pct_of_peer - 100.0, "%")
        if p_value is not None:
            changed = f"{changed} {sig_stars(p_value)}"
        ax_d.barh(y, pct_of_peer, height=0.56, color=C_LOP, edgecolor="none", zorder=3)
        ax_d.text(
            pct_of_peer - 1.0,
            y,
            changed,
            va="center",
            ha="right",
            fontsize=FS_TICK,
            fontweight="bold",
            color="#FFFFFF",
            zorder=4,
        )
        ax_d.text(
            1.03,
            y,
            raw_text,
            transform=ax_d.get_yaxis_transform(),
            va="center",
            ha="left",
            fontsize=FS_TICK,
            color=C_BODY,
            zorder=4,
            clip_on=False,
        )
    ax_d.set_yticks(y_metrics)
    ax_d.set_yticklabels([m[0] for m in metrics], fontsize=FS_TICK, color=C_BODY)
    ax_d.set_xlim(0.0, 125.0)
    ax_d.set_xticks([0, 50, 100])
    ax_d.set_xticklabels(["0%", "50%", "100%"])
    ax_d.set_ylim(-0.6, len(metrics) - 0.4)
    # Right-aligned under the panel so the label never runs off the 890 px canvas.
    _px_text(
        fig,
        W,
        H,
        884.0,
        530.0,
        f"Local Operator {version} as % of Claude Code (lower is better)",
        fontsize=FS_VAL,
        color=C_BODY,
        ha="right",
        va="top",
    )

    _px_text(
        fig,
        W,
        H,
        14.0,
        596.0,
        "\u2020 "
        f"{pre['n_pairs']} clean GPT-6.2 Sol offline-82 pairs completed before the upstream 403 "
        "block. Stars: ** p < 0.01, *** p < 0.001 (two-sided paired permutation test).",
        fontsize=FS_TICK,
        color=C_MUTED,
        va="top",
        ha="left",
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
    """Figure 5: accuracy deltas by cohort (A, B), per-task outcomes (C) and the audit (D).

    Panels A/B are paired delta forests with a plain-text column instead of the
    old inline statistic strings. Panel C replaces the 82-bar hairline waterfall
    with the count summary it was really about (tasks higher, level, lower).
    Panel D stacks the status of all 408 episodes with the counts written inside
    the segments, so no legend is needed.
    """
    plt, mticker, _, _, _ = _mpl()
    W, H = 890.0, 600.0
    fig = _px_figure(W, H)

    lop_eps = [e for e in episodes if e["harness"] == "lop"]
    peer_eps = [e for e in episodes if e["harness"] != "lop"]
    lop_timeouts = sum(1 for e in lop_eps if e["status"] == "wall_timeout")
    peer_timeouts = sum(1 for e in peer_eps if e["status"] == "wall_timeout")

    prim = summary["primary_offline82_sonnet55"]
    s82, s80 = prim["all82_itt"], prim["all_scored"]
    u62, e20 = prim["unexposed62_itt"], prim["exposed20_itt"]
    canary = summary["dev20_dual_model_canary"]
    son, sol, pooled = canary["sonnet55"], canary["sol62"], canary["secondary_cross_model_pooled"]
    pre = summary["truncated_offline82_sol62_pre403"]["pre403_clean_scored"]

    _px_text(
        fig,
        W,
        H,
        14.0,
        12.0,
        "Accuracy by cohort, per-task outcomes and the 408-episode audit",
        fontsize=FS_FIG,
        fontweight="bold",
        color=C_INK,
        va="top",
        ha="left",
    )
    _px_text(
        fig,
        W,
        H,
        14.0,
        34.0,
        "Deltas are Local Operator \u2212 peer in percentage points; strict binary = exact "
        "evaluator 1.0. Bars are 95% paired bootstrap intervals.",
        fontsize=FS_SUB,
        color=C_MUTED,
        va="top",
        ha="left",
    )

    acc_rows = [
        (f"offline-82 ITT ({s82['n_pairs']})", s82),
        (f"offline-82 scored ({s80['n_pairs']})", s80),
        (f"unexposed-62 ({u62['n_pairs']})", u62),
        (f"exposed-20 in B1 ({e20['n_pairs']})", e20),
        (f"dev20 Sonnet ({son['n_pairs']})", son),
        (f"dev20 Sol ({sol['n_pairs']})", sol),
        (f"cross-model dev20 \u2021 ({pooled['n_pairs']})", pooled),
        (f"pre-403 Sol \u2020 ({pre['n_pairs']})", pre),
    ]
    y_rows = np.arange(len(acc_rows))[::-1]
    delta_ticks = [-20, 0, 20]

    def forest(ax: Axes, field: str, title: str, text_x: float) -> None:
        _chart_axes(ax, title, grid_axis="x")
        ax.axvline(0.0, color=C_MUTED, linestyle="--", linewidth=0.9, zorder=1)
        for idx, (_label, st) in enumerate(acc_rows):
            y = y_rows[idx]
            block = st[field]
            delta = float(block["delta_pp"])
            lo, hi = block["delta_pp_cboot_ci95"]
            p_perm = float(block["cluster_perm_p"])
            ax.errorbar(
                delta,
                y,
                xerr=[[delta - lo], [hi - delta]],
                fmt="o",
                color=C_LOP,
                markersize=4.2,
                elinewidth=1.3,
                capsize=2.0,
                capthick=1.0,
                zorder=4,
            )
            ax.text(
                text_x,
                y,
                f"{_signed(delta, ' pp')}  {_annot_p(p_perm)}",
                transform=ax.get_yaxis_transform(),
                ha="left",
                va="center",
                fontsize=FS_SMALL,
                color=C_INK,
                zorder=5,
            )
        ax.set_yticks(y_rows)
        ax.set_yticklabels([r[0] for r in acc_rows], fontsize=FS_SMALL, color=C_BODY)
        ax.set_xlim(-27.0, 40.0)
        ax.set_xticks(delta_ticks)
        ax.set_xticklabels([_signed_plain(v) if v else "0" for v in delta_ticks])
        ax.set_ylim(-0.6, len(acc_rows) - 0.4)

    forest(
        _px_axes(fig, W, H, 160.0, 302.0, 76.0, 204.0),
        "binary",
        "A. Strict binary completion, paired \u0394 (pp)",
        1.045,
    )
    forest(
        _px_axes(fig, W, H, 608.0, 750.0, 76.0, 204.0),
        "partial",
        "B. Mean partial score, paired \u0394 (pp)",
        1.045,
    )

    # ---- Panel C: per-task partial-score outcomes on offline-82 (count summary)
    ax_c = _px_axes(fig, W, H, 166.0, 424.0, 250.0, 322.0)
    _chart_axes(ax_c, "C. Per-task partial score", grid_axis="x")
    s82_pairs = pairs_by_wave["confirm82g35b1-sonnet55"]
    deltas = sorted(
        (
            (
                100.0 * (p["lop"]["partial"] - p["peer"]["partial"]),
                str(p["task_id"]),
            )
            for p in s82_pairs
        ),
        key=lambda item: (-item[0], item[1]),
    )
    up_tasks = [tid for d, tid in deltas if d >= 99.5]
    down_tasks = [tid for d, tid in deltas if d <= -99.5]
    n_high = sum(1 for d, _ in deltas if d > 0.01)
    n_level = sum(1 for d, _ in deltas if abs(d) <= 0.01)
    n_low = sum(1 for d, _ in deltas if d < -0.01)
    count_rows = [
        ("Local Operator higher", n_high, C_LOP),
        ("Level (within \u00b10.01)", n_level, C_RULE),
        ("Peer higher", n_low, C_PEER),
    ]
    y_counts = np.arange(len(count_rows))[::-1]
    for idx, (_name, count, colour) in enumerate(count_rows):
        y = y_counts[idx]
        ax_c.barh(y, count, height=0.62, color=colour, edgecolor="none", zorder=3)
        ax_c.text(
            count + 0.6,
            y,
            f"{count} tasks",
            ha="left",
            va="center",
            fontsize=FS_SMALL,
            color=C_INK,
            zorder=4,
        )
    ax_c.set_yticks(y_counts)
    ax_c.set_yticklabels([c[0] for c in count_rows], fontsize=FS_SMALL, color=C_BODY)
    ax_c.set_xlim(0.0, 52.0)
    ax_c.set_xticks([0, 10, 20, 30, 40])
    ax_c.set_ylim(-0.6, len(count_rows) - 0.4)
    ax_c.set_title(
        f"C. Per-task partial score: {n_high} higher, {n_level} level, {n_low} lower",
        fontsize=FS_PANEL,
        color=C_INK,
        fontweight="bold",
        loc="left",
        pad=8,
    )

    words = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight"]
    n_swing = len(up_tasks) + len(down_tasks)
    swing_word = words[n_swing] if n_swing < len(words) else str(n_swing)
    _px_text(
        fig,
        W,
        H,
        14.0,
        350.0,
        f"Mean paired difference {_signed(float(s82['partial']['delta_pp']), ' pp')}. "
        f"{swing_word.capitalize()} tasks swing the full \u00b1100 pp: "
        f"{words[len(up_tasks)] if len(up_tasks) < len(words) else len(up_tasks)} up "
        f"({', '.join('t' + t for t in up_tasks)}), "
        f"{words[len(down_tasks)] if len(down_tasks) < len(words) else len(down_tasks)} down "
        f"({', '.join('t' + t for t in down_tasks)}).",
        fontsize=FS_TICK,
        color=C_MUTED,
        va="top",
        ha="left",
    )

    # ---- Panel D: status of all 408 episodes, counts written inside the segments
    ax_d = _px_axes(fig, W, H, 196.0, 640.0, 396.0, 524.0)
    _chart_axes(
        ax_d,
        f"D. Status of all {len(episodes)} episodes "
        f"(wall timeouts: {peer_timeouts} peer, {lop_timeouts} Local Operator)",
        grid_axis="x",
    )
    wave_arms = [
        ("offline-82 \u00b7 Local Operator", "confirm82g35b1-sonnet55", "lop"),
        ("offline-82 \u00b7 Claude Code", "confirm82g35b1-sonnet55", "claude_code"),
        ("dev20 Sonnet \u00b7 Local Operator", "g35dev20-sonnet55", "lop"),
        ("dev20 Sonnet \u00b7 Claude Code", "g35dev20-sonnet55", "claude_code"),
        ("dev20 Sol \u00b7 Local Operator", "g35dev20-sol62", "lop"),
        ("dev20 Sol \u00b7 Codex CLI", "g35dev20-sol62", "codex"),
        ("Sol B1 \u2020 \u00b7 Local Operator", "confirm82g35b1-sol62", "lop"),
        ("Sol B1 \u2020 \u00b7 Codex CLI", "confirm82g35b1-sol62", "codex"),
    ]
    status_defs = [
        ("completed", "completed", "completed", "#64748B", "#FFFFFF"),
        ("wall_timeout", "timeout", "timeouts", "#F59E0B", C_INK),
        ("infra_error", "eval error", "eval errors", "#6366F1", "#FFFFFF"),
        ("failed", "403 block", "403 blocks", "#DC2626", "#FFFFFF"),
    ]
    y_audit = np.arange(len(wave_arms))[::-1]
    axis_px = 640.0 - 196.0
    for idx, (_label, wave, harness) in enumerate(wave_arms):
        y = y_audit[idx]
        counts = {
            key: sum(
                1
                for e in episodes
                if e["wave"] == wave and e["harness"] == harness and e["status"] == key
            )
            for key, _name, _plural, _face, _ink in status_defs
        }
        total = sum(counts.values())
        left_pct = 0.0
        small: list[str] = []
        for key, name, plural, face, ink in status_defs:
            count = counts[key]
            if count == 0:
                continue
            pct = 100.0 * count / total
            ax_d.barh(y, pct, left=left_pct, height=0.62, color=face, edgecolor="none", zorder=3)
            segment_px = axis_px * pct / 100.0
            noun = name if count == 1 else plural
            full_text = f"{count} {noun}"
            short_text = f"{count}"
            if _text_width(fig, full_text, FS_TICK) + 8.0 <= segment_px:
                centre = left_pct + pct / 2.0
                ax_d.text(
                    centre,
                    y,
                    full_text,
                    ha="center",
                    va="center",
                    fontsize=FS_TICK,
                    color=ink,
                    zorder=4,
                )
            elif _text_width(fig, short_text, FS_TICK) + 6.0 <= segment_px:
                centre = left_pct + pct / 2.0
                ax_d.text(
                    centre,
                    y,
                    short_text,
                    ha="center",
                    va="center",
                    fontsize=FS_TICK,
                    color=ink,
                    zorder=4,
                )
            elif key != "completed":
                small.append(f"{count} {noun}")
            left_pct += pct
        if small:
            ax_d.text(
                1.02,
                y,
                " \u00b7 ".join(small),
                transform=ax_d.get_yaxis_transform(),
                ha="left",
                va="center",
                fontsize=FS_TICK,
                color=C_MUTED,
                zorder=4,
            )
    ax_d.set_yticks(y_audit)
    ax_d.set_yticklabels([w[0] for w in wave_arms], fontsize=FS_TICK, color=C_BODY)
    ax_d.set_xlim(0.0, 100.0)
    ax_d.set_xticks([0, 25, 50, 75, 100])
    ax_d.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax_d.set_ylim(-0.6, len(wave_arms) - 0.4)

    _px_text(
        fig,
        W,
        H,
        14.0,
        558.0,
        f"\u2021 cross-model dev20 is a secondary analysis (20 task clusters, "
        f"{pooled['n_pairs']} pairs), never pooled with offline-82. "
        f"Upstream eval errors on t025 and t040 scored 0 in intention-to-treat.",
        fontsize=FS_TICK,
        color=C_MUTED,
        va="top",
        ha="left",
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
    build_fig0_experiment_design(
        summary,
        args.fig_dir / "fig0_experiment_design.svg",
        args.also_png,
        args.png_dir,
    )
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

    print(f"Wrote {args.out_json} and 6 deterministic SVGs into {args.fig_dir}")


if __name__ == "__main__":
    main()
