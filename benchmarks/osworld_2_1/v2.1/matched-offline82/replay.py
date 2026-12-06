#!/usr/bin/env python3
"""Credential-free replay, task-cluster paired statistics, and publication SVG
figure builder for the OSWorld 2.1 offline-82 K=2 matched-harness confirmation
(local-operator 0.118.13 vs. Claude Code 2.1.337 and Codex CLI 0.174.0).

Implements every verification and figure requirement in ``PROTOCOL.md`` and the
pre-registered O'Brien-Fleming K=2 sequential plan embedded in ``run_identity.json``:
  - Asserts strict binary threshold handling (``0.99999`` is not ``1.0``).
  - Verifies ``episodes.jsonl`` SHA-256 against ``run_identity.json`` and verifies
    exact 82-task x 2-block x 2-model x 2-harness = 656-episode join, 20/62
    exposed/unexposed partition, 41/41 counterbalanced arm order in every wave,
    ``[0, 1]`` partial score bounds, zero unknown-cost accepted API calls, zero
    missing served models, and exact per-episode billing-component reconciliation
    against token counts x verified OpenRouter rate cards.
  - Computes task-cluster-robust paired inference (zero pseudo-replication across
    K=2 replicates): 10,000-draw seeded task-cluster paired bootstrap 95% CIs,
    50,000-draw task-cluster paired sign-flip permutation tests, task-cluster
    paired Fieller 95% CIs on pooled ratio R = sum(lop) / sum(peer), Obuchowski
    (1998) clustered McNemar tests, task-mean paired Wilcoxon signed-rank tests,
    Bonferroni/Holm adjustment across the 2 model families, OBF K=2 boundaries,
    and Manski best/worst-case bounds for the 8 unscored evaluator exceptions.
  - Renders 5 deterministic vector SVG publication figures into ``figures/``
    (all with 95% confidence intervals and p-value significance stars).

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
from typing import Any

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.figure import Figure
from matplotlib.offsetbox import AnnotationBbox, HPacker, TextArea, VPacker
from matplotlib.patches import Patch

SEED = 20261206
N_BOOT = 10_000
N_PERM = 50_000
SVG_HASH_SALT = "osworld21-matched82-v1"
OBF_BLOCK1_ALPHA = 0.0052
OBF_BLOCK1_BONF = 0.0026
OBF_BLOCK2_ALPHA = 0.0480
OBF_BLOCK2_BONF = 0.0240

HERE = Path(__file__).resolve().parent
EPISODES_PATH = HERE / "episodes.jsonl"
IDENTITY_PATH = HERE / "run_identity.json"
SUMMARY_PATH = HERE / "summary.json"
FIGURES_DIR = HERE / "figures"
OFFLINE20_PATH = HERE.parent.parent / "offline20-v21-candidate.json"

EXPECTED_SERVED_MODELS = {
    "sonnet55": "anthropic/claude-sonnet-5.5",
    "sol62": "openai/gpt-6.2-sol",
}
EXPECTED_MODEL_FLAGS = {
    "sonnet55": "claude-sonnet-5-5",
    "sol62": "gpt-6.2-sol",
}
PEER_HARNESS = {"sonnet55": "claude_code", "sol62": "codex"}
FAMILY_TITLES = {
    "sonnet55": "Claude Sonnet 5.5",
    "sol62": "GPT-6.2 Sol",
}
PEER_LABELS = {
    "sonnet55": "Claude Code 2.1.337",
    "sol62": "Codex CLI 0.174.0",
}

# Historical Dec 5, 2026 exploratory matched-offline20 pilot (v0.118.0 + #4825).
# Verified from ../matched-offline20/summary.json (episodes.jsonl 6-dp totals:
# 31.374897 / 21.947290 and 48.771280 / 16.537407; paired bootstrap 95% CIs).
PILOT_M20_REF = {
    "sonnet55": {
        "n": 20,
        "ratio": 31.3749 / 21.9473,
        "ci_lo": 1.0931,
        "ci_hi": 1.7663,
        "wilcoxon_p": 0.004221,
        "lop_bin": 3,
        "peer_bin": 2,
    },
    "sol62": {
        "n": 20,
        "ratio": 48.7713 / 16.5374,
        "ci_lo": 2.2730,
        "ci_hi": 3.8152,
        "wilcoxon_p": 0.000002,
        "lop_bin": 7,
        "peer_bin": 6,
    },
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def strict_binary(partial: float) -> int:
    """Return strict binary pass indicator (1 iff exact evaluator 1.0)."""
    return int(partial == 1.0)


def verify_strict_threshold_contract() -> None:
    """Assert PROTOCOL.md strict binary threshold handling (0.99999 is not 1.0)."""
    for near_one in (0.9999, 0.99999, 0.999999):
        assert strict_binary(near_one) == 0
    assert strict_binary(1.0) == 1


def _normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _betacf(a: float, b: float, x: float) -> float:
    """Lentz continued fraction for regularized incomplete beta I_x(a, b)."""
    max_iter = 200
    eps = 3.0e-12
    fpmin = 1.0e-30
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
    ln_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    bt = math.exp(ln_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_two_sided_p(t_abs: float, df: int) -> float:
    """Exact two-sided Student-t p-value via regularized incomplete beta."""
    if df <= 0 or math.isnan(t_abs):
        return 1.0
    if math.isinf(t_abs):
        return 0.0
    x = df / (df + t_abs * t_abs)
    return min(1.0, max(0.0, _reg_inc_beta(0.5 * df, 0.5, x)))


def student_t_crit_95(df: int) -> float:
    """Exact two-sided 95% Student-t critical value (alpha=0.05) via bisection."""
    lo, hi = 1.9, 15.0
    for _ in range(80):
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
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return [max(0.0, center - half), min(1.0, center + half)]


def exact_mcnemar_p(b_only: int, c_only: int) -> float:
    """Exact two-sided McNemar conditional binomial test on discordant pairs."""
    n = b_only + c_only
    if n == 0:
        return 1.0
    k = min(b_only, c_only)
    prob = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * prob)


def obuchowski_clustered_mcnemar_p(cluster_diffs: np.ndarray) -> float:
    """Obuchowski (1998) cluster-robust paired binary test (H0 variance sum D_g^2)."""
    if len(cluster_diffs) < 2:
        return 1.0
    total_d = float(np.sum(cluster_diffs))
    v_h0 = float(np.sum(cluster_diffs * cluster_diffs))
    if v_h0 <= 0.0:
        return 1.0
    z = abs(total_d) / math.sqrt(v_h0)
    return min(1.0, max(0.0, 2.0 * (1.0 - _normal_cdf(z))))


def wilcoxon_signed_rank_p(diffs: list[float]) -> tuple[float, int, str]:
    """Two-sided Wilcoxon signed-rank p-value.

    Uses exact enumeration over 2^n sign assignments when n_nz <= 20 (matching
    matched-offline20/replay.py), and tie-corrected normal approximation with
    continuity correction for n_nz > 20.
    """
    nz = [float(d) for d in diffs if abs(d) > 1e-12]
    n = len(nz)
    if n == 0:
        return 1.0, 0, "none"
    abs_sorted = sorted((abs(d), 1 if d > 0 else -1) for d in nz)
    ranks: list[float] = []
    signs: list[int] = []
    ties: list[int] = []
    i = 0
    while i < n:
        j = i + 1
        while j < n and abs(abs_sorted[j][0] - abs_sorted[i][0]) <= 1e-12:
            j += 1
        avg_r = 0.5 * (i + 1 + j)
        for k in range(i, j):
            ranks.append(avg_r)
            signs.append(abs_sorted[k][1])
        if j - i > 1:
            ties.append(j - i)
        i = j

    w_pos = sum(r for r, s in zip(ranks, signs) if s > 0)
    total_r = n * (n + 1) / 2.0
    w_stat = min(w_pos, total_r - w_pos)

    if n <= 20:
        # Exact DP over doubled ranks (always integers!)
        r2 = [round(2.0 * r) for r in ranks]
        target = round(2.0 * w_stat)
        dp: dict[int, int] = {0: 1}
        for rv in r2:
            nxt = dict(dp)
            for s_val, cnt in dp.items():
                nxt[s_val + rv] = nxt.get(s_val + rv, 0) + cnt
            dp = nxt
        le_cnt = sum(cnt for s_val, cnt in dp.items() if s_val <= target)
        p_val = min(1.0, 2.0 * le_cnt / (2**n))
        return float(p_val), n, "exact"

    mu = n * (n + 1) / 4.0
    var = n * (n + 1) * (2 * n + 1) / 24.0 - sum((t**3 - t) / 48.0 for t in ties)
    if var <= 0.0:
        return 1.0, n, "normal_tie_cc"
    z = (abs(w_pos - mu) - 0.5) / math.sqrt(var)
    if z <= 0.0:
        return 1.0, n, "normal_tie_cc"
    return min(1.0, max(0.0, 2.0 * (1.0 - _normal_cdf(z)))), n, "normal_tie_cc"


def paired_fieller_ratio_ci(
    x: np.ndarray, y: np.ndarray
) -> tuple[float | None, float | None, float | None, float | None]:
    """Paired Fieller 95% CI for R = sum(x)/sum(y) with df = n - 1."""
    n = len(x)
    assert n == len(y) and n >= 2
    mx = float(np.mean(x))
    my = float(np.mean(y))
    if my <= 0.0:
        return None, None, None, None
    ratio = mx / my
    dx = x - mx
    dy = y - my
    sxx = float(np.sum(dx * dx)) / (n - 1)
    syy = float(np.sum(dy * dy)) / (n - 1)
    sxy = float(np.sum(dx * dy)) / (n - 1)
    tc = student_t_crit_95(n - 1)
    c = (tc * tc) / n
    g = (c * syy) / (my * my)
    a_coef = my * my - c * syy
    b_coef = -2.0 * (mx * my - c * sxy)
    c_coef = mx * mx - c * sxx
    disc = b_coef * b_coef - 4.0 * a_coef * c_coef
    if a_coef <= 0.0 or disc < 0.0:
        return ratio, None, None, g
    root = math.sqrt(disc)
    return ratio, (-b_coef - root) / (2.0 * a_coef), (-b_coef + root) / (2.0 * a_coef), g


def paired_t_p(diffs: np.ndarray) -> float:
    n = len(diffs)
    if n < 2:
        return 1.0
    m = float(np.mean(diffs))
    s2 = float(np.sum((diffs - m) ** 2)) / (n - 1)
    if s2 <= 0.0:
        return 1.0
    t_abs = abs(m) / math.sqrt(s2 / n)
    return student_t_two_sided_p(t_abs, n - 1)


def sig_stars(p: float | None) -> str:
    if p is None or math.isnan(p):
        return "n/a"
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def fmt_p(p: float) -> str:
    if p < 0.0001:
        return f"{p:.2e}".replace("e-0", "e-")
    if p < 0.01:
        return f"{p:.4f}"
    return f"{p:.3f}"


def _fmt_opt(val: float | None, spec: str = ".3f", fallback: str = "unbounded") -> str:
    if val is None or not math.isfinite(float(val)):
        return fallback
    return format(float(val), spec)


def holm_adjust(p_map: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni step-down adjusted p-values for a family of tests."""
    items = sorted(p_map.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: dict[str, float] = {}
    running_max = 0.0
    for idx, (key, pv) in enumerate(items):
        cand = min(1.0, pv * (m - idx))
        running_max = max(running_max, cand)
        adj[key] = running_max
    return adj


def load_and_verify() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Load and exhaustively validate episodes.jsonl against run_identity.json."""
    verify_strict_threshold_contract()
    identity = json.loads(IDENTITY_PATH.read_text(encoding="utf-8"))
    ep_sha = sha256_file(EPISODES_PATH)
    expected_sha = identity["episodes_archive"]["sha256"]
    assert ep_sha == expected_sha, f"episodes.jsonl SHA-256 mismatch: {ep_sha} != {expected_sha}"

    offline_ids = sorted(identity["cohort_partition"]["offline_82_ids"])
    exposed_20 = sorted(identity["cohort_partition"]["exposed_dev_20_ids"])
    unexposed_62 = sorted(identity["cohort_partition"]["unexposed_62_ids"])
    assert len(offline_ids) == 82 and len(set(offline_ids)) == 82
    assert len(exposed_20) == 20 and len(unexposed_62) == 62
    assert sorted(exposed_20 + unexposed_62) == offline_ids

    if OFFLINE20_PATH.exists():
        m20_sha = sha256_file(OFFLINE20_PATH)
        assert (
            m20_sha == identity["upstream_pins"]["exposed_dev_cohort20_sha256"]
        ), f"offline20 candidate SHA-256 mismatch: {m20_sha}"
        m20_doc = json.loads(OFFLINE20_PATH.read_text(encoding="utf-8"))
        m20_ids = sorted(
            str(x["task_id"] if isinstance(x, dict) else x)
            for x in (m20_doc.get("tasks") or m20_doc.get("task_ids") or m20_doc)
        )
        assert m20_ids == exposed_20, "exposed_dev_20_ids diverge from offline20-v21-candidate.json"

    episodes = [
        json.loads(line)
        for line in EPISODES_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(episodes) == 656, f"Expected 656 episode rows, got {len(episodes)}"

    seen_keys: set[tuple[str, int, str, str, int]] = set()
    wave_tasks: dict[tuple[str, int, str], set[str]] = defaultdict(set)
    wave_lop_first: dict[tuple[str, int], dict[str, bool]] = defaultdict(dict)
    rates_table = identity["rate_cards_usd_per_1m_tokens"]

    for ep in episodes:
        fam = ep["family"]
        blk = int(ep["block"])
        tid = str(ep["task_id"])
        har = str(ep["harness"])
        att = int(ep["attempt"])
        assert fam in ("sonnet55", "sol62")
        assert blk in (1, 2)
        assert har in ("lop", PEER_HARNESS[fam])
        assert att == 1
        key = (fam, blk, tid, har, att)
        assert key not in seen_keys, f"Duplicate episode key: {key}"
        seen_keys.add(key)
        wave_tasks[(fam, blk, har)].add(tid)

        expected_cohort = "exposed_dev_20" if tid in set(exposed_20) else "unexposed_62"
        assert ep["cohort"] == expected_cohort, (key, ep["cohort"], expected_cohort)
        assert ep["pair_order"][0] == ("lop" if ep["lop_first"] else PEER_HARNESS[fam])
        prev_lf = wave_lop_first[(fam, blk)].get(tid)
        if prev_lf is not None:
            assert prev_lf == ep["lop_first"], f"Mismatched pair order inside {fam} B{blk} {tid}"
        wave_lop_first[(fam, blk)][tid] = bool(ep["lop_first"])

        # Strict scoring check
        if ep["scored"]:
            p = float(ep["partial"])
            assert 0.0 <= p <= 1.0, (key, p)
            assert ep["binary"] == strict_binary(p), (key, p, ep["binary"])
        else:
            assert ep["status"] == "infra_error", (key, ep["status"])
            assert ep["partial"] is None and ep["binary"] == 0, (key, ep["partial"], ep["binary"])

        # Strict wire-billing check
        assert ep["unknown_cost_ok_requests"] == 0, (key, ep["unknown_cost_ok_requests"])
        assert ep["missing_wire_model_requests"] == 0, (key, ep["missing_wire_model_requests"])
        assert ep["rate_card_fallback_usd"] == 0.0, (key, ep["rate_card_fallback_usd"])
        assert ep["wire_served_models"] == [EXPECTED_SERVED_MODELS[fam]], (
            key,
            ep["wire_served_models"],
        )
        assert ep["ok_requests"] > 0 and ep["priced_requests"] >= ep["ok_requests"], key
        assert (
            ep["fresh_input_tokens"]
            + ep["cached_input_tokens"]
            + ep["cache_write_5m_tokens"]
            + ep["cache_write_1h_tokens"]
            == ep["total_input_tokens"]
        ), key

        assert ep["model"] == EXPECTED_MODEL_FLAGS[fam], (key, ep["model"])
        rc = rates_table[ep["model"]]
        recomp = (
            ep["fresh_input_tokens"] * rc["fresh_input"]
            + ep["cached_input_tokens"] * rc["cache_read"]
            + ep["cache_write_5m_tokens"] * rc["cache_write_5m"]
            + ep["cache_write_1h_tokens"] * rc["cache_write_1h"]
            + ep["output_tokens"] * rc["output"]
        ) / 1e6
        cc = ep["cost_components"]
        cc_sum = (
            cc["fresh_input_usd"]
            + cc["cache_read_usd"]
            + cc["cache_write_5m_usd"]
            + cc["cache_write_1h_usd"]
            + cc["output_usd"]
        )
        assert (
            abs(cc["cache_write_5m_usd"] + cc["cache_write_1h_usd"] - cc["cache_write_usd"]) < 1e-6
        ), key
        assert abs(cc_sum - ep["provider_reported_usd"]) < 1e-5, (
            key,
            cc_sum,
            ep["provider_reported_usd"],
        )
        assert abs(recomp - ep["provider_reported_usd"]) < 1e-5, (
            key,
            recomp,
            ep["provider_reported_usd"],
        )
        assert abs(ep["effective_usd"] - ep["provider_reported_usd"]) < 1e-6, key

    # Verify exact 82-task join & 41/41 order balance per wave
    for fam in ("sonnet55", "sol62"):
        for blk in (1, 2):
            for har in ("lop", PEER_HARNESS[fam]):
                assert sorted(wave_tasks[(fam, blk, har)]) == offline_ids, (fam, blk, har)
            lf_cnt = sum(1 for v in wave_lop_first[(fam, blk)].values() if v)
            assert lf_cnt == 41, f"Order imbalance in {fam} B{blk}: {lf_cnt}/82 lop-first"

    # Reconcile episodes_archive aggregate counters in run_identity.json
    arc = identity["episodes_archive"]
    assert len(episodes) == int(arc["total_paid_rows"])
    assert sum(int(e["requests"]) for e in episodes) == int(arc["total_http_requests"])
    assert sum(int(e["ok_requests"]) for e in episodes) == int(arc["total_ok_requests"])
    assert sum(int(e["priced_requests"]) for e in episodes) == int(arc["total_priced_requests"])
    assert sum(int(e["unknown_cost_ok_requests"]) for e in episodes) == int(
        arc["unknown_cost_ok_requests"]
    )
    assert sum(int(e["unknown_cost_http2xx_rejected_requests"]) for e in episodes) == int(
        arc["unknown_cost_http2xx_rejected_sse_requests"]
    )
    assert sum(int(e["missing_wire_model_requests"]) for e in episodes) == int(
        arc["missing_wire_model_priced_requests"]
    )
    tot_usd = sum(float(e["provider_reported_usd"]) for e in episodes)
    assert abs(tot_usd - float(arc["total_provider_reported_usd"])) < 1e-6, (
        tot_usd,
        arc["total_provider_reported_usd"],
    )

    return identity, episodes


def build_pairs(episodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, int, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    for ep in episodes:
        side = "lop" if ep["harness"] == "lop" else "peer"
        grouped[(ep["family"], int(ep["block"]), ep["task_id"])][side] = ep

    pairs: list[dict[str, Any]] = []
    for fam, blk, tid in sorted(grouped):
        g = grouped[(fam, blk, tid)]
        lo, pe = g["lop"], g["peer"]
        assert lo["pair_parity_passed"] == pe["pair_parity_passed"]
        pairs.append(
            {
                "family": fam,
                "block": blk,
                "task_id": tid,
                "cohort": lo["cohort"],
                "exposed": lo["cohort"] == "exposed_dev_20",
                "slot": lo["slot"],
                "lop_first": lo["lop_first"],
                "both_scored": bool(lo["scored"] and pe["scored"]),
                "strict_parity": bool(lo["pair_parity_passed"]),
                "lop": lo,
                "peer": pe,
            }
        )
    assert len(pairs) == 328
    return pairs


def _cluster_boot_ratio(
    lx: np.ndarray, py: np.ndarray, seed: int, n_boot: int = N_BOOT
) -> tuple[float | None, float | None, int]:
    rng = np.random.default_rng(seed)
    n = len(lx)
    idx = rng.integers(0, n, size=(n_boot, n))
    sa = lx[idx].sum(axis=1)
    sb = py[idx].sum(axis=1)
    zero_den = int(np.sum(sb <= 0.0))
    if zero_den == n_boot:
        return None, None, zero_den
    ratios = np.where(sb > 0.0, sa / np.where(sb > 0.0, sb, 1.0), np.inf)
    q_method = "nearest" if zero_den > 0 else "linear"
    lo, hi = np.quantile(ratios, [0.025, 0.975], method=q_method)
    lo_f, hi_f = float(lo), float(hi)
    return (
        None if not math.isfinite(lo_f) else lo_f,
        None if not math.isfinite(hi_f) else hi_f,
        zero_den,
    )


def _cluster_boot_weighted_mean(
    num: np.ndarray, weights: np.ndarray, seed: int, n_boot: int = N_BOOT
) -> list[float]:
    rng = np.random.default_rng(seed)
    n = len(num)
    idx = rng.integers(0, n, size=(n_boot, n))
    vals = num[idx].sum(axis=1) / weights[idx].sum(axis=1)
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return [float(lo), float(hi)]


def _cluster_perm_log_ratio(
    lx: np.ndarray, py: np.ndarray, seed: int, n_perm: int = N_PERM
) -> float:
    sx, sy = float(np.sum(lx)), float(np.sum(py))
    if sx <= 0.0 or sy <= 0.0:
        return 1.0
    obs = abs(math.log(sx / sy))
    rng = np.random.default_rng(seed)
    n = len(lx)
    # Chunked to keep memory modest (<40 MB)
    ge = 0
    chunk = 5_000
    done = 0
    while done < n_perm:
        bs = min(chunk, n_perm - done)
        flips = rng.integers(0, 2, size=(bs, n), dtype=np.int8)
        a = flips @ lx + (1 - flips) @ py
        b = (1 - flips) @ lx + flips @ py
        with np.errstate(divide="ignore", invalid="ignore"):
            stat = np.where((a > 0.0) & (b > 0.0), np.abs(np.log(a / b)), np.inf)
        ge += int(np.sum(stat >= obs - 1e-15))
        done += bs
    return float((ge + 1) / (n_perm + 1))


def _cluster_perm_sum_diff(diffs: np.ndarray, seed: int, n_perm: int = N_PERM) -> float:
    obs = abs(float(np.sum(diffs)))
    if obs <= 1e-15:
        return 1.0
    rng = np.random.default_rng(seed)
    n = len(diffs)
    ge = 0
    chunk = 5_000
    done = 0
    while done < n_perm:
        bs = min(chunk, n_perm - done)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(bs, n))
        stat = np.abs(signs @ diffs)
        ge += int(np.sum(stat >= obs - 1e-15))
        done += bs
    return float((ge + 1) / (n_perm + 1))


def compute_subset_stats(
    pairs: list[dict[str, Any]], seed_offset: int, *, include_manski: bool = False
) -> dict[str, Any]:
    """Compute exact task-cluster-robust paired stats for a set of matched pairs."""
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in pairs:
        by_task[p["task_id"]].append(p)
    tids = sorted(by_task)
    g_cnt = len(tids)
    m_cnt = len(pairs)

    m_c = np.array([len(by_task[t]) for t in tids], dtype=np.float64)
    lx_c = np.array(
        [sum(p["lop"]["provider_reported_usd"] for p in by_task[t]) for t in tids], dtype=np.float64
    )
    py_c = np.array(
        [sum(p["peer"]["provider_reported_usd"] for p in by_task[t]) for t in tids],
        dtype=np.float64,
    )
    usd_sum_d_c = lx_c - py_c
    usd_mean_d_c = usd_sum_d_c / m_c

    lb_c = np.array(
        [sum(int(p["lop"]["binary"]) for p in by_task[t]) for t in tids], dtype=np.float64
    )
    pb_c = np.array(
        [sum(int(p["peer"]["binary"]) for p in by_task[t]) for t in tids], dtype=np.float64
    )
    bd_sum_c = lb_c - pb_c
    bd_mean_c = bd_sum_c / m_c

    lp_c = np.array(
        [
            sum(float(p["lop"]["partial"]) if p["lop"]["scored"] else 0.0 for p in by_task[t])
            for t in tids
        ],
        dtype=np.float64,
    )
    pp_c = np.array(
        [
            sum(float(p["peer"]["partial"]) if p["peer"]["scored"] else 0.0 for p in by_task[t])
            for t in tids
        ],
        dtype=np.float64,
    )
    pd_sum_c = lp_c - pp_c
    pd_mean_c = pd_sum_c / m_c

    lw_c = np.array(
        [sum(float(p["lop"]["elapsed_s"]) for p in by_task[t]) for t in tids], dtype=np.float64
    )
    pw_c = np.array(
        [sum(float(p["peer"]["elapsed_s"]) for p in by_task[t]) for t in tids], dtype=np.float64
    )
    wd_sum_c = lw_c - pw_c
    wd_mean_c = wd_sum_c / m_c

    # Binary
    lb_tot, pb_tot = int(np.sum(lb_c)), int(np.sum(pb_c))
    both_pass = sum(1 for p in pairs if p["lop"]["binary"] == 1 and p["peer"]["binary"] == 1)
    lop_only = sum(1 for p in pairs if p["lop"]["binary"] == 1 and p["peer"]["binary"] == 0)
    peer_only = sum(1 for p in pairs if p["lop"]["binary"] == 0 and p["peer"]["binary"] == 1)
    neither = sum(1 for p in pairs if p["lop"]["binary"] == 0 and p["peer"]["binary"] == 0)

    is_single_block = all(int(mc) == 1 for mc in m_c)
    p_bin_mcnemar_exact = exact_mcnemar_p(lop_only, peer_only) if is_single_block else None
    p_bin_perm = _cluster_perm_sum_diff(bd_sum_c, SEED + seed_offset + 1)
    p_bin_obu = obuchowski_clustered_mcnemar_p(bd_sum_c)
    p_bin_wilc, nz_bin, bin_w_method = wilcoxon_signed_rank_p(bd_mean_c.tolist())
    bin_delta_ci = _cluster_boot_weighted_mean(bd_sum_c, m_c, SEED + seed_offset + 2)
    lop_bin_ci = (
        wilson_ci95(lb_tot, m_cnt)
        if is_single_block
        else _cluster_boot_weighted_mean(lb_c, m_c, SEED + seed_offset + 3)
    )
    peer_bin_ci = (
        wilson_ci95(pb_tot, m_cnt)
        if is_single_block
        else _cluster_boot_weighted_mean(pb_c, m_c, SEED + seed_offset + 4)
    )

    # Partial
    lp_mean = float(np.sum(lp_c)) / m_cnt
    pp_mean = float(np.sum(pp_c)) / m_cnt
    part_delta = lp_mean - pp_mean
    part_delta_ci = _cluster_boot_weighted_mean(pd_sum_c, m_c, SEED + seed_offset + 5)
    lop_part_ci = _cluster_boot_weighted_mean(lp_c, m_c, SEED + seed_offset + 6)
    peer_part_ci = _cluster_boot_weighted_mean(pp_c, m_c, SEED + seed_offset + 7)
    p_part_perm = _cluster_perm_sum_diff(pd_sum_c, SEED + seed_offset + 8)
    p_part_wilc, nz_part, part_w_method = wilcoxon_signed_rank_p(pd_mean_c.tolist())
    p_part_t = paired_t_p(pd_mean_c)

    # Cost
    sl, sp = float(np.sum(lx_c)), float(np.sum(py_c))
    ratio, f_lo, f_hi, fieller_g = paired_fieller_ratio_ci(lx_c, py_c)
    br_lo, br_hi, zero_den = _cluster_boot_ratio(lx_c, py_c, SEED + seed_offset + 9)
    usd_delta_ci = _cluster_boot_weighted_mean(usd_sum_d_c, m_c, SEED + seed_offset + 10)
    p_cost_perm = _cluster_perm_log_ratio(lx_c, py_c, SEED + seed_offset + 11)
    p_cost_wilc, nz_cost, cost_w_method = wilcoxon_signed_rank_p(usd_mean_d_c.tolist())
    cheaper_pairs = sum(
        1 for p in pairs if p["lop"]["provider_reported_usd"] < p["peer"]["provider_reported_usd"]
    )
    cheaper_tasks = int(np.sum(lx_c < py_c))
    pair_ratios = sorted(
        p["lop"]["provider_reported_usd"] / p["peer"]["provider_reported_usd"]
        for p in pairs
        if p["peer"]["provider_reported_usd"] > 0
    )
    task_ratios = sorted(float(lx_c[i] / py_c[i]) for i in range(g_cnt) if py_c[i] > 0)
    pair_usd_diffs = sorted(
        p["lop"]["provider_reported_usd"] - p["peer"]["provider_reported_usd"] for p in pairs
    )

    # Cost per solved binary pass (secondary descriptive)
    lop_ups = (sl / lb_tot) if lb_tot > 0 else None
    peer_ups = (sp / pb_tot) if pb_tot > 0 else None
    ups_ratio = (
        (lop_ups / peer_ups) if (lop_ups is not None and peer_ups and peer_ups > 0) else None
    )

    # Wall time & requests
    lw_tot = float(np.sum(lw_c))
    pw_tot = float(np.sum(pw_c))
    wall_delta_ci = _cluster_boot_weighted_mean(wd_sum_c, m_c, SEED + seed_offset + 12)
    p_wall_wilc, nz_wall, _ = wilcoxon_signed_rank_p(wd_mean_c.tolist())

    def _agg_side(side: str) -> dict[str, Any]:
        eps = [p[side] for p in pairs]
        return {
            "total_usd": round(sum(e["provider_reported_usd"] for e in eps), 6),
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
            "cache_write_1h_tokens": sum(e["cache_write_1h_tokens"] for e in eps),
            "total_input_tokens": sum(e["total_input_tokens"] for e in eps),
            "output_tokens": sum(e["output_tokens"] for e in eps),
            "reasoning_tokens": sum(e["reasoning_tokens"] for e in eps),
            "requests": sum(e["requests"] for e in eps),
            "ok_requests": sum(e["ok_requests"] for e in eps),
            "priced_requests": sum(e["priced_requests"] for e in eps),
            "http_400_requests": sum(e["http_400_requests"] for e in eps),
            "cap_refusals": sum(e["cap_refusals"] for e in eps),
            "true_prefix_wipes": sum(e["forensics"]["true_prefix_wipes"] for e in eps),
            "true_prefix_wipe_usd": round(
                sum(e["forensics"]["true_prefix_wipe_usd"] for e in eps), 6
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
        "is_single_block": is_single_block,
        "binary": {
            "lop_passes": lb_tot,
            "peer_passes": pb_tot,
            "lop_rate": lb_tot / m_cnt,
            "peer_rate": pb_tot / m_cnt,
            "lop_ci95": lop_bin_ci,
            "peer_ci95": peer_bin_ci,
            "delta": (lb_tot - pb_tot) / m_cnt,
            "delta_pp": 100.0 * (lb_tot - pb_tot) / m_cnt,
            "delta_cboot_ci95": bin_delta_ci,
            "delta_pp_cboot_ci95": [100.0 * bin_delta_ci[0], 100.0 * bin_delta_ci[1]],
            "pair_contingency": {
                "both_pass": both_pass,
                "lop_only": lop_only,
                "peer_only": peer_only,
                "neither": neither,
            },
            "exact_mcnemar_p": p_bin_mcnemar_exact,
            "cluster_perm_p": p_bin_perm,
            "obuchowski_p": p_bin_obu,
            "cluster_wilcoxon_p": p_bin_wilc,
            "cluster_wilcoxon_nz": nz_bin,
            "cluster_wilcoxon_method": bin_w_method,
        },
        "partial": {
            "lop_mean": lp_mean,
            "peer_mean": pp_mean,
            "lop_ci95": lop_part_ci,
            "peer_ci95": peer_part_ci,
            "delta": part_delta,
            "delta_pp": 100.0 * part_delta,
            "delta_cboot_ci95": part_delta_ci,
            "delta_pp_cboot_ci95": [100.0 * part_delta_ci[0], 100.0 * part_delta_ci[1]],
            "cluster_perm_p": p_part_perm,
            "cluster_wilcoxon_p": p_part_wilc,
            "cluster_wilcoxon_nz": nz_part,
            "cluster_wilcoxon_method": part_w_method,
            "cluster_paired_t_p": p_part_t,
        },
        "cost": {
            "lop_total_usd": round(sl, 6),
            "peer_total_usd": round(sp, 6),
            "lop_mean_usd": sl / m_cnt,
            "peer_mean_usd": sp / m_cnt,
            "total_delta_usd": round(sl - sp, 6),
            "mean_delta_usd": (sl - sp) / m_cnt,
            "mean_delta_cboot_ci95": usd_delta_ci,
            "median_pair_delta_usd": float(np.median(pair_usd_diffs)),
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
            "median_pair_ratio": float(np.median(pair_ratios)) if pair_ratios else None,
            "median_task_ratio": float(np.median(task_ratios)) if task_ratios else None,
            "cluster_perm_log_ratio_p": p_cost_perm,
            "cluster_wilcoxon_p": p_cost_wilc,
            "cluster_wilcoxon_nz": nz_cost,
            "cluster_wilcoxon_method": cost_w_method,
            "usd_per_solved_lop": lop_ups,
            "usd_per_solved_peer": peer_ups,
            "usd_per_solved_ratio": ups_ratio,
        },
        "wall_time": {
            "lop_total_s": round(lw_tot, 2),
            "peer_total_s": round(pw_tot, 2),
            "lop_total_h": lw_tot / 3600.0,
            "peer_total_h": pw_tot / 3600.0,
            "lop_mean_s": lw_tot / m_cnt,
            "peer_mean_s": pw_tot / m_cnt,
            "ratio": (lw_tot / pw_tot) if pw_tot > 0 else None,
            "mean_delta_s": (lw_tot - pw_tot) / m_cnt,
            "mean_delta_cboot_ci95_s": wall_delta_ci,
            "cluster_wilcoxon_p": p_wall_wilc,
            "cluster_wilcoxon_nz": nz_wall,
        },
        "components": {
            "lop": _agg_side("lop"),
            "peer": _agg_side("peer"),
        },
    }

    if include_manski:
        l_unsc = sum(1 for p in pairs if not p["lop"]["scored"])
        p_unsc = sum(1 for p in pairs if not p["peer"]["scored"])
        # Binary worst for lop: unscored lop=0, unscored peer=1; best: lop=1, peer=0
        b_worst_delta = (lb_tot - (pb_tot + p_unsc)) / m_cnt
        b_best_delta = ((lb_tot + l_unsc) - pb_tot) / m_cnt
        p_worst_delta = (float(np.sum(lp_c)) - (float(np.sum(pp_c)) + p_unsc)) / m_cnt
        p_best_delta = ((float(np.sum(lp_c)) + l_unsc) - float(np.sum(pp_c))) / m_cnt
        out["manski_bounds"] = {
            "lop_unscored_episodes": l_unsc,
            "peer_unscored_episodes": p_unsc,
            "binary_delta_pp_range": [100.0 * b_worst_delta, 100.0 * b_best_delta],
            "partial_delta_pp_range": [100.0 * p_worst_delta, 100.0 * p_best_delta],
        }

    return out


def compute_summary(
    identity: dict[str, Any], episodes: list[dict[str, Any]], pairs: list[dict[str, Any]]
) -> dict[str, Any]:
    families: dict[str, dict[str, Any]] = {}
    for f_idx, fam in enumerate(("sonnet55", "sol62")):
        fp = [p for p in pairs if p["family"] == fam]
        b1 = [p for p in fp if p["block"] == 1]
        b2 = [p for p in fp if p["block"] == 2]
        # Each compute_subset_stats call consumes seed_offset + 1..12; use stride 20
        # within each family and stride 300 across families so no two calls share a seed.
        off = f_idx * 300
        families[fam] = {
            "title": FAMILY_TITLES[fam],
            "peer_label": PEER_LABELS[fam],
            "upstream_model": EXPECTED_SERVED_MODELS[fam],
            "pooled_all82_itt": compute_subset_stats(fp, off + 0, include_manski=True),
            "pooled_all_scored": compute_subset_stats(
                [p for p in fp if p["both_scored"]], off + 20
            ),
            "pooled_strict_parity": compute_subset_stats(
                [p for p in fp if p["strict_parity"]], off + 40
            ),
            "pooled_unexposed62_itt": compute_subset_stats(
                [p for p in fp if not p["exposed"]], off + 60, include_manski=True
            ),
            "pooled_unexposed_scored": compute_subset_stats(
                [p for p in fp if not p["exposed"] and p["both_scored"]], off + 80
            ),
            "pooled_unexposed_strict_parity": compute_subset_stats(
                [p for p in fp if not p["exposed"] and p["strict_parity"]], off + 100
            ),
            "pooled_exposed20_itt": compute_subset_stats(
                [p for p in fp if p["exposed"]], off + 120, include_manski=True
            ),
            "block1_all82_itt": compute_subset_stats(b1, off + 140, include_manski=True),
            "block2_all82_itt": compute_subset_stats(b2, off + 160, include_manski=True),
            "block1_unexposed62_itt": compute_subset_stats(
                [p for p in b1 if not p["exposed"]], off + 180
            ),
            "block2_unexposed62_itt": compute_subset_stats(
                [p for p in b2 if not p["exposed"]], off + 200
            ),
            "order_balance_pooled_itt": {
                "lop_first": compute_subset_stats([p for p in fp if p["lop_first"]], off + 220),
                "peer_first": compute_subset_stats(
                    [p for p in fp if not p["lop_first"]], off + 240
                ),
            },
        }

    # Family-wise error control (Bonferroni x2 & Holm across the 2 primary model families)
    fwer: dict[str, Any] = {}
    for split_key in (
        "pooled_all82_itt",
        "pooled_all_scored",
        "pooled_unexposed62_itt",
        "pooled_exposed20_itt",
        "block1_all82_itt",
        "block2_all82_itt",
    ):
        split_adj: dict[str, Any] = {}
        for metric_name, getter in [
            ("binary_cluster_perm_p", lambda d: d["binary"]["cluster_perm_p"]),
            ("binary_obuchowski_p", lambda d: d["binary"]["obuchowski_p"]),
            ("binary_cluster_wilcoxon_p", lambda d: d["binary"]["cluster_wilcoxon_p"]),
            ("partial_cluster_perm_p", lambda d: d["partial"]["cluster_perm_p"]),
            ("partial_cluster_wilcoxon_p", lambda d: d["partial"]["cluster_wilcoxon_p"]),
            ("cost_cluster_perm_log_ratio_p", lambda d: d["cost"]["cluster_perm_log_ratio_p"]),
            ("cost_cluster_wilcoxon_p", lambda d: d["cost"]["cluster_wilcoxon_p"]),
        ]:
            raw = {fam: float(getter(families[fam][split_key])) for fam in ("sonnet55", "sol62")}
            bonf = {fam: min(1.0, 2.0 * v) for fam, v in raw.items()}
            holm = holm_adjust(raw)
            split_adj[metric_name] = {"raw": raw, "bonferroni_x2": bonf, "holm": holm}
        fwer[split_key] = split_adj

    # Secondary non-preregistered cross-model pooled analysis (clustered by unique tasks)
    cross_model = {
        "pooled_all82_itt": compute_subset_stats(pairs, 700, include_manski=True),
        "pooled_all_scored": compute_subset_stats([p for p in pairs if p["both_scored"]], 720),
        "pooled_strict_parity": compute_subset_stats([p for p in pairs if p["strict_parity"]], 740),
        "pooled_unexposed62_itt": compute_subset_stats(
            [p for p in pairs if not p["exposed"]], 760, include_manski=True
        ),
        "pooled_unexposed_scored": compute_subset_stats(
            [p for p in pairs if not p["exposed"] and p["both_scored"]], 780
        ),
        "pooled_exposed20_itt": compute_subset_stats(
            [p for p in pairs if p["exposed"]], 800, include_manski=True
        ),
    }

    # Diagnostic (non-primary) check on sol62 B2 task_021 (5.2% prompt cache hit)
    sol_no_t021_b2 = [
        p
        for p in pairs
        if p["family"] == "sol62" and not (p["block"] == 2 and p["task_id"] == "021")
    ]
    sol_diag = compute_subset_stats(sol_no_t021_b2, 900)

    # Diagnostic (non-primary) sensitivity excluding the 6 pairs affected by local
    # wire_meter.py 64 MiB (_MAX_REQUEST_BODY_BYTES = 67,108,864) HTTP 400 rejections.
    def _no_http400(p: dict[str, Any]) -> bool:
        return int(p["lop"]["http_400_requests"]) == 0 and int(p["peer"]["http_400_requests"]) == 0

    http400_pairs = [
        {
            "family": p["family"],
            "block": p["block"],
            "task_id": p["task_id"],
            "cohort": p["cohort"],
            "lop_http_400_requests": int(p["lop"]["http_400_requests"]),
            "peer_http_400_requests": int(p["peer"]["http_400_requests"]),
        }
        for p in pairs
        if not _no_http400(p)
    ]

    def _compact_diag(st: dict[str, Any]) -> dict[str, Any]:
        return {
            "n_pairs": st["n_pairs"],
            "n_task_clusters": st["n_task_clusters"],
            "lop_binary_passes": st["binary"]["lop_passes"],
            "peer_binary_passes": st["binary"]["peer_passes"],
            "binary_delta_pp": st["binary"]["delta_pp"],
            "binary_delta_pp_cboot_ci95": st["binary"]["delta_pp_cboot_ci95"],
            "binary_cluster_perm_p": st["binary"]["cluster_perm_p"],
            "partial_delta_pp": st["partial"]["delta_pp"],
            "partial_cluster_wilcoxon_p": st["partial"]["cluster_wilcoxon_p"],
            "lop_total_usd": st["cost"]["lop_total_usd"],
            "peer_total_usd": st["cost"]["peer_total_usd"],
            "ratio_of_sums": st["cost"]["ratio_of_sums"],
            "fieller_ci95": st["cost"]["fieller_ci95"],
            "cost_cluster_perm_log_ratio_p": st["cost"]["cluster_perm_log_ratio_p"],
            "cost_cluster_wilcoxon_p": st["cost"]["cluster_wilcoxon_p"],
        }

    proxy400_diag = {
        "note": (
            "Diagnostic only; all 6 pairs remain in primary ITT/all-scored tables. "
            "All 11/11 HTTP 400s (6 Claude Code, 5 Codex CLI, 0 lop) were rejected "
            "locally before upstream dispatch by local_operator/evaluation/wire_meter.py "
            "(_MAX_REQUEST_BODY_BYTES = 67,108,864 bytes / 64 MiB)."
        ),
        "excluded_pairs": http400_pairs,
        "sonnet55_all82": _compact_diag(
            compute_subset_stats(
                [p for p in pairs if p["family"] == "sonnet55" and _no_http400(p)], 920
            )
        ),
        "sonnet55_unexposed62": _compact_diag(
            compute_subset_stats(
                [
                    p
                    for p in pairs
                    if p["family"] == "sonnet55" and not p["exposed"] and _no_http400(p)
                ],
                940,
            )
        ),
        "sol62_all82": _compact_diag(
            compute_subset_stats(
                [p for p in pairs if p["family"] == "sol62" and _no_http400(p)], 960
            )
        ),
        "sol62_unexposed62": _compact_diag(
            compute_subset_stats(
                [
                    p
                    for p in pairs
                    if p["family"] == "sol62" and not p["exposed"] and _no_http400(p)
                ],
                980,
            )
        ),
        "sol62_unexposed62_strict_parity": _compact_diag(
            compute_subset_stats(
                [
                    p
                    for p in pairs
                    if p["family"] == "sol62"
                    and not p["exposed"]
                    and p["strict_parity"]
                    and _no_http400(p)
                ],
                1000,
            )
        ),
    }

    # Near-1.0 strict binary=0 audit
    near_one = [
        {
            "family": e["family"],
            "block": e["block"],
            "harness": e["harness"],
            "task_id": e["task_id"],
            "partial": e["partial"],
            "binary": e["binary"],
        }
        for e in episodes
        if e["scored"] and e["partial"] is not None and 0.99 <= float(e["partial"]) < 1.0
    ]

    # Top paired USD outliers (by absolute diff, both blocks)
    eval_exceptions = [
        {
            "family": e["family"],
            "block": e["block"],
            "harness": e["harness"],
            "task_id": e["task_id"],
            "cohort": e["cohort"],
            "provider_reported_usd": e["provider_reported_usd"],
            "ok_requests": e["ok_requests"],
            "terminal_reason": e["terminal_reason"],
        }
        for e in episodes
        if not e["scored"]
    ]

    return {
        "schema_version": "osworld21_matched82_summary.v1",
        "seed": SEED,
        "n_bootstrap": N_BOOT,
        "n_permutation": N_PERM,
        "episodes_sha256": identity["episodes_archive"]["sha256"],
        "obf_k2_boundaries": {
            "block_1_per_test_alpha": OBF_BLOCK1_ALPHA,
            "block_1_bonferroni_2model_alpha": OBF_BLOCK1_BONF,
            "block_2_final_per_test_alpha": OBF_BLOCK2_ALPHA,
            "block_2_final_bonferroni_2model_alpha": OBF_BLOCK2_BONF,
            "bonferroni_comparison_rule": (
                "Compare raw p against 0.0240, OR multiplied p_bonf=min(1, 2*p_raw) "
                "against 0.0480 (equivalent; never compare p_bonf against 0.0240)."
            ),
            "exact_obf_alpha_025_note": (
                "Pre-registered halved boundaries (0.0026, 0.0240) yield exact per-model "
                "Type I error 0.025203 (2-model union bound 0.050405, +0.0004 above 0.05) "
                "vs. exact bivariate-normal OBF at alpha=0.025 (0.001459, 0.024419); "
                "no observed p-value falls inside either interval."
            ),
        },
        "global_audit": {
            "total_episodes": len(episodes),
            "total_matched_pairs": len(pairs),
            "total_http_requests": sum(e["requests"] for e in episodes),
            "total_ok_requests": sum(e["ok_requests"] for e in episodes),
            "total_priced_requests": sum(e["priced_requests"] for e in episodes),
            "total_http_400_requests": sum(e["http_400_requests"] for e in episodes),
            "total_cap_refusals": sum(e["cap_refusals"] for e in episodes),
            "unknown_cost_ok_requests": sum(e["unknown_cost_ok_requests"] for e in episodes),
            "unknown_cost_http2xx_rejected_requests": sum(
                e["unknown_cost_http2xx_rejected_requests"] for e in episodes
            ),
            "missing_wire_model_requests": sum(e["missing_wire_model_requests"] for e in episodes),
            "total_provider_reported_usd": round(
                sum(e["provider_reported_usd"] for e in episodes), 6
            ),
            "total_elapsed_hours": round(sum(e["elapsed_s"] for e in episodes) / 3600.0, 4),
            "unscored_evaluator_exceptions": eval_exceptions,
            "near_one_strict_binary_zero": near_one,
        },
        "families": families,
        "family_wise_error_control": fwer,
        "cross_model_secondary": cross_model,
        "diagnostics_non_primary": {
            "sol62_excluding_b2_t021_cache_miss_pair": {
                "note": (
                    "Diagnostic only; B2 task_021 ($6.4682 lop at 5.2% cache-read share, "
                    "partial=1.0 vs $0.6274 codex partial=0.0; fresh_input_tokens also "
                    "shifted 51->2 at seq=13 when cached_input_tokens hit 0) IS retained "
                    "verbatim in all primary ITT, all-scored, and strict-parity tables."
                ),
                "n_pairs": sol_diag["n_pairs"],
                "ratio_of_sums": sol_diag["cost"]["ratio_of_sums"],
                "fieller_ci95": sol_diag["cost"]["fieller_ci95"],
                "cboot_ratio_ci95": sol_diag["cost"]["cboot_ratio_ci95"],
                "cluster_perm_log_ratio_p": sol_diag["cost"]["cluster_perm_log_ratio_p"],
                "cluster_wilcoxon_p": sol_diag["cost"]["cluster_wilcoxon_p"],
            },
            "excluding_local_proxy_64mib_http400_pairs": proxy400_diag,
        },
    }


def _style_matplotlib() -> None:
    plt.switch_backend("Agg")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.6,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.edgecolor": "#64748b",
            "axes.linewidth": 0.85,
            "axes.facecolor": "#ffffff",
            "figure.facecolor": "#ffffff",
            "grid.color": "#e2e8f0",
            "grid.linewidth": 0.65,
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "text.color": "#0f172a",
            "legend.frameon": True,
            "legend.facecolor": "#f8fafc",
            "legend.edgecolor": "#cbd5e1",
            "svg.hashsalt": SVG_HASH_SALT,
            "svg.fonttype": "path",
            "text.parse_math": False,
        }
    )


def _save_fig(
    fig: Figure,
    stem: str,
    *,
    fig_dir: Path = FIGURES_DIR,
    also_png: bool = False,
) -> list[str]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    out: list[str] = []
    svg_path = fig_dir / f"{stem}.svg"
    fig.savefig(
        svg_path,
        format="svg",
        bbox_inches="tight",
        pad_inches=0.16,
        metadata={"Date": None, "Creator": "local-operator matched-offline82 replay.py"},
    )
    out.append(svg_path.name)
    if also_png:
        png_path = fig_dir / f"{stem}.png"
        fig.savefig(png_path, format="png", dpi=200, bbox_inches="tight", pad_inches=0.16)
        out.append(png_path.name)
    plt.close(fig)
    return out


def _draw_sig_bracket(
    ax: Any,
    x1: float,
    x2: float,
    y: float,
    h: float,
    label: str,
    *,
    color: str = "#0f172a",
    fontsize: float = 8.1,
) -> None:
    ax.plot(
        [x1, x1, x2, x2],
        [y, y + h, y + h, y],
        color=color,
        linewidth=1.05,
        clip_on=False,
    )
    ax.text(
        0.5 * (x1 + x2),
        y + h + h * 0.28,
        label,
        ha="center",
        va="bottom",
        fontsize=fontsize,
        fontweight="bold" if "*" in label else "normal",
        color=color,
    )


def _add_colored_spans(
    ax: Any,
    x: float,
    y: float,
    spans: list[tuple[str, str, str]],
    *,
    fontsize: float = 7.9,
    sep: float = 2.5,
    box_alignment: tuple[float, float] = (0.0, 0.5),
) -> None:
    """Place a single line of independently colored/weighted text tokens."""
    children = [
        TextArea(txt, textprops={"color": col, "fontsize": fontsize, "fontweight": wt})
        for txt, col, wt in spans
    ]
    packer = HPacker(children=children, align="baseline", pad=0, sep=sep)
    ab = AnnotationBbox(
        packer,
        (x, y),
        xycoords="data",
        box_alignment=box_alignment,
        frameon=False,
        pad=0,
    )
    ax.add_artist(ab)


def _add_colored_lines(
    ax: Any,
    x: float,
    y: float,
    lines: list[list[tuple[str, str, str]]],
    *,
    fontsize: float = 7.5,
    h_sep: float = 2.2,
    v_sep: float = 1.6,
    box_alignment: tuple[float, float] = (0.5, 0.0),
) -> None:
    """Place stacked lines of independently colored/weighted text tokens."""
    rows = [
        HPacker(
            children=[
                TextArea(
                    txt,
                    textprops={"color": col, "fontsize": fontsize, "fontweight": wt},
                )
                for txt, col, wt in line
            ],
            align="baseline",
            pad=0,
            sep=h_sep,
        )
        for line in lines
    ]
    vbox = VPacker(children=rows, align="center", pad=0, sep=v_sep)
    ab = AnnotationBbox(
        vbox,
        (x, y),
        xycoords="data",
        box_alignment=box_alignment,
        frameon=False,
        pad=0,
    )
    ax.add_artist(ab)


def render_figures(
    summary: dict[str, Any],
    pairs: list[dict[str, Any]],
    *,
    fig_dir: Path = FIGURES_DIR,
    also_png: bool = False,
) -> dict[str, list[str]]:
    _style_matplotlib()
    saved: dict[str, list[str]] = {}

    c_lop = "#1f6feb"
    c_comp = "#e06c38"
    c_unx = "#0969da"
    c_exp = "#8250df"
    c_pos = "#1a7f37"
    c_neg = "#cf222e"
    c_neu = "#334155"
    c_slate = "#64748b"
    c_teal = "#0f766e"

    # =========================================================================
    # FIG 1: Strict Binary & Mean Partial Accuracy + Paired-Effect Forest Plot
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.6), gridspec_kw={"height_ratios": [1.0, 1.18]})
    fig.subplots_adjust(hspace=0.40, wspace=0.20, top=0.84, bottom=0.10)

    # Top-left: Binary completion bars (pooled K=2 all-82 ITT)
    ax = axes[0, 0]
    x_pos = np.array([0.0, 1.0])
    w = 0.34
    son = summary["families"]["sonnet55"]["pooled_all82_itt"]
    sol = summary["families"]["sol62"]["pooled_all82_itt"]
    lop_rates = [100 * son["binary"]["lop_rate"], 100 * sol["binary"]["lop_rate"]]
    peer_rates = [100 * son["binary"]["peer_rate"], 100 * sol["binary"]["peer_rate"]]
    lop_err_lo = [
        lop_rates[0] - 100 * son["binary"]["lop_ci95"][0],
        lop_rates[1] - 100 * sol["binary"]["lop_ci95"][0],
    ]
    lop_err_hi = [
        100 * son["binary"]["lop_ci95"][1] - lop_rates[0],
        100 * sol["binary"]["lop_ci95"][1] - lop_rates[1],
    ]
    peer_err_lo = [
        peer_rates[0] - 100 * son["binary"]["peer_ci95"][0],
        peer_rates[1] - 100 * sol["binary"]["peer_ci95"][0],
    ]
    peer_err_hi = [
        100 * son["binary"]["peer_ci95"][1] - peer_rates[0],
        100 * sol["binary"]["peer_ci95"][1] - peer_rates[1],
    ]

    ax.bar(x_pos - w / 2, lop_rates, w, color=c_lop, edgecolor="#1e293b", linewidth=0.65)
    ax.bar(x_pos + w / 2, peer_rates, w, color=c_comp, edgecolor="#1e293b", linewidth=0.65)
    ax.errorbar(
        x_pos - w / 2,
        lop_rates,
        yerr=[lop_err_lo, lop_err_hi],
        fmt="none",
        ecolor="#0f172a",
        capsize=4.5,
        lw=1.2,
    )
    ax.errorbar(
        x_pos + w / 2,
        peer_rates,
        yerr=[peer_err_lo, peer_err_hi],
        fmt="none",
        ecolor="#0f172a",
        capsize=4.5,
        lw=1.2,
    )

    for i, st in enumerate((son, sol)):
        ly = lop_rates[i] + lop_err_hi[i]
        py = peer_rates[i] + peer_err_hi[i]
        ax.text(
            x_pos[i] - w / 2,
            ly + 1.4,
            f"{st['binary']['lop_passes']}/164\n({lop_rates[i]:.1f}%)\n"
            f"${st['cost']['usd_per_solved_lop']:.2f}/pass",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color="#0f172a",
        )
        ax.text(
            x_pos[i] + w / 2,
            py + 1.4,
            f"{st['binary']['peer_passes']}/164\n({peer_rates[i]:.1f}%)\n"
            f"${st['cost']['usd_per_solved_peer']:.2f}/pass",
            ha="center",
            va="bottom",
            fontsize=8.0,
            color=c_neu,
        )
        top_y = max(ly, py) + 16.5
        pv = st["binary"]["cluster_perm_p"]
        ct = st["binary"]["pair_contingency"]
        _draw_sig_bracket(
            ax,
            x_pos[i] - w / 2,
            x_pos[i] + w / 2,
            top_y,
            1.8,
            f"Δ={st['binary']['delta_pp']:+.1f} pp | cPerm p={fmt_p(pv)} "
            f"({sig_stars(pv)})\ndisc: {ct['lop_only']} vs {ct['peer_only']}",
            color=c_pos if pv < 0.05 else c_neu,
            fontsize=8.2,
        )
    ax.set_xticks(x_pos)
    ax.set_xticklabels(
        ["Claude Sonnet 5.5\nvs. Claude Code 2.1.337", "GPT-6.2 Sol\nvs. Codex CLI 0.174.0"],
        fontsize=9.1,
    )
    ax.set_ylabel("Strict Binary Completion (%  |  exact 1.0)")
    ax.set_ylim(0, 88)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.grid(axis="y", alpha=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title("A. Strict Binary Completion (All-82 ITT, K=2)", pad=10)

    # Top-right: Mean partial score bars (pooled K=2 all-82 ITT)
    ax = axes[0, 1]
    lp_r = [100 * son["partial"]["lop_mean"], 100 * sol["partial"]["lop_mean"]]
    pp_r = [100 * son["partial"]["peer_mean"], 100 * sol["partial"]["peer_mean"]]
    lp_lo = [
        lp_r[0] - 100 * son["partial"]["lop_ci95"][0],
        lp_r[1] - 100 * sol["partial"]["lop_ci95"][0],
    ]
    lp_hi = [
        100 * son["partial"]["lop_ci95"][1] - lp_r[0],
        100 * sol["partial"]["lop_ci95"][1] - lp_r[1],
    ]
    pp_lo = [
        pp_r[0] - 100 * son["partial"]["peer_ci95"][0],
        pp_r[1] - 100 * sol["partial"]["peer_ci95"][0],
    ]
    pp_hi = [
        100 * son["partial"]["peer_ci95"][1] - pp_r[0],
        100 * sol["partial"]["peer_ci95"][1] - pp_r[1],
    ]

    ax.bar(x_pos - w / 2, lp_r, w, color=c_lop, edgecolor="#1e293b", linewidth=0.65)
    ax.bar(x_pos + w / 2, pp_r, w, color=c_comp, edgecolor="#1e293b", linewidth=0.65)
    ax.errorbar(
        x_pos - w / 2,
        lp_r,
        yerr=[lp_lo, lp_hi],
        fmt="none",
        ecolor="#0f172a",
        capsize=4.5,
        lw=1.2,
    )
    ax.errorbar(
        x_pos + w / 2,
        pp_r,
        yerr=[pp_lo, pp_hi],
        fmt="none",
        ecolor="#0f172a",
        capsize=4.5,
        lw=1.2,
    )

    for i, st in enumerate((son, sol)):
        ly = lp_r[i] + lp_hi[i]
        py = pp_r[i] + pp_hi[i]
        ax.text(
            x_pos[i] - w / 2,
            ly + 1.4,
            f"{lp_r[i]:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.4,
            fontweight="bold",
        )
        ax.text(
            x_pos[i] + w / 2,
            py + 1.4,
            f"{pp_r[i]:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.4,
            color=c_neu,
        )
        top_y = max(ly, py) + 9.2
        pw = st["partial"]["cluster_wilcoxon_p"]
        _draw_sig_bracket(
            ax,
            x_pos[i] - w / 2,
            x_pos[i] + w / 2,
            top_y,
            1.8,
            f"Δ={st['partial']['delta_pp']:+.1f} pp | cWilc p={fmt_p(pw)} ({sig_stars(pw)})",
            color=c_pos if pw < 0.05 else c_neu,
            fontsize=8.2,
        )
    ax.set_xticks(x_pos)
    ax.set_xticklabels(
        ["Claude Sonnet 5.5\nvs. Claude Code 2.1.337", "GPT-6.2 Sol\nvs. Codex CLI 0.174.0"],
        fontsize=9.1,
    )
    ax.set_ylabel("Mean Partial Score (%)")
    ax.set_ylim(0, 108)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.grid(axis="y", alpha=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title("B. Mean Partial Checkpoint Score (All-82 ITT, K=2)", pad=10)

    # Single shared legend for Panels A & B (never overlaps bars)
    fig1_handles = [
        Patch(
            facecolor=c_lop, edgecolor="#1e293b", linewidth=0.65, label="local-operator 0.118.13"
        ),
        Patch(
            facecolor=c_comp,
            edgecolor="#1e293b",
            linewidth=0.65,
            label="First-party CLI peer (Claude Code / Codex CLI)",
        ),
    ]
    fig.legend(
        handles=fig1_handles,
        loc="upper center",
        ncol=2,
        fontsize=8.6,
        bbox_to_anchor=(0.5, 0.902),
    )

    # Bottom row: Forest plots of paired deltas (Binary pp & Partial pp) across cohorts
    forest_rows = [
        (
            "Sonnet 5.5 · All-82 ITT (164p)",
            summary["families"]["sonnet55"]["pooled_all82_itt"],
            c_lop,
        ),
        (
            "Sonnet 5.5 · All-scored (161p)",
            summary["families"]["sonnet55"]["pooled_all_scored"],
            c_lop,
        ),
        (
            "Sonnet 5.5 · Unexposed-62 (124p)",
            summary["families"]["sonnet55"]["pooled_unexposed62_itt"],
            c_unx,
        ),
        (
            "Sonnet 5.5 · Exposed-20 (40p)",
            summary["families"]["sonnet55"]["pooled_exposed20_itt"],
            c_exp,
        ),
        (
            "Sol 6.2 · All-82 ITT (164p)",
            summary["families"]["sol62"]["pooled_all82_itt"],
            c_comp,
        ),
        (
            "Sol 6.2 · All-scored (162p)",
            summary["families"]["sol62"]["pooled_all_scored"],
            c_comp,
        ),
        (
            "Sol 6.2 · Unexposed-62 (124p)",
            summary["families"]["sol62"]["pooled_unexposed62_itt"],
            "#c2410c",
        ),
        (
            "Sol 6.2 · Exposed-20 (40p)",
            summary["families"]["sol62"]["pooled_exposed20_itt"],
            c_exp,
        ),
        (
            "Cross-Model · All-82 ITT (328p)†",
            summary["cross_model_secondary"]["pooled_all82_itt"],
            c_teal,
        ),
        (
            "Cross-Model · Unexp-62 (248p)†",
            summary["cross_model_secondary"]["pooled_unexposed62_itt"],
            c_teal,
        ),
    ]
    ys = np.arange(len(forest_rows))[::-1]

    # Bottom-left: Binary paired Δ (pp)
    ax = axes[1, 0]
    ax.axvline(0.0, color="#475569", linestyle="--", linewidth=1.0, zorder=1)
    ax.axhline(5.5, color="#e2e8f0", linewidth=0.9)
    ax.axhline(1.5, color="#e2e8f0", linewidth=0.9)
    for y, (_lbl, st, col) in zip(ys, forest_rows):
        d = st["binary"]["delta_pp"]
        lo, hi = st["binary"]["delta_pp_cboot_ci95"]
        pv = st["binary"]["cluster_perm_p"]
        star = sig_stars(pv)
        sig_p = pv < 0.05 and d > 0
        ax.plot([lo, hi], [y, y], color=col, linewidth=2.3, solid_capstyle="round", zorder=2)
        ax.scatter([d], [y], color=col, s=58, edgecolor="#0f172a", linewidth=0.7, zorder=3)
        _add_colored_spans(
            ax,
            30.6,
            float(y),
            [
                (f"{d:+.1f} pp ", "#0f172a" if sig_p else c_neu, "bold" if sig_p else "normal"),
                (
                    f"p={fmt_p(pv)} ({star})",
                    c_pos if sig_p else c_neu,
                    "bold" if sig_p else "normal",
                ),
            ],
            fontsize=8.0,
            sep=3.0,
        )
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in forest_rows], fontsize=8.3)
    ax.set_xlim(-14, 56)
    ax.set_xticks([-10, 0, 10, 20, 30])
    ax.set_xlabel("Paired Binary Δ = lop − peer (pp, 95% cluster bootstrap CI)")
    ax.grid(axis="x", alpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title("C. Paired Strict Binary Δ Across Cohorts (cPerm p)", pad=8)

    # Bottom-right: Partial paired Δ (pp)
    ax = axes[1, 1]
    ax.axvline(0.0, color="#475569", linestyle="--", linewidth=1.0, zorder=1)
    ax.axhline(5.5, color="#e2e8f0", linewidth=0.9)
    ax.axhline(1.5, color="#e2e8f0", linewidth=0.9)
    for y, (_lbl, st, col) in zip(ys, forest_rows):
        d = st["partial"]["delta_pp"]
        lo, hi = st["partial"]["delta_pp_cboot_ci95"]
        pw = st["partial"]["cluster_wilcoxon_p"]
        pp_val = st["partial"]["cluster_perm_p"]
        sig_w = pw < 0.05 and d > 0
        sig_p = pp_val < 0.05 and d > 0
        ax.plot([lo, hi], [y, y], color=col, linewidth=2.3, solid_capstyle="round", zorder=2)
        ax.scatter([d], [y], color=col, s=58, edgecolor="#0f172a", linewidth=0.7, zorder=3)
        _add_colored_spans(
            ax,
            14.2,
            float(y),
            [
                (
                    f"{d:+.1f} pp",
                    "#0f172a" if (sig_w or sig_p) else c_neu,
                    "bold" if (sig_w or sig_p) else "normal",
                ),
                (
                    f"W={fmt_p(pw)} ({sig_stars(pw)})",
                    c_pos if sig_w else c_neu,
                    "bold" if sig_w else "normal",
                ),
                ("|", "#94a3b8", "normal"),
                (
                    f"P={fmt_p(pp_val)} ({sig_stars(pp_val)})",
                    c_pos if sig_p else c_neu,
                    "bold" if sig_p else "normal",
                ),
            ],
            fontsize=7.7,
            sep=3.0,
        )
    ax.set_yticks(ys)
    ax.set_yticklabels(["" for _ in forest_rows])
    ax.set_xlim(-13, 45)
    ax.set_xticks([-10, 0, 10])
    ax.set_xlabel("Paired Partial Δ = lop − peer (pp, 95% cluster bootstrap CI)")
    ax.grid(axis="x", alpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title("D. Paired Mean Partial Δ Across Cohorts (W=cWilc, P=cPerm)", pad=8)

    fig.suptitle(
        "OSWorld 2.1 Offline-82 (K=2, 656 Episodes): Same-Model Matched Accuracy & Paired Effects",
        fontsize=12.6,
        fontweight="bold",
        y=0.968,
    )
    fig.text(
        0.5,
        0.928,
        "local-operator 0.118.13 (c238861842) vs. Claude Code 2.1.337 & Codex CLI 0.174.0  |  "
        "Judge/Sim: claude-sonnet-4.6  |  41/41 counterbalanced",
        ha="center",
        fontsize=8.6,
        color="#475569",
    )
    fig.text(
        0.5,
        0.016,
        "Error bars: 95% task-cluster bootstrap CIs (10k draws, seed=20261206). "
        "Row colors (C–D): blue=Sonnet, orange=Sol, purple=Exposed-20, teal=Cross-Model.\n"
        "Unadjusted two-sided stars: * p < 0.05, ** p < 0.01, *** p < 0.001, ns ≥ 0.05 "
        "(OBF K=2 final α₂ = 0.0480 / 0.0240 Bonf ×2). "
        "†Secondary non-preregistered pooling.",
        ha="center",
        fontsize=8.0,
        color="#475569",
        linespacing=1.35,
    )
    saved["fig1"] = _save_fig(
        fig, "fig1_binary_and_partial_paired", fig_dir=fig_dir, also_png=also_png
    )

    # =========================================================================
    # FIG 2: Matched-Pair Wire Cost Scatter (Log-Log, N=164 pairs/model)
    # =========================================================================
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(13.0, 7.2),
        gridspec_kw={"height_ratios": [1.0, 0.23]},
    )
    fig.subplots_adjust(wspace=0.14, hspace=0.28, top=0.84, bottom=0.09)
    panel_tags = ("A.", "B.")
    tick_vals = [0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
    tick_lbls = ["$0.05", "$0.10", "$0.25", "$0.50", "$1", "$2", "$4", "$8"]

    for col_idx, fam in enumerate(("sonnet55", "sol62")):
        ax = axes[0, col_idx]
        ax_card = axes[1, col_idx]
        ax_card.axis("off")

        fp = [p for p in pairs if p["family"] == fam]
        st_all = summary["families"][fam]["pooled_all82_itt"]
        st_unx = summary["families"][fam]["pooled_unexposed62_itt"]
        bonf_w = summary["family_wise_error_control"]["pooled_all82_itt"][
            "cost_cluster_wilcoxon_p"
        ]["bonferroni_x2"][fam]

        lo_lim, hi_lim = 0.05, 11.5
        grid_x = np.logspace(math.log10(lo_lim), math.log10(hi_lim), 200)
        ax.fill_between(grid_x, lo_lim, grid_x, color="#dcfce7", alpha=0.36, zorder=0)
        ax.plot(
            grid_x,
            grid_x,
            color=c_neu,
            linestyle="--",
            linewidth=1.15,
            label="Equal cost (y = x)",
            zorder=1,
        )
        r_all = st_all["cost"]["ratio_of_sums"]
        ax.plot(
            grid_x,
            grid_x * r_all,
            color=c_lop if fam == "sonnet55" else c_comp,
            linewidth=1.35,
            linestyle="-",
            alpha=0.85,
            label=f"Pooled ratio R = {r_all:.3f}×",
            zorder=1,
        )

        unx_x = [p["peer"]["provider_reported_usd"] for p in fp if not p["exposed"]]
        unx_y = [p["lop"]["provider_reported_usd"] for p in fp if not p["exposed"]]
        exp_x = [p["peer"]["provider_reported_usd"] for p in fp if p["exposed"]]
        exp_y = [p["lop"]["provider_reported_usd"] for p in fp if p["exposed"]]

        ax.scatter(
            unx_x,
            unx_y,
            s=32,
            c=c_unx,
            alpha=0.74,
            edgecolor="#ffffff",
            linewidth=0.45,
            label=f"Unexposed-62 (n={len(unx_x)})",
            zorder=3,
        )
        ax.scatter(
            exp_x,
            exp_y,
            s=44,
            marker="^",
            c=c_exp,
            alpha=0.90,
            edgecolor="#0f172a",
            linewidth=0.45,
            label=f"Exposed-20 (n={len(exp_x)})",
            zorder=4,
        )

        # Annotate notable tail points in verified empty space (zero point collisions)
        if fam == "sonnet55":
            annots = [
                (2, "079", "t079 B2 ($8 cap,\n0.95 vs 0.80)", (-12, -2), "right", "center"),
                (2, "094", "t094 B2", (-10, -8), "right", "top"),
                (1, "047", "t047 B1 (1.0 vs 0.0)", (-10, -14), "right", "top"),
                (1, "081", "t081 B1 (-$3.75)", (-10, 0), "right", "center"),
                (2, "043", "t043 B2", (10, -2), "left", "center"),
            ]
        else:
            annots = [
                (2, "021", "t021 B2 (5.2% cache,\n1.0 vs 0.0, +$5.84)", (10, -4), "left", "center"),
                (2, "048", "t048 B2 (0.58 vs 0.17)", (10, 5), "left", "bottom"),
                (2, "029", "t029 B2", (10, 4), "left", "bottom"),
                (2, "107", "t107 B2", (10, -14), "left", "top"),
            ]
        for blk_t, tid_t, txt, ofs, ha_mode, va_mode in annots:
            pt = next(p for p in fp if p["block"] == blk_t and p["task_id"] == tid_t)
            px = pt["peer"]["provider_reported_usd"]
            py = pt["lop"]["provider_reported_usd"]
            ax.annotate(
                txt,
                xy=(px, py),
                xytext=ofs,
                textcoords="offset points",
                ha=ha_mode,
                va=va_mode,
                fontsize=7.9,
                color="#1e293b",
                arrowprops={"arrowstyle": "-", "color": c_slate, "lw": 0.75},
            )

        ax.text(
            0.97,
            0.03,
            "lop cheaper (below y = x) ↓",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=8.2,
            color=c_pos,
            fontweight="bold",
        )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lo_lim, hi_lim)
        ax.set_ylim(lo_lim, hi_lim)
        ax.set_xticks(tick_vals)
        ax.xaxis.set_major_formatter(mticker.FixedFormatter(tick_lbls))
        ax.xaxis.set_minor_formatter(mticker.NullFormatter())
        ax.set_yticks(tick_vals)
        ax.yaxis.set_major_formatter(mticker.FixedFormatter(tick_lbls))
        ax.yaxis.set_minor_formatter(mticker.NullFormatter())
        if col_idx == 1:
            ax.tick_params(axis="y", labelleft=False)
        ax.grid(True, which="major", alpha=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_xlabel(f"{PEER_LABELS[fam]} wire spend per episode (USD, log scale)")
        if col_idx == 0:
            ax.set_ylabel("local-operator 0.118.13 wire spend (USD, log)")
        ax.set_title(f"{panel_tags[col_idx]} {FAMILY_TITLES[fam]} vs. {PEER_LABELS[fam]}", pad=10)
        ax.legend(loc="upper left", fontsize=8.0)

        # Dedicated unobstructed summary card below x-axis
        pw = st_all["cost"]["cluster_wilcoxon_p"]
        pp_val = st_all["cost"]["cluster_perm_log_ratio_p"]
        f_lo, f_hi = st_all["cost"]["fieller_ci95"]
        unx_pp = st_unx["cost"]["cluster_perm_log_ratio_p"]
        card = (
            f"All-82 ITT (164p): ${st_all['cost']['lop_total_usd']:.2f} vs "
            f"${st_all['cost']['peer_total_usd']:.2f} ({st_all['cost']['pct_change']:+.1f}%)"
            f"  |  Cheaper: {st_all['cost']['cheaper_pairs']}/164 "
            f"({st_all['cost']['cheaper_pairs_pct']:.1f}%)\n"
            f"Pooled R = {r_all:.3f}× [{_fmt_opt(f_lo)}, {_fmt_opt(f_hi)}]"
            f"  |  cPerm p = {fmt_p(pp_val)} ({sig_stars(pp_val)})\n"
            f"Per-task cWilc p = {fmt_p(pw)} ({sig_stars(pw)})"
            f"  |  Bonf ×2 = {fmt_p(bonf_w)} ({sig_stars(bonf_w)})\n"
            f"Unexposed-62 (124p): R = {st_unx['cost']['ratio_of_sums']:.3f}×"
            f"  |  cPerm p = {fmt_p(unx_pp)} ({sig_stars(unx_pp)})"
        )
        ax_card.text(
            0.5,
            0.58,
            card,
            transform=ax_card.transAxes,
            fontsize=8.0,
            va="center",
            ha="center",
            family="monospace",
            linespacing=1.42,
            bbox={
                "boxstyle": "round,pad=0.45",
                "facecolor": "#f8fafc",
                "edgecolor": "#cbd5e1",
                "linewidth": 0.9,
            },
        )

    fig.suptitle(
        "Paired Episode Wire Cost (Log-Log, All 164/164 Matched Pairs per Model Family)",
        fontsize=12.6,
        fontweight="bold",
        y=0.955,
    )
    fig.text(
        0.5,
        0.902,
        "100% provider-reported OpenRouter billing across all 34,198 priced API calls "
        "(zero rate-card fallback; all paid tail episodes retained)",
        ha="center",
        fontsize=8.6,
        color="#475569",
    )
    fig.text(
        0.5,
        0.015,
        "Points below y = x indicate lower local-operator spend (green). Axes start at $0.05 "
        "so all 164/164 pairs per model render with zero clipping.\n"
        "Stars: * p < 0.05, ** p < 0.01, *** p < 0.001, ns ≥ 0.05 (two-sided; Bonf ×2 shown "
        "vs. OBF α₂ = 0.0480). Right-tail t047/t079/t048/t021 beat or matched peer.",
        ha="center",
        fontsize=8.0,
        color="#475569",
        linespacing=1.35,
    )
    saved["fig2"] = _save_fig(fig, "fig2_paired_cost_scatter", fig_dir=fig_dir, also_png=also_png)

    # =========================================================================
    # FIG 3: Task-Level Mean Partial-Score Deltas (All 82 Tasks) + Terminations
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.5), gridspec_kw={"height_ratios": [1.38, 0.84]})
    fig.subplots_adjust(hspace=0.56, wspace=0.35, top=0.89, bottom=0.145)
    top_tags = ("A.", "B.")
    bot_tags = ("C.", "D.")

    for col_idx, fam in enumerate(("sonnet55", "sol62")):
        ax = axes[0, col_idx]
        fp = [p for p in pairs if p["family"] == fam]
        by_t: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for p in fp:
            by_t[p["task_id"]].append(p)
        deltas = []
        for tid in sorted(by_t):
            rs = by_t[tid]
            d_mean = (
                float(
                    np.mean(
                        [
                            (float(r["lop"]["partial"]) if r["lop"]["scored"] else 0.0)
                            - (float(r["peer"]["partial"]) if r["peer"]["scored"] else 0.0)
                            for r in rs
                        ]
                    )
                )
                * 100.0
            )
            any_unsc = any((not r["lop"]["scored"]) or (not r["peer"]["scored"]) for r in rs)
            deltas.append((d_mean, tid, rs[0]["exposed"], any_unsc))
        deltas.sort(key=lambda x: x[0])

        xs = np.arange(len(deltas))
        vals = [d[0] for d in deltas]
        colors = [
            c_slate if d[3] else (c_pos if d[0] > 1e-6 else (c_neg if d[0] < -1e-6 else "#cbd5e1"))
            for d in deltas
        ]
        ax.bar(xs, vals, width=0.82, color=colors, edgecolor="none")
        ax.axhline(0.0, color=c_neu, linewidth=0.9)

        n_pos = sum(1 for d in deltas if d[0] > 1e-6)
        n_neg = sum(1 for d in deltas if d[0] < -1e-6)
        n_tie = len(deltas) - n_pos - n_neg
        st_itt = summary["families"][fam]["pooled_all82_itt"]
        st_sc = summary["families"][fam]["pooled_all_scored"]
        itt_w = st_itt["partial"]["cluster_wilcoxon_p"]
        itt_p = st_itt["partial"]["cluster_perm_p"]
        sc_w = st_sc["partial"]["cluster_wilcoxon_p"]
        sc_p = st_sc["partial"]["cluster_perm_p"]
        ax.text(
            0.025,
            0.955,
            f"lop ahead: {n_pos} tasks  |  tied: {n_tie}  |  peer ahead: {n_neg}\n"
            f"All-82 ITT Δ = {st_itt['partial']['delta_pp']:+.2f} pp  "
            f"(W={fmt_p(itt_w)} {sig_stars(itt_w)} | P={fmt_p(itt_p)} {sig_stars(itt_p)})\n"
            f"All-scored Δ = {st_sc['partial']['delta_pp']:+.2f} pp  "
            f"(W={fmt_p(sc_w)} {sig_stars(sc_w)} | P={fmt_p(sc_p)} {sig_stars(sc_p)})",
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=7.6,
            bbox={"boxstyle": "round,pad=0.34", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
        )
        # Anchor unscored task_025 / task_040 with visible slate diamond markers
        for idx_x, (dv, tid, _exp, any_unsc) in enumerate(deltas):
            if any_unsc:
                ax.scatter(
                    [idx_x],
                    [dv],
                    marker="D",
                    s=36,
                    color=c_slate,
                    edgecolor="#0f172a",
                    linewidth=0.65,
                    zorder=4,
                )
                ax.annotate(
                    f"t{tid}†",
                    xy=(idx_x, dv),
                    xytext=(0, -15 if dv <= 0 else 9),
                    textcoords="offset points",
                    ha="center",
                    fontsize=7.3,
                    color="#334155",
                    fontweight="bold",
                )
        ax.set_xlim(-1, 82)
        ax.set_ylim(-108, 108)
        ax.set_xlabel("82 Offline Tasks (sorted by 2-block mean paired Δ)")
        if col_idx == 0:
            ax.set_ylabel("Mean Partial Δ = lop − peer (pp)")
        ax.grid(axis="y", alpha=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_title(f"{top_tags[col_idx]} {FAMILY_TITLES[fam]} — Task-Mean Partial Δ (K=2)", pad=8)

        # Bottom row: Termination breakdown across 164 episodes per arm
        ax_b = axes[1, col_idx]
        arm_rows = [
            (
                PEER_LABELS[fam].replace(" 2.1", "\n2.1").replace(" 0.174", "\n0.174"),
                [p["peer"] for p in fp],
            ),
            ("local-operator\n0.118.13", [p["lop"] for p in fp]),
        ]
        cats = [
            ("completed", "Completed", c_teal),
            ("wall_timeout", "Wall timeout (3600s)", "#b45309"),
            ("cap_hit", "Spend cap ($8.00)", "#7e22ce"),
            ("failed", "Failed exit (proxy 64 MiB 400)", "#dc2626"),
            ("infra_error", "Upstream eval exception†", c_slate),
        ]
        y_idx = np.arange(2)
        lefts = np.zeros(2)
        for cat_key, cat_lbl, cat_col in cats:
            cnts = []
            for _lbl, eps in arm_rows:
                if cat_key == "cap_hit":
                    c = sum(1 for e in eps if e["cap_refusals"] > 0)
                else:
                    c = sum(1 for e in eps if e["status"] == cat_key and e["cap_refusals"] == 0)
                cnts.append(c)
            arr = np.array(cnts, dtype=float)
            ax_b.barh(
                y_idx,
                arr,
                left=lefts,
                height=0.52,
                color=cat_col,
                edgecolor="#ffffff",
                linewidth=0.6,
                label=cat_lbl,
            )
            for row_i, cv in enumerate(cnts):
                if cv >= 8:
                    ax_b.text(
                        lefts[row_i] + cv / 2,
                        row_i,
                        f"{cv} ({100 * cv / 164:.1f}%)",
                        ha="center",
                        va="center",
                        fontsize=8.2,
                        color="#ffffff",
                        fontweight="bold",
                    )
            lefts += arr
        # Right-side exact non-completed summary text
        for row_i, (_lbl, eps) in enumerate(arm_rows):
            nc_parts: list[str] = []
            wt = sum(1 for e in eps if e["status"] == "wall_timeout" and e["cap_refusals"] == 0)
            cap = sum(1 for e in eps if e["cap_refusals"] > 0)
            fl = sum(1 for e in eps if e["status"] == "failed" and e["cap_refusals"] == 0)
            ev = sum(1 for e in eps if e["status"] == "infra_error" and e["cap_refusals"] == 0)
            if wt:
                nc_parts.append(f"{wt} wall")
            if cap:
                nc_parts.append(f"{cap} cap")
            if fl:
                fl_400 = sum(
                    1
                    for e in eps
                    if e["status"] == "failed"
                    and e["cap_refusals"] == 0
                    and e["http_400_requests"] > 0
                )
                nc_parts.append(f"{fl} fail‡" if fl_400 == fl else f"{fl} fail")
            if ev:
                nc_parts.append(f"{ev} eval†")
            ax_b.text(
                167.0,
                row_i,
                ", ".join(nc_parts) if nc_parts else "0 non-completed",
                va="center",
                ha="left",
                fontsize=7.7,
                color=c_neu,
            )
        ax_b.set_yticks(y_idx)
        ax_b.set_yticklabels([r[0] for r in arm_rows], fontsize=8.3)
        ax_b.set_xlim(0, 234)
        ax_b.set_xticks([0, 41, 82, 123, 164])
        ax_b.spines["bottom"].set_bounds(0, 164)
        ax_b.set_xlabel("Episodes (out of 164 per arm across K=2 blocks)")
        ax_b.spines["top"].set_visible(False)
        ax_b.spines["right"].set_visible(False)
        ax_b.set_title(
            f"{bot_tags[col_idx]} {FAMILY_TITLES[fam]} — Episode Termination Status (N = 328)",
            pad=6,
        )

    # Two separate, clearly scoped horizontal legends (no cross-row color reuse)
    top_handles = [
        Patch(facecolor=c_pos, label="lop higher partial"),
        Patch(facecolor=c_neg, label="peer higher partial"),
        Patch(facecolor="#cbd5e1", label="Tied (Δ = 0)"),
        Patch(facecolor=c_slate, label="Contains upstream eval exception (t025† / t040†)"),
    ]
    n_eval_exc = len(summary["global_audit"]["unscored_evaluator_exceptions"])
    n_fail_noncap = sum(
        1
        for p in pairs
        for side in ("lop", "peer")
        if p[side]["status"] == "failed" and p[side]["cap_refusals"] == 0
    )
    bot_handles = [
        Patch(facecolor=c_teal, label="Completed"),
        Patch(facecolor="#b45309", label="Wall timeout (3600s)"),
        Patch(facecolor="#7e22ce", label="$8.00 spend cap (1/656)"),
        Patch(facecolor="#dc2626", label=f"Failed exit ({n_fail_noncap}/656)"),
        Patch(facecolor=c_slate, label=f"Upstream eval exception† ({n_eval_exc}/656)"),
    ]
    fig.legend(
        handles=top_handles,
        loc="center",
        ncol=4,
        fontsize=8.0,
        bbox_to_anchor=(0.5, 0.415),
    )
    fig.legend(
        handles=bot_handles,
        loc="center",
        ncol=5,
        fontsize=7.8,
        bbox_to_anchor=(0.5, 0.068),
    )
    fig.suptitle(
        "Per-Task Partial-Score Differences & Episode Termination Breakdown (All 656 Episodes)",
        fontsize=12.6,
        fontweight="bold",
        y=0.955,
    )
    fig.text(
        0.5,
        0.014,
        "W = task-cluster Wilcoxon p, P = task-cluster permutation p "
        "(unadjusted two-sided: * p < 0.05, ** p < 0.01, *** p < 0.001, ns ≥ 0.05).\n"
        "†Upstream OSWorld-V2 eval exceptions (t025, t040; diamond anchors mark Δ position). "
        "‡All 6 competitor failed exits hit local wire_meter 64 MiB HTTP 400 cap "
        "(3 lop t048 exits had 0 HTTP 400s).",
        ha="center",
        fontsize=7.9,
        color="#475569",
        linespacing=1.35,
    )
    saved["fig3"] = _save_fig(
        fig, "fig3_partial_delta_and_termination", fig_dir=fig_dir, also_png=also_png
    )

    # =========================================================================
    # FIG 4: Wire Cost Decomposition + Pooled Ratio Forest + Wall Time + Requests
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.2), gridspec_kw={"height_ratios": [1.16, 0.92]})
    fig.subplots_adjust(hspace=0.42, wspace=0.42, top=0.88, bottom=0.105)

    # Top-left: Stacked billing components across all 164 pairs per arm (WCAG AA contrast)
    ax = axes[0, 0]
    arm_labels = [
        "Sonnet 5.5\nlop 0.118.13",
        "Sonnet 5.5\nClaude Code",
        "Sol 6.2\nlop 0.118.13",
        "Sol 6.2\nCodex CLI",
    ]
    arm_dicts = [
        summary["families"]["sonnet55"]["pooled_all82_itt"]["components"]["lop"],
        summary["families"]["sonnet55"]["pooled_all82_itt"]["components"]["peer"],
        summary["families"]["sol62"]["pooled_all82_itt"]["components"]["lop"],
        summary["families"]["sol62"]["pooled_all82_itt"]["components"]["peer"],
    ]
    xp = np.array([0.0, 0.94, 2.22, 3.16])
    # (key, legend label, bar fill, interior label text color — all >= 5.0:1 WCAG AA)
    comp_specs = [
        ("cache_read_usd", "Cache read ($0.10/M)", "#2563eb", "#ffffff"),
        ("cache_write_5m_usd", "Cache write 5m ($2.50/M)", "#f59e0b", "#0f172a"),
        ("cache_write_1h_usd", "Cache write 1h ($4.00/M)", "#b45309", "#ffffff"),
        ("fresh_input_usd", "Fresh input ($2.00/M)", "#e11d48", "#ffffff"),
        ("output_usd", "Output + thinking ($10/M)", c_teal, "#ffffff"),
    ]
    bottoms = np.zeros(4)
    for key, lbl, col, txt_col in comp_specs:
        vals = np.array([d[key] for d in arm_dicts])
        ax.bar(
            xp,
            vals,
            width=0.62,
            bottom=bottoms,
            color=col,
            edgecolor="#ffffff",
            linewidth=0.5,
            label=lbl,
        )
        for i, v in enumerate(vals):
            if v >= 14.0:
                ax.text(
                    xp[i],
                    bottoms[i] + v / 2,
                    f"${v:.0f}",
                    ha="center",
                    va="center",
                    fontsize=8.2,
                    color=txt_col,
                    fontweight="bold",
                )
        bottoms += vals
    for i, d in enumerate(arm_dicts):
        ax.text(
            xp[i],
            bottoms[i] + 3.2,
            f"${d['total_usd']:.2f}\n({100 * d['cache_read_share']:.1f}% CR)",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
        )
    ax.set_xticks(xp)
    ax.set_xticklabels(arm_labels, fontsize=8.5)
    ax.set_ylabel("Total Pooled Wire Spend (USD, 164 episodes)")
    ax.set_ylim(0, 238)
    ax.grid(axis="y", alpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title("A. Wire Cost by Exact OpenRouter Billing Component", pad=8)
    ax.legend(loc="upper right", fontsize=7.8, ncol=1)

    # Top-right: Pooled cost ratio R = sum(lop)/sum(peer) forest plot with Fieller 95% CI
    ax = axes[0, 1]
    r_rows = [
        ("Sonnet · All-82 ITT (164p)", summary["families"]["sonnet55"]["pooled_all82_itt"], c_lop),
        ("Sonnet · All-scored (161p)", summary["families"]["sonnet55"]["pooled_all_scored"], c_lop),
        (
            "Sonnet · Unexp-62 (124p)",
            summary["families"]["sonnet55"]["pooled_unexposed62_itt"],
            c_unx,
        ),
        (
            "Sonnet · Exposed-20 (40p)",
            summary["families"]["sonnet55"]["pooled_exposed20_itt"],
            c_exp,
        ),
        ("Sol · All-82 ITT (164p)", summary["families"]["sol62"]["pooled_all82_itt"], c_comp),
        ("Sol · All-scored (162p)", summary["families"]["sol62"]["pooled_all_scored"], c_comp),
        ("Sol · Strict-par (160p)", summary["families"]["sol62"]["pooled_strict_parity"], c_comp),
        (
            "Sol · Unexp-62 (124p)",
            summary["families"]["sol62"]["pooled_unexposed62_itt"],
            "#c2410c",
        ),
        ("Sol · Exposed-20 (40p)", summary["families"]["sol62"]["pooled_exposed20_itt"], c_exp),
        (
            "Cross-Model · All-82 (328p)†",
            summary["cross_model_secondary"]["pooled_all82_itt"],
            c_teal,
        ),
        (
            "Cross-Model · Unexp-62 (248p)†",
            summary["cross_model_secondary"]["pooled_unexposed62_itt"],
            c_teal,
        ),
    ]
    ry = np.arange(len(r_rows))[::-1]
    ax.axvspan(0.45, 1.0, color="#dcfce7", alpha=0.34, zorder=0)
    ax.axvline(1.0, color=c_neu, linestyle="--", linewidth=1.05, zorder=1)
    for y, (_lbl, st, col) in zip(ry, r_rows):
        rv = st["cost"]["ratio_of_sums"]
        flo, fhi = st["cost"]["fieller_ci95"]
        pw = st["cost"]["cluster_wilcoxon_p"]
        pp_val = st["cost"]["cluster_perm_log_ratio_p"]
        if flo is not None:
            hi_draw = 1.66 if (fhi is None or fhi > 1.66) else fhi
            ax.plot(
                [flo, hi_draw],
                [y, y],
                color=col,
                linewidth=2.2,
                solid_capstyle="round",
                zorder=2,
            )
            if fhi is None or fhi > 1.66:
                ax.annotate(
                    "",
                    xy=(1.70, y),
                    xytext=(1.63, y),
                    arrowprops={"arrowstyle": "->", "color": col, "lw": 1.6},
                )
                ax.text(
                    1.66,
                    float(y) + 0.28,
                    "∞" if fhi is None else f"{fhi:.2f}×",
                    fontsize=6.9,
                    color=col,
                    ha="center",
                    va="bottom",
                    fontweight="bold",
                )
        ax.scatter([rv], [y], color=col, s=48, edgecolor="#0f172a", linewidth=0.65, zorder=3)
        sig_w = rv < 1.0 and pw < 0.05
        sig_p = rv < 1.0 and pp_val < 0.05
        _add_colored_spans(
            ax,
            1.75,
            float(y),
            [
                (
                    f"{rv:.3f}×",
                    c_pos if sig_p else ("#0f172a" if sig_w else c_neu),
                    "bold" if (sig_p or sig_w) else "normal",
                ),
                (
                    f"W:{sig_stars(pw)}",
                    c_pos if sig_w else c_neu,
                    "bold" if sig_w else "normal",
                ),
                (
                    f"P:{sig_stars(pp_val)}",
                    c_pos if sig_p else c_neu,
                    "bold" if sig_p else "normal",
                ),
            ],
            fontsize=7.7,
            sep=4.0,
        )
    ax.set_yticks(ry)
    ax.set_yticklabels([r[0] for r in r_rows], fontsize=8.0)
    ax.set_xlim(0.48, 2.48)
    ax.set_xticks([0.5, 0.75, 1.0, 1.25, 1.5, 1.75])
    ax.set_xlabel("Pooled Cost Ratio R = sum(lop) / sum(peer)  (95% Fieller CI)")
    ax.grid(axis="x", alpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title("B. Pooled Cost Ratio R  (W = cWilc, P = cPerm stars)", pad=8)

    # Bottom-left: Wall-clock hours
    ax = axes[1, 0]
    wh = [
        summary["families"]["sonnet55"]["pooled_all82_itt"]["wall_time"]["lop_total_h"],
        summary["families"]["sonnet55"]["pooled_all82_itt"]["wall_time"]["peer_total_h"],
        summary["families"]["sol62"]["pooled_all82_itt"]["wall_time"]["lop_total_h"],
        summary["families"]["sol62"]["pooled_all82_itt"]["wall_time"]["peer_total_h"],
    ]
    ax.bar(
        xp,
        wh,
        width=0.60,
        color=[c_lop, c_comp, c_lop, c_comp],
        edgecolor="#1e293b",
        linewidth=0.65,
    )
    for i, v in enumerate(wh):
        ax.text(
            xp[i],
            v + 1.0,
            f"{v:.1f} h\n({v * 3600 / 164:.0f}s/ep)",
            ha="center",
            va="bottom",
            fontsize=8.1,
            fontweight="bold",
        )
    ax.set_xticks(xp)
    ax.set_xticklabels(arm_labels, fontsize=8.5)
    ax.set_ylabel("Total Active Episode Wall Time (hours)")
    ax.set_ylim(0, 48)
    ax.grid(axis="y", alpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title("C. Total Episode Wall-Clock Time (164 episodes/arm)", pad=8)

    # Bottom-right: Accepted API requests (annotated with proxy HTTP 400s & prefix wipes)
    ax = axes[1, 1]
    reqs = [d["ok_requests"] for d in arm_dicts]
    xp_d = np.array([0.0, 1.08, 2.38, 3.46])
    ax.bar(
        xp_d,
        reqs,
        width=0.66,
        color=[c_lop, c_comp, c_lop, c_comp],
        edgecolor="#1e293b",
        linewidth=0.65,
    )
    for i, d in enumerate(arm_dicts):
        err_cnt = d["http_400_requests"]
        err_str = f"{err_cnt} err‡" if err_cnt else "0 err"
        ax.text(
            xp_d[i],
            d["ok_requests"] + 210,
            f"{d['ok_requests']:,}\n({d['ok_requests'] / 164:.1f}/ep)\n"
            f"{err_str} · {d['true_prefix_wipes']} wipes",
            ha="center",
            va="bottom",
            fontsize=7.4,
            fontweight="bold",
        )
    ax.set_xticks(xp_d)
    ax.set_xticklabels(arm_labels, fontsize=8.5)
    ax.set_ylabel("Accepted HTTP 200 API Requests (ok=True)")
    ax.set_ylim(0, 11_600)
    ax.grid(axis="y", alpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title("D. Accepted API Requests, HTTP 400s & Prefix Wipes", pad=8)

    fig.suptitle(
        "Billing Decomposition, Pooled Cost Ratio Bounds, Wall Time & Request Volume (K=2)",
        fontsize=12.6,
        fontweight="bold",
        y=0.955,
    )
    fig.text(
        0.5,
        0.016,
        "Agent wire spend ($563.71) excludes AWS EC2 compute (~$68.8 est. upper bound at "
        "$0.384/h m5.2xlarge) and direct claude-sonnet-4.6 judge/sim calls.\n"
        "Unadjusted two-sided stars: * p < 0.05, ** p < 0.01, *** p < 0.001, ns ≥ 0.05 "
        "(green = significant token only). †Secondary pooling. "
        "‡Local wire_meter 64 MiB HTTP 400.",
        ha="center",
        fontsize=7.9,
        color="#475569",
        linespacing=1.35,
    )
    saved["fig4"] = _save_fig(
        fig, "fig4_cost_composition_and_latency", fig_dir=fig_dir, also_png=also_png
    )

    # =========================================================================
    # FIG 5: Pilot (v0.118.0) -> Confirmation (v0.118.13) & Block Repeatability
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 6.6))
    fig.subplots_adjust(wspace=0.23, top=0.82, bottom=0.185)

    # Left: Cost ratio progression from Dec 5 pilot to Dec 6 K=2 confirmation
    ax = axes[0]
    son_exp = summary["families"]["sonnet55"]["pooled_exposed20_itt"]["cost"]
    son_all = summary["families"]["sonnet55"]["pooled_all82_itt"]["cost"]
    son_unx = summary["families"]["sonnet55"]["pooled_unexposed62_itt"]["cost"]
    sol_exp = summary["families"]["sol62"]["pooled_exposed20_itt"]["cost"]
    sol_all = summary["families"]["sol62"]["pooled_all82_itt"]["cost"]
    sol_unx = summary["families"]["sol62"]["pooled_unexposed62_itt"]["cost"]

    # Tuple: (xtick_label, ratio, ci_lo, ci_hi, color, wilc_p, perm_p_or_none, is_pilot_higher)
    p_items: list[tuple[str, float, float | None, float | None, str, float, float | None, bool]] = [
        (
            "Pilot M20\n(n=20)",
            PILOT_M20_REF["sonnet55"]["ratio"],
            PILOT_M20_REF["sonnet55"]["ci_lo"],
            PILOT_M20_REF["sonnet55"]["ci_hi"],
            "#94a3b8",
            PILOT_M20_REF["sonnet55"]["wilcoxon_p"],
            None,
            True,
        ),
        (
            "Exp-20\n(40p)",
            son_exp["ratio_of_sums"],
            son_exp["fieller_ci95"][0],
            son_exp["fieller_ci95"][1],
            c_exp,
            son_exp["cluster_wilcoxon_p"],
            son_exp["cluster_perm_log_ratio_p"],
            False,
        ),
        (
            "All-82\n(164p)",
            son_all["ratio_of_sums"],
            son_all["fieller_ci95"][0],
            son_all["fieller_ci95"][1],
            c_lop,
            son_all["cluster_wilcoxon_p"],
            son_all["cluster_perm_log_ratio_p"],
            False,
        ),
        (
            "Unexp-62\n(124p)",
            son_unx["ratio_of_sums"],
            son_unx["fieller_ci95"][0],
            son_unx["fieller_ci95"][1],
            c_unx,
            son_unx["cluster_wilcoxon_p"],
            son_unx["cluster_perm_log_ratio_p"],
            False,
        ),
        (
            "Pilot M20\n(n=20)",
            PILOT_M20_REF["sol62"]["ratio"],
            PILOT_M20_REF["sol62"]["ci_lo"],
            PILOT_M20_REF["sol62"]["ci_hi"],
            "#94a3b8",
            PILOT_M20_REF["sol62"]["wilcoxon_p"],
            None,
            True,
        ),
        (
            "Exp-20\n(40p)",
            sol_exp["ratio_of_sums"],
            sol_exp["fieller_ci95"][0],
            sol_exp["fieller_ci95"][1],
            c_exp,
            sol_exp["cluster_wilcoxon_p"],
            sol_exp["cluster_perm_log_ratio_p"],
            False,
        ),
        (
            "All-82\n(164p)",
            sol_all["ratio_of_sums"],
            sol_all["fieller_ci95"][0],
            sol_all["fieller_ci95"][1],
            c_comp,
            sol_all["cluster_wilcoxon_p"],
            sol_all["cluster_perm_log_ratio_p"],
            False,
        ),
        (
            "Unexp-62\n(124p)",
            sol_unx["ratio_of_sums"],
            sol_unx["fieller_ci95"][0],
            sol_unx["fieller_ci95"][1],
            "#c2410c",
            sol_unx["cluster_wilcoxon_p"],
            sol_unx["cluster_perm_log_ratio_p"],
            False,
        ),
    ]
    px = np.arange(len(p_items))
    ax.axhspan(0.0, 1.0, color="#dcfce7", alpha=0.35, zorder=0)
    ax.axhline(1.0, color=c_neu, linestyle="--", linewidth=1.1, label="Equal cost (1.0×)")
    ax.axvline(3.5, color="#cbd5e1", linewidth=1.1, linestyle=":")
    for i, (_lbl, rv, lo, hi, col, pw, pp_val, is_pilot_hi) in enumerate(p_items):
        ax.bar(i, rv, width=0.62, color=col, edgecolor="#1e293b", linewidth=0.6, zorder=2)
        hi_top = rv
        if lo is not None and hi is not None:
            ax.errorbar(
                i,
                rv,
                yerr=[[rv - lo], [hi - rv]],
                fmt="none",
                ecolor="#0f172a",
                capsize=3.5,
                lw=1.15,
                zorder=3,
            )
            hi_top = hi
        ty = hi_top + 0.11
        if 0.84 <= ty <= 1.06:
            ty = 1.08
        if is_pilot_hi:
            lines = [
                [(f"{rv:.2f}×", "#991b1b", "bold")],
                [(f"W:{sig_stars(pw)} ↑", "#991b1b", "bold")],
            ]
        else:
            sig_w = rv < 1.0 and pw < 0.05
            sig_p = rv < 1.0 and pp_val is not None and pp_val < 0.05
            lines = [
                [
                    (
                        f"{rv:.2f}×",
                        c_pos if sig_p else ("#0f172a" if sig_w else c_neu),
                        "bold" if (sig_p or sig_w) else "normal",
                    )
                ],
                [
                    (
                        f"W:{sig_stars(pw)}",
                        c_pos if sig_w else c_neu,
                        "bold" if sig_w else "normal",
                    ),
                ],
                [
                    (
                        f"P:{sig_stars(pp_val)}",
                        c_pos if sig_p else c_neu,
                        "bold" if sig_p else "normal",
                    ),
                ],
            ]
        _add_colored_lines(
            ax,
            float(i),
            ty,
            lines,
            fontsize=7.3,
            v_sep=1.2,
            box_alignment=(0.5, 0.0),
        )
    ax.set_xticks(px)
    ax.set_xticklabels([x[0] for x in p_items], fontsize=7.6)
    trans_x = ax.get_xaxis_transform()
    ax.text(
        1.5,
        -0.145,
        "Claude Sonnet 5.5",
        transform=trans_x,
        ha="center",
        va="top",
        fontsize=8.6,
        fontweight="bold",
        color="#1e293b",
    )
    ax.text(
        5.5,
        -0.145,
        "GPT-6.2 Sol",
        transform=trans_x,
        ha="center",
        va="top",
        fontsize=8.6,
        fontweight="bold",
        color="#1e293b",
    )
    ax.set_ylabel("Pooled Spend Ratio R = sum(lop) / sum(peer)")
    ax.set_ylim(0, 4.65)
    ax.grid(axis="y", alpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title("A. Cost Ratio: Dec 5 Pilot vs. Dec 6 K=2 Confirmation", pad=10)
    ax.text(
        0.02,
        0.96,
        "Separate workload (non-OSWorld):\n"
        "automation_pipeline = 0.4864×\n"
        "(36 pairs, archived v0.117.5;\n"
        "offline --reverify check only)",
        transform=ax.transAxes,
        va="top",
        fontsize=7.2,
        color="#475569",
        bbox={"boxstyle": "round,pad=0.30", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
    )

    # Right: Per-block strict binary reproducibility (4/4 independent full-82 blocks ahead)
    ax = axes[1]
    blk_items = [
        ("Sonnet 5.5\nBlock 1 (n=82)", summary["families"]["sonnet55"]["block1_all82_itt"]),
        ("Sonnet 5.5\nBlock 2 (n=82)", summary["families"]["sonnet55"]["block2_all82_itt"]),
        ("GPT-6.2 Sol\nBlock 1 (n=82)", summary["families"]["sol62"]["block1_all82_itt"]),
        ("GPT-6.2 Sol\nBlock 2 (n=82)", summary["families"]["sol62"]["block2_all82_itt"]),
    ]
    bx = np.arange(4)
    bw = 0.35
    ax.axvline(1.5, color="#cbd5e1", linewidth=1.1, linestyle=":")
    for i, (_lbl, st) in enumerate(blk_items):
        lr = 100 * st["binary"]["lop_rate"]
        pr = 100 * st["binary"]["peer_rate"]
        lci = st["binary"]["lop_ci95"]
        pci = st["binary"]["peer_ci95"]
        ax.bar(
            i - bw / 2,
            lr,
            bw,
            color=c_lop,
            edgecolor="#1e293b",
            lw=0.6,
            label="local-operator 0.118.13" if i == 0 else None,
        )
        ax.bar(
            i + bw / 2,
            pr,
            bw,
            color=c_comp,
            edgecolor="#1e293b",
            lw=0.6,
            label="Peer CLI (CC / Codex)" if i == 0 else None,
        )
        ax.errorbar(
            i - bw / 2,
            lr,
            yerr=[[lr - 100 * lci[0]], [100 * lci[1] - lr]],
            fmt="none",
            ecolor="#0f172a",
            capsize=3.5,
            lw=1.1,
        )
        ax.errorbar(
            i + bw / 2,
            pr,
            yerr=[[pr - 100 * pci[0]], [100 * pci[1] - pr]],
            fmt="none",
            ecolor="#0f172a",
            capsize=3.5,
            lw=1.1,
        )
        ax.text(
            i - bw / 2,
            100 * lci[1] + 1.1,
            f"{st['binary']['lop_passes']}",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
        )
        ax.text(
            i + bw / 2,
            100 * pci[1] + 1.1,
            f"{st['binary']['peer_passes']}",
            ha="center",
            va="bottom",
            fontsize=8.0,
            color=c_neu,
        )
        top_b = max(100 * lci[1], 100 * pci[1]) + 5.8
        mp = st["binary"]["exact_mcnemar_p"]
        rv = st["cost"]["ratio_of_sums"]
        cp = st["cost"]["cluster_perm_log_ratio_p"]
        sig_m = mp is not None and mp < 0.05
        sig_r = rv < 1.0 and cp < 0.05
        ax.plot(
            [i - bw / 2, i - bw / 2, i + bw / 2, i + bw / 2],
            [top_b, top_b + 1.5, top_b + 1.5, top_b],
            color=c_pos if sig_m else c_neu,
            linewidth=1.05,
        )
        _add_colored_lines(
            ax,
            float(i),
            top_b + 2.1,
            [
                [
                    (
                        f"{st['binary']['delta_pp']:+.1f} pp ({sig_stars(mp)})",
                        c_pos if sig_m else c_neu,
                        "bold" if sig_m else "normal",
                    )
                ],
                [
                    (
                        f"R={rv:.2f}× ({sig_stars(cp)})",
                        c_pos if sig_r else c_neu,
                        "bold" if sig_r else "normal",
                    )
                ],
            ],
            fontsize=7.6,
            v_sep=1.2,
            box_alignment=(0.5, 0.0),
        )
    ax.set_xticks(bx)
    ax.set_xticklabels([x[0] for x in blk_items], fontsize=8.4)
    ax.set_ylabel("Strict Binary Completion (%  |  Wilson 95% CI)")
    ax.set_ylim(0, 79)
    ax.grid(axis="y", alpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title("B. Reproducibility: 4/4 Full-82 Blocks Ahead on Binary", pad=10)
    ax.legend(loc="upper center", ncol=2, fontsize=8.2)

    fig.suptitle(
        "Before/After Harness Progression & Independent Block Reproducibility",
        fontsize=12.6,
        fontweight="bold",
        y=0.955,
    )
    fig.text(
        0.5,
        0.900,
        "Pilot (2026-12-05, n=20, max_usd=$6, verifier=2, gpt-4o/4.1 judge) vs. "
        "Confirmation (2026-12-06, K=2 × 82, max_usd=$8, verifier=0, sonnet-4.6 judge)",
        ha="center",
        fontsize=8.3,
        color="#475569",
    )
    fig.text(
        0.5,
        0.015,
        "Panel A (sequential progression, not single-variable ablation): W = cWilc, "
        "P = cPerm(log R), ↑ = higher lop spend; pilot CIs = paired bootstrap, confirm = Fieller.\n"
        "Panel B: exact McNemar stars (top) and block cPerm cost stars (bottom); "
        "bar counts = passes/82. Unadjusted two-sided: * <.05, ** <.01, *** <.001, ns ≥.05.",
        ha="center",
        fontsize=7.9,
        color="#475569",
        linespacing=1.35,
    )
    saved["fig5"] = _save_fig(
        fig, "fig5_pilot_to_confirm_and_blocks", fig_dir=fig_dir, also_png=also_png
    )

    return saved


def main() -> int:
    parser = argparse.ArgumentParser(description="Replay OSWorld 2.1 matched-offline82 K=2 archive")
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify episodes.jsonl and skip rewriting summary/figures",
    )
    parser.add_argument(
        "--also-png",
        action="store_true",
        help="Also write 200-DPI PNG copies beside SVGs (for visual inspection)",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=SUMMARY_PATH,
        help="Output path for summary.json (default: sibling summary.json)",
    )
    parser.add_argument(
        "--fig-dir",
        type=Path,
        default=FIGURES_DIR,
        help="Output directory for generated SVG figures (default: sibling figures/)",
    )
    args = parser.parse_args()

    identity, episodes = load_and_verify()
    pairs = build_pairs(episodes)
    summary = compute_summary(identity, episodes, pairs)
    n_priced = summary["global_audit"]["total_priced_requests"]

    if args.verify_only:
        existing = json.loads(args.out_json.read_text(encoding="utf-8"))
        rendered = json.loads(json.dumps(summary, sort_keys=True, allow_nan=False))
        assert existing == rendered, "summary.json diverges from replayed episodes.jsonl"
        print(
            f"VERIFY_OK: episodes.jsonl ({len(episodes)} rows, "
            f"{n_priced:,} priced reqs) and summary.json match exactly."
        )
        return 0

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    saved = render_figures(summary, pairs, fig_dir=args.fig_dir, also_png=args.also_png)

    print(
        f"REPLAY_OK episodes={len(episodes)} pairs={len(pairs)} "
        f"priced_reqs={n_priced:,} "
        f"total_usd=${summary['global_audit']['total_provider_reported_usd']:.4f}"
    )
    for fam in ("sonnet55", "sol62"):
        for tag, key in (
            ("all82-ITT", "pooled_all82_itt"),
            ("unexp-62 ", "pooled_unexposed62_itt"),
        ):
            st = summary["families"][fam][key]
            flo, fhi = st["cost"]["fieller_ci95"]
            print(
                f"  {fam:8s} {tag}: bin {st['binary']['lop_passes']}/{st['n_pairs']} vs "
                f"{st['binary']['peer_passes']}/{st['n_pairs']} "
                f"({st['binary']['delta_pp']:+.2f}pp, "
                f"cPerm p={st['binary']['cluster_perm_p']:.4g}) | "
                f"part {100 * st['partial']['lop_mean']:.2f}% vs "
                f"{100 * st['partial']['peer_mean']:.2f}% "
                f"({st['partial']['delta_pp']:+.2f}pp, "
                f"cWilc p={st['partial']['cluster_wilcoxon_p']:.4g}) | "
                f"cost ${st['cost']['lop_total_usd']:.2f} vs "
                f"${st['cost']['peer_total_usd']:.2f} "
                f"R={st['cost']['ratio_of_sums']:.4f}x "
                f"Fieller=[{_fmt_opt(flo, '.4f')},{_fmt_opt(fhi, '.4f')}] "
                f"cWilc p={st['cost']['cluster_wilcoxon_p']:.4g} "
                f"cPerm p={st['cost']['cluster_perm_log_ratio_p']:.4g}"
            )
    print(f"  figures saved: {saved}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
