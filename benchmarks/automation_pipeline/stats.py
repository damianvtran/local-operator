"""Record-paired inference. An unbounded or unidentified ratio is JSON null, never zero."""

import math
import random
from statistics import mean, median

from .corpus import Row
from .pricing import COMPONENTS

QUALITY = ("eligible_accuracy", "grounded_factual_fill", "hallucination_rate")


def quantile(vals: list[float], p: float) -> float:
    return sorted(vals)[max(0, math.ceil(p * len(vals)) - 1)]


def t95(df: int) -> float:
    # With t=sqrt(df)*tan(theta), the t density is proportional to cos^(df-1).
    def integral(theta: float) -> float:
        n = df - 1
        value = theta if n % 2 == 0 else math.sin(theta)
        for k in range(2 + n % 2, n + 1, 2):
            value = (math.sin(theta) * math.cos(theta) ** (k - 1) + (k - 1) * value) / k
        return value

    lo, hi = 0.0, math.pi / 2
    target = 0.9 * integral(hi)
    for _ in range(60):
        mid = (lo + hi) / 2
        if integral(mid) < target:
            lo = mid
        else:
            hi = mid
    return math.sqrt(df) * math.tan((lo + hi) / 2)


def fieller(x: list[float], y: list[float]) -> float | None:
    n = len(x)
    if n < 2 or n != len(y):
        return None
    a, b = mean(x), mean(y)
    g = t95(n - 1) ** 2 / (n * (n - 1))
    A = b * b - g * sum((v - b) ** 2 for v in y)
    C = a * a - g * sum((v - a) ** 2 for v in x)
    B = a * b - g * sum((u - a) * (v - b) for u, v in zip(x, y))
    if A <= 0:
        return None
    return (B + math.sqrt(max(0.0, B * B - A * C))) / A


def paired(pairs: list[Row], n_boot: int = 10_000, seed: int = 20261202) -> Row:
    if not pairs:
        return {"pairs": 0}
    n = len(pairs)
    x = [p["lop"]["usd"] for p in pairs]
    y = [p["cc"]["usd"] for p in pairs]
    deltas = {k: [p["lop"]["score"][k] - p["cc"]["score"][k] for p in pairs] for k in QUALITY}
    rng = random.Random(seed)
    ratios = []
    samples: dict[str, list[float]] = {k: [] for k in QUALITY}
    for _ in range(n_boot):
        idx = rng.choices(range(n), k=n)
        denom = sum(y[i] for i in idx)
        ratios.append(sum(x[i] for i in idx) / denom if denom else math.inf)
        for k, values in deltas.items():
            samples[k].append(sum(values[i] for i in idx) / n)
    upper = quantile(ratios, 0.95)
    result: Row = dict(
        pairs=n,
        ratio=sum(x) / sum(y) if sum(y) else None,
        fieller_upper=fieller(x, y),
        bootstrap_upper=upper if n > 1 and math.isfinite(upper) else None,
        bootstrap_lower={k: quantile(v, 0.05) if n > 1 else None for k, v in samples.items()},
        hallucination_delta_upper=quantile(samples[QUALITY[-1]], 0.95) if n > 1 else None,
        quality_delta={k: mean(v) for k, v in deltas.items()},
        seed=seed,
        n_boot=n_boot,
    )
    for arm in ("lop", "cc"):
        rows = [p[arm] for p in pairs]
        times = [r["wall_s"] for r in rows]
        result[arm] = dict(
            usd=sum(r["usd"] for r in rows),
            warm_hits=sum(
                bool(r["turns"] and r["turns"][0]["cache_read_tokens"] > 0) for r in rows
            ),
            costs={k: sum(r["costs"][k] for r in rows) for k in COMPONENTS},
            turns=sum(len(r["turns"]) for r in rows),
            tool_calls=sum(len(r["audit"]) for r in rows),
            wall_s=dict(mean=mean(times), median=median(times), p90=quantile(times, 0.9)),
            quality={k: mean(r["score"][k] for r in rows) for k in QUALITY},
            counts={
                k: sum(r["score"][k] for r in rows)
                for k in (
                    "schema_valid",
                    "completed",
                    "ungrounded_drop_count",
                    "fabricated_precision_count",
                )
            },
        )
    result["both_warm"] = sum(
        all(p[a]["turns"] and p[a]["turns"][0]["cache_read_tokens"] > 0 for a in ("lop", "cc"))
        for p in pairs
    )
    for k, values in {"cost": [b - a for a, b in zip(x, y)], **deltas}.items():
        oriented = [-v for v in values] if k == "hallucination_rate" else values
        result.setdefault("wins_ties_losses", {})[k] = [
            sum(v > 0 for v in oriented),
            sum(v == 0 for v in oriented),
            sum(v < 0 for v in oriented),
        ]
    return result
