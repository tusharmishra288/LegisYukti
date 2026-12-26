"""Small statistics helpers (no numpy/scipy needed)."""
from __future__ import annotations

import math
import random


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def percentile(xs, p):
    xs = sorted(x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x)))
    if not xs:
        return None
    k = (len(xs) - 1) * p / 100
    lo, hi = math.floor(k), math.ceil(k)
    return xs[lo] if lo == hi else xs[lo] * (hi - k) + xs[hi] * (k - lo)


def bootstrap_ci(xs, iters=2000, alpha=0.05, seed=7):
    xs = [x for x in xs if x is not None]
    if not xs:
        return (None, None)
    rnd = random.Random(seed)
    means = sorted(sum(rnd.choice(xs) for _ in xs) / len(xs) for _ in range(iters))
    return means[int(iters * alpha / 2)], means[int(iters * (1 - alpha / 2)) - 1]


def paired_diff_ci(a: dict, b: dict, iters=2000, seed=7):
    """CI of mean(a - b) over keys both have. a, b: {case_id: score}."""
    keys = [k for k in a if k in b and a[k] is not None and b[k] is not None]
    return bootstrap_ci([a[k] - b[k] for k in keys], iters=iters, seed=seed) if keys else (None, None)


def cohen_kappa(y1: list[bool], y2: list[bool]) -> float | None:
    n = len(y1)
    if not n:
        return None
    po = sum(a == b for a, b in zip(y1, y2)) / n
    p1, p2 = sum(y1) / n, sum(y2) / n
    pe = p1 * p2 + (1 - p1) * (1 - p2)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def kappa_ci(y1: list[bool], y2: list[bool], iters=2000, alpha=0.05, seed=7):
    """Bootstrap CI for Cohen's kappa: resample labelled answers (pairs) with replacement.
    With ~40 labels the interval is wide (about +-0.2), so it is reported next to kappa."""
    n = len(y1)
    if n < 2:
        return None
    rng = random.Random(seed)
    ks = []
    for _ in range(iters):
        idx = [rng.randrange(n) for _ in range(n)]
        k = cohen_kappa([y1[i] for i in idx], [y2[i] for i in idx])
        if k is not None:
            ks.append(k)
    ks.sort()
    return [round(ks[int(alpha / 2 * len(ks))], 3), round(ks[int((1 - alpha / 2) * len(ks)) - 1], 3)]
