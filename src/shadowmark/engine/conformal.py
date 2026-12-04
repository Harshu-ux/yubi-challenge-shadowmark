"""Split-conformal calibration (Mondrian) and Adaptive Conformal Inference.

Guarantee (split conformal): if calibration scores and a future score are exchangeable,
P(score_new <= q) >= 1 - alpha, with q the ceil((n+1)(1-alpha))-th smallest score.
Mondrian = the guarantee holds *within each bucket* (rating group x liquidity), not just
on average, provided the bucket has enough calibration points; small buckets fall back
to the pooled quantile (documented, and visible in the Proof dashboard).

Under drift exchangeability breaks, so the live engine wraps the quantile in ACI
(Gibbs & Candes, 2021): alpha_{t+1} = alpha_t + gamma * (alpha - err_t), which gives
long-run coverage -> 1 - alpha for *any* sequence of scores.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

N_BUCKETS = 6
BUCKET_NAMES = [f"{g} · {l}" for g in ("AAA/AA+", "AA/AA-", "A+ & below") for l in ("stale", "recently traded")]


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample-valid (1-alpha) quantile. Returns +inf when n is too small."""
    s = np.sort(np.asarray(scores, dtype=float))
    n = s.size
    if n == 0:
        return math.inf
    if alpha <= 0:
        return math.inf
    if alpha >= 1:
        return 0.0
    k = math.ceil((n + 1) * (1 - alpha))
    return math.inf if k > n else float(s[k - 1])


@dataclass
class MondrianConformal:
    scores: np.ndarray
    buckets: np.ndarray
    min_n: int = 30
    _sorted: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        self.scores = np.asarray(self.scores, dtype=float)
        self.buckets = np.asarray(self.buckets, dtype=int)
        for b in range(N_BUCKETS):
            self._sorted[b] = np.sort(self.scores[self.buckets == b])
        self._sorted[-1] = np.sort(self.scores)

    def uses_pooled(self, bucket: int) -> bool:
        return self._sorted[bucket].size < self.min_n

    def q(self, bucket: int, alpha: float) -> float:
        key = -1 if self.uses_pooled(bucket) else bucket
        return conformal_quantile(self._sorted[key], alpha)

    def q_vec(self, buckets: np.ndarray, alpha: float) -> np.ndarray:
        cache = {b: self.q(b, alpha) for b in range(N_BUCKETS)}
        return np.array([cache[int(b)] for b in buckets])

    def summary(self, alpha: float) -> list[dict]:
        return [
            dict(bucket=BUCKET_NAMES[b], n=int(self._sorted[b].size), pooled=self.uses_pooled(b),
                 q=self.q(b, alpha))
            for b in range(N_BUCKETS)
        ]


def calibration_scores(sm, fit, end_day: int):
    """Normalised out-of-sample residuals of every print in (fit.cutoff, end_day]."""
    tb = sm.trades
    m = (tb.day > fit.cutoff) & (tb.day <= end_day) & fit.alive[tb.bond]
    idx = np.nonzero(m)[0]
    b, d = tb.bond[idx], tb.day[idx]
    pred, var = sm.predict_trade(fit, b, d)
    scores = np.abs(tb.spread[idx] - pred) / np.sqrt(var)
    return idx, scores, fit.bucket(b)


@dataclass
class ACI:
    alpha: float = 0.10
    gamma: float = 0.01
    alpha_t: float = 0.10
    n: int = 0
    misses: int = 0

    def __post_init__(self):
        self.alpha_t = self.alpha

    def level(self) -> float:
        return float(np.clip(self.alpha_t, 1e-4, 0.9999))

    def step(self, covered: bool) -> None:
        err = 0.0 if covered else 1.0
        self.n += 1
        self.misses += int(err)
        self.alpha_t = self.alpha_t + self.gamma * (self.alpha - err)

    @property
    def coverage(self) -> float:
        return 1.0 - self.misses / self.n if self.n else float("nan")
