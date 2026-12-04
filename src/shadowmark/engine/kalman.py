"""Local-level (random-walk) Kalman filter + RTS smoother with MLE-tuned process noise.

Used to extract slow-moving credit factors (rating-group and sector levels) from the
sparse, noisy cross-section of daily trade residuals, so that a print from 60 days ago
can be rolled forward to today instead of being treated as current.
"""
from __future__ import annotations

import numpy as np

Q_GRID = np.array([0.1, 0.25, 0.5, 1.0, 2.0, 4.0]) ** 2 * 1e-8  # (bps)^2 -> decimal^2


def local_level(y: np.ndarray, r: np.ndarray, q: float, p0: float = 1e-4):
    """y[t] observation (NaN = missing), r[t] observation variance, q process variance.

    Returns smoothed mean, smoothed variance and the innovation log-likelihood.
    """
    n = y.size
    xf = np.zeros(n)
    pf = np.zeros(n)
    xp = np.zeros(n)
    pp = np.zeros(n)
    x, p, ll = 0.0, p0, 0.0
    for t in range(n):
        if t > 0:
            p = p + q
        xp[t], pp[t] = x, p
        if np.isfinite(y[t]):
            s = p + r[t]
            k = p / s
            e = y[t] - x
            ll += -0.5 * (np.log(2 * np.pi * s) + e * e / s)
            x = x + k * e
            p = (1 - k) * p
        xf[t], pf[t] = x, p
    xs = xf.copy()
    ps = pf.copy()
    for t in range(n - 2, -1, -1):
        c = pf[t] / pp[t + 1]
        xs[t] = xf[t] + c * (xs[t + 1] - xp[t + 1])
        ps[t] = pf[t] + c * c * (ps[t + 1] - pp[t + 1])
    return xs, ps, ll


KAPPA_GRID = np.array([1.0, 2.0, 4.0, 8.0, 16.0])


def fit_local_level(y: np.ndarray, r: np.ndarray):
    """Pick process noise q and an observation-noise inflation kappa on a fixed grid by
    maximum innovation likelihood (deterministic). kappa absorbs cross-sectional noise the
    per-day variances under-state; without it the filter chases single prints."""
    best = None
    for kappa in KAPPA_GRID:
        for q in Q_GRID:
            xs, ps, ll = local_level(y, kappa * r, q)
            if best is None or ll > best[2]:
                best = (xs, ps, ll, q)
    xs, ps, _, q = best
    return xs, ps, float(q)


def daily_weighted_means(days: np.ndarray, values: np.ndarray, weights: np.ndarray, n_days: int):
    """Collapse observations into per-day precision-weighted means and variances."""
    sw = np.bincount(days, weights=weights, minlength=n_days)
    swy = np.bincount(days, weights=weights * values, minlength=n_days)
    y = np.full(n_days, np.nan)
    r = np.full(n_days, np.inf)
    ok = sw > 0
    y[ok] = swy[ok] / sw[ok]
    r[ok] = 1.0 / sw[ok]
    return y, r
