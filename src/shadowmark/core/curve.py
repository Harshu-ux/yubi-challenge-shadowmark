"""Nelson-Siegel-Svensson government yield curve.

Fitting is deterministic: a fixed grid over the two decay parameters (lambda1, lambda2)
solves the betas by linear least squares, then the best grid point seeds a bounded
non-linear refinement of all six parameters.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares


def _loadings(t: np.ndarray, l1: float, l2: float) -> np.ndarray:
    t = np.maximum(np.asarray(t, dtype=float), 1e-6)
    x1, x2 = t / l1, t / l2
    f1 = (1 - np.exp(-x1)) / x1
    f2 = f1 - np.exp(-x1)
    f3 = (1 - np.exp(-x2)) / x2 - np.exp(-x2)
    return np.column_stack([np.ones_like(t), f1, f2, f3])


@dataclass(frozen=True)
class NSSCurve:
    b0: float
    b1: float
    b2: float
    b3: float
    l1: float
    l2: float

    def __call__(self, t) -> np.ndarray:
        X = _loadings(np.atleast_1d(t), self.l1, self.l2)
        y = X @ np.array([self.b0, self.b1, self.b2, self.b3])
        return y if np.ndim(t) else float(y[0])

    def shifted(self, bps: float) -> "NSSCurve":
        return NSSCurve(self.b0 + bps / 1e4, self.b1, self.b2, self.b3, self.l1, self.l2)

    def as_dict(self) -> dict:
        return dict(b0=self.b0, b1=self.b1, b2=self.b2, b3=self.b3, l1=self.l1, l2=self.l2)


def fit_nss(tenors, yields) -> tuple[NSSCurve, float]:
    """Return (curve, rmse_in_bps)."""
    t = np.asarray(tenors, dtype=float)
    y = np.asarray(yields, dtype=float)
    if t.size < 4:
        raise ValueError("need at least 4 points to fit NSS")
    best = None
    for l1 in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0):
        for l2 in (3.0, 5.0, 8.0, 12.0):
            if l2 <= l1:
                continue
            X = _loadings(t, l1, l2)
            beta, *_ = np.linalg.lstsq(X, y, rcond=None)
            sse = float(((X @ beta - y) ** 2).sum())
            if best is None or sse < best[0]:
                best = (sse, beta, l1, l2)
    _, beta, l1, l2 = best

    def resid(p):
        return _loadings(t, p[4], p[5]) @ p[:4] - y

    p0 = np.r_[beta, l1, l2]
    lb = [-1, -1, -1, -1, 0.05, 0.5]
    ub = [1, 1, 1, 1, 10.0, 30.0]
    p0 = np.clip(p0, np.array(lb) + 1e-9, np.array(ub) - 1e-9)
    sol = least_squares(resid, p0, bounds=(lb, ub), method="trf", xtol=1e-12, ftol=1e-12)
    p = sol.x
    rmse = float(np.sqrt(np.mean(resid(p) ** 2)) * 1e4)
    return NSSCurve(*map(float, p)), rmse
