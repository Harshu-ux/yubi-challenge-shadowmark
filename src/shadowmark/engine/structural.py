"""Structural spread curve f(x): the 'peer curve' a bond falls back to when it has no data.

f(x) = a + sum_{k<=grade} delta_k + sector_s + seniority + beta*L + gamma*grade*L
with L = log(max(tenor, 0.75)/0.75) >= 0.

Monotonicity in rating is guaranteed by construction: delta_k >= 0 and gamma >= 0 are
enforced as bounds in a bounded least-squares solve, so for fixed sector, seniority and
tenor a worse rating can never produce a lower curve spread.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import lsq_linear

N_GRADES = 7
N_SECTORS = 8
N_SEN = 3
MIN_TENOR = 0.75


def tenor_feature(tenor: np.ndarray) -> np.ndarray:
    return np.log(np.maximum(np.asarray(tenor, dtype=float), MIN_TENOR) / MIN_TENOR)


def design(grade, sector, seniority, tenor) -> np.ndarray:
    grade = np.asarray(grade)
    sector = np.asarray(sector)
    seniority = np.asarray(seniority)
    n = grade.size
    L = tenor_feature(tenor)
    cols = [np.ones(n)]
    cols += [(grade >= k).astype(float) for k in range(1, N_GRADES)]  # 6 increments
    cols += [(sector == s).astype(float) for s in range(1, N_SECTORS)]  # sector 0 = base
    cols += [(seniority == 0).astype(float), (seniority == 2).astype(float)]  # base unsecured
    cols += [L, grade * L]
    return np.column_stack(cols)


N_PARAMS = 1 + (N_GRADES - 1) + (N_SECTORS - 1) + 2 + 2
_LB = np.full(N_PARAMS, -np.inf)
_LB[1:N_GRADES] = 0.0  # rating increments
_LB[-1] = 0.0  # grade x tenor interaction
_UB = np.full(N_PARAMS, np.inf)


@dataclass
class StructuralCurve:
    coef: np.ndarray
    cov: np.ndarray  # approximate (unconstrained) parameter covariance

    def predict(self, grade, sector, seniority, tenor) -> np.ndarray:
        return design(grade, sector, seniority, tenor) @ self.coef

    def variance(self, grade, sector, seniority, tenor) -> np.ndarray:
        X = design(grade, sector, seniority, tenor)
        return np.einsum("ij,jk,ik->i", X, self.cov, X)

    def rating_effects_bps(self) -> list[float]:
        return list(np.cumsum(np.r_[0.0, self.coef[1:N_GRADES]]) * 1e4)


def fit_structural(X: np.ndarray, y: np.ndarray, w: np.ndarray, ridge: float = 1e-4) -> StructuralCurve:
    """Weighted bounded least squares with a light ridge on everything except the intercept.

    Ridge keeps empty sectors / grades identifiable (they shrink to the base level),
    which is what you want for a cold-start issuer in an unseen bucket.
    """
    sw = np.sqrt(w)
    A = X * sw[:, None]
    b = y * sw
    R = np.sqrt(ridge * w.sum() / max(len(w), 1)) * np.eye(X.shape[1])
    R[0, 0] = 0.0
    A_aug = np.vstack([A, R])
    b_aug = np.r_[b, np.zeros(X.shape[1])]
    sol = lsq_linear(A_aug, b_aug, bounds=(_LB, _UB), method="bvls", tol=1e-12)
    coef = sol.x
    resid = y - X @ coef
    dof = max(len(y) - X.shape[1], 1)
    s2 = float((w * resid**2).sum() / dof)
    try:
        cov = np.linalg.inv(A_aug.T @ A_aug) * max(s2, 1e-12)
    except np.linalg.LinAlgError:
        cov = np.linalg.pinv(A_aug.T @ A_aug) * max(s2, 1e-12)
    return StructuralCurve(coef, cov)
