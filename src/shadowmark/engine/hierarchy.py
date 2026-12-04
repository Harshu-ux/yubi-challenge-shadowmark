"""Two-level Gaussian hierarchy (issuer -> bond) with empirical-Bayes hyperparameters.

Model for each bond b of issuer i, on residuals from the structural curve:
    theta_b = u_i + v_b,   u_i ~ N(0, tau_u^2),  v_b ~ N(0, tau_v^2)
    rbar_b | theta_b ~ N(theta_b, 1/P_b)      (P_b = sum of observation precisions)

Posterior of theta_b is computed exactly by conditioning on the issuer's *other* bonds
first (leave-bond-out issuer posterior), then on the bond's own data. Because every step
is linear-Gaussian, the posterior mean is an explicit weighted sum of observations, which
is what powers the evidence trail.

Hyperparameters maximise the marginal likelihood (type-II ML). Per issuer the covariance
is tau_u^2 * 11' + diag(d), so log-det and quadratic form have closed forms
(matrix determinant lemma + Sherman-Morrison): O(n) per issuer, no matrix inversion.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize


@dataclass
class HierParams:
    tau_u2: float
    tau_v2: float


def neg_marginal_loglik(log_taus, groups, rbar, vbar):
    tu2, tv2 = np.exp(2 * log_taus)
    nll = 0.0
    for idx in groups:
        d = tv2 + vbar[idx]
        r = rbar[idx]
        sd = (1.0 / d).sum()
        srd = (r / d).sum()
        denom = 1.0 + tu2 * sd
        logdet = np.log(d).sum() + np.log(denom)
        quad = (r * r / d).sum() - tu2 * srd * srd / denom
        nll += 0.5 * (logdet + quad + len(idx) * np.log(2 * np.pi))
    return nll


def fit_hyper(issuer_of: np.ndarray, rbar: np.ndarray, P: np.ndarray) -> HierParams:
    has = P > 0
    vbar = np.where(has, 1.0 / np.where(has, P, 1.0), np.inf)
    groups = []
    for i in np.unique(issuer_of[has]):
        groups.append(np.nonzero(has & (issuer_of == i))[0])
    if not groups:
        return HierParams(0.003**2, 0.001**2)
    x0 = np.log([0.002, 0.0008])
    res = minimize(
        neg_marginal_loglik, x0, args=(groups, rbar, vbar), method="L-BFGS-B",
        bounds=[(np.log(1e-5), np.log(0.05)), (np.log(1e-5), np.log(0.05))],
    )
    tu, tv = np.exp(res.x)
    return HierParams(float(tu**2), float(tv**2))


@dataclass
class Posterior:
    mean: np.ndarray  # theta_b posterior mean (residual over structural curve)
    var: np.ndarray
    k_own: np.ndarray  # weight on own data
    prior_mean: np.ndarray  # leave-bond-out issuer mean
    prior_var: np.ndarray
    sib_weight: np.ndarray  # weight on each sibling's rbar = (1-k_own) * (1/d_b')/A
    issuer_A: dict  # issuer -> (A_total, S_total) for incremental use


def posterior(issuer_of: np.ndarray, rbar: np.ndarray, P: np.ndarray, hp: HierParams) -> Posterior:
    n = len(rbar)
    has = P > 0
    d = np.where(has, hp.tau_v2 + 1.0 / np.where(has, P, 1.0), np.inf)
    inv_d = np.where(has, 1.0 / d, 0.0)
    r_over_d = np.where(has, rbar / np.where(has, d, 1.0), 0.0)
    A_tot = np.bincount(issuer_of, weights=inv_d) + 1.0 / hp.tau_u2
    S_tot = np.bincount(issuer_of, weights=r_over_d)
    A_mb = A_tot[issuer_of] - inv_d  # leave-bond-out
    S_mb = S_tot[issuer_of] - r_over_d
    u_mb = S_mb / A_mb
    V0 = 1.0 / A_mb + hp.tau_v2
    prec = 1.0 / V0 + np.where(has, P, 0.0)
    mean = (u_mb / V0 + np.where(has, P * rbar, 0.0)) / prec
    var = 1.0 / prec
    k_own = np.where(has, P, 0.0) / prec
    sib_scale = (1.0 / V0) / prec / A_mb  # multiply by inv_d of sibling
    return Posterior(mean, var, k_own, u_mb, V0, sib_scale,
                     {"A": A_tot, "S": S_tot, "inv_d": inv_d, "r_over_d": r_over_d})
