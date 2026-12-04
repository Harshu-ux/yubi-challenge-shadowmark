"""Statistical machinery: conformal guarantees, exact Gaussian posteriors, curve fitting."""
import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from shadowmark.core.curve import NSSCurve, fit_nss
from shadowmark.engine.conformal import ACI, MondrianConformal, conformal_quantile
from shadowmark.engine.hierarchy import HierParams, posterior
from shadowmark.engine.kalman import local_level
from shadowmark.engine.structural import N_GRADES, design, fit_structural


# ---------------------------------------------------------------- conformal
def test_conformal_quantile_finite_sample_rank():
    s = np.arange(1, 10, dtype=float)  # n = 9
    assert conformal_quantile(s, 0.1) == 9.0  # ceil(10*0.9) = 9
    assert conformal_quantile(s, 0.05) == math.inf  # ceil(10*0.95) = 10 > n
    assert conformal_quantile(s, 0.5) == 5.0
    assert conformal_quantile(np.array([]), 0.1) == math.inf


def test_split_conformal_marginal_coverage_on_exchangeable_data():
    """Average coverage over many draws must sit in [1-a, 1-a + 1/(n+1)] (+ MC noise)."""
    rng = np.random.default_rng(0)
    n, alpha, reps = 50, 0.1, 4000
    hits = 0
    for _ in range(reps):
        cal = np.abs(rng.standard_t(3, n))
        test = abs(rng.standard_t(3))
        hits += test <= conformal_quantile(cal, alpha)
    cov = hits / reps
    se = math.sqrt(0.09 / reps)
    assert 1 - alpha - 3 * se <= cov <= 1 - alpha + 1 / (n + 1) + 3 * se


def test_mondrian_small_bucket_falls_back_to_pooled():
    scores = np.r_[np.ones(100), np.full(5, 10.0)]
    buckets = np.r_[np.zeros(100, int), np.ones(5, int)]
    mc = MondrianConformal(scores, buckets, min_n=30)
    assert mc.uses_pooled(1) and not mc.uses_pooled(0)
    assert mc.q(1, 0.1) == conformal_quantile(scores, 0.1)


def test_aci_long_run_coverage_under_drift():
    """Scores drift upward forever (exchangeability broken); ACI still hits ~90%."""
    rng = np.random.default_rng(1)
    cal = np.abs(rng.normal(size=500))
    aci = ACI(alpha=0.1, gamma=0.01)
    for t in range(6000):
        score = abs(rng.normal()) * (1 + t / 1500)
        aci.step(score <= conformal_quantile(cal, aci.level()) if aci.level() < 1 else False)
    assert abs(aci.coverage - 0.9) < 0.03


# ---------------------------------------------------------------- hierarchy
@settings(max_examples=60, deadline=None)
@given(st.integers(2, 6), st.integers(0, 2**31 - 1))
def test_posterior_matches_brute_force_gaussian_conditioning(nb, seed):
    rng = np.random.default_rng(seed)
    hp = HierParams(tau_u2=rng.uniform(1, 9) * 1e-6, tau_v2=rng.uniform(0.2, 2) * 1e-6)
    P = rng.choice([0.0, 1e5, 1e6, 1e7], size=nb)
    rbar = rng.normal(0, 0.002, nb)
    post = posterior(np.zeros(nb, int), rbar, P, hp)
    # joint prior of theta: tau_u 11' + tau_v I ; observe rbar_b = theta_b + e_b, var 1/P_b
    Sig = hp.tau_u2 * np.ones((nb, nb)) + hp.tau_v2 * np.eye(nb)
    obs = P > 0
    if obs.any():
        R = np.diag(1 / P[obs])
        Sxy = Sig[:, obs]
        K = Sxy @ np.linalg.inv(Sig[np.ix_(obs, obs)] + R)
        mean = K @ rbar[obs]
        var = np.diag(Sig - K @ Sxy.T)
    else:
        mean, var = np.zeros(nb), np.diag(Sig)
    np.testing.assert_allclose(post.mean, mean, rtol=1e-7, atol=1e-12)
    np.testing.assert_allclose(post.var, var, rtol=1e-7, atol=1e-16)


def test_posterior_limits():
    hp = HierParams(4e-6, 1e-6)
    p = posterior(np.array([0]), np.array([0.003]), np.array([0.0]), hp)
    assert p.mean[0] == 0.0 and p.var[0] == pytest.approx(5e-6)  # no data -> prior
    p = posterior(np.array([0]), np.array([0.003]), np.array([1e14]), hp)
    assert p.mean[0] == pytest.approx(0.003, rel=1e-6)  # overwhelming data -> data


# ---------------------------------------------------------------- structural monotonicity
@settings(max_examples=40, deadline=None)
@given(st.integers(0, 2**31 - 1))
def test_structural_curve_monotone_in_rating_even_on_inverted_data(seed):
    rng = np.random.default_rng(seed)
    n = 120
    g = rng.integers(0, N_GRADES, n)
    s = rng.integers(0, 8, n)
    sen = rng.integers(0, 3, n)
    t = rng.uniform(0.3, 15, n)
    y = rng.normal(0.01, 0.01, n) - 0.002 * g  # adversarial: worse rating, *tighter* spread
    sc = fit_structural(design(g, s, sen, t), y, np.ones(n))
    for sec in range(8):
        for ten in (0.5, 3.0, 12.0):
            v = sc.predict(np.arange(N_GRADES), np.full(N_GRADES, sec), np.ones(N_GRADES, int), np.full(N_GRADES, ten))
            assert np.all(np.diff(v) >= -1e-12)


# ---------------------------------------------------------------- curve + filter
def test_nss_fit_recovers_curve():
    true = NSSCurve(0.07, -0.006, 0.005, 0.003, 1.6, 9.0)
    t = np.array([0.25, 0.5, 1, 2, 3, 5, 7, 10, 14, 20, 30])
    c, rmse = fit_nss(t, true(t))
    assert rmse < 0.05
    grid = np.linspace(0.25, 30, 60)
    assert np.max(np.abs(c(grid) - true(grid))) * 1e4 < 0.5
    c2, _ = fit_nss(t, true(t))
    assert c2 == c  # deterministic


def test_local_level_tracks_random_walk_and_handles_gaps():
    rng = np.random.default_rng(3)
    x = np.cumsum(rng.normal(0, 1e-4, 300))
    y = x + rng.normal(0, 3e-4, 300)
    y[100:140] = np.nan
    xs, ps, _ = local_level(y, np.full(300, 9e-8), 1e-8)
    assert np.sqrt(np.mean((xs - x) ** 2)) < 2e-4
    assert ps[120] > ps[50]  # uncertainty grows inside the gap
