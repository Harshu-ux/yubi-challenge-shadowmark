"""System invariants and adversarial scenarios on the full engine."""
import copy

import numpy as np
import pytest

from shadowmark.engine.analytics import apply_shock, compute_marks, value_of_information
from shadowmark.engine.model import ShadowMark
from shadowmark.eval import baselines


def test_marks_finite_positive_sd(fit):
    a = fit.alive
    assert np.all(np.isfinite(fit.mark_spread[a]))
    assert np.all(fit.mark_sd[a] > 0)


def test_deterministic_refit(sm, md, fit):
    again = sm.fit(md.valuation_day)
    assert np.array_equal(again.mark_spread, fit.mark_spread)
    assert np.array_equal(again.mark_sd, fit.mark_sd)


def test_no_lookahead(md):
    """A fit at cutoff C must be bit-identical whatever happens after C."""
    C = md.valuation_day - 40
    base = ShadowMark(md).fit(C)
    md2 = copy.deepcopy(md)
    after = md2.trades["day"] > C
    md2.trades["clean"][after] = md2.trades["clean"][after] * 0.8  # wreck the future
    md2.gsec_quotes[C + 1:] += 0.02
    other = ShadowMark(md2).fit(C)
    assert np.array_equal(base.mark_spread, other.mark_spread)
    assert np.array_equal(base.mark_sd, other.mark_sd)


def test_fat_finger_print_is_rejected_and_mark_barely_moves(md, sm, fit):
    """Inject a 300 bp mis-typed print on the most liquid bond, dated today."""
    T = md.valuation_day
    b = int(np.argmax(fit.recent_trades))
    bond = md.bonds[b]
    from shadowmark.core.bond import kernel

    k = kernel(bond, md.dates[T])
    y = md.true_curves[T](bond.tenor(md.dates[T])) + md.true_spread[T, b] + 0.03
    md2 = copy.deepcopy(md)
    for key, val in (("day", T), ("bond", b), ("clean", k.clean(y)), ("size", 50.0), ("fat_finger", True)):
        md2.trades[key] = np.r_[md2.trades[key], np.array([val], dtype=md2.trades[key].dtype)]
    f2 = ShadowMark(md2).fit(T)
    assert abs(f2.mark_spread[b] - fit.mark_spread[b]) * 1e4 < 3.0
    assert f2.obs_robust[-1] == 0.0 or f2.obs_robust[np.argmax(f2.obs_idx)] == 0.0


def test_cold_start_bonds_are_less_certain(fit):
    never = fit.alive & (fit.P == 0)
    recent = fit.alive & (fit.recent_trades > 0)
    assert never.any()
    assert np.median(fit.mark_sd[never]) > 1.5 * np.median(fit.mark_sd[recent])


def test_brand_new_issuer_falls_back_to_curve_with_wide_band(fit, sm):
    """A bond of an issuer with zero prints anywhere gets curve + full issuer uncertainty."""
    st = sm.static
    counts = np.bincount(st.issuer_idx[fit.P > 0], minlength=st.issuer_idx.max() + 1)
    lonely = [b for b in np.nonzero(fit.alive)[0] if counts[st.issuer_idx[b]] == 0]
    if not lonely:
        pytest.skip("every issuer has prints in this seed")
    b = lonely[0]
    assert fit.post.mean[b] == pytest.approx(0.0, abs=1e-15)
    assert fit.mark_spread[b] == pytest.approx(fit.f_C[b])
    assert fit.mark_sd[b] ** 2 >= fit.hp.tau_u2 + fit.hp.tau_v2


def test_evidence_weights_are_a_probability_vector(sm, fit):
    for b in np.nonzero(fit.alive)[0][::7]:
        ev = sm.evidence(fit, b, top=100)
        w = np.array([e["weight"] for e in ev])
        assert np.all(w >= -1e-12)
        assert w.sum() == pytest.approx(1.0, abs=1e-9)


def test_downgrade_shock_widens_and_raises(sm, fit):
    i = int(sm.static.issuer_idx[np.nonzero(fit.alive & (fit.P > 0))[0][0]])
    members = np.nonzero((sm.static.issuer_idx == i) & fit.alive)[0]
    spread, sd, _ = apply_shock(sm, fit, "downgrade", i, 2)
    assert np.all(spread[members] > fit.mark_spread[members])
    assert np.all(sd[members] > fit.mark_sd[members])
    others = np.setdiff1d(np.nonzero(fit.alive)[0], members)
    assert np.array_equal(spread[others], fit.mark_spread[others])


def test_rates_shock_moves_price_not_spread(sm, fit):
    spread, sd, curve = apply_shock(sm, fit, "rates", None, 50)
    assert np.array_equal(spread, fit.mark_spread)
    m0 = compute_marks(sm, fit)
    m1 = compute_marks(sm, fit, spread, sd, curve)
    a = fit.alive
    assert np.all(m1.price[a] < m0.price[a])


def test_unknown_shock_rejected(sm, fit):
    with pytest.raises(ValueError):
        apply_shock(sm, fit, "meteor", None, 1)


def test_value_of_information_is_non_negative_and_sorted(sm, fit):
    marks = compute_marks(sm, fit)
    voi = value_of_information(sm, fit, marks, top=50)
    gains = [v["gain_inr"] for v in voi]
    assert all(g >= -1e-6 for g in gains)
    assert gains == sorted(gains, reverse=True)
    assert all(v["sd_after_bps"] <= v["sd_before_bps"] + 1e-9 for v in voi)


def test_beats_both_baselines_against_ground_truth(sm, md, fit):
    truth = md.true_spread[md.valuation_day]
    a = fit.alive
    mae = lambda p: np.mean(np.abs(p - truth)[a])
    ours = mae(fit.mark_spread)
    assert ours < mae(baselines.last_traded(sm, fit))
    assert ours < mae(baselines.matrix(sm, fit))


@pytest.mark.parametrize("seed", [11, 21])
def test_generalises_to_unseen_markets(seed):
    """Out-of-sample markets (different seeds): still beats last-traded, sane uncertainty."""
    from shadowmark.market.simulator import SimConfig, simulate

    md = simulate(SimConfig(seed=seed))
    sm = ShadowMark(md)
    f = sm.fit(md.valuation_day)
    truth = md.true_spread[md.valuation_day]
    a = f.alive
    err = (f.mark_spread - truth)[a]
    assert np.mean(np.abs(err)) < np.mean(np.abs(baselines.last_traded(sm, f) - truth)[a])
    z = err / f.mark_sd[a]
    assert 0.6 < np.std(z) < 2.5  # raw model is roughly calibrated before conformal
