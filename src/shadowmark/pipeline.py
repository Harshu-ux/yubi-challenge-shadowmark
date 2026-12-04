"""End-to-end run: simulate -> rolling-origin fits -> conformal -> benchmarks -> live replay.

Timeline (business days, T = valuation day, H = window):
    CA = T-3H, C0 = T-2H, C1 = T-H.
    The deployed procedure is "fit at a cutoff, then update incrementally on every print".
    Conformal scores are produced by running *that procedure* over past windows:
        replay(fit_CA -> C0) and replay(fit_C0 -> C1)  =>  conformal_test
    Test: replay(fit_C1 -> T) with conformal_test + ACI. Every print is scored before it
    is absorbed, so the coverage curve is genuinely out-of-sample.
    Today's intervals at T use conformal_final = scores of windows (C0, C1] and (C1, T].
    Stress test: a frozen fit_C1 (no incremental updates) predicting 30 days ahead.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import norm

from .engine.analytics import Marks, compute_marks, value_of_information
from .engine.conformal import BUCKET_NAMES, MondrianConformal, calibration_scores, conformal_quantile
from .engine.live import replay_events
from .engine.model import Fit, ShadowMark
from .eval import baselines
from .eval.metrics import binom_ci, crps_gaussian, mae
from .market.simulator import MarketData, SimConfig, simulate

LEVELS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
ALPHA = 0.10


@dataclass
class State:
    md: MarketData
    sm: ShadowMark
    fit_T: Fit
    fit_1: Fit
    conf_1: MondrianConformal
    conf_0: MondrianConformal
    marks: Marks
    q_exec: np.ndarray
    report: dict
    events: list
    voi: list
    timings: dict = field(default_factory=dict)


def intervals(fit: Fit, conf: MondrianConformal, alpha: float = ALPHA):
    q = conf.q_vec(fit.bucket(np.arange(fit.alive.size)), alpha)
    fair = q * fit.mark_sd
    execution = q * np.sqrt(fit.mark_sd**2 + fit.noise_var)
    return q, fair, execution


def _scores(events):
    return np.array([e["score"] for e in events]), np.array([e["bucket"] for e in events], dtype=int)


def run(cfg: SimConfig = SimConfig(), H: int = 30, verbose: bool = True) -> State:
    tim = {}
    t0 = time.perf_counter()
    md = simulate(cfg)
    tim["simulate_s"] = time.perf_counter() - t0

    t = time.perf_counter()
    sm = ShadowMark(md)
    tim["ingest_s"] = time.perf_counter() - t
    T = md.valuation_day
    C1, C0, CA = T - H, T - 2 * H, T - 3 * H

    t = time.perf_counter()
    fit_A = sm.fit(CA)
    fit_0 = sm.fit(C0)
    fit_1 = sm.fit(C1)
    fit_T = sm.fit(T)
    tim["fit_s_each"] = (time.perf_counter() - t) / 4

    t = time.perf_counter()
    sA, bA = _scores(replay_events(sm, fit_A, None, C0, alpha=ALPHA))
    s0, b0 = _scores(replay_events(sm, fit_0, None, C1, alpha=ALPHA))
    conf_test = MondrianConformal(np.r_[sA, s0], np.r_[bA, b0])
    events = replay_events(sm, fit_1, conf_test, T, alpha=ALPHA)
    s1, b1 = _scores(events)
    conf_final = MondrianConformal(np.r_[s0, s1], np.r_[b0, b1])
    tim["replay_s"] = time.perf_counter() - t

    t = time.perf_counter()
    marks = compute_marks(sm, fit_T)
    tim["mark_all_bonds_ms"] = (time.perf_counter() - t) * 1e3
    q, fair_half, exec_half = intervals(fit_T, conf_final)

    # stress: frozen model, no incremental updates, 30-day horizon
    _, fs0, fb0 = calibration_scores(sm, fit_0, C1)
    _, fs1, fb1 = calibration_scores(sm, fit_1, T)
    frozen_conf = MondrianConformal(fs0, fb0)
    frozen_cov = float((fs1 <= frozen_conf.q_vec(fb1, ALPHA)).mean())

    report = build_report(md, sm, fit_T, conf_test, s1, b1, q, fair_half, exec_half)
    report["frozen_stress_coverage_90"] = frozen_cov
    t = time.perf_counter()
    voi = value_of_information(sm, fit_T, marks)
    tim["voi_ms"] = (time.perf_counter() - t) * 1e3
    report["live"] = dict(n=len(events), aci_coverage=events[-1]["coverage"] if events else None,
                          static_coverage=events[-1]["static_coverage"] if events else None,
                          suspect=int(sum(e["suspect"] for e in events)))
    report["conformal_final"] = conf_final.summary(ALPHA)
    tim["total_s"] = time.perf_counter() - t0
    report["timings"] = tim
    report["determinism_hash"] = hashlib.sha256(np.round(fit_T.mark_spread[fit_T.alive] * 1e6).astype(np.int64).tobytes()).hexdigest()[:16]
    st = State(md, sm, fit_T, fit_1, conf_final, conf_test, marks, q, report, events, voi, tim)
    if verbose:
        print_report(report)
    return st


def build_report(md, sm, fit_T, conf_0, s1, b1, q, fair_half, exec_half) -> dict:
    T = fit_T.cutoff
    a = fit_T.alive
    truth = md.true_spread[T]
    classes = {
        "traded_last_60d": a & (fit_T.recent_trades > 0),
        "stale": a & (fit_T.recent_trades == 0) & (fit_T.P > 0),
        "never_traded": a & (fit_T.P == 0),
        "all": a,
    }
    preds = {"ShadowMark": fit_T.mark_spread, "Last traded": baselines.last_traded(sm, fit_T),
             "Matrix (rating x tenor)": baselines.matrix(sm, fit_T)}
    accuracy = {}
    for name, p in preds.items():
        err = (p - truth) * 1e4
        accuracy[name] = {k: dict(n=int(m.sum()), mae_bps=mae(err[m]), bias_bps=float(err[m].mean())) for k, m in classes.items()}
    # price error in INR per 100 face
    price_true = np.array([md.true_clean(T, b) if a[b] else np.nan for b in range(len(md.bonds))])
    price_err = np.array([sm.price(fit_T, b, fit_T.mark_spread[b]) if a[b] else np.nan for b in range(len(md.bonds))]) - price_true

    # out-of-sample coverage on live-replay scores of (C1, T], calibrated on earlier windows
    curve = []
    naive = []
    for lv in LEVELS:
        alpha = 1 - lv
        qv = conf_0.q_vec(b1, alpha)
        k = int((s1 <= qv).sum())
        lo, hi = binom_ci(k, s1.size)
        curve.append(dict(level=lv, empirical=k / s1.size, ci_lo=lo, ci_hi=hi))
        kn = int((s1 <= norm.ppf(0.5 + lv / 2)).sum())
        naive.append(dict(level=lv, empirical=kn / s1.size))
    per_bucket = []
    for bk in range(6):
        m = b1 == bk
        if m.sum() == 0:
            per_bucket.append(dict(bucket=BUCKET_NAMES[bk], n=0, coverage=None))
            continue
        qv = conf_0.q(bk, ALPHA)
        per_bucket.append(dict(bucket=BUCKET_NAMES[bk], n=int(m.sum()), coverage=float((s1[m] <= qv).mean()),
                               pooled=conf_0.uses_pooled(bk)))

    # truth coverage of the fair-value band at T (simulator-only check)
    zt = np.abs(fit_T.mark_spread - truth)[a]
    fair_cov = float((zt <= fair_half[a]).mean())
    exec_cov = float((zt <= exec_half[a]).mean())
    scale = (q / norm.ppf(1 - ALPHA / 2))[a]
    crps = crps_gaussian(truth[a] * 1e4, fit_T.mark_spread[a] * 1e4, fit_T.mark_sd[a] * scale * 1e4)

    return dict(
        config=dict(n_bonds=len(md.bonds), n_live=int(a.sum()), n_issuers=len(md.issuers), n_trades=int(len(md.trades["day"])),
                    valuation_date=str(md.dates[T]), seed=md.config.seed, alpha=ALPHA),
        accuracy=accuracy,
        price_mae_per_100=float(np.nanmean(np.abs(price_err))),
        coverage_curve=curve, naive_gaussian_curve=naive, coverage_by_bucket=per_bucket,
        n_oos_prints=int(s1.size),
        fair_value_truth_coverage=fair_cov,
        band_truth_coverage=exec_cov,
        median_band_halfwidth_bps=float(np.median(exec_half[a]) * 1e4),
        median_fair_halfwidth_bps=float(np.median(fair_half[a]) * 1e4),
        crps_bps=float(crps.mean()),
        diagnostics={k: (v if not isinstance(v, (np.floating,)) else float(v)) for k, v in fit_T.diagnostics.items()},
        rating_actions=md.rating_actions,
    )


def print_report(r: dict) -> None:
    c = r["config"]
    print("\n" + "=" * 74)
    print(f" ShadowMark benchmark | {c['n_live']} live bonds, {c['n_issuers']} issuers, {c['n_trades']} prints | valued {c['valuation_date']}")
    print("=" * 74)
    print(f" {'Spread MAE (bps) vs truth':28s}{'traded<60d':>11s}{'stale':>9s}{'never':>9s}{'all':>9s}")
    for name, acc in r["accuracy"].items():
        print(f" {name:28s}{acc['traded_last_60d']['mae_bps']:>11.2f}{acc['stale']['mae_bps']:>9.2f}{acc['never_traded']['mae_bps']:>9.2f}{acc['all']['mae_bps']:>9.2f}")
    print(f"\n Price MAE: Rs {r['price_mae_per_100']:.3f} per 100 face")
    print(f"\n Out-of-sample coverage ({r['n_oos_prints']} future prints)   conformal   naive-Gaussian")
    for cc, nn in zip(r["coverage_curve"], r["naive_gaussian_curve"]):
        print(f"   nominal {cc['level']:.0%}                         {cc['empirical']:>7.1%}       {nn['empirical']:>7.1%}")
    print(f"\n Published 90% band (guaranteed for the next print): median half-width {r['median_band_halfwidth_bps']:.1f} bps")
    print(f"   ...also contains the hidden true value for {r['band_truth_coverage']:.1%} of bonds (simulator-only check)")
    print(f"   tighter model-only band: {r['fair_value_truth_coverage']:.1%} truth coverage, {r['median_fair_halfwidth_bps']:.1f} bps")
    print(f" CRPS: {r['crps_bps']:.2f} bps")
    if r.get("live"):
        print(f" Live replay: {r['live']['n']} prints, ACI coverage {r['live']['aci_coverage']:.1%}, static {r['live']['static_coverage']:.1%}, flagged suspect {r['live']['suspect']}")
    if "frozen_stress_coverage_90" in r:
        print(f" Stress (model frozen 30 days, no updates) coverage @90%: {r['frozen_stress_coverage_90']:.1%}")
    tm = r.get("timings", {})
    if tm:
        print(f" Timing: fit {tm['fit_s_each']:.2f}s/cutoff, mark all bonds {tm['mark_all_bonds_ms']:.0f} ms, total {tm['total_s']:.1f}s")
    print(f" Determinism hash: {r.get('determinism_hash')}")
    print("=" * 74 + "\n")


def save_report(r: dict, path: str) -> None:
    def conv(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))

    with open(path, "w") as f:
        json.dump(r, f, indent=2, default=conv)
