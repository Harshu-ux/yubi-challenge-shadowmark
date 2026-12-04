"""Live replay: stream prints after a cutoff, reprice incrementally, track online coverage.

Every event is computed *before* the print is absorbed (true out-of-sample), then:
  * the bond's evidence is updated and the issuer's posterior recomputed in closed form,
  * an 11-state Kalman filter (3 rating-group + 8 sector drifts) absorbs the innovation,
  * Adaptive Conformal Inference adjusts the miscoverage level.
Prints scoring beyond REJECT_Z are flagged as suspect and not absorbed.
Calibration matches deployment: the conformal scores used here come from running this
exact procedure over earlier windows ("calibrate the procedure you deploy").
The structural curve is frozen intraday (in production: refit nightly).
"""
from __future__ import annotations

import numpy as np

from ..core.bond import kernel
from ..market.simulator import SECTORS
from .conformal import ACI, MondrianConformal
from .hierarchy import posterior
from .model import RATING_GROUP, REJECT_Z, Fit, ShadowMark


def replay_events(sm: ShadowMark, fit: Fit, conf: MondrianConformal | None, end_day: int,
                  alpha: float = 0.10, gamma: float = 0.01) -> list[dict]:
    md, tb, st = sm.md, sm.trades, sm.static
    C = fit.cutoff
    nG, nS = 3, len(SECTORS)
    D = np.zeros(nG + nS)
    PD = np.zeros(nG + nS)
    qf = fit.q_factor
    P = fit.P.copy()
    Sy = np.where(P > 0, (fit.rbar + fit.f_C) * P, 0.0)
    mean = fit.post.mean.copy()
    pvar = fit.post.var.copy()
    other_var = fit.mark_sd**2 - fit.post.var
    aci = ACI(alpha=alpha, gamma=gamma)
    events = []
    last_day = C
    idx = np.nonzero((tb.day > C) & (tb.day <= end_day) & fit.alive[tb.bond])[0]
    idx = idx[np.argsort(tb.day[idx], kind="stable")]
    hits_static = 0
    for n, j in enumerate(idx):
        b, t = int(tb.bond[j]), int(tb.day[j])
        if t > last_day:
            PD += qf * (t - last_day)
            last_day = t
        g = RATING_GROUP[fit.grade[b]]
        s = st.sector[b]
        H = np.zeros(nG + nS)
        H[g] = 1.0
        H[nG + s] = 1.0
        base_pred, base_var = sm.predict_trade(fit, np.array([b]), np.array([t]))
        roll = base_pred[0] - fit.mark_spread[b]
        h = t - C
        mark_now = fit.f_C[b] + mean[b]
        pred = mark_now + roll + H @ D
        sd_now2 = other_var[b] + pvar[b]
        var = sd_now2 + fit.noise_var[b] + fit.q_idio * h + H @ (PD * H)
        score = abs(tb.spread[j] - pred) / np.sqrt(var)
        bucket = int(fit.bucket(b))
        q_t = conf.q(bucket, aci.level()) if conf is not None else float("inf")
        covered = bool(score <= q_t)
        q_static = conf.q(bucket, alpha) if conf is not None else float("inf")
        hits_static += int(score <= q_static)
        aci.step(covered)
        suspect = bool(score > REJECT_Z)
        updated = []
        if not suspect:
            # Kalman update of drifts
            R = fit.noise_var[b] + sd_now2
            innov = tb.spread[j] - pred
            S = H @ (PD * H) + R
            K = PD * H / S
            D = D + K * innov
            PD = PD - K * H * PD
            # absorb into the bond, mapped back to cutoff frame
            s_C = tb.spread[j] - roll - H @ D
            v_obs = fit.noise_var[b] + fit.q_idio * h
            P[b] += 1.0 / v_obs
            Sy[b] += s_C / v_obs
            members = np.nonzero((st.issuer_idx == st.issuer_idx[b]) & fit.alive)[0]
            rbar = np.where(P[members] > 0, Sy[members] / np.where(P[members] > 0, P[members], 1) - fit.f_C[members], 0.0)
            p = posterior(np.zeros(members.size, dtype=int), rbar, P[members], fit.hp)
            mean[members] = p.mean
            pvar[members] = p.var
            d = md.dates[t]
            curve = sm.curves.curve(t)
            for m in members:
                Hm = np.zeros(nG + nS)
                Hm[RATING_GROUP[fit.grade[m]]] = 1.0
                Hm[nG + st.sector[m]] = 1.0
                pm, _ = sm.predict_trade(fit, np.array([m]), np.array([t]))
                sp = fit.f_C[m] + mean[m] + (pm[0] - fit.mark_spread[m]) + Hm @ D
                sdm = np.sqrt(other_var[m] + pvar[m]) * 1e4
                try:
                    k = kernel(md.bonds[m], d)
                    price = float(k.clean(curve(md.bonds[m].tenor(d)) + sp))
                except ValueError:
                    continue
                updated.append(dict(i=int(m), spread_bps=round(float(sp * 1e4), 2), sd_bps=round(float(sdm), 2),
                                    price=round(price, 4)))
        half = q_t * np.sqrt(var)
        events.append(dict(
            seq=n, day=t, date=str(md.dates[t]), bond=b, bond_id=md.bonds[b].bond_id,
            issuer=md.bond_meta[b]["issuer"], clean=float(tb.clean[j]), size_cr=float(tb.size[j]),
            spread_bps=round(float(tb.spread[j] * 1e4), 2), pred_bps=round(float(pred * 1e4), 2),
            lo_bps=round(float((pred - half) * 1e4), 2) if np.isfinite(half) else None,
            hi_bps=round(float((pred + half) * 1e4), 2) if np.isfinite(half) else None,
            score=float(score), bucket=bucket, covered=covered, suspect=suspect,
            alpha_t=round(aci.alpha_t, 4), coverage=round(aci.coverage, 4),
            static_coverage=round(hits_static / (n + 1), 4), updated=updated,
        ))
    return events
