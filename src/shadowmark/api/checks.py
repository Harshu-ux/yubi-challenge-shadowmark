"""Runtime invariant checks surfaced in the UI (the pytest suite covers them in depth)."""
from __future__ import annotations

import numpy as np

from ..core.bond import kernel
from ..engine.structural import N_GRADES


def invariant_checks(st) -> list[dict]:
    md, fit, sm = st.md, st.fit_T, st.sm
    alive = np.nonzero(fit.alive)[0]
    d = md.dates[fit.cutoff]
    out = []

    # 1. price <-> yield round trip across every live bond and a yield grid
    worst = 0.0
    for b in alive:
        k = kernel(md.bonds[b], d)
        for y in (0.02, 0.07, 0.12, 0.25):
            p = k.clean(y)
            worst = max(worst, abs(k.yield_from_clean(p, guess=0.08) - y))
    out.append(dict(name="Price ↔ yield round trip", detail=f"max |Δy| = {worst:.1e} over {alive.size * 4} cases",
                    ok=bool(worst < 1e-9)))

    # 2. mark inside its band, band ordered in price space
    bad = 0
    for b in alive:
        half = st.q_exec[b] * np.sqrt(fit.mark_sd[b] ** 2 + fit.noise_var[b])
        p_lo = sm.price(fit, b, fit.mark_spread[b] + half)
        p_hi = sm.price(fit, b, fit.mark_spread[b] - half)
        if not (p_lo <= st.marks.price[b] <= p_hi):
            bad += 1
    out.append(dict(name="Mark lies inside its band", detail=f"{bad} violations / {alive.size} bonds", ok=bad == 0))

    # 3. rating monotonicity of the structural curve, every sector x seniority x tenor
    viol = 0
    tenors = np.array([0.5, 1, 2, 3, 5, 7, 10, 15])
    for s in range(8):
        for sen in range(3):
            for t in tenors:
                v = fit.structural.predict(np.arange(N_GRADES), np.full(N_GRADES, s), np.full(N_GRADES, sen), np.full(N_GRADES, t))
                viol += int((np.diff(v) < -1e-12).sum())
    out.append(dict(name="Worse rating ⇒ wider curve spread", detail=f"{viol} violations over {8 * 3 * tenors.size * 6} pairs", ok=viol == 0))

    # 4. positive, finite uncertainty everywhere
    sd = fit.mark_sd[alive]
    out.append(dict(name="Uncertainty finite and positive", detail=f"min σ = {sd.min() * 1e4:.2f} bps", ok=bool(np.all(np.isfinite(sd)) and sd.min() > 0)))

    # 5. cold-start bonds are less certain than traded bonds
    never = fit.alive & (fit.P == 0)
    recent = fit.alive & (fit.recent_trades > 0)
    ok5 = (not never.any()) or np.median(fit.mark_sd[never]) > np.median(fit.mark_sd[recent])
    out.append(dict(name="Never-traded ⇒ wider than recently traded", detail=(f"median σ {np.median(fit.mark_sd[never]) * 1e4:.1f} vs {np.median(fit.mark_sd[recent]) * 1e4:.1f} bps" if never.any() else "no cold-start bonds"), ok=bool(ok5)))

    # 6. evidence weights form a probability vector
    worst_w = 0.0
    for b in alive[:: max(1, alive.size // 40)]:
        w = sum(x["weight"] for x in sm.evidence(fit, b, top=50))
        worst_w = max(worst_w, abs(w - 1))
    out.append(dict(name="Evidence weights sum to 1", detail=f"max |Σw − 1| = {worst_w:.1e}", ok=bool(worst_w < 1e-9)))

    # 7. determinism: refit reproduces identical marks
    refit = sm.fit(fit.cutoff)
    same = bool(np.array_equal(refit.mark_spread[fit.alive], fit.mark_spread[fit.alive]))
    out.append(dict(name="Deterministic refit", detail="bit-identical marks on refit" if same else "marks differ on refit", ok=same))
    return out
