"""Book-level analytics on top of a fit: marks table, value of information, shocks."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.bond import kernel
from ..market.simulator import RATINGS, SECTORS
from .hierarchy import posterior
from .model import EVENT_VAR, RATING_GROUP, Fit, ShadowMark

NOTIONAL_CR = 10.0  # assumed desk inventory per bond, INR crore face
CR = 1e7


@dataclass
class Marks:
    spread: np.ndarray
    sd: np.ndarray
    price: np.ndarray
    dirty: np.ndarray
    duration: np.ndarray
    pv01: np.ndarray  # INR per bp for NOTIONAL_CR face


def compute_marks(sm: ShadowMark, fit: Fit, spread=None, sd=None, curve=None) -> Marks:
    md = sm.md
    spread = fit.mark_spread if spread is None else spread
    sd = fit.mark_sd if sd is None else sd
    curve = curve or fit.curve
    d = md.dates[fit.cutoff]
    n = len(md.bonds)
    price = np.full(n, np.nan)
    dirty = np.full(n, np.nan)
    dur = np.full(n, np.nan)
    for b in np.nonzero(fit.alive)[0]:
        k = kernel(md.bonds[b], d)
        y = curve(fit.tenor[b]) + spread[b]
        dirty[b] = k.dirty(y)
        price[b] = dirty[b] - k.accrued
        dur[b] = k.mod_duration(y)
    pv01 = NOTIONAL_CR * CR / 100.0 * dirty * dur * 1e-4
    return Marks(spread, sd, price, dirty, dur, pv01)


def _issuer_post_var(sm: ShadowMark, fit: Fit, members: np.ndarray, P_override: np.ndarray):
    local = np.zeros(members.size, dtype=int)
    p = posterior(local, fit.rbar[members], P_override, fit.hp)
    return p.var


def value_of_information(sm: ShadowMark, fit: Fit, marks: Marks, top: int = 15) -> list[dict]:
    """Rank bonds by how much book-level mark uncertainty (INR, sum of 1-sigma PV) one
    new print on them would remove. Exact for the hierarchy part of the variance; the
    structural and factor parts are held fixed (they move little from one print)."""
    st = sm.static
    out = []
    base_book = float(np.nansum(marks.pv01 * marks.sd * 1e4))
    other_var = fit.mark_sd**2 - fit.post.var
    for i in np.unique(st.issuer_idx[fit.alive]):
        members = np.nonzero((st.issuer_idx == i) & fit.alive)[0]
        before = np.sqrt(fit.mark_sd[members] ** 2) * 1e4
        for c_pos, c in enumerate(members):
            P2 = fit.P[members].copy()
            P2[c_pos] += 1.0 / fit.noise_var[c]
            var_after = _issuer_post_var(sm, fit, members, P2)
            after = np.sqrt(np.maximum(other_var[members] + var_after, 0)) * 1e4
            gain = float((marks.pv01[members] * (before - after)).sum())
            out.append(dict(
                bond=int(c), bond_id=sm.md.bonds[c].bond_id, issuer=sm.md.bond_meta[c]["issuer"],
                rating=RATINGS[fit.grade[c]], sector=SECTORS[st.sector[c]],
                gain_inr=gain, gain_pct=100 * gain / base_book if base_book else 0.0,
                bonds_affected=int(members.size),
                sd_before_bps=float(before[c_pos]), sd_after_bps=float(after[c_pos]),
                days_since_trade=int(fit.cutoff - fit.last_trade_day[c]) if fit.last_trade_day[c] >= 0 else None,
            ))
    out.sort(key=lambda x: -x["gain_inr"])
    return out[:top]


def apply_shock(sm: ShadowMark, fit: Fit, kind: str, target, size: float):
    """Return (spread, sd, curve) after a hypothetical shock. Nothing in `fit` is mutated.

    rates     : parallel shift of the G-sec curve by `size` bps (spreads unchanged)
    downgrade : issuer `target` cut by `size` notches; its existing prints are treated as
                pre-event evidence (variance + EVENT_VAR) and re-centred on the new curve
    sector    : sector `target` widens by `size` bps with extra uncertainty of size/2
    """
    st = sm.static
    spread = fit.mark_spread.copy()
    sd = fit.mark_sd.copy()
    curve = fit.curve
    if kind == "rates":
        curve = fit.curve.shifted(size)
    elif kind == "downgrade":
        i = int(target)
        members = np.nonzero((st.issuer_idx == i) & fit.alive)[0]
        if members.size == 0:
            raise ValueError("issuer has no live bonds")
        g_new = np.minimum(fit.grade[members] + int(size), len(RATINGS) - 1)
        f_new = fit.structural.predict(g_new, st.sector[members], st.seniority[members], fit.tenor[members])
        f_old = fit.f_C[members]
        P = fit.P[members]
        has = P > 0
        P2 = np.where(has, 1.0 / (1.0 / np.where(has, P, 1.0) + EVENT_VAR), 0.0)
        ybar = fit.rbar[members] + f_old
        r2 = np.where(has, ybar - f_new, 0.0)
        p = posterior(np.zeros(members.size, dtype=int), r2, P2, fit.hp)
        other = fit.mark_sd[members] ** 2 - fit.post.var[members]
        spread[members] = f_new + p.mean
        sd[members] = np.sqrt(np.maximum(other + p.var, 0) + EVENT_VAR * 0.25)
    elif kind == "sector":
        s = int(target)
        m = (st.sector == s) & fit.alive
        spread[m] += size / 1e4
        sd[m] = np.sqrt(sd[m] ** 2 + (0.5 * size / 1e4) ** 2)
    else:
        raise ValueError(f"unknown shock kind {kind!r}")
    return spread, sd, curve


def rating_group(grade):
    return RATING_GROUP[grade]
