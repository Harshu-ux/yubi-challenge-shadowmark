"""Industry-style baselines that ShadowMark must beat.

* last_traded : carry the bond's last traded spread forward; untraded bonds take the
                median last-traded spread of their rating x sector cell (then rating).
* matrix      : rating x tenor-bucket grid of median spreads from the last 60 days of
                prints ("matrix pricing"), falling back to the rating median.
Both see exactly the same information as ShadowMark (day <= cutoff).
"""
from __future__ import annotations

import numpy as np

from ..engine.model import Fit, ShadowMark

TENOR_EDGES = np.array([0, 1, 3, 5, 10, 100])


def _fallback(values: np.ndarray, keys: list[np.ndarray], known: np.ndarray) -> np.ndarray:
    out = values.copy()
    for key in keys:
        miss = ~np.isfinite(out)
        if not miss.any():
            break
        for k in np.unique(key[miss]):
            pool = known & (key == k) & np.isfinite(values)
            if pool.any():
                out[miss & (key == k)] = np.median(values[pool])
    if (~np.isfinite(out)).any():
        out[~np.isfinite(out)] = np.nanmedian(values[known])
    return out


def last_traded(sm: ShadowMark, fit: Fit) -> np.ndarray:
    tb = sm.trades
    C = fit.cutoff
    n = len(sm.md.bonds)
    m = tb.day <= C
    order = np.nonzero(m)[0]
    order = order[np.argsort(tb.day[order], kind="stable")]
    ltp = np.full(n, np.nan)
    ltp[tb.bond[order]] = tb.spread[order]  # later prints overwrite earlier
    known = np.isfinite(ltp)
    keys = [fit.grade * 100 + sm.static.sector, fit.grade]
    return _fallback(ltp, keys, known)


def matrix(sm: ShadowMark, fit: Fit, lookback: int = 60) -> np.ndarray:
    tb = sm.trades
    C = fit.cutoff
    n = len(sm.md.bonds)
    m = (tb.day <= C) & (tb.day > C - lookback)
    tb_bucket = np.digitize(tb.tenor, TENOR_EDGES)
    cell = fit.grade[tb.bond] * 10 + tb_bucket
    bond_cell = fit.grade * 10 + np.digitize(fit.tenor, TENOR_EDGES)
    out = np.full(n, np.nan)
    for c in np.unique(bond_cell):
        pool = m & (cell == c)
        if pool.sum() >= 1:
            out[bond_cell == c] = np.median(tb.spread[pool])
    known = np.ones(n, dtype=bool)
    rating_med = np.full(n, np.nan)
    for g in np.unique(fit.grade):
        pool = m & (fit.grade[tb.bond] == g)
        if pool.any():
            rating_med[fit.grade == g] = np.median(tb.spread[pool])
    miss = ~np.isfinite(out)
    out[miss] = rating_med[miss]
    return _fallback(out, [fit.grade], known)
