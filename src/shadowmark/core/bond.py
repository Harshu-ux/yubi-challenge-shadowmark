"""Fixed-coupon bond: schedules, accrued interest, price <-> yield.

Conventions
-----------
* Coupon dates are generated backward from maturity, each anchored on maturity
  (no end-of-month drift). A short first coupon is pro-rated.
* Discounting uses ICMA periodic compounding: dirty = sum CF_k / (1+y/f)^(w+k),
  with w = days(settle -> next coupon) / days(regular period).
* Accrued interest follows the bond's own day-count convention.
* A coupon falling on the settlement date belongs to the seller (ex-coupon at settle).
* Payment dates are unadjusted (no holiday calendar) - documented limitation.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
from scipy.optimize import brentq

from .daycount import SUPPORTED, accrual_fraction, add_months, year_fraction


@dataclass(frozen=True)
class Bond:
    bond_id: str
    issuer_id: str
    coupon: float  # annual rate, decimal (0.0825 = 8.25%)
    freq: int  # coupons per year: 1, 2 or 4
    issue: date
    maturity: date
    face: float = 100.0
    daycount: str = "ACT/ACT"

    def __post_init__(self) -> None:
        if self.freq not in (1, 2, 4, 12):
            raise ValueError("freq must be 1, 2, 4 or 12")
        if self.maturity <= self.issue:
            raise ValueError("maturity must be after issue")
        if self.daycount not in SUPPORTED:
            raise ValueError(f"unsupported day count {self.daycount}")
        if self.coupon < 0:
            raise ValueError("negative coupon")

    @property
    def months(self) -> int:
        return 12 // self.freq

    def coupon_dates(self) -> list[date]:
        """All coupon dates strictly after issue, ascending, ending at maturity."""
        out: list[date] = []
        k = 0
        while True:
            d = add_months(self.maturity, -self.months * k)
            if d <= self.issue:
                break
            out.append(d)
            k += 1
        return out[::-1]

    def tenor(self, settle: date) -> float:
        return year_fraction(settle, self.maturity)


@dataclass(frozen=True)
class Kernel:
    """Pre-computed cash-flow kernel of one bond at one settlement date.

    Building it costs the date logic once; pricing at many yields is then pure numpy.
    """

    freq: int
    w: float  # fractional periods to next coupon
    k: np.ndarray  # 0..n-1
    cfs: np.ndarray  # cash flows
    accrued: float

    def dirty(self, y: float | np.ndarray) -> np.ndarray | float:
        y = np.asarray(y, dtype=float)
        base = 1.0 + y[..., None] / self.freq
        df = base ** (-(self.w + self.k))
        out = (self.cfs * df).sum(axis=-1)
        return float(out) if out.ndim == 0 else out

    def clean(self, y):
        return self.dirty(y) - self.accrued

    def d_dirty_dy(self, y: float) -> float:
        base = 1.0 + y / self.freq
        t = self.w + self.k
        return float(-(self.cfs * t * base ** (-t - 1)).sum() / self.freq)

    def yield_from_clean(self, clean: float, guess: float = 0.08) -> float:
        """Newton on dirty price with a bracketing fallback; unique root since price
        is strictly decreasing in yield for non-negative cash flows."""
        target = clean + self.accrued
        y = guess
        for _ in range(50):
            f = self.dirty(y) - target
            if abs(f) < 1e-12:
                return y
            d = self.d_dirty_dy(y)
            if d == 0:
                break
            step = f / d
            y_new = y - step
            if not np.isfinite(y_new) or y_new <= -self.freq * 0.99:
                break
            y = y_new
            if abs(step) < 1e-14:
                return y
        lo, hi = -0.5, 5.0
        return brentq(lambda v: self.dirty(v) - target, lo, hi, xtol=1e-15, rtol=1e-15, maxiter=500)

    def mod_duration(self, y: float) -> float:
        return -self.d_dirty_dy(y) / self.dirty(y)


def kernel(bond: Bond, settle: date) -> Kernel:
    if settle >= bond.maturity:
        raise ValueError(f"{bond.bond_id}: settlement {settle} on/after maturity {bond.maturity}")
    if settle < bond.issue:
        raise ValueError(f"{bond.bond_id}: settlement before issue")
    dates = bond.coupon_dates()
    future = [d for d in dates if d > settle]
    nxt = future[0]
    quasi_prev = add_months(nxt, -bond.months)  # regular period start
    prev_actual = max(quasi_prev, bond.issue)  # accrual start (handles short first coupon)
    period_days = (nxt - quasi_prev).days
    w = (nxt - settle).days / period_days

    c_full = bond.face * bond.coupon / bond.freq
    cfs = np.full(len(future), c_full, dtype=float)
    if prev_actual > quasi_prev:  # short first coupon, pro-rate the first payment
        cfs[0] = bond.face * bond.coupon * accrual_fraction(
            bond.daycount, prev_actual, nxt, quasi_prev, nxt, bond.freq
        )
    cfs[-1] += bond.face
    accrued = bond.face * bond.coupon * accrual_fraction(
        bond.daycount, prev_actual, settle, quasi_prev, nxt, bond.freq
    )
    return Kernel(bond.freq, w, np.arange(len(future), dtype=float), cfs, accrued)


def clean_price(bond: Bond, settle: date, y: float) -> float:
    return kernel(bond, settle).clean(y)


def yield_from_clean(bond: Bond, settle: date, clean: float) -> float:
    return kernel(bond, settle).yield_from_clean(clean, guess=max(bond.coupon, 0.01))
