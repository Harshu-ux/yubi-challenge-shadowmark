"""Day-count conventions and calendar arithmetic.

All functions are pure and deterministic. Dates are ``datetime.date``.
"""
from __future__ import annotations

import calendar
from datetime import date

SUPPORTED = ("ACT/ACT", "ACT/365F", "30/360")


def days_in_month(year: int, month: int) -> int:
    return calendar.monthrange(year, month)[1]


def add_months(d: date, months: int) -> date:
    """Shift ``d`` by whole months, clamping the day to the month's end.

    Always anchor on the original date (e.g. maturity) rather than chaining calls,
    otherwise 31-Jan -> 28-Feb -> 28-Mar drifts.
    """
    total = d.month - 1 + months
    year = d.year + total // 12
    month = total % 12 + 1
    return date(year, month, min(d.day, days_in_month(year, month)))


def days_30_360(start: date, end: date) -> int:
    """30E/360 (Eurobond basis) day count."""
    d1 = min(start.day, 30)
    d2 = min(end.day, 30)
    return 360 * (end.year - start.year) + 30 * (end.month - start.month) + (d2 - d1)


def accrual_fraction(
    convention: str, start: date, end: date, period_start: date, period_end: date, freq: int
) -> float:
    """Fraction of a *full annual coupon* accrued between ``start`` and ``end``.

    For ACT/ACT (ICMA) this is (days / days-in-period) / freq, so a full period
    accrues exactly 1/freq of the annual coupon.
    """
    if end < start:
        raise ValueError("end before start")
    if convention == "ACT/ACT":
        period_days = (period_end - period_start).days
        if period_days <= 0:
            raise ValueError("degenerate coupon period")
        return (end - start).days / period_days / freq
    if convention == "ACT/365F":
        return (end - start).days / 365.0
    if convention == "30/360":
        return days_30_360(start, end) / 360.0
    raise ValueError(f"unsupported day count {convention!r}; expected one of {SUPPORTED}")


def year_fraction(start: date, end: date) -> float:
    """ACT/365F time in years, used for curve tenors and staleness ages."""
    return (end - start).days / 365.0
