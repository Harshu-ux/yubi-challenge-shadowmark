"""Exact financial-math invariants (property-based)."""
from datetime import date, timedelta

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from shadowmark.core.bond import Bond, kernel
from shadowmark.core.daycount import accrual_fraction, add_months, days_30_360

SETTINGS = settings(max_examples=300, deadline=None)


@st.composite
def bond_and_settle(draw):
    freq = draw(st.sampled_from([1, 2, 4]))
    years = draw(st.integers(1, 30))
    maturity = date(2026, 1, 1) + timedelta(days=draw(st.integers(0, 3650)))
    issue = add_months(maturity, -12 * years)
    coupon = draw(st.floats(0.0, 0.20))
    dc = draw(st.sampled_from(["ACT/ACT", "ACT/365F", "30/360"]))
    b = Bond("B", "I", coupon, freq, issue, maturity, daycount=dc)
    span = (maturity - issue).days
    settle = issue + timedelta(days=draw(st.integers(0, span - 1)))
    return b, settle


@SETTINGS
@given(bond_and_settle(), st.floats(-0.02, 0.40))
def test_price_yield_round_trip(bs, y):
    b, settle = bs
    k = kernel(b, settle)
    p = k.clean(y)
    assert abs(k.yield_from_clean(p) - y) < 1e-9


@SETTINGS
@given(bond_and_settle(), st.floats(0.0, 0.30), st.floats(1e-4, 0.05))
def test_price_strictly_decreasing_in_yield(bs, y, dy):
    b, settle = bs
    k = kernel(b, settle)
    assert k.dirty(y + dy) < k.dirty(y)


@SETTINGS
@given(bond_and_settle())
def test_accrued_bounded_by_one_coupon(bs):
    b, settle = bs
    k = kernel(b, settle)
    assert -1e-12 <= k.accrued <= b.face * b.coupon / b.freq * 1.02 + 1e-12  # 30/360 can exceed by a day


@SETTINGS
@given(st.sampled_from([1, 2, 4]), st.integers(1, 20), st.floats(0.01, 0.15))
def test_par_bond_prices_at_par_on_coupon_date(freq, years, c):
    """Exact parity: coupon == yield and settling on a coupon date => clean price == face."""
    maturity = date(2035, 6, 30)
    issue = add_months(maturity, -12 * 25)
    b = Bond("P", "I", c, freq, issue, maturity, daycount="ACT/ACT")
    settle = add_months(maturity, -12 * years)
    k = kernel(b, settle)
    assert k.accrued == pytest.approx(0.0, abs=1e-12)
    assert k.clean(c) == pytest.approx(100.0, abs=1e-9)


def test_coupon_on_settlement_date_belongs_to_seller():
    b = Bond("B", "I", 0.08, 2, date(2020, 1, 15), date(2030, 1, 15))
    k = kernel(b, date(2025, 7, 15))
    assert k.accrued == 0.0
    assert k.w == pytest.approx(1.0)  # next coupon is a full period away
    assert len(k.cfs) == 9


def test_zero_coupon_closed_form():
    b = Bond("Z", "I", 0.0, 1, date(2020, 3, 1), date(2030, 3, 1))
    k = kernel(b, date(2025, 3, 1))
    assert k.clean(0.07) == pytest.approx(100 / 1.07**5, rel=1e-13)


def test_short_first_coupon_is_prorated():
    b = Bond("S", "I", 0.10, 1, date(2024, 9, 1), date(2030, 3, 1))  # first coupon 2025-03-01, half period
    k = kernel(b, date(2024, 9, 2))
    assert k.cfs[0] == pytest.approx(100 * 0.10 * (181 / 365), rel=1e-12)


def test_settle_on_or_after_maturity_raises():
    b = Bond("B", "I", 0.08, 1, date(2020, 1, 1), date(2025, 1, 1))
    with pytest.raises(ValueError):
        kernel(b, date(2025, 1, 1))


def test_add_months_clamps_and_does_not_drift():
    assert add_months(date(2024, 1, 31), 1) == date(2024, 2, 29)
    assert add_months(date(2023, 1, 31), 1) == date(2023, 2, 28)
    assert add_months(date(2024, 3, 31), -1) == date(2024, 2, 29)
    b = Bond("B", "I", 0.08, 12, date(2020, 1, 31), date(2021, 1, 31))
    assert [d.day for d in b.coupon_dates()] == [29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31, 31]


def test_day_counts():
    assert days_30_360(date(2024, 1, 31), date(2024, 2, 28)) == 28
    assert days_30_360(date(2024, 1, 30), date(2024, 7, 30)) == 180
    s, e = date(2024, 1, 1), date(2024, 7, 1)
    assert accrual_fraction("ACT/ACT", s, e, s, e, 2) == pytest.approx(0.5)
    assert accrual_fraction("ACT/365F", s, e, s, e, 2) == pytest.approx(182 / 365)
    with pytest.raises(ValueError):
        accrual_fraction("BUS/252", s, e, s, e, 2)


def test_invalid_bond_rejected():
    with pytest.raises(ValueError):
        Bond("B", "I", 0.08, 3, date(2020, 1, 1), date(2025, 1, 1))
    with pytest.raises(ValueError):
        Bond("B", "I", 0.08, 1, date(2025, 1, 1), date(2020, 1, 1))
    with pytest.raises(ValueError):
        Bond("B", "I", -0.01, 1, date(2020, 1, 1), date(2025, 1, 1))


def test_duration_matches_finite_difference():
    b = Bond("B", "I", 0.085, 2, date(2021, 5, 10), date(2031, 5, 10))
    k = kernel(b, date(2026, 2, 3))
    y, h = 0.0812, 1e-6
    fd = -(k.dirty(y + h) - k.dirty(y - h)) / (2 * h) / k.dirty(y)
    assert k.mod_duration(y) == pytest.approx(fd, rel=1e-7)
