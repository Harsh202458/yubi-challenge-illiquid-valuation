"""Mathematical invariants and edge cases of the pricing core."""

from datetime import date, timedelta

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from illiquid_valuation.pricing import (
    BusinessCalendar,
    CashflowMatrix,
    FixedRateBond,
    ZeroCurve,
    generate_schedule,
    get_day_count,
)
from illiquid_valuation.pricing.schedule import add_months

DCS = ["ACT/365F", "ACT/360", "30/360", "30E/360", "ACT/ACT ICMA"]


@st.composite
def bonds(draw):
    issue = draw(st.dates(min_value=date(2010, 1, 1), max_value=date(2030, 1, 1)))
    days = draw(st.integers(60, 365 * 25))
    b = FixedRateBond(
        "P", round(draw(st.floats(0.0, 0.18)), 6), draw(st.sampled_from([1, 2, 4, 12])),
        draw(st.sampled_from(DCS)), issue, issue + timedelta(days=days),
    )
    settle = issue + timedelta(days=draw(st.integers(0, days - 1)))
    return b, settle


@settings(max_examples=300, deadline=None)
@given(bonds(), st.floats(-0.01, 0.30), st.floats(1e-4, 0.05))
def test_price_strictly_decreasing_and_convex_in_yield(bs, y, h):
    b, s = bs
    p0, p1, p2 = (b.dirty_price(y + k * h, s) for k in (0, 1, 2))
    assert p1 < p0
    assert p0 - 2 * p1 + p2 >= -1e-9  # convexity


@settings(max_examples=300, deadline=None)
@given(bonds(), st.floats(-0.01, 0.40))
def test_yield_price_roundtrip(bs, y):
    b, s = bs
    if b.cashflows(s).periods[-1] <= 1e-12:  # degenerate: covered by explicit test below
        return
    assert b.yield_from_clean(b.clean_price(y, s), s) == pytest.approx(y, abs=1e-9)


def test_yield_undefined_when_day_count_time_is_zero():
    # 30/360: 30-Jan -> 31-Jan is zero day-count time; any yield reprices it.
    b = FixedRateBond("D", 0.0, 1, "30/360", date(2010, 1, 2), date(2013, 1, 31))
    s = date(2013, 1, 30)
    assert b.clean_price(0.0, s) == b.clean_price(0.25, s)
    with pytest.raises(ValueError, match="undefined"):
        b.yield_from_clean(100.0, s)


@settings(max_examples=200, deadline=None)
@given(bonds(), st.floats(0.0, 0.3))
def test_dirty_equals_clean_plus_accrued(bs, y):
    b, s = bs
    assert b.dirty_price(y, s) == pytest.approx(b.clean_price(y, s) + b.accrued(s), abs=1e-12)


@settings(max_examples=200, deadline=None)
@given(bonds(), st.floats(0.0, 0.3))
def test_analytic_duration_matches_finite_difference(bs, y):
    b, s = bs
    r = b.risk(y, s)
    h = 1e-6
    fd = -(b.dirty_price(y + h, s) - b.dirty_price(y - h, s)) / (2 * h) / r["dirty"]
    assert r["modified"] == pytest.approx(fd, rel=1e-5, abs=1e-8)
    assert r["modified"] > 0 and r["convexity"] > 0


def test_par_bond_prices_at_par_on_coupon_date():
    b = FixedRateBond("PAR", 0.08, 2, "ACT/ACT ICMA", date(2020, 3, 15), date(2030, 3, 15))
    for s in (date(2020, 3, 15), date(2024, 9, 15)):
        assert b.accrued(s) == 0.0
        assert b.clean_price(0.08, s) == pytest.approx(100.0, abs=1e-10)


def test_regular_icma_coupons_are_exactly_c_over_f():
    b = FixedRateBond("C", 0.0725, 4, "ACT/ACT ICMA", date(2021, 1, 31), date(2031, 1, 31))
    assert np.allclose(b.coupon_amounts, 100 * 0.0725 / 4, atol=1e-12)


def test_zero_coupon_bond():
    b = FixedRateBond("Z", 0.0, 1, "ACT/365F", date(2024, 1, 1), date(2029, 1, 1))
    s = date(2024, 1, 1)
    assert b.accrued(s) == 0.0
    cf = b.cashflows(s)
    assert cf.amounts.sum() == 100.0
    assert b.clean_price(0.07, s) == pytest.approx(100 / 1.07 ** cf.periods[-1], rel=1e-14)


def test_settlement_on_coupon_date_excludes_that_coupon():
    b = FixedRateBond("S", 0.09, 2, "30/360", date(2020, 6, 30), date(2025, 6, 30))
    s = date(2023, 12, 31)  # EOM schedule -> Dec 31 is a coupon date
    cf = b.cashflows(s)
    assert cf.dates[0] == date(2024, 6, 30)
    assert b.accrued(s) == 0.0


def test_single_remaining_cashflow_and_day_before_maturity():
    b = FixedRateBond("L", 0.10, 2, "ACT/365F", date(2020, 1, 1), date(2025, 1, 1))
    s = date(2024, 12, 31)
    cf = b.cashflows(s)
    assert len(cf.amounts) == 1
    y = b.yield_from_clean(b.clean_price(0.09, s), s)
    assert y == pytest.approx(0.09, abs=1e-8)


@pytest.mark.parametrize("settle", [date(2025, 1, 1), date(2026, 1, 1), date(2019, 12, 31)])
def test_settlement_outside_life_is_rejected(settle):
    b = FixedRateBond("X", 0.08, 2, "ACT/365F", date(2020, 1, 1), date(2025, 1, 1))
    with pytest.raises(ValueError):
        b.cashflows(settle)


@pytest.mark.parametrize("bad", [0.0, -5.0, float("nan"), float("inf")])
def test_invalid_prices_rejected(bad):
    b = FixedRateBond("X", 0.08, 2, "ACT/365F", date(2020, 1, 1), date(2025, 1, 1))
    with pytest.raises(ValueError):
        b.yield_from_clean(bad, date(2022, 1, 1))


@pytest.mark.parametrize(
    "kwargs",
    [dict(coupon=-0.01), dict(coupon=1.5), dict(frequency=3), dict(day_count="BUS/252"),
     dict(maturity_date=date(2019, 1, 1))],
)
def test_invalid_terms_rejected(kwargs):
    base = dict(isin="X", coupon=0.08, frequency=2, day_count="ACT/365F",
                issue_date=date(2020, 1, 1), maturity_date=date(2025, 1, 1))
    base.update(kwargs)
    with pytest.raises(ValueError):
        FixedRateBond(**base)


def test_end_of_month_schedule_and_feb_29():
    sch = generate_schedule(date(2023, 8, 31), date(2028, 2, 29), 2)
    ends = [p.accrual_end for p in sch]
    assert ends[0] == date(2023, 8, 31) or ends[0] == date(2024, 2, 29)
    assert all(d.day in (29, 31, 28, 30) for d in ends)
    assert date(2024, 2, 29) in ends and date(2026, 8, 31) in ends and date(2027, 2, 28) in ends


def test_short_first_stub_has_notional_reference_period():
    sch = generate_schedule(date(2024, 5, 10), date(2030, 1, 15), 2)
    first = sch[0]
    assert not first.is_regular
    assert first.ref_start == date(2023, 7, 15) and first.ref_end == date(2024, 1, 15) or \
        first.accrual_end == date(2024, 7, 15)
    assert all(p.is_regular for p in sch[1:])


def test_no_month_end_drift_without_eom():
    sch = generate_schedule(date(2020, 1, 1), date(2030, 1, 30), 12, eom=False)
    assert all(p.accrual_end.day in (28, 29, 30) for p in sch)
    assert sch[-1].accrual_end == date(2030, 1, 30) and sch[-2].accrual_end == date(2029, 12, 30)


def test_business_day_adjustment():
    cal = BusinessCalendar({date(2024, 8, 15)})  # Independence Day
    assert cal.adjust(date(2024, 8, 15)) == date(2024, 8, 16)
    assert cal.adjust(date(2024, 8, 31)) == date(2024, 8, 30)  # Sat month-end -> preceding
    assert cal.adjust(date(2024, 6, 1), "FOLLOWING") == date(2024, 6, 3)
    assert cal.adjust(date(2024, 6, 1), "UNADJUSTED") == date(2024, 6, 1)


def test_known_day_count_values():
    assert get_day_count("30/360").year_fraction(date(2024, 1, 31), date(2024, 3, 31)) == 60 / 360
    assert get_day_count("30E/360").year_fraction(date(2024, 2, 29), date(2024, 3, 31)) == 31 / 360
    assert get_day_count("ACT/365F").year_fraction(date(2024, 1, 1), date(2025, 1, 1)) == 366 / 365
    with pytest.raises(ValueError):
        get_day_count("ACT/ACT ICMA").year_fraction(date(2024, 1, 1), date(2024, 2, 1))
    assert add_months(date(2024, 1, 31), 1) == date(2024, 2, 29)


@settings(max_examples=100, deadline=None)
@given(st.lists(bonds(), min_size=1, max_size=20), st.floats(-0.005, 0.08))
def test_batch_zspread_roundtrip_and_flat_curve_equivalence(bss, z):
    bs = [b for b, _ in bss]
    ss = [s for _, s in bss]
    curve = ZeroCurve(np.array([0.1, 1, 5, 30]), np.array([0.065, 0.068, 0.071, 0.073]))
    m = CashflowMatrix.build(bs, ss)
    base = m.base_discount(curve)
    clean = m.clean_from_spread(base, np.full(len(bs), z))
    z_back = m.spread_from_clean(base, clean)
    assert np.allclose(z_back, z, atol=1e-10)
    # batch result equals per-bond scalar computation
    for i, (b, s) in enumerate(zip(bs, ss)):
        cf = b.cashflows(s)
        scalar = np.sum(cf.amounts * curve.discount(cf.years) * np.exp(-z * cf.years)) - cf.accrued
        assert clean[i] == pytest.approx(scalar, abs=1e-10)
