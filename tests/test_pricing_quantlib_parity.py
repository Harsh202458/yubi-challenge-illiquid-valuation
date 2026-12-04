"""Exact numerical parity against QuantLib (used ONLY as a test oracle)."""

from datetime import date, timedelta

import pytest
from hypothesis import given
from hypothesis import strategies as st

from illiquid_valuation.pricing import FixedRateBond, get_day_count

ql = pytest.importorskip("QuantLib")

QL_DC = {
    "ACT/365F": lambda: ql.Actual365Fixed(),
    "ACT/360": lambda: ql.Actual360(),
    "30/360": lambda: ql.Thirty360(ql.Thirty360.BondBasis),
    "30E/360": lambda: ql.Thirty360(ql.Thirty360.European),
    "ACT/ACT ICMA": lambda: ql.ActualActual(ql.ActualActual.ISMA),
}
QL_FREQ = {1: ql.Annual, 2: ql.Semiannual, 4: ql.Quarterly, 12: ql.Monthly}


def qd(d: date):
    return ql.Date(d.day, d.month, d.year)


def ql_bond(b: FixedRateBond):
    sched = ql.Schedule(
        qd(b.issue_date), qd(b.maturity_date), ql.Period(QL_FREQ[b.frequency]),
        ql.NullCalendar(), ql.Unadjusted, ql.Unadjusted, ql.DateGeneration.Backward, b.eom,
    )
    return ql.FixedRateBond(0, b.face, sched, [b.coupon], QL_DC[b.day_count]())


dates = st.dates(min_value=date(2000, 1, 1), max_value=date(2035, 12, 31))


@st.composite
def bond_and_settle(draw, dcs=tuple(QL_DC)):
    issue = draw(dates)
    tenor_days = draw(st.integers(min_value=40, max_value=365 * 30))
    maturity = issue + timedelta(days=tenor_days)
    freq = draw(st.sampled_from([1, 2, 4, 12]))
    dc = draw(st.sampled_from(dcs))
    coupon = draw(st.floats(min_value=0.0, max_value=0.20)).__round__(6)
    b = FixedRateBond("T", coupon, freq, dc, issue, maturity)
    settle = issue + timedelta(days=draw(st.integers(0, tenor_days - 1)))
    return b, settle


@given(bond_and_settle(), st.floats(min_value=-0.02, max_value=0.35))
def test_clean_price_and_accrued_match_quantlib(bs, y):
    b, settle = bs
    qb = ql_bond(b)
    # Schedules must agree date-for-date first.
    coupons = [ql.as_coupon(c) for c in qb.cashflows()[:-1]]  # last cf = redemption
    pyd = lambda d: date(d.year(), d.month(), d.dayOfMonth())  # noqa: E731
    assert [(p.accrual_start, p.accrual_end) for p in b.periods] == [
        (pyd(c.accrualStartDate()), pyd(c.accrualEndDate())) for c in coupons
    ]
    dc = QL_DC[b.day_count]()
    ql_clean = ql.BondFunctions.cleanPrice(qb, y, dc, ql.Compounded, QL_FREQ[b.frequency], qd(settle))
    ql_acc = qb.accruedAmount(qd(settle))
    assert b.accrued(settle) == pytest.approx(ql_acc, abs=1e-10)
    assert b.clean_price(y, settle) == pytest.approx(ql_clean, abs=1e-9, rel=1e-11)


@given(bond_and_settle(), st.floats(min_value=0.0, max_value=0.30))
def test_yield_roundtrip_matches_quantlib(bs, y):
    b, settle = bs
    clean = b.clean_price(y, settle)
    qb = ql_bond(b)
    dc = QL_DC[b.day_count]()
    ql_y = ql.BondFunctions.bondYield(
        qb, ql.BondPrice(clean, ql.BondPrice.Clean), dc, ql.Compounded,
        QL_FREQ[b.frequency], qd(settle), 1e-14, 500,
    )
    assert b.yield_from_clean(clean, settle) == pytest.approx(ql_y, abs=1e-8)


@given(dates, dates, st.sampled_from(["ACT/365F", "ACT/360", "30/360", "30E/360"]))
def test_day_count_matches_quantlib(d1, d2, name):
    ours = get_day_count(name).year_fraction(d1, d2)
    theirs = QL_DC[name]().yearFraction(qd(d1), qd(d2))
    assert ours == pytest.approx(theirs, abs=1e-14)

