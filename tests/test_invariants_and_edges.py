"""Step 3: Property-based invariant tests (Hypothesis) and adversarial edge cases."""

from datetime import date, timedelta
from decimal import Decimal

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from yubi_bonds.batch import price_batch_scenarios
from yubi_bonds.calendars import BusinessDayConvention, get_nse_rbi_calendar
from yubi_bonds.cashflows import compute_accrued_interest, generate_cashflows, get_settlement_cashflows
from yubi_bonds.daycount import DayCountConvention
from yubi_bonds.elasticity import analyze_demand_elasticity
from yubi_bonds.exceptions import (
    DegenerateBookError,
    InvalidBondError,
    InvalidConventionError,
    InvalidMarketDataError,
    NoSolutionError,
)
from yubi_bonds.instruments import Bond, ZeroCouponBond
from yubi_bonds.pricing import Compounding, PriceType, price_bond
from yubi_bonds.risk import compute_risk_metrics
from yubi_bonds.schedule import Frequency
from yubi_bonds.yields import yield_from_price


@st.composite
def random_plain_bond_and_settle(draw):
    issue_year = draw(st.integers(min_value=2020, max_value=2025))
    issue_month = draw(st.integers(min_value=1, max_value=12))
    issue_day = draw(st.integers(min_value=1, max_value=28))
    issue = date(issue_year, issue_month, issue_day)
    tenor_years = draw(st.integers(min_value=2, max_value=15))
    maturity = date(issue_year + tenor_years, issue_month, issue_day)
    freq = draw(st.sampled_from([Frequency.ANNUAL, Frequency.SEMI_ANNUAL, Frequency.QUARTERLY]))
    dc = draw(
        st.sampled_from(
            [
                DayCountConvention.THIRTY_360_US,
                DayCountConvention.THIRTY_E_360,
                DayCountConvention.ACT_360,
                DayCountConvention.ACT_365F,
                DayCountConvention.ACT_ACT_ISDA,
                DayCountConvention.ACT_ACT_ICMA,
            ]
        )
    )
    bdc = draw(
        st.sampled_from(
            [
                BusinessDayConvention.UNADJUSTED,
                BusinessDayConvention.FOLLOWING,
                BusinessDayConvention.MODIFIED_FOLLOWING,
                BusinessDayConvention.PRECEDING,
            ]
        )
    )
    cpn_bps = draw(st.integers(min_value=100, max_value=1400))
    cpn = Decimal(cpn_bps) / Decimal("10000")
    offset_days = draw(st.integers(min_value=1, max_value=(maturity - issue).days - 2))
    settle = issue + timedelta(days=offset_days)
    bond = Bond(
        bond_id="HYP-BOND",
        face_value=Decimal("100"),
        coupon_rate=cpn,
        frequency=freq,
        day_count=dc,
        business_day_convention=bdc,
        calendar="WEEKEND_ONLY",
        issue_date=issue,
        maturity_date=maturity,
        record_date_days=draw(st.sampled_from([0, 15])),
    )
    return bond, settle


class TestPropertyInvariants:
    @settings(max_examples=40, deadline=None)
    @given(
        data=random_plain_bond_and_settle(),
        y_bps=st.integers(min_value=-200, max_value=2500),
    )
    def test_round_trip_monotonicity_convexity_and_accrued(self, data, y_bps: int) -> None:
        bond, settle = data
        y = Decimal(y_bps) / Decimal("10000")
        res = price_bond(bond, settle, y)
        # Dirty = clean + accrued always (within 28-digit Decimal ULP)
        assert abs(res.dirty_price - (res.clean_price + res.accrued_interest)) < Decimal("1e-24")

        # Round trip yield(price(y)) == y within 1e-10
        solved = yield_from_price(bond, settle, res.clean_price, price_type=PriceType.CLEAN)
        assert abs(solved - y) < Decimal("1e-10")

        # Price strictly decreasing in yield & convexity > 0
        res_hi = price_bond(bond, settle, y + Decimal("0.0050"))
        assert res_hi.dirty_price < res.dirty_price
        rk = compute_risk_metrics(bond, settle, y)
        assert rk.convexity > Decimal(0)
        assert rk.dv01 > Decimal(0)
        assert abs(rk.modified_duration - rk.effective_duration) < Decimal("1e-3")

        # Principal sum == face and no flow <= settle
        all_cfs = generate_cashflows(bond)
        assert sum(cf.principal_amount for cf in all_cfs) == bond.face_value
        future_cfs, acc = get_settlement_cashflows(bond, settle)
        assert all(cf.payment_date > settle for cf in future_cfs)
        if acc.current_period is not None and acc.current_period.coupon_amount > 0:
            assert abs(acc.accrued_interest) <= acc.current_period.coupon_amount + Decimal("1e-12")

        # Decimal vs NumPy parity within 1e-9
        batch_res = price_batch_scenarios([bond], settle, [0.0], base_yields=[float(y)])
        assert abs(batch_res.dirty_prices[0, 0] - float(res.dirty_price)) < 1e-9
        assert abs(batch_res.clean_prices[0, 0] - float(res.clean_price)) < 1e-9

    @settings(max_examples=50, deadline=None)
    @given(d=st.dates(min_value=date(2024, 1, 1), max_value=date(2030, 12, 31)))
    def test_business_day_adjustment_invariants(self, d: date) -> None:
        cal = get_nse_rbi_calendar()
        for bdc in (
            BusinessDayConvention.FOLLOWING,
            BusinessDayConvention.MODIFIED_FOLLOWING,
            BusinessDayConvention.PRECEDING,
            BusinessDayConvention.MODIFIED_PRECEDING,
        ):
            adj = cal.adjust(d, bdc)
            assert cal.is_business_day(adj)
        mod_foll = cal.adjust(d, BusinessDayConvention.MODIFIED_FOLLOWING)
        assert mod_foll.month == d.month

    @settings(max_examples=25, deadline=None)
    @given(e_true=st.floats(min_value=0.3, max_value=5.0, allow_nan=False, allow_infinity=False))
    def test_synthetic_elasticity_recovery(self, e_true: float) -> None:
        prices = np.linspace(92.0, 108.0, 12)
        cum_q = 1e8 * (prices ** (-e_true))
        res = analyze_demand_elasticity(prices, cum_q, is_cumulative=True)
        assert res.point_elasticity is not None
        assert res.elasticity_ci is not None
        assert res.elasticity_ci[0] - 1e-9 <= -e_true <= res.elasticity_ci[1] + 1e-9


class TestAdversarialEdgeCases:
    def test_settlement_on_or_after_maturity_raises(self) -> None:
        bond = Bond(
            bond_id="EDGE-MAT",
            face_value=Decimal("100"),
            coupon_rate=Decimal("0.08"),
            issue_date=date(2025, 1, 15),
            maturity_date=date(2027, 1, 15),
        )
        with pytest.raises(InvalidBondError):
            price_bond(bond, date(2027, 1, 15), Decimal("0.08"))
        with pytest.raises(InvalidBondError):
            price_bond(bond, date(2027, 2, 1), Decimal("0.08"))
        with pytest.raises(InvalidBondError):
            price_bond(bond, date(2024, 12, 31), Decimal("0.08"))

    def test_one_day_to_maturity_and_40_year_and_100pct_yield(self) -> None:
        short_bond = Bond(
            bond_id="1DAY",
            face_value=Decimal("100"),
            coupon_rate=Decimal("0.08"),
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.ACT_365F,
            business_day_convention=BusinessDayConvention.UNADJUSTED,
            calendar="WEEKEND_ONLY",
            issue_date=date(2025, 1, 15),
            maturity_date=date(2026, 1, 15),
            record_date_days=0,
        )
        settle_1d = date(2026, 1, 14)
        for y in (Decimal("-0.05"), Decimal("0.08"), Decimal("1.00")):
            res = price_bond(short_bond, settle_1d, y)
            solved = yield_from_price(short_bond, settle_1d, res.clean_price)
            assert abs(solved - y) < Decimal("1e-10")

        long_bond = Bond(
            bond_id="40YR",
            face_value=Decimal("100"),
            coupon_rate=Decimal("0.075"),
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.THIRTY_360_US,
            business_day_convention=BusinessDayConvention.UNADJUSTED,
            calendar="WEEKEND_ONLY",
            issue_date=date(2025, 1, 15),
            maturity_date=date(2065, 1, 15),
            record_date_days=0,
        )
        res_40 = price_bond(long_bond, date(2026, 7, 15), Decimal("1.00"))
        solved_40 = yield_from_price(long_bond, date(2026, 7, 15), res_40.clean_price)
        assert abs(solved_40 - Decimal("1.00")) < Decimal("1e-10")

    def test_leap_day_maturity_and_zero_coupon_and_malformed_inputs(self) -> None:
        leap_bond = Bond(
            bond_id="LEAP-2032",
            face_value=Decimal("100"),
            coupon_rate=Decimal("0.07"),
            frequency=Frequency.ANNUAL,
            day_count=DayCountConvention.ACT_ACT_ISDA,
            business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
            calendar="WEEKEND_ONLY",
            issue_date=date(2024, 2, 29),
            maturity_date=date(2032, 2, 29),
        )
        res = price_bond(leap_bond, date(2028, 2, 29), Decimal("0.07"))
        assert abs(yield_from_price(leap_bond, date(2028, 2, 29), res.clean_price) - Decimal("0.07")) < Decimal("1e-10")

        zcb = ZeroCouponBond(
            bond_id="ZCB-EDGE",
            face_value=Decimal("100"),
            issue_date=date(2025, 1, 1),
            maturity_date=date(2030, 1, 1),
        )
        z_res = price_bond(zcb, date(2026, 1, 1), Decimal("0.09"))
        assert z_res.accrued_interest == Decimal(0)
        assert abs(yield_from_price(zcb, date(2026, 1, 1), z_res.clean_price) - Decimal("0.09")) < Decimal("1e-10")

        with pytest.raises(InvalidConventionError):
            Bond(
                face_value=Decimal("100"),
                coupon_rate=Decimal("0.07"),
                day_count="BOGUS_DC",
                issue_date=date(2025, 1, 1),
                maturity_date=date(2027, 1, 1),
            )
        with pytest.raises(InvalidMarketDataError):
            analyze_demand_elasticity([-10.0, 100.0], [100.0, 50.0])
        with pytest.raises(DegenerateBookError):
            analyze_demand_elasticity([100.0, 101.0], [0.0, 0.0])
        with pytest.raises(NoSolutionError):
            yield_from_price(zcb, date(2026, 1, 1), Decimal("-1"))
