"""Phase 2 tests: pricing, yield solvers, XIRR, YTC/YTP/YTW, ZeroCurve, Z-spread, and risk."""

from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

from yubi_bonds.calendars import BusinessDayConvention
from yubi_bonds.daycount import DayCountConvention
from yubi_bonds.exceptions import NoSolutionError
from yubi_bonds.instruments import Bond, CallableBond, OptionEntry, PuttableBond, ZeroCouponBond
from yubi_bonds.pricing import Compounding, PriceType, price_bond
from yubi_bonds.risk import compute_risk_metrics, key_rate_durations
from yubi_bonds.schedule import Frequency
from yubi_bonds.yields import (
    InterpolationMethod,
    ZeroCurve,
    price_on_curve,
    xirr_act_365,
    yield_from_price,
    yield_to_worst,
    z_spread,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "yubi_bonds" / "data"


def _sample_bond(**overrides) -> Bond:
    defaults = dict(
        bond_id="GSEC-2030",
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.075"),
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.THIRTY_360_US,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
        calendar="WEEKEND_ONLY",
        issue_date=date(2025, 1, 15),
        maturity_date=date(2030, 1, 15),
        record_date_days=0,
    )
    defaults.update(overrides)
    return Bond(**defaults)


class TestPricingAndYields:
    @pytest.mark.parametrize(
        "compounding",
        [
            Compounding.PERIODIC,
            Compounding.ANNUAL_EFFECTIVE,
            Compounding.SIMPLE,
            Compounding.CONTINUOUS,
        ],
    )
    @pytest.mark.parametrize("y", [Decimal("-0.02"), Decimal("0.0"), Decimal("0.075"), Decimal("0.25")])
    def test_round_trip_all_compounding(self, compounding: Compounding, y: Decimal) -> None:
        bond = _sample_bond()
        settle = date(2026, 4, 10)
        res = price_bond(bond, settle, y, compounding=compounding)
        assert abs(res.dirty_price - (res.clean_price + res.accrued_interest)) < Decimal("1e-24")
        solved = yield_from_price(bond, settle, res.clean_price, compounding=compounding)
        assert abs(solved - y) < Decimal("1e-11")

    def test_par_bond_on_coupon_date(self) -> None:
        for dc in (
            DayCountConvention.THIRTY_360_US,
            DayCountConvention.THIRTY_E_360,
            DayCountConvention.ACT_ACT_ICMA,
        ):
            bond = _sample_bond(day_count=dc, coupon_rate=Decimal("0.08"))
            res = price_bond(bond, date(2026, 7, 15), Decimal("0.08"))
            assert res.accrued_interest == Decimal(0)
            assert abs(res.clean_price - Decimal("100")) < Decimal("1e-12")

    def test_impossible_prices_raise_no_solution(self) -> None:
        bond = _sample_bond()
        with pytest.raises(NoSolutionError):
            yield_from_price(bond, date(2026, 3, 10), Decimal("-5"))
        with pytest.raises(NoSolutionError):
            yield_from_price(bond, date(2026, 3, 10), Decimal("0"), price_type=PriceType.DIRTY)

    def test_xirr_act_365_round_trip(self) -> None:
        bond = _sample_bond(day_count=DayCountConvention.ACT_365F)
        settle = date(2026, 5, 1)
        px = Decimal("98.45")
        r = xirr_act_365(bond, settle, px)
        # Re-verify PV under ACT/365F XIRR
        res = price_bond(bond, settle, px)  # unused; check direct DCF
        from yubi_bonds.cashflows import get_settlement_cashflows

        flows, acc = get_settlement_cashflows(bond, settle)
        pv = sum(
            cf.total_amount * ((Decimal(1) + r) ** (-Decimal((cf.payment_date - settle).days) / Decimal(365)))
            for cf in flows
        )
        assert abs(pv - (px + acc.accrued_interest)) < Decimal("1e-10")

    def test_ytc_ytp_ytw_callable_and_puttable(self) -> None:
        call_bond = CallableBond(
            bond_id="CALL-9",
            face_value=Decimal("100"),
            coupon_rate=Decimal("0.09"),
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.THIRTY_360_US,
            business_day_convention=BusinessDayConvention.UNADJUSTED,
            calendar="WEEKEND_ONLY",
            issue_date=date(2025, 1, 15),
            maturity_date=date(2030, 1, 15),
            record_date_days=0,
            call_schedule=(
                OptionEntry(exercise_date=date(2027, 1, 15), price=Decimal("101")),
                OptionEntry(exercise_date=date(2028, 1, 15), price=Decimal("100")),
            ),
        )
        # Trading at a high premium (106): call yield < YTM so YTW == YTC
        summary = yield_to_worst(call_bond, date(2026, 1, 15), Decimal("106"))
        assert summary.ytc is not None
        assert summary.ytc < summary.ytm
        assert summary.ytw == summary.ytc

        put_bond = PuttableBond(
            bond_id="PUT-7",
            face_value=Decimal("100"),
            coupon_rate=Decimal("0.07"),
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.THIRTY_360_US,
            business_day_convention=BusinessDayConvention.UNADJUSTED,
            calendar="WEEKEND_ONLY",
            issue_date=date(2025, 1, 15),
            maturity_date=date(2030, 1, 15),
            record_date_days=0,
            put_schedule=(OptionEntry(exercise_date=date(2027, 7, 15), price=Decimal("100")),),
        )
        put_summary = yield_to_worst(put_bond, date(2026, 1, 15), Decimal("95"))
        assert put_summary.ytp is not None
        assert put_summary.ytp > put_summary.ytm


class TestCurveAndRisk:
    @pytest.mark.parametrize(
        "interp",
        [InterpolationMethod.LINEAR_ZERO, InterpolationMethod.LOG_LINEAR_DF],
    )
    def test_curve_pricing_and_z_spread_round_trip(self, interp: InterpolationMethod) -> None:
        curve = ZeroCurve.from_csv(DATA_DIR / "gsec_curve.csv", interpolation=interp)
        bond = _sample_bond()
        settle = date(2026, 4, 15)
        spread_bps = Decimal("145")
        priced = price_on_curve(bond, settle, curve, credit_spread_bps=spread_bps)
        solved_spread = z_spread(bond, settle, priced.clean_price, curve)
        assert abs(solved_spread * Decimal("10000") - spread_bps) < Decimal("1e-8")

    def test_analytic_vs_finite_diff_duration_convexity_and_krd_sum(self) -> None:
        bond = _sample_bond()
        settle = date(2026, 4, 15)
        risk = compute_risk_metrics(bond, settle, Decimal("0.072"))
        assert risk.macaulay_duration > risk.modified_duration > Decimal(0)
        assert abs(risk.modified_duration - risk.effective_duration) < Decimal("1e-4")
        assert abs(risk.convexity - risk.effective_convexity) < Decimal("1e-3")
        assert risk.convexity > Decimal(0)
        assert abs(risk.dv01 - risk.modified_duration * risk.dirty_price * Decimal("0.0001")) < Decimal("1e-10")

        # Key-rate durations must sum to parallel curve effective duration
        curve = ZeroCurve.from_csv(DATA_DIR / "gsec_curve.csv")
        krds = key_rate_durations(bond, settle, curve)
        bump = Decimal("0.0001")
        c_up = ZeroCurve(tenors=curve.tenors, zero_rates=tuple(r + bump for r in curve.zero_rates))
        c_dn = ZeroCurve(tenors=curve.tenors, zero_rates=tuple(r - bump for r in curve.zero_rates))
        p0 = price_on_curve(bond, settle, curve).dirty_price
        p_up = price_on_curve(bond, settle, c_up).dirty_price
        p_dn = price_on_curve(bond, settle, c_dn).dirty_price
        parallel_dur = (p_dn - p_up) / (Decimal(2) * p0 * bump)
        assert abs(sum(krds.values()) - parallel_dur) < Decimal("1e-4")

    def test_zero_coupon_duration_approx_maturity(self) -> None:
        zcb = ZeroCouponBond(
            bond_id="ZCB",
            face_value=Decimal("100"),
            day_count=DayCountConvention.ACT_365F,
            business_day_convention=BusinessDayConvention.UNADJUSTED,
            calendar="WEEKEND_ONLY",
            issue_date=date(2025, 1, 1),
            maturity_date=date(2030, 1, 1),
        )
        risk = compute_risk_metrics(
            zcb, date(2025, 1, 1), Decimal("0.07"), compounding=Compounding.CONTINUOUS
        )
        expected_t = Decimal((date(2030, 1, 1) - date(2025, 1, 1)).days) / Decimal(365)
        assert abs(risk.macaulay_duration - expected_t) < Decimal("1e-10")
        assert abs(risk.modified_duration - expected_t) < Decimal("1e-10")
