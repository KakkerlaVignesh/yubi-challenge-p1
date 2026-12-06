"""Phase 1 tests: day-count conventions, calendars, schedules, instruments, cashflows."""

from datetime import date
from decimal import Decimal

import pytest

from yubi_bonds.calendars import (
    WEEKEND_ONLY,
    BusinessDayConvention,
    HolidayCalendar,
    get_nse_rbi_calendar,
    resolve_calendar,
)
from yubi_bonds.cashflows import compute_accrued_interest, generate_cashflows, get_settlement_cashflows
from yubi_bonds.daycount import DayCountConvention, year_fraction
from yubi_bonds.exceptions import InvalidBondError, InvalidConventionError, InvalidScheduleError
from yubi_bonds.instruments import (
    AmortizationEntry,
    AmortizingBond,
    Bond,
    CallableBond,
    OptionEntry,
    PuttableBond,
    StepUpBond,
    StepUpCoupon,
    ZeroCouponBond,
)
from yubi_bonds.schedule import Frequency, GenerationRule, StubType, generate_schedule


class TestDayCountGolden:
    def test_30_360_us_bond_basis_isda_416f(self) -> None:
        # 2007-02-28 to 2007-03-31: D1=28 != 30 so D2 remains 31 -> 33/360
        assert year_fraction(date(2007, 2, 28), date(2007, 3, 31), "30/360_US") == Decimal(33) / Decimal(360)
        # 2007-01-31 to 2007-03-31: D1=31->30, D2=31->30 -> 60/360
        assert year_fraction(date(2007, 1, 31), date(2007, 3, 31), "30/360_US") == Decimal(60) / Decimal(360)

    def test_30_360_us_eom_feb_rules(self) -> None:
        assert year_fraction(date(2007, 2, 28), date(2007, 3, 31), "30/360_US_EOM") == Decimal(30) / Decimal(360)
        assert year_fraction(date(2024, 2, 29), date(2025, 2, 28), "30/360_US_EOM") == Decimal(1)

    def test_30e_360_eurobond_isda_416g(self) -> None:
        assert year_fraction(date(2007, 2, 28), date(2007, 3, 31), "30E/360") == Decimal(32) / Decimal(360)
        assert year_fraction(date(2007, 2, 28), date(2008, 2, 29), "30E/360") == Decimal(361) / Decimal(360)

    def test_30e_360_isda_416h_termination_rule(self) -> None:
        # Non-termination Feb-28 -> 30
        assert year_fraction(date(2007, 2, 28), date(2007, 3, 31), "30E/360_ISDA") == Decimal(30) / Decimal(360)
        # Termination on leap Feb-29 keeps D2=29
        assert (
            year_fraction(
                date(2007, 3, 31),
                date(2008, 2, 29),
                "30E/360_ISDA",
                termination_date=date(2008, 2, 29),
            )
            == Decimal(329) / Decimal(360)
        )
        # Non-termination on leap Feb-29 adjusts D2=30
        assert (
            year_fraction(
                date(2007, 3, 31),
                date(2008, 2, 29),
                "30E/360_ISDA",
                termination_date=date(2009, 2, 28),
            )
            == Decimal(330) / Decimal(360)
        )

    def test_act_360_and_act_365f(self) -> None:
        assert year_fraction(date(2024, 1, 1), date(2024, 7, 1), "ACT/360") == Decimal(182) / Decimal(360)
        assert year_fraction(date(2024, 1, 1), date(2024, 7, 1), "ACT/365F") == Decimal(182) / Decimal(365)

    def test_act_act_isda_leap_boundary(self) -> None:
        dcf = year_fraction(date(2023, 12, 30), date(2024, 1, 2), "ACT/ACT_ISDA")
        expected = Decimal(2) / Decimal(365) + Decimal(1) / Decimal(366)
        assert dcf == expected
        assert year_fraction(date(2024, 1, 1), date(2025, 1, 1), "ACT/ACT_ISDA") == Decimal(1)

    def test_act_act_icma_regular_short_and_long_stubs(self) -> None:
        # Regular semi-annual period
        dcf_reg = year_fraction(
            date(2024, 1, 15),
            date(2024, 7, 15),
            "ACT/ACT_ICMA",
            ref_start=date(2024, 1, 15),
            ref_end=date(2024, 7, 15),
            frequency=2,
        )
        assert dcf_reg == Decimal("0.5")

        # Short first stub (ICMA Rule 251: 1999-02-01 to 1999-07-01, annual)
        dcf_short = year_fraction(
            date(1999, 2, 1),
            date(1999, 7, 1),
            "ACT/ACT_ICMA",
            ref_start=date(1999, 2, 1),
            ref_end=date(1999, 7, 1),
            frequency=1,
            stub_position="first",
        )
        assert dcf_short == Decimal(150) / Decimal(365)

        # Long first stub semi-annual: 2023-11-15 to 2024-07-15
        dcf_long = year_fraction(
            date(2023, 11, 15),
            date(2024, 7, 15),
            "ACT/ACT_ICMA",
            ref_start=date(2023, 11, 15),
            ref_end=date(2024, 7, 15),
            frequency=2,
            stub_position="first",
        )
        # Notional sub-periods: (2023-07-15..2024-01-15 = 184d), (2024-01-15..2024-07-15 = 182d)
        expected_long = Decimal(61) / Decimal(2 * 184) + Decimal(182) / Decimal(2 * 182)
        assert dcf_long == expected_long

    def test_invalid_daycount_order_raises(self) -> None:
        with pytest.raises(InvalidConventionError):
            year_fraction(date(2025, 2, 1), date(2025, 1, 1), "ACT/365F")


class TestCalendarsAndAdjustment:
    def test_business_day_conventions_month_boundary(self) -> None:
        # 2026-05-30 is Saturday, 2026-05-31 is Sunday
        sat = date(2026, 5, 30)
        assert WEEKEND_ONLY.adjust(sat, BusinessDayConvention.FOLLOWING) == date(2026, 6, 1)
        assert WEEKEND_ONLY.adjust(sat, BusinessDayConvention.MODIFIED_FOLLOWING) == date(2026, 5, 29)
        assert WEEKEND_ONLY.adjust(sat, BusinessDayConvention.PRECEDING) == date(2026, 5, 29)
        # 2026-08-01 is Saturday, 2026-07-31 is Friday -> Modified Preceding crosses back to July so moves to Aug 3
        aug1 = date(2026, 8, 1)
        assert WEEKEND_ONLY.adjust(aug1, BusinessDayConvention.MODIFIED_PRECEDING) == date(2026, 8, 3)
        assert WEEKEND_ONLY.adjust(sat, BusinessDayConvention.UNADJUSTED) == sat

    def test_nse_rbi_calendar_union_and_settlement_lag(self) -> None:
        nse = get_nse_rbi_calendar()
        # 2026-01-26 is Republic Day (Monday)
        assert nse.is_holiday(date(2026, 1, 26))
        # Trade on Friday 2026-01-23 with T+1 -> skips weekend and 2026-01-26 -> 2026-01-27
        assert nse.settlement_date(date(2026, 1, 23), settlement_lag=1) == date(2026, 1, 27)

        custom = HolidayCalendar(name="NY", holidays=frozenset({date(2026, 1, 27)}))
        combined = nse.union(custom)
        assert combined.is_holiday(date(2026, 1, 26))
        assert combined.is_holiday(date(2026, 1, 27))
        assert resolve_calendar("NSE_RBI+WEEKEND_ONLY").is_holiday(date(2026, 1, 26))


class TestSchedules:
    def test_backward_and_forward_stubs(self) -> None:
        short_first = generate_schedule(
            date(2024, 3, 1),
            date(2026, 1, 15),
            Frequency.SEMI_ANNUAL,
            stub_type=StubType.SHORT_FIRST,
            generation_rule=GenerationRule.BACKWARD,
            calendar="WEEKEND_ONLY",
        )
        assert short_first[0].accrual_start == date(2024, 3, 1)
        assert short_first[0].accrual_end == date(2024, 7, 15)
        assert short_first[0].is_stub is True

        long_first = generate_schedule(
            date(2024, 3, 1),
            date(2026, 1, 15),
            Frequency.SEMI_ANNUAL,
            stub_type=StubType.LONG_FIRST,
            generation_rule=GenerationRule.BACKWARD,
            calendar="WEEKEND_ONLY",
        )
        assert long_first[0].accrual_start == date(2024, 3, 1)
        assert long_first[0].accrual_end == date(2025, 1, 15)
        assert len(long_first[0].notional_periods) == 2

        short_last = generate_schedule(
            date(2024, 1, 15),
            date(2025, 10, 1),
            Frequency.SEMI_ANNUAL,
            stub_type=StubType.SHORT_LAST,
            generation_rule=GenerationRule.FORWARD,
            calendar="WEEKEND_ONLY",
        )
        assert short_last[-1].accrual_start == date(2025, 7, 15)
        assert short_last[-1].accrual_end == date(2025, 10, 1)
        assert short_last[-1].is_stub is True

    def test_eom_preservation(self) -> None:
        sched = generate_schedule(
            date(2024, 2, 29),
            date(2025, 8, 31),
            Frequency.SEMI_ANNUAL,
            eom=True,
            calendar="WEEKEND_ONLY",
        )
        assert [p.accrual_end for p in sched] == [
            date(2024, 8, 31),
            date(2025, 2, 28),
            date(2025, 8, 31),
        ]

    def test_exact_stub_none_raises_on_misaligned_dates(self) -> None:
        with pytest.raises(InvalidScheduleError):
            generate_schedule(
                date(2024, 3, 1),
                date(2026, 1, 15),
                Frequency.SEMI_ANNUAL,
                stub_type=StubType.NONE,
            )


class TestInstrumentsAndCashflows:
    def test_instrument_variants_and_validation(self) -> None:
        zcb = ZeroCouponBond(
            bond_id="ZCB-1",
            face_value=Decimal("1000"),
            issue_date=date(2025, 1, 15),
            maturity_date=date(2028, 1, 15),
        )
        assert len(generate_cashflows(zcb)) == 1

        step = StepUpBond(
            bond_id="STEP-1",
            face_value=Decimal("100"),
            coupon_rate=Decimal("0.06"),
            frequency=Frequency.ANNUAL,
            day_count=DayCountConvention.ACT_365F,
            issue_date=date(2025, 1, 15),
            maturity_date=date(2028, 1, 15),
            step_up_schedule=(
                StepUpCoupon(effective_date=date(2026, 1, 15), coupon_rate=Decimal("0.08")),
            ),
        )
        step_cfs = generate_cashflows(step)
        assert step_cfs[0].coupon_rate == Decimal("0.06")
        assert step_cfs[1].coupon_rate == Decimal("0.08")

        amort = AmortizingBond(
            bond_id="AMORT-1",
            face_value=Decimal("100"),
            coupon_rate=Decimal("0.08"),
            frequency=Frequency.ANNUAL,
            day_count=DayCountConvention.THIRTY_360_US,
            issue_date=date(2025, 1, 15),
            maturity_date=date(2027, 1, 15),
            amortization_schedule=(
                AmortizationEntry(payment_date=date(2026, 1, 15), principal_amount=Decimal("40")),
                AmortizationEntry(payment_date=date(2027, 1, 15), principal_amount=Decimal("60")),
            ),
        )
        amort_cfs = generate_cashflows(amort)
        assert amort_cfs[0].outstanding_principal == Decimal("100")
        assert amort_cfs[1].outstanding_principal == Decimal("60")
        assert sum(cf.principal_amount for cf in amort_cfs) == Decimal("100")

        call_b = CallableBond(
            bond_id="CALL-1",
            coupon_rate=Decimal("0.09"),
            issue_date=date(2025, 1, 15),
            maturity_date=date(2030, 1, 15),
            call_schedule=(OptionEntry(exercise_date=date(2028, 1, 15), price=Decimal("102")),),
        )
        put_b = PuttableBond(
            bond_id="PUT-1",
            coupon_rate=Decimal("0.07"),
            issue_date=date(2025, 1, 15),
            maturity_date=date(2030, 1, 15),
            put_schedule=(OptionEntry(exercise_date=date(2027, 1, 15), price=Decimal("100")),),
        )
        assert len(call_b.call_schedule) == 1
        assert len(put_b.put_schedule) == 1

    def test_invalid_bond_raises_invalid_bond_error(self) -> None:
        with pytest.raises(InvalidBondError):
            Bond(
                face_value=Decimal("-100"),
                coupon_rate=Decimal("0.07"),
                issue_date=date(2025, 1, 1),
                maturity_date=date(2028, 1, 1),
            )
        with pytest.raises(InvalidBondError):
            AmortizingBond(
                face_value=Decimal("100"),
                coupon_rate=Decimal("0.08"),
                issue_date=date(2025, 1, 1),
                maturity_date=date(2027, 1, 1),
                amortization_schedule=(
                    AmortizationEntry(payment_date=date(2026, 1, 1), principal_amount=Decimal("30")),
                    AmortizationEntry(payment_date=date(2027, 1, 1), principal_amount=Decimal("60")),
                ),
            )

    def test_accrued_and_ex_coupon_record_date(self) -> None:
        bond = Bond(
            bond_id="NCD-EX",
            face_value=Decimal("100"),
            coupon_rate=Decimal("0.10"),
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.ACT_365F,
            business_day_convention=BusinessDayConvention.UNADJUSTED,
            calendar="WEEKEND_ONLY",
            issue_date=date(2025, 1, 1),
            maturity_date=date(2027, 1, 1),
            record_date_days=15,
        )
        # On coupon date 2026-01-01: accrued == 0, no ex-coupon
        acc_on_cpn = compute_accrued_interest(bond, date(2026, 1, 1))
        assert acc_on_cpn.accrued_interest == Decimal(0)
        assert acc_on_cpn.is_ex_coupon is False

        # Ex-coupon window for 2026-07-01 payment starts 2026-06-16
        flows, acc_ex = get_settlement_cashflows(bond, date(2026, 6, 20))
        assert acc_ex.is_ex_coupon is True
        assert acc_ex.accrued_interest < Decimal(0)
        # Upcoming 2026-07-01 coupon excluded from buyer's flows
        assert all(cf.payment_date != date(2026, 7, 1) for cf in flows)
