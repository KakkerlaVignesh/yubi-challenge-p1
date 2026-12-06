"""Phase 4 tests: vectorized NumPy batch pricing, Decimal parity (1e-9), determinism, sharding."""

from datetime import date
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest

from yubi_bonds.batch import price_batch_on_curve, price_batch_scenarios
from yubi_bonds.calendars import BusinessDayConvention
from yubi_bonds.daycount import DayCountConvention
from yubi_bonds.instruments import AmortizingBond, AmortizationEntry, Bond, StepUpBond, StepUpCoupon, ZeroCouponBond
from yubi_bonds.pricing import Compounding, price_bond
from yubi_bonds.schedule import Frequency
from yubi_bonds.yields import InterpolationMethod, ZeroCurve, price_on_curve

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "yubi_bonds" / "data"


def _mixed_portfolio() -> list[Bond]:
    return [
        Bond(
            bond_id="FIXED-1",
            face_value=Decimal("100"),
            coupon_rate=Decimal("0.075"),
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.ACT_ACT_ICMA,
            issue_date=date(2024, 6, 15),
            maturity_date=date(2031, 6, 15),
        ),
        ZeroCouponBond(
            bond_id="ZERO-1",
            face_value=Decimal("100"),
            day_count=DayCountConvention.ACT_365F,
            issue_date=date(2024, 1, 10),
            maturity_date=date(2029, 1, 10),
        ),
        StepUpBond(
            bond_id="STEP-1",
            face_value=Decimal("100"),
            coupon_rate=Decimal("0.06"),
            frequency=Frequency.ANNUAL,
            day_count=DayCountConvention.THIRTY_360_US,
            issue_date=date(2024, 3, 1),
            maturity_date=date(2030, 3, 1),
            step_up_schedule=(
                StepUpCoupon(effective_date=date(2027, 3, 1), coupon_rate=Decimal("0.085")),
            ),
        ),
        AmortizingBond(
            bond_id="AMORT-1",
            face_value=Decimal("100"),
            coupon_rate=Decimal("0.08"),
            frequency=Frequency.ANNUAL,
            day_count=DayCountConvention.ACT_365F,
            business_day_convention=BusinessDayConvention.UNADJUSTED,
            calendar="WEEKEND_ONLY",
            issue_date=date(2025, 1, 15),
            maturity_date=date(2028, 1, 15),
            amortization_schedule=(
                AmortizationEntry(payment_date=date(2027, 1, 15), principal_amount=Decimal("50")),
                AmortizationEntry(payment_date=date(2028, 1, 15), principal_amount=Decimal("50")),
            ),
        ),
    ]


class TestBatchPricing:
    @pytest.mark.parametrize(
        "compounding",
        [
            Compounding.PERIODIC,
            Compounding.ANNUAL_EFFECTIVE,
            Compounding.SIMPLE,
            Compounding.CONTINUOUS,
        ],
    )
    def test_decimal_vs_numpy_parity(self, compounding: Compounding) -> None:
        bonds = _mixed_portfolio()
        settle = date(2026, 12, 10)
        base_yields = [0.07, 0.068, 0.075, 0.082]
        shocks = [-0.01, 0.0, 0.015]
        batch_res = price_batch_scenarios(
            bonds, settle, shocks, base_yields=base_yields, compounding=compounding
        )

        for i, bond in enumerate(bonds):
            for j, shock in enumerate(shocks):
                y_dec = Decimal(str(base_yields[i])) + Decimal(str(shock))
                exact = price_bond(bond, settle, y_dec, compounding=compounding)
                assert abs(batch_res.dirty_prices[i, j] - float(exact.dirty_price)) < 1e-9
                assert abs(batch_res.clean_prices[i, j] - float(exact.clean_price)) < 1e-9

    @pytest.mark.parametrize(
        "interp",
        [InterpolationMethod.LINEAR_ZERO, InterpolationMethod.LOG_LINEAR_DF],
    )
    def test_curve_batch_parity(self, interp: InterpolationMethod) -> None:
        curve = ZeroCurve.from_csv(DATA_DIR / "gsec_curve.csv", interpolation=interp)
        bonds = _mixed_portfolio()
        settle = date(2026, 12, 10)
        shifts = [0.0, 0.005]
        res = price_batch_on_curve(bonds, settle, curve, shifts)
        for i, bond in enumerate(bonds):
            for j, s in enumerate(shifts):
                exact = price_on_curve(
                    bond, settle, curve, credit_spread_bps=Decimal(str(s * 10000))
                )
                assert abs(res.dirty_prices[i, j] - float(exact.dirty_price)) < 1e-9
                assert abs(res.clean_prices[i, j] - float(exact.clean_price)) < 1e-9

    def test_determinism_and_order_invariance_and_sharding(self) -> None:
        bonds = _mixed_portfolio()
        settle = date(2026, 12, 10)
        shocks = [-0.005, 0.0, 0.005]
        r1 = price_batch_scenarios(bonds, settle, shocks)
        r2 = price_batch_scenarios(bonds, settle, shocks)
        assert r1.dirty_prices.tobytes() == r2.dirty_prices.tobytes()
        assert r1.clean_prices.tobytes() == r2.clean_prices.tobytes()

        # Shuffled order produces exact same per-bond results
        perm = [2, 0, 3, 1]
        shuffled = [bonds[k] for k in perm]
        r_shuf = price_batch_scenarios(shuffled, settle, shocks)
        for new_i, old_i in enumerate(perm):
            assert np.allclose(r_shuf.dirty_prices[new_i], r1.dirty_prices[old_i], atol=1e-12)

        # Multiprocessing sharding matches single-process byte-for-byte
        r_mp = price_batch_scenarios(bonds, settle, shocks, workers=2)
        assert np.allclose(r_mp.dirty_prices, r1.dirty_prices, atol=1e-13)
        assert r_mp.dirty_prices.tobytes() == r1.dirty_prices.tobytes()
