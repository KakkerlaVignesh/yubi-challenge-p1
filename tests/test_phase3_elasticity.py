"""Phase 3 tests: price elasticity of demand, yield linkage, clearing CI, and degenerate cases."""

from datetime import date
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest

from yubi_bonds.calendars import BusinessDayConvention
from yubi_bonds.daycount import DayCountConvention
from yubi_bonds.elasticity import analyze_demand_elasticity, load_order_book_csv
from yubi_bonds.exceptions import DegenerateBookError
from yubi_bonds.instruments import Bond
from yubi_bonds.schedule import Frequency

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "yubi_bonds" / "data"


def _demo_bond() -> Bond:
    return Bond(
        bond_id="YUBI-NCD-2030",
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.0825"),
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_ACT_ICMA,
        business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
        calendar="NSE_RBI",
        issue_date=date(2025, 6, 15),
        maturity_date=date(2030, 6, 15),
    )


class TestElasticity:
    def test_constant_elasticity_synthetic_recovery(self) -> None:
        # Q(P) = A * P^(-e) with known e = 2.5 -> E_p = -2.5
        e_true = 2.5
        prices = np.linspace(95.0, 105.0, 15)
        cum_q = 1e12 * (prices ** (-e_true))
        res = analyze_demand_elasticity(prices, cum_q, is_cumulative=True, target_raise=1e12 * (100.0 ** (-e_true)))
        assert res.point_elasticity is not None
        assert res.elasticity_ci is not None
        assert abs(res.point_elasticity - (-e_true)) < 1e-10
        assert res.elasticity_ci[0] <= -e_true <= res.elasticity_ci[1]

    def test_linear_demand_proceeds_optimum_at_unit_elasticity(self) -> None:
        # Q(P) = 2000 - 10 * P -> revenue P*Q(P) peaks at P = 100, where E_p = -1.0
        prices = np.linspace(60.0, 140.0, 17)
        cum_q = 2000.0 - 10.0 * prices
        res = analyze_demand_elasticity(prices, cum_q, is_cumulative=True)
        assert abs(res.revenue_optimal_price - 100.0) < 1e-9
        assert abs(res.revenue_optimal_proceeds - 100000.0) < 1e-9
        assert res.elasticity_at_optimal is not None
        assert abs(abs(res.elasticity_at_optimal) - 1.0) < 1e-9

    def test_yield_elasticity_and_bootstrap_clearing_ci(self) -> None:
        prices, qtys, is_cum = load_order_book_csv(DATA_DIR / "sample_order_book.csv")
        bond = _demo_bond()
        res = analyze_demand_elasticity(
            prices,
            qtys,
            is_cumulative=is_cum,
            target_raise=3000.0,
            bond=bond,
            settlement_date=date(2026, 12, 10),
        )
        assert res.point_elasticity is not None and res.point_elasticity < 0
        assert res.yield_elasticity is not None and res.yield_elasticity > 0
        assert res.clearing_price is not None
        assert res.clearing_yield is not None
        assert res.clearing_ci is not None
        assert res.clearing_ci[0] <= res.clearing_price <= res.clearing_ci[1]

    def test_non_monotone_isotonic_fallback(self) -> None:
        prices = [98.0, 99.0, 100.0, 101.0, 102.0]
        noisy_cum_q = [500.0, 520.0, 400.0, 350.0, 200.0]  # non-monotone jump at 99
        res = analyze_demand_elasticity(prices, noisy_cum_q, is_cumulative=True)
        assert res.isotonic_applied is True
        # Ladder is descending in price -> cumulative quantity must be non-decreasing
        cum_vals = [pt.cumulative_quantity for pt in res.ladder]
        assert all(cum_vals[i] <= cum_vals[i + 1] + 1e-12 for i in range(len(cum_vals) - 1))

    def test_degenerate_cases(self) -> None:
        # Single price point
        res_single = analyze_demand_elasticity([100.0], [500.0], target_raise=400.0)
        assert res_single.is_degenerate is True
        assert res_single.degenerate_reason == "single_price_point"
        assert res_single.clearing_price == 100.0

        # Flat cumulative demand
        res_flat = analyze_demand_elasticity([98.0, 100.0, 102.0], [500.0, 500.0, 500.0], is_cumulative=True)
        assert res_flat.is_degenerate is True
        assert res_flat.degenerate_reason == "flat_demand"
        assert res_flat.point_elasticity == 0.0

        # Zero quantity
        with pytest.raises(DegenerateBookError):
            analyze_demand_elasticity([99.0, 100.0], [0.0, 0.0])
