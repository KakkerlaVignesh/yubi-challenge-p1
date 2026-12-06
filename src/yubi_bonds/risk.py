"""Analytic and finite-difference bond risk metrics: duration, convexity, DV01, and KRDs."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from yubi_bonds.calendars import HolidayCalendar
from yubi_bonds.cashflows import get_settlement_cashflows
from yubi_bonds.exceptions import InvalidMarketDataError
from yubi_bonds.instruments import Bond
from yubi_bonds.pricing import (
    Compounding,
    compute_flow_times,
    price_bond,
    price_from_timed_flows,
    resolve_compounding_frequency,
)
from yubi_bonds.yields import ZeroCurve, price_on_curve


@dataclass(frozen=True)
class RiskMetrics:
    """Analytic and finite-difference risk sensitivities."""

    dirty_price: Decimal
    clean_price: Decimal
    macaulay_duration: Decimal
    modified_duration: Decimal
    effective_duration: Decimal
    convexity: Decimal
    effective_convexity: Decimal
    dv01: Decimal


def compute_risk_metrics(
    bond: Bond,
    settlement_date: date,
    yield_rate: Decimal | str | float,
    *,
    compounding: Compounding = Compounding.PERIODIC,
    compounding_frequency: int | None = None,
    bump: Decimal = Decimal("0.0001"),
    extra_calendars: dict[str, HolidayCalendar] | None = None,
) -> RiskMetrics:
    """Compute Macaulay, modified, effective duration, convexity, and DV01."""
    y = yield_rate if isinstance(yield_rate, Decimal) else Decimal(str(yield_rate))
    freq = resolve_compounding_frequency(bond, compounding_frequency)
    flows, accrued_res = get_settlement_cashflows(
        bond, settlement_date, extra_calendars=extra_calendars
    )
    _, timed_flows = compute_flow_times(bond, settlement_date, flows, accrued_res, freq)

    dirty, dp_dy, d2p_dy2, discounted = price_from_timed_flows(
        timed_flows, y, freq, compounding
    )
    clean = dirty - accrued_res.accrued_interest

    # Macaulay duration: sum(T_k * PV_k) / DirtyPrice
    weighted_t = sum((df.time_years * df.present_value for df in discounted), Decimal(0))
    mac_dur = weighted_t / dirty
    mod_dur = -dp_dy / dirty
    conv = d2p_dy2 / dirty
    dv01 = -dp_dy * Decimal("0.0001")

    p_up = price_bond(
        bond,
        settlement_date,
        y + bump,
        compounding=compounding,
        compounding_frequency=compounding_frequency,
        extra_calendars=extra_calendars,
    ).dirty_price
    p_dn = price_bond(
        bond,
        settlement_date,
        y - bump,
        compounding=compounding,
        compounding_frequency=compounding_frequency,
        extra_calendars=extra_calendars,
    ).dirty_price
    eff_dur = (p_dn - p_up) / (Decimal(2) * dirty * bump)
    eff_conv = (p_dn + p_up - Decimal(2) * dirty) / (dirty * bump * bump)

    return RiskMetrics(
        dirty_price=dirty,
        clean_price=clean,
        macaulay_duration=mac_dur,
        modified_duration=mod_dur,
        effective_duration=eff_dur,
        convexity=conv,
        effective_convexity=eff_conv,
        dv01=dv01,
    )


def _tent_shift_curve(
    curve: ZeroCurve,
    key_tenors: tuple[Decimal, ...],
    key_index: int,
    shift: Decimal,
) -> ZeroCurve:
    """Build a bumped ZeroCurve using a piecewise-linear triangular tent weight around key_index."""
    target_t = key_tenors[key_index]
    left_t = key_tenors[key_index - 1] if key_index > 0 else None
    right_t = key_tenors[key_index + 1] if key_index < len(key_tenors) - 1 else None

    # Ensure every key tenor is represented on the curve grid so triangular interpolation is exact
    grid_tenors = tuple(sorted(set(curve.tenors) | set(key_tenors)))
    bumped_rates: list[Decimal] = []
    for t in grid_tenors:
        base_r = curve.zero_rate(t)
        if t == target_t:
            weight = Decimal(1)
        elif left_t is None and t < target_t:
            weight = Decimal(1)
        elif right_t is None and t > target_t:
            weight = Decimal(1)
        elif left_t is not None and left_t < t < target_t:
            weight = (t - left_t) / (target_t - left_t)
        elif right_t is not None and target_t < t < right_t:
            weight = (right_t - t) / (right_t - target_t)
        else:
            weight = Decimal(0)
        bumped_rates.append(base_r + shift * weight)

    return ZeroCurve(
        tenors=grid_tenors,
        zero_rates=tuple(bumped_rates),
        interpolation=curve.interpolation,
        compounding=curve.compounding,
    )


def key_rate_durations(
    bond: Bond,
    settlement_date: date,
    curve: ZeroCurve,
    *,
    key_tenors: tuple[Decimal, ...] | None = None,
    credit_spread_bps: Decimal = Decimal(0),
    bump: Decimal = Decimal("0.0001"),
    extra_calendars: dict[str, HolidayCalendar] | None = None,
) -> dict[Decimal, Decimal]:
    """Compute key-rate durations via triangular tent shifts at each key tenor."""
    tenors = key_tenors if key_tenors is not None else curve.tenors
    if len(tenors) == 0:
        raise InvalidMarketDataError("key_tenors cannot be empty")
    if tuple(sorted(set(tenors))) != tenors:
        raise InvalidMarketDataError("key_tenors must be strictly increasing")

    p0 = price_on_curve(
        bond,
        settlement_date,
        curve,
        credit_spread_bps=credit_spread_bps,
        extra_calendars=extra_calendars,
    ).dirty_price

    krds: dict[Decimal, Decimal] = {}
    for idx, t_key in enumerate(tenors):
        c_up = _tent_shift_curve(curve, tenors, idx, bump)
        c_dn = _tent_shift_curve(curve, tenors, idx, -bump)
        p_up = price_on_curve(
            bond,
            settlement_date,
            c_up,
            credit_spread_bps=credit_spread_bps,
            extra_calendars=extra_calendars,
        ).dirty_price
        p_dn = price_on_curve(
            bond,
            settlement_date,
            c_dn,
            credit_spread_bps=credit_spread_bps,
            extra_calendars=extra_calendars,
        ).dirty_price
        krds[t_key] = (p_dn - p_up) / (Decimal(2) * p0 * bump)
    return krds
