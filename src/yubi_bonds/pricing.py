"""Deterministic exact-Decimal bond pricing engine.

Supports dirty and clean pricing across:
- PERIODIC (street convention): DF(t) = (1 + y/f)^(-t), with first period t_0 = w
- ANNUAL_EFFECTIVE: DF(T) = (1 + y)^(-T)
- SIMPLE: DF(T) = 1 / (1 + y * T)
- CONTINUOUS: DF(T) = exp(-y * T)
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from enum import Enum

from yubi_bonds.calendars import HolidayCalendar
from yubi_bonds.cashflows import AccruedInterestResult, CashFlow, get_settlement_cashflows
from yubi_bonds.daycount import DayCountConvention, build_icma_notional_periods, year_fraction
from yubi_bonds.exceptions import InvalidConventionError, NoSolutionError
from yubi_bonds.instruments import Bond
from yubi_bonds.schedule import Frequency


class Compounding(str, Enum):
    """Yield compounding conventions."""

    PERIODIC = "PERIODIC"
    ANNUAL_EFFECTIVE = "ANNUAL_EFFECTIVE"
    SIMPLE = "SIMPLE"
    CONTINUOUS = "CONTINUOUS"


class PriceType(str, Enum):
    """Clean vs dirty price specification."""

    CLEAN = "CLEAN"
    DIRTY = "DIRTY"


@dataclass(frozen=True)
class DiscountedFlow:
    """Single cash flow augmented with period/year exponents and discount factor."""

    cashflow: CashFlow
    time_periods: Decimal
    time_years: Decimal
    discount_factor: Decimal
    present_value: Decimal


@dataclass(frozen=True)
class PriceResult:
    """Exact Decimal bond pricing breakdown."""

    bond_id: str
    settlement_date: date
    yield_rate: Decimal
    compounding: Compounding
    dirty_price: Decimal
    clean_price: Decimal
    accrued_interest: Decimal
    is_ex_coupon: bool
    first_period_fraction: Decimal
    discounted_flows: tuple[DiscountedFlow, ...]


def resolve_compounding_frequency(bond: Bond, compounding_frequency: int | None = None) -> int:
    """Return compounding frequency f (defaulting to bond.frequency, or 2 for zero-coupon)."""
    if compounding_frequency is not None:
        if compounding_frequency <= 0:
            raise InvalidConventionError(
                f"compounding_frequency must be positive, got {compounding_frequency}"
            )
        return compounding_frequency
    if bond.frequency == Frequency.ZERO:
        return 2
    return int(bond.frequency)


def _span_year_fraction(
    bond: Bond,
    start: date,
    end: date,
    freq: int,
) -> Decimal:
    """Compute year fraction for a span (used for zero-coupon and off-cycle principal flows)."""
    if bond.day_count == DayCountConvention.ACT_ACT_ICMA:
        notional = build_icma_notional_periods(
            start, end, freq, stub_position="first", eom=bond.eom
        )
        return year_fraction(
            start,
            end,
            bond.day_count,
            ref_start=start,
            ref_end=end,
            frequency=freq,
            termination_date=bond.maturity_date,
            eom=bond.eom,
            notional_periods=notional,
        )
    return year_fraction(start, end, bond.day_count, termination_date=bond.maturity_date)


def _first_period_w(
    bond: Bond,
    settlement_date: date,
    accrued_res: AccruedInterestResult,
    freq: int,
) -> Decimal:
    """Compute fractional first-period exponent w in coupon-period units."""
    if bond.frequency == Frequency.ZERO:
        t_yr = _span_year_fraction(bond, settlement_date, bond.maturity_date, freq)
        return Decimal(freq) * t_yr
    current = accrued_res.current_period
    if current is None:
        return Decimal(1)
    if not current.is_stub:
        return accrued_res.remaining_fraction
    # Stub period: convert remaining accrual fraction to regular coupon-period units via f * DCF
    if settlement_date >= current.accrual_end:
        return Decimal(0)
    start = max(settlement_date, current.accrual_start)
    rem_dcf = year_fraction(
        start,
        current.accrual_end,
        bond.day_count,
        ref_start=current.accrual_start,
        ref_end=current.accrual_end,
        frequency=freq,
        termination_date=bond.maturity_date,
        stub_position=current.stub_position or "first",
        eom=bond.eom,
        notional_periods=current.notional_periods,
    )
    return Decimal(freq) * rem_dcf


def compute_flow_times(
    bond: Bond,
    settlement_date: date,
    flows: tuple[CashFlow, ...],
    accrued_res: AccruedInterestResult,
    freq: int,
) -> tuple[Decimal, list[tuple[CashFlow, Decimal, Decimal]]]:
    """Compute (time_periods, time_years) for every remaining cash flow."""
    w = _first_period_w(bond, settlement_date, accrued_res, freq)
    if bond.frequency == Frequency.ZERO:
        t_yr = w / Decimal(freq)
        return w, [(flows[0], w, t_yr)]

    current = accrued_res.current_period
    cur_idx = current.period_index if current is not None else 0
    freq_dec = Decimal(freq)

    # Track cumulative periods stepping from current_period through subsequent periods
    period_time_map: dict[int, Decimal] = {cur_idx: w}
    running_t = w
    seen_indices = sorted({cf.period_index for cf in flows if cf.period_index > cur_idx})
    prev_idx = cur_idx
    cf_by_idx = {cf.period_index: cf for cf in flows if cf.accrual_end > cf.accrual_start}
    for idx in seen_indices:
        # Account for any skipped periods if needed
        gap = idx - prev_idx
        if gap > 1:
            running_t += Decimal(gap - 1)
        cf_p = cf_by_idx.get(idx)
        if cf_p is not None and cf_p.is_stub:
            running_t += freq_dec * cf_p.accrual_fraction
        else:
            running_t += Decimal(1)
        period_time_map[idx] = running_t
        prev_idx = idx

    timed: list[tuple[CashFlow, Decimal, Decimal]] = []
    for cf in flows:
        if cf.coupon_amount == 0 and cf.accrual_end < cf.payment_date and cf.period_index not in period_time_map:
            t_yr = _span_year_fraction(bond, settlement_date, cf.payment_date, freq)
            t_per = freq_dec * t_yr
        elif cf.coupon_amount == 0 and cf.accrual_fraction == 0:
            # Off-cycle amortization flow
            t_yr = _span_year_fraction(bond, settlement_date, cf.accrual_end, freq)
            t_per = freq_dec * t_yr
        else:
            t_per = period_time_map[cf.period_index]
            t_yr = t_per / freq_dec
        timed.append((cf, t_per, t_yr))
    return w, timed


def discount_factor_and_derivs(
    yield_rate: Decimal,
    t_periods: Decimal,
    t_years: Decimal,
    freq: int,
    compounding: Compounding,
    *,
    is_single_final_period: bool = False,
    simple_last_period: bool = False,
) -> tuple[Decimal, Decimal, Decimal]:
    """Return (df, d(df)/dy, d2(df)/dy2) in exact Decimal."""
    use_simple = compounding == Compounding.SIMPLE or (
        compounding == Compounding.PERIODIC and simple_last_period and is_single_final_period
    )
    if use_simple:
        denom = Decimal(1) + yield_rate * t_years
        if denom <= 0:
            raise NoSolutionError(f"Simple discounting undefined: 1 + y*T = {denom} <= 0")
        df = Decimal(1) / denom
        d1 = -t_years * (df * df)
        d2 = Decimal(2) * (t_years * t_years) * (df * df * df)
        return df, d1, d2

    if compounding == Compounding.PERIODIC:
        freq_dec = Decimal(freq)
        base = Decimal(1) + yield_rate / freq_dec
        if base <= 0:
            raise NoSolutionError(f"Periodic compounding undefined: 1 + y/f = {base} <= 0")
        df = base ** (-t_periods)
        inv_base = Decimal(1) / base
        d1 = -(t_periods / freq_dec) * df * inv_base
        d2 = (t_periods * (t_periods + Decimal(1)) / (freq_dec * freq_dec)) * df * inv_base * inv_base
        return df, d1, d2

    if compounding == Compounding.ANNUAL_EFFECTIVE:
        base = Decimal(1) + yield_rate
        if base <= 0:
            raise NoSolutionError(f"Annual effective compounding undefined: 1 + y = {base} <= 0")
        df = base ** (-t_years)
        inv_base = Decimal(1) / base
        d1 = -t_years * df * inv_base
        d2 = t_years * (t_years + Decimal(1)) * df * inv_base * inv_base
        return df, d1, d2

    if compounding == Compounding.CONTINUOUS:
        df = (-yield_rate * t_years).exp()
        d1 = -t_years * df
        d2 = (t_years * t_years) * df
        return df, d1, d2

    raise InvalidConventionError(f"Unsupported compounding convention: {compounding}")


def price_from_timed_flows(
    timed_flows: list[tuple[CashFlow, Decimal, Decimal]],
    yield_rate: Decimal,
    freq: int,
    compounding: Compounding,
    *,
    simple_last_period: bool = False,
) -> tuple[Decimal, Decimal, Decimal, list[DiscountedFlow]]:
    """Compute (dirty_price, dP/dy, d2P/dy2, discounted_flows) from timed cash flows."""
    dirty = Decimal(0)
    dp_dy = Decimal(0)
    d2p_dy2 = Decimal(0)
    discounted: list[DiscountedFlow] = []
    is_single_final = len(timed_flows) == 1 and timed_flows[0][1] <= Decimal(1)

    for cf, t_per, t_yr in timed_flows:
        amt = cf.total_amount
        df, d1, d2 = discount_factor_and_derivs(
            yield_rate,
            t_per,
            t_yr,
            freq,
            compounding,
            is_single_final_period=is_single_final,
            simple_last_period=simple_last_period,
        )
        pv = amt * df
        dirty += pv
        dp_dy += amt * d1
        d2p_dy2 += amt * d2
        discounted.append(
            DiscountedFlow(
                cashflow=cf,
                time_periods=t_per,
                time_years=t_yr,
                discount_factor=df,
                present_value=pv,
            )
        )
    return dirty, dp_dy, d2p_dy2, discounted


def price_bond(
    bond: Bond,
    settlement_date: date,
    yield_rate: Decimal | str | float,
    *,
    compounding: Compounding = Compounding.PERIODIC,
    compounding_frequency: int | None = None,
    simple_last_period: bool = False,
    extra_calendars: dict[str, HolidayCalendar] | None = None,
) -> PriceResult:
    """Price a bond (dirty and clean) from yield in exact Decimal arithmetic."""
    y = yield_rate if isinstance(yield_rate, Decimal) else Decimal(str(yield_rate))
    freq = resolve_compounding_frequency(bond, compounding_frequency)
    flows, accrued_res = get_settlement_cashflows(
        bond, settlement_date, extra_calendars=extra_calendars
    )
    w, timed_flows = compute_flow_times(bond, settlement_date, flows, accrued_res, freq)
    dirty, _, _, discounted = price_from_timed_flows(
        timed_flows, y, freq, compounding, simple_last_period=simple_last_period
    )
    clean = dirty - accrued_res.accrued_interest
    return PriceResult(
        bond_id=bond.bond_id,
        settlement_date=settlement_date,
        yield_rate=y,
        compounding=compounding,
        dirty_price=dirty,
        clean_price=clean,
        accrued_interest=accrued_res.accrued_interest,
        is_ex_coupon=accrued_res.is_ex_coupon,
        first_period_fraction=w,
        discounted_flows=tuple(discounted),
    )
