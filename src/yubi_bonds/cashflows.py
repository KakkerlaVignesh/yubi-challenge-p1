"""Cash-flow schedule builder, accrued interest, and ex-coupon / record-date logic.

Rounding policy:
- All intermediate Decimal calculations use Python's 28-digit precision with ROUND_HALF_UP.
- Internal cash flows, accrual fractions, and accrued interest are preserved at full Decimal
  precision to avoid cumulative truncation drift in yield/root-finding solvers.
- Explicit display/settlement rounding (`quantize_money`) rounds to 2 decimal places (or user-specified
  places) with ROUND_HALF_UP.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal, ROUND_HALF_UP
from typing import Literal

from yubi_bonds.calendars import HolidayCalendar, resolve_calendar
from yubi_bonds.daycount import year_fraction
from yubi_bonds.exceptions import InvalidBondError
from yubi_bonds.instruments import Bond
from yubi_bonds.schedule import Frequency, SchedulePeriod, generate_schedule

MONEY_QUANT = Decimal("0.01")


def quantize_money(amount: Decimal, quant: Decimal = MONEY_QUANT) -> Decimal:
    """Round a Decimal monetary amount using ROUND_HALF_UP."""
    return amount.quantize(quant, rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class CashFlow:
    """Single dated cash flow with accrual and principal decomposition."""

    period_index: int
    accrual_start: date
    accrual_end: date
    payment_date: date
    outstanding_principal: Decimal
    coupon_rate: Decimal
    accrual_fraction: Decimal
    coupon_amount: Decimal
    principal_amount: Decimal
    ex_coupon_date: date | None
    is_stub: bool
    stub_position: Literal["first", "last"] | None
    notional_periods: tuple[tuple[date, date], ...]

    @property
    def total_amount(self) -> Decimal:
        """Total cash flow (coupon + principal) on payment_date."""
        return self.coupon_amount + self.principal_amount


@dataclass(frozen=True)
class AccruedInterestResult:
    """Accrued interest calculation result at a settlement date."""

    settlement_date: date
    accrued_interest: Decimal
    is_ex_coupon: bool
    current_period: CashFlow | None
    accrual_fraction_elapsed: Decimal
    period_accrual_fraction: Decimal
    remaining_fraction: Decimal


def _coupon_rate_for_period(bond: Bond, accrual_start: date) -> Decimal:
    """Determine applicable annual coupon rate for a period starting on `accrual_start`."""
    rate = bond.coupon_rate
    for step in bond.step_up_schedule:
        if step.effective_date <= accrual_start:
            rate = step.coupon_rate
        else:
            break
    return rate


def build_schedule(
    bond: Bond,
    extra_calendars: dict[str, HolidayCalendar] | None = None,
) -> tuple[SchedulePeriod, ...]:
    """Generate the bond's coupon/payment schedule."""
    cal = resolve_calendar(bond.calendar, extra_calendars=extra_calendars)
    return generate_schedule(
        issue_date=bond.issue_date,
        maturity_date=bond.maturity_date,
        frequency=bond.frequency,
        business_day_convention=bond.business_day_convention,
        calendar=cal,
        first_coupon_date=bond.first_coupon_date,
        penultimate_coupon_date=bond.penultimate_coupon_date,
        generation_rule=bond.generation_rule,
        stub_type=bond.stub_type,
        eom=bond.eom,
    )


def generate_cashflows(
    bond: Bond,
    extra_calendars: dict[str, HolidayCalendar] | None = None,
) -> tuple[CashFlow, ...]:
    """Generate the full lifecycle cash-flow schedule from issue to maturity."""
    cal = resolve_calendar(bond.calendar, extra_calendars=extra_calendars)
    periods = build_schedule(bond, extra_calendars=extra_calendars)
    amort_map = _map_amortizations_to_periods(bond, periods)
    unmatched_amorts = _find_unmatched_amortizations(bond, periods, cal)

    flows: list[CashFlow] = []
    outstanding = bond.face_value
    freq_int = int(bond.frequency) if bond.frequency != Frequency.ZERO else None

    for period in periods:
        rate = _coupon_rate_for_period(bond, period.accrual_start)
        dcf = _period_dcf(bond, period, freq_int)
        coupon_amt = Decimal(0) if bond.frequency == Frequency.ZERO else outstanding * rate * dcf
        principal_amt = amort_map.get(period.period_index, Decimal(0))
        if not bond.amortization_schedule and period.period_index == len(periods) - 1:
            principal_amt = bond.face_value

        ex_date = (
            period.payment_date - timedelta(days=bond.record_date_days)
            if bond.record_date_days > 0 and coupon_amt > 0
            else None
        )
        flows.append(
            CashFlow(
                period_index=period.period_index,
                accrual_start=period.accrual_start,
                accrual_end=period.accrual_end,
                payment_date=period.payment_date,
                outstanding_principal=outstanding,
                coupon_rate=rate,
                accrual_fraction=dcf,
                coupon_amount=coupon_amt,
                principal_amount=principal_amt,
                ex_coupon_date=ex_date,
                is_stub=period.is_stub,
                stub_position=period.stub_position,
                notional_periods=period.notional_periods,
            )
        )
        outstanding -= principal_amt
        for off_date, off_amt in list(unmatched_amorts):
            if period.accrual_start < off_date <= period.accrual_end:
                flows.append(
                    CashFlow(
                        period_index=period.period_index,
                        accrual_start=period.accrual_start,
                        accrual_end=off_date,
                        payment_date=cal.adjust(off_date, bond.business_day_convention),
                        outstanding_principal=outstanding,
                        coupon_rate=Decimal(0),
                        accrual_fraction=Decimal(0),
                        coupon_amount=Decimal(0),
                        principal_amount=off_amt,
                        ex_coupon_date=None,
                        is_stub=False,
                        stub_position=None,
                        notional_periods=((period.accrual_start, off_date),),
                    )
                )
                outstanding -= off_amt
                unmatched_amorts.remove((off_date, off_amt))

    flows.sort(key=lambda cf: (cf.payment_date, cf.period_index))
    return tuple(flows)


def _period_dcf(bond: Bond, period: SchedulePeriod, freq_int: int | None) -> Decimal:
    """Compute accrual fraction for a single SchedulePeriod."""
    if bond.frequency == Frequency.ZERO:
        return Decimal(0)
    return year_fraction(
        period.accrual_start,
        period.accrual_end,
        bond.day_count,
        ref_start=period.accrual_start,
        ref_end=period.accrual_end,
        frequency=freq_int,
        termination_date=bond.maturity_date,
        stub_position=period.stub_position or "first",
        eom=bond.eom,
        notional_periods=period.notional_periods,
    )


def _map_amortizations_to_periods(
    bond: Bond, periods: tuple[SchedulePeriod, ...]
) -> dict[int, Decimal]:
    """Match amortization entries to schedule periods by accrual_end or payment_date."""
    mapping: dict[int, Decimal] = {}
    for entry in bond.amortization_schedule:
        for p in periods:
            if entry.payment_date in (p.accrual_end, p.payment_date):
                mapping[p.period_index] = mapping.get(p.period_index, Decimal(0)) + entry.principal_amount
                break
    return mapping


def _find_unmatched_amortizations(
    bond: Bond, periods: tuple[SchedulePeriod, ...], cal: HolidayCalendar
) -> list[tuple[date, Decimal]]:
    """Collect any off-cycle amortization entries not matching a coupon period end/payment date."""
    period_dates = {p.accrual_end for p in periods} | {p.payment_date for p in periods}
    unmatched: list[tuple[date, Decimal]] = []
    for entry in bond.amortization_schedule:
        if entry.payment_date not in period_dates:
            unmatched.append((entry.payment_date, entry.principal_amount))
    return unmatched


def _find_current_coupon_period(
    flows: tuple[CashFlow, ...], settlement_date: date
) -> CashFlow | None:
    """Locate the coupon period governing accrued interest on `settlement_date`."""
    coupon_flows = [cf for cf in flows if cf.accrual_end > cf.accrual_start]
    for cf in coupon_flows:
        if cf.accrual_start <= settlement_date < cf.accrual_end:
            return cf
    for cf in coupon_flows:
        if cf.accrual_start <= settlement_date < cf.payment_date:
            return cf
    return None


def compute_accrued_interest(
    bond: Bond,
    settlement_date: date,
    flows: tuple[CashFlow, ...] | None = None,
    extra_calendars: dict[str, HolidayCalendar] | None = None,
) -> AccruedInterestResult:
    """Compute exact Decimal accrued interest at `settlement_date` including ex-coupon logic."""
    if settlement_date >= bond.maturity_date:
        raise InvalidBondError(
            f"settlement_date ({settlement_date}) must be strictly before maturity_date ({bond.maturity_date})"
        )
    if settlement_date < bond.issue_date:
        raise InvalidBondError(
            f"settlement_date ({settlement_date}) cannot precede issue_date ({bond.issue_date})"
        )
    all_flows = flows if flows is not None else generate_cashflows(bond, extra_calendars=extra_calendars)
    if bond.frequency == Frequency.ZERO:
        zero_cf = all_flows[0]
        total_days = Decimal((bond.maturity_date - bond.issue_date).days)
        rem_days = Decimal((bond.maturity_date - settlement_date).days)
        rem_frac = rem_days / total_days if total_days > 0 else Decimal(0)
        return AccruedInterestResult(
            settlement_date=settlement_date,
            accrued_interest=Decimal(0),
            is_ex_coupon=False,
            current_period=zero_cf,
            accrual_fraction_elapsed=Decimal(0),
            period_accrual_fraction=Decimal(0),
            remaining_fraction=rem_frac,
        )

    current = _find_current_coupon_period(all_flows, settlement_date)
    if current is None:
        return AccruedInterestResult(
            settlement_date=settlement_date,
            accrued_interest=Decimal(0),
            is_ex_coupon=False,
            current_period=None,
            accrual_fraction_elapsed=Decimal(0),
            period_accrual_fraction=Decimal(0),
            remaining_fraction=Decimal(1),
        )

    freq_int = int(bond.frequency)
    is_ex = (
        current.ex_coupon_date is not None
        and settlement_date >= current.ex_coupon_date
        and settlement_date < current.payment_date
    )

    if settlement_date == current.accrual_start:
        elapsed_dcf = Decimal(0)
        rem_frac = Decimal(1)
        accrued = Decimal(0)
    elif settlement_date >= current.accrual_end:
        elapsed_dcf = current.accrual_fraction
        rem_frac = Decimal(0)
        accrued = Decimal(0) if is_ex else current.coupon_amount
    else:
        elapsed_dcf = year_fraction(
            current.accrual_start,
            settlement_date,
            bond.day_count,
            ref_start=current.accrual_start,
            ref_end=current.accrual_end,
            frequency=freq_int,
            termination_date=bond.maturity_date,
            stub_position=current.stub_position or "first",
            eom=bond.eom,
            notional_periods=current.notional_periods,
        )
        rem_dcf = year_fraction(
            settlement_date,
            current.accrual_end,
            bond.day_count,
            ref_start=current.accrual_start,
            ref_end=current.accrual_end,
            frequency=freq_int,
            termination_date=bond.maturity_date,
            stub_position=current.stub_position or "first",
            eom=bond.eom,
            notional_periods=current.notional_periods,
        )
        if current.accrual_fraction > 0:
            rem_frac = rem_dcf / current.accrual_fraction
        else:
            rem_frac = Decimal(0)
        if is_ex:
            accrued = -(current.outstanding_principal * current.coupon_rate * rem_dcf)
        else:
            accrued = current.outstanding_principal * current.coupon_rate * elapsed_dcf

    return AccruedInterestResult(
        settlement_date=settlement_date,
        accrued_interest=accrued,
        is_ex_coupon=is_ex,
        current_period=current,
        accrual_fraction_elapsed=elapsed_dcf,
        period_accrual_fraction=current.accrual_fraction,
        remaining_fraction=rem_frac,
    )


def get_settlement_cashflows(
    bond: Bond,
    settlement_date: date,
    extra_calendars: dict[str, HolidayCalendar] | None = None,
) -> tuple[tuple[CashFlow, ...], AccruedInterestResult]:
    """Return remaining future cash flows strictly after settlement_date and accrued interest."""
    all_flows = generate_cashflows(bond, extra_calendars=extra_calendars)
    accrued_res = compute_accrued_interest(
        bond, settlement_date, flows=all_flows, extra_calendars=extra_calendars
    )
    future: list[CashFlow] = []
    for cf in all_flows:
        if cf.payment_date <= settlement_date:
            continue
        if (
            accrued_res.is_ex_coupon
            and accrued_res.current_period is not None
            and cf.period_index == accrued_res.current_period.period_index
            and cf.coupon_amount > 0
        ):
            if cf.principal_amount > 0:
                future.append(
                    CashFlow(
                        period_index=cf.period_index,
                        accrual_start=cf.accrual_start,
                        accrual_end=cf.accrual_end,
                        payment_date=cf.payment_date,
                        outstanding_principal=cf.outstanding_principal,
                        coupon_rate=cf.coupon_rate,
                        accrual_fraction=cf.accrual_fraction,
                        coupon_amount=Decimal(0),
                        principal_amount=cf.principal_amount,
                        ex_coupon_date=cf.ex_coupon_date,
                        is_stub=cf.is_stub,
                        stub_position=cf.stub_position,
                        notional_periods=cf.notional_periods,
                    )
                )
            continue
        future.append(cf)

    if not future:
        raise InvalidBondError(
            f"No remaining cash flows after settlement_date ({settlement_date}) for bond {bond.bond_id}"
        )
    return tuple(future), accrued_res
