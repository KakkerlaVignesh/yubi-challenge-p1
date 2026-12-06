"""Coupon and payment schedule generation with forward/backward, stubs, and EOM."""

from __future__ import annotations

import calendar
from dataclasses import dataclass
from datetime import date
from enum import Enum, IntEnum
from typing import Literal

from yubi_bonds.calendars import (
    BusinessDayConvention,
    HolidayCalendar,
    parse_business_day_convention,
    resolve_calendar,
)
from yubi_bonds.daycount import is_end_of_month
from yubi_bonds.exceptions import InvalidConventionError, InvalidScheduleError


class Frequency(IntEnum):
    """Supported coupon payment frequencies per year."""

    ZERO = 0
    ANNUAL = 1
    SEMI_ANNUAL = 2
    QUARTERLY = 4
    MONTHLY = 12


_FREQ_ALIASES: dict[str, Frequency] = {
    "ZERO": Frequency.ZERO,
    "ZERO_COUPON": Frequency.ZERO,
    "BULLET": Frequency.ZERO,
    "ANNUAL": Frequency.ANNUAL,
    "ANNUALLY": Frequency.ANNUAL,
    "SEMI_ANNUAL": Frequency.SEMI_ANNUAL,
    "SEMI-ANNUAL": Frequency.SEMI_ANNUAL,
    "SEMIANNUAL": Frequency.SEMI_ANNUAL,
    "QUARTERLY": Frequency.QUARTERLY,
    "MONTHLY": Frequency.MONTHLY,
}


def parse_frequency(value: int | str | Frequency) -> Frequency:
    """Normalize an integer, string, or Frequency enum into a Frequency."""
    if isinstance(value, Frequency):
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        try:
            return Frequency(value)
        except ValueError as exc:
            raise InvalidConventionError(f"Unsupported coupon frequency: {value!r}") from exc
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.isdigit():
            return parse_frequency(int(stripped))
        key = stripped.upper()
        if key in _FREQ_ALIASES:
            return _FREQ_ALIASES[key]
    raise InvalidConventionError(f"Unsupported coupon frequency: {value!r}")


class GenerationRule(str, Enum):
    """Schedule date generation direction."""

    BACKWARD = "BACKWARD"
    FORWARD = "FORWARD"


class StubType(str, Enum):
    """Stub placement and length handling when dates do not divide evenly."""

    SHORT_FIRST = "SHORT_FIRST"
    LONG_FIRST = "LONG_FIRST"
    SHORT_LAST = "SHORT_LAST"
    LONG_LAST = "LONG_LAST"
    NONE = "NONE"


@dataclass(frozen=True)
class SchedulePeriod:
    """Single accrual period distinguishing unadjusted accrual dates from adjusted payment date."""

    period_index: int
    accrual_start: date
    accrual_end: date
    payment_date: date
    is_stub: bool = False
    stub_position: Literal["first", "last"] | None = None
    notional_periods: tuple[tuple[date, date], ...] = ()

    def __post_init__(self) -> None:
        if not self.notional_periods:
            object.__setattr__(
                self, "notional_periods", ((self.accrual_start, self.accrual_end),)
            )


def add_months(anchor: date, months: int, eom: bool = True) -> date:
    """Shift `anchor` by `months` preserving day-of-month, or EOM when `eom=True`."""
    total_months = anchor.year * 12 + (anchor.month - 1) + months
    year, month0 = divmod(total_months, 12)
    month = month0 + 1
    max_day = calendar.monthrange(year, month)[1]
    if eom and is_end_of_month(anchor):
        day = max_day
    else:
        day = min(anchor.day, max_day)
    return date(year, month, day)


def _generate_backward_dates(
    start: date,
    end: date,
    step_months: int,
    eom: bool,
    allow_long_first: bool,
    require_exact: bool,
) -> list[tuple[date, date, bool, tuple[tuple[date, date], ...]]]:
    """Generate unadjusted (accrual_start, accrual_end, is_stub, notional_periods) backward."""
    dates_desc: list[date] = [end]
    k = 1
    while True:
        prev_d = add_months(end, -k * step_months, eom=eom)
        if prev_d <= start:
            break
        dates_desc.append(prev_d)
        k += 1
    dates_asc = list(reversed(dates_desc))
    notional_prev = add_months(end, -k * step_months, eom=eom)
    exact_hit = notional_prev == start

    if exact_hit:
        full_dates = [start] + dates_asc
        return [
            (full_dates[i], full_dates[i + 1], False, ((full_dates[i], full_dates[i + 1]),))
            for i in range(len(full_dates) - 1)
        ]

    if require_exact:
        raise InvalidScheduleError(
            f"Dates {start}..{end} do not align cleanly with step {step_months}m and stub_type=NONE"
        )

    if allow_long_first and len(dates_asc) >= 2:
        first_end = dates_asc[1]
        first_notional = ((notional_prev, dates_asc[0]), (dates_asc[0], first_end))
        periods: list[tuple[date, date, bool, tuple[tuple[date, date], ...]]] = [
            (start, first_end, True, first_notional)
        ]
        for i in range(1, len(dates_asc) - 1):
            periods.append((dates_asc[i], dates_asc[i + 1], False, ((dates_asc[i], dates_asc[i + 1]),)))
        return periods

    periods = [(start, dates_asc[0], True, ((notional_prev, dates_asc[0]),))]
    for i in range(len(dates_asc) - 1):
        periods.append((dates_asc[i], dates_asc[i + 1], False, ((dates_asc[i], dates_asc[i + 1]),)))
    return periods


def _generate_forward_dates(
    start: date,
    end: date,
    step_months: int,
    eom: bool,
    allow_long_last: bool,
    require_exact: bool,
) -> list[tuple[date, date, bool, tuple[tuple[date, date], ...]]]:
    """Generate unadjusted (accrual_start, accrual_end, is_stub, notional_periods) forward."""
    dates_asc: list[date] = [start]
    k = 1
    while True:
        next_d = add_months(start, k * step_months, eom=eom)
        if next_d >= end:
            break
        dates_asc.append(next_d)
        k += 1
    notional_next = add_months(start, k * step_months, eom=eom)
    exact_hit = notional_next == end

    if exact_hit:
        full_dates = dates_asc + [end]
        return [
            (full_dates[i], full_dates[i + 1], False, ((full_dates[i], full_dates[i + 1]),))
            for i in range(len(full_dates) - 1)
        ]

    if require_exact:
        raise InvalidScheduleError(
            f"Dates {start}..{end} do not align cleanly with step {step_months}m and stub_type=NONE"
        )

    if allow_long_last and len(dates_asc) >= 2:
        periods = [
            (dates_asc[i], dates_asc[i + 1], False, ((dates_asc[i], dates_asc[i + 1]),))
            for i in range(len(dates_asc) - 2)
        ]
        penult = dates_asc[-2]
        last_reg = dates_asc[-1]
        periods.append((penult, end, True, ((penult, last_reg), (last_reg, notional_next))))
        return periods

    periods = [
        (dates_asc[i], dates_asc[i + 1], False, ((dates_asc[i], dates_asc[i + 1]),))
        for i in range(len(dates_asc) - 1)
    ]
    periods.append((dates_asc[-1], end, True, ((dates_asc[-1], notional_next),)))
    return periods


def generate_schedule(
    issue_date: date,
    maturity_date: date,
    frequency: int | str | Frequency,
    *,
    business_day_convention: str | BusinessDayConvention = BusinessDayConvention.MODIFIED_FOLLOWING,
    calendar: str | HolidayCalendar = "WEEKEND_ONLY",
    first_coupon_date: date | None = None,
    penultimate_coupon_date: date | None = None,
    generation_rule: GenerationRule = GenerationRule.BACKWARD,
    stub_type: StubType = StubType.SHORT_FIRST,
    eom: bool = True,
) -> tuple[SchedulePeriod, ...]:
    """Build unadjusted accrual periods and business-day-adjusted payment dates."""
    if maturity_date <= issue_date:
        raise InvalidScheduleError(
            f"maturity_date ({maturity_date}) must be strictly after issue_date ({issue_date})"
        )
    freq = parse_frequency(frequency)
    bdc = parse_business_day_convention(business_day_convention)
    cal = resolve_calendar(calendar)

    if freq == Frequency.ZERO:
        return (
            SchedulePeriod(
                period_index=0,
                accrual_start=issue_date,
                accrual_end=maturity_date,
                payment_date=cal.adjust(maturity_date, bdc),
                is_stub=False,
                stub_position=None,
                notional_periods=((issue_date, maturity_date),),
            ),
        )

    step_months = 12 // int(freq)
    if first_coupon_date is not None and not (issue_date < first_coupon_date <= maturity_date):
        raise InvalidScheduleError(
            f"first_coupon_date ({first_coupon_date}) must lie in (issue_date, maturity_date]"
        )
    if penultimate_coupon_date is not None and not (
        issue_date <= penultimate_coupon_date < maturity_date
    ):
        raise InvalidScheduleError(
            f"penultimate_coupon_date ({penultimate_coupon_date}) must lie in [issue_date, maturity_date)"
        )
    if first_coupon_date and penultimate_coupon_date and first_coupon_date > penultimate_coupon_date:
        raise InvalidScheduleError("first_coupon_date cannot be after penultimate_coupon_date")

    raw_periods = _build_unadjusted_periods(
        issue_date=issue_date,
        maturity_date=maturity_date,
        step_months=step_months,
        first_coupon_date=first_coupon_date,
        penultimate_coupon_date=penultimate_coupon_date,
        generation_rule=generation_rule,
        stub_type=stub_type,
        eom=eom,
    )

    result: list[SchedulePeriod] = []
    for idx, (a_start, a_end, is_stub, stub_pos, notional) in enumerate(raw_periods):
        result.append(
            SchedulePeriod(
                period_index=idx,
                accrual_start=a_start,
                accrual_end=a_end,
                payment_date=cal.adjust(a_end, bdc),
                is_stub=is_stub,
                stub_position=stub_pos,
                notional_periods=notional,
            )
        )
    return tuple(result)


def _build_unadjusted_periods(
    *,
    issue_date: date,
    maturity_date: date,
    step_months: int,
    first_coupon_date: date | None,
    penultimate_coupon_date: date | None,
    generation_rule: GenerationRule,
    stub_type: StubType,
    eom: bool,
) -> list[tuple[date, date, bool, Literal["first", "last"] | None, tuple[tuple[date, date], ...]]]:
    """Assemble raw unadjusted periods respecting explicit stubs and generation rules."""
    periods: list[
        tuple[date, date, bool, Literal["first", "last"] | None, tuple[tuple[date, date], ...]]
    ] = []
    reg_start = first_coupon_date if first_coupon_date is not None else issue_date
    reg_end = penultimate_coupon_date if penultimate_coupon_date is not None else maturity_date

    if first_coupon_date is not None:
        is_first_stub = add_months(first_coupon_date, -step_months, eom=eom) != issue_date
        notional_first = _backward_notional_span(issue_date, first_coupon_date, step_months, eom)
        periods.append(
            (issue_date, first_coupon_date, is_first_stub, "first" if is_first_stub else None, notional_first)
        )

    if reg_start < reg_end:
        use_forward = generation_rule == GenerationRule.FORWARD or stub_type in (
            StubType.SHORT_LAST,
            StubType.LONG_LAST,
        )
        require_exact = stub_type == StubType.NONE
        if use_forward and stub_type not in (StubType.SHORT_FIRST, StubType.LONG_FIRST):
            mid = _generate_forward_dates(
                reg_start,
                reg_end,
                step_months,
                eom=eom,
                allow_long_last=(stub_type == StubType.LONG_LAST),
                require_exact=require_exact,
            )
            for s, e, st, n_per in mid:
                periods.append((s, e, st, "last" if st else None, n_per))
        else:
            mid = _generate_backward_dates(
                reg_start,
                reg_end,
                step_months,
                eom=eom,
                allow_long_first=(stub_type == StubType.LONG_FIRST),
                require_exact=require_exact,
            )
            for s, e, st, n_per in mid:
                periods.append((s, e, st, "first" if st else None, n_per))

    if penultimate_coupon_date is not None:
        is_last_stub = add_months(penultimate_coupon_date, step_months, eom=eom) != maturity_date
        notional_last = _forward_notional_span(penultimate_coupon_date, maturity_date, step_months, eom)
        periods.append(
            (
                penultimate_coupon_date,
                maturity_date,
                is_last_stub,
                "last" if is_last_stub else None,
                notional_last,
            )
        )

    return periods


def _backward_notional_span(
    start: date, end: date, step_months: int, eom: bool
) -> tuple[tuple[date, date], ...]:
    """Compute regular notional periods stepping backward from `end` to cover `start`."""
    span: list[tuple[date, date]] = []
    cur_end = end
    k = 1
    while cur_end > start:
        cur_start = add_months(end, -k * step_months, eom=eom)
        span.append((cur_start, cur_end))
        cur_end = cur_start
        k += 1
    span.reverse()
    return tuple(span)


def _forward_notional_span(
    start: date, end: date, step_months: int, eom: bool
) -> tuple[tuple[date, date], ...]:
    """Compute regular notional periods stepping forward from `start` to cover `end`."""
    span: list[tuple[date, date]] = []
    cur_start = start
    k = 1
    while cur_start < end:
        cur_end = add_months(start, k * step_months, eom=eom)
        span.append((cur_start, cur_end))
        cur_start = cur_end
        k += 1
    return tuple(span)
