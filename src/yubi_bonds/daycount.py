"""Day-count fraction conventions with exact Decimal arithmetic.

Implements ISDA 2006 Section 4.16 and ICMA Rule 251 day-count conventions:
- 30/360_US (Bond Basis): ISDA 2006 Section 4.16(f)
- 30/360_US_EOM: SIA 30U/360 with February end-of-month rules
- 30E/360 (Eurobond Basis): ISDA 2006 Section 4.16(g)
- 30E/360_ISDA: ISDA 2006 Section 4.16(h)
- ACT/360: ISDA 2006 Section 4.16(e)
- ACT/365F: ISDA 2006 Section 4.16(d)
- ACT/ACT_ISDA: ISDA 2006 Section 4.16(b)
- ACT/ACT_ICMA: ICMA Rule 251 / ISDA 2006 Section 4.16(c)
"""

from __future__ import annotations

import calendar
from datetime import date
from decimal import Decimal
from enum import Enum
from typing import Literal, Sequence

from yubi_bonds.exceptions import InvalidConventionError


class DayCountConvention(str, Enum):
    """Supported fixed-income day-count conventions."""

    THIRTY_360_US = "30/360_US"
    THIRTY_360_US_EOM = "30/360_US_EOM"
    THIRTY_E_360 = "30E/360"
    THIRTY_E_360_ISDA = "30E/360_ISDA"
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_ACT_ISDA = "ACT/ACT_ISDA"
    ACT_ACT_ICMA = "ACT/ACT_ICMA"


_DAY_COUNT_ALIASES: dict[str, DayCountConvention] = {
    "30/360": DayCountConvention.THIRTY_360_US,
    "30/360_US": DayCountConvention.THIRTY_360_US,
    "30/360 US": DayCountConvention.THIRTY_360_US,
    "30U/360": DayCountConvention.THIRTY_360_US,
    "BOND_BASIS": DayCountConvention.THIRTY_360_US,
    "BOND BASIS": DayCountConvention.THIRTY_360_US,
    "30/360_US_EOM": DayCountConvention.THIRTY_360_US_EOM,
    "30U/360_EOM": DayCountConvention.THIRTY_360_US_EOM,
    "30E/360": DayCountConvention.THIRTY_E_360,
    "EUROBOND_BASIS": DayCountConvention.THIRTY_E_360,
    "30E/360_ISDA": DayCountConvention.THIRTY_E_360_ISDA,
    "30E/360 ISDA": DayCountConvention.THIRTY_E_360_ISDA,
    "ACT/360": DayCountConvention.ACT_360,
    "ACTUAL/360": DayCountConvention.ACT_360,
    "ACT/365F": DayCountConvention.ACT_365F,
    "ACT/365": DayCountConvention.ACT_365F,
    "ACTUAL/365F": DayCountConvention.ACT_365F,
    "ACTUAL/365 FIXED": DayCountConvention.ACT_365F,
    "ACT/ACT_ISDA": DayCountConvention.ACT_ACT_ISDA,
    "ACT/ACT ISDA": DayCountConvention.ACT_ACT_ISDA,
    "ACTUAL/ACTUAL_ISDA": DayCountConvention.ACT_ACT_ISDA,
    "ACT/ACT_ICMA": DayCountConvention.ACT_ACT_ICMA,
    "ACT/ACT ICMA": DayCountConvention.ACT_ACT_ICMA,
    "ACTUAL/ACTUAL_ICMA": DayCountConvention.ACT_ACT_ICMA,
    "ACT/ACT": DayCountConvention.ACT_ACT_ICMA,
}


def parse_day_count(value: str | DayCountConvention) -> DayCountConvention:
    """Normalize a string or enum into a DayCountConvention."""
    if isinstance(value, DayCountConvention):
        return value
    key = value.strip().upper()
    if key in _DAY_COUNT_ALIASES:
        return _DAY_COUNT_ALIASES[key]
    raise InvalidConventionError(f"Unsupported day-count convention: {value!r}")


def is_last_day_of_february(d: date) -> bool:
    """Return True if d is February 28 (non-leap) or February 29 (leap)."""
    return d.month == 2 and d.day == calendar.monthrange(d.year, 2)[1]


def is_end_of_month(d: date) -> bool:
    """Return True if d is the last calendar day of its month."""
    return d.day == calendar.monthrange(d.year, d.month)[1]


def _days_360(y1: int, m1: int, d1: int, y2: int, m2: int, d2: int) -> Decimal:
    """Compute 30/360 day-count numerator divided by 360."""
    days = 360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)
    return Decimal(days) / Decimal(360)


def _dcf_30_360_us(d1: date, d2: date, include_feb_eom: bool = False) -> Decimal:
    """30/360 US (Bond Basis, ISDA 2006 Sec 4.16(f)) or SIA 30U/360 with Feb EOM.

    ISDA 2006 Section 4.16(f) ("30/360", "Bond Basis"):
      1. If D1 is 31, change D1 to 30.
      2. If D2 is 31 and D1 is 30 (after step 1), change D2 to 30.
    SIA 30U/360 EOM extension (when include_feb_eom=True):
      - If d1 is last day of Feb and d2 is last day of Feb, change D2 to 30.
      - If d1 is last day of Feb, change D1 to 30.
    """
    day1, day2 = d1.day, d2.day
    if include_feb_eom:
        if is_last_day_of_february(d1) and is_last_day_of_february(d2):
            day2 = 30
        if is_last_day_of_february(d1):
            day1 = 30
    if day1 == 31:
        day1 = 30
    if day2 == 31 and day1 >= 30:
        day2 = 30
    return _days_360(d1.year, d1.month, day1, d2.year, d2.month, day2)


def _dcf_30e_360(d1: date, d2: date) -> Decimal:
    """30E/360 (Eurobond Basis, ISDA 2006 Sec 4.16(g)).

    Rules:
      1. If D1 is 31, change D1 to 30.
      2. If D2 is 31, change D2 to 30.
      February 28/29 is never adjusted.
    """
    day1 = 30 if d1.day == 31 else d1.day
    day2 = 30 if d2.day == 31 else d2.day
    return _days_360(d1.year, d1.month, day1, d2.year, d2.month, day2)


def _dcf_30e_360_isda(
    d1: date,
    d2: date,
    termination_date: date | None = None,
) -> Decimal:
    """30E/360 ISDA (ISDA 2006 Section 4.16(h)).

    Rules:
      1. If D1 is 31 or d1 is the last day of February, change D1 to 30.
      2. If D2 is 31, or (d2 is the last day of February and d2 != termination_date),
         change D2 to 30.
    """
    day1 = 30 if (d1.day == 31 or is_last_day_of_february(d1)) else d1.day
    is_feb_end_non_term = is_last_day_of_february(d2) and (
        termination_date is None or d2 != termination_date
    )
    day2 = 30 if (d2.day == 31 or is_feb_end_non_term) else d2.day
    return _days_360(d1.year, d1.month, day1, d2.year, d2.month, day2)


def _dcf_act_act_isda(d1: date, d2: date) -> Decimal:
    """ACT/ACT ISDA (ISDA 2006 Section 4.16(b)).

    Splits [d1, d2) at calendar year boundaries and sums:
      sum_y (actual_days_in_year_y / days_in_calendar_year_y)
    where days_in_calendar_year_y is 366 for leap years and 365 otherwise.
    """
    total = Decimal(0)
    cur = d1
    while cur < d2:
        year_end = date(cur.year + 1, 1, 1)
        seg_end = min(d2, year_end)
        seg_days = (seg_end - cur).days
        year_len = 366 if calendar.isleap(cur.year) else 365
        total += Decimal(seg_days) / Decimal(year_len)
        cur = seg_end
    return total


def _add_months_raw(anchor: date, months: int, eom: bool) -> date:
    """Shift anchor by `months` (positive or negative), preserving EOM if requested."""
    total_months = anchor.year * 12 + (anchor.month - 1) + months
    year, month0 = divmod(total_months, 12)
    month = month0 + 1
    max_day = calendar.monthrange(year, month)[1]
    day = max_day if (eom and is_end_of_month(anchor)) else min(anchor.day, max_day)
    return date(year, month, day)


def build_icma_notional_periods(
    ref_start: date,
    ref_end: date,
    frequency: int,
    stub_position: Literal["first", "last"] = "first",
    eom: bool = False,
) -> tuple[tuple[date, date], ...]:
    """Construct ICMA Rule 251 notional regular coupon periods covering [ref_start, ref_end].

    For regular periods, returns ((ref_start, ref_end),).
    For short/long first stubs, steps backward from ref_end in 12/frequency-month increments.
    For short/long last stubs, steps forward from ref_start in 12/frequency-month increments.
    """
    if frequency not in (1, 2, 4, 12):
        raise InvalidConventionError(
            f"ACT/ACT_ICMA requires frequency in {{1, 2, 4, 12}}, got {frequency}"
        )
    if ref_end <= ref_start:
        raise InvalidConventionError("ACT/ACT_ICMA requires ref_end > ref_start")
    step_months = 12 // frequency
    periods: list[tuple[date, date]] = []
    if stub_position == "first":
        k = 1
        cur_end = ref_end
        while cur_end > ref_start:
            cur_start = _add_months_raw(ref_end, -k * step_months, eom=eom)
            periods.append((cur_start, cur_end))
            cur_end = cur_start
            k += 1
        periods.reverse()
    else:
        k = 1
        cur_start = ref_start
        while cur_start < ref_end:
            cur_end = _add_months_raw(ref_start, k * step_months, eom=eom)
            periods.append((cur_start, cur_end))
            cur_start = cur_end
            k += 1
    return tuple(periods)


def _dcf_act_act_icma(
    d1: date,
    d2: date,
    ref_start: date | None,
    ref_end: date | None,
    frequency: int | None,
    stub_position: Literal["first", "last"] = "first",
    eom: bool = False,
    notional_periods: Sequence[tuple[date, date]] | None = None,
) -> Decimal:
    """ACT/ACT ICMA (ICMA Rule 251 / ISDA 2006 Section 4.16(c)).

    For a regular period [ref_start, ref_end]:
      DCF = actual_days(d1, d2) / (frequency * actual_days(ref_start, ref_end)).
    For short or long stubs, splits [d1, d2] across notional regular periods of length
    12/frequency months and sums overlap_days / (frequency * notional_period_days).
    """
    if frequency not in (1, 2, 4, 12):
        raise InvalidConventionError(
            f"ACT/ACT_ICMA requires frequency in {{1, 2, 4, 12}}, got {frequency}"
        )
    if notional_periods is None:
        if ref_start is None or ref_end is None:
            raise InvalidConventionError(
                "ACT/ACT_ICMA requires ref_start and ref_end (or notional_periods)"
            )
        notional_periods = build_icma_notional_periods(
            ref_start=ref_start,
            ref_end=ref_end,
            frequency=frequency,
            stub_position=stub_position,
            eom=eom,
        )
    total = Decimal(0)
    freq_dec = Decimal(frequency)
    for n_start, n_end in notional_periods:
        overlap_start = max(d1, n_start)
        overlap_end = min(d2, n_end)
        if overlap_end > overlap_start:
            overlap_days = Decimal((overlap_end - overlap_start).days)
            denom = freq_dec * Decimal((n_end - n_start).days)
            total += overlap_days / denom
    return total


def year_fraction(
    d1: date,
    d2: date,
    convention: str | DayCountConvention,
    *,
    ref_start: date | None = None,
    ref_end: date | None = None,
    frequency: int | None = None,
    termination_date: date | None = None,
    stub_position: Literal["first", "last"] = "first",
    eom: bool = False,
    notional_periods: Sequence[tuple[date, date]] | None = None,
) -> Decimal:
    """Compute exact Decimal year fraction between d1 and d2 under `convention`."""
    if d2 < d1:
        raise InvalidConventionError(f"d2 ({d2}) cannot be earlier than d1 ({d1})")
    if d1 == d2:
        return Decimal(0)
    conv = parse_day_count(convention)
    if conv == DayCountConvention.THIRTY_360_US:
        return _dcf_30_360_us(d1, d2, include_feb_eom=False)
    if conv == DayCountConvention.THIRTY_360_US_EOM:
        return _dcf_30_360_us(d1, d2, include_feb_eom=True)
    if conv == DayCountConvention.THIRTY_E_360:
        return _dcf_30e_360(d1, d2)
    if conv == DayCountConvention.THIRTY_E_360_ISDA:
        return _dcf_30e_360_isda(d1, d2, termination_date=termination_date)
    if conv == DayCountConvention.ACT_360:
        return Decimal((d2 - d1).days) / Decimal(360)
    if conv == DayCountConvention.ACT_365F:
        return Decimal((d2 - d1).days) / Decimal(365)
    if conv == DayCountConvention.ACT_ACT_ISDA:
        return _dcf_act_act_isda(d1, d2)
    if conv == DayCountConvention.ACT_ACT_ICMA:
        return _dcf_act_act_icma(
            d1,
            d2,
            ref_start=ref_start,
            ref_end=ref_end,
            frequency=frequency,
            stub_position=stub_position,
            eom=eom,
            notional_periods=notional_periods,
        )
    raise InvalidConventionError(f"Unhandled day-count convention: {conv}")
