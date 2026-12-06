"""Holiday calendars, business-day adjustments, and T+n settlement lag rules."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date, timedelta
from enum import Enum
from functools import lru_cache
from pathlib import Path

from yubi_bonds.exceptions import InvalidConventionError, InvalidMarketDataError

_DATA_DIR = Path(__file__).resolve().parent / "data"


class BusinessDayConvention(str, Enum):
    """ISDA 2006 Section 4.12 business-day adjustment conventions."""

    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"
    MODIFIED_PRECEDING = "MODIFIED_PRECEDING"
    UNADJUSTED = "UNADJUSTED"


_BDC_ALIASES: dict[str, BusinessDayConvention] = {
    "FOLLOWING": BusinessDayConvention.FOLLOWING,
    "MODIFIED_FOLLOWING": BusinessDayConvention.MODIFIED_FOLLOWING,
    "MODIFIED FOLLOWING": BusinessDayConvention.MODIFIED_FOLLOWING,
    "MOD_FOLLOWING": BusinessDayConvention.MODIFIED_FOLLOWING,
    "PRECEDING": BusinessDayConvention.PRECEDING,
    "MODIFIED_PRECEDING": BusinessDayConvention.MODIFIED_PRECEDING,
    "MODIFIED PRECEDING": BusinessDayConvention.MODIFIED_PRECEDING,
    "MOD_PRECEDING": BusinessDayConvention.MODIFIED_PRECEDING,
    "UNADJUSTED": BusinessDayConvention.UNADJUSTED,
}


def parse_business_day_convention(
    value: str | BusinessDayConvention,
) -> BusinessDayConvention:
    """Normalize a string or enum into a BusinessDayConvention."""
    if isinstance(value, BusinessDayConvention):
        return value
    key = value.strip().upper()
    if key in _BDC_ALIASES:
        return _BDC_ALIASES[key]
    raise InvalidConventionError(f"Unsupported business-day convention: {value!r}")


@dataclass(frozen=True)
class HolidayCalendar:
    """Immutable holiday calendar supporting business-day adjustment and unioning."""

    name: str
    holidays: frozenset[date] = field(default_factory=frozenset)
    weekend_days: frozenset[int] = field(default_factory=lambda: frozenset({5, 6}))

    def is_holiday(self, d: date) -> bool:
        """Return True if d falls on a configured weekend or market holiday."""
        return d.weekday() in self.weekend_days or d in self.holidays

    def is_business_day(self, d: date) -> bool:
        """Return True if d is a valid business day."""
        return not self.is_holiday(d)

    def adjust(self, d: date, convention: str | BusinessDayConvention) -> date:
        """Adjust date `d` according to ISDA business-day convention."""
        bdc = parse_business_day_convention(convention)
        if bdc == BusinessDayConvention.UNADJUSTED or self.is_business_day(d):
            return d
        if bdc == BusinessDayConvention.FOLLOWING:
            return self._step_to_business_day(d, step=1)
        if bdc == BusinessDayConvention.PRECEDING:
            return self._step_to_business_day(d, step=-1)
        if bdc == BusinessDayConvention.MODIFIED_FOLLOWING:
            candidate = self._step_to_business_day(d, step=1)
            if candidate.month != d.month:
                return self._step_to_business_day(d, step=-1)
            return candidate
        if bdc == BusinessDayConvention.MODIFIED_PRECEDING:
            candidate = self._step_to_business_day(d, step=-1)
            if candidate.month != d.month:
                return self._step_to_business_day(d, step=1)
            return candidate
        raise InvalidConventionError(f"Unhandled business-day convention: {bdc}")

    def _step_to_business_day(self, d: date, step: int) -> date:
        """Move forward (step=1) or backward (step=-1) until a business day is reached."""
        cur = d
        delta = timedelta(days=step)
        for _ in range(3660):
            if self.is_business_day(cur):
                return cur
            cur += delta
        raise InvalidMarketDataError(f"No business day found near {d} on calendar {self.name}")

    def shift_business_days(self, d: date, n: int) -> date:
        """Shift date `d` by `n` business days (T+n settlement lag)."""
        if n == 0:
            return d
        step = 1 if n > 0 else -1
        remaining = abs(n)
        cur = d
        delta = timedelta(days=step)
        guard = 0
        while remaining > 0:
            cur += delta
            guard += 1
            if guard > 36600:
                raise InvalidMarketDataError(
                    f"Unable to shift {n} business days from {d} on calendar {self.name}"
                )
            if self.is_business_day(cur):
                remaining -= 1
        return cur

    def settlement_date(self, trade_date: date, settlement_lag: int = 1) -> date:
        """Compute settlement date from trade date using T+n business-day lag (default T+1)."""
        if settlement_lag < 0:
            raise InvalidConventionError(
                f"settlement_lag must be non-negative, got {settlement_lag}"
            )
        base = self.adjust(trade_date, BusinessDayConvention.FOLLOWING)
        return self.shift_business_days(base, settlement_lag)

    def union(self, other: HolidayCalendar, name: str | None = None) -> HolidayCalendar:
        """Return a new calendar whose holidays and weekends are the union of both."""
        return HolidayCalendar(
            name=name or f"{self.name}+{other.name}",
            holidays=self.holidays | other.holidays,
            weekend_days=self.weekend_days | other.weekend_days,
        )


WEEKEND_ONLY = HolidayCalendar(name="WEEKEND_ONLY")
UNADJUSTED_CALENDAR = HolidayCalendar(name="NONE", weekend_days=frozenset())


def load_calendar_from_json(path: Path | str) -> HolidayCalendar:
    """Load a HolidayCalendar from a JSON file with `holidays` ISO date strings."""
    file_path = Path(path)
    if not file_path.exists():
        raise InvalidMarketDataError(f"Holiday calendar file not found: {file_path}")
    try:
        raw = json.loads(file_path.read_text(encoding="utf-8"))
        holidays = frozenset(date.fromisoformat(item) for item in raw.get("holidays", []))
        weekend_days = frozenset(int(x) for x in raw.get("weekend_days", [5, 6]))
        name = str(raw.get("name", file_path.stem))
    except (ValueError, TypeError, json.JSONDecodeError) as exc:
        raise InvalidMarketDataError(f"Invalid holiday calendar JSON {file_path}: {exc}") from exc
    return HolidayCalendar(name=name, holidays=holidays, weekend_days=weekend_days)


@lru_cache(maxsize=1)
def get_nse_rbi_calendar() -> HolidayCalendar:
    """Return the bundled sample Indian NSE/RBI holiday calendar."""
    return load_calendar_from_json(_DATA_DIR / "nse_rbi_holidays.json")


def resolve_calendar(
    calendar_ref: str | HolidayCalendar,
    extra_calendars: dict[str, HolidayCalendar] | None = None,
) -> HolidayCalendar:
    """Resolve a calendar name or union expression (e.g. 'NSE_RBI+WEEKEND_ONLY') to an instance."""
    if isinstance(calendar_ref, HolidayCalendar):
        return calendar_ref
    key = calendar_ref.strip()
    if extra_calendars and key in extra_calendars:
        return extra_calendars[key]
    upper = key.upper()
    if "+" in upper:
        parts = [part.strip() for part in upper.split("+") if part.strip()]
        if not parts:
            raise InvalidMarketDataError(f"Invalid union calendar expression: {calendar_ref!r}")
        cal = resolve_calendar(parts[0], extra_calendars=extra_calendars)
        for part in parts[1:]:
            cal = cal.union(resolve_calendar(part, extra_calendars=extra_calendars))
        return cal
    if upper in ("NSE_RBI", "NSE", "RBI", "INDIA"):
        return get_nse_rbi_calendar()
    if upper in ("WEEKEND_ONLY", "WEEKEND", "DEFAULT"):
        return WEEKEND_ONLY
    if upper in ("NONE", "NO_HOLIDAYS"):
        return UNADJUSTED_CALENDAR
    raise InvalidMarketDataError(f"Unknown holiday calendar: {calendar_ref!r}")
