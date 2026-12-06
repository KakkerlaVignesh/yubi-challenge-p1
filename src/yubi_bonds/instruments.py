"""Validated Pydantic v2 fixed-income instrument models."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from yubi_bonds.calendars import (
    BusinessDayConvention,
    parse_business_day_convention,
    resolve_calendar,
)
from yubi_bonds.daycount import DayCountConvention, parse_day_count
from yubi_bonds.exceptions import InvalidBondError
from yubi_bonds.schedule import Frequency, GenerationRule, StubType, parse_frequency


class BondType(str, Enum):
    """Instrument payoff and optionality classification."""

    FIXED = "FIXED"
    ZERO_COUPON = "ZERO_COUPON"
    STEP_UP = "STEP_UP"
    AMORTIZING = "AMORTIZING"
    CALLABLE = "CALLABLE"
    PUTTABLE = "PUTTABLE"
    CALLABLE_PUTTABLE = "CALLABLE_PUTTABLE"


class StepUpCoupon(BaseModel):
    """Step-up coupon rate effective on or after `effective_date`."""

    model_config = ConfigDict(frozen=True)

    effective_date: date
    coupon_rate: Decimal

    @field_validator("coupon_rate", mode="before")
    @classmethod
    def _coerce_rate(cls, v: Any) -> Decimal:
        dec = Decimal(str(v))
        if dec < 0:
            raise InvalidBondError(f"Step-up coupon_rate must be >= 0, got {dec}")
        return dec


class AmortizationEntry(BaseModel):
    """Scheduled principal repayment on `payment_date`."""

    model_config = ConfigDict(frozen=True)

    payment_date: date
    principal_amount: Decimal

    @field_validator("principal_amount", mode="before")
    @classmethod
    def _coerce_amount(cls, v: Any) -> Decimal:
        dec = Decimal(str(v))
        if dec <= 0:
            raise InvalidBondError(f"Amortization principal_amount must be > 0, got {dec}")
        return dec


class OptionEntry(BaseModel):
    """Embedded call or put exercise date and redemption price (per 100 face value)."""

    model_config = ConfigDict(frozen=True)

    exercise_date: date
    price: Decimal = Decimal("100")

    @field_validator("price", mode="before")
    @classmethod
    def _coerce_price(cls, v: Any) -> Decimal:
        dec = Decimal(str(v))
        if dec <= 0:
            raise InvalidBondError(f"Option exercise price must be > 0, got {dec}")
        return dec


class Bond(BaseModel):
    """Immutable validated bond specification supporting fixed, zero, step-up, amortizing, and callable/puttable terms."""

    model_config = ConfigDict(frozen=True)

    bond_id: str = "BOND-1"
    bond_type: BondType = BondType.FIXED
    face_value: Decimal = Decimal("100")
    coupon_rate: Decimal = Decimal("0")
    frequency: Frequency = Frequency.SEMI_ANNUAL
    day_count: DayCountConvention = DayCountConvention.ACT_ACT_ICMA
    business_day_convention: BusinessDayConvention = BusinessDayConvention.MODIFIED_FOLLOWING
    calendar: str = "NSE_RBI"
    issue_date: date
    first_coupon_date: date | None = None
    penultimate_coupon_date: date | None = None
    maturity_date: date
    settlement_lag: int = 1
    record_date_days: int = 15
    eom: bool = True
    generation_rule: GenerationRule = GenerationRule.BACKWARD
    stub_type: StubType = StubType.SHORT_FIRST
    step_up_schedule: tuple[StepUpCoupon, ...] = Field(default=())
    amortization_schedule: tuple[AmortizationEntry, ...] = Field(default=())
    call_schedule: tuple[OptionEntry, ...] = Field(default=())
    put_schedule: tuple[OptionEntry, ...] = Field(default=())

    @field_validator("face_value", "coupon_rate", mode="before")
    @classmethod
    def _coerce_decimal(cls, v: Any) -> Decimal:
        try:
            return Decimal(str(v))
        except Exception as exc:
            raise InvalidBondError(f"Invalid numeric value: {v!r}") from exc

    @field_validator("frequency", mode="before")
    @classmethod
    def _coerce_frequency(cls, v: Any) -> Frequency:
        return parse_frequency(v)

    @field_validator("day_count", mode="before")
    @classmethod
    def _coerce_day_count(cls, v: Any) -> DayCountConvention:
        return parse_day_count(v)

    @field_validator("business_day_convention", mode="before")
    @classmethod
    def _coerce_bdc(cls, v: Any) -> BusinessDayConvention:
        return parse_business_day_convention(v)

    @model_validator(mode="after")
    def _validate_terms(self) -> Bond:
        if self.face_value <= 0:
            raise InvalidBondError(f"face_value must be > 0, got {self.face_value}")
        if self.coupon_rate < 0:
            raise InvalidBondError(f"coupon_rate must be >= 0, got {self.coupon_rate}")
        if self.settlement_lag < 0:
            raise InvalidBondError(f"settlement_lag must be >= 0, got {self.settlement_lag}")
        if self.record_date_days < 0:
            raise InvalidBondError(f"record_date_days must be >= 0, got {self.record_date_days}")
        if self.maturity_date <= self.issue_date:
            raise InvalidBondError(
                f"maturity_date ({self.maturity_date}) must be after issue_date ({self.issue_date})"
            )
        if self.first_coupon_date is not None and not (
            self.issue_date < self.first_coupon_date <= self.maturity_date
        ):
            raise InvalidBondError("first_coupon_date must lie in (issue_date, maturity_date]")
        if self.penultimate_coupon_date is not None and not (
            self.issue_date <= self.penultimate_coupon_date < self.maturity_date
        ):
            raise InvalidBondError(
                "penultimate_coupon_date must lie in [issue_date, maturity_date)"
            )
        if (
            self.first_coupon_date is not None
            and self.penultimate_coupon_date is not None
            and self.first_coupon_date > self.penultimate_coupon_date
        ):
            raise InvalidBondError("first_coupon_date cannot exceed penultimate_coupon_date")

        resolve_calendar(self.calendar)
        self._validate_schedules()
        return self

    def _validate_schedules(self) -> None:
        if self.bond_type == BondType.ZERO_COUPON:
            if self.coupon_rate != 0:
                raise InvalidBondError("Zero-coupon bond must have coupon_rate == 0")
            if self.frequency != Frequency.ZERO:
                raise InvalidBondError("Zero-coupon bond must have frequency == ZERO (0)")
        elif self.frequency == Frequency.ZERO and self.coupon_rate != 0:
            raise InvalidBondError("Frequency ZERO (0) requires coupon_rate == 0")

        self._validate_sorted_dates(
            [item.effective_date for item in self.step_up_schedule],
            "step_up_schedule",
            min_date=self.issue_date,
            max_date=self.maturity_date,
            inclusive_min=True,
        )
        if self.bond_type == BondType.STEP_UP and not self.step_up_schedule:
            raise InvalidBondError("STEP_UP bond requires a non-empty step_up_schedule")

        if self.amortization_schedule:
            self._validate_sorted_dates(
                [item.payment_date for item in self.amortization_schedule],
                "amortization_schedule",
                min_date=self.issue_date,
                max_date=self.maturity_date,
                inclusive_min=False,
            )
            total_amort = sum((item.principal_amount for item in self.amortization_schedule), Decimal(0))
            if total_amort != self.face_value:
                raise InvalidBondError(
                    f"Amortization principal sum ({total_amort}) must equal face_value ({self.face_value})"
                )
        elif self.bond_type == BondType.AMORTIZING:
            raise InvalidBondError("AMORTIZING bond requires a non-empty amortization_schedule")

        self._validate_sorted_dates(
            [item.exercise_date for item in self.call_schedule],
            "call_schedule",
            min_date=self.issue_date,
            max_date=self.maturity_date,
            inclusive_min=False,
        )
        self._validate_sorted_dates(
            [item.exercise_date for item in self.put_schedule],
            "put_schedule",
            min_date=self.issue_date,
            max_date=self.maturity_date,
            inclusive_min=False,
        )
        if self.bond_type in (BondType.CALLABLE, BondType.CALLABLE_PUTTABLE) and not self.call_schedule:
            raise InvalidBondError(f"{self.bond_type.value} bond requires a non-empty call_schedule")
        if self.bond_type in (BondType.PUTTABLE, BondType.CALLABLE_PUTTABLE) and not self.put_schedule:
            raise InvalidBondError(f"{self.bond_type.value} bond requires a non-empty put_schedule")

    @staticmethod
    def _validate_sorted_dates(
        dates: list[date],
        label: str,
        *,
        min_date: date,
        max_date: date,
        inclusive_min: bool,
    ) -> None:
        prev: date | None = None
        for d in dates:
            too_early = d < min_date if inclusive_min else d <= min_date
            if too_early or d > max_date:
                raise InvalidBondError(f"{label} date {d} out of bounds ({min_date}, {max_date}]")
            if prev is not None and d <= prev:
                raise InvalidBondError(f"{label} dates must be strictly increasing ({prev}, {d})")
            prev = d


class FixedCouponBond(Bond):
    """Convenience model defaulting bond_type to FIXED."""

    bond_type: BondType = BondType.FIXED


class ZeroCouponBond(Bond):
    """Convenience model defaulting bond_type to ZERO_COUPON with coupon_rate=0 and frequency=0."""

    bond_type: BondType = BondType.ZERO_COUPON
    coupon_rate: Decimal = Decimal("0")
    frequency: Frequency = Frequency.ZERO


class StepUpBond(Bond):
    """Convenience model defaulting bond_type to STEP_UP."""

    bond_type: BondType = BondType.STEP_UP


class AmortizingBond(Bond):
    """Convenience model defaulting bond_type to AMORTIZING."""

    bond_type: BondType = BondType.AMORTIZING


class CallableBond(Bond):
    """Convenience model defaulting bond_type to CALLABLE."""

    bond_type: BondType = BondType.CALLABLE


class PuttableBond(Bond):
    """Convenience model defaulting bond_type to PUTTABLE."""

    bond_type: BondType = BondType.PUTTABLE
