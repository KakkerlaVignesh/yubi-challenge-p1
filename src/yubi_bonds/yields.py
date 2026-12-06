"""Yield solvers (Newton-Raphson + Brent fallback), XIRR, YTC/YTP/YTW, ZeroCurve, and Z-spread."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from enum import Enum
from pathlib import Path
from typing import Callable

from yubi_bonds.calendars import HolidayCalendar
from yubi_bonds.cashflows import (
    CashFlow,
    compute_accrued_interest,
    generate_cashflows,
    get_settlement_cashflows,
)
from yubi_bonds.daycount import year_fraction
from yubi_bonds.exceptions import InvalidBondError, InvalidMarketDataError, NoSolutionError
from yubi_bonds.instruments import Bond
from yubi_bonds.pricing import (
    Compounding,
    PriceResult,
    PriceType,
    compute_flow_times,
    price_from_timed_flows,
    resolve_compounding_frequency,
)
from yubi_bonds.schedule import Frequency


class InterpolationMethod(str, Enum):
    """Zero-curve interpolation methods."""

    LINEAR_ZERO = "LINEAR_ZERO"
    LOG_LINEAR_DF = "LOG_LINEAR_DF"


@dataclass(frozen=True)
class OptionYieldSummary:
    """Yield-to-maturity, yield-to-call, yield-to-put, and yield-to-worst summary."""

    ytm: Decimal
    call_yields: dict[date, Decimal]
    put_yields: dict[date, Decimal]
    ytc: Decimal | None
    ytp: Decimal | None
    ytw: Decimal
    worst_workout_date: date


@dataclass(frozen=True)
class ZeroCurve:
    """Immutable zero-coupon yield curve with linear-zero or log-linear-DF interpolation."""

    tenors: tuple[Decimal, ...]
    zero_rates: tuple[Decimal, ...]
    interpolation: InterpolationMethod = InterpolationMethod.LINEAR_ZERO
    compounding: Compounding = Compounding.CONTINUOUS

    def __post_init__(self) -> None:
        if len(self.tenors) == 0 or len(self.tenors) != len(self.zero_rates):
            raise InvalidMarketDataError("ZeroCurve tenors and zero_rates must be non-empty and equal length")
        prev: Decimal | None = None
        for t in self.tenors:
            if t <= 0:
                raise InvalidMarketDataError(f"ZeroCurve tenor must be > 0, got {t}")
            if prev is not None and t <= prev:
                raise InvalidMarketDataError(f"ZeroCurve tenors must be strictly increasing ({prev}, {t})")
            prev = t

    @classmethod
    def from_csv(
        cls,
        path: str | Path,
        *,
        interpolation: InterpolationMethod = InterpolationMethod.LINEAR_ZERO,
        compounding: Compounding = Compounding.CONTINUOUS,
    ) -> ZeroCurve:
        """Load a ZeroCurve from a CSV with tenor and rate columns."""
        file_path = Path(path)
        if not file_path.exists():
            raise InvalidMarketDataError(f"Curve CSV not found: {file_path}")
        tenors: list[Decimal] = []
        rates: list[Decimal] = []
        with file_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames:
                raise InvalidMarketDataError(f"Curve CSV {file_path} has no header")
            cols = {c.strip().lower(): c for c in reader.fieldnames}
            t_col = cols.get("tenor") or cols.get("tenor_years")
            r_col = cols.get("rate") or cols.get("zero_rate")
            if not t_col or not r_col:
                raise InvalidMarketDataError(
                    f"Curve CSV must have tenor/tenor_years and rate/zero_rate columns, got {reader.fieldnames}"
                )
            for row in reader:
                try:
                    tenors.append(Decimal(str(row[t_col]).strip()))
                    rates.append(Decimal(str(row[r_col]).strip()))
                except Exception as exc:
                    raise InvalidMarketDataError(f"Malformed curve CSV row {row}: {exc}") from exc
        return cls(
            tenors=tuple(tenors),
            zero_rates=tuple(rates),
            interpolation=interpolation,
            compounding=compounding,
        )

    def _base_df(self, tenor: Decimal, rate: Decimal) -> Decimal:
        """Compute discount factor for a single (tenor, zero_rate) point."""
        if self.compounding == Compounding.CONTINUOUS:
            return (-rate * tenor).exp()
        if self.compounding == Compounding.ANNUAL_EFFECTIVE:
            return (Decimal(1) + rate) ** (-tenor)
        if self.compounding == Compounding.PERIODIC:
            return (Decimal(1) + rate / Decimal(2)) ** (-(Decimal(2) * tenor))
        return Decimal(1) / (Decimal(1) + rate * tenor)

    def discount_factor(self, t_years: Decimal, spread: Decimal = Decimal(0)) -> Decimal:
        """Interpolate discount factor at maturity `t_years` with optional spread (decimal)."""
        if t_years <= 0:
            return Decimal(1)
        if self.interpolation == InterpolationMethod.LINEAR_ZERO:
            r = self.zero_rate(t_years) + spread
            if self.compounding == Compounding.CONTINUOUS:
                return (-r * t_years).exp()
            if self.compounding == Compounding.ANNUAL_EFFECTIVE:
                return (Decimal(1) + r) ** (-t_years)
            if self.compounding == Compounding.PERIODIC:
                return (Decimal(1) + r / Decimal(2)) ** (-(Decimal(2) * t_years))
            return Decimal(1) / (Decimal(1) + r * t_years)

        # LOG_LINEAR_DF: interpolate ln(DF(t)) linearly across tenors, flat zero rate outside range
        df_base = self._log_linear_base_df(t_years)
        if spread == 0:
            return df_base
        return df_base * (-spread * t_years).exp()

    def _log_linear_base_df(self, t: Decimal) -> Decimal:
        """Interpolate base discount factor log-linearly on tenor."""
        if t <= self.tenors[0]:
            return self._base_df(t, self.zero_rates[0])
        if t >= self.tenors[-1]:
            return self._base_df(t, self.zero_rates[-1])
        for i in range(len(self.tenors) - 1):
            t0, t1 = self.tenors[i], self.tenors[i + 1]
            if t0 <= t <= t1:
                ln_df0 = self._base_df(t0, self.zero_rates[i]).ln()
                ln_df1 = self._base_df(t1, self.zero_rates[i + 1]).ln()
                w = (t - t0) / (t1 - t0)
                return (ln_df0 + w * (ln_df1 - ln_df0)).exp()
        return self._base_df(t, self.zero_rates[-1])

    def zero_rate(self, t_years: Decimal) -> Decimal:
        """Interpolate zero rate at `t_years` (flat extrapolation outside curve bounds)."""
        if t_years <= self.tenors[0]:
            return self.zero_rates[0]
        if t_years >= self.tenors[-1]:
            return self.zero_rates[-1]
        if self.interpolation == InterpolationMethod.LINEAR_ZERO:
            for i in range(len(self.tenors) - 1):
                t0, t1 = self.tenors[i], self.tenors[i + 1]
                if t0 <= t_years <= t1:
                    w = (t_years - t0) / (t1 - t0)
                    return self.zero_rates[i] + w * (self.zero_rates[i + 1] - self.zero_rates[i])
        df = self._log_linear_base_df(t_years)
        return -(df.ln()) / t_years


def _brent_decimal(
    fn: Callable[[Decimal], Decimal],
    lo: Decimal,
    hi: Decimal,
    tol: Decimal,
    max_iter: int = 100,
) -> Decimal:
    """Safeguarded pure-Decimal Brent-Dekker root finder on bracket [lo, hi]."""
    a, b = lo, hi
    fa, fb = fn(a), fn(b)
    if fa == 0:
        return a
    if fb == 0:
        return b
    if fa * fb > 0:
        raise NoSolutionError(f"Root not bracketed on [{lo}, {hi}]: f(lo)={fa}, f(hi)={fb}")

    c, fc = a, fa
    d = b - a
    e = d
    two = Decimal(2)
    three = Decimal(3)

    for _ in range(max_iter):
        if fb * fc > 0:
            c, fc = a, fa
            d = b - a
            e = d
        if abs(fc) < abs(fb):
            a, b, c = b, c, b
            fa, fb, fc = fb, fc, fb

        tol_act = tol * max(Decimal(1), abs(b))
        m = (c - b) / two
        if abs(m) <= tol_act or fb == 0:
            return b

        if abs(e) >= tol_act and abs(fa) > abs(fb):
            s = fb / fa
            if a == c:
                p = two * m * s
                q = Decimal(1) - s
            else:
                q_val = fa / fc
                r_val = fb / fc
                p = s * (two * m * q_val * (q_val - r_val) - (b - a) * (r_val - Decimal(1)))
                q = (q_val - Decimal(1)) * (r_val - Decimal(1)) * (s - Decimal(1))
            if p > 0:
                q = -q
            p = abs(p)
            cond1 = two * p < three * m * q - abs(tol_act * q)
            cond2 = p < abs(e * q / two)
            if q != 0 and cond1 and cond2:
                e = d
                d = p / q
            else:
                d = m
                e = m
        else:
            d = m
            e = m

        a, fa = b, fb
        b = b + (d if abs(d) > tol_act else (tol_act if m > 0 else -tol_act))
        fb = fn(b)

    raise NoSolutionError(f"Brent solver did not converge within {max_iter} iterations")


def _solve_newton_brent(
    fn_and_deriv: Callable[[Decimal], tuple[Decimal, Decimal]],
    fn_only: Callable[[Decimal], Decimal],
    *,
    initial_guess: Decimal,
    domain_min: Decimal,
    domain_max: Decimal,
    tol: Decimal = Decimal("1e-13"),
    max_iter: int = 60,
) -> Decimal:
    """Solve f(y)=0 via Newton-Raphson safeguarded by Brent bracketing fallback."""
    x = min(max(initial_guess, domain_min), domain_max)
    lo: Decimal | None = None
    hi: Decimal | None = None
    f_lo: Decimal | None = None
    f_hi: Decimal | None = None

    for _ in range(max_iter):
        try:
            fx, dfx = fn_and_deriv(x)
        except NoSolutionError:
            break
        if abs(fx) <= tol:
            if dfx != 0 and abs(fx / dfx) <= tol:
                return x
            if dfx == 0:
                return x

        if fx > 0:
            if lo is None or x > lo:
                lo, f_lo = x, fx
        else:
            if hi is None or x < hi:
                hi, f_hi = x, fx

        if dfx != 0:
            cand = x - fx / dfx
            in_domain = domain_min <= cand <= domain_max
            in_bracket = (lo is None or cand > lo) and (hi is None or cand < hi)
            if in_domain and in_bracket:
                if abs(cand - x) <= tol and abs(fx) <= tol * Decimal(10):
                    return cand
                x = cand
                continue

        if lo is not None and hi is not None:
            return _brent_decimal(fn_only, lo, hi, tol=tol)
        step = Decimal("0.05")
        x = min(max(x + (step if fx > 0 else -step), domain_min), domain_max)

    lo_b, hi_b = _find_bracket(fn_only, domain_min, domain_max, initial_guess)
    return _brent_decimal(fn_only, lo_b, hi_b, tol=tol)


def _find_bracket(
    fn: Callable[[Decimal], Decimal],
    domain_min: Decimal,
    domain_max: Decimal,
    center: Decimal,
) -> tuple[Decimal, Decimal]:
    """Locate a sign-changing bracket [lo, hi] within [domain_min, domain_max]."""
    probe_points = sorted(
        {
            domain_min,
            min(max(Decimal("-0.5"), domain_min), domain_max),
            min(max(Decimal("-0.1"), domain_min), domain_max),
            min(max(Decimal("0.0"), domain_min), domain_max),
            min(max(center, domain_min), domain_max),
            min(max(Decimal("0.1"), domain_min), domain_max),
            min(max(Decimal("0.5"), domain_min), domain_max),
            min(max(Decimal("1.0"), domain_min), domain_max),
            min(max(Decimal("5.0"), domain_min), domain_max),
            domain_max,
        }
    )
    vals: list[tuple[Decimal, Decimal]] = []
    for pt in probe_points:
        try:
            vals.append((pt, fn(pt)))
        except NoSolutionError:
            continue
    for i in range(len(vals) - 1):
        x0, f0 = vals[i]
        x1, f1 = vals[i + 1]
        if f0 == 0:
            return x0, x0
        if f1 == 0:
            return x1, x1
        if f0 * f1 < 0:
            return x0, x1
    raise NoSolutionError("Unable to bracket yield for given price")


def _domain_bounds(
    compounding: Compounding,
    freq: int,
    max_t_years: Decimal,
) -> tuple[Decimal, Decimal]:
    """Compute safe solver domain bounds for yield."""
    eps = Decimal("1e-6")
    if compounding == Compounding.PERIODIC:
        return -Decimal(freq) + eps, Decimal("50")
    if compounding == Compounding.ANNUAL_EFFECTIVE:
        return Decimal("-1") + eps, Decimal("50")
    if compounding == Compounding.SIMPLE:
        low = (-Decimal(1) / max_t_years) + eps if max_t_years > 0 else Decimal("-0.99")
        return max(low, Decimal("-10")), Decimal("50")
    return Decimal("-10"), Decimal("50")


def yield_from_price(
    bond: Bond,
    settlement_date: date,
    price: Decimal | str | float,
    *,
    price_type: PriceType = PriceType.CLEAN,
    compounding: Compounding = Compounding.PERIODIC,
    compounding_frequency: int | None = None,
    simple_last_period: bool = False,
    tol: Decimal = Decimal("1e-12"),
    extra_calendars: dict[str, HolidayCalendar] | None = None,
) -> Decimal:
    """Solve bond yield from clean or dirty price using Newton-Raphson with Brent fallback."""
    px = price if isinstance(price, Decimal) else Decimal(str(price))
    freq = resolve_compounding_frequency(bond, compounding_frequency)
    flows, accrued_res = get_settlement_cashflows(
        bond, settlement_date, extra_calendars=extra_calendars
    )
    target_dirty = px + accrued_res.accrued_interest if price_type == PriceType.CLEAN else px
    if target_dirty <= 0:
        raise NoSolutionError(f"Target dirty price must be positive, got {target_dirty}")

    _, timed_flows = compute_flow_times(bond, settlement_date, flows, accrued_res, freq)
    max_t_yr = max(t_yr for _, _, t_yr in timed_flows)
    dom_min, dom_max = _domain_bounds(compounding, freq, max_t_yr)
    solver_tol = min(tol, Decimal("1e-13"))

    def eval_fn_deriv(y: Decimal) -> tuple[Decimal, Decimal]:
        p, dp, _, _ = price_from_timed_flows(
            timed_flows, y, freq, compounding, simple_last_period=simple_last_period
        )
        return p - target_dirty, dp

    def eval_fn(y: Decimal) -> Decimal:
        p, _, _, _ = price_from_timed_flows(
            timed_flows, y, freq, compounding, simple_last_period=simple_last_period
        )
        return p - target_dirty

    guess = bond.coupon_rate if bond.coupon_rate > 0 else Decimal("0.07")
    return _solve_newton_brent(
        eval_fn_deriv,
        eval_fn,
        initial_guess=guess,
        domain_min=dom_min,
        domain_max=dom_max,
        tol=solver_tol,
    )


def xirr_act_365(
    bond: Bond,
    settlement_date: date,
    price: Decimal | str | float,
    *,
    price_type: PriceType = PriceType.CLEAN,
    tol: Decimal = Decimal("1e-12"),
    extra_calendars: dict[str, HolidayCalendar] | None = None,
) -> Decimal:
    """Compute Indian retail XIRR-style ACT/365 annual effective yield."""
    px = price if isinstance(price, Decimal) else Decimal(str(price))
    flows, accrued_res = get_settlement_cashflows(
        bond, settlement_date, extra_calendars=extra_calendars
    )
    target_dirty = px + accrued_res.accrued_interest if price_type == PriceType.CLEAN else px
    if target_dirty <= 0:
        raise NoSolutionError(f"Target dirty price must be positive, got {target_dirty}")

    timed_xirr: list[tuple[Decimal, Decimal]] = [
        (cf.total_amount, Decimal((cf.payment_date - settlement_date).days) / Decimal(365))
        for cf in flows
    ]

    def eval_fn_deriv(r: Decimal) -> tuple[Decimal, Decimal]:
        base = Decimal(1) + r
        if base <= 0:
            raise NoSolutionError("1 + r <= 0 in XIRR")
        inv = Decimal(1) / base
        pv = Decimal(0)
        dpv = Decimal(0)
        for amt, t_yr in timed_xirr:
            df = base ** (-t_yr)
            pv += amt * df
            dpv += -t_yr * amt * df * inv
        return pv - target_dirty, dpv

    def eval_fn(r: Decimal) -> Decimal:
        return eval_fn_deriv(r)[0]

    guess = bond.coupon_rate if bond.coupon_rate > 0 else Decimal("0.07")
    return _solve_newton_brent(
        eval_fn_deriv,
        eval_fn,
        initial_guess=guess,
        domain_min=Decimal("-0.999999"),
        domain_max=Decimal("50"),
        tol=min(tol, Decimal("1e-13")),
    )


def _build_workout_bond(bond: Bond, exercise_date: date, call_or_put_price: Decimal) -> Bond:
    """Create a synthetic bond terminating on `exercise_date` with redemption `call_or_put_price`."""
    all_flows = generate_cashflows(bond)
    outstanding_at_ex = bond.face_value
    remaining_amort: list[dict[str, object]] = []
    for cf in all_flows:
        if cf.accrual_end < exercise_date and cf.principal_amount > 0:
            outstanding_at_ex -= cf.principal_amount
            remaining_amort.append(
                {"payment_date": cf.accrual_end, "principal_amount": cf.principal_amount}
            )
    redemption = outstanding_at_ex * (call_or_put_price / Decimal("100"))
    # Preserve exact call redemption via face/amortization on non-amortizing or amortizing bonds
    if not remaining_amort:
        return Bond(
            bond_id=f"{bond.bond_id}@WORKOUT({exercise_date})",
            face_value=redemption,
            coupon_rate=bond.coupon_rate * (outstanding_at_ex / redemption) if redemption > 0 else Decimal(0),
            frequency=bond.frequency,
            day_count=bond.day_count,
            business_day_convention=bond.business_day_convention,
            calendar=bond.calendar,
            issue_date=bond.issue_date,
            first_coupon_date=bond.first_coupon_date if bond.first_coupon_date and bond.first_coupon_date <= exercise_date else None,
            maturity_date=exercise_date,
            settlement_lag=bond.settlement_lag,
            record_date_days=bond.record_date_days,
            eom=bond.eom,
            generation_rule=bond.generation_rule,
            stub_type=bond.stub_type,
        )
    raise InvalidBondError("Workout bond construction on amortizing schedules not supported directly")


def _solve_truncated_workout_yield(
    bond: Bond,
    settlement_date: date,
    target_dirty: Decimal,
    exercise_date: date,
    exercise_price_per_100: Decimal,
    *,
    compounding: Compounding,
    compounding_frequency: int | None,
    extra_calendars: dict[str, HolidayCalendar] | None,
) -> Decimal:
    """Compute yield to a specific call or put exercise date."""
    freq = resolve_compounding_frequency(bond, compounding_frequency)
    all_flows = generate_cashflows(bond, extra_calendars=extra_calendars)
    accrued_res = compute_accrued_interest(
        bond, settlement_date, flows=all_flows, extra_calendars=extra_calendars
    )
    future_flows = [cf for cf in all_flows if cf.payment_date > settlement_date]
    workout_flows: list[CashFlow] = []
    outstanding = bond.face_value
    for cf in all_flows:
        if cf.accrual_end <= exercise_date:
            outstanding -= cf.principal_amount

    for cf in future_flows:
        if cf.accrual_end < exercise_date:
            workout_flows.append(cf)
        elif cf.accrual_end == exercise_date or cf.payment_date == exercise_date:
            redemption = cf.outstanding_principal * (exercise_price_per_100 / Decimal("100"))
            workout_flows.append(
                CashFlow(
                    period_index=cf.period_index,
                    accrual_start=cf.accrual_start,
                    accrual_end=cf.accrual_end,
                    payment_date=cf.payment_date,
                    outstanding_principal=cf.outstanding_principal,
                    coupon_rate=cf.coupon_rate,
                    accrual_fraction=cf.accrual_fraction,
                    coupon_amount=cf.coupon_amount,
                    principal_amount=redemption,
                    ex_coupon_date=cf.ex_coupon_date,
                    is_stub=cf.is_stub,
                    stub_position=cf.stub_position,
                    notional_periods=cf.notional_periods,
                )
            )
            break
        else:
            # Exercise occurs mid-period: pay accrued coupon to exercise_date + redemption
            stub_dcf = (
                year_fraction(
                    cf.accrual_start,
                    exercise_date,
                    bond.day_count,
                    ref_start=cf.accrual_start,
                    ref_end=cf.accrual_end,
                    frequency=freq,
                    termination_date=exercise_date,
                )
                if bond.frequency != Frequency.ZERO
                else Decimal(0)
            )
            stub_coupon = cf.outstanding_principal * cf.coupon_rate * stub_dcf
            redemption = cf.outstanding_principal * (exercise_price_per_100 / Decimal("100"))
            workout_flows.append(
                CashFlow(
                    period_index=cf.period_index,
                    accrual_start=cf.accrual_start,
                    accrual_end=exercise_date,
                    payment_date=exercise_date,
                    outstanding_principal=cf.outstanding_principal,
                    coupon_rate=cf.coupon_rate,
                    accrual_fraction=stub_dcf,
                    coupon_amount=stub_coupon,
                    principal_amount=redemption,
                    ex_coupon_date=None,
                    is_stub=True,
                    stub_position="last",
                    notional_periods=cf.notional_periods,
                )
            )
            break

    if not workout_flows:
        raise InvalidBondError(f"No cash flows remain before exercise date {exercise_date}")

    _, timed_flows = compute_flow_times(
        bond, settlement_date, tuple(workout_flows), accrued_res, freq
    )
    max_t_yr = max(t_yr for _, _, t_yr in timed_flows)
    dom_min, dom_max = _domain_bounds(compounding, freq, max_t_yr)

    def eval_fn_deriv(y: Decimal) -> tuple[Decimal, Decimal]:
        p, dp, _, _ = price_from_timed_flows(timed_flows, y, freq, compounding)
        return p - target_dirty, dp

    return _solve_newton_brent(
        eval_fn_deriv,
        lambda y: eval_fn_deriv(y)[0],
        initial_guess=bond.coupon_rate if bond.coupon_rate > 0 else Decimal("0.07"),
        domain_min=dom_min,
        domain_max=dom_max,
    )


def yield_to_worst(
    bond: Bond,
    settlement_date: date,
    price: Decimal | str | float,
    *,
    price_type: PriceType = PriceType.CLEAN,
    compounding: Compounding = Compounding.PERIODIC,
    compounding_frequency: int | None = None,
    extra_calendars: dict[str, HolidayCalendar] | None = None,
) -> OptionYieldSummary:
    """Compute YTM, YTC (all call dates), YTP (all put dates), and Yield-to-Worst."""
    px = price if isinstance(price, Decimal) else Decimal(str(price))
    _, accrued_res = get_settlement_cashflows(
        bond, settlement_date, extra_calendars=extra_calendars
    )
    target_dirty = px + accrued_res.accrued_interest if price_type == PriceType.CLEAN else px
    ytm = yield_from_price(
        bond,
        settlement_date,
        target_dirty,
        price_type=PriceType.DIRTY,
        compounding=compounding,
        compounding_frequency=compounding_frequency,
        extra_calendars=extra_calendars,
    )

    call_yields: dict[date, Decimal] = {}
    for entry in bond.call_schedule:
        if entry.exercise_date > settlement_date:
            call_yields[entry.exercise_date] = _solve_truncated_workout_yield(
                bond,
                settlement_date,
                target_dirty,
                entry.exercise_date,
                entry.price,
                compounding=compounding,
                compounding_frequency=compounding_frequency,
                extra_calendars=extra_calendars,
            )

    put_yields: dict[date, Decimal] = {}
    for entry in bond.put_schedule:
        if entry.exercise_date > settlement_date:
            put_yields[entry.exercise_date] = _solve_truncated_workout_yield(
                bond,
                settlement_date,
                target_dirty,
                entry.exercise_date,
                entry.price,
                compounding=compounding,
                compounding_frequency=compounding_frequency,
                extra_calendars=extra_calendars,
            )

    ytc = min(call_yields.values()) if call_yields else None
    ytp = max(put_yields.values()) if put_yields else None
    candidates: list[tuple[Decimal, date]] = [(ytm, bond.maturity_date)]
    for d, y in call_yields.items():
        candidates.append((y, d))
    ytw, worst_date = min(candidates, key=lambda item: (item[0], item[1]))
    return OptionYieldSummary(
        ytm=ytm,
        call_yields=call_yields,
        put_yields=put_yields,
        ytc=ytc,
        ytp=ytp,
        ytw=ytw,
        worst_workout_date=worst_date,
    )


def price_on_curve(
    bond: Bond,
    settlement_date: date,
    curve: ZeroCurve,
    *,
    credit_spread_bps: Decimal | str | float = Decimal(0),
    extra_calendars: dict[str, HolidayCalendar] | None = None,
) -> PriceResult:
    """Price a bond off a ZeroCurve plus an optional credit spread in basis points."""
    spread_bps = (
        credit_spread_bps if isinstance(credit_spread_bps, Decimal) else Decimal(str(credit_spread_bps))
    )
    spread = spread_bps / Decimal("10000")
    freq = resolve_compounding_frequency(bond)
    flows, accrued_res = get_settlement_cashflows(
        bond, settlement_date, extra_calendars=extra_calendars
    )
    w, timed_flows = compute_flow_times(bond, settlement_date, flows, accrued_res, freq)

    dirty = Decimal(0)
    discounted = []
    for cf, t_per, t_yr in timed_flows:
        df = curve.discount_factor(t_yr, spread=spread)
        pv = cf.total_amount * df
        dirty += pv
        from yubi_bonds.pricing import DiscountedFlow

        discounted.append(
            DiscountedFlow(
                cashflow=cf,
                time_periods=t_per,
                time_years=t_yr,
                discount_factor=df,
                present_value=pv,
            )
        )
    clean = dirty - accrued_res.accrued_interest
    return PriceResult(
        bond_id=bond.bond_id,
        settlement_date=settlement_date,
        yield_rate=spread,
        compounding=curve.compounding,
        dirty_price=dirty,
        clean_price=clean,
        accrued_interest=accrued_res.accrued_interest,
        is_ex_coupon=accrued_res.is_ex_coupon,
        first_period_fraction=w,
        discounted_flows=tuple(discounted),
    )


def z_spread(
    bond: Bond,
    settlement_date: date,
    price: Decimal | str | float,
    curve: ZeroCurve,
    *,
    price_type: PriceType = PriceType.CLEAN,
    tol: Decimal = Decimal("1e-12"),
    extra_calendars: dict[str, HolidayCalendar] | None = None,
) -> Decimal:
    """Solve zero-volatility credit spread (Z-spread, returned in decimal) over `curve`."""
    px = price if isinstance(price, Decimal) else Decimal(str(price))
    freq = resolve_compounding_frequency(bond)
    flows, accrued_res = get_settlement_cashflows(
        bond, settlement_date, extra_calendars=extra_calendars
    )
    target_dirty = px + accrued_res.accrued_interest if price_type == PriceType.CLEAN else px
    if target_dirty <= 0:
        raise NoSolutionError(f"Target dirty price must be positive, got {target_dirty}")
    _, timed_flows = compute_flow_times(bond, settlement_date, flows, accrued_res, freq)

    def eval_fn_deriv(s: Decimal) -> tuple[Decimal, Decimal]:
        pv = Decimal(0)
        dpv = Decimal(0)
        for cf, _, t_yr in timed_flows:
            df = curve.discount_factor(t_yr, spread=s)
            amt = cf.total_amount
            pv += amt * df
            if curve.compounding == Compounding.CONTINUOUS or curve.interpolation == InterpolationMethod.LOG_LINEAR_DF:
                dpv += -t_yr * amt * df
            elif curve.compounding == Compounding.ANNUAL_EFFECTIVE:
                r = curve.zero_rate(t_yr) + s
                dpv += -t_yr * amt * df / (Decimal(1) + r)
            elif curve.compounding == Compounding.PERIODIC:
                r = curve.zero_rate(t_yr) + s
                dpv += -t_yr * amt * df / (Decimal(1) + r / Decimal(2))
            else:
                r = curve.zero_rate(t_yr) + s
                dpv += -t_yr * amt * df / (Decimal(1) + r * t_yr)
        return pv - target_dirty, dpv

    return _solve_newton_brent(
        eval_fn_deriv,
        lambda s: eval_fn_deriv(s)[0],
        initial_guess=Decimal("0.01"),
        domain_min=Decimal("-0.5"),
        domain_max=Decimal("10"),
        tol=min(tol, Decimal("1e-13")),
    )
