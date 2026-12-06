"""Deterministic high-throughput vectorized NumPy batch pricing and benchmarking."""

from __future__ import annotations

import concurrent.futures
import multiprocessing
import os
import platform
import time
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Sequence

import numpy as np

from yubi_bonds.calendars import HolidayCalendar
from yubi_bonds.cashflows import get_settlement_cashflows
from yubi_bonds.exceptions import InvalidBondError, InvalidConventionError, NoSolutionError
from yubi_bonds.instruments import Bond
from yubi_bonds.pricing import Compounding, compute_flow_times, price_bond, resolve_compounding_frequency
from yubi_bonds.schedule import Frequency
from yubi_bonds.yields import InterpolationMethod, ZeroCurve, yield_from_price


@dataclass(frozen=True)
class PreparedBatch:
    """Dense padded NumPy cash-flow arrays for N bonds."""

    bond_ids: tuple[str, ...]
    cf_amounts: np.ndarray  # (N, K)
    t_periods: np.ndarray   # (N, K)
    t_years: np.ndarray     # (N, K)
    mask: np.ndarray        # (N, K) bool
    accrued: np.ndarray     # (N,)
    freqs: np.ndarray       # (N,)
    default_yields: np.ndarray  # (N,)


@dataclass(frozen=True)
class BatchPriceResult:
    """Deterministic N x M scenario pricing matrices."""

    bond_ids: tuple[str, ...]
    scenarios: np.ndarray      # (M,)
    dirty_prices: np.ndarray   # (N, M)
    clean_prices: np.ndarray   # (N, M)
    accrued: np.ndarray        # (N,)
    modified_durations: np.ndarray  # (N, M)
    dv01: np.ndarray           # (N, M)


def prepare_batch(
    bonds: Sequence[Bond],
    settlement_date: date,
    *,
    extra_calendars: dict[str, HolidayCalendar] | None = None,
) -> PreparedBatch:
    """Convert N Bond models into deterministic padded NumPy arrays."""
    if not bonds:
        raise InvalidBondError("Batch requires at least one bond")

    rows: list[tuple[str, list[float], list[float], list[float], float, float, float]] = []
    max_k = 1
    for bond in bonds:
        freq = resolve_compounding_frequency(bond)
        flows, acc_res = get_settlement_cashflows(
            bond, settlement_date, extra_calendars=extra_calendars
        )
        _, timed = compute_flow_times(bond, settlement_date, flows, acc_res, freq)
        amts = [float(cf.total_amount) for cf, _, _ in timed]
        t_per = [float(tp) for _, tp, _ in timed]
        t_yr = [float(ty) for _, _, ty in timed]
        max_k = max(max_k, len(amts))
        rows.append(
            (
                bond.bond_id,
                amts,
                t_per,
                t_yr,
                float(acc_res.accrued_interest),
                float(freq),
                float(bond.coupon_rate) if bond.coupon_rate > 0 else 0.07,
            )
        )

    n = len(rows)
    cf_amounts = np.zeros((n, max_k), dtype=np.float64)
    t_periods = np.zeros((n, max_k), dtype=np.float64)
    t_years = np.zeros((n, max_k), dtype=np.float64)
    mask = np.zeros((n, max_k), dtype=bool)
    accrued = np.zeros(n, dtype=np.float64)
    freqs = np.zeros(n, dtype=np.float64)
    default_yields = np.zeros(n, dtype=np.float64)
    bond_ids: list[str] = []

    for i, (bid, amts, tp, ty, acc, frq, dy) in enumerate(rows):
        k = len(amts)
        bond_ids.append(bid)
        cf_amounts[i, :k] = amts
        t_periods[i, :k] = tp
        t_years[i, :k] = ty
        mask[i, :k] = True
        accrued[i] = acc
        freqs[i] = frq
        default_yields[i] = dy

    return PreparedBatch(
        bond_ids=tuple(bond_ids),
        cf_amounts=cf_amounts,
        t_periods=t_periods,
        t_years=t_years,
        mask=mask,
        accrued=accrued,
        freqs=freqs,
        default_yields=default_yields,
    )


def _price_prepared_yields(
    prepared: PreparedBatch,
    base_yields: np.ndarray,
    yield_shocks: np.ndarray,
    compounding: Compounding,
) -> BatchPriceResult:
    """Vectorized N x M pricing over prepared arrays."""
    y_mat = base_yields[:, None] + yield_shocks[None, :]  # (N, M)
    t_per = prepared.t_periods[:, None, :]                # (N, 1, K)
    t_yr = prepared.t_years[:, None, :]                   # (N, 1, K)
    msk = prepared.mask[:, None, :]                       # (N, 1, K)
    amts = prepared.cf_amounts[:, None, :]                # (N, 1, K)

    if compounding == Compounding.PERIODIC:
        f = prepared.freqs[:, None, None]
        base = 1.0 + y_mat[:, :, None] / f
        if np.any(base <= 0):
            raise NoSolutionError("Periodic compounding undefined where 1 + y/f <= 0")
        df = np.where(msk, np.power(base, -t_per), 0.0)
        d1 = np.where(msk, -(t_yr / base) * df, 0.0)
    elif compounding == Compounding.ANNUAL_EFFECTIVE:
        base = 1.0 + y_mat[:, :, None]
        if np.any(base <= 0):
            raise NoSolutionError("Annual effective compounding undefined where 1 + y <= 0")
        df = np.where(msk, np.power(base, -t_yr), 0.0)
        d1 = np.where(msk, -(t_yr / base) * df, 0.0)
    elif compounding == Compounding.SIMPLE:
        denom = 1.0 + y_mat[:, :, None] * t_yr
        if np.any(msk & (denom <= 0)):
            raise NoSolutionError("Simple discounting undefined where 1 + y*T <= 0")
        safe_denom = np.where(msk, denom, 1.0)
        df = np.where(msk, 1.0 / safe_denom, 0.0)
        d1 = np.where(msk, -t_yr * (df * df), 0.0)
    elif compounding == Compounding.CONTINUOUS:
        df = np.where(msk, np.exp(-y_mat[:, :, None] * t_yr), 0.0)
        d1 = np.where(msk, -t_yr * df, 0.0)
    else:
        raise InvalidConventionError(f"Unsupported compounding: {compounding}")

    dirty = np.sum(amts * df, axis=2)
    dp_dy = np.sum(amts * d1, axis=2)
    clean = dirty - prepared.accrued[:, None]
    mod_dur = -dp_dy / dirty
    dv01 = -dp_dy * 1e-4
    return BatchPriceResult(
        bond_ids=prepared.bond_ids,
        scenarios=yield_shocks.copy(),
        dirty_prices=dirty,
        clean_prices=clean,
        accrued=prepared.accrued.copy(),
        modified_durations=mod_dur,
        dv01=dv01,
    )


def _price_shard_worker(
    args: tuple[
        tuple[Bond, ...],
        date,
        np.ndarray,
        np.ndarray,
        Compounding,
    ],
) -> BatchPriceResult:
    """Top-level picklable shard worker for deterministic multiprocessing."""
    bonds_chunk, settlement_date, base_chunk, shocks, compounding = args
    prepared = prepare_batch(bonds_chunk, settlement_date)
    return _price_prepared_yields(prepared, base_chunk, shocks, compounding)


def price_batch_scenarios(
    bonds: Sequence[Bond],
    settlement_date: date,
    yield_shocks: Sequence[float] | np.ndarray,
    *,
    base_yields: Sequence[float] | np.ndarray | None = None,
    compounding: Compounding = Compounding.PERIODIC,
    workers: int = 1,
    prepared: PreparedBatch | None = None,
) -> BatchPriceResult:
    """Price N bonds across M yield-shock scenarios in vectorized NumPy (with optional sharding)."""
    shocks = np.asarray(yield_shocks, dtype=np.float64)
    if shocks.ndim != 1 or len(shocks) == 0:
        raise InvalidBondError("yield_shocks must be a non-empty 1D array")

    if workers > 1 and prepared is None and len(bonds) >= workers:
        base_arr = (
            np.asarray(base_yields, dtype=np.float64)
            if base_yields is not None
            else np.array(
                [float(b.coupon_rate) if b.coupon_rate > 0 else 0.07 for b in bonds],
                dtype=np.float64,
            )
        )
        chunks = np.array_split(np.arange(len(bonds)), workers)
        tasks = [
            (
                tuple(bonds[int(i)] for i in idx),
                settlement_date,
                base_arr[idx],
                shocks,
                compounding,
            )
            for idx in chunks
            if len(idx) > 0
        ]
        ctx = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
            parts = list(pool.map(_price_shard_worker, tasks))
        return BatchPriceResult(
            bond_ids=tuple(bid for p in parts for bid in p.bond_ids),
            scenarios=shocks.copy(),
            dirty_prices=np.vstack([p.dirty_prices for p in parts]),
            clean_prices=np.vstack([p.clean_prices for p in parts]),
            accrued=np.concatenate([p.accrued for p in parts]),
            modified_durations=np.vstack([p.modified_durations for p in parts]),
            dv01=np.vstack([p.dv01 for p in parts]),
        )

    prep = prepared if prepared is not None else prepare_batch(bonds, settlement_date)
    if base_yields is not None:
        base_arr = np.asarray(base_yields, dtype=np.float64)
        if len(base_arr) != len(prep.bond_ids):
            raise InvalidBondError("base_yields length must match number of bonds")
    else:
        base_arr = prep.default_yields
    return _price_prepared_yields(prep, base_arr, shocks, compounding)


def price_batch_on_curve(
    bonds: Sequence[Bond],
    settlement_date: date,
    curve: ZeroCurve,
    curve_shifts: Sequence[float] | np.ndarray,
    *,
    prepared: PreparedBatch | None = None,
) -> BatchPriceResult:
    """Vectorized N x M curve-based pricing with parallel curve shifts (decimal)."""
    prep = prepared if prepared is not None else prepare_batch(bonds, settlement_date)
    shifts = np.asarray(curve_shifts, dtype=np.float64)
    if shifts.ndim != 1 or len(shifts) == 0:
        raise InvalidBondError("curve_shifts must be a non-empty 1D array")

    tenors = np.array([float(t) for t in curve.tenors], dtype=np.float64)
    rates = np.array([float(r) for r in curve.zero_rates], dtype=np.float64)
    t_yr = prep.t_years  # (N, K)

    if curve.interpolation == InterpolationMethod.LINEAR_ZERO:
        r_interp = np.interp(t_yr, tenors, rates)  # flat outside range
        r_scen = r_interp[:, None, :] + shifts[None, :, None]
        t_3d = t_yr[:, None, :]
        if curve.compounding == Compounding.CONTINUOUS:
            df = np.where(prep.mask[:, None, :], np.exp(-r_scen * t_3d), 0.0)
            d1 = np.where(prep.mask[:, None, :], -t_3d * df, 0.0)
        elif curve.compounding == Compounding.ANNUAL_EFFECTIVE:
            base = 1.0 + r_scen
            df = np.where(prep.mask[:, None, :], np.power(base, -t_3d), 0.0)
            d1 = np.where(prep.mask[:, None, :], -(t_3d / base) * df, 0.0)
        elif curve.compounding == Compounding.PERIODIC:
            base = 1.0 + r_scen / 2.0
            df = np.where(prep.mask[:, None, :], np.power(base, -2.0 * t_3d), 0.0)
            d1 = np.where(prep.mask[:, None, :], -(t_3d / base) * df, 0.0)
        else:
            denom = 1.0 + r_scen * t_3d
            df = np.where(prep.mask[:, None, :], 1.0 / denom, 0.0)
            d1 = np.where(prep.mask[:, None, :], -t_3d * (df * df), 0.0)
    else:
        # LOG_LINEAR_DF
        base_dfs = np.array(
            [float(curve._base_df(t, r)) for t, r in zip(curve.tenors, curve.zero_rates)],
            dtype=np.float64,
        )
        ln_dfs = np.log(base_dfs)
        ln_interp = np.interp(t_yr, tenors, ln_dfs)
        # Flat zero extrapolation outside [tenors[0], tenors[-1]]
        below = t_yr < tenors[0]
        above = t_yr > tenors[-1]
        if np.any(below):
            ln_interp = np.where(below, -rates[0] * t_yr, ln_interp)
        if np.any(above):
            ln_interp = np.where(above, -rates[-1] * t_yr, ln_interp)
        df_base = np.where(prep.mask, np.exp(ln_interp), 0.0)
        t_3d = t_yr[:, None, :]
        df = np.where(prep.mask[:, None, :], df_base[:, None, :] * np.exp(-shifts[None, :, None] * t_3d), 0.0)
        d1 = np.where(prep.mask[:, None, :], -t_3d * df, 0.0)

    amts = prep.cf_amounts[:, None, :]
    dirty = np.sum(amts * df, axis=2)
    dp_dy = np.sum(amts * d1, axis=2)
    clean = dirty - prep.accrued[:, None]
    return BatchPriceResult(
        bond_ids=prep.bond_ids,
        scenarios=shifts.copy(),
        dirty_prices=dirty,
        clean_prices=clean,
        accrued=prep.accrued.copy(),
        modified_durations=-dp_dy / dirty,
        dv01=-dp_dy * 1e-4,
    )


def run_benchmark(
    n_bonds: int = 2000,
    n_scenarios: int = 10,
    n_single_trials: int = 500,
    output_md: Path | str | None = Path("bench_results.md"),
) -> dict[str, object]:
    """Run single-bond latency and vectorized batch throughput benchmarks."""
    rng = np.random.default_rng(42)
    settle = date(2026, 12, 10)
    sample_bond = Bond(
        bond_id="BENCH-1",
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.075"),
        frequency=Frequency.SEMI_ANNUAL,
        issue_date=date(2024, 6, 15),
        maturity_date=date(2034, 6, 15),
    )

    single_price_ms: list[float] = []
    single_yield_ms: list[float] = []
    for _ in range(n_single_trials):
        t0 = time.perf_counter()
        res = price_bond(sample_bond, settle, Decimal("0.0725"))
        t1 = time.perf_counter()
        yield_from_price(sample_bond, settle, res.clean_price)
        t2 = time.perf_counter()
        single_price_ms.append((t1 - t0) * 1000.0)
        single_yield_ms.append((t2 - t1) * 1000.0)

    bonds: list[Bond] = []
    for i in range(n_bonds):
        mat_year = int(rng.integers(2027, 2046))
        cpn = Decimal(str(round(float(rng.uniform(0.055, 0.105)), 4)))
        freq = Frequency.SEMI_ANNUAL if i % 2 == 0 else Frequency.ANNUAL
        bonds.append(
            Bond(
                bond_id=f"BOND-{i:04d}",
                face_value=Decimal("100"),
                coupon_rate=cpn,
                frequency=freq,
                issue_date=date(2024, 1, 15),
                maturity_date=date(mat_year, 1, 15),
                calendar="WEEKEND_ONLY",
            )
        )

    shocks = np.linspace(-0.02, 0.02, n_scenarios)
    t_prep0 = time.perf_counter()
    prep = prepare_batch(bonds, settle)
    t_prep1 = time.perf_counter()
    t_vec0 = time.perf_counter()
    _ = price_batch_scenarios(bonds, settle, shocks, prepared=prep)
    t_vec1 = time.perf_counter()

    prep_sec = t_prep1 - t_prep0
    vec_sec = t_vec1 - t_vec0
    total_sec = prep_sec + vec_sec
    total_valuations = n_bonds * n_scenarios

    stats_dict: dict[str, object] = {
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "n_bonds": n_bonds,
        "n_scenarios": n_scenarios,
        "total_valuations": total_valuations,
        "single_price_p50_ms": float(np.percentile(single_price_ms, 50)),
        "single_price_p95_ms": float(np.percentile(single_price_ms, 95)),
        "single_price_p99_ms": float(np.percentile(single_price_ms, 99)),
        "single_yield_p50_ms": float(np.percentile(single_yield_ms, 50)),
        "single_yield_p95_ms": float(np.percentile(single_yield_ms, 95)),
        "single_yield_p99_ms": float(np.percentile(single_yield_ms, 99)),
        "prep_sec": prep_sec,
        "vec_sec": vec_sec,
        "total_sec": total_sec,
        "vec_valuations_per_sec": total_valuations / max(vec_sec, 1e-9),
        "end_to_end_bonds_per_sec": n_bonds / max(total_sec, 1e-9),
        "end_to_end_valuations_per_sec": total_valuations / max(total_sec, 1e-9),
    }

    if output_md is not None:
        md = _format_bench_markdown(stats_dict)
        Path(output_md).write_text(md, encoding="utf-8")
    return stats_dict


def _format_bench_markdown(s: dict[str, object]) -> str:
    """Format benchmark report as markdown."""
    return "\n".join(
        [
            "# Benchmark Results",
            "",
            "## Environment",
            f"- Python: `{s['python_version']}`",
            f"- NumPy: `{s['numpy_version']}`",
            f"- Platform: `{s['platform']}`",
            f"- CPUs: `{s['cpu_count']}`",
            f"- Batch Size: `N = {s['n_bonds']}` bonds x `M = {s['n_scenarios']}` scenarios (`{s['total_valuations']}` valuations)",
            "",
            "## Single-Bond Exact Decimal Latency",
            "| Operation | p50 (ms) | p95 (ms) | p99 (ms) |",
            "|---|---:|---:|---:|",
            f"| `price_bond` | {s['single_price_p50_ms']:.4f} | {s['single_price_p95_ms']:.4f} | {s['single_price_p99_ms']:.4f} |",
            f"| `yield_from_price` | {s['single_yield_p50_ms']:.4f} | {s['single_yield_p95_ms']:.4f} | {s['single_yield_p99_ms']:.4f} |",
            "",
            "## Vectorized NumPy Batch Throughput",
            "| Metric | Value |",
            "|---|---:|",
            f"| Schedule & Matrix Prep (s) | {s['prep_sec']:.4f} |",
            f"| Vectorized N x M Pricing (s) | {s['vec_sec']:.6f} |",
            f"| Vectorized Throughput (valuations/sec) | {s['vec_valuations_per_sec']:,.0f} |",
            f"| End-to-End Throughput (bonds/sec) | {s['end_to_end_bonds_per_sec']:,.0f} |",
            f"| End-to-End Throughput (valuations/sec) | {s['end_to_end_valuations_per_sec']:,.0f} |",
            "",
        ]
    )


if __name__ == "__main__":
    results = run_benchmark()
    print(_format_bench_markdown(results))
