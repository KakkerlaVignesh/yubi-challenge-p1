"""Price elasticity of demand, yield elasticity, proceeds optimization, and book-clearing analytics."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path

import numpy as np
from scipy import stats

from yubi_bonds.exceptions import DegenerateBookError, InvalidMarketDataError
from yubi_bonds.instruments import Bond
from yubi_bonds.pricing import PriceType, price_bond
from yubi_bonds.risk import compute_risk_metrics
from yubi_bonds.yields import yield_from_price


@dataclass(frozen=True)
class LadderPoint:
    """Single aggregated price level on the demand ladder."""

    price: float
    incremental_quantity: float
    cumulative_quantity: float
    proceeds: float
    local_arc_elasticity: float | None


@dataclass(frozen=True)
class ElasticityResult:
    """Complete order-book demand elasticity, yield linkage, and clearing analysis."""

    point_elasticity: float | None
    elasticity_se: float | None
    elasticity_ci: tuple[float, float] | None
    overall_arc_elasticity: float | None
    yield_elasticity: float | None
    reference_yield: float | None
    reference_price: float
    modified_duration: float | None
    clearing_price: float | None
    clearing_yield: float | None
    clearing_ci: tuple[float, float] | None
    is_undersubscribed: bool
    total_demand: float
    target_raise: float | None
    revenue_optimal_price: float
    revenue_optimal_proceeds: float
    elasticity_at_optimal: float | None
    isotonic_applied: bool
    is_degenerate: bool
    degenerate_reason: str | None
    ladder: tuple[LadderPoint, ...]


def _pava_non_increasing(values: np.ndarray) -> np.ndarray:
    """Exact O(n) Pool Adjacent Violators Algorithm projecting onto non-increasing sequences."""
    # Non-increasing on `values` == non-decreasing on `-values`
    y = -values.astype(float)
    n = len(y)
    blocks: list[list[float]] = []  # [sum_y, count]
    for val in y:
        blocks.append([float(val), 1.0])
        while len(blocks) >= 2:
            prev_mean = blocks[-2][0] / blocks[-2][1]
            curr_mean = blocks[-1][0] / blocks[-1][1]
            if prev_mean <= curr_mean:
                break
            last = blocks.pop()
            blocks[-1][0] += last[0]
            blocks[-1][1] += last[1]
    result = np.empty(n, dtype=float)
    idx = 0
    for total, count in blocks:
        mean_val = -(total / count)
        c_int = int(count)
        result[idx : idx + c_int] = mean_val
        idx += c_int
    return result


def load_order_book_csv(
    path: str | Path,
    *,
    bond: Bond | None = None,
    settlement_date: date | None = None,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Load order-book bids (price or yield, quantity) from CSV.

    Returns (prices, quantities, is_cumulative).
    """
    file_path = Path(path)
    if not file_path.exists():
        raise InvalidMarketDataError(f"Order-book CSV not found: {file_path}")
    with file_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise InvalidMarketDataError(f"Order-book CSV {file_path} has no header")
        cols = {c.strip().lower(): c for c in reader.fieldnames}
        p_col = cols.get("price")
        y_col = cols.get("yield") or cols.get("yield_rate")
        q_col = cols.get("quantity") or cols.get("bid_quantity") or cols.get("qty")
        cum_col = cols.get("cumulative_quantity") or cols.get("cum_quantity")

        if q_col is None and cum_col is None:
            raise InvalidMarketDataError(
                f"Order-book CSV must contain quantity or cumulative_quantity column, got {reader.fieldnames}"
            )
        if p_col is None and y_col is None:
            raise InvalidMarketDataError(
                f"Order-book CSV must contain price or yield column, got {reader.fieldnames}"
            )

        is_cumulative = q_col is None and cum_col is not None
        active_q_col = q_col if q_col is not None else cum_col
        prices: list[float] = []
        quantities: list[float] = []

        for row in reader:
            try:
                qty = float(str(row[active_q_col]).strip())
                if p_col is not None and str(row[p_col]).strip() != "":
                    px = float(str(row[p_col]).strip())
                elif y_col is not None:
                    if bond is None or settlement_date is None:
                        raise InvalidMarketDataError(
                            "Yield-level order book requires bond and settlement_date to map yields to prices"
                        )
                    y_val = Decimal(str(row[y_col]).strip())
                    px = float(price_bond(bond, settlement_date, y_val).clean_price)
                else:
                    raise InvalidMarketDataError(f"Missing price/yield in row: {row}")
            except InvalidMarketDataError:
                raise
            except Exception as exc:
                raise InvalidMarketDataError(f"Malformed order-book row {row}: {exc}") from exc

            if px <= 0:
                raise InvalidMarketDataError(f"Order-book price must be > 0, got {px}")
            if qty < 0:
                raise InvalidMarketDataError(f"Order-book quantity must be >= 0, got {qty}")
            prices.append(px)
            quantities.append(qty)

    if not prices:
        raise DegenerateBookError("Order book contains no rows")
    return np.asarray(prices, dtype=float), np.asarray(quantities, dtype=float), is_cumulative


def _build_demand_ladder(
    prices: np.ndarray,
    quantities: np.ndarray,
    is_cumulative: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Aggregate bids into unique ascending prices with cumulative demand and isotonic fallback."""
    if len(prices) == 0 or len(prices) != len(quantities):
        raise InvalidMarketDataError("prices and quantities must be non-empty and equal length")
    if np.any(prices <= 0):
        raise InvalidMarketDataError("All prices must be strictly positive")
    if np.any(quantities < 0):
        raise InvalidMarketDataError("All quantities must be non-negative")

    if not is_cumulative:
        # Filter zero-qty bids unless all are zero
        pos_mask = quantities > 0
        if not np.any(pos_mask):
            raise DegenerateBookError("Order book has zero total quantity")
        prices_pos = prices[pos_mask]
        qty_pos = quantities[pos_mask]
        unique_p = np.unique(prices_pos)  # ascending
        inc_q = np.array([qty_pos[prices_pos == p].sum() for p in unique_p], dtype=float)
        # Cumulative demand at price P = sum of bids with bid_price >= P
        cum_q = np.cumsum(inc_q[::-1])[::-1]
        return unique_p, inc_q, cum_q, False

    # Cumulative input: aggregate duplicates by mean, sort ascending in price
    unique_p = np.unique(prices)
    raw_cum = np.array([quantities[prices == p].mean() for p in unique_p], dtype=float)
    if np.all(raw_cum <= 0):
        raise DegenerateBookError("Order book has zero cumulative demand")
    isotonic_applied = bool(len(raw_cum) > 1 and np.any(np.diff(raw_cum) > 1e-12))
    cum_q = _pava_non_increasing(raw_cum) if isotonic_applied else raw_cum
    inc_q = np.empty_like(cum_q)
    inc_q[-1] = cum_q[-1]
    if len(cum_q) > 1:
        inc_q[:-1] = np.maximum(0.0, cum_q[:-1] - cum_q[1:])
    return unique_p, inc_q, cum_q, isotonic_applied


def _log_log_regression(
    prices: np.ndarray,
    quantities: np.ndarray,
    alpha: float = 0.05,
) -> tuple[float, float, tuple[float, float]]:
    """Estimate point elasticity E_p = d(ln Q)/d(ln P) with HC1 robust SE and t-CI."""
    mask = (prices > 0) & (quantities > 0)
    x = np.log(prices[mask])
    y = np.log(quantities[mask])
    n = len(x)
    if n < 2:
        raise DegenerateBookError("Need at least two positive (price, quantity) points for regression")

    x_bar = float(np.mean(x))
    y_bar = float(np.mean(y))
    dx = x - x_bar
    dy = y - y_bar
    sxx = float(np.dot(dx, dx))
    if sxx <= 0:
        raise DegenerateBookError("Zero price variance in log-log regression")

    slope = float(np.dot(dx, dy) / sxx)
    intercept = y_bar - slope * x_bar
    resid = y - (intercept + slope * x)

    if n == 2:
        se = 0.0
        return slope, se, (slope, slope)

    # HC1 heteroskedasticity-robust variance
    hc1_scale = n / (n - 2)
    var_hc1 = hc1_scale * float(np.sum((dx ** 2) * (resid ** 2))) / (sxx ** 2)
    se = math.sqrt(max(0.0, var_hc1))
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=n - 2))
    ci = (slope - t_crit * se, slope + t_crit * se)
    return slope, se, ci


def _arc_elasticity(p0: float, q0: float, p1: float, q1: float) -> float | None:
    """Midpoint arc elasticity between two (price, quantity) points."""
    p_mid = 0.5 * (p0 + p1)
    q_mid = 0.5 * (q0 + q1)
    dp = p1 - p0
    if dp == 0 or q_mid == 0 or p_mid == 0:
        return None
    return ((q1 - q0) / q_mid) / (dp / p_mid)


def _find_clearing_price(
    unique_p: np.ndarray, cum_q: np.ndarray, target_raise: float
) -> tuple[float, bool]:
    """Find highest price P where cumulative demand Q(P) >= target_raise."""
    if cum_q[0] < target_raise:
        return float(unique_p[0]), True
    eligible = unique_p[cum_q >= target_raise]
    return float(eligible[-1]), False


def _bootstrap_clearing_ci(
    bid_prices: np.ndarray,
    bid_quantities: np.ndarray,
    target_raise: float,
    *,
    n_bootstrap: int = 500,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float]:
    """Deterministic percentile bootstrap CI on the market-clearing price."""
    rng = np.random.default_rng(seed)
    n_bids = len(bid_prices)
    clearing_samples = np.empty(n_bootstrap, dtype=float)
    for b in range(n_bootstrap):
        idx = rng.integers(0, n_bids, size=n_bids)
        bp = bid_prices[idx]
        bq = bid_quantities[idx]
        up = np.unique(bp)
        iq = np.array([bq[bp == p].sum() for p in up], dtype=float)
        cq = np.cumsum(iq[::-1])[::-1]
        cp, _ = _find_clearing_price(up, cq, target_raise)
        clearing_samples[b] = cp
    low = float(np.quantile(clearing_samples, alpha / 2.0))
    high = float(np.quantile(clearing_samples, 1.0 - alpha / 2.0))
    return low, high


def _find_revenue_optimum(
    unique_p: np.ndarray,
    cum_q: np.ndarray,
) -> tuple[float, float, float | None]:
    """Identify revenue-maximizing price where P*Q(P) peaks and elasticity crosses -1."""
    proceeds_nodes = unique_p * cum_q
    best_idx = int(np.argmax(proceeds_nodes))
    best_p = float(unique_p[best_idx])
    best_rev = float(proceeds_nodes[best_idx])

    # Check interior piecewise-linear quadratic maxima: Q(P) = a + b*P -> P* = -a/(2b) where E = -1
    elast_at_opt: float | None = None
    for i in range(len(unique_p) - 1):
        p0, p1 = float(unique_p[i]), float(unique_p[i + 1])
        q0, q1 = float(cum_q[i]), float(cum_q[i + 1])
        if p1 <= p0:
            continue
        slope = (q1 - q0) / (p1 - p0)
        if slope < 0:
            intercept = q0 - slope * p0
            p_star = -intercept / (2.0 * slope)
            if p0 <= p_star <= p1:
                q_star = intercept + slope * p_star
                rev_star = p_star * q_star
                if rev_star > best_rev:
                    best_p = p_star
                    best_rev = rev_star
                    elast_at_opt = -1.0

    if elast_at_opt is None:
        if best_idx == 0 and len(unique_p) > 1:
            elast_at_opt = _arc_elasticity(
                float(unique_p[0]), float(cum_q[0]), float(unique_p[1]), float(cum_q[1])
            )
        elif best_idx == len(unique_p) - 1 and len(unique_p) > 1:
            elast_at_opt = _arc_elasticity(
                float(unique_p[-2]), float(cum_q[-2]), float(unique_p[-1]), float(cum_q[-1])
            )
        elif len(unique_p) > 2:
            elast_at_opt = _arc_elasticity(
                float(unique_p[best_idx - 1]),
                float(cum_q[best_idx - 1]),
                float(unique_p[best_idx + 1]),
                float(cum_q[best_idx + 1]),
            )
    return best_p, best_rev, elast_at_opt


def analyze_demand_elasticity(
    prices: np.ndarray | list[float],
    quantities: np.ndarray | list[float],
    *,
    is_cumulative: bool = False,
    target_raise: float | None = None,
    bond: Bond | None = None,
    settlement_date: date | None = None,
    alpha: float = 0.05,
    n_bootstrap: int = 500,
    seed: int = 42,
) -> ElasticityResult:
    """Compute price elasticity of demand, yield elasticity, proceeds curve, and clearing CI."""
    p_arr = np.asarray(prices, dtype=float)
    q_arr = np.asarray(quantities, dtype=float)
    unique_p, inc_q, cum_q, isotonic_applied = _build_demand_ladder(p_arr, q_arr, is_cumulative)
    total_demand = float(cum_q[0])

    # Build ladder points (highest price first for book display)
    local_arcs: list[float | None] = [None]
    for i in range(1, len(unique_p)):
        local_arcs.append(
            _arc_elasticity(
                float(unique_p[i - 1]),
                float(cum_q[i - 1]),
                float(unique_p[i]),
                float(cum_q[i]),
            )
        )
    ladder = tuple(
        LadderPoint(
            price=float(unique_p[i]),
            incremental_quantity=float(inc_q[i]),
            cumulative_quantity=float(cum_q[i]),
            proceeds=float(unique_p[i] * cum_q[i]),
            local_arc_elasticity=local_arcs[i],
        )
        for i in range(len(unique_p) - 1, -1, -1)
    )

    is_degenerate = False
    degenerate_reason: str | None = None
    point_e: float | None = None
    se_e: float | None = None
    ci_e: tuple[float, float] | None = None
    overall_arc: float | None = None

    if len(unique_p) == 1:
        is_degenerate = True
        degenerate_reason = "single_price_point"
    elif np.allclose(cum_q, cum_q[0]):
        is_degenerate = True
        degenerate_reason = "flat_demand"
        point_e = 0.0
        se_e = 0.0
        ci_e = (0.0, 0.0)
        overall_arc = 0.0
    else:
        point_e, se_e, ci_e = _log_log_regression(unique_p, cum_q, alpha=alpha)
        overall_arc = _arc_elasticity(
            float(unique_p[0]), float(cum_q[0]), float(unique_p[-1]), float(cum_q[-1])
        )

    opt_p, opt_rev, opt_elast = _find_revenue_optimum(unique_p, cum_q)

    clearing_p: float | None = None
    clearing_y: float | None = None
    clearing_ci: tuple[float, float] | None = None
    undersubscribed = False
    if target_raise is not None:
        if target_raise <= 0:
            raise InvalidMarketDataError(f"target_raise must be > 0, got {target_raise}")
        clearing_p, undersubscribed = _find_clearing_price(unique_p, cum_q, target_raise)
        if not is_cumulative:
            clearing_ci = _bootstrap_clearing_ci(
                p_arr[q_arr > 0],
                q_arr[q_arr > 0],
                target_raise,
                n_bootstrap=n_bootstrap,
                alpha=alpha,
                seed=seed,
            )
        else:
            clearing_ci = _bootstrap_clearing_ci(
                unique_p,
                inc_q,
                target_raise,
                n_bootstrap=n_bootstrap,
                alpha=alpha,
                seed=seed,
            )

    ref_p = clearing_p if clearing_p is not None else float(np.median(unique_p))
    ref_y: float | None = None
    mod_dur: float | None = None
    yield_e: float | None = None

    if bond is not None and settlement_date is not None:
        y_dec = yield_from_price(
            bond, settlement_date, Decimal(str(ref_p)), price_type=PriceType.CLEAN
        )
        risk = compute_risk_metrics(bond, settlement_date, y_dec)
        ref_y = float(y_dec)
        mod_dur = float(risk.modified_duration)
        if clearing_p is not None:
            clearing_y = ref_y
        if point_e is not None:
            # E_y = E_p * (dP/dy) * (y/P), where dP/dy = -ModDur * P_dirty
            dp_dy = -float(risk.modified_duration * risk.dirty_price)
            yield_e = point_e * dp_dy * (ref_y / ref_p)

    return ElasticityResult(
        point_elasticity=point_e,
        elasticity_se=se_e,
        elasticity_ci=ci_e,
        overall_arc_elasticity=overall_arc,
        yield_elasticity=yield_e,
        reference_yield=ref_y,
        reference_price=ref_p,
        modified_duration=mod_dur,
        clearing_price=clearing_p,
        clearing_yield=clearing_y,
        clearing_ci=clearing_ci,
        is_undersubscribed=undersubscribed,
        total_demand=total_demand,
        target_raise=target_raise,
        revenue_optimal_price=opt_p,
        revenue_optimal_proceeds=opt_rev,
        elasticity_at_optimal=opt_elast,
        isotonic_applied=isotonic_applied,
        is_degenerate=is_degenerate,
        degenerate_reason=degenerate_reason,
        ladder=ladder,
    )
