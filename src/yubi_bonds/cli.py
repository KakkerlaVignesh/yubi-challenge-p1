"""Command-line interface for Yubi high-precision bond pricing and elasticity."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

from yubi_bonds.batch import price_batch_scenarios
from yubi_bonds.elasticity import ElasticityResult, analyze_demand_elasticity, load_order_book_csv
from yubi_bonds.exceptions import InvalidMarketDataError
from yubi_bonds.instruments import Bond
from yubi_bonds.pricing import Compounding, PriceType, price_bond
from yubi_bonds.risk import compute_risk_metrics
from yubi_bonds.yields import ZeroCurve, price_on_curve, xirr_act_365, yield_to_worst, z_spread

_DATA_DIR = Path(__file__).resolve().parent / "data"


def load_bonds_json(path: str | Path) -> tuple[list[Bond], list[Decimal | None]]:
    """Load bonds and optional target yields from a JSON file."""
    file_path = Path(path)
    if not file_path.exists():
        raise InvalidMarketDataError(f"Bonds JSON file not found: {file_path}")
    raw = json.loads(file_path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        raw = [raw]
    bonds: list[Bond] = []
    yields: list[Decimal | None] = []
    for item in raw:
        item_copy = dict(item)
        y_raw = item_copy.pop("yield", None)
        bonds.append(Bond.model_validate(item_copy))
        yields.append(Decimal(str(y_raw)) if y_raw is not None else None)
    return bonds, yields


def price_portfolio(
    bonds: list[Bond],
    yields: list[Decimal | None],
    settle: date,
    *,
    default_yield: Decimal = Decimal("0.075"),
    curve: ZeroCurve | None = None,
) -> list[dict[str, Any]]:
    """Price a list of bonds and compute risk and option-adjusted yields."""
    rows: list[dict[str, Any]] = []
    for bond, y_opt in zip(bonds, yields):
        y = y_opt if y_opt is not None else (bond.coupon_rate if bond.coupon_rate > 0 else default_yield)
        px = price_bond(bond, settle, y)
        rk = compute_risk_metrics(bond, settle, y)
        xirr = xirr_act_365(bond, settle, px.clean_price, price_type=PriceType.CLEAN)
        ytw_summary = yield_to_worst(bond, settle, px.clean_price, price_type=PriceType.CLEAN)
        z_bps: str | None = None
        if curve is not None:
            z_val = z_spread(bond, settle, px.clean_price, curve, price_type=PriceType.CLEAN)
            z_bps = f"{(z_val * Decimal('10000')):.4f}"
        rows.append(
            {
                "bond_id": bond.bond_id,
                "bond_type": bond.bond_type.value,
                "settlement_date": settle.isoformat(),
                "yield": f"{y:.6f}",
                "clean_price": f"{px.clean_price:.6f}",
                "dirty_price": f"{px.dirty_price:.6f}",
                "accrued_interest": f"{px.accrued_interest:.6f}",
                "is_ex_coupon": px.is_ex_coupon,
                "macaulay_duration": f"{rk.macaulay_duration:.6f}",
                "modified_duration": f"{rk.modified_duration:.6f}",
                "convexity": f"{rk.convexity:.6f}",
                "dv01": f"{rk.dv01:.6f}",
                "xirr_act365": f"{xirr:.6f}",
                "ytw": f"{ytw_summary.ytw:.6f}",
                "z_spread_bps": z_bps,
            }
        )
    return rows


def _format_price_table(rows: list[dict[str, Any]]) -> str:
    """Format priced bond rows as an ASCII table."""
    headers = [
        ("bond_id", 16),
        ("bond_type", 11),
        ("yield", 9),
        ("clean_price", 12),
        ("dirty_price", 12),
        ("accrued_interest", 10),
        ("modified_duration", 9),
        ("dv01", 9),
        ("ytw", 9),
    ]
    line = " | ".join(h.ljust(w) for h, w in headers)
    sep = "-+-".join("-" * w for _, w in headers)
    lines = [line, sep]
    for r in rows:
        lines.append(" | ".join(str(r.get(h, ""))[:w].ljust(w) for h, w in headers))
    return "\n".join(lines)


def _elasticity_to_dict(res: ElasticityResult) -> dict[str, Any]:
    """Serialize ElasticityResult cleanly to JSON-safe dictionary."""
    data = asdict(res)
    return data


def run_demo(out_dir: Path, settle: date = date(2026, 12, 10)) -> None:
    """Run full end-to-end sample pricing, batch scenario, and elasticity demo."""
    out_dir.mkdir(parents=True, exist_ok=True)
    bonds, yields = load_bonds_json(_DATA_DIR / "sample_bonds.json")
    curve = ZeroCurve.from_csv(_DATA_DIR / "gsec_curve.csv")
    priced_rows = price_portfolio(bonds, yields, settle, curve=curve)

    # Batch scenario stress test (-100 bps, 0, +100 bps)
    base_y = [float(y if y is not None else Decimal("0.075")) for y in yields]
    batch_res = price_batch_scenarios(bonds, settle, [-0.01, 0.0, 0.01], base_yields=base_y)

    # Order-book elasticity linked to YUBI-NCD-2030
    prices, qtys, is_cum = load_order_book_csv(_DATA_DIR / "sample_order_book.csv")
    el_res = analyze_demand_elasticity(
        prices,
        qtys,
        is_cumulative=is_cum,
        target_raise=3000.0,
        bond=bonds[1],
        settlement_date=settle,
    )

    # Write CSV & JSON artifacts
    csv_path = out_dir / "priced_bonds.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(priced_rows[0].keys()))
        writer.writeheader()
        writer.writerows(priced_rows)

    (out_dir / "priced_bonds.json").write_text(
        json.dumps(priced_rows, indent=2), encoding="utf-8"
    )
    (out_dir / "elasticity_report.json").write_text(
        json.dumps(_elasticity_to_dict(el_res), indent=2), encoding="utf-8"
    )
    (out_dir / "batch_scenarios.json").write_text(
        json.dumps(
            {
                "bond_ids": list(batch_res.bond_ids),
                "shocks": batch_res.scenarios.tolist(),
                "clean_prices": batch_res.clean_prices.tolist(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("=== Yubi Bond Pricing Engine Demo ===")
    print(f"Settlement Date: {settle.isoformat()} | Curve: gsec_curve.csv")
    print(_format_price_table(priced_rows))
    print("\n=== Primary Issuance Order-Book Elasticity (target_raise=3000) ===")
    print(
        f"Point Elasticity E_p: {el_res.point_elasticity:.4f} "
        f"(95% CI [{el_res.elasticity_ci[0]:.4f}, {el_res.elasticity_ci[1]:.4f}])"
    )
    print(f"Yield Elasticity E_y: {el_res.yield_elasticity:.4f}")
    print(
        f"Clearing Price: {el_res.clearing_price:.2f} "
        f"(95% Bootstrap CI [{el_res.clearing_ci[0]:.2f}, {el_res.clearing_ci[1]:.2f}]) | "
        f"Clearing Yield: {el_res.clearing_yield * 100:.4f}%"
    )
    print(
        f"Revenue-Optimal Price: {el_res.revenue_optimal_price:.2f} | "
        f"Optimal Proceeds: {el_res.revenue_optimal_proceeds:,.2f}"
    )
    print(f"Outputs written to: {out_dir}")


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser."""
    parser = argparse.ArgumentParser(prog="yubi-bonds", description="Yubi High-Precision Bond Pricing CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_price = sub.add_parser("price", help="Price bonds from a JSON file")
    p_price.add_argument("--file", required=True, help="Path to bonds JSON file")
    p_price.add_argument("--settle", required=True, help="Settlement date YYYY-MM-DD")
    p_price.add_argument("--yield", dest="yield_rate", type=float, default=None, help="Override yield")
    p_price.add_argument("--curve", default=None, help="Optional zero-curve CSV for Z-spread")
    p_price.add_argument("--out", default=None, help="Optional output directory")

    p_el = sub.add_parser("elasticity", help="Analyze order-book price & yield elasticity")
    p_el.add_argument("--book", required=True, help="Path to order-book CSV")
    p_el.add_argument("--target", type=float, default=None, help="Target raise quantity")
    p_el.add_argument("--bond", default=None, help="Optional bond JSON for yield elasticity")
    p_el.add_argument("--settle", default=None, help="Settlement date YYYY-MM-DD")

    p_demo = sub.add_parser("demo", help="Run end-to-end sample portfolio and order-book demo")
    p_demo.add_argument("--settle", default="2026-12-10", help="Settlement date YYYY-MM-DD")
    p_demo.add_argument("--out", default="outputs", help="Output directory")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        run_demo(Path(args.out), settle=date.fromisoformat(args.settle))
        return 0

    if args.command == "price":
        settle = date.fromisoformat(args.settle)
        bonds, yields = load_bonds_json(args.file)
        if args.yield_rate is not None:
            yields = [Decimal(str(args.yield_rate)) for _ in bonds]
        curve = ZeroCurve.from_csv(args.curve) if args.curve else None
        rows = price_portfolio(bonds, yields, settle, curve=curve)
        print(_format_price_table(rows))
        if args.out:
            out_dir = Path(args.out)
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "priced_bonds.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
        return 0

    if args.command == "elasticity":
        bond: Bond | None = None
        settle = date.fromisoformat(args.settle) if args.settle else None
        if args.bond:
            bonds, _ = load_bonds_json(args.bond)
            bond = bonds[0]
        prices, qtys, is_cum = load_order_book_csv(args.book, bond=bond, settlement_date=settle)
        res = analyze_demand_elasticity(
            prices,
            qtys,
            is_cumulative=is_cum,
            target_raise=args.target,
            bond=bond,
            settlement_date=settle,
        )
        print(json.dumps(_elasticity_to_dict(res), indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
