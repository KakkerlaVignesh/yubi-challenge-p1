"""FastAPI REST endpoints and minimal static HTML UI for Yubi bond pricing & elasticity."""

from __future__ import annotations

from dataclasses import asdict
from datetime import date
from decimal import Decimal
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from yubi_bonds.batch import price_batch_scenarios
from yubi_bonds.cashflows import generate_cashflows
from yubi_bonds.elasticity import analyze_demand_elasticity
from yubi_bonds.exceptions import YubiBondsError
from yubi_bonds.instruments import Bond
from yubi_bonds.pricing import Compounding, PriceType, price_bond
from yubi_bonds.risk import compute_risk_metrics
from yubi_bonds.yields import xirr_act_365, yield_from_price, yield_to_worst

app = FastAPI(title="Yubi High-Precision Bond Pricing Engine", version="0.1.0")


@app.exception_handler(YubiBondsError)
def _domain_error_handler(_: Request, exc: YubiBondsError) -> JSONResponse:
    return JSONResponse(
        status_code=400,
        content={"error": type(exc).__name__, "detail": str(exc)},
    )


class PriceRequest(BaseModel):
    bond: Bond
    settlement_date: date
    yield_rate: Decimal = Decimal("0.075")
    compounding: Compounding = Compounding.PERIODIC


class YieldRequest(BaseModel):
    bond: Bond
    settlement_date: date
    price: Decimal
    price_type: PriceType = PriceType.CLEAN
    compounding: Compounding = Compounding.PERIODIC


class ScheduleRequest(BaseModel):
    bond: Bond


class BidRow(BaseModel):
    price: float
    quantity: float


class ElasticityRequest(BaseModel):
    bids: list[BidRow] = Field(min_length=1)
    is_cumulative: bool = False
    target_raise: float | None = None
    bond: Bond | None = None
    settlement_date: date | None = None


class BatchRequest(BaseModel):
    bonds: list[Bond] = Field(min_length=1)
    settlement_date: date
    yield_shocks: list[float] = Field(min_length=1)
    base_yields: list[float] | None = None
    compounding: Compounding = Compounding.PERIODIC
    workers: int = 1


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness check."""
    return {"status": "ok"}


@app.post("/price")
def post_price(req: PriceRequest) -> dict[str, Any]:
    """Price bond from yield and compute risk metrics and cash flows."""
    px = price_bond(req.bond, req.settlement_date, req.yield_rate, compounding=req.compounding)
    rk = compute_risk_metrics(req.bond, req.settlement_date, req.yield_rate, compounding=req.compounding)
    return {
        "bond_id": px.bond_id,
        "settlement_date": px.settlement_date.isoformat(),
        "yield_rate": str(px.yield_rate),
        "compounding": px.compounding.value,
        "dirty_price": str(px.dirty_price),
        "clean_price": str(px.clean_price),
        "accrued_interest": str(px.accrued_interest),
        "is_ex_coupon": px.is_ex_coupon,
        "first_period_fraction": str(px.first_period_fraction),
        "macaulay_duration": str(rk.macaulay_duration),
        "modified_duration": str(rk.modified_duration),
        "effective_duration": str(rk.effective_duration),
        "convexity": str(rk.convexity),
        "dv01": str(rk.dv01),
        "cashflows": [
            {
                "period_index": df.cashflow.period_index,
                "accrual_start": df.cashflow.accrual_start.isoformat(),
                "accrual_end": df.cashflow.accrual_end.isoformat(),
                "payment_date": df.cashflow.payment_date.isoformat(),
                "coupon_amount": str(df.cashflow.coupon_amount),
                "principal_amount": str(df.cashflow.principal_amount),
                "total_amount": str(df.cashflow.total_amount),
                "present_value": str(df.present_value),
            }
            for df in px.discounted_flows
        ],
    }


@app.post("/yield")
def post_yield(req: YieldRequest) -> dict[str, Any]:
    """Solve YTM, ACT/365 XIRR, and YTC/YTP/YTW from clean or dirty price."""
    ytm = yield_from_price(
        req.bond,
        req.settlement_date,
        req.price,
        price_type=req.price_type,
        compounding=req.compounding,
    )
    xirr = xirr_act_365(req.bond, req.settlement_date, req.price, price_type=req.price_type)
    summary = yield_to_worst(
        req.bond,
        req.settlement_date,
        req.price,
        price_type=req.price_type,
        compounding=req.compounding,
    )
    return {
        "bond_id": req.bond.bond_id,
        "ytm": str(ytm),
        "xirr_act365": str(xirr),
        "ytc": str(summary.ytc) if summary.ytc is not None else None,
        "ytp": str(summary.ytp) if summary.ytp is not None else None,
        "ytw": str(summary.ytw),
        "worst_workout_date": summary.worst_workout_date.isoformat(),
    }


@app.post("/schedule")
def post_schedule(req: ScheduleRequest) -> dict[str, Any]:
    """Generate full coupon and principal schedule for a bond."""
    cfs = generate_cashflows(req.bond)
    return {
        "bond_id": req.bond.bond_id,
        "cashflows": [
            {
                "period_index": cf.period_index,
                "accrual_start": cf.accrual_start.isoformat(),
                "accrual_end": cf.accrual_end.isoformat(),
                "payment_date": cf.payment_date.isoformat(),
                "outstanding_principal": str(cf.outstanding_principal),
                "coupon_rate": str(cf.coupon_rate),
                "accrual_fraction": str(cf.accrual_fraction),
                "coupon_amount": str(cf.coupon_amount),
                "principal_amount": str(cf.principal_amount),
                "total_amount": str(cf.total_amount),
                "is_stub": cf.is_stub,
            }
            for cf in cfs
        ],
    }


@app.post("/elasticity")
def post_elasticity(req: ElasticityRequest) -> dict[str, Any]:
    """Analyze order-book price elasticity, yield elasticity, and clearing price."""
    prices = [b.price for b in req.bids]
    quantities = [b.quantity for b in req.bids]
    res = analyze_demand_elasticity(
        prices,
        quantities,
        is_cumulative=req.is_cumulative,
        target_raise=req.target_raise,
        bond=req.bond,
        settlement_date=req.settlement_date,
    )
    return asdict(res)


@app.post("/batch")
def post_batch(req: BatchRequest) -> dict[str, Any]:
    """Run deterministic vectorized N x M scenario pricing."""
    res = price_batch_scenarios(
        req.bonds,
        req.settlement_date,
        req.yield_shocks,
        base_yields=req.base_yields,
        compounding=req.compounding,
        workers=req.workers,
    )
    return {
        "bond_ids": list(res.bond_ids),
        "scenarios": res.scenarios.tolist(),
        "dirty_prices": res.dirty_prices.tolist(),
        "clean_prices": res.clean_prices.tolist(),
        "accrued": res.accrued.tolist(),
        "modified_durations": res.modified_durations.tolist(),
        "dv01": res.dv01.tolist(),
    }


_HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Yubi High-Precision Bond Pricing Engine</title>
  <style>
    body { font-family: system-ui, sans-serif; max-width: 1080px; margin: 24px auto; padding: 0 16px; color: #1a1a1a; }
    h1, h2 { margin-bottom: 8px; }
    .grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-bottom: 12px; }
    label { display: flex; flex-direction: column; font-size: 13px; gap: 4px; }
    input, select, textarea { padding: 6px; border: 1px solid #bbb; border-radius: 4px; font-size: 13px; }
    button { padding: 8px 14px; border: 1px solid #333; background: #111; color: #fff; border-radius: 4px; cursor: pointer; }
    table { border-collapse: collapse; width: 100%; margin: 12px 0; font-size: 13px; }
    th, td { border: 1px solid #ddd; padding: 6px 8px; text-align: right; }
    th { background: #f4f4f4; }
    td:first-child, th:first-child { text-align: left; }
    .err { color: #b00020; font-weight: 600; margin: 8px 0; }
  </style>
</head>
<body>
  <h1>Yubi Fixed-Income Pricing &amp; Elasticity Engine</h1>
  <form id="bondForm">
    <div class="grid">
      <label>Bond ID <input id="bond_id" value="YUBI-NCD-2030" /></label>
      <label>Face Value <input id="face_value" type="number" step="any" value="100" /></label>
      <label>Coupon Rate (dec) <input id="coupon_rate" type="number" step="any" value="0.0825" /></label>
      <label>Frequency
        <select id="frequency">
          <option value="2" selected>Semi-Annual (2)</option>
          <option value="1">Annual (1)</option>
          <option value="4">Quarterly (4)</option>
          <option value="12">Monthly (12)</option>
          <option value="0">Zero-Coupon (0)</option>
        </select>
      </label>
      <label>Day Count
        <select id="day_count">
          <option value="ACT/ACT_ICMA" selected>ACT/ACT ICMA</option>
          <option value="ACT/365F">ACT/365F</option>
          <option value="ACT/360">ACT/360</option>
          <option value="ACT/ACT_ISDA">ACT/ACT ISDA</option>
          <option value="30/360_US">30/360 US</option>
          <option value="30E/360">30E/360</option>
          <option value="30E/360_ISDA">30E/360 ISDA</option>
        </select>
      </label>
      <label>Business Day Conv
        <select id="bdc">
          <option value="MODIFIED_FOLLOWING" selected>Modified Following</option>
          <option value="FOLLOWING">Following</option>
          <option value="PRECEDING">Preceding</option>
          <option value="MODIFIED_PRECEDING">Modified Preceding</option>
          <option value="UNADJUSTED">Unadjusted</option>
        </select>
      </label>
      <label>Calendar
        <select id="calendar">
          <option value="NSE_RBI" selected>NSE_RBI</option>
          <option value="WEEKEND_ONLY">WEEKEND_ONLY</option>
        </select>
      </label>
      <label>Compounding
        <select id="compounding">
          <option value="PERIODIC" selected>Periodic (Street)</option>
          <option value="ANNUAL_EFFECTIVE">Annual Effective</option>
          <option value="SIMPLE">Simple</option>
          <option value="CONTINUOUS">Continuous</option>
        </select>
      </label>
      <label>Issue Date <input id="issue_date" type="date" value="2025-06-15" /></label>
      <label>Maturity Date <input id="maturity_date" type="date" value="2030-06-15" /></label>
      <label>Settlement Date <input id="settlement_date" type="date" value="2026-12-10" /></label>
      <label>Yield (dec) <input id="yield_rate" type="number" step="any" value="0.0800" /></label>
    </div>
    <label>Order Book CSV (price,quantity) &amp; Target Raise
      <textarea id="order_book" rows="4">101.25,150
101.00,220
100.50,420
100.00,760
99.50,1200
99.00,1800</textarea>
    </label>
    <div style="margin:10px 0; display:flex; gap:10px; align-items:center;">
      <label style="width:180px;">Target Raise Qty <input id="target_raise" type="number" step="any" value="2000" /></label>
      <button type="submit">Price Bond &amp; Analyze Book</button>
    </div>
  </form>
  <div id="error" class="err"></div>

  <h2>Pricing &amp; Risk Summary</h2>
  <table id="summaryTable"><tbody></tbody></table>

  <h2>Demand Elasticity Summary</h2>
  <table id="elasticityTable"><tbody></tbody></table>

  <h2>Cash-Flow Schedule</h2>
  <table id="cfTable">
    <thead><tr><th>#</th><th>Accrual Start</th><th>Accrual End</th><th>Payment Date</th><th>Coupon</th><th>Principal</th><th>Total</th><th>PV</th></tr></thead>
    <tbody></tbody>
  </table>

  <script>
    document.getElementById("bondForm").addEventListener("submit", async (e) => {
      e.preventDefault();
      document.getElementById("error").textContent = "";
      const bond = {
        bond_id: document.getElementById("bond_id").value,
        face_value: document.getElementById("face_value").value,
        coupon_rate: document.getElementById("coupon_rate").value,
        frequency: Number(document.getElementById("frequency").value),
        day_count: document.getElementById("day_count").value,
        business_day_convention: document.getElementById("bdc").value,
        calendar: document.getElementById("calendar").value,
        issue_date: document.getElementById("issue_date").value,
        maturity_date: document.getElementById("maturity_date").value
      };
      const settle = document.getElementById("settlement_date").value;
      const y = document.getElementById("yield_rate").value;
      const comp = document.getElementById("compounding").value;

      try {
        const pResp = await fetch("/price", {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({bond, settlement_date: settle, yield_rate: y, compounding: comp})
        });
        const pData = await pResp.json();
        if (!pResp.ok) throw new Error(pData.detail || "Pricing error");

        const sBody = document.querySelector("#summaryTable tbody");
        sBody.innerHTML = [
          ["Dirty Price", Number(pData.dirty_price).toFixed(6)],
          ["Clean Price", Number(pData.clean_price).toFixed(6)],
          ["Accrued Interest", Number(pData.accrued_interest).toFixed(6)],
          ["Yield", (Number(pData.yield_rate) * 100).toFixed(4) + "%"],
          ["Macaulay Duration", Number(pData.macaulay_duration).toFixed(4)],
          ["Modified Duration", Number(pData.modified_duration).toFixed(4)],
          ["Convexity", Number(pData.convexity).toFixed(4)],
          ["DV01", Number(pData.dv01).toFixed(6)]
        ].map(([k, v]) => `<tr><td>${k}</td><td>${v}</td></tr>`).join("");

        const cfBody = document.querySelector("#cfTable tbody");
        cfBody.innerHTML = pData.cashflows.map(cf =>
          `<tr><td>${cf.period_index}</td><td>${cf.accrual_start}</td><td>${cf.accrual_end}</td>` +
          `<td>${cf.payment_date}</td><td>${Number(cf.coupon_amount).toFixed(4)}</td>` +
          `<td>${Number(cf.principal_amount).toFixed(4)}</td><td>${Number(cf.total_amount).toFixed(4)}</td>` +
          `<td>${Number(cf.present_value).toFixed(4)}</td></tr>`
        ).join("");

        const lines = document.getElementById("order_book").value.trim().split(/\\r?\\n/).filter(Boolean);
        const bids = lines.map(l => {
          const [p, q] = l.split(",").map(s => Number(s.trim()));
          return {price: p, quantity: q};
        });
        const eResp = await fetch("/elasticity", {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({
            bids,
            target_raise: Number(document.getElementById("target_raise").value),
            bond,
            settlement_date: settle
          })
        });
        const eData = await eResp.json();
        if (!eResp.ok) throw new Error(eData.detail || "Elasticity error");
        document.querySelector("#elasticityTable tbody").innerHTML = [
          ["Point Price Elasticity (E_p)", eData.point_elasticity?.toFixed(4) ?? "N/A"],
          ["Yield Elasticity (E_y)", eData.yield_elasticity?.toFixed(4) ?? "N/A"],
          ["Clearing Price", eData.clearing_price?.toFixed(4) ?? "N/A"],
          ["Clearing Yield", eData.clearing_yield != null ? (eData.clearing_yield * 100).toFixed(4) + "%" : "N/A"],
          ["Clearing 95% Bootstrap CI", eData.clearing_ci ? `[${eData.clearing_ci[0].toFixed(2)}, ${eData.clearing_ci[1].toFixed(2)}]` : "N/A"],
          ["Revenue-Optimal Price", eData.revenue_optimal_price.toFixed(4)],
          ["Optimal Proceeds", eData.revenue_optimal_proceeds.toFixed(2)]
        ].map(([k, v]) => `<tr><td>${k}</td><td>${v}</td></tr>`).join("");
      } catch (err) {
        document.getElementById("error").textContent = err.message;
      }
    });
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    """Serve minimal static HTML UI."""
    return HTMLResponse(content=_HTML_PAGE)
