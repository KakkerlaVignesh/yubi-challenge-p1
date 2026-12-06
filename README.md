# Yubi High-Precision Bond Pricing Engine (`yubi-bonds`)

Deterministic, high-throughput fixed-income bond pricing, yield/risk analytics, and order-book price-elasticity engine built for the Yubi campus engineering challenge.

## Architecture

```
  +-------------------+      +--------------------+      +--------------------+
  |  calendars.py     |      |  daycount.py       |      |  schedule.py       |
  |  NSE/RBI, Union,  | ---> |  30/360 US, 30E,   | ---> |  Fwd/Bwd, Stubs,   |
  |  5 BDCs, T+n lag  |      |  ACT/360/365/ICMA  |      |  EOM, Accrual/Pay  |
  +-------------------+      +--------------------+      +--------------------+
                                                                   |
                                                                   v
  +-------------------+      +--------------------+      +--------------------+
  |  instruments.py   | ---> |  cashflows.py      | ---> |  pricing.py        |
  |  Fixed/Zero/Step/ |      |  Coupons, Amort,   |      |  Exact Decimal PV  |
  |  Amort/Call/Put   |      |  Ex-Coupon (15d)   |      |  4 Compounding     |
  +-------------------+      +--------------------+      +--------------------+
                                       |                           |
         +-----------------------------+---------------------------+
         |                             |                           |
         v                             v                           v
  +---------------+          +-------------------+       +--------------------+
  |  yields.py    |          |  risk.py          |       |  batch.py          |
  |  Newton+Brent |          |  Mac/Mod/Eff Dur, |       |  Vectorized NumPy  |
  |  XIRR, YTW,   |          |  Convexity, DV01, |       |  N x M + Sharding  |
  |  ZeroCurve/Z  |          |  Key-Rate Dur     |       |  1e-9 Parity       |
  +---------------+          +-------------------+       +--------------------+
         |                             |                           |
         +-----------------------------+---------------------------+
                                       |
                                       v
                            +--------------------+
                            |  elasticity.py     |
                            |  Log-Log HC1, CI,  |
                            |  E_y, Clearing CI  |
                            +--------------------+
                                       |
                       +---------------+---------------+
                       |                               |
                       v                               v
               +---------------+               +---------------+
               |  cli.py       |               |  api.py       |
               |  price, demo, |               |  FastAPI REST |
               |  elasticity   |               |  + HTML UI /  |
               +---------------+               +---------------+
```

## Module Responsibilities

- `daycount.py`: ISDA 2006 / ICMA Rule 251 day-count fractions (`30/360_US`, `30/360_US_EOM`, `30E/360`, `30E/360_ISDA`, `ACT/360`, `ACT/365F`, `ACT/ACT_ISDA`, `ACT/ACT_ICMA`).
- `calendars.py`: NSE/RBI sample holiday calendar, `WEEKEND_ONLY`, union calendars, 5 business-day conventions, and `T+n` settlement lag.
- `schedule.py`: Forward/backward accrual & payment schedules, short/long first/last stubs, EOM preservation.
- `instruments.py`: Frozen Pydantic v2 models (`Bond`, `ZeroCouponBond`, `StepUpBond`, `AmortizingBond`, `CallableBond`, `PuttableBond`) failing loudly with `InvalidBondError`.
- `cashflows.py`: Coupon/principal flows, accrued interest, and Indian NCD ex-coupon record-date logic (`record_date_days=15`).
- `pricing.py`: Exact `Decimal` street-convention (`v^w`), annual effective, simple, and continuous pricing.
- `yields.py`: Safeguarded Newton-Raphson + pure-`Decimal` Brent (`1e-12`), ACT/365 XIRR, YTC/YTP/YTW, `ZeroCurve` (`LINEAR_ZERO` / `LOG_LINEAR_DF`), and Z-spread.
- `risk.py`: Analytic & finite-difference duration, convexity, DV01, and tent-shift key-rate durations.
- `elasticity.py`: Log-log OLS with HC1 robust SE/CI, piecewise arc elasticity, $E_y$ via modified duration, clearing price + seeded bootstrap CI, proceeds optimum ($|E_p|=1$), and isotonic/degenerate fallbacks.
- `batch.py`: Deterministic vectorized NumPy `N x M` pricing, optional `spawn` multiprocessing sharding, and benchmark suite.
- `cli.py` & `api.py`: CLI (`price`, `elasticity`, `demo`), FastAPI endpoints (`/health`, `/price`, `/yield`, `/schedule`, `/elasticity`, `/batch`), and single-page HTML form at `/`.

## Run Commands

```bash
# Run tests + end-to-end demo (writes outputs/*.csv and outputs/*.json)
make run

# Run pytest suite only
make test

# Run latency & throughput benchmarks (writes bench_results.md)
make bench

# Start FastAPI server & HTML UI on http://localhost:8000
make serve

# Direct CLI examples
PYTHONPATH=src python -m yubi_bonds.cli price --file src/yubi_bonds/data/sample_bonds.json --settle 2026-12-10
PYTHONPATH=src python -m yubi_bonds.cli elasticity --book src/yubi_bonds/data/sample_order_book.csv --target 3000

# Docker (builds python:3.12.9-slim-bookworm image and runs `make run`)
docker build -t yubi-bonds . && docker run --rm yubi-bonds
```

## Sample Output (`make run` demo)

```text
=== Yubi Bond Pricing Engine Demo ===
Settlement Date: 2026-12-10 | Curve: gsec_curve.csv
bond_id          | bond_type   | yield     | clean_price  | dirty_price  | accrued_interest | modified_duration | dv01      | ytw
-----------------+-------------+-----------+--------------+--------------+------------------+-------------------+-----------+----------
IN-GSEC-2034     | FIXED       | 0.070500  | 100.750075   | 100.651987   | -0.098087        | 5.745390          | 0.057828  | 0.070500
YUBI-NCD-2030    | FIXED       | 0.083500  | 100.406168   | 102.408908   | 2.002740         | 2.748659          | 0.028149  | 0.083500
ZCB-INFRA-2029   | ZERO_COUPON | 0.079000  | 84.974972    | 84.974972    | 0.000000         | 2.021520          | 0.017178  | 0.079000
STEP-NBFC-2031   | STEP_UP     | 0.084000  | 100.317686   | 105.516316   | 5.198630         | 3.341937          | 0.035263  | 0.084000
AMORT-ROAD-2030  | AMORTIZING  | 0.086000  | 100.480938   | 100.358716   | -0.122222        | 2.390403          | 0.023990  | 0.086000
CALL-TIER2-2033  | CALLABLE    | 0.087500  | 102.236336   | 104.421971   | 2.185635         | 4.882692          | 0.050986  | 0.085918

=== Primary Issuance Order-Book Elasticity (target_raise=3000) ===
Point Elasticity E_p: -166.0495 (95% CI [-201.1060, -130.9929])
Yield Elasticity E_y: 39.8979
Clearing Price: 99.75 (95% Bootstrap CI [99.25, 100.25]) | Clearing Yield: 8.5841%
Revenue-Optimal Price: 99.00 | Optimal Proceeds: 776,160.00
```
