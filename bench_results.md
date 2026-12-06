# Benchmark Results

## Environment
- Python: `3.13.7`
- NumPy: `2.5.5`
- Platform: `Windows-11-10.0.26300-SP0`
- CPUs: `16`
- Batch Size: `N = 2000` bonds x `M = 10` scenarios (`20000` valuations)

## Single-Bond Exact Decimal Latency
| Operation | p50 (ms) | p95 (ms) | p99 (ms) |
|---|---:|---:|---:|
| `price_bond` | 0.9871 | 1.2867 | 1.6171 |
| `yield_from_price` | 3.0740 | 3.9304 | 4.7483 |

## Vectorized NumPy Batch Throughput
| Metric | Value |
|---|---:|
| Schedule & Matrix Prep (s) | 0.5021 |
| Vectorized N x M Pricing (s) | 0.024346 |
| Vectorized Throughput (valuations/sec) | 821,483 |
| End-to-End Throughput (bonds/sec) | 3,799 |
| End-to-End Throughput (valuations/sec) | 37,993 |
