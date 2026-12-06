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
| `price_bond` | 0.8212 | 1.0160 | 1.2562 |
| `yield_from_price` | 2.5761 | 3.1090 | 3.5665 |

## Vectorized NumPy Batch Throughput
| Metric | Value |
|---|---:|
| Schedule & Matrix Prep (s) | 0.4217 |
| Vectorized N x M Pricing (s) | 0.017637 |
| Vectorized Throughput (valuations/sec) | 1,133,948 |
| End-to-End Throughput (bonds/sec) | 4,553 |
| End-to-End Throughput (valuations/sec) | 45,526 |
