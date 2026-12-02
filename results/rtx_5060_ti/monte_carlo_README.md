# Monte Carlo European call pricing on an RTX 5060 Ti

Pairing each Philox draw with its negative cut the estimated standard error roughly in half at all four tested configurations. At 16,777,216 samples and 64 steps, the paired estimator priced the call at **10.45091**, against **10.45058** from the analytical Black–Scholes formula. [Benchmark CSV](monte_carlo_results.csv) · [Simulation kernels](../../kernels/monte_carlo/monte_carlo_kernels.cu)

| Samples | Time steps | Philox median (ms) | Paired median (ms) | Philox standard error | Paired standard error |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,048,576 | 1 | 0.386 | 0.387 | 0.01438 | 0.00718 |
| 1,048,576 | 64 | 0.425 | 0.432 | 0.01438 | 0.00718 |
| 16,777,216 | 1 | 6.618 | 6.324 | 0.00359 | 0.00179 |
| 16,777,216 | 64 | 6.649 | 6.965 | 0.00359 | 0.00179 |

The harness counts one payoff per sample for plain Philox and one **average of two payoffs** per sample for the antithetic variant. The columns therefore compare estimators at the same sample count, with twice as many individual paths in the paired estimator. Each standard error comes from the final timed batch for that configuration. The raw files also include XORWOW and the CPU analytical reference. [Benchmark harness](../../benchmarks/monte_carlo_bench.cu) · [Model and timing details](../../docs/monte_carlo_notes.md)

## Reproduce the measurement

The run used commit [4227f8a](https://github.com/Waknis/cuda-perf-lab/commit/4227f8a89ef7fd7b72250ca60584fd578e0a23ed), Ubuntu 24.04.4 under WSL2, an RTX 5060 Ti, NVIDIA driver 621.24, and CUDA 13.2. The European call used spot and strike 100, annual rate 0.05, volatility 0.20, and one year to maturity.

From the repository root with the CUDA toolkit on your path, run the sweep with the recorded settings.

```bash
ITERS=50 WARMUP=10 SEED=1234 bash scripts/run_monte_carlo.sh
```

Each GPU timing spans path simulation and both CUB reductions. Allocation, RNG initialization, and transfers sit outside the timed interval. The script runs the sweep separately for each output format. The table uses CSV medians. [CSV](monte_carlo_results.csv) · [JSON](monte_carlo_results.json)
