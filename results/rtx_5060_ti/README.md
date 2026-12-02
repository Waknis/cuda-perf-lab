# RTX 5060 Ti measurements

| Workload | What the run compares | Raw measurements |
| --- | --- | --- |
| FP32 sum reduction | Five custom kernels and CUB at three input sizes | [CSV](reduction_results.csv) · [JSON](reduction_results.json) |
| [Row-wise softmax](softmax_README.md) | Four kernels at four matrix shapes, validated against a double-precision reference | [CSV](softmax_results.csv) · [JSON](softmax_results.json) |
| [European call pricing](monte_carlo_README.md) | XORWOW, Philox, and paired Philox at two sample counts and two step counts, with an analytical Black–Scholes reference | [CSV](monte_carlo_results.csv) · [JSON](monte_carlo_results.json) |

The benchmark scripts collect CSV and JSON in separate runs. The repository's tables and chart use the CSV medians. For hardware counters, open a report in Nsight Compute. [Profiler captures](ncu/) · [Profiling notes](../../docs/nsight_analysis.md)

## Repeating the 67-million-element reduction

The original sweep put the `float4` reduction 0.64% behind CUB at 67,108,864 elements. Three fresh benchmark processes on the same GPU put the gap between 0.39% and 0.47%. Each process ran all six variants in the harness's default order, with ten warmups and 100 timed iterations per variant. The follow-up used source [4227f8a](https://github.com/Waknis/cuda-perf-lab/commit/4227f8a89ef7fd7b72250ca60584fd578e0a23ed), CUDA 13.2 and driver 621.24. [All 18 CSV rows](reduction_67m_repeats.csv)

| Run | `float4` median (µs) | CUB median (µs) | `float4` / CUB |
| --- | ---: | ---: | ---: |
| 1 | 633.84 | 631.39 | 1.0039× |
| 2 | 634.08 | 631.25 | 1.0045× |
| 3 | 633.79 | 630.80 | 1.0047× |

After building the release preset, reproduce the three runs from the repository root.

```bash
for run in 1 2 3; do
  ./build/release/reduction_bench --variant all --n 67108864 \
    --warmup 10 --iters 100 --seed 1234 --csv > "reduction-$run.csv"
done
```
