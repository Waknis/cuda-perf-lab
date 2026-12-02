# RTX 5060 Ti measurements

| Workload | What the run compares | Raw measurements |
| --- | --- | --- |
| FP32 sum reduction | Five custom kernels and CUB at three input sizes | [CSV](reduction_results.csv) · [JSON](reduction_results.json) |
| [Row-wise softmax](softmax_README.md) | Four kernels at four matrix shapes, validated against a double-precision reference | [CSV](softmax_results.csv) · [JSON](softmax_results.json) |
| [European call pricing](monte_carlo_README.md) | XORWOW, Philox, and paired Philox at two sample counts and two step counts, with an analytical Black–Scholes reference | [CSV](monte_carlo_results.csv) · [JSON](monte_carlo_results.json) |

The benchmark scripts collect CSV and JSON in separate runs. The repository's tables and chart use the CSV medians. For hardware counters, open a report in Nsight Compute. [Profiler captures](ncu/) · [Profiling notes](../../docs/nsight_analysis.md)
