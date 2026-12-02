# Row-wise softmax on the RTX 5060 Ti

The [CSV](softmax_results.csv) and [JSON](softmax_results.json) each contain
four variants at four shapes. On December 2, 2026 each passed the harness's
double-precision reference checks for elementwise absolute and relative error
and row-sum error. The runner launched separate sweeps for the two formats.

| Run setting | Value |
| --- | --- |
| Source | [33b8a51](https://github.com/Waknis/cuda-perf-lab/commit/33b8a51838101bd5437668a32fe8c151a178ee8c) |
| Hardware | NVIDIA GeForce RTX 5060 Ti, driver 621.24 |
| Software | Ubuntu 24.04.4 under WSL2, CUDA 13.2.78, GCC 13.3, CMake 3.28.3, Ninja 1.11.1 |
| Per variant and shape | Seed 1234, 10 warmups, 100 timed iterations, release build for SM 120 |

Reproduce the timings from the repository root in WSL or Linux.

```bash
ITERS=100 WARMUP=10 SEED=1234 bash scripts/run_softmax.sh
```

The previous block-per-row implementation reused shared memory for the row sum
while another warp could still be reading the maximum. Compute Sanitizer
detected the race on a 257 × 129 input and the output failed the CPU reference
check. The corrected kernel adds a block barrier. The same test then passed
with zero reported hazards. With Compute Sanitizer installed, run the regression
after building with the release preset.

```bash
ctest --test-dir build/release --output-on-failure -R softmax_block_racecheck
```

The matched Nsight profiles compare the corrected block kernel and the warp kernel at
1,024 × 4,096. The three earlier binary captures and their original benchmark files
describe the implementation before the fix. [Matched profiles](softmax_matched_profile.md) · [Archived CSV](https://github.com/Waknis/cuda-perf-lab/blob/4227f8a89ef7fd7b72250ca60584fd578e0a23ed/results/rtx_5060_ti/softmax_results.csv) ·
[Archived JSON](https://github.com/Waknis/cuda-perf-lab/blob/4227f8a89ef7fd7b72250ca60584fd578e0a23ed/results/rtx_5060_ti/softmax_results.json) ·
[Profiler notes](../../docs/nsight_analysis.md)
