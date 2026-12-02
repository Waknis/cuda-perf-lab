# CUDA Kernel Performance Lab

How close can a hand-written sum reduction get to CUB, and how many threads should share a row of softmax? This lab compares CUDA C++ implementations on an RTX 5060 Ti, with CPU references, CUDA-event timings, and Nsight Compute profiles. A third workload prices European call options with Monte Carlo simulation.

## Results on the RTX 5060 Ti

| Workload | Measured result | Evidence |
| --- | --- | --- |
| FP32 sum reduction | At 67,108,864 elements, the `float4` kernel took **643.22 µs** versus **639.15 µs** for CUB in the original sweep. Three fresh runs at that size put the custom kernel **0.39–0.47% behind CUB**. At 1,048,576 elements the original gap was 63%. | [Kernels](kernels/reduction/reduction_kernels.cu) · [Original sweep](results/rtx_5060_ti/reduction_results.csv) · [Three repeats](results/rtx_5060_ti/README.md#repeating-the-67-million-element-reduction) |
| Row-wise FP32 softmax | One warp per row had the lowest median of the four variants at all four shapes. At 4,096 × 128 it took **10.45 µs** versus **44.78 µs** for one block per row. At 1,024 × 4,096 the gap narrowed to **48.29 vs. 53.47 µs**. | [Kernels](kernels/softmax/softmax_kernels.cu) · [Timings](results/rtx_5060_ti/softmax_results.csv) |

![At 67 million elements, the float4 reduction approaches CUB's latency. Warp-per-row softmax has lower median latency than block-per-row at each of the four measured shapes.](docs/figures/kernel-latency.png)

The chart uses median latency from each workload's CSV. The reduction capture records the source commit as `unknown`. The softmax sweep uses `33b8a51`, which fixed a shared-memory race in the block-per-row kernel. The benchmark scripts time CSV and JSON in separate runs. [Softmax run details](results/rtx_5060_ti/softmax_README.md) · [Plot script](scripts/plot_kernel_latency.py)

## What changed in the kernels

**Reduction.** The baseline writes partial sums to global memory after each pairwise step. The shared-memory variants reduce many values to one partial per block. Warp shuffles handle the within-warp sum in registers. The final variant reads four floats per vector load, handles the scalar tail, and finishes the partial sums with warp shuffles. At the largest input, Nsight measured 426.1 GB/s of DRAM throughput for its main kernel versus 425.7 GB/s for CUB's. Those launches used 34 and 40 registers per thread respectively, and both reached about 99% achieved occupancy. [Optimization stages](docs/optimization_notes.md) · [Profiler counters](docs/nsight_analysis.md)

**Softmax.** Both cooperative kernels subtract the row maximum before exponentiation. One block per row uses shared memory for the maximum and sum. One warp per row uses shuffles for both and computes eight independent rows per block. At 1,024 × 4,096, the faster warp kernel used 40 registers per thread and reached 57% occupancy. The block kernel used 22 and reached 90%. The matched profiles also show a larger share of active warp cycles spent in long-scoreboard stalls for the warp kernel. [Shape-by-shape comparison](docs/softmax_notes.md) · [Matched Nsight counters](results/rtx_5060_ti/softmax_matched_profile.md)

## Run the benchmarks

Use WSL or Linux with an NVIDIA GPU, CUDA Toolkit, a compatible C++ compiler, Ninja, and CMake 3.25 or newer. The release preset targets SM 120. For another GPU, pass its compute capability at configure time, for example `-DCMAKE_CUDA_ARCHITECTURES=90`.

```bash
cmake --preset configure-release
cmake --build --preset build-release
./build/release/reduction_bench --variant all --n 1048581 --iters 5 --warmup 2 --seed 123
./build/release/softmax_bench --variant all --rows 257 --cols 129 --iters 5 --warmup 2 --seed 123
```

These small runs exercise a scalar reduction tail and a softmax row that spans a partial warp of columns. Each harness generates seeded inputs, checks results against double-precision CPU calculations, and reports median and p95 GPU latency. Softmax also checks that each row sums to one. When Compute Sanitizer is available, `ctest --test-dir build/release -R softmax_block_racecheck --output-on-failure` checks shared-memory access in the block kernel. [Reduction harness](benchmarks/reduction_bench.cu) · [Softmax harness](benchmarks/softmax_bench.cu)

To repeat the sweeps, run the following from the repository root. The scripts write CSV and JSON to `results/rtx_5060_ti/` using 10 warmups and 100 timed iterations by default. Override these with `WARMUP`, `ITERS`, and `SEED`.

```bash
bash scripts/run_reduction.sh
bash scripts/run_softmax.sh
```

To capture hardware counters, use `bash scripts/profile_reduction_ncu.sh` or `bash scripts/profile_softmax_ncu.sh` with Nsight Compute. The CSV's effective bandwidth estimates logical bytes moved by the algorithm. The profiler measures physical DRAM traffic. [Bandwidth model](docs/roofline.md) · [Recorded profiles](results/rtx_5060_ti/ncu/)

## Monte Carlo option pricing

The finance benchmark simulates European call payoffs with XORWOW, Philox, and antithetic Philox sampling. At 16,777,216 samples and 64 time steps, antithetic sampling reduced the estimated standard error from **0.00359 to 0.00179** while increasing median GPU time from **6.649 to 6.965 ms**. Each antithetic sample averages two paired paths. The harness reports a 95% confidence interval and the analytical Black–Scholes price. Reproduce the sweep with `bash scripts/run_monte_carlo.sh`. [Measured results](results/rtx_5060_ti/monte_carlo_README.md) · [Simulation kernels](kernels/monte_carlo/monte_carlo_kernels.cu) · [Methodology](docs/monte_carlo_notes.md)

For a compiler implementation of the final normalization step, see the companion [MLIR-to-CUDA Softmax Compiler Backend](https://github.com/Waknis/mlir-softmax-backend).
