# Softmax profile at 1,024 × 4,096

At the same FP32 matrix shape, the warp-per-row kernel posted a lower median latency despite lower achieved occupancy and lower measured DRAM throughput. Each kernel processed the same 1,024 rows. The warp kernel mapped eight rows to each 256-thread block and launched 128 blocks. The block kernel mapped one row to each 256-thread block and launched 1,024 blocks.

| Kernel | Median latency (µs) | Achieved occupancy | Registers/thread | DRAM (GB/s) | Long scoreboard |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Block per row](ncu/softmax_block_reduce_1024x4096_33b8a51.csv) | 53.47 | 90.04% | 22 | 306.73 | 43.58% |
| [Warp per row](ncu/softmax_warp_small_row_1024x4096_33b8a51.csv) | 48.29 | 56.81% | 40 | 137.93 | 78.72% |

Latency comes from the separate [100-iteration CUDA-event sweep](softmax_results.csv). The linked Nsight Compute CSVs contain the four counters for one selected launch of each kernel. DRAM throughput counts bytes accessed in DRAM per second, in decimal GB/s. Long scoreboard is the percentage of active warp cycles spent waiting for a dependency on a local, global, surface, or texture memory operation.

## Reproduce the profiles

The capture used an RTX 5060 Ti, driver 621.24, CUDA 13.2 and Nsight Compute 2026.1.1 on WSL. Both reports used the [synchronized block reduction](https://github.com/Waknis/cuda-perf-lab/commit/33b8a51). Application replay collected each logical launch in three passes, with ten warmups per pass. GPU clocks ran freely and the profiler did not flush caches between launches.

Run from the repository root with `nvcc` and `ncu` on `PATH`. A new output directory keeps local measurements separate from the recorded CSVs.

```bash
cmake --preset configure-release
cmake --build --preset build-release
out=$(mktemp -d)
metrics=sm__warps_active.avg.pct_of_peak_sustained_active,launch__registers_per_thread,dram__bytes.sum.per_second,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct

for variant in block_reduce warp_small_row; do
  report="$out/softmax_${variant}_1024x4096"
  ncu --replay-mode application --cache-control none --clock-control none \
    --kernel-name "regex:${variant}_kernel" --launch-skip 10 --launch-count 1 \
    --metrics "$metrics" --export "$report" \
    ./build/release/softmax_bench --variant "$variant" --rows 1024 --cols 4096 \
    --warmup 10 --iters 1 --seed 1234
  ncu --import "$report.ncu-rep" --page raw --print-units base \
    --metrics "$metrics" --csv > "$report.csv"
done
echo "$out"
```
