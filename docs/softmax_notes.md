# Softmax Notes

Softmax converts each row of logits into a probability distribution:

```text
softmax(x_i) = exp(x_i) / sum_j(exp(x_j))
```

The benchmark computes row-wise softmax for a row-major float32 matrix. Each row
is independent, which maps naturally to one thread, one warp, or one block per
row depending on row width.

## Numerical Stability

Optimized variants subtract the row maximum before exponentiation:

```text
softmax(x_i) = exp(x_i - max(x)) / sum_j(exp(x_j - max(x)))
```

This prevents overflow when logits are large and is the standard form used in
AI inference kernels. The `naive` variant uses bounded inputs and exists as a
simple baseline, not as production numerics.

## Reduction Structure

Softmax contains two row reductions:

- max reduction to find the row maximum
- sum reduction to normalize exponentials

After those reductions, every element is normalized and written to output.

## Memory Traffic

The v1 bandwidth estimate counts global matrix traffic:

```text
naive estimated bytes ~= 2 input reads + 1 output write
stable/optimized estimated bytes ~= 3 input reads + 1 output write
```

The estimate does not count register/shared-memory traffic and does not model
the cost of `expf`. This keeps the reported bandwidth honest but simple.

## Warp Per Row

`warp_small_row` assigns one warp to each row. This is useful when rows are
small enough that a warp can cover the row with a few lane-strided iterations.
It targets `cols <= 1024`, but the implementation is safe for larger rows by
having lanes stride across the row. Concretely, lane `i` visits columns `i`,
`i + 32`, `i + 64`, and so on during the max, sum, and output passes.

## Block Per Row

`block_reduce` assigns one CUDA block to each row. This is better suited to
moderate or large rows because 256 threads can cooperate on the max and sum
reductions before writing normalized output.

## Why Softmax Is Often Memory Sensitive

Softmax is not a pure memory copy because `expf` has real compute cost. In many
practical inference shapes, though, performance is strongly shaped by memory
traffic, row reductions, and synchronization overhead. The useful question is
not just "how many exponentials?" but also how often the row is reread and how
efficiently reductions are performed.

## Warp and block latency on the RTX 5060 Ti

Each entry is median CUDA-event latency in microseconds from the December 2,
2026 CSV run. Each shape used 10 warmups, 100 timed iterations, and seed 1234.

| Rows × columns | Stable one thread per row | One block per row | One warp per row |
| --- | ---: | ---: | ---: |
| 4,096 × 128 | 35.42 | 44.78 | 10.45 |
| 4,096 × 512 | 122.08 | 50.50 | 20.26 |
| 4,096 × 1,024 | 238.82 | 62.85 | 43.07 |
| 1,024 × 4,096 | 871.26 | 53.47 | 48.29 |

The warp kernel had the lowest median of all four implementations at each
shape. Its advantage over the block kernel narrowed as rows widened. The
warp kernel assigns eight independent rows to a 256-thread block. The block
kernel assigns those same 256 threads to a single row and uses shared memory
for both reductions. The two strategies trade parallelism within a row for
parallelism across rows. [All four variants and errors](../results/rtx_5060_ti/softmax_results.csv)

The block kernel includes a barrier after loading the row maximum so every
warp reads it before the shared buffer is overwritten by the sum reduction.
The current timing sweep and the matched 1,024 × 4,096 profiles include this
barrier. [Matched counters](../results/rtx_5060_ti/softmax_matched_profile.md) ·
[Run details and archived results](../results/rtx_5060_ti/softmax_README.md)
