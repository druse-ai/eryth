# Prefill without tensor ops (M4 and earlier)

GPUs without neural accelerators (the tensor-op gate off, [design](design.md#tensor-op-prefill-m5-and-later)) run the
batched prefill with the kernels below, in `src/kernels_sg.metal` (built into the Metal 3.2 library after
`src/kernels.metal`) and dispatched by `src/prefill_sg.inc`. The tensor-op path (M5 and later) uses none of them.
Each change has a switch back to the kernel it replaces; the result row's `knobs.sg_prefill` records them.

| change | switch | exactness |
|---|---|---|
| `qmm2`: the matmuls in other tiles. Dense 64x64 in 2x2 simdgroups, experts 32x64 (gate/up) and 32x128 (down) in 1x4, HC mix 64x128; the weight tile stored n-major (k contiguous, vector stores) and read with transposed fragment loads; the next K step's raw words held in registers during the MMAs; a partial expert tile skips the MMAs of its empty 8-row fragments | `QW_Q2=0` | bit-identical |
| HC projection: the 256 down columns in 64-column tiles, the 4 inject columns in an 8-column tile (instead of a 64-column tile of their own), K split as for the 260 columns together | `QW_Q2=0` | bit-identical |
| gated delta: `delta_qk_p` normalizes q and k and computes the gates of all the chunk's tokens in parallel (delta_step's expressions and 8-lane reduction), then `delta_step2` runs delta_step's recurrence on them | `QW_DELTA2=0` | bit-identical |
| `dconv_p4`: the causal conv for 4 channels and 8 tokens per thread (each window row loaded once) | `QW_DCONV4=0` | bit-identical |
| `idx_score_p`: the indexer scores 8 tokens per threadgroup, so a block key is read once per 8 tokens | `QW_IDXP=0` | bit-identical |
| a concurrent compute encoder with a barrier after every dispatch, except that the gated-delta z projection runs next to the recurrence and the shared expert's matmuls next to the routed experts' (they touch different buffers or rows) | `QW_CONC=0` | bit-identical (same dispatches) |
| `attn_mma_p`: attention on simdgroup matrices, one threadgroup per (token, KV head, 512 keys) with the KV head's 8 q heads as matrix rows; bf16 q.K products summed in fp32, the online softmax per 16 keys, P.V with P split into three bf16 terms (hi + mid + lo = P exactly, so each product is the fp32 product); 5 partials per head instead of 33, merged by `attn_combine_p` | `QW_ATTMMA=0` | sums reordered: chunk-invariant, passes the E2 gate, not bit-identical ([correctness](correctness.md#prefill-without-tensor-ops)) |

**Why the bit-identical rows are bit-identical.** `qmm2` feeds the same half operands to the same sequence of 8x8
simdgroup MMAs into one fp32 accumulator per output as `qmm` does, and an MMA output does not depend on the other
rows and columns of its fragment (`tools/row_invariance.mm`). The other rows evaluate the replaced kernel's
per-element expressions in the same order. `tools/qmm_bench.mm` compares every `qmm2` shape with `qmm` bit for bit;
`tools/attn_check.mm` compares the two attention kernels with each other and with a float64 reference.

## Measured speed

MacBook Pro Mac16,6 (M4 Max: 12P + 4E CPU, 40-core GPU, 48 GB, 546 GB/s rated, macOS 26.6.2,
`iogpu.wired_limit_mb` 40960), Qwen4-35B-A3B 4-bit, the canonical prompts, `--exact-plain --kv 16 --warmup 1024
--gen 128`. Before is the engine without these kernels; after is these kernels with their defaults (`attn_mma_p` on).
Each cell is the median of 3 interleaved repeats in rotated order, same machine and day, min-max in brackets. Every
row is one `tools/bench.sh` run inside `tools/rowguard.py`, under the GPU lock, after 60 s of rest; a row that
rowguard marks contended is run again, and the last clean attempt counts. Rows:
[`bench/prefill-no-tensor-ops-m4max.jsonl`](bench/prefill-no-tensor-ops-m4max.jsonl).

| prompt (tokens) | prefill before, tok/s | prefill after, tok/s | change | decode before, tok/s | decode after, tok/s |
|---|---|---|---|---|---|
| 2K (1,792) | 1,433 (1,429-1,433) | 1,748 (1,745-1,748) | +22% | 166.1 (165.4-166.4) | 165.3 (164.9-165.5) |
| 16K (16,128) | 1,310 (1,300-1,314) | 1,589 (1,588-1,610) | +21% | 156.0 (155.6-157.9) | 156.8 (156.0-157.0) |
| 64K (65,280) | 1,137 (1,137-1,147) | 1,396 (1,394-1,398) | +23% | 149.7 (149.6-150.4) | 151.0 (150.7-151.5) |

Decode runs none of these kernels: its medians differ by less than 1%, a tie within noise. A 64K row (model load,
warm-up, prefill and decode) took 3,325-3,385 J after and 4,368-4,720 J before, by the machine-state sampler's
system power.

## Where the time goes

M4 Max (MacBook Pro Mac16,6: 12P + 4E CPU, 40-core GPU, 48 GB, 546 GB/s rated, macOS 26.6.2,
`iogpu.wired_limit_mb` 40960), 4-bit, the last chunk (1,792 tokens) of the canonical prompts, `QW_PPROF` (one
command buffer per kernel, so the concurrent encoder's overlap is not counted), GPU ms:

| kernel | 2K before | 2K after | 16K before | 16K after |
|---|---|---|---|---|
| expert gate/up (`qmm_gug` / `q2gug_a`) | 275 | 218 | 301 | 237 |
| shared 8192x2048 matmuls (`qmm_x` / `q2x_a`) | 207 | 189 | 226 | 204 |
| expert down (`qmm_dng` / `q2dng_b`) | 140 | 107 | 152 | 116 |
| attention (`attn_decode` / `attn_mma_p`) | 71 | 58 | 174 | 138 |
| dense 2048x4096 | 104 | 96 | 113 | 104 |
| gated-delta recurrence | 83 | 59 | 91 | 64 |
| HC projection | 74 | 60 | 81 | 65 |
| HC mix (`qmm_mix` / `q2mix_c`) | 67 | 56 | 74 | 61 |
| whole chunk (sum of kernels) | 1,254 | 1,059 | 1,502 | 1,234 |

## Tried, no gain

On the M4 Max above: K and V staged as fp32 in threadgroup memory for the scalar attention; the scalar attention's
threadgroups in split-major order (3%, within noise); q and k kept in fp32 between `delta_qk_p` and `delta_step2`
(slower than bf16, which is exact there); skipping the MMAs of output columns past N at run time (3.5x slower than
the full tile; the HC split does it at compile time); `attn_mma_p` with 8-key steps or 256-key splits (within 5%).
P rounded to one bf16 term makes `attn_mma_p` 26% faster and two terms 13%, but both change the attention weights
themselves, so it keeps three.
