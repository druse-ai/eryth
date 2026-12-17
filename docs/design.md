# Design

## Design

- **One command buffer per pass.** Nothing syncs on the CPU inside a token.
  - Plain decode keeps two passes in flight. Each pass reads its input token from the previous pass's GPU argmax.
  - About 460 dispatches per token at depth < 2k, about 480 with sparse attention.
- **Quantized matvec.** MLX-style affine dot:
  - x is prescaled by 16^-i (4-bit) or 256^-i (8-bit), so the masked, unshifted weight word multiplies directly.
  - The group scale and bias are applied once per 16 values.
  - This alone took decode from 54 to 77 tok/s on the M4 Pro, because the kernels were ALU-bound and not
    bandwidth-bound.
- **Hyper-connections.**
  - `hc_pre`: stream norms, the 260-row down/inject projection, and the weight loads issued before the norm.
  - `hc_post`: up projection, sigmoid mix, mean.
  - The RMS of H comes from sum-of-squares partials that every H writer publishes (embed, PLE, out-proj,
    MoE down), so `hc_pre` does not reread H.
- **MoE.**
  - The router's last threadgroup computes the routing once. It uses a device-scope fence and an atomic counter
    (Metal 3.2): softmax, top-8 and the sorted unique-expert list.
  - Gate+up+SwiGLU reads each unique expert once for all tokens of a verify pass.
  - Down splits the experts across simdgroups and sums per token in the reference order.
- **Delta layers.**
  - `delta_in` fuses the qkv/z/b/a projections with the causal conv.
  - `delta_step` holds the fp32 state, 5 slots for rollback.
  - Then a gated norm, and out-proj fused with the HC injection.
- **QSA attention.**
  - Dense below 2048 keys.
  - Above that, sparse: the indexer scores 4-token block means, a radix top-512 picks blocks, plus the tail.
- **Numerics follow mlx-vlm.**
  - Activations are rounded to bf16 at the same points.
  - Router top-k ties go to the higher expert id, because mlx `argpartition` is a stable ascending sort.
  - Logits are bf16 and argmax takes the first maximum.
  - Kernels compile with `MTLMathModeSafe` (no reassociation) and fast math functions. Per-token arithmetic is
    therefore identical for every NT, and a verify pass reproduces sequential decode bit for bit (checked with
    `--draft-test FILE:wrong`).
  - Fast math (`QW_FASTMATH=1`) is about 5% faster but breaks that equivalence.
- **Per machine.** The GPU name picks the defaults: NSG 2, or 4 on Max/Ultra. `--nsg` overrides it.
- **Decode changes after the Correctness table below (2026-12-16 evening).** Attention splits the keys into
  blocks of 64 (was 128), and `hc_pre` splits each stream over 4 simdgroups (`QW_HSPLIT`). Both change fp32
  summation order only; decode is 79.8 tok/s at 2k (was 79.3). The mlx-vlm token comparison has not been rerun
  since (no mlx-vlm venv on the M4 Pro).
- **Speculative decode.** `--spec K` uses prompt lookup (3-gram, then 2-gram) for up to K drafts, verified in one
  pass of K+1 tokens. The conv rows are committed and the delta-state slot advanced only for accepted tokens; the
  KV is overwritten by position.

## Batched prefill

Prompts of 16 tokens or more (`QW_PMIN`) go through a batched path; shorter ones, and the decode passes, use the
8-token path. `QW_PREFILL=old|batched` forces one. `prefill` in serve mode takes `"path": "chunk8"|"batched"`.

- **Chunks.** The prompt runs in chunks of up to 2048 tokens (`QW_CMAX`), one command buffer per chunk. Within a
  chunk every matmul runs over all its tokens at once:
  - `qmm`: simdgroup-matrix kernel on MLX 4/8-bit weights. 64x64 output tiles (32x64 for experts), K steps of 32,
    weights dequantized to half in threadgroup memory, fp32 accumulation, next K step prefetched during the MMAs.
    Inputs come straight from bf16 activations or with the HC norm or the PLE gate fused into the load.
  - Skinny outputs (HC down/inject, router, shared gate) split K. The split depends only on N and K, never on the
    chunk length, so a prompt gives the same result however it is chunked (split-prefill check: diff 0.0).
  - MoE: `route_p` routes every token, `moe_group_p` builds a tile table grouped by expert, then one gate/up+SwiGLU
    and one down matmul over all experts, and `moe_comb_p` sums in the reference order.
  - The gated-delta recurrence, attention (dense, and QSA sparse with indexer scoring and top-512 per 128-token
    sub-chunk), norms and conv states reuse the decode kernels over the chunk, so per-token math there is the same
    as decode. The matmuls differ from decode in more than summation order: `qmm` rounds dequantized weights to
    half (11-bit significand) in threadgroup memory and converts bf16 activations to half, clamped to +-65504 (bf16
    values below half's normal range, 6.1e-5, lose precision). Decode keeps both in fp32.
- **Speed (M4 Pro, 4-bit, warm;
  development measurements on prompts that are not public (`docs/benchmarks.md`, section 1); their rows were taken out of `results.jsonl`, and the numbers will be replaced after the rerun on the canonical prompt set).**

  | prompt | 8-token path | batched | mlx-vlm (better setting) | decode after |
  |---|---|---|---|---|
  | 2,045 | 116-121 tok/s | 740 tok/s | 386 tok/s | 79.8 tok/s |
  | 16,381 | 114 tok/s | 674 tok/s | 586 tok/s | 79.1 tok/s |
  | 65,530 | | 648 tok/s (101 s) | | 77.1 tok/s |

  - The CLI now does a 1024-token warm-up prefill before the timed one (`--warmup N`, 0 to skip; the row records
    it). A cold first prefill on a fresh process is 10-20% slower (first GPU touch of weights and buffers); a
    running server is always warm.
- **Where the time goes** (M4 Pro, one 2k chunk, 2.8 s GPU; a one-off per-kernel timing during development, not a
  row in `results.jsonl`, not repeated on the other machines): expert gate/up 22% (4.5 TFLOPS), shared 8192x2048
  matmuls 17% (6 TFLOPS), expert down 11%, other dense matmuls 21%, attention 7%, delta recurrence 6% (sequential
  per token). At 64k depth sparse attention and the indexer grow to 21% of a chunk.
- **Expert grid.** `moe_group_p` writes the tile count, but the host launches the expert matmuls with a worst-case
  grid (every expert one partial tile plus full tiles) and idle tiles return at once; indirect dispatch is not used.
- **Tried, no gain** (one-off M4 Pro measurements, not in `results.jsonl`): 64-row expert tiles (`QW_BMG64`, 15%
  slower at 2k), 32-row dense tiles, K steps of 64 (`QW_QBK=64`).

## 8-bit KV cache (`--kv 8`)

Optional; the default stays bf16 (`--kv 16`), whose numerics are unchanged. `eryth --kv 8`, `eryth serve --kv 8`,
`server.py --kv 8` (or `KV=8 server/run_host.sh`). `info` reports `kv_bits`, `bk_bits` and `kv_bytes_per_token`; CLI
rows carry `kv_bits`/`bk_bits`.

- **Format: q8_0, as llama.cpp's `-ctk q8_0 -ctv q8_0`.** Blocks of 32 values, int8 `round(x / d)` with one fp16
  scale `d = max|x| / 127`. One cache row (one position of one KV head, 256 dims) is 256 int8 + 8 halves = 272 bytes
  instead of 512. K is quantized after its norm and RoPE, V as projected.
- **Covered:** decode attention (dense and QSA sparse), batched prefill attention (same kernels), snapshots and
  copy-on-write (row sizes come from the layout), `--ctx auto` (bytes/token from the layout).
- **Indexer.** The QSA block keys (the 4-token means that every decode step scores, so their reads grow with
  depth) are q8_0 too (`bk_bits` 8; `QW_BK8=0` keeps them bf16). The raw per-token indexer keys stay bf16: they are
  only read to build a block mean once per 4 tokens. At 64k this cut `idx_score` from 230 to 182 us per token.
- **Bytes per token** (10 attention layers): 23,680 (kv16) -> 13,780 (kv8). `--ctx auto` on the M4 Pro (wired limit
  40 GB): 285,696 -> 490,496 tokens.
- **Kernels.** The write gathers each 32-value block through threadgroup memory so one lane owns 8 consecutive values
  (a first version with per-block `simd_max` and byte gathers cost 13 us per layer). The kv8 attention reads two
  rows per step (each half-simdgroup one row, 16 bytes per lane) and merges the two softmax states at the end.

**Measured on the M4 Pro, 2026-12-16** (4-bit; development measurements on prompts that are not public (`docs/benchmarks.md`, section 1); their rows were taken out of `results.jsonl`, and the numbers will be replaced after the rerun on the canonical prompt set). Prompts: 2k and 16k as
above; 64k, 256K and 512K are long contexts made by `tools/mkids.py` from about 4 MB of the internal development
repository's sources, notes and scripts (664 unique files, no repeated text; not public and not the 55 files of this
repository, see `docs/benchmarks.md` section 1), so sparse QSA attention selects among genuinely different blocks.
Each kv16/kv8 pair ran back to back, one run each; absolute decode speed on the M4 Pro moved between 79 and 86 tok/s
across the afternoon for both settings, so compare within a pair.

Speed (CLI rows, final kernels, 128 tokens; 256K/512K through `tools/kv_compare.py`, 64 tokens):

| prompt | kv16 prefill | kv8 prefill | kv16 decode | kv8 decode |
|---|---|---|---|---|
| 2,045 | 739 tok/s | 717 tok/s | 79.5 tok/s | 80.1 tok/s |
| 16,381 | 674 tok/s | 653 tok/s | 79.0 tok/s | 79.4 tok/s |
| 65,534 | 650 tok/s | 635 tok/s | 81.4 tok/s | 81.5 tok/s |
| 262,142 | 578 tok/s (454 s) | 576 tok/s (455 s) | 74.4 tok/s | 76.7 tok/s |
| 524,286 | does not fit (ctx auto 285,696) | 519 tok/s (1,010 s) | needs 128 GB | 69.7 tok/s |

- Decode with kv8 was equal or faster in the 2k to 64k pairs (by 0.1 to 0.6 tok/s, single runs; attention reads 272
  instead of 512 bytes per row; at 16k the attention kernel takes 415 us per token vs 448 for bf16). At 256K the
  table's kv8 value is from the first kv8 kernel; the final-kernel kv8 run gave 71.9 tok/s against kv16's 74.4
  (rows 17:08:29 and 16:13:12, both contended), so kv8 is not shown to be faster at every depth. On the M5 Max (8-bit
  weights) kv8 decoded faster at every length measured, 2K to 1M (single runs, several
  contended; development runs on prompts that are not public, not published).
- Prefill with kv8 is 2-3% slower up to 64k (the quantizing write and int8 dequantization in the prefill
  attention, which is compute-bound there) and equal at 256K.
- 512K needs `--ctx 528384`, just above the kv8 auto cap of 490,496 (it eats into the 4 GB reserve; minimum free
  memory 7%, swap +0.6 GB over the run). The 256K/512K rows ran with the first kv8 attention kernel and, for 256K kv8 and 512K,
  while another job copied 21 GB from the M4 Pro to a network share (marked in the rows); the final-kernel 256K kv8 rerun
  decoded at 71.9 tok/s with other foreign work on the machine.

Quality, kv8 vs kv16. Teacher-forced: kv16's own greedy tokens are fed to both and the next-token distributions are
compared at each of 64 steps (step 0 = the next token after the prompt). Noise floor: the same comparison for bf16
with attention split into 32-key instead of 64-key blocks (`QW_KS=32`), which changes only fp32 summation order.

| prompt | argmax agree | KL(kv16‖kv8) mean / max | top-20 \|dlogprob\| mean | identical greedy prefix (of 64) |
|---|---|---|---|---|
| 2,045 | 59/64 | 0.019 / 0.44 | 1.04 | 0 (first token differs) |
| 16,381 | 64/64 | 0.020 / 0.38 | 1.17 | 64/64 |
| 65,534 | 58/64 | 0.043 / 1.3 | 1.55 | 0 (first token differs) |
| 262,142 | 59/64 | 0.021 / 0.47 | 1.44 | 0 (first token differs; first kv8 kernel: 8) |
| noise floor, 2,045 | 60/64 | 0.019 / 0.47 | 0.91 | 0 |
| noise floor, 16,381 | 63/64 | 0.011 / 0.12 | 1.05 | 37 |

- At 2k kv8 moves the distribution as much as reordering fp32 sums in bf16 attention does (same KL); at 16k about
  twice as much (0.020 vs 0.011). The control measures sensitivity to summation order only and was run at 2k and 16k
  only, so the 64k and 256K values (including 64k's 0.043) have no control. The large top-20 logprob differences
  are consistent with this model's sensitivity to bf16 expert near-ties (see "Prefill exactness").
- Free-running greedy text diverges early whenever the first token is a near-tie (2k: 9764 vs 1596), but stays on
  topic: at 256K both kv16 and kv8 begin "We need to read the source and explain step by step what it does. The
  "source" here is a large corpus of files...", and at 512K kv8 writes "The user has given me a large corpus of
  files and asked: "Read the following source and explain, step by step, what it does." ... a research monorepo."
- **512K with a bf16 reference needs 128 GB:** kv16 at 512K needs ~12.4 GB of KV, which does not fit next to
  the weights on the M4 Pro.

