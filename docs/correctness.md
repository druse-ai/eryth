# Correctness

## Correctness (M4 Pro, 4-bit, vs mlx-vlm main 0.8.5 / mlx 0.32.5)

Everything in this section was measured with the build of 13:06 to 13:16 on 2026-12-16, one prompt per length.
Attention's key block size and the `hc_pre` split changed later that day (fp32 summation order only, see
`docs/design.md`); none of these comparisons was rerun on the released build.

- **Per layer.** Layers 0, 2 and 3 of 40 were checked. On the engine's own layer input, their per-token relative L2
  error is:
  - attention or delta half: 1.6-1.8e-3 (mean);
  - MoE half: 2.8-3.8e-3 (mean).
  - This holds for those layers at 498 tokens and at 16,380 tokens, where sparse QSA is active. The other 37 layers,
    including layer 1 with the PLE projections, were not compared one by one.
- **Over 40 layers the error drifts with the reference's own noise.** mlx-vlm's prefill path and its
  token-by-token path differ from each other by 39% relative L2 at layer 39 on the same prompt. The engine is
  34% from the token-by-token path.
  - The likely cause: in layer 2 on the 498-token prompt, 183 of 498 tokens (37%) have an exact bf16 tie between
    the 8th and 9th expert, so any rounding difference upstream swaps experts there. Other layers and prompts were
    not counted.
- **Greedy tokens.** Exact identity over 128 tokens is not reachable against mlx-vlm itself; see the table below
  for the prefix lengths.
  - Where the engine and mlx-vlm part ways, the measured cause was always a near-tie.
    - Token 28 at depth 498: mlx-vlm had an exact bf16 logprob tie (-0.875 / -0.875).
    - The engine had a 0.15 logit margin.
  - Teacher-forcing the engine's tokens through mlx-vlm gives the agreement and max logprob gap in the table.
    Every disagreement is within 0.25 nats, and several are exact ties (gap 0.0).
  - `tools/ref.py logits` prefills the prompt in one mlx-vlm call, not in `generate_step`'s chunks of 2,048 tokens,
    so at 16,380 tokens its reference can differ from mlx-vlm's own generation in summation order.

Measured on the M4 Pro (M4 Pro, 20 GPU cores, 48 GB, macOS 26.7.3) on 2026-12-16, 4-bit mlx-community weights.
- These are development measurements on prompts that are not public (`docs/benchmarks.md`, section 1); their rows were taken out of `results.jsonl`, and the numbers will be replaced after the rerun on the canonical prompt set. The rows had machine state; the sampler records CPU contention only (see below and
  `docs/benchmarks.md`, section 1); it cannot show GPU work by other processes.
- Prompts: 2,044 and 16,380 tokens. Greedy, 128 generated tokens. Each value is one run.
- "after warm-up" (`decode_tps_after_warmup`) leaves out the first decode intervals: 9 in the eryth rows (the engine
  times from the 9th decoded token), 8 in these mlx-vlm rows (`tools/ref.py` then timed from the 8th). `tools/ref.py`
  now leaves out 9 like the engine and records `warm_skip_intervals`; these rows predate that.

| depth | runtime | decode tok/s | after warm-up | prefill tok/s | tokens = mlx-vlm | teacher-forced agree | max logprob gap |
|---|---|---|---|---|---|---|---|
| 2,044 | mlx-vlm | 57.46 | 57.54 | 346 | (reference) | | |
| 2,044 | mlx-vlm, MLX_MAX_MB_PER_BUFFER=2048 | 57.73 | 57.69 | 386 | | | |
| 2,044 | eryth | **79.29** | 79.20 | 118 | first 57 | 125/128 | 0.25 |
| 2,044 | eryth --spec 1 | 79.07 | 79.12 | 118 | first 57 | 125/128 | 0.25 |
| 16,380 | mlx-vlm | 47.28 | 47.36 | 586 | (reference) | | |
| 16,380 | mlx-vlm, MLX_MAX_MB_PER_BUFFER=2048 | 47.92 | 47.95 | 420 | | | |
| 16,380 | eryth | **78.81** | 78.85 | 114 | first 70 | 126/128 | 0.0 (2 exact ties) |
| 16,380 | eryth --spec 1 | 79.71 | 79.85 | 114 | first 70 | 126/128 | 0.0 |

**Speedup over the better mlx-vlm setting:**
- +37% at 2k (79.3 vs 57.7);
- +64% at 16k (78.8 vs 47.9).

**Engine run details:**
- GPU time is 12.2-12.7 ms per token, with 478 dispatches per pass. Peak RSS is 32.5 GB.
- Prompt lookup drafted 26 tokens at 2k (15 accepted) and 39 at 16k (21 accepted). On this thinking-mode text it
  is a wash.
- `--spec 1` emits the same tokens as plain decode.

**Contention during the engine runs:**
- 2k `--spec 1`: `PerfPowerServices` reached 86% CPU in one sample.
- 16k plain: Spotlight `mds` reached 56% CPU.
- Neither is GPU work.

**How the profile and the bandwidth probe compare (M4 Pro, depth 498):**
- Per-kernel profile (`--profile`): matvec kernels with more than 10 MB of weights run at 200-250 GB/s
  (`delta_in`, MoE gate/up, `lm_head`).
- Small per-layer kernels (`hc_pre`, `hc_post`, the router, out-proj, MoE down) are latency-bound at
  80-180 GB/s, and they are what remains.
- The bandwidth probe (`--bw`) reads 242 GB/s.

## Prefill exactness

The batched path does not reproduce the 8-token path bit for bit, and no faster path can. On this model any change
of summation order changes the logits by O(1) nats at depth:

- **Layer 0** matches the 8-token path to 6e-4 (attention half) and 3e-3 (MoE half) relative L2, about one bf16 ulp.
- **Layer 39** is 38% away, most likely because many tokens have an exact bf16 tie between the 8th and 9th expert
  (37% in layer 2 on the 498-token prompt, see Correctness), and one ulp upstream swaps experts. The same drift appears for:
  - the decode path compiled with fast math (`QW_FASTMATH=1`): 4e-3 at layer 0, 31% at layer 39;
  - mlx-vlm's own prefill vs its own token-by-token path: 39% at layer 39 (see Correctness).
- **Next token.** Batched vs 8-token path, max |dlogprob| over the vocab 4.8-5.9, top-20 2.1-3.7. Same next token
  at 16k (greedy prefix 22/64) and on the earlier 2k build (32/32); on the final 2k build the first token differs.
- **What is exact:** chunking within the batched path. A+B in one prefill vs A then B, both batched, gives logprob
  diff 0.0 and identical greedy tokens.

## Prompt caching

A cached state is exact only if it was computed with the same arithmetic as a fresh prefill of the same tokens.
Measured on an M4 Pro (MacBook Pro Mac16,7, 48 GB), 4-bit, 2,045-token prompt, full next-token logits compared as
raw fp32 rows (`tools/cache_exact_test.py`, 2026-12-16):

| state | vs the same tokens prefilled in one batched call |
|---|---|
| 2044 + 1, 2037 + 8, 1 + 2044, 15 + 1 (vs 16), every piece batched | byte-identical |
| snapshot at 2037, generate, restore, batched 8 | byte-identical |
| 2037 batched + 8 on the engine's default path (under 16 tokens: 8-token passes) | max dlogprob 4.08 |
| 1022 prompt + 32 generated tokens (decode arithmetic) as a live state | max dlogprob 1.61 |

So the batched path is split-invariant, but a short suffix on the default path and generated tokens are not
interchangeable with a fresh batched prefill: reusing them can change an answer. The server's policy follows from
that: every prefill is sent with `"path": "batched"`, and only prompt states are reused (snapshots, and the live state
right after a prefill), never a live state whose tail was generated; the next turn restores the previous prompt's
snapshot and prefills the rest. With that policy a cached prompt gives the same logits as an uncached one.
`--cache-generated` restores the faster reuse of generated history and is not exact. This policy is in the servers
on the `rust-server` branch (Python and Rust); the Python server on `main` predates it and does not guarantee
exact caching. The engine's `truncate` picks a snapshot by token equality alone, so it carries the same caveat.

