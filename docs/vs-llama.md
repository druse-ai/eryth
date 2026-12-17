# eryth decode vs llama.cpp PR #34663 (distilled Qwen4-35B-A3B Metal plugin)

Date: 2026-12-16. Static analysis only: no GPU was used, nothing was run. Byte counts below are estimates of the
logical weight bytes a decoded token touches, computed from tensor headers; they are not measured memory traffic, and
the time attributed to them assumes a fixed bandwidth per byte. `README.md:N` references are to the internal README
of that date, not the published one; the facts they point to are now in `docs/design.md`, `docs/correctness.md` and
`docs/benchmarks.md`.

Compared:
- **PR #34663** ("distilled: Qwen4-35B-A3B Metal Plugin", ggml-org/llama.cpp, max-krasnyansky, open, head
  `3ede4287d2a1`, +16,895 lines). Code in `src/distilled/qwen4-35b-a3b/metal/`, docs in
  `docs/distilled/metal/qwen4-35b-a3b.md` and `docs/distilled/metal/qwen4-35b-a3b-backport-ideas.md`. All files are
  new in the PR, so `file:line` below is the line in the PR head. Weights: bartowski `Qwen4-35B-A3B-IQ4_NL.gguf`.
- **eryth** (this directory), mlx-community `Qwen4-35B-A3B-4bit` (affine, group 64, bf16 scales and biases).

Machine for every number below, ours and theirs: MacBook Pro (Mac16,7), Apple M4 Pro, 14-core CPU (10P+4E),
20-core GPU, 48 GB, 273 GB/s rated. Ours: the M4 Pro, macOS 26.7.3, `iogpu.wired_limit_mb` 40960. Theirs: the PR body
names "Apple M4 Pro, 20 GPU cores, 48 GB" and 273 GB/s; their macOS version is not given beyond "macOS 26+".

Speeds being explained:
- PR, resident mode, 4K prompt, `-n 256`, `-fa on`, `-c 32768`: decode 48.6 tok/s (Q8_0 KV) and 47.2 tok/s (F16 KV);
  mainline ggml-metal 45.5 and 45.9 (PR body, resident table). Their other tables give 47.7-53.7 tok/s and a GPU
  time of 18.84-18.87 ms per token (backport-ideas.md:13, :19, :100; qwen4-35b-a3b.md:112-113, :131-132).
- eryth: 79.8 / 79.1 / 77.1 tok/s at 2K / 16K / 64K, GPU 12.2-12.6 ms per token, 478 dispatches per token
  (README.md:126, :288-290; `gpu_ms_per_token` in a development row that is not in results.jsonl, because its
  prompt is not public).

## Short answer

By this estimate most of the gap is the weight file, not the engine (no measurement isolates it). The "IQ4_NL" GGUF stores only most routed experts in IQ4_NL. Every dense
matrix (GDN, attention, hyper-connections, shared expert) and the LM head are Q8_0, the router is F32, and some expert
tensors are Q6_K or Q8_0. Per decoded token that is 3.17 GB of weights against 1.90 GB for MLX 4-bit, +1.27 GB
(+67%). 77% of their bytes per token are Q8_0; IQ4_NL is 15%. At the same bandwidth per byte that alone is
7.1 ms of the 8.1 ms per token gap. The rest is their synchronous token loop (1.7 ms in the PR body
configuration). Their kernels are about 5% more bandwidth-efficient per byte than ours, which works in their favor.

Correction to the premise: our mlx-community 4-bit text weights are 31.26 GB, not 19-20 GB. 11.53 GB of that
is the PLE n-gram tables (16 rows read per token), so the rest is 19.73 GB. The IQ4_NL GGUF is 34.75 GB: 11.52 GB
PLE, 0.49 GB MTP layer (`blk.40`, Q4_0), 22.7 GB for the rest. IQ4_NL (18 bytes per 32 weights) and MLX affine 4-bit
group 64 with bf16 scale and bias are both exactly 4.5 bits per weight, so where both are 4-bit the bytes are equal.
The whole difference is which tensors stay at 8 bits or more.

## Estimated weight bytes per decoded token

From tensor headers only (`tools/active_bytes.py`: GGUF header from the first 16 MB of the HF file; safetensors
headers of the mlx-community snapshot). Routed experts count 8 of 256, embeddings and PLE one row per lookup, everything else in
full. MTP and vision are left out (neither runs in plain decode). Limits of the tool: it sorts tensors by name
patterns written for these two files (a snapshot with other tensor names, e.g. a `language_model.` prefix, can land
in "norms/other" and be counted in full), it reports each GGUF shard separately, and it counts table rows per
lookup without checking against the engine's actual reads.

| category | IQ4_NL GGUF MB/token (types) | MLX 4-bit MB/token | extra MB | ms at 175 GB/s |
|---|---|---|---|---|
| GDN projections (qkv+z, out, beta/alpha) | 1,089.2 (Q8_0; beta/alpha F32) | 570.4 | +518.8 | 2.96 |
| routed experts, 8 of 256 | 613.6 (IQ4_NL; Q6_K up in layers 0-9, Q6_K down in 0-3, 7, 31, 35; layer 39 Q6_K/Q8_0) | 566.2 | +47.3 | 0.27 |
| LM head (248,320 x 2048) | 540.3 (Q8_0) | 286.1 | +254.3 | 1.45 |
| hyper-connections (80 sites) | 361.9 (Q8_0) | 191.5 | +170.4 | 0.97 |
| full-attention projections | 289.7 (Q8_0) | 153.4 | +136.3 | 0.78 |
| shared expert | 134.0 (Q8_0) | 70.8 | +63.2 | 0.36 |
| router (2048 x 256, 40 layers) | 83.9 (F32) | 41.9 (bf16) | +41.9 | 0.24 |
| QSA indexer projections | 26.2 (BF16) | 7.4 | +18.8 | 0.11 |
| PLE projections (layer 1) | 22.5 (Q8_0) | 11.9 | +10.5 | 0.06 |
| output HC mixer | 8.4 (BF16) | 2.4 | +6.0 | 0.03 |
| token embedding, PLE rows | 0.003 | 0.02 | 0 | 0 |
| **weights total** | **3,169.7** | **1,902.1** | **+1,267.7** | **7.24** |

Non-weight traffic per token:
- GDN recurrent state, 30 layers x 32 heads x 128 x 128. Theirs is fp16, read once and written once, plus a
  snapshot-ring write whenever `n_seq_max <= 4` (`shaders/gdn.metal:29`, `:97-128`; `engine.mm:3187`): 94.4 MB.
  Ours is fp32, read from slot `cur` and written to the next slot (`src/kernels.metal:423-466`): 125.8 MB. That is
  31 MB more for us, -0.18 ms against us.
- Attention KV at 4K: both select 2,048 keys (512 blocks of 4) once the depth passes 2,048
  (`qwen4-metal-config.h:56-58`; README.md:66-68). K+V is 2,048 bytes per token per layer at 16 bits, so 41.9 MB
  per token over 10 layers (22.3 MB with their Q8_0 KV). Block-key scoring at 4K adds 2.6 MB. Equal for both.
- UD-Q4_K_M (our M4 Pro llama.cpp baseline, 43.6 tok/s at 2K, contended): an estimated 3,190 MB of weights per
  token, because its dense tensors are Q8_0 as well. Both GGUFs counted here come to about 3.2 GB per token; other
  GGUF quantizations were not counted. That is consistent with mainline ggml-metal (45.5-45.9), the plugin (47-54)
  and our llama.cpp baseline (43.6) sitting in the same band, but those numbers differ in depth, implementation, KV
  precision and timing method, so they are not a controlled comparison.

Totals and implied bandwidth:
- PR at 4K: 3.17 + 0.094 + 0.044 = 3.31 GB per token (F16 KV), 3.29 GB (Q8_0 KV).
  - GPU-only at 18.86 ms: 175 GB/s, 64% of the 273 GB/s rated.
  - Wall at 48.6 tok/s: 160 GB/s, 59% of rated.
- eryth at 2K: 1.90 + 0.126 + 0.042 = 2.07 GB per token.
  - At 12.5 ms GPU (79.8 tok/s, wall about equal to GPU because two passes are in flight): 166 GB/s, which is 61%
    of rated and 69% of the 242 GB/s our `--bw` probe reads (README.md:141).
- What-if, theirs: the same GGUF with every 2-D weight at 4.5 bpw would be 1.87 GB of weights per token (2.13 GB if
  the LM head stays Q8_0, which their loader requires: qwen4-35b-a3b.md:5). At their 175 GB/s that is 11.8 ms
  (or 13.2 ms) of GPU time, the same as ours.
- What-if, ours: eryth on MLX 8-bit would read about 3.55 GB of weights per token (derived from the 4-bit shapes
  with the weight words doubled). That predicts about 47 tok/s at our 166 GB/s, the plugin's speed.

## Ranked causes (PR body config: 48.6 tok/s = 20.58 ms vs ours 79.8 tok/s = 12.53 ms, gap 8.05 ms)

1. **Q8_0 trunk and LM head: +1.24 GB per token net, about 7.1 ms at 175 GB/s (88% of the gap).**
   - Split by category: GDN projections 2.96 ms, LM head 1.45 ms, hyper-connections 0.97 ms, attention projections
     0.78 ms, shared expert 0.36 ms, Q6_K/Q8_0 experts 0.27 ms, F32 router 0.24 ms, indexer, PLE and output HC
     0.20 ms. The GDN state offset is -0.18 ms.
   - The LM head alone has a measured point on their side: their MMA Q8_0 head reads 540 MB in 2.30 ms
     (backport-ideas.md:60), 235 GB/s. Ours reads 286 MB with `lm_head` at 200-250 GB/s (README.md:137-138), about
     1.2-1.4 ms.
   - They know the head is costly: they build a 286 MB Q4_0 shadow head, but only for MTP drafting, and keep Q8_0
     for the target "100% lossless" (backport-ideas.md:66-67; PR body). The non-MTP decode path always reads the
     Q8_0 head (`engine.mm:2481-2516`, `shaders/gemv-gemm.metal:359-408`).
   - Their docs never name the Q8_0 trunk as the decode bottleneck. They report decode as flat in depth (16K
     18.84 ms, short 18.87 ms GPU: backport-ideas.md:100), which is what a weight-bound loop looks like.
2. **Synchronous token loop: about 1.7 ms per token in the PR body configuration (20.58 ms wall minus 18.86 ms
   GPU). Their own tables bracket it between 0.5 and 2.3 ms.**
   - Resident decode is one command buffer per token, then `commit` and `waitUntilCompleted` (`engine.mm:3004`,
     `:3076-3078`).
   - After that comes a 1 MB F32 logits `memcpy` (`engine.mm:3159`), then llama.cpp's CPU sampler over 248,320 logits,
     then the CPU PLE gather and the encoding of the next token's ~670 dispatches (`engine.mm:2951`). The GPU idles
     through all of it.
   - eryth keeps two passes in flight and chains the next token on a GPU argmax (README.md:44-45;
     `src/engine.mm:1362-1389`), so our 0.13-0.20 ms of encoding per token (`encode_ms_per_token`) is hidden.
   - We have a measured point for the same effect in our own engine: serve-mode sampled decode is synchronous with CPU
     sampling (`src/engine.mm:1390-1400`). It runs 77.3 tok/s against 82.7 greedy at 2K (README.md:190), 0.84 ms per
     token.
   - Their 16K row (51.8 tok/s with 18.84 ms GPU) implies only 0.47 ms, so part of the 1.7 ms in the body run is
     something else (see the open questions).
3. **Per-byte kernel efficiency: about -0.7 ms, in their favor.** At their 175 GB/s our 2.07 GB would take 11.8 ms;
   we take 12.5 ms.
   - They issue about 670 dispatches and about 600 explicit barriers per token at 4K on a concurrent encoder.
     - GDN layer: 15 (hc_mix 3, qkvz/ba gemv 2, fused GDN 1, conv save 1, out 1, hc_mix 3, MoE 4).
     - Attention layer: 21 (hc_mix 3, three projection gemvs, rope/KV, index key store and pool, index query prep,
       score, top-k, split attention, reduce, out, hc_mix 3, MoE 4).
     - Embedding, PLE and head add 9. Sources: `engine.mm:875-986`, `:1003-1180`, `:1407-1498`, `:2280-2464`.
   - We issue 478 on a serial encoder (`src/engine.mm:770-781`, `:800-875`, `:895`). Despite about 190 more dependent
     steps, their kernels deliver more bytes per second. Their Q8_0 gemv (2 rows per half-simdgroup, half4 dot,
     `shaders/gemv-gemm.metal:79-220`) streams large rows with one scale per 32 weights.
   - Their hyper-connection mix is latency-bound like ours: 4.64 ms for about 370 MB at T=3, about 80 GB/s
     (backport-ideas.md:60). It runs a separate 4-threadgroup `hc_norm` before the down and up kernels
     (`engine.mm:895-904`). Ours folds the norm into sum-of-squares partials (README.md:53-56) and measures 80-180 GB/s
     on these kernels (README.md:139-140).
   - So dispatch count is not a net cause of the gap. It is where both engines lose bandwidth.

Checked and not a cause:
- **IQ4_NL lookup-table dequant.** IQ4_NL is 472 MB (15%) of their bytes per token. Their MoE kernels stage the
  16-entry table in threadgroup memory (`shaders/moe.metal:486-493`, `shaders/common.metal:278-310`). At T=3 their
  deduplicated gate+up reads about 1.13 GB in 5.84 ms (backport-ideas.md:53), about 193 GB/s, so it is not ALU-bound
  there. Our affine trick (README.md:47-51) mattered for us because our kernels were ALU-bound. Their Q8_0 bulk is
  the cheapest format to dequantize.
- **CPU syncs inside a token.** In resident mode neither engine reads anything back inside a token. Their routing is
  `kernel_moe_router_logits` (65 threadgroups) then `kernel_moe_router_topk` on the GPU (`engine.mm:1407-1426`). The
  shared expert runs as slot 9 of the same gate/up and down dispatches (`qwen4-metal-config.h:36`). There is no
  indirect dispatch in resident mode; indirect and `MTLSharedEvent` doorbells are only for SSD streaming. Ours
  computes routing in the router's last threadgroup (README.md:58-59).
- **Attention and QSA indexer at 4K.** The KV and block keys are about 44 MB per token for both (1.3% of their bytes,
  2.1% of ours). The projections are counted in cause 1. Their split attention uses 4 x 16 threadgroups, and
  `idx_topk_only` is one threadgroup (`engine.mm:1129-1160`). Our depth-dependent cost is `idx_topk`, 0.39 ms at 16K
  (README.md:432-433). Neither moves the 4K gap by more than a few tenths of a ms.
- **GDN recurrence.** Their fp16 state reads 31 MB less than our fp32 state (see above). That is in their favor and
  small.

## What could not be established without running

- Their per-stage GPU times at T=1. The docs give stage times only for verify T=3 (lm_head 2.30, gdn 6.91, attn 1.87,
  hc_mix 4.64, moe_gate_up 5.84 ms), and those were taken with `LLAMA_DISTILLED_PROFILE=1`, which commits and waits
  after every stage (`engine.mm:3017-3040`), so each stage carries its own launch cost.
- The split of their host time between llama.cpp sampling, the logits copy, encoding and the PLE gather. Also why
  their own decode numbers range from 47.2 to 53.7 tok/s across tables (`-c 4096` vs `-c 32768`, 4K prompt vs short,
  llama-cli vs llama-bench, Round 6 vs final build).
- Our own per-stage times at depth 4K. The README has kernel-family bandwidths only at depth 498, and no stage table
  is stored in results.jsonl.
- Layer 39's MoE gate/up: gate Q6_K with up Q8_0 has no specialized pipeline and falls back to `kernel_moe_gu_generic`
  (`engine.mm:752-760`). Its cost is unknown (1 layer of 40).
- Quality. The comparison is not iso-quality: MLX 4-bit puts the GDN, attention, HC and LM head at 4 bits where the
  GGUF keeps Q8_0. Our correctness numbers compare against mlx-vlm on the same 4-bit weights (README.md:86-120), not
  against a higher-precision reference.

## Naming

The PR's plugin builds a library named `llama-distilled-qwen4-metal` (`CMakeLists.txt:30`) with a config header
`qwen4-metal-config.h`, and it logs with the prefix `qwen4-metal:` (`plugin.mm:183`, `:209`; `engine.mm:377`). Its
plugin id is `qwen4-35b-a3b-metal`, in `src/distilled/qwen4-35b-a3b/metal/`. To avoid confusion with it, this
project (eryth) is being renamed.

## Reproducing the byte table

```
curl -L -r 0-16777215 -o iq4nl_head.bin \
  "https://huggingface.co/bartowski/Qwen4-35B-A3B-GGUF/resolve/main/Qwen4-35B-A3B-IQ4_NL.gguf"
python3 tools/active_bytes.py --gguf iq4nl_head.bin
python3 tools/active_bytes.py --mlx /path/to/mlx-community/Qwen4-35B-A3B-4bit   # local snapshot dir
```
