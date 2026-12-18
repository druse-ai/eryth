# eryth decode vs llama.cpp PR #34663 (distilled Qwen4-35B-A3B Metal plugin)

Why ggml-org/llama.cpp PR #34663 ("distilled: Qwen4-35B-A3B Metal Plugin", head `3ede4287d2a1`, bartowski
`Qwen4-35B-A3B-IQ4_NL.gguf`) decodes slower than eryth (mlx-community `Qwen4-35B-A3B-4bit`) on the same machine, a
MacBook Pro M4 Pro (20-core GPU, 48 GB, 273 GB/s rated). This is static analysis: byte counts are estimates of the
weights a decoded token touches, from tensor headers, not measured traffic.

The speeds explained: the PR body reports 48.6 tok/s (Q8_0 KV) and 47.2 (F16 KV) at a 4K prompt, with 18.84-18.87 ms
of GPU time per token; mainline ggml-metal gets 45.5-45.9. eryth's development build decoded 79.8 tok/s at 2K with
12.5 ms of GPU time and 478 dispatches per token.

## Finding: most of the gap is the weight file

The "IQ4_NL" GGUF stores only most routed experts in IQ4_NL. Every dense matrix (gated delta net, attention,
hyper-connections, shared expert) and the LM head are Q8_0, the router is F32, and some expert tensors are Q6_K or
Q8_0. IQ4_NL and MLX affine 4-bit (group 64, bf16 scale and bias) are both 4.5 bits per weight, so the difference is
which tensors stay at 8 bits or more. Per decoded token (routed experts 8 of 256, embeddings and PLE one row per
lookup, MTP left out):

| category | GGUF MB/token | MLX 4-bit MB/token | extra ms at 175 GB/s |
|---|---|---|---|
| gated delta net projections | 1,089.2 (Q8_0) | 570.4 | 2.96 |
| routed experts | 613.6 (mostly IQ4_NL) | 566.2 | 0.27 |
| LM head | 540.3 (Q8_0) | 286.1 | 1.45 |
| hyper-connections | 361.9 (Q8_0) | 191.5 | 0.97 |
| attention projections | 289.7 (Q8_0) | 153.4 | 0.78 |
| shared expert | 134.0 (Q8_0) | 70.8 | 0.36 |
| router | 83.9 (F32) | 41.9 (bf16) | 0.24 |
| indexer, PLE, output mixer | 57.1 | 21.7 | 0.20 |
| **total** | **3,169.7** | **1,902.1** | **7.24** |

That is +1.27 GB (+67%) per token. With the attention KV (about 42 MB at 4K for both) and the recurrent state (94.4 MB
fp16 for theirs, 125.8 MB fp32 for ours), the PR reads 3.31 GB per token: 175 GB/s at 18.86 ms of GPU time. eryth
reads 2.07 GB: 166 GB/s at 12.5 ms, 69% of the 242 GB/s its `--bw` probe reads.

## Ranked causes of the 8.05 ms gap (20.58 ms vs 12.53 ms per token)

1. **Q8_0 trunk and LM head: about 7.1 ms (88%)** at 175 GB/s, net of the 0.18 ms our larger recurrent state costs.
   Their MMA Q8_0 head reads 540 MB in 2.30 ms; ours reads 286 MB at 200-250 GB/s. They build a Q4_0 shadow head only
   for MTP drafting and keep Q8_0 for the target.
2. **Synchronous token loop: about 1.7 ms** (20.58 ms wall minus 18.86 ms GPU; their tables bracket it at 0.5-2.3 ms).
   Each token is one command buffer, then `waitUntilCompleted`, a 1 MB logits copy, llama.cpp's CPU sampler over
   248,320 logits and the encoding of the next ~670 dispatches, while the GPU idles. eryth keeps two passes in flight
   and chains the next token on a GPU argmax, hiding its 0.13-0.20 ms of encoding. Its own synchronous path (sampled
   decode in serve mode) runs 77.3 tok/s against 82.7 greedy at 2K, 0.84 ms per token.
3. **Per-byte kernel efficiency: about -0.7 ms, in their favor.** At their 175 GB/s our 2.07 GB would take 11.8 ms; we
   take 12.5 ms. They issue about 670 dispatches with about 600 barriers on a concurrent encoder, we issue 478 on a
   serial one, so dispatch count is not a net cause. Both engines' hyper-connection kernels are latency-bound
   (theirs about 80 GB/s, ours 80-180 GB/s).

Not causes: IQ4_NL table dequant (their deduplicated expert gate/up reads about 193 GB/s); CPU syncs inside a token
(neither engine has any in resident mode); attention and the QSA indexer at 4K (about 44 MB per token for both); the
recurrent state (theirs is 31 MB smaller).

## What-ifs

- The same GGUF with every 2-D weight at 4.5 bits would read 1.87 GB of weights per token (2.13 GB with the Q8_0 LM
  head their loader requires): 11.8 ms (13.2 ms) at their 175 GB/s, the same as ours.
- eryth on MLX 8-bit would read about 3.55 GB per token, predicting about 47 tok/s at our 166 GB/s: the plugin's
  speed.
- UD-Q4_K_M also keeps its dense tensors at Q8_0 (about 3,190 MB per token), consistent with llama.cpp builds landing
  between 43.6 and 53.7 tok/s on this machine, though those runs differ in depth, KV precision and timing.

## Open questions

Their per-stage GPU times at one token (their stage table is for 3-token verify, taken with a commit and wait after
every stage); the split of their host time between sampling, the logits copy, encoding and the PLE gather; the cost of
layer 39's Q6_K/Q8_0 gate/up, which falls back to a generic kernel. The comparison is not iso-quality: MLX 4-bit puts
tensors at 4 bits that the GGUF keeps at Q8_0.

## Reproducing the byte table

```
curl -L -r 0-16777215 -o iq4nl_head.bin \
  "https://huggingface.co/bartowski/Qwen4-35B-A3B-GGUF/resolve/main/Qwen4-35B-A3B-IQ4_NL.gguf"
python3 tools/active_bytes.py --gguf iq4nl_head.bin
python3 tools/active_bytes.py --mlx <mlx-community Qwen4-35B-A3B-4bit snapshot dir>
```
