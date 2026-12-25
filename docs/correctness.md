# Correctness

What eryth's outputs are guaranteed to equal, what they are not, and how to check both.

## Numeric contract

- **Reference numerics are mlx-vlm's.** Activations are rounded to bf16 at the same points. Router top-k ties go to
  the higher expert id (mlx `argpartition` is a stable ascending sort). Logits are bf16, and argmax takes the first
  maximum.
- **Pass-width invariance.** Kernels compile with `MTLMathModeSafe` (no reassociation), so a token's arithmetic is
  the same whatever the number of tokens in the pass. A verify pass therefore reproduces sequential decode bit for
  bit.
- **Not bit-identical to mlx-vlm.** On this model one bf16 ulp upstream can swap experts: in layer 2 of a 498-token
  prompt, 37% of tokens have an exact bf16 tie between the 8th and 9th expert. mlx-vlm's own prefill and
  token-by-token paths differ by 39% relative L2 at layer 39. On the canonical 2K prompt (M4 Pro, 4-bit),
  teacher-forcing eryth's 128 greedy tokens through mlx-vlm 0.8.5 agrees on 123 of 128, with a max logprob gap of
  0.75; one of the 5 disagreements is an exact tie.

## What "exact" means

eryth's output is exact when its tokens equal its own plain greedy decoding (`--exact-plain`) on the same machine,
weights and prompt.

- **Speculative decoding.** Greedy output with drafts (prompt lookup, the MTP head or the DFlash drafter, right or
  wrong) is the plain greedy output, because verify equals sequential decode. Sampled MTP uses speculative sampling
  (accept a draft with probability min(1, p/q), otherwise draw from max(0, p - q) renormalized), so its output is
  distributed as the model's own; a seed can give different tokens than plain sampling with that seed.
- **The exception: a relaxed acceptance margin.** With `--fast-accept M` above 0, or `--preset fast-lossy` where it
  sets one (4 bits with the MTP head and, on M5 and later, tensor ops: [presets](presets.md#rules)), a greedy verify
  pass also keeps a draft whose logit is within M of the top token's. Greedy output then leaves plain greedy decoding
  after a few tokens (`settings.lossy` true). It is still the same on every run, and does not depend on older requests or on where a
  cached prompt prefix ends (`tools/lossy_repeat.py`), unless `QW_DFADAPT=1` lets GPU timing pick DFlash's width.
  Sampled output is not affected.
- **Chunk invariance.** The batched prefill gives the same result however the prompt is split: A+B in one prefill and
  A then B give logprob diff 0.0. Skinny matmuls split K by shape only, never by chunk length.
- **Prefill paths.** The batched path is not bit-identical to the 8-token path, and no faster path can be: any change
  of summation order moves the logits by O(1) nats at depth (max |dlogprob| over the vocabulary 4.8-5.9). Fast math
  (`QW_FASTMATH=1`) drifts the same way.

## Prefill exactness

Batched vs 8-token prefill: layer 0 matches to 6e-4 (attention half) and 3e-3 (MoE half) relative L2, about one bf16
ulp; layer 39 is 38% away, through the expert near-ties above. Chunking within the batched path is exact.

## Tensor-op prefill

On M5 and later, the tensor-op matmuls accumulate in fp32 (`relaxed_precision` off) from the same half-precision
tiles as the simdgroup-matrix kernel; only the summation order inside a tile differs. So the tensor-op path is
exact in the batched path's sense: chunking does not change its result. It is not bit-identical to `--no-nax`: on
the canonical 2K prompt (M5 Max) the two outputs part ways at the 10th generated token. Teacher-forced through
mlx-vlm, both agree on 61 of 64 tokens (max logprob gap 0.5 with tensor ops, 0.375 without).

## Prefill without tensor ops

The kernels of [prefill without tensor ops](prefill-no-tensor-ops.md) are bit-identical to the ones they replace,
except `attn_mma_p` (`QW_ATTMMA`, on by default). With `QW_ATTMMA=0`, greedy tokens and top-5 logit dumps of 128
steps are byte-identical to the build without them at 2K, 16K and 64K (M4 Max, canonical prompts, `--kv 16
--exact-plain`).

`attn_mma_p` is exact only in the chunk-invariant sense: it reorders the attention sums (every q.k and p.v product
is the fp32 product; P is split into three bf16 terms that add up to it exactly), so a prompt gives the same result
however it is chunked (`tools/cache_exact_test.py`: max |dlogprob| 0.0), but its logits are not bit-identical to
`attn_decode`'s. On random data the two differ in 0.01-0.07% of the bf16 outputs, by one ulp, and are equally far
from a float64 reference (`tools/attn_check.mm`). It passes the E2 gate `eryth tune` uses for summation-order
knobs (teacher-forced on mlx-vlm 0.8.5's greedy tokens, 32 steps: agreement may drop by at most 1 and the mean KL
grow by at most 0.004):

| prompt | attention | agree / 32 | mean KL | max KL |
|---|---|---|---|---|
| 2K | `attn_decode` (`QW_ATTMMA=0`) | 31 | 0.0083 | 0.062 |
| 2K | `attn_mma_p` | 31 | 0.0068 | 0.070 |
| 16K | `attn_decode` (`QW_ATTMMA=0`) | 28 | 0.0128 | 0.166 |
| 16K | `attn_mma_p` | 30 | 0.0093 | 0.104 |

## Prompt caching

A cached state is exact only if it was computed with the same arithmetic as a fresh prefill. Every piece prefilled on
the batched path (splits 2044+1, 2037+8, 1+2044, 15+1, and a restore followed by 8 tokens) gives next-token logits
byte-identical to one batched prefill of the same 2,045 tokens. A short suffix on the 8-token path (max dlogprob 4.08) or a live state with
generated tokens (1.61) is not interchangeable. So `eryth server` sends every prefill as `"path": "batched"` and
reuses only prompt states, never a live state whose tail was generated. `--cache-generated` reuses generated history
and is not exact. The engine's `truncate` picks a snapshot by token equality alone and has the same caveat.

## Speculative decoding

The checks below require tokens identical to plain greedy decoding for MTP with K = 1-3, with forced-wrong drafts
and with the head loaded but unused; for DFlash at fixed and adaptive width and with corrupted drafts
(`QW_DF_WRONG=2`); and for the default drafting rule and `--draft auto`.

## 8-bit KV cache

`--kv 8` is lossy. On an M4 Pro (4-bit weights, development prompts of 2K to 256K, 64 teacher-forced steps), the mean
KL(kv16 || kv8) was 0.019-0.043 and argmax agreed on 58-64 of 64 steps. The noise floor, bf16 attention with 32-key
instead of 64-key blocks (summation order only), gave 0.019 at 2K and 0.011 at 16K. Free-running greedy text
diverges early when the first token is a near-tie, but stays on topic.

## Running the checks

| check | command |
|---|---|
| MTP drafts equal plain greedy | `tools/mtp_check.sh MODEL MTP_WEIGHTS GEN IDS...` |
| DFlash equals plain greedy | `build/eryth ... --dflash DIR --ref-tokens FILE` (row field `tokens_matched_vs_ref`) |
| default drafting, `--exact-plain`, the drafter lookup | `tools/default_check.sh MODEL IDS MTP_FILE [DFLASH_DIR]` |
| serve mode: restore, split prefill, copy-on-write, sampling, stops, streaming, MTP, field types | `tools/serve_test.py --model M --ids F --mtp-weights FILE` |
| prompt cache | `tools/cache_exact_test.py --model M --ids F` |
| temperature 0 gives the same tokens on every run, after any older request and any prefill split, with a margin too | `tools/lossy_repeat.py --model M --ids F [--preset P]` |
| CLI limits, logit dumps, `--tf`, presets, `selftest-bk8`, `-spec`, `-dist`, `-snap`, `-nan`, `-presets` | `tools/cli_check.sh MODEL IDS` |
| server on the real engine | `tools/stream_check.py`, `server/smoke.py`, `server/chat_check.py --stream` |
| server on a mock engine, no GPU | `server/setup.sh` |
| nothing of a chat left in memory after a purge (random weights) | `tools/purge_check.sh` |
| images: pixels, tower, positions, caching, drafters | [vision](vision.md#checks) |
| tokens vs mlx-vlm, teacher-forced | `tools/check.sh LABEL MODEL IDS GEN` |
| full-vocabulary KL vs a reference | `build/eryth --tf IDS --tf-out FILE`, then `tools/fvk_kl.py` |

## Router gates wider than the weights

Many mlx-lm 4-bit conversions keep `mlp.gate` and `mlp.shared_expert_gate` at 8 bits. The loader reads
each layer's gate width; when it differs from the model's (`GATE_BITS`), the router and its prefill matmul run as
their own instantiations (`router_<dense>g_<NT>`, `qmm_fg`) with the same arithmetic per weight. Every other tensor
must still be at the model's width. `tools/regate8.py` writes a uniform snapshot's gates as 8-bit codes of the same
values and `tools/gate8_check.sh` checks that tokens and logits stay identical (plain and drafted, 200 and 3,000
token prompts; with `--quantize-router` for quantized routers).
