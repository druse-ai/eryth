# Muse Glimmer 1.5: drafting

Greedy and sampled generates draft by default when Meta's DFlash 2 drafter for Glimmer
(`meta-models/Muse-Glimmer-1.5-30B-INT4-assistant`) is beside the model or given with `--dflash DIR`
(`src/glimmer_draft.mm`, `src/glimmer_spec.mm`, `src/kernels_glimmer_draft.metal`). Each round drafts from the DFlash
2 drafter or from prompt lookup, and one multi-row pass of the target verifies the drafts. With `--fast-verify 0` the
greedy output is plain greedy's by construction; the default on M5 and later verifies with tensor ops instead and is
checked against the reference (Exactness in [muse-glimmer.md](muse-glimmer.md)). The server drafts the same way for
every request; each prefill enters its last 2,048 positions' features into the drafter's ring, and a generate ends
with one plain pass over its last token (for the next logits and that token's features). A stale ring (after a sampled
generate) costs acceptance, never output.

- **Drafter.** 5 layers (hidden 6,656, 32 q / 8 KV heads) with a dynamic 2-tap convolution around attention and
  around the MLP, attending without a causal mask over its block and a 2,048-position window of context. The
  context is the target's hidden state after layers 1, 13, 25, 37 and 49, concatenated, through `fc` and
  `hidden_norm`, entered into the drafter's KV ring. It uses the target's embedding and LM head; a candidate
  selector rescores each draft slot's top 16 logits by the token picked before it (a greedy walk).
- **A round.** The block is the last emitted token and one mask token per draft. One command buffer enters the
  previous round's kept features and drafts; the verify pass runs anchor and drafts through the target as one
  multi-row pass and keeps the drafts up to the first that differs from the target's argmax, plus that argmax.
- **Prompt lookup** (`--pld N`, default 3; `--pld 0` turns it off). When the last 3 tokens occurred earlier in
  the prompt or the output, the tokens after their latest occurrence are a second draft source. A second
  adaptive-width estimate (below) tracks lookup drafts; a round takes the source and count with more expected tokens
  per ms, and a lookup round skips the drafter (its verified rows' features enter the drafter's ring before the next
  drafter round). It gains where the output repeats text of the prompt or of itself.
- **Verify on M5 and later (the default).** Verify passes of 6 or more rows run their matrix products as `g_nx`: the
  pass's rows (zero-padded to 16) times 64 weight rows per threadgroup on the neural accelerators, weights dequantized
  exactly to bf16, fp32 accumulation, K split into slices (about 1,280 threadgroups a matrix) whose fp32 partials are
  summed in slice order. A token's values do not depend on how many rows the pass has, but they round differently from
  the 1-row decode pass (passes of 2 to 5 rows use `g_mvn`, below), so drafted output is not identical to plain greedy
  by construction, and `info.settings.exact` is false. Round widths come from measured GPU times, so which kernel
  verifies a position, and so a near-tied greedy token, can differ between two runs. The default's greedy tokens are
  checked against the reference (Exactness in [muse-glimmer.md](muse-glimmer.md)).
- **`--fast-verify 0`** (`eryth serve --fast-verify 0`; the only mode on GPUs without tensor ops): every verify row
  gets a 1-row decode pass's arithmetic, so drafted output is plain greedy's by construction. `g_mvn` runs `g_mv<1>`'s
  fma chain, group sums and simd_sum, each lane summing the same 16-value chunks of K in the same order as the
  matrix's 1-row shape (16 or 32 weights per lane); it multiplies x by the code where `g_mv<1>` multiplies x times
  16^-k by the masked code word, equal and exact in fp32 unless a nonzero activation is below 2^-98 in magnitude
  (`g_mv<1>`'s prescaled value then flushes to zero). Attention runs per row with its position's decode blocks.
  `--verify-check N` tests it: N decode passes against verify passes of 1 to N rows at the same positions, logits
  compared byte for byte, then a decode pass over the KV the verify pass wrote.
- **Sampled requests** (temperature above 0) draft too, as speculative sampling (`glimmer_spec_sample`): each draft
  slot draws its token from the drafter's q, a softmax of the selector scores times `qscale / temperature` (qscale: 4
  times the output multiplier, `GL_QMUL`) over the slot's 16 candidates (`d_walk_s`; a lookup draft's q is all on the
  looked-up token). Draft i is kept with probability min(1, p(x) / q(x)), p being the request's sampling distribution
  at verify row i - 1 (temperature, top_k, top_p, min_p); the first refused draft is replaced by a draw from max(0,
  p - q), renormalized, and a round whose drafts are all kept adds a draw from the last row's p. Every emitted token
  is distributed as a draw from the verify pass's p (with tensor-op verify, its rows round differently from a decode
  pass's); the distribution check below measures it against plain sampling. Widths come from the same estimate as
  greedy rounds but priced by a fixed cost model, not measured times, so a seed gives the same tokens on every run.
  `GL_DFSAMPLED=0` decodes sampled requests plainly.
- **Adaptive width.** Each round drafts the count (0 to 15) that maximizes expected tokens per ms: acceptance per
  draft position (the mean of its first 10 measurements, then a running rate 0.1) against the measured cost of
  rounds with that many drafts; every 8th round tries one more draft than the best, and with `g_nx` rounds 1 and 3
  try 15. `--df K` caps the drafts, `--df-fixed` drafts K every round.

A verify pass at depth 2K on the M5 Max (`--verify-bench`, median GPU ms) with `g_mvn` costs 26.7 ms for 1 row, 35.0
for 4, 43.0 for 5, 51.6 for 6, 70.5 for 8 and 219 for 16 (8.6-8.9 ms a row from 4 to 9 rows); with `g_nx`, 44.6 for 6,
45.8 for 8 and 50.5 for 16. A draft of 2 to 4 tokens takes 5.4 to 7.3 ms; a lookup round drafts nothing.

M5 Max (Mac17,14, 40-core GPU, 128 GB, macOS 27.2), eryth `84f7b21`, llama.cpp `79513e8fb` on the Q4_K GGUFs of
the same weights and drafter ([muse-glimmer.md](muse-glimmer.md)), greedy, the same prompt ids for both engines, 256
tokens, 3 repeats with the modes in rotated order. Each cell is the median decode tokens/s [min-max] of the runs
rowguard did not mark contended (3 of 108 were, left out); the speedup is against eryth plain. llama.cpp's column is
its fastest drafting mode at that length, of DFlash 2 alone and DFlash 2 with n-gram drafts, each with at most 7 or
15 drafts. Rows with model, drafter and prompt hashes, per-position acceptance, draft and verify times and decode
energy: [`bench/glimmer-dflash-m5max.jsonl`](bench/glimmer-dflash-m5max.jsonl); `tools/glimmer_dflash_bench.sh`
runs it and `tools/glimmer_dflash_table.py` makes these tables.

| prompt (tokens) | plain | DFlash 2 alone, bit-identical | drafted, bit-identical (`--fast-verify 0`) | drafted (default) | llama.cpp plain | llama.cpp drafted (fastest) | tokens per round |
|---|---|---|---|---|---|---|---|
| 2K (1,792) | 37.2 [37.2-37.2] | 97.6 [97.6-97.6] (2.62x) | 97.6 [97.6-97.7] (2.62x) | 246.2 [246.2-246.3] (6.62x) | 34.2 [34.2-34.2] | 219.6 [219.4-219.7] (DFlash 2 + n-gram, n 15) | 15.00 |
| 8K (7,936) | 36.9 [36.9-37.1] | 66.2 [66.1-66.3] (1.79x) | 103.7 [103.7-103.7] (2.81x) | 219.3 [219.3-219.3] (5.94x) | 33.5 [33.5-33.5] | 151.3 [151.2-151.3] (DFlash 2 + n-gram, n 7) | 11.09 |
| 16K (16,128) | 36.6 [36.6-36.6] | 67.8 [67.0-69.4] (1.85x) | 88.5 [88.4-88.9] (2.42x) | 125.5 [125.4-125.6] (3.43x) | 32.6 [32.6-32.6] | 77.2 [77.2-77.2] (DFlash 2 + n-gram, n 7) | 5.31 |
| 32K (32,512) | 36.0 [36.0-36.0] | 69.9 [68.6-69.9] (1.94x) | 81.5 [81.5-83.2] (2.27x) | 107.6 [107.6-107.6] (2.99x) | 31.3 [31.3-31.3] | 57.1 [57.1-57.1] (DFlash 2 + n-gram, n 7) | 5.00 |

Every bit-identical output (DFlash 2 alone and `--fast-verify 0`, 24 of 24) equals the plain output of its repeat.
The default's equals it in 5 of the 11 uncontended runs: every one at 2K and 8K, none at 16K and 32K, where a
near-tied token differs (Exactness in [muse-glimmer.md](muse-glimmer.md)). llama.cpp's drafted output equals its own plain output in 48 of 48, and eryth's
plain output at 2K to 16K (36 of 36); at 32K both of llama.cpp's outputs differ from eryth's. The 2K prompt's
continuation repeats the prompt's text (246 of its 248 8-grams appear in it), so every draft is accepted: bit-identical
verify settles on 4 to 5 rows, where `g_mvn`'s cost per row rises, and tensor-op verify drafts 15 a round.

Tokens per joule over the decode (decode tokens over decode energy, from SMC system power, `tools/power_log.py`; the
whole machine, not the GPU alone). The SMC reading is an average it updates about once a second, so a cell marked *
(a decode of about 3 s or less, under 4 updates) is rough. eryth waits for the GPU by polling on one CPU core
(`QW_SPIN`, default 1, [design.md](design.md)), and its energy includes that core; neither engine raises the wired
limit.

| prompt | plain | DFlash 2 alone, bit-identical | drafted, bit-identical (`--fast-verify 0`) | drafted (default) | llama.cpp plain | llama.cpp drafted (fastest) |
|---|---|---|---|---|---|---|
| 2K | 0.26 [0.26-0.27] | 0.61 [0.59-0.69] | 0.63 [0.60-0.67] | 1.82 [1.60-2.60]* | 0.25 [0.24-0.25] | 2.35 [2.04-2.50]* |
| 8K | 0.26 [0.25-0.26] | 0.41 [0.39-0.42] | 0.67 [0.62-0.73] | 1.67 [1.52-1.81]* | 0.24 [0.23-0.24] | 1.40 [1.22-1.45]* |
| 16K | 0.25 [0.24-0.26] | 0.41 [0.40-0.43] | 0.58 [0.52-0.58] | 0.78 [0.73-0.87]* | 0.23 [0.22-0.23] | 0.59 [0.59-0.62] |
| 32K | 0.25 [0.25-0.25] | 0.43 [0.40-0.43] | 0.52 [0.51-0.52] | 0.62 [0.62-0.72]* | 0.21 [0.21-0.22] | 0.40 [0.40-0.43] |

`--draft-test FILE` drafts from a token list instead (`FILE:wrong` makes one draft wrong every third round), which
tests the verify path alone.

### Sampled requests

`tools/glimmer_sample_check.py` measures speculative sampling through `eryth serve` at the model card's settings
(temperature 1, top_p 0.95, top_k 64), M5 Max, eryth `0300a92`, the default drafting. Rows:
[`bench/glimmer-sample-m5max.jsonl`](bench/glimmer-sample-m5max.jsonl).

Distribution: on the last 512 tokens of each prompt, 300 drafted generations of 16 tokens (seeds 0-299), 300 plain
ones with the same seeds and 300 plain ones with seeds 300-599. Drafted and plain draw from different random
streams, so the check compares distributions: the total variation distance (TVD) between the drafted and plain
tokens at each position, against the TVD between the two plain sets (the sampling noise at 300 draws). It passes
when the first is within 1.15x + 0.01 of the second, averaged over the 16 positions and pooled over them. All four
pass, and a seed drafted twice gives the same tokens.

| prompt | TVD drafted vs plain, mean / pooled | TVD plain vs plain, mean / pooled |
|---|---|---|
| 2K | 0.276 / 0.134 | 0.269 / 0.122 |
| 8K | 0.276 / 0.124 | 0.270 / 0.137 |
| 16K | 0.325 / 0.167 | 0.327 / 0.154 |
| 32K | 0.315 / 0.141 | 0.323 / 0.155 |

Speed: the full prompt, 256 tokens, 5 rounds of plain and drafted alternating with the order rotated (seed = round):
median decode tokens/s [min-max]. Each seed samples a different text, so drafted rounds spread widely. Tokens per
joule: medians over the rounds, measured as above (* rough).

| prompt (tokens) | plain | drafted | drafts accepted | tokens per joule, plain / drafted |
|---|---|---|---|---|
| 2K (1,792) | 32.2 [32.2-33.0] | 209.4 [169.1-220.9] (6.49x) | 88% | 0.19 / 1.09* |
| 8K (7,936) | 31.4 [31.1-32.4] | 101.0 [92.0-111.3] (3.21x) | 62% | 0.18 / 0.47* |
| 16K (16,128) | 32.0 [31.7-32.4] | 93.9 [57.8-107.1] (2.94x) | 58% | 0.18 / 0.46 |
| 32K (32,512) | 31.9 [31.7-32.1] | 86.1 [67.0-95.2] (2.70x) | 57% | 0.18 / 0.43 |

## Kept off, and why

Drafting, measured on the M5 Max at depth 2K or 8K (`--draft-test`, `GL_VPROF` / `GL_DPROF` profiles):

- **`g_mvn` variants** (`--verify-bench`, ms at 4 / 8 / 16 rows against `g_mvn`'s 34.6 / 70.4 / 218 in the same
  session): 4 weight rows per simdgroup 48 / 96 / 312 (register spills); one row per simdgroup 40.6 / 104 / 549; codes
  as half, or 1, 4 or 8 simdgroups per threadgroup: no change; x copied to fp32 first 40.4 / 82.6 / 513; x staged in
  threadgroup memory 39.0 / 73.2 / 156 (slower where `g_mvn` runs, at 5 rows and fewer).
- **`g_nx` shapes** (ms at 1 row, against 42.3; at 16 rows against 50.5): about 320, 2,560 or 5,120
  threadgroups a matrix 47.8, 42.5, 43.6; 8-token tiles 41.3 (8 rows at most); 128 weight rows x K steps of
  32 40.7, 52.1 at 16; K steps of 128 66.6. With the dequantization removed (a probe, wrong values) a pass takes
  37 ms, so the tensor op and its staging, not the weight reads, bound it (`g_mv`'s 1-row pass: 26.6 ms).
- **Prompt lookup N-grams of 2, 4 or 6 tokens** (1 run, tok/s at 8K and 32K against 103.7 and 81.5 for 3, verify
  bit-identical): 88.2 / 74.8, 106.6 / 80.5, 105.0 / 78.5; with tensor-op verify 196.9 / 101.7, 241.2 / 103.2,
  215.8 / 98.3 against 218.1 / 107.7.
- **The drafter's trained 16-row block** (mask rows past the drafts): 3.15 tokens per round against 2.74-2.93 at 8K,
  but 16-24 ms a draft against 6 ms for drafts + 1 rows: 35-46 against 64 tok/s (N=1). With `--fast-verify`: 59.3
  against 66.4 tok/s at 8K, 63.1 against 69.0 at 32K (N=1).
- **Selector scores from logits times the output multiplier** (0.196), or also soft-capped at 20: 2.66 and 2.58 tokens
  per round at 8K against 3.15 with raw logits, all with the 16-row block. Without the selector (each slot's argmax):
  3.11.
- **Other q scales for sampled drafting** (`GL_QMUL`, 256 tokens, 4 rounds, speedup over plain at 2K / 8K against
  6.0x / 3.0x for 4): 6: 5.5x / 2.7x; 8: 4.7x / 2.9x; 12: 5.8x / 3.1x, within the rounds' spread.
