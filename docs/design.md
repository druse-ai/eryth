# Design

## Design

- **One command buffer per pass.** Nothing syncs on the CPU inside a token.
  - Plain decode keeps two passes in flight. Each pass reads its input token from the previous pass's GPU argmax.
  - About 460 dispatches per token at depth < 2k, about 480 with sparse attention.
  - The CPU waits for a pass by polling the command buffer's status, yielding between polls (`QW_SPIN`, default 1),
    instead of sleeping in `waitUntilCompleted`, as mometal does. With the CPU asleep the same kernels run slower,
    presumably because the SoC lowers its fabric and memory clocks, and the decode kernels are mostly latency-bound
    small matvecs. On an M4 Max (Mac16,6, 40-core GPU) a 2K decode pass took 6.70 ms of GPU time with the CPU asleep
    and 6.01 ms polling: same kernels, same tokens. The cost is one CPU core while the GPU works. `QW_SPIN=0`
    sleeps; waits longer than 50 ms (prefill chunks) sleep after the first 50 ms; `QW_SPIN=2` spins without that cap.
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
- **Per machine.** The GPU name picks the defaults: NSG 2, or 4 on Max/Ultra. `--nsg` overrides it. A per-chip
  tune profile, when one matches the GPU, overrides the defaults; see "Per-chip tuning" below.
- **Decode kernel variants (`QW_DX`, a bit mask, all on by default).** Each variant keeps the per-token arithmetic of
  the original kernel, so its outputs are bit-identical; `QW_DX=0` gives the original kernels for A/B runs.
  - 1: `hc_pre` reads its sum-of-squares partials unrolled, all loads in flight at once.
  - 256: the shared expert's gate/up run as extra threadgroups of the router dispatch, overlapping the routing tail.
  - 512: `idx_topk` keeps the keys in registers, skips the bits all keys share and picks bins in parallel (the same
    selection).
  - 4096: the gated norm is folded into `delta_step`: the last threadgroup of each head runs it.
  - 0x20000: one-token routing by rank in one simdgroup: a bound from the 8th largest logit, compaction, then each
    candidate's rank, instead of 8 sequential `simd_max` rounds and an insertion sort. Same experts, same order.
  - 0x100000: `hc_pre` also writes the projection's SiLUs and injection gates once per token, for `hc_post`,
    `out_inject` and `moe_down`, which recomputed them.
  - 0x200000: `attn_decode` (bf16 KV) stages each block of 8 K and V rows in threadgroup memory, loaded once for the
    8 q-head simdgroups that share a KV head instead of once per simdgroup. Key order, dot-product order,
    `simd_sum` and the online-softmax update are unchanged.
  - 0x400000: `moe_gate_up` in a verify pass (more than one token) computes each expert only for the tokens routed
    to it (compacted rows), as `moe_down` already did, instead of for every token of the pass.
  - `QW_GUR` (default 2, was 4): rows per simdgroup in `moe_gate_up`, with the same per-row arithmetic.
    `QW_DX=0x1301 QW_GUR=4` gives the 0.2.0 kernels.
  - 0x800000, off by default: the matvecs `mv` and `mv_gu` as 8-token simdgroup-matrix tiles (`mv_tile`), so their
    cost in a verify pass of up to 8 tokens stays close to one token's. An output row of a simdgroup MMA does not depend on
    the other rows (`tools/row_invariance.mm` checks this on the GPU), so verify passes still equal sequential
    decode, but the summation order differs from the default kernels, so the outputs differ from them. It is slower
    for one token on every chip measured, which is why it is off; `tools/qmv8_bench.mm` is the standalone
    prototype.
  - Tried and dropped (slower or no gain): issuing all loads of a matvec before computing, hoisting loads above the
    reductions in `hc_pre`/`hc_post`/`out_inject`/`moe_down`, 4 keys per step in `attn_decode`, folding
    `attn_combine` into `attn_decode`, a concurrent encoder with a barrier after every dispatch, and `hc_pre` plus
    `hc_post` as one dispatch. Also one router row per simdgroup, routing as its own dispatch, `moe_down` by slots
    for one token, other row and simdgroup counts in `hc_pre`, `hc_post`, `out_inject` and the shared expert, weight
    buffers without hazard tracking, and a new encoder at every stage change.
  - `QW_MAXTG=1` (experiment, off): decode pipelines built on first use with `maxTotalThreadsPerThreadgroup` set to
    their dispatch size. Slightly faster on an M4 Max, exact, but only when built lazily (the same pipelines built at
    init gain nothing, for reasons not understood), and the first request would pay the builds.
- **Model check at load.** The shapes are compile-time constants, so `config.json` must match them before any
  weight is read: layers, hidden size, vocabulary, experts and experts per token, expert width, attention heads, head
  size, and end-of-sequence ids. A tensor of a layer past the last stops the load too. Every tensor's shape, type and
  bit width is checked as it is first used.
- **GPU errors.** Every command buffer's completion status is checked; a failed one stops the engine (exit 1)
  before any state built from it is published, so a server never serves from a half-written state.
- **Decode changes after the Correctness table below (2026-12-16 evening).** Attention splits the keys into
  blocks of 64 (was 128), and `hc_pre` splits each stream over 4 simdgroups (`QW_HSPLIT`). Both change fp32
  summation order only; decode is 79.8 tok/s at 2k (was 79.3). The mlx-vlm token comparison has not been rerun
  since (no mlx-vlm venv on the M4 Pro).
- **Speculative decode.** Each round verifies the next token plus up to K drafts in one pass of K+1 tokens (K at
  most 3: a pass may span at most 4 of the 5 delta-state slots). The conv rows are committed and the delta-state slot
  advanced only for kept tokens; the KV is overwritten by position. Because a verify pass reproduces sequential
  decode bit for bit, greedy output with drafts is the plain greedy output.
  - `--spec K`: prompt lookup (3-gram, then 2-gram), greedy only.
  - `--mtp K --mtp-weights FILE`: drafts from the model's multi-token-prediction (MTP) head, greedy or sampled. See
    "MTP speculative decoding" below.
  - `--dflash DIR`: drafts from a DFlash 2 block drafter, greedy only. See "DFlash speculative decoding" below.

## MTP speculative decoding

Qwen4-35B-A3B has a multi-token-prediction block: one more decoder block (QSA attention and MoE behind
hyper-connections, with its own KV cache) that predicts token p+2 from the target's final hyper-connection state at
p (before the output mixer) and the embedding of token p+1, followed by its own mixer and the shared LM head. The
engine runs it as mlx-vlm's `qwen4_exp_mtp` drafter does.

- **Weights.** The common MLX conversions drop the `mtp.*` tensors. `tools/mtp_extract.py --bits 4|8 --out FILE`
  reads them from the original checkpoint with HTTP range requests (only the bytes of the 31 MTP tensors, 1.7 GB in
  bf16) and writes one safetensors file in the main model's MLX layout (affine quantization, group 64, the bit width
  of the main weights; the router and norms stay bf16). It needs mlx and numpy. Load it with `--mtp-weights FILE`
  (CLI and `serve`).
- **Cache upkeep.** With the head loaded, every fed position also gets its MTP entry (its KV at that position), in
  prefill (batched like the chunk) and in decode. The entry of the last fed position waits for the next token, so
  one pending row is kept between calls and in snapshots.
- **Drafting.** `--mtp K` (serve: `"mtp": K`, 1-3). Greedy: draft 1 comes from the pending row, the others chain on
  the MTP block's own output state, all on the GPU with no CPU sync; the verify pass keeps the longest prefix the
  model agrees with. Sampled: each draft is drawn on the CPU from the MTP head's distribution with the request's
  sampling settings, and the verify pass applies speculative sampling (accept with probability min(1, p/q), else
  draw from the residual), so the output follows the model's own distribution.
- **Checks.** `tools/mtp_check.sh` compares greedy tokens with K = 1-3, with forced-wrong drafts
  (`QW_MTP_WRONG=1` every draft, `2` a fixed pattern) and with the head loaded but unused, against plain greedy
  decode. `tools/serve_test.py --mtp-weights FILE` does the same through serve mode (after a restore, a split
  prefill, a stop) and checks seeded MTP sampling against the exact distribution. `eryth selftest-spec` checks the
  speculative-sampling step alone on synthetic distributions.
- **Server.** `eryth server --mtp K --mtp-weights FILE` starts the engine with the head and sends `"mtp": K` with
  every request; replies then carry `draft_n` and `draft_n_accepted` in `timings`.

## DFlash speculative decoding

`--dflash DIR` loads a DFlash 2 block drafter: [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
(Apache-2.0; `THIRD_PARTY.md`). It is a separate 5-layer model (sliding-window attention over its own KV ring of
2,048 positions) that drafts a block of up to 7 tokens in one pass from the last emitted token and the features of 5
tapped target layers (19, 23, 27, 31, 35). It is greedy only; sampled requests draft with the MTP head.

- **Getting it.** Download the repository at a pinned revision; `DIR` is the directory holding its `config.json` and
  `model.safetensors`:

  ```
  hf download RadixArk/Qwen4-35B-A3B-Dflash2 --revision 162f0a55c9d0649a91eaf7d4514df15f6c5c95c8 --local-dir dflash2
  build/eryth --model <snapshot dir> --ids prompt_ids.txt --gen 256 --dflash dflash2
  ```

  The checkpoint is bf16. At load the engine quantizes its linears to the main model's bit width (affine, group
  64), so the drafter runs on the decode matvec kernels; `QW_DFBITS=4` uses 4 bits with 8-bit main weights.
- **A round.** Enter the rows the last verify pass kept into the drafter's KV ring, draft up to K tokens in one
  drafter pass, then verify the anchor and the drafts in one target pass, which also captures the tapped features
  of its rows for the drafter. The longest prefix the target agrees with, plus the target's next token, is kept.
  Everything runs in one command buffer per round (the drafts reach the verify pass's embedding on the GPU).
- **Lossless.** The verify pass runs the decode kernels, whose per-row arithmetic does not depend on the pass width,
  so the output is the plain greedy output token for token, whatever the drafts are.
- **Adaptive width** (default; `QW_DFADAPT=0` drafts K every round). A verify pass of 8 rows costs 3.75x a 1-row
  pass (M5 Max, 4-bit, 2K, `--verify-bench`). About 37% of the added time is the MoE, where 8 rows reach 28.7 distinct
  experts per layer instead of 8; the rest is the dense kernels, whose arithmetic is per row (`--profile`). So
  drafting 7 every round is slower than plain decode on most text. Each round picks the number of drafts, 0 to K (`--df K`, default 3), that maximizes the
  expected tokens per millisecond. The expectation uses running acceptance rates per draft position
  (`QW_DFALPHA`, default 0.03) and the measured wall time of rounds of each width. Drafting continues while its
  estimate is within `QW_DFHYST` (0.9) of plain decode's, since a switch to plain decode lasts until the next probe.
  Stretches without drafts run as pipelined plain decode, and a probe round with drafts is retried after a gap that
  doubles while drafting does not pay. Only the number of drafts changes; every kept token
  is still the verify pass's argmax.
- **Lazy drafter context.** Rounds without drafts leave their captured rows pending, and the next drafting round
  enters them all at once (8 rows per matmul instead of 1).
- **Draft vocabulary.** The drafter's LM head scores only token ids below 65,536 (`QW_DFVOCAB`); a draft outside that
  range is never proposed, which costs acceptance only, never exactness.
- **Taps.** `QW_DFTAP` picks where a tapped layer's feature is read. 0 (default, as mometal and
  filliptm/qwen4-35b-a3b-metal-inference read it): layer L's output as layer L+1's attention-side hyper-connection
  mix sees it. 1: the mean of the 4 streams entering layer L (the MLX port). 2: the mix at layer L. Mode 0 gave the
  best acceptance.
- **Candidate selector** (`QW_DFSEL=1`, off): the checkpoint's selector (top-16 candidates per slot rescored with its
  hidden projection, a greedy walk as in SGLang's `CandidateSelector`). It helped only at width 7.
- **Choosing between DFlash and MTP.** With both `--dflash DIR` and `--mtp-weights FILE` loaded and neither `--mtp K`
  nor `--df K` given, the engine uses a fixed rule: 8-bit main weights draft with DFlash (adaptive), 4-bit weights
  with MTP (the chain lengths are in "The drafter rule" below). With 1 MTP draft per pass this was within 3% of the
  better of the two in 14 of 18 measured cells on an M5 Max (2 bit widths x code, prose and chat prompts x 2K, 16K and
  64K). `--draft auto` instead probes both for 24 rounds (`QW_DFAUTOP`) and
  continues with the faster one; it picked the better mode in 14 of 18 cells, but its probe costs a few percent, so the
  rule is the default. The CLI row records `draft_choice`.
- **Other knobs** (environment): `QW_DFSPLIT=1` separate draft and verify command buffers (to time them apart);
  `QW_DF_WRONG=2` corrupts the drafts (an exactness test).
- **Checks.** Lossless tests compare `--dflash` output with plain greedy decode through `--ref-tokens FILE` (the
  row's `tokens_matched_vs_ref`): fixed widths, adaptive width, corrupted drafts, the default rule and `--draft auto`
  ([correctness](correctness.md#speculative-decoding)). `--verify-bench N` times target passes of 1 to 16 rows.
- **Prompts.** Draft acceptance depends on what is generated. The canonical prompts are chat prompts that open a
  thinking block, so `tools/df_prompts.py` also cuts two raw continuations from the same pinned sources (CPython code
  and a PG-19 novel, no chat template) at 2K, 16K and 64K; their hashes are in `tools/prompt_set/df_manifest.json`.

## Fast exact decoding (the default)

Since 0.2.2 eryth decodes in fast exact mode by default: it uses only levers whose tokens equal plain greedy decoding
by construction, and it drafts whenever it has drafter weights. `--exact-plain` (alias `--no-fast-exact`) turns
drafting off; `--fast-exact`, the 0.2.1 flag, is accepted and changes nothing.

- **Where the drafters come from.** Given on the command line (`--mtp-weights FILE`, `--dflash DIR`), or found in
  the model dir's subdirectories, then in `~/.cache/eryth` (`$ERYTH_CACHE`) and its subdirectories: an MTP head is a
  `.safetensors` file with `mtp.fc_embedding.weight` whose metadata gives the model's bits, a DFlash drafter a dir
  with `model.safetensors` and a `config.json` that has `dflash_config`. Only what the drafter rule uses is loaded
  (each costs GPU memory, so context): at 4 bits the MTP head (DFlash only without one), at 8 bits DFlash (the MTP
  head only without one). With `--exact-plain` nothing is looked up. `eryth drafters --model DIR --list` prints
  what the lookup finds for a model.
- **`eryth drafters --model DIR [--with-dflash]`** makes them on the user's Mac, no Python: the 31 `mtp.*` tensors
  of `Qwen/Qwen4-35B-A3B` (revision c93e56b8) by HTTP range requests (1.7 GB bf16), quantized to the model's bits
  with MLX's affine scheme (group 64) in the layout `tools/mtp_extract.py` writes, into
  `~/.cache/eryth/mtp/qwen4-35b-a3b-mtp-<bits>bit.safetensors`; the file gets that name only once the SHA-256 over
  its tensors equals that of `tools/mtp_extract.py`'s output. `--with-dflash` adds every file of
  `RadixArk/Qwen4-35B-A3B-Dflash2` at revision 162f0a55 in `~/.cache/eryth/dflash2/`, each checked by size and
  SHA-256. We do not redistribute either.
  - What it downloads is checked before it is used. Only https, only from huggingface.co (which alone gets a token)
    and the CDN hosts its resolve URLs redirect to (`*.hf.co`, `*.huggingface.co`); a redirect anywhere else is
    refused. Replies are capped before their bodies are read: a range request at its length (256 MB at most), the
    index at 64 MB, a DFlash file at its pinned size; a server that ignores `Range` or answers other bytes is refused.
  - Each shard's safetensors header (at most 100 MB) is checked before anything is allocated from it: shard names in
    the index are plain file names, dtypes are known, shapes are integers whose product (without overflow) matches
    `data_offsets`, which lie inside the file. What the quantizer does with the tensors is checked too (rows of a
    multiple of 64 values, the pairs it joins of the same width, 8 GB in all at most). Files on disk (the lookup,
    `--sha`) get the same header checks. `eryth selftest-drafters` runs these checks on crafted input (no model, no
    GPU, no network); `server/tests/test_drafters.py` also tests the downloads against a local server.
- **Without drafter weights** eryth prints one line to stderr (`--quiet` silences it) and decodes plain:
  `eryth: no drafter weights found; eryth drafters --model DIR makes decoding ~20% faster with identical output`.
- **The drafter rule** (no `--mtp K`, `--df K` or `--draft auto` given):
  - both drafters: DFlash at 8 bits; at 4 bits a chain of 2 MTP drafts on GPUs with tensor ops (M5 and later), one
    MTP draft elsewhere (on an M4 Pro a chain of 2 lost to a chain of 1, because verify rows cost more there);
  - the MTP head only: the same MTP chain lengths, at both bit widths;
  - DFlash only: DFlash, adaptive width up to 3; but a DFlash drafter that was found (not named) with a 4-bit model
    on a GPU without tensor ops gives plain decoding, which was faster there (M4 Max, canon 2K: 165 vs 150 tok/s).
- **Serve mode and the server.** `eryth serve` loads the MTP head it finds and drafts with it in every `generate`
  that has neither `mtp` nor `spec` (2 per pass at 4 bits on M5, else 1; `info` reports it as `mtp_default`).
  `"mtp": 0` asks for plain decoding. `eryth server` runs the engine that way; `eryth server --exact-plain` passes
  `--exact-plain` to it. Greedy output is the plain greedy output; sampled output follows the model's distribution,
  but a seed can give different tokens than plain sampling with that seed.
- Prompt lookup (`--spec K`) is not combined with the default drafting: with `--spec`, nothing is looked up. Neither
  do diagnostic runs (`--dump-logits`, `--dump-layers`, `--profile`, `--verify-bench`, `--tf`, `--probe`,
  `--draft-test`, `--bw`): they measure or dump the plain pass. A `--dump-logits` run decodes plainly even with
  drafter weights given, and refuses `--mtp K`, `--df K` and `--draft auto`, whose loop writes no dump rows.

Two of its levers are on by default in every mode since 0.2.2, because they change no arithmetic and plain 1-token
decode stayed the same within noise:
- **Row split** (`QW_RSPLIT`, `--fast-rsplit 0|1`). A verify pass of nt rows runs hc_pre, hc_post and out_inject as
  nt threadgroup rows of the 1-row kernel (grid y), instead of one nt-row kernel.
  - Exact: the decode kernels are row-invariant, so each token row runs the same instructions in the same order
    whatever nt is. This is the property that makes verify equal sequential decode.
  - Why it helps: these kernels do per-row work in few threadgroups, and the split spreads that work over the GPU.
    Verify passes get 5-10% cheaper.
- **Parallel unique-expert list** (`QW_PUNIQ`, `--fast-puniq 0|1`). For nt > 1, all threads build the sorted list
  of experts the pass's rows picked (flags per expert id, then a prefix sum), instead of one thread's insertion sort.
  It is the same sorted set; only the order of work changes.

`QW_RSPLIT=0` / `QW_PUNIQ=0` restore the previous kernels.

Bug fixed in 0.2.2 (all paths). With the MTP head loaded, the prefill's MTP layer (`block_p` with layer index -1)
read `df_slot_of[-1]`, outside the array, and could overwrite the DFlash drafter's captured context. Tokens were
never affected, because drafts only decide what the verify pass checks. DFlash acceptance with `--mtp-weights` loaded
was lower than it should have been, at 8 bits on code most of all.

Fixed in 0.2.2: DFlash's adaptive width no longer counts the first drafting round in its cost model. That round
carries the drafter's first-use cost (up to twice a steady round). As the only sample of the widest width, it could
make every width look worse than plain decode for the rest of a run. 8-bit DFlash on code then ran at 1.1-2.3 tokens
per round instead of 2.65, varying from run to run.

Measurement tools:
- `--tf IDS --tf-out FILE` teacher-forces IDS after the prompt and writes every row's logits (FVK1 format).
  `tools/fvk_kl.py` turns that into full-vocabulary KL and top-1 agreement against a reference.
- `tools/tok_agree.py` gives the first divergence and the positional agreement of an output against a reference.
- `--verify-bench REPS` times verify passes of 1-8 and 16 rows (`rows_eq_greedy` checks them against sequential decode).
- `--profile` times each kernel of the 1-row pass and of verify passes up to `QW_PROFK` rows (default 4).
- `tools/metal_check.mm` compiles the kernels with given macros without loading a model.

Opt-in knobs that are not exact are off and in no preset:
- `--fast-accept M`: keep a draft within M logits of the row's top;
- `--fast-head 1`: an approximate lm_head pre-pass;
- `--fast-ecap`;
- `--fast-verify`: batched verify through the prefill kernels;
- `--fast-mvh`.

`--fast-pld N` (prompt lookup in DFlash rounds) is exact but only wins on prose.

The tiled verify path (8x8 simdgroup-matrix tiles at every row count, `QW_DX` bits 0x1000000 / 0x2000000) and the
certified head (`--fast-head 2`) compile only with `-DERYTH_TILE=1`. Both are exact against their own plain greedy
decode, but they lose end to end:
- A tile costs about what the scalar kernel costs at 3-4 token rows, on M5 Max and M4 Pro alike. Today's drafters
  accept 2-2.7 tokens per round, so the tile does not pay.
- The certified head's worst-case bound made every vocabulary row a candidate.

## Presets

`--preset NAME` (CLI, `eryth serve`, `eryth server`; default `balanced`) fills in what the command line leaves open. The
rules are one pure function, `preset_resolve` in `src/presets.h`; `eryth selftest-presets` checks them for other Macs.

- **`exact`**: no drafter is loaded, 16-bit KV (`--exact-plain` alone means this preset).
- **`balanced`**: 16-bit KV and the drafter that measured best among those found:

  | weights | found | M5 (tensor ops) | M4 and older |
  |---|---|---|---|
  | 4-bit | MTP head | MTP, chain of 2 | MTP, 1 draft (a chain of 2 was slower on M4 Pro) |
  | 4-bit | only DFlash | DFlash | plain decode (on M4 Max DFlash ran at 150 vs 165 tok/s plain) |
  | 8-bit | DFlash | DFlash, up to 3 drafts, adaptive | the same rule, not measured |
  | 8-bit | only the MTP head | MTP, 1 draft | the same rule, not measured |

- **`fastest`**: `balanced`, and the place a new exact lever goes first. Fast exact decoding's levers are engine defaults
  since 0.2.2 and its drafter rule is the one above, so the two run the same today.
- **`max-context`**: 8-bit KV. A drafter takes memory from the context, so it is loaded only if 1M tokens still fit.
- **Context** is the native 1,048,576 tokens, capped by the GPU working set (`iogpu.wired_limit_mb`) minus the weights
  minus 4 GB. An MTP head costs context twice: 0.5-0.9 GB of weights, and KV for an 11th attention block.
- **Sampled requests** in serve mode draft with the MTP head, 1 token (at 8 bits it is loaded next to DFlash).

Decode tok/s, greedy, 256 tokens, the presets against plain decode without presets (`--preset none`), 2026-12-17. Every
preset that claims exact output gave the plain tokens in every cell; `max-context` gave those of plain `--kv 8`.

| Mac, weights | prompt | plain | `exact` | `balanced` | `fastest` | context |
|---|---|---|---|---|---|---|
| M5 Max, 4-bit | 2K | 186.8 | 184.9 | 225.9 | 225.4 | 1,048,576 |
| | code 2K | 188.3 | 184.6 | 222.5 | 222.2 | |
| | 16K | 178.6 | 177.5 | 192.0 | 191.8 | |
| M5 Max, 8-bit | 2K | 122.7 | 121.5 | 157.0 | 157.6 | 1,048,576 |
| | code 2K | 122.8 | 121.2 | 191.8 | 191.5 | |
| | 16K | 119.2 | 117.6 | 135.5 | 135.6 | |
| M4 Pro, 4-bit | 2K | 97.8 | 98.0 | 115.5 | 115.4 | 285,696 (`exact`), 240,640 (with the MTP head) |
| | code 2K | 97.4 | 97.5 | 115.6 | 115.8 | |
| | 16K | 94.6 | 94.6 | 109.1 | 109.0 | |

`max-context`, 2K: M5 Max 4-bit 205.4 (plain `--kv 8`: 185.8), 8-bit 138.5 (122.4), both at 1M with the drafter; M4 Pro
96.9 (96.1) at 490,496 tokens, without one. Machines: Mac Studio Mac17,14 (M5 Max, 18-core CPU, 40-core GPU, 128 GB,
614 GB/s, macOS 27.2, wired limit 122,880 MB) and MacBook Pro Mac16,7 (M4 Pro, 14-core CPU, 20-core GPU, 48 GB,
273 GB/s, macOS 26.7.3, wired limit 40,960 MB). Prompts: `eryth-prompts-v1` 2K and 16K, and a 2K code prompt. One run
per cell; plain runs at a 20,480-token context, the presets at their own.

**Finding the draft weights.** As fast exact decoding finds them (below): the model directory's subdirectories, then
`~/.cache/eryth` (`$ERYTH_CACHE`), where `eryth drafters` puts them. A file that is cut short or has the wrong bit width
is ignored. Unlike the engine without presets, a preset loads a drafter only if its rule uses it, and counts its
memory in the context.

**Flags win.** `--ctx`, `--kv` and the `--fast-*` knobs replace just that setting. A drafter flag (`--spec`, `--mtp`,
`--mtp-weights`, `--dflash`, `--df`, `--draft`) replaces the choice of drafter: `--mtp 1` alone finds the head by itself,
`--mtp 0` turns drafts off, `--mtp-weights off` and `--dflash off` rule one out. Diagnostic runs (`--profile`,
`--dump-logits`, `--verify-bench`, `--tf`, ...) decode plainly. `--preset none`, or `QW_PRESET=none`, is the engine without
presets (fast exact decoding as below, 16-bit KV, CLI context 32768); `tools/bench.sh` sets it, so benchmark rows
run the engine as they did before presets.

**Seeing it.** `eryth presets [--model DIR] [--json]` loads no weights. A run logs the resolved settings at startup and
puts `preset` and `settings` in its result row; `info` and the server report them too ([protocol](protocol.md#presets)).

## Batched prefill

Prompts of 16 tokens or more (`QW_PMIN`) go through a batched path; shorter ones, and the decode passes, use the
8-token path. `QW_PREFILL=old|batched` forces one. `prefill` in serve mode takes `"path": "chunk8"|"batched"`.

- **Chunks.** The prompt runs in chunks of up to 2048 tokens (`QW_CMAX`; 4096 with tensor ops), one command buffer
  per chunk. Within a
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

## Tensor-op prefill (M5 and later)

On GPUs with neural accelerators (architecture generation 17 and up, macOS 26.2 and later; the same test as MLX's
`is_nax_available`) the prefill matmuls run as Metal 4 tensor ops (`mpp::tensor_ops::matmul2d`). This is on by
default there. It covers every `qmm` variant: the routed experts grouped by expert (gate/up with SwiGLU, down), the
shared expert, the attention, gated-delta and hyper-connection projections, the router and the PLE projections. The
LM head already runs for the last token only. Decode does not change: it is bandwidth-bound and stays on the matvec
kernels.

- **Kernel.** `qmmn` in `src/kernels.metal` uses the same tiles, loads and epilogue math as `qmm`:
  - weights are dequantized to half in threadgroup memory (`s * q + b`, as decode does), and bf16 activations are
    converted to half, with the hyper-connection norm or PLE gate fused into the load;
  - each K step is one `matmul2d` over the four simdgroups on threadgroup tensors (64 x 64 tiles, K step 32), with
    ping-pong tiles and one barrier per step;
  - accumulation is fp32 (`relaxed_precision` off). The accumulators reach the epilogue through threadgroup memory,
    at the coordinates the tensor op reports (`get_multidimensional_index`), so no fragment layout is assumed.
  - The structure follows `m4_matmul.metal` in filliptm/qwen4-35b-a3b-metal-inference `metal4_engine` (MIT).
- **Build.** The tensor-op kernels compile into a second library at Metal 4.0 (`NAX=1 NAXONLY=1`); every other kernel
  stays in the Metal 3.2 library, so `--no-nax` (CLI and `serve`) or `QW_NAX=0` changes nothing but the matmuls.
  `QW_NAX=1` forces the path on other GPUs, for testing only. `info` and the CLI row report `nax`, the CLI row also
  `gpu_arch`. `build.sh` compiles the Metal 4.0 library offline too when the SDK has Metal 4.
- **Chunks.** With tensor ops the default prefill chunk is 4096 tokens (`QW_CMAX`) instead of 2048.
- **M4 and earlier** are not affected: the gate keeps them on the simdgroup-matrix kernels, and that code path is
  unchanged (same kernels, macros and language version).
- Speed on the M5 Max will be published with the rerun on the canonical prompt set (`docs/benchmarks.md`).
  Exactness: [correctness](correctness.md#tensor-op-prefill).

## Per-chip tuning (`eryth tune`)

`eryth tune --model <snapshot dir> [--lock FILE] [--mlx-python PY]` runs `tools/autotune.py` with the binary, from a
source checkout (the tool drives the reference and exactness tools in `tools/`). It finds the fastest exact launch
geometry for the GPU it runs on and writes it as a profile that the engine loads at start:

- It sweeps the launch-geometry knobs of the hot kernels one at a time away from the default. Each run gives
  per-kernel decode times (`--profile`) at depth 4K and the timed prefill of a 4K prompt from the canonical set.
  Default runs are interleaved every few candidates, and their spread sets the noise floor.
- It checks every candidate that is faster for exactness. Greedy tokens and top-5 logits must be identical to the
  default (E1). A knob that changes a summation order must instead match the default's teacher-forced agreement and
  KL against mlx-vlm (E2, needs `--mlx-python`, a Python with mlx-vlm); without that reference an E2 knob is
  rejected.
- It combines the knobs that are both fast and exact, then checks the combination on the 4K and 2K prompts.
- It confirms the result with an interleaved end-to-end A/B. The tuned knobs are kept only if decode or prefill
  gains by more than 2 standard errors and neither regresses; otherwise the profile records that the defaults are
  the fastest measured (`env` empty).
- Knobs swept: `--nsg` (1, 2, 4, 8), `QW_MDSG`, `QW_GUSG`, `QW_HSPLIT`, `QW_KS`, each `QW_DX` bit, `QW_CMAX`,
  `QW_QBK` (`QW_NBK` with tensor ops), `QW_BM32`, `QW_NOSPLITK`, `QW_BMG64`. `QW_FASTMATH`, `QW_PRECISE` and
  `QW_NAXRELAX` change the arithmetic, so they are not tuned.

**Profile format** (`eryth-tune/1`, JSON, `tune/<gpu>-<cores>c-<arch>.json`):

```
{"schema": "eryth-tune/1", "id": "apple-m4-pro-20c-applegpu-g16s",
 "chip": {"name": "Apple M4 Pro", "arch": "applegpu_g16s", "gpu_cores": 20, "macos": "...", "kernels_fnv": "..."},
 "env": {"QW_CMAX": "4096"}, "nsg": 2,
 "verdict": "...", "exactness": "E1", "created": "...", "tool": "tools/autotune.py", ...}
```

`chip` is the key (`eryth chip` prints this GPU's); `env` holds the knobs (`QW_*` names from the list above, string or
number values) and the optional `nsg`; the rest (settings, noise floor, every measurement, the A/B, machine state)
is evidence and is not read by the engine. No profiles ship with the engine yet: they will be added once measured on
the canonical prompt set.

**Loading.** Profiles are looked up in this order: `--tune FILE` (CLI and `serve`); else `$QW_TUNE`; else every
`*.json` in `<binary dir>/tune` and `<binary dir>/../tune` (for `build/eryth`, the checkout's `tune/`). The first
profile whose GPU name, architecture and core count match is applied; if none matches, the built-in defaults are
used. Any `QW_*` variable already set, or `--nsg` on the command line, wins over the profile. `--tune off` or
`QW_TUNE=off` disables profiles. The engine logs `[eryth] tune: applied <id> (...)` with each knob, and warns (but
still applies the profile) when the macOS version or the kernel source differ from the ones it was measured on.
Every CLI result row carries `tune` (the profile id, `off` or `none`) and `knobs` (the geometry actually used).

## 8-bit KV cache (`--kv 8`)

Optional; the default stays bf16 (`--kv 16`), whose numerics are unchanged. `eryth --kv 8`, `eryth serve --kv 8`,
`eryth server --kv 8`. `info` reports `kv_bits`, `bk_bits` and `kv_bytes_per_token`; CLI
rows carry `kv_bits`/`bk_bits`.

- **Format: q8_0, as llama.cpp's `-ctk q8_0 -ctv q8_0`.** Blocks of 32 values, int8 `round(x / d)` with one fp16
  scale `d = max|x| / 127`. One cache row (one position of one KV head, 256 dims) is 256 int8 + 8 halves = 272 bytes
  instead of 512. K is quantized after its norm and RoPE, V as projected.
- **Covered:** decode attention (dense and QSA sparse), batched prefill attention (same kernels), snapshots and
  copy-on-write (row sizes come from the layout), `--ctx auto` (bytes/token from the layout).
- **Indexer.** The QSA block keys (the 4-token means that every decode step scores, so their reads grow with
  depth) are q8_0 too (`bk_bits` 8; `QW_BK8=0` keeps them bf16). The raw per-token indexer keys stay bf16: they are
  only read to build a block mean once per 4 tokens. At 64k this cut `idx_score` from 230 to 182 us per token.
  A q8_0 block-key row is 136 bytes, so every other row is only 8-byte aligned: `idx_score` reads it with 8-byte
  (`uint2`) loads. Releases before 0.2.0 used 16-byte loads there, which are misaligned on those rows;
  `eryth selftest-bk8` checks the kernel against a CPU reference on even and odd blocks.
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

