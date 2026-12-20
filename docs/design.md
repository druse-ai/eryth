# Design

eryth runs Qwen4-35B-A3B with Metal kernels written for its layers (hyper-connections, gated delta net, QSA sparse
attention, PLE n-gram embedding, MoE): host code in `src/*.mm`, kernels in `src/kernels.metal`. What "exact"
means and how it is checked: [correctness](correctness.md).

## Decode pass

- **One command buffer per pass.** Nothing syncs on the CPU inside a token. Plain decode keeps two passes in flight;
  each pass reads its input token from the previous pass's GPU argmax. A pass has about 460 dispatches below 2K keys
  and about 480 with sparse attention.
- **Waiting.** The CPU polls the command buffer's status, yielding between polls (`QW_SPIN`, default 1), instead of
  sleeping in `waitUntilCompleted`. With the CPU asleep the same kernels run slower (likely lower fabric and memory
  clocks): on an M4 Max a 2K decode pass took 6.70 ms of GPU time asleep, 6.01 ms polling. It costs one CPU core. `QW_SPIN=0` sleeps; waits over 50 ms (prefill chunks) sleep after the
  first 50 ms; `QW_SPIN=2` spins without that cap.
- **GPU errors.** A failed command buffer stops the engine (exit 1) before any state built from it is published.
- **Model check at load.** Shapes and EOS ids come from `config.json`; a value the kernels don't support stops the
  load before weights are read, as does a tensor of a layer past the last.
- **Per machine.** The GPU name picks the defaults: NSG 2, or 4 on Max and Ultra chips (`--nsg` overrides). A
  matching tune profile overrides them (below).

## Kernels

- **Quantized matvec.** An MLX-style affine dot: x is prescaled by 16^-i (4-bit) or 256^-i (8-bit), so the masked,
  unshifted weight word multiplies directly, and the group scale and bias are applied once per 16 values. The decode
  kernels were ALU-bound; this took M4 Pro decode from 54 to 77 tok/s.
- **Hyper-connections.** `hc_pre` does the stream norms and the 260-row down/inject projection, with each stream
  split over 4 simdgroups (`QW_HSPLIT`); `hc_post` the up projection, sigmoid mix and mean. The RMS of H comes from
  sum-of-squares partials that every H writer publishes (embed, PLE, out-proj, MoE down), so `hc_pre` does not reread
  H.
- **MoE.** The router's last threadgroup computes the routing once (device-scope fence and atomic counter, Metal 3.2):
  softmax, top-8 and the sorted list of unique experts. In a pass of several tokens, gate+up+SwiGLU reads each unique
  expert once and computes it only for the tokens routed to it. Down splits the experts across simdgroups and sums
  per token in the reference order.
- **Delta layers.** `delta_in` fuses the qkv/z/b/a projections with the causal conv. `delta_step` keeps the fp32
  recurrent state in `NSLOT` = 9 slots (`NTMAX` + 1): a pass of up to 8 tokens writes one slot per token after the
  current one, so a verify pass can keep any prefix of its rows. The gated norm runs in `delta_step`'s last
  threadgroup per head, and out-proj is fused with the hyper-connection injection.
- **QSA attention.** Dense below 2,048 keys. Above that, sparse: the indexer scores 4-token block means, a radix
  top-512 picks blocks, plus the tail. Keys are split into blocks of 64 (`QW_KS`).
- **Decode variants (`QW_DX`, a bit mask, default 0x721301).** Each variant keeps the per-token arithmetic of the
  original kernel, so outputs are bit-identical; `QW_DX=0` gives the original kernels. The bits, and the variants
  tried and dropped, are listed at `DX` in `src/kernels.metal`.

## Numerics

Numerics follow mlx-vlm: activations are rounded to bf16 at the same points; router top-k ties go to the higher
expert id, because mlx `argpartition` is a stable ascending sort; logits are bf16 and argmax takes the first maximum.
Kernels compile with `MTLMathModeSafe` (no reassociation) and fast math functions, so a token's arithmetic is the
same whatever the number of tokens in the pass, and a verify pass reproduces sequential decode bit for bit (checked
with `--draft-test FILE:wrong`).

## Speculative decoding

Each round verifies the next token plus K drafts in one pass of K+1 tokens. Conv rows and the delta slot advance
only for kept tokens; KV is overwritten by position. Since verify reproduces sequential decode, drafted greedy
output is the plain greedy output, whatever the drafts are.

- `--spec K`: prompt lookup (3-gram, then 2-gram), greedy only, K at most 3.
- `--mtp K`: drafts from the model's multi-token-prediction head, greedy or sampled, K at most 3.
- `--dflash DIR`: drafts from a DFlash 2 block drafter, greedy only, up to 7 drafts (`--df K`, default 3).

**Verify cost.** An exact verify pass of 8 rows costs 3.75x a 1-row pass (M5 Max, 4-bit, 2K). About 37% of the
added time is the MoE, where 8 rows reach 28.7 distinct experts per layer instead of 8; the rest is the dense
kernels, whose arithmetic is per row. `--verify-bench N` prints both for widths 1-8 and 16.

### MTP head

One more decoder block (QSA attention and MoE, its own KV cache) predicts token p+2 from the target's final
hyper-connection state at p and the embedding of token p+1, then its own mixer and the shared LM head, as mlx-vlm's
`qwen4_exp_mtp` drafter does.

- **Weights.** MLX conversions drop the 31 `mtp.*` tensors (1.7 GB in bf16). `eryth drafters` (below) or
  `tools/mtp_extract.py` (needs mlx) reads them from the original checkpoint with HTTP range requests.
- **Cache upkeep.** Every fed position also gets its MTP entry, in prefill and decode. The last position's entry
  waits for the next token, so one pending row is kept between calls and in snapshots.
- **Drafting.** Greedy drafts chain on the MTP block's own output state, all on the GPU. Sampled drafts are drawn on
  the CPU from the head's distribution, and the verify pass applies speculative sampling (accept with probability
  min(1, p/q), else draw from the residual), so the output follows the model's own distribution.

### DFlash drafter

`--dflash DIR` loads [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
(Apache-2.0): a separate 5-layer model with sliding-window attention over its own KV ring of 2,048 positions. It
drafts a block of up to 7 tokens in one pass from the last emitted token and the features of 5 tapped target layers
(19, 23, 27, 31, 35). At load its bf16 linears are quantized to the main model's bit width (`QW_DFBITS=4` uses 4 bits
with 8-bit main weights), so it runs on the decode matvec kernels.

- **A round** enters the kept rows into the drafter's KV ring, drafts, and verifies in one target pass that also
  captures the tapped features, all in one command buffer.
- **Adaptive width** (default; `QW_DFADAPT=0` drafts K every round). Each round picks the number of drafts, 0 to K,
  that maximizes expected tokens per millisecond, from running acceptance rates per draft position (`QW_DFALPHA`,
  0.03) and the measured time of each width's rounds after the first, which pays a first-use cost. Drafting
  continues while its estimate is within `QW_DFHYST` (0.9) of plain decode's; otherwise plain decode runs pipelined,
  with probe rounds after a gap that doubles.
- **Lazy context.** Rounds without drafts leave their captured rows pending; the next drafting round enters them all
  at once (8 rows per matmul instead of 1).
- **Vocabulary and taps.** The drafter scores only token ids below 65,536 (`QW_DFVOCAB`), which costs acceptance,
  never exactness. The checkpoint's candidate selector (`QW_DFSEL=1`, off) helped only at width 7.

### Default drafting (fast exact mode)

By default eryth drafts whenever it has drafter weights; `--exact-plain` turns drafting off. `--preset` (default
`balanced`) applies the rule below and also sets the KV width and context ([presets](presets.md)).

- **Lookup.** `--mtp-weights FILE` and `--dflash DIR`, else the model dir, then `~/.cache/eryth` (`$ERYTH_CACHE`).
  Only what the rule uses is loaded. `eryth drafters --model DIR --list` prints what the lookup finds.
- **`eryth drafters --model DIR [--with-dflash]`** builds them with no Python: the MTP tensors of
  `Qwen/Qwen4-35B-A3B` (revision c93e56b8) quantized like `tools/mtp_extract.py`, and the DFlash 2 files at revision
  162f0a55, each checked by SHA-256 before it gets its final name. It fetches over https from huggingface.co and its
  CDN only, caps every reply, and checks each header first (`eryth selftest-drafters` tests this).
- **The rule** (no `--mtp K`, `--df K` or `--draft auto`) is the `balanced` table in [presets](presets.md#rules):
  DFlash at 8 bits; at 4 bits MTP, a chain of 2 on GPUs with tensor ops (M5 and later), else 1 (verify rows cost
  more there); a found DFlash drafter alone with a 4-bit model on a GPU without tensor ops decodes plainly.
  `--draft auto` instead probes both for 24 rounds and keeps the faster; the probe costs a few percent. CLI rows
  record `draft_choice`.
- **Serve mode** drafts in every `generate` that names no drafter: greedy ones with the preset's drafter
  (`info.mtp_default` or `dflash_default`), sampled ones with the MTP head. `"draft": "none"` or `"mtp": 0` decodes
  plainly.
- **Diagnostic runs** (`--dump-logits`, `--profile`, `--verify-bench`, `--tf` and the like) look up no drafters.
  `--dump-logits` decodes plainly even with drafter weights given; it refuses `--mtp K`, `--df K`, `--draft auto`,
  `--profile`, `--verify-bench` and `--tf`.

Two levers change no arithmetic and are on in every mode: **row split** (`QW_RSPLIT`) runs `hc_pre`, `hc_post` and
`out_inject` of an nt-row pass as nt threadgroup rows of the 1-row kernel, which makes verify passes 5-10% cheaper;
**parallel unique-expert list** (`QW_PUNIQ`) builds the pass's sorted expert set with all threads.

## Kept off, and why

- `QW_FASTMATH=1`: about 5% faster, but verify no longer equals sequential decode.
- `mv_tile` (`QW_DX` 0x800000): 8-row simdgroup-matrix matvecs, row-invariant (`tools/row_invariance.mm`) but a
  different summation order; slower for one token on every chip measured.
- Tiled verify and the certified head (`-DERYTH_TILE=1` builds only): a tile costs about what the scalar kernel costs
  at 3-4 rows, and drafters accept 2-2.7 tokens per round; the certified head's bound made every vocabulary row a
  candidate.
- `QW_MAXTG=1`: slightly faster on an M4 Max only with pipelines built on first use, which the first request pays.
- Decode kernel variants that were slower or gained nothing: listed at `DX` in `src/kernels.metal`.
- Not exact, opt-in and in no preset: `--fast-accept M`, `--fast-head 1`, `--fast-ecap`, `--fast-verify`,
  `--fast-mvh`. `--fast-pld N` (prompt lookup in DFlash rounds) is exact but wins only on prose.

## Batched prefill

Prompts of 16 tokens or more (`QW_PMIN`) go through the batched path; shorter ones and decode use the 8-token path.
The prompt runs in chunks of up to 2,048 tokens (`QW_CMAX`; 4,096 with tensor ops), one command buffer per chunk,
with every matmul over all the chunk's tokens:

- `qmm`: a simdgroup-matrix kernel on MLX 4/8-bit weights. 64x64 output tiles (32x64 for experts), K steps of 32,
  weights dequantized to half in threadgroup memory, fp32 accumulation, the HC norm or PLE gate fused into the load.
- Skinny outputs (HC down/inject, router, shared gate) split K, by N and K only, never by chunk length.
- Wider gates: many mlx-lm 4-bit conversions keep `mlp.gate` and `mlp.shared_expert_gate` at 8 bits. The loader reads
  each layer's gate width; when it differs from the model's (`GATE_BITS`), the router and its prefill matmul run as
  their own instantiations (`router_<dense>g_<NT>`, `qmm_fg`) with the same arithmetic per weight. Every other tensor
  must still be at the model's width. `tools/regate8.py` writes a uniform snapshot's gates as 8-bit codes of the same
  values and `tools/gate8_check.sh` checks that tokens and logits stay identical (plain and drafted, 200 and 3,000
  token prompts; with `--quantize-router` for quantized routers).
- MoE: `route_p` routes every token, `moe_group_p` builds a tile table grouped by expert, one gate/up+SwiGLU and one
  down matmul cover all experts, and `moe_comb_p` sums in the reference order. The expert matmuls launch with a
  worst-case grid; idle tiles return at once.
- The gated-delta recurrence, attention (QSA top-512 per 128-token sub-chunk), norms and conv states reuse the decode
  kernels ([or faster ones](prefill-no-tensor-ops.md) without tensor ops). The matmuls differ from decode in more
  than summation order: `qmm` rounds weights to half and converts bf16 activations to half, clamped to +-65504;
  decode keeps both in fp32.
- On an M4 Pro, one 2K chunk spends 22% in expert gate/up, 17% in the shared 8192x2048 matmuls, 11% in expert down,
  21% in other dense matmuls, 7% in attention and 6% in the delta recurrence. 64-row expert tiles (`QW_BMG64`, 15%
  slower at 2K), 32-row dense tiles and K steps of 64 did not help.
- A cold first prefill is 10-20% slower, so the CLI prefills 1,024 tokens untimed first (`--warmup N`).

## Tensor-op prefill (M5 and later)

On GPUs with neural accelerators (architecture generation 17 and up, macOS 26.2 and later, the same test as MLX's
`is_nax_available`) the prefill matmuls run as Metal 4 tensor ops (`mpp::tensor_ops::matmul2d`), on by default. This
covers every `qmm` variant; decode stays on the matvec kernels.

- `qmmn` uses the same tiles, loads and epilogue as `qmm`, one `matmul2d` per K step over four simdgroups, fp32
  accumulation (`relaxed_precision` off), and reads accumulators at the coordinates the tensor op reports. The
  structure follows `m4_matmul.metal` in filliptm/qwen4-35b-a3b-metal-inference (MIT).
- The tensor-op kernels compile into a second library at Metal 4.0; every other kernel stays in the Metal 3.2
  library, so `--no-nax` (or `QW_NAX=0`) changes only the matmuls. `info` and the CLI row report `nax`.
- M4 and earlier keep the simdgroup-matrix kernels.

## Per-chip tuning (`eryth tune`)

`eryth tune --model <snapshot dir>` runs `tools/autotune.py` from a source checkout. It sweeps the launch-geometry
knobs of the hot kernels one at a time (the list is in the tool), timing per-kernel decode at depth 4K and a 4K
prefill, with default runs interleaved to set the noise floor. A faster candidate must give greedy tokens and top-5
logits identical to the default (E1); a knob that changes a summation order must instead match the default's
teacher-forced agreement and KL against mlx-vlm (E2). The fast exact knobs are combined, checked again, and kept only
if an interleaved end-to-end A/B gains by more than 2 standard errors with no regression.

A profile (`tune/<gpu>-<cores>c-<arch>.json`) keys on `chip` (`eryth chip` prints it) and holds the knobs in `env`
and `nsg`. Lookup: `--tune FILE`, `$QW_TUNE`, then `<binary dir>/tune` and `<binary dir>/../tune`; a `QW_*` variable
or `--nsg` already set wins; `--tune off` disables profiles. No profiles ship yet.

## 8-bit KV cache (`--kv 8`)

The default is bf16 (`--kv 16`).

- **Format:** q8_0 as in llama.cpp: blocks of 32 int8 values with one fp16 scale; a cache row (one position of one
  KV head, 256 dims) is 272 bytes instead of 512. K is quantized after its norm and RoPE.
- **Covered:** decode and batched prefill attention (dense and sparse), snapshots and copy-on-write, `--ctx auto`.
- **Indexer.** The QSA block keys, read at every decode step, are q8_0 too (`QW_BK8=0` keeps them bf16); at 64K this
  cut `idx_score` from 230 to 182 us per token. A block-key row is 136 bytes, so every other row is only 8-byte
  aligned, and `idx_score` reads it with 8-byte loads; `eryth selftest-bk8` checks the kernel on even and odd blocks.
- **Bytes per token** (10 attention layers): 23,680 (kv16), 13,780 (kv8). `--ctx auto` on an M4 Pro with a 40 GB
  wired limit: 285,696 tokens, or 490,496 with kv8.
- On the M4 Pro, kv8 decoded as fast as kv16 or faster from 2K to 64K and prefilled 2-3% slower up to 64K. Its
  effect on the output distribution: [correctness](correctness.md#8-bit-kv-cache).
