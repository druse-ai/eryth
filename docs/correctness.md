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

## Checks of the 0.2.0 engine (canonical prompt)

Run on 2026-12-17 on the 0.2.0 source, 4-bit mlx-community weights (snapshot 8f55c01), the 2K prompt of the canonical
set `eryth-prompts-v1` (1,792 tokens, `ids_2048.txt`). M4 Pro: MacBook Pro Mac16,7 (10P + 4E CPU, 20-core GPU),
48 GB, macOS 26.7.3. M5 Max: Mac Studio Mac17,14 (6 Super + 12 Performance CPU cores, 40-core GPU), 128 GB, macOS
27.2. These are pass/fail and agreement checks; no speed from these runs is published.

| check | tool | machine | result |
|---|---|---|---|
| greedy tokens teacher-forced through mlx-vlm 0.8.5 | `tools/check.sh` | M4 Pro | 123/128 agree, max logprob gap 0.75 (one of the 5 disagreements an exact tie) |
| MTP drafts K = 1, 2, 3, forced-wrong drafts (every draft, a fixed pattern), head loaded but unused | `tools/mtp_check.sh`, 64 tokens | M4 Pro | all 7 runs: tokens identical to plain greedy |
| serve mode: restore, split prefill, copy-on-write, seeded sampling, stops, truncate, `spec`, streaming (greedy, `spec`, sampled, stops, cancel), MTP (greedy K = 1-3, after restore and split prefill, stops, seeded sampling, streamed) | `tools/serve_test.py --mtp-weights` | M4 Pro | 35/35 pass; split prefill max \|dlogprob\| 0; MTP sampling TV against the exact distribution 0.013 (plain sampling 0.020) |
| prompt cache: batched splits 1791+1, 1784+8, 1+1791, 15+1, restore + 8 vs one batched prefill | `tools/cache_exact_test.py` | M4 Pro | next-token logits byte-identical in all 5 |
| request validation, snapshot budget and eviction | `tools/cache_exact_test.py` | M4 Pro | pass |
| CLI: `selftest-bk8` (q8_0 block keys, even and odd rows), `selftest-spec`, speculation limits, logit dumps, input and tuning-knob validation | `tools/cli_check.sh` | M4 Pro | 18/18 pass |
| `eryth server` on the real engine: streamed text, reasoning and tool calls equal the non-streamed ones; a disconnect stops generation | `tools/stream_check.py` | M4 Pro | 6/6 pass (generation stopped 13 tokens after the disconnect) |
| `eryth server` on the real engine: tool-call round trip and cached follow-up turns; fixed greedy chats, streamed and not | `server/smoke.py`, `server/chat_check.py --stream` | M4 Pro | pass |
| tensor-op prefill vs simdgroup-matrix prefill (`--no-nax`), each teacher-forced through mlx-vlm, 64 tokens | `tools/ref.py logits` | M5 Max | both 61/64 agree; max logprob gap 0.5 (tensor ops) and 0.375 (`--no-nax`) |

The two M5 Max runs part ways at the 10th generated token: the tensor ops change the matmul summation order, which on
this model moves the logits by O(1) nats at depth (see "Prefill exactness" below), and mlx-vlm agrees with each of
them equally often.

## Checks of the 0.2.1 engine

Run on 2026-12-17 on the 0.2.1 source. M4 Pro: MacBook Pro Mac16,7 (10P + 4E CPU, 20-core GPU), 48 GB, 273 GB/s
rated, macOS 26.7.3, `iogpu.wired_limit_mb` 40960; 4-bit mlx-community weights (snapshot 8f55c01). M5 Max: Mac Studio
Mac17,14 (6 Super + 12 Performance CPU cores, 40-core GPU), 128 GB, 614 GB/s rated, macOS 27.2, `iogpu.wired_limit_mb`
122880; 8-bit mlx-community weights (snapshot b53e4e4), the DFlash 2 drafter at revision 162f0a55 and the 8-bit MTP
head. Prompts: the 2K prompt of the canonical set (`ids_2048.txt`, 1,792 tokens) and the 2K code continuation of
`tools/df_prompts.py` (`code_2048.txt`, 1,792 tokens; both tools rebuilt the files with the hashes in
`tools/prompt_set/`). Pass/fail and agreement checks; no speed from these runs is published.

| check | tool | machine | result |
|---|---|---|---|
| greedy tokens and top-5 logit dumps, 128 steps, against the 0.2.0 engine (every decode change since is meant to be bit-identical) | CLI `--out`, `--dump-logits` | M4 Pro | both files byte-identical |
| greedy tokens teacher-forced through mlx-vlm 0.8.5 | `tools/check.sh` | M4 Pro | 123/128 agree, max logprob gap 0.75 (as 0.2.0) |
| DFlash, adaptive width (default), 256 tokens, against plain greedy | `--dflash DIR --ref-tokens` | M5 Max | 256/256 on code and on the chat prompt |
| DFlash with corrupted drafts (`QW_DF_WRONG=2`) | same | M5 Max | 256/256 on both |
| default draft rule with both drafters loaded (8-bit: DFlash), and `--draft auto` | same, plus `--mtp-weights` | M5 Max | 256/256 on both prompts, both modes; the row records `draft_choice` `rule-dflash` and `auto` |
| MTP drafts K = 1, 2, 3, forced-wrong drafts, head loaded but unused | `tools/mtp_check.sh`, 64 tokens | M4 Pro | all 7 runs: tokens identical to plain greedy |
| serve mode, including streaming and MTP (as for 0.2.0) | `tools/serve_test.py --mtp-weights` | M4 Pro | 35/35 pass; split prefill max \|dlogprob\| 0; MTP sampling TV 0.013 (plain sampling 0.020) |
| prompt cache: 5 batched splits and a restore vs one batched prefill | `tools/cache_exact_test.py` | M4 Pro | next-token logits byte-identical in all 5; snapshot budget and eviction pass |
| CLI regression checks | `tools/cli_check.sh` | M4 Pro | 18/18 pass |
| server tests on the mock engine, against this binary (new: `--mtp` and `--mtp-weights` reach the engine, draft counts in `timings`) | `server/setup.sh` | M4 Pro | 64 tests OK (1 skipped: needs an external harness) |
| `eryth server` on the real engine: streaming, disconnect | `tools/stream_check.py` | M4 Pro | 6/6 pass |
| `eryth server` on the real engine: tool-call round trip; fixed greedy chats streamed and not, then the same chats with `--mtp 2 --mtp-weights` | `server/smoke.py`, `server/chat_check.py --stream --against` | M4 Pro | pass; with MTP all 6 replies equal the plain server's (148 tokens drafted, 127 kept) |
| the wheel: `uv build --wheel`, installed into a fresh venv | `eryth --version`, `python -m eryth --version` | M4 Pro | `eryth 0.2.1` from both |

When they were made, the decode changes of 0.2.1 were also checked on an M4 Max: greedy tokens and top-5 logit
dumps, 128 steps, byte-identical before and after each change at 2K, 16K and 64K, and with `--mtp 1`. DFlash was
checked on the M5 Max at 2K, 16K and 64K, 4-bit and 8-bit, on the code, prose and chat prompts: 256/256 against plain
in all 18 cells, with corrupted drafts too, and with the row-invariant tile matvec (`QW_DX` bit 0x800000) at fixed
widths 3 and 7.

## Checks of the 0.2.2 default (fast exact decoding)

Run on 2026-12-17 on the 0.2.2 source, on the machines and weights of the 0.2.1 checks above (M4 Pro: 4-bit; M5 Max:
4-bit and 8-bit; the M4 Pro has no 8-bit weights), canonical 2K prompt, 128 greedy tokens. The drafters were found
by the lookup in a temporary `ERYTH_CACHE` holding links to the MTP head (`tools/mtp_extract.py`) and the DFlash 2
drafter. Every engine run held the GPU locks.

| check | tool | machine | result |
|---|---|---|---|
| `--exact-plain` with drafters in the cache does not draft, and equals the build before this change (c38be43) decoding plainly (tokens and top-5 logit dumps) | `tools/default_check.sh` | M4 Pro 4-bit, M5 Max 4-bit and 8-bit | pass on all three; dumps byte-identical |
| the default without drafter weights: tokens equal plain; the `eryth drafters` hint is printed once, and not with `--quiet` | same | same | pass on all three |
| a `--dump-logits` run with drafters in the cache looks none up: tokens and top-5 dumps equal `--exact-plain` | same | same | pass on all three |
| the default with the MTP head found, with MTP and DFlash found, and with `--mtp-weights` alone: tokens equal plain greedy | same | same | pass on all three; the rows' `draft_choice`: M4 Pro `rule-mtp1`; M5 Max 4-bit `rule-mtp2`; M5 Max 8-bit `rule-dflash` with DFlash found, else `rule-mtp1` |
| the default with only DFlash found: tokens equal plain greedy | same | M4 Pro 4-bit, M5 Max 4-bit | pass on both; M5 Max `rule-dflash`; M4 Pro `rule-plain` (the drafter is loaded, the rule decodes plainly) |
| all of `tools/default_check.sh` above (10 checks) on the released source, a third GPU: M4 Max, MacBook Pro Mac16,6 (12P + 4E CPU, 40-core GPU), 48 GB, 546 GB/s rated, macOS 26.6.2, `iogpu.wired_limit_mb` 40960; 4-bit weights | same, on 0e552c9 | M4 Max 4-bit | 10/10 pass; `--exact-plain` top-5 dumps byte-identical to the build before the change; MTP found: `rule-mtp1`; only DFlash found: `rule-plain`; thermal pressure nominal |
| serve mode with the default drafts (`generate` without `mtp`): greedy tokens equal plain, plus every earlier serve check | `tools/serve_test.py --mtp-weights` | M4 Pro 4-bit | 36/36 pass (`info.mtp_default` 1); split prefill max \|dlogprob\| 0; MTP sampling TV 0.013 (plain sampling 0.020) |
| server tests on the mock engine (`--exact-plain` reaches the engine; `--mtp` needs it) | `server/setup.sh`; `cargo test` | M5 Max; cargo on the build Mac | 64 tests OK (1 skipped: needs an external harness); cargo 5/5 |
| `eryth drafters`: the C++ quantizer against `tools/mtp_extract.py` | `eryth drafters --only ...`, `--sha` | M4 Pro 4-bit, M5 Max 8-bit | hyper-connection and shared-expert tensors byte-identical (4-bit: 33 tensors; 8-bit: 12); the tensor SHA-256 of `mtp_extract.py`'s 4-bit head equals the pinned one. The full download (`eryth drafters --model DIR --with-dflash`) is checked by those SHA-256s before the files get their final names. |
| `eryth drafters` end to end (0e552c9, a fresh `ERYTH_CACHE`): `--with-dflash` at 4 bits, then 8 bits; digests; then one default run per bit width against `--exact-plain` (canonical 2K prompt, 128 tokens) | `eryth drafters`, `--sha`, `--list`, CLI | M5 Max | 4-bit: 60 s (31 MTP tensors, 1.72 GB of range requests, plus DFlash 790 MB); 8-bit: 33 s. Tensor SHA-256 of both heads equals the pinned values and `tools/mtp_extract.py`'s files (4-bit 483.8 MB, 8-bit 912.8 MB); DFlash files equal by SHA-256. The lookup finds them; the default drafts with them (4-bit `rule-mtp2`, 8-bit `rule-dflash`) and its tokens equal `--exact-plain` at both widths |

## Tensor-op prefill

The tensor-op matmuls (M5 and later, `docs/design.md`) accumulate in fp32 with `relaxed_precision` off, from the
same half-precision weight and activation tiles as the simdgroup-matrix kernel; only the summation order inside a
tile differs. So the tensor-op path is exact in the same sense as the batched prefill: chunking does not change its
result, but it is not bit-identical to the 8-token path or to `--no-nax`. Against mlx-vlm it agrees as often as the
simdgroup-matrix path does (table above).

## Speculative decoding

A verify pass runs the same per-token arithmetic as a decode pass (`MTLMathModeSafe`, no reassociation, the same
kernels for every number of tokens per pass), so greedy output with drafts is the plain greedy output bit for bit,
whatever the drafts are: right, wrong, or from prompt lookup, the MTP head or the DFlash drafter (tables above and
below). Sampled MTP uses
speculative sampling (accept a draft with probability min(1, p/q), otherwise draw from max(0, p - q) renormalized),
whose output is distributed as the model's own; `eryth selftest-spec` checks that step on synthetic distributions
and `tools/serve_test.py` on the model.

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
`--cache-generated` restores the faster reuse of generated history and is not exact. This policy is in `eryth server`
from 0.2.0; the Python server of 0.1.x predates it and did not guarantee exact caching. The engine's `truncate`
picks a snapshot by token equality alone, so it carries the same caveat.

