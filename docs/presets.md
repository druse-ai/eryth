# Presets

`--preset NAME` (CLI, `eryth serve`, `eryth server`; default `balanced`, or `$QW_PRESET`) fills in what the command
line leaves open: the KV cache width, the context, the drafter and its weights. The rules are one pure function,
`preset_resolve` in `src/presets.mm`; `eryth selftest-presets` checks them for other Macs. `eryth presets [--model DIR]
[--json]` prints what each preset resolves to on this Mac, and why, without loading weights. One preset can be lossy,
`fast-lossy`: only when named, and only with 4-bit weights and the MTP head. At 8 bits, with DFlash or without a
drafter it decodes as `balanced`. Every other preset gives the plain greedy tokens (`max-context` those of 8-bit KV).

| `--preset` | drafts | KV cache | greedy output |
|---|---|---|---|
| `balanced` (default) | the fastest drafter found | 16-bit | plain greedy decoding |
| `fastest` | `balanced`, plus any new exact lever first (the same today) | 16-bit | plain greedy decoding |
| `fast-lossy` (**lossy** at 4 bits with MTP) | `balanced`'s; at 4 bits with MTP also near-miss drafts (`--fast-accept 2`) | 16-bit | at 4 bits with MTP **differs** after a few tokens; else plain greedy decoding |
| `exact` | none (`--exact-plain` alone means this preset) | 16-bit | plain greedy decoding |
| `max-context` | only if 1M tokens still fit | 8-bit | plain greedy decoding with `--kv 8` |

## Rules

- **`balanced`** loads the drafter that measured best among those found:

  | weights | found | M5 (tensor ops) | M4 and older |
  |---|---|---|---|
  | 4-bit | MTP head | MTP, chain of 2 | MTP, 1 draft (a chain of 2 was slower on M4 Pro) |
  | 4-bit | only DFlash | DFlash | plain decode (on M4 Max DFlash ran at 150 vs 165 tok/s plain) |
  | 8-bit | DFlash | DFlash, up to 3 drafts, adaptive | the same rule, not measured |
  | 8-bit | only the MTP head | MTP, 1 draft | the same rule, not measured |

- **`fastest`** is `balanced`, and the place a new exact lever goes first. The exact levers are engine defaults and
  the drafter rule is the one above, so the two run the same today.
- **`fast-lossy`** is `balanced` plus relaxed acceptance (`--fast-accept 2`): a greedy verify pass keeps a draft
  token whose logit is within 2 of the row's top logit, where `balanced` keeps only the top token. Drafts are kept
  more often, and the output leaves plain greedy decoding after a few tokens ([measured](#fast-lossy-measured)).
  - **Where.** The margin is set only where it was timed: 4-bit weights, 16-bit KV, the MTP head at `balanced`'s
    chain length and, on M5 and later, tensor ops. Elsewhere (8 bits, DFlash, prompt lookup, another `--mtp K`, no
    drafter, or an M5 with tensor ops off: `--no-nax`, `QW_NAX=0` or macOS before 26.2) `fast-lossy` decodes as
    `balanced` does, and so does a request to `eryth serve` that names another drafter. Sampled requests are not
    affected.
  - **`--fast-accept M`** (CLI, `eryth serve`, `eryth server`, or `QW_FASTACC`) sets the margin for every drafter, a
    finite number >= 0 (0: `balanced`). Above 0, greedy output is lossy wherever something drafts.
  - **Same request, same output.** A margin keeps a near-miss only if it was drafted, so nothing may pick the drafts
    by timing or cache history. With a margin DFlash drafts its full width every round (its adaptive width follows
    GPU timing; at 8 bits, 16K, 2 of 3 streams were the same with it, `repeats_same_stream` in the data file), and
    `--draft auto` is refused. Snapshots (the server's prompt cache) keep the DFlash drafter's context, and where
    DFlash drafts can have a margin, replies DFlash did not draft (sampled, prompt lookup, MTP, undrafted) enter it
    too. The MTP head's entry for the last token of a cached prefix is written by the batched prefill kernels, as in
    one prefill of the whole prompt. The MTP head has no context for a reply DFlash drafted, so where the live state
    holds one, MTP drafts are kept without the margin.
    `tools/lossy_repeat.py` checks this through the CLI and `eryth serve`. A reply reused by `--cache-generated` can
    still give other tokens than a fresh prefill of it, as without a margin ([server](server.md)).
  - **Reported.** Rows, `info` and `/props` have `settings.lossy` (true where something drafts with a margin) and
    `settings.fast_accept`; `eryth presets`, the startup log and the server's ready line say LOSSY.
- **`max-context`** uses 8-bit KV. A drafter takes memory from the context, so it is loaded only if 1M tokens still
  fit.
- **Context** is the native 1,048,576 tokens, capped by the GPU working set (`iogpu.wired_limit_mb`) minus the
  weights minus 4 GB. An MTP head costs context twice: 0.5-0.9 GB of weights, and KV for an 11th attention block.
- **Sampled requests** in serve mode draft with the MTP head, 1 token (at 8 bits it is loaded next to DFlash).
- **Finding the draft weights.** As fast exact decoding finds them ([design](design.md#default-drafting-fast-exact-mode)):
  the model directory's subdirectories, then `~/.cache/eryth` (`$ERYTH_CACHE`), where `eryth drafters` puts them. A
  file that is cut short or has the wrong bit width is ignored. A preset loads a drafter only if its rule uses it,
  and counts its memory in the context.
- **Flags win.** `--ctx`, `--kv` and the `--fast-*` knobs replace just that setting. A drafter flag (`--spec`,
  `--mtp`, `--mtp-weights`, `--dflash`, `--df`, `--draft`) replaces the choice of drafter: `--mtp 1` alone finds the
  head by itself, `--mtp 0` turns drafts off, `--mtp-weights off` and `--dflash off` rule one out. Diagnostic runs
  (`--profile`, `--dump-logits`, `--verify-bench`, `--tf`, ...) decode plainly.
- **`--preset none`** (or `QW_PRESET=none`) is the engine without presets: fast exact decoding as in
  [design](design.md#default-drafting-fast-exact-mode), 16-bit KV, CLI context 32768. `tools/bench.sh` sets it, so
  benchmark rows run the engine without presets.
- **Seeing it.** A run logs the resolved settings at startup and puts `preset` and `settings` in its result row;
  `info` and the server's `GET /props` report them too ([protocol](protocol.md#presets)).

## Measured

Decode tok/s, greedy, 256 tokens, the presets against plain decode without presets (`--preset none`). Every preset
that claims exact output gave the plain tokens in every cell; `max-context` gave those of plain `--kv 8`.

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

`max-context`, 2K: M5 Max 4-bit 205.4 (plain `--kv 8`: 185.8), 8-bit 138.5 (122.4), both at 1M with the drafter;
M4 Pro 96.9 (96.1) at 490,496 tokens, without one.

- **N=1:** one run per cell, not interleaved; plain runs at a 20,480-token context, the presets at their own.
- **Machines:** Mac Studio Mac17,14 (M5 Max, 18-core CPU, 40-core GPU, 128 GB, 614 GB/s, macOS 27.2, wired limit
  122,880 MB) and MacBook Pro Mac16,7 (M4 Pro, 14-core CPU, 20-core GPU, 48 GB, 273 GB/s, macOS 26.7.3, wired limit
  40,960 MB).
- **Prompts:** `eryth-prompts-v1` 2K and 16K, and a 2K code prompt.

## fast-lossy, measured

Decode tok/s, greedy, 256 tokens, `fast-lossy` against the default (`balanced`): median (min-max) of 3 repeats,
interleaved in rotated order. Identical: tokens equal to `--exact-plain` before the first difference. Agree: positions
of the 256 where plain greedy decoding picks the same token (`--exact-plain` teacher-forced on the `fast-lossy`
stream; `balanced` agrees on all 256 in every cell).

| Mac, weights | prompt | `balanced` | `fast-lossy` | change | identical / agree |
|---|---|---|---|---|---|
| M5 Max, 4-bit | 2K | 229.0 (228.5-229.2) | 246.4 (245.9-247.0) | +7.6% | 5 / 228 |
| | 16K | 195.7 (195.0-196.3) | 224.4 (223.8-225.3) | +14.7% | 8 / 230 |
| M4 Max, 4-bit | 2K | 194.4 (193.2-195.3) | 208.7 (207.6-208.8) | +7.4% | 3 / 233 |
| | 16K | 176.3 (176.3-178.2) | 200.0 (199.5-201.1) | +13.4% | 3 / 228 |
| M4 Pro, 4-bit | 2K | 116.0 (115.7-116.1) | 125.0 (124.7-125.1) | +7.7% | 3 / 233 |
| | 16K | 108.4 (107.9-108.8) | 122.8 (122.7-122.9) | +13.3% | 3 / 228 |

The table covers 2K and 16K prompts only. The data file also has 8-bit rows (M5 Max, DFlash, margin 2) at adaptive
width, measured on an earlier build of the preset: +0.5% at 2K (163.4 against 162.5) and +8.3% at 16K (151.5 against
139.9). There GPU timing picks the drafts, so the output is not repeatable (2 of 3 streams the same at 16K). With a
margin DFlash drafts a fixed width, which no row times, so at 8 bits `fast-lossy` sets no margin. To reproduce those
rows, ask for the margin and the adaptive width:

```
CONFIGS="balanced fast-lossy=QW_DFADAPT=1,--preset,fast-lossy,--fast-accept,2" \
  MODEL=<8-bit snapshot dir> OUT=<new dir> tools/bench/fast_lossy.sh refs grid quality
```

- **Extras rejected.** On top of `fast-lossy`, 4-bit, in the same interleaved runs: Metal fast math (`QW_FASTMATH=1`)
  is +1.6% at 2K but -1.1% at 16K on the M5 Max, a tie on the M4 Max (+0.0%, +0.9%, ranges overlap), -1.1% at 2K and a
  tie at 16K (+0.3%) on the M4 Pro, and it agrees on fewer tokens everywhere (219-227 of 256). The approximate head
  (`--fast-head 1`) ties on the M5 Max (-0.2%) and is 0.7-1.4% slower on the M4s. The rule: an extra joins the
  preset only if it is faster at every length on every Mac, with ranges that do not overlap `fast-lossy`'s, and
  agrees on at least as many tokens. Neither passes.
- **Default unchanged.** On the M5 Max with 4-bit weights the default preset's 256 tokens and its 64-row top-5 logit
  dump are byte-identical to the build before `fast-lossy`, at 2K and 16K (`tools/bench/fast_lossy.sh identity`).
  The data file has the same result for the M4 Pro (4-bit) and the M5 Max (8-bit), measured on an earlier build of
  the preset.
- **Method.** mlx-community weights, 4-bit 8f55c01 and 8-bit b53e4e4, the drafters `balanced` picks (4-bit: the MTP
  head, 1 draft on M4, a chain of 2 on M5; 8-bit: DFlash, up to 3 drafts); `eryth-prompts-v1` 2K and 16K, context the
  prompt length plus 1,024, warm-up 1,024; every row through `tools/rowguard.py` in the GPU lock, contended rows
  retried and left out (6 of 90). The 4-bit rows too come from an earlier build of the preset. On the M4s the GPU
  temperature probe read nothing at most row starts, so rows there rested 60 s instead of waiting for a temperature
  (`thermal_start.no_reading` names such probes). Runs: `tools/bench/fast_lossy.sh`, tables:
  `tools/bench/fast_lossy_table.py`, rows: [`bench/fast-lossy-2026-12-18.jsonl`](bench/fast-lossy-2026-12-18.jsonl).
- **Machines:** Mac Studio Mac17,14 (M5 Max, 18-core CPU: 6 Super + 12 Performance, 40-core GPU, 128 GB, 614 GB/s,
  macOS 27.2, wired limit 122,880 MB), MacBook Pro Mac16,6 (M4 Max, 16-core CPU, 40-core GPU, 48 GB, 546 GB/s, macOS
  26.6.2, wired limit 40,960 MB) and MacBook Pro Mac16,7 (M4 Pro, 14-core CPU, 20-core GPU, 48 GB, 273 GB/s, macOS
  26.7.3, wired limit 40,960 MB), on mains.
