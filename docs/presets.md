# Presets

`--preset NAME` (CLI, `eryth serve`, `eryth server`; default `balanced`, or `$QW_PRESET`) fills in what the command
line leaves open: the KV cache width, the context, the drafter and its weights. The rules are one pure function,
`preset_resolve` in `src/presets.mm`; `eryth selftest-presets` checks them for other Macs. `eryth presets [--model DIR]
[--json]` prints what each preset resolves to on this Mac, and why, without loading weights.

| `--preset` | drafts | KV cache | greedy output |
|---|---|---|---|
| `balanced` (default) | the fastest drafter found | 16-bit | plain greedy decoding |
| `fastest` | `balanced`, plus any new exact lever first (the same today) | 16-bit | plain greedy decoding |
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
