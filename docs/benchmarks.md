# Benchmarks

Decode and prefill speed of Qwen4-35B-A3B on three Macs: eryth against mometal, filliptm, llama.cpp and mlx-vlm, all
on the same prompt token ids. Each engine is measured plain (no drafting) and with drafting, and the two are never
mixed in one table. Every value is one row of [`bench/canon-2026-12-17.jsonl`](bench/canon-2026-12-17.jsonl), which
holds its run id, configuration, clocks, attempt count and thermal state; `tools/canon_publish.py` makes the tables
and charts from that file. How a row is run and judged clean: [benchmark-method.md](benchmark-method.md).
Muse Glimmer 1.5 against llama.cpp: [muse-glimmer.md](muse-glimmer.md#speed); its drafting:
[muse-glimmer-dflash.md](muse-glimmer-dflash.md).

## What is measured

- **Decode:** greedy generation of 128 tokens after the prompt, batch size 1. **Prefill:** prompt tokens divided by
  the time to the first generated token.
- **Prompts:** `eryth-prompts-v1`, one chat-templated user message (thinking on) built from 8 PG-19 books and 25
  CPython v3.13.1 modules, three quarters prose and one quarter code, tokenized with the model's own tokenizer at a
  pinned revision. Seven lengths from 2K to 1M; each prompt has exactly its length minus 256 tokens, and every engine
  gets a context of exactly that length. `tools/prompt_set/` holds the sources, URLs and SHA-256 of every input and
  output; `python3 tools/prompts.py build` rebuilds the set and stops on any hash mismatch.
- **Classes:** *exact* is 16-bit KV (bf16 for mlx-vlm, f16 for llama.cpp), full lm_head, no approximate path, no
  drafting. *Measured lossless* is an exact target plus a drafter whose every recorded greedy stream (128 tokens at
  each length, 256 tokens where run) equals the same engine's plain greedy stream. Everything else is *lossy*.
  Classes follow measurement, not the vendor's claim.
- **Clocks:** eryth times itself in the engine (prefill ends with the first token; decode is (N-1)/t after it).
  mometal, filliptm and llama-server are timed on the client over the HTTP stream, so prefill includes HTTP. Rows
  marked `CLI` use those engines' own bench CLIs and engine clocks; filliptm's CLI reports prefill as GPU time, marked
  "GPU time". mlx-vlm is timed in Python around the generator. llama-bench (‡) reports its own rate on synthetic
  tokens.
- **Warm-up and cache:** eryth and mlx-vlm prefill the first 1,024 prompt tokens untimed before the timed run (the
  rows record `warmup`). llama-server requests set `cache_prompt: false`.
- **Pick rule:** each JSONL row is the last clean attempt of one configuration at one length. Where several
  configurations of an engine fill one cell, the cell shows the clean one with the highest decode; prefill comes from
  the same row. eryth has one configuration per cell.
- **Known engine behavior:** llama.cpp turns flash attention off for this model on Metal even with `-fa on`
  (llama-server logs it; llama-bench still prints `flash_attn: 1`). mlx-vlm 0.8.5 refuses the causal DFlash 2
  drafter, so it has no DFlash rows.

## Software and weights

- **eryth** 0.2.2, `./build.sh`, `--warmup 1024 --kv 16`; plain rows add `--exact-plain`. The default drafts with
  MTP at 4 bits and DFlash at 8 bits.
- **mometal** d757431 and **filliptm** (`qwen4-metal4`) 76923b3, through their HTTP servers and bench CLIs. Exact:
  `--kv-bits 16 --invariant --ane-models off --no-dflash --no-pld` (mometal) and
  `--kv-bits 16 --ane-models off --no-dflash --mtp off --no-pld` (filliptm). Fast: each project's recommended launch
  (8-bit KV and DFlash 2 with the RadixArk drafter; mometal's FastLmHead and ANE paths), and exact flags plus DFlash.
- **llama.cpp** add4be3 (MacBook Pros) and c4b6890 (Mac Studio): `llama-server -fa on -ngl 99 -b 2048 -ub 512
  -ctk f16 -ctv f16 -np 1 -c <length>`, fed the prompt ids. Drafted: unsloth's MTP and
  DFlash 2 GGUFs (`--spec-type draft-mtp --spec-draft-n-max 2`, `--spec-type draft-dflash2 --spec-draft-n-max 7`).
  llama-bench runs `-p N -n 0` and `-n 128 -d N` at the same token counts.
- **mlx-vlm** 0.8.5 (Neywa-Labs/mlx-vlm ec9a754) on mlx 0.32.5: `generate_step` (`tools/ref.py gen` or the
  harness below), and its MTP drafter (from mlx-vlm's `convert --mtp`), draft block 2 or 3, the faster per cell.
- **Weights:** `mlx-community/Qwen4-35B-A3B-4bit` at 8f55c0174eea7d6ee46ccaefdc1b59b219800209 (eryth, mometal,
  filliptm and mlx-vlm), the 8-bit snapshot b53e4e4 (eryth only), and from `unsloth/Qwen4-35B-A3B-GGUF` at
  3260a77d6f04ad2a5b227b1915b6a1d148140fad Q4_0 (32.17 GB, 4.56 bits per weight, closest in size to MLX 4-bit) and
  UD-Q4_K_M (35.18 GB, 4.99).

## Results

<!-- canon:results -->
All values: Qwen4-35B-A3B, greedy, 128 tokens, `eryth-prompts-v1`, eryth 0.2.2 (0e552c9), measured 2026-12-17. Empty cells were not measured. † marks a cell with no uncontended attempt.

| machine | computer | CPU cores | GPU cores | memory | bandwidth (rated) | macOS | `iogpu.wired_limit_mb` |
|---|---|---|---|---|---|---|---|
| M4 Max | MacBook Pro (Mac16,6) | 16 (12 performance, 4 efficiency) | 40 | 48 GB | 546 GB/s | 26.6.2 | 40960 |
| M5 Max | Mac Studio (Mac17,14) | 18 (6 super, 12 performance) | 40 | 128 GB | 614 GB/s | 27.2 | 122880 |
| M4 Pro | MacBook Pro (Mac16,7) | 14 (10 performance, 4 efficiency) | 20 | 48 GB | 273 GB/s | 26.7.3 | 40960 |

### M4 Max

![Decode and prefill tok/s on the M4 Max](perf-m4max.svg)

Plain decode, tok/s:

| engine | 2K | 16K | 64K | 128K | 256K |
|---|---|---|---|---|---|
| eryth --exact-plain | 166.6 | 156.5 | 149.6 | 140.8 | 117.5 |
| mometal | 159.0 | 156.5 | 150.4 |  |  |
| filliptm | 163.5 | 160.9 | 151.1 |  |  |
| llama.cpp Q4_0 | 82.5 | 78.1 | 68.6 |  |  |
| mlx-vlm | 80.0 | 64.9 | 46.4 | 33.4 | 17.5 |
| llama.cpp UD-Q4_K_M | 70.0 | 65.4 | 59.5 | 45.3 | 37.4 |
| llama-bench Q4_0 ‡ | 83.1 | 77.6 | 62.8 |  |  |

Prefill of the same runs, tok/s:

| engine | 2K | 16K | 64K | 128K | 256K |
|---|---|---|---|---|---|
| eryth --exact-plain | 1,433 | 1,312 | 1,125 | 1,100 | 926.8 |
| mometal | 1,522 | 1,539 | 1,408 |  |  |
| filliptm | 1,905 | 1,890 | 1,635 |  |  |
| llama.cpp Q4_0 | 1,216 | 1,139 | 979.1 |  |  |
| mlx-vlm | 1,187 | 1,058 | 972.6 | 967.7 | 724.5 |
| llama.cpp UD-Q4_K_M | 1,164 | 1,086 | 929.0 | 888.2 | 802.3 |
| llama-bench Q4_0 ‡ | 1,258 | 1,049 | 983.6 |  |  |

Fastest decode with drafting, tok/s:

| engine, drafting | 2K | 16K | 64K | 128K | 256K | output vs own plain greedy |
|---|---|---|---|---|---|---|
| eryth speculative exact (MTP) | 199.4 | 179.4 | 188.8 | 175.6 | 138.9 | identical (10 of 10 streams) |
| mometal, DFlash | 256.5 | 208.3 | 194.1 |  |  | differs (3 of 3 streams), first at token 88 (64K) |
| mometal, DFlash + PLD; 8-bit KV, approximate lm_head, ANE prefill | 255.2 | 221.5 | 196.0 |  |  | differs (2 of 2 streams), first at token 56 (16K) |
| filliptm, DFlash | 253.3 | 218.9 | 195.8 |  |  | differs (3 of 3 streams), first at token 89 (64K) |
| filliptm, DFlash + PLD; 8-bit KV | 246.6 | 206.7 | 232.6 |  |  | not compared |
| llama.cpp UD-Q4_K_M, MTP | 93.5 | 77.7 | 70.0 |  |  | differs (1 of 5 streams), first at token 177 (16K) |
| mlx-vlm, MTP | 81.9 | 62.0 | 43.2 |  |  | identical (5 of 5 streams) |

eryth's default decodes 15-26% faster than `--exact-plain` at 4 bits (5 lengths); its prefill differs by -5.0% to -1.3%.

Fastest lossy decode without drafting, tok/s:

| engine; lossy settings | 2K | 16K | 64K |
|---|---|---|---|
| mometal; 8-bit KV, approximate lm_head, ANE prefill | 172.8 | 162.0 | 112.6 |
| mometal CLI; 8-bit KV, approximate lm_head, ANE prefill | 169.9 | 130.2 | 148.8 |
| filliptm; 8-bit KV, ANE FP16-copy projections | 163.8 | 157.5 | 148.3 |

### M5 Max

![Decode and prefill tok/s on the M5 Max](perf-m5max.svg)

Plain decode, tok/s:

| engine | 2K | 16K | 64K | 128K | 256K |
|---|---|---|---|---|---|
| eryth --exact-plain | 187.4 | 179.6 | 175.4 | 169.0 | 149.2 |
| mometal | 181.6 | 169.7 | 173.6 |  |  |
| filliptm | 179.8 | 172.0 | 176.3 |  |  |
| llama.cpp Q4_0 | 103.0 | 100.0 | 92.7 |  |  |
| mlx-vlm | 89.3 | 75.9 | 56.5 |  |  |
| llama.cpp UD-Q4_K_M | 88.5 | 85.2 | 79.6 |  |  |
| llama-bench Q4_0 ‡ | 106.1 | 102.6 | 93.6 |  |  |

Prefill of the same runs, tok/s:

| engine | 2K | 16K | 64K | 128K | 256K |
|---|---|---|---|---|---|
| eryth --exact-plain | 3,199 | 2,928 | 2,808 | 2,665 | 2,351 |
| mometal | 1,814 | 1,364 | 1,816 |  |  |
| filliptm | 2,872 | 2,871 | 2,833 |  |  |
| llama.cpp Q4_0 | 2,182 | 2,143 | 2,031 |  |  |
| mlx-vlm | 2,785 | 2,663 | 2,469 |  |  |
| llama.cpp UD-Q4_K_M | 2,140 | 2,019 | 1,910 |  |  |
| llama-bench Q4_0 ‡ | 2,417 | 2,153 | 2,023 |  |  |

Fastest decode with drafting, tok/s:

| engine, drafting | 2K | 16K | 64K | 128K | 256K | output vs own plain greedy |
|---|---|---|---|---|---|---|
| eryth speculative exact (MTP) | 228.6 | 208.2 | 195.5 | 192.9 | 194.9 | identical (8 of 8 streams) |
| mometal, DFlash | 293.8 | 228.2 | 242.2 |  |  | differs (3 of 3 streams), first at token 88 (64K) |
| mometal, DFlash + PLD; 8-bit KV, approximate lm_head | 260.4 | 269.2 | 223.8 |  |  | differs (2 of 2 streams), first at token 74 (16K) |
| mometal CLI, DFlash; 8-bit KV, approximate lm_head | 282.2 | 246.3 | 255.9 |  |  | not compared |
| filliptm, DFlash + PLD; 8-bit KV (`--no-keep-warm --ane-models off --kv-bits 8 --dflash dflash2`) | 266.7 | 263.1 | 227.6 |  |  | not compared |
| filliptm, DFlash + PLD; 8-bit KV (`--kv-bits 8 --dflash dflash2`) | 266.4 | 277.3 | 225.1 |  |  | differs (2 of 2 streams), first at token 8 (2K) |
| filliptm, DFlash | 254.9 | 219.7 | 251.1 |  |  | differs (3 of 3 streams), first at token 50 (64K) |
| llama.cpp UD-Q4_K_M, MTP | 117.3 | 105.2 | 99.9 |  |  | differs (1 of 5 streams), first at token 58 (64K) |
| mlx-vlm, MTP | 86.5 | 73.0 | 56.9 |  |  | differs (4 of 5 streams), first at token 33 (2K) |

eryth's default decodes 12-31% faster than `--exact-plain` at 4 bits (5 lengths); its prefill differs by -5.0% to -3.2%.

eryth with 8-bit weights (no other engine ran at 8 bits), tok/s:

| eryth, 8-bit | 2K | 16K | 64K | 128K | 256K | 512K | 1M |
|---|---|---|---|---|---|---|---|
| default, decode | 158.0 | 138.8 | 136.9 | 138.3 | 123.9 | 113.8 | 92.1 |
| --exact-plain, decode | 123.1 | 119.3 | 117.9 | 114.3 | 104.8 | 94.1 | 77.9 |
| default, prefill | 2,809 | 2,788 | 2,700 | 2,572 | 2,283 | 1,852 | 1,188 |
| --exact-plain, prefill | 3,062 | 2,818 | 2,709 | 2,576 | 2,283 | 1,854 | 1,187 |

At 8 bits the default decodes 16-28% faster than `--exact-plain` (7 lengths).

Fastest lossy decode without drafting, tok/s:

| engine; lossy settings | 2K | 16K | 64K |
|---|---|---|---|
| mometal CLI; 8-bit KV, approximate lm_head | 195.2 | 188.9 | 170.5 |
| mometal; 8-bit KV, approximate lm_head | 178.7 | 179.9 | 175.1 |
| filliptm CLI; 8-bit KV | 184.5 | 180.3 | 161.3 |
| filliptm; 8-bit KV | 181.9 | 180.6 | 172.2 |

### M4 Pro

![Decode and prefill tok/s on the M4 Pro](perf-m4pro.svg)

Plain decode, tok/s:

| engine | 2K | 16K | 64K | 128K | 256K |
|---|---|---|---|---|---|
| eryth --exact-plain | 98.8 | 95.1 | 92.9 | 90.3 | 80.9 |
| mometal | 94.3 | 94.3 | 92.8 |  |  |
| filliptm | 94.4 | 96.5 | 93.4 |  |  |
| llama.cpp Q4_0 | 56.4 | 54.5 | 48.0 |  |  |
| mlx-vlm | 61.0 | 47.5 | 31.3 |  |  |
| llama.cpp UD-Q4_K_M | 44.3 | 42.6 | 38.2 |  |  |
| llama-bench Q4_0 ‡ | 57.7 | 55.1 | 48.4 |  |  |

Prefill of the same runs, tok/s:

| engine | 2K | 16K | 64K | 128K | 256K |
|---|---|---|---|---|---|
| eryth --exact-plain | 742.1 | 697.2 | 678.7 | 657.8 | 606.4 |
| mometal | 804.7 | 823.5 | 836.5 |  |  |
| filliptm | 925.3 | 973.3 | 938.5 |  |  |
| llama.cpp Q4_0 | 669.6 | 644.6 | 616.6 |  |  |
| mlx-vlm | 612.7 | 594.4 | 606.4 |  |  |
| llama.cpp UD-Q4_K_M | 661.5 | 621.6 | 594.9 |  |  |
| llama-bench Q4_0 ‡ | 690.9 | 651.6 | 619.4 |  |  |

Fastest decode with drafting, tok/s:

| engine, drafting | 2K | 16K | 64K | 128K | 256K | output vs own plain greedy |
|---|---|---|---|---|---|---|
| eryth speculative exact (MTP) | 119.4 | 111.2 | 118.4 | 114.0 | 101.7 | identical (8 of 8 streams) |
| mometal, DFlash | 149.7 | 114.5 | 133.9 |  |  | differs (3 of 3 streams), first at token 36 (16K) |
| mometal, DFlash + PLD; 8-bit KV, approximate lm_head | 142.9 | 136.4 | 119.0 |  |  | differs (1 of 2 streams), first at token 75 (16K) |
| mometal CLI, DFlash; 8-bit KV, approximate lm_head | 143.8 | 127.0 | 134.3 |  |  | not compared |
| filliptm CLI, DFlash; 8-bit KV, ANE FP16-copy projections | 153.5 | 128.7 | 138.6 |  |  | not compared |
| filliptm, DFlash | 146.7 | 134.8 | 144.9 |  |  | differs (3 of 3 streams), first at token 21 (64K) |
| llama.cpp UD-Q4_K_M, MTP | 58.3 | 51.0 | 46.5 |  |  | differs (1 of 5 streams), first at token 177 (16K) |
| mlx-vlm, MTP | 55.7 | 44.7 | 27.7 |  |  | identical (5 of 5 streams) |

eryth's default decodes 17-28% faster than `--exact-plain` at 4 bits (5 lengths); its prefill differs by -4.5% to -3.2%.

Fastest lossy decode without drafting, tok/s:

| engine; lossy settings | 2K | 16K | 64K |
|---|---|---|---|
| mometal CLI; 8-bit KV, approximate lm_head | 104.9 | 102.4 | 100.5 |
| filliptm CLI; 8-bit KV, ANE FP16-copy projections | 97.3 | 95.5 | 93.7 |
<!-- /canon:results -->

## Reproduce

```
git clone https://github.com/druse-ai/eryth && cd eryth && ./build.sh
python3.12 -m venv .venv && .venv/bin/pip install "mlx==0.32.5" \
  "mlx-vlm @ git+https://github.com/Neywa-Labs/mlx-vlm@ec9a754288d3d6eeca34777c38bc918b497b513b"
hf download mlx-community/Qwen4-35B-A3B-4bit --revision 8f55c0174eea7d6ee46ccaefdc1b59b219800209 --local-dir models/mlx-4bit
MLX=models/mlx-4bit PY=.venv/bin/python GGUF=<first .gguf shard> LLAMA_BIN=<llama.cpp build/bin> \
  DEPTHS="2048 16384 65536" tools/bench_compare.sh
```

`tools/bench_compare.sh` builds and checks the prompt set, then runs the eryth, mlx-vlm, llama-bench and llama-server
rows at each length under the method's lock and gates, and prints the table. The mometal, filliptm and drafted
mlx-vlm rows come from the harness in [tools/bench/](../tools/bench/); the method's
[Harness](benchmark-method.md#harness) section says how to run it.
