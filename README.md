# eryth

eryth is a Metal inference engine for Apple Silicon from Druse AI: kernels written for each model it runs, drafted
decoding whose greedy output is checked token for token, and an OpenAI-compatible streaming server, in one native
binary.

## Models

| model | weights | context | drafting | server, prompt cache | presets |
|---|---|---|---|---|---|
| Qwen4-35B-A3B | MLX 4-bit, 8-bit | 1M | MTP head, DFlash 2 | yes | yes |
| [Muse Glimmer 1.5 30B](docs/muse-glimmer.md) | Meta's INT4 | 128K | DFlash 2 (Meta's), prompt lookup | yes | no |

Both prefill with tensor ops on M5 Macs.

## Performance

### Qwen4-35B-A3B

<!-- canon:perf -->
![Decode and prefill tok/s on the M4 Max, eryth vs mometal, filliptm and llama.cpp](docs/perf-m4max.svg)

M4 Max MacBook Pro (40-core GPU, 48 GB, macOS 26.6.2), 4-bit, greedy, 128 tokens, the same prompt ids (`eryth-prompts-v1`) for every engine; plain decode (16-bit KV, full lm_head) and each engine's fastest drafted mode, lossy or not. Tables: [benchmarks](docs/benchmarks.md).

- **N=1:** one run per cell, not interleaved. Two exact plain configurations of one engine differed by a median of 1.1% (max 11.5%, 19 pairs); plain eryth is -2.7% to +1.9% from the fastest other engine, a tie.
- **Exact:** eryth's drafted output is token-identical to its plain greedy output.
- **CPU:** eryth's default polls on one core while the GPU works (`QW_SPIN=1`: 6.01 vs 6.70 ms of GPU time per 2K decode pass on an M4 Max); `QW_SPIN=0` sleeps.
- **Clocks:** eryth in the engine; mometal, filliptm and llama.cpp on the HTTP client; mlx-vlm in Python.
<!-- /canon:perf -->

### Muse Glimmer 1.5 30B

<!-- canon:glimmer -->
Muse Glimmer 1.5 30B (Meta's INT4), M5 Max Mac Studio (40-core GPU, 128 GB), greedy, the same prompt ids for both engines, median of 3 rotated rounds (contended ones left out). Drafted rows: 256 tokens; llama.cpp's fastest of DFlash 2 alone or with n-gram drafts. The 2K prompt's continuation repeats its own text.

| tok/s | 2K | 8K | 16K | 32K |
|---|---|---|---|---|
| eryth prefill | 989 | 911 | 856 | 769 |
| llama.cpp Q4_K prefill | 734 | 725 | 706 | 666 |
| eryth decode, plain | 37.3 | 37.1 | 36.7 | 36.0 |
| llama.cpp decode | 34.2 | 33.6 | 32.6 | 31.3 |
| llama.cpp decode, drafted (fastest mode) | 219.6 | 151.3 | 77.2 | 57.1 |
| eryth decode, drafted (default) | 246.2 | 219.3 | 125.5 | 107.6 |
| eryth decode, drafted, bit-identical (`--fast-verify 0`) | 97.6 | 103.7 | 88.5 | 81.5 |

llama.cpp's tokens equal eryth's in 10 of 10 runs; `--fast-verify 0` output equals eryth's plain in 12 of 12; the default's equals eryth's plain in 5 of 11. The default verifies with tensor ops (M5) and is checked against the reference ([drafting](docs/muse-glimmer-dflash.md)).
<!-- /canon:glimmer -->

## Install

macOS 15+ on Apple Silicon:

<!-- canon:install -->
```
brew install druse-ai/tap/eryth     # or: uv tool install eryth / pip install eryth
eryth drafters --model <snapshot dir>    # drafters: Qwen4 12-31% faster decoding, identical output; Glimmer 3.0-6.6x
eryth server --model <snapshot dir> --port 8105    # OpenAI-compatible server (docs/server.md)
```
<!-- /canon:install -->

`eryth drafters` builds the drafters from upstream into `~/.cache/eryth` (Muse Glimmer: Meta's DFlash 2 drafter).
`--preset balanced|fastest|exact|max-context` picks context, KV width and drafter per Mac
([presets](docs/presets.md)). Long context on a 48 GB Mac: `sudo sysctl iogpu.wired_limit_mb=40960`.

From source (Xcode Command Line Tools, cargo):

```
./build.sh
build/eryth --model <snapshot dir> --ids prompt_ids.txt --gen 128 [--exact-plain]
server/setup.sh    # server tests, no GPU
```

## Docs

[Design](docs/design.md), [correctness](docs/correctness.md), [benchmarks](docs/benchmarks.md)
([method](docs/benchmark-method.md)), [server](docs/server.md), engine [protocol](docs/protocol.md), and
[decode vs llama.cpp](docs/vs-llama.md).

Slow or wrong output? Run `eryth report` and paste it into an issue.

Limits: one request at a time, text only. [Roadmap](ROADMAP.md). MIT. Not affiliated
with Qwen or Alibaba ([credits](THIRD_PARTY.md)).
