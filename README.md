# eryth

eryth is a Metal inference engine for Qwen4-35B-A3B on Apple Silicon, from Druse AI: kernels written for this one
model, MLX 4-bit and 8-bit weights (also 4-bit conversions that keep the router and shared-expert gates at 8 bits), up to the native 1M-token context. By default it drafts with the model's MTP head
or a DFlash 2 drafter and verifies the drafts, so greedy output equals plain decoding (`--exact-plain`) token for
token. One native binary, with an OpenAI-compatible streaming server.

## Performance

<!-- canon:perf -->
![Decode and prefill tok/s on the M4 Max, eryth vs mometal, filliptm and llama.cpp](docs/perf-m4max.svg)

Decode tok/s, M4 Max MacBook Pro (40-core GPU, 48 GB, macOS 26.6.2), Qwen4-35B-A3B 4-bit, greedy, 128 tokens, the same prompt ids (`eryth-prompts-v1`) for every engine.

**Plain decode** (no drafting; 16-bit KV, full lm_head):

| engine | 2K | 16K | 64K | 128K | 256K |
|---|---|---|---|---|---|
| eryth --exact-plain | 166.6 | 156.5 | 149.6 | 140.8 | 117.5 |
| mometal | 159.0 | 156.5 | 150.4 |  |  |
| filliptm | 163.5 | 160.9 | 151.1 |  |  |
| llama.cpp Q4_0 | 82.5 | 78.1 | 68.6 |  |  |
| mlx-vlm | 80.0 | 64.9 | 46.4 | 33.4 | 17.5 |

**Fastest decode with drafting** (each engine's fastest drafted mode, lossy or not):

| engine, drafting | 2K | 16K | 64K | 128K | 256K | output vs own plain greedy |
|---|---|---|---|---|---|---|
| eryth speculative exact (MTP) | 199.4 | 179.4 | 188.8 | 175.6 | 138.9 | identical (10 of 10 streams) |
| mometal, DFlash | 256.5 | 208.3 | 194.1 |  |  | differs (3 of 3 streams), first at token 88 (64K) |
| mometal, DFlash + PLD; 8-bit KV, approximate lm_head, ANE prefill | 255.2 | 221.5 | 196.0 |  |  | differs (2 of 2 streams), first at token 56 (16K) |
| filliptm, DFlash | 253.3 | 218.9 | 195.8 |  |  | differs (3 of 3 streams), first at token 89 (64K) |
| filliptm, DFlash + PLD; 8-bit KV | 246.6 | 206.7 | 232.6 |  |  | not compared |
| llama.cpp UD-Q4_K_M, MTP | 93.5 | 77.7 | 70.0 |  |  | differs (1 of 5 streams), first at token 177 (16K) |
| mlx-vlm, MTP | 81.9 | 62.0 | 43.2 |  |  | identical (5 of 5 streams) |

- **N=1:** one run per cell, not interleaved. Two exact plain configurations of one engine differed by a median of 1.1% (max 11.5%, 19 pairs); plain eryth is -2.7% to +1.9% from the fastest other engine, a tie.
- **Exact:** token-identical to the engine's own plain greedy output. M5 tensor-op prefill does not depend on chunking but parts from `--no-nax` at the 10th generated token ([correctness](docs/correctness.md#tensor-op-prefill)).
- **CPU:** eryth's default polls on one core while the GPU works (`QW_SPIN=1`: 6.01 vs 6.70 ms of GPU time per 2K decode pass on an M4 Max); `QW_SPIN=0` sleeps.
- **Clocks:** eryth in the engine; mometal, filliptm and llama.cpp on the HTTP client; mlx-vlm in Python.

M5 Max, M4 Pro, prefill, 8-bit weights, lossy modes: [benchmarks](docs/benchmarks.md).
<!-- /canon:perf -->

## Install

macOS 15+ on Apple Silicon:

<!-- canon:install -->
```
brew install druse-ai/tap/eryth     # or: uv tool install eryth / pip install eryth
eryth drafters --model <snapshot dir>              # drafter weights: 12-31% faster decoding, identical output
eryth server --model <snapshot dir> --port 8105    # OpenAI-compatible server (docs/server.md)
```
<!-- /canon:install -->

`eryth drafters` builds the drafters from upstream into `~/.cache/eryth`.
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

Limits: one model, one request at a time, text only. [Roadmap](ROADMAP.md). MIT. Not affiliated
with Qwen or Alibaba ([credits](THIRD_PARTY.md)).
