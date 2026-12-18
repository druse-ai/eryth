# eryth

eryth is a Metal inference engine for large language models on Apple Silicon from Druse AI: hand-written kernels
per model, one command buffer per token.

| Model | Weights | Context |
|---|---|---|
| Qwen4-35B-A3B | MLX 4-bit, 8-bit | 1M tokens (the model's native context) |

## Features

- **Lossless speculative decoding.** MTP (`--mtp K --mtp-weights FILE`) or DFlash 2 (`--dflash DIR`); greedy output
  is identical to plain decoding ([design](docs/design.md#dflash-speculative-decoding)).
- **Fast exact decoding, by default.** With drafter weights on disk (`eryth drafters --model DIR` makes them), eryth
  drafts with the faster drafter for the machine and bit width, and the output equals plain greedy decoding;
  `--exact-plain` turns drafting off ([design](docs/design.md#fast-exact-decoding-the-default)).
- **Streaming server.** OpenAI-compatible SSE with reasoning and tool calls; disconnect cancels
  ([protocol](docs/protocol.md)).
- **M5 neural accelerators.** Prefill runs on Metal 4 tensor ops (M5+, macOS 26.2+); `--no-nax` turns them off.
- **Exact prompt cache.** Cached prompts give the same logits as a fresh prefill
  ([correctness](docs/correctness.md#prompt-caching)).
- **8-bit KV cache.** `--kv 8` cuts cache memory 42%, for longer context on memory-constrained machines.

## Performance

<!-- canon:perf -->
![Decode and prefill tok/s on the M4 Max, eryth vs mometal, filliptm and llama.cpp](docs/perf-m4max.svg)

Decode tok/s, Qwen4-35B-A3B 4-bit, greedy, 128 tokens, canonical prompts `eryth-prompts-v1` (the same token ids for every engine). MacBook Pro (Mac16,6), Apple M4 Max (16-core CPU: 12 performance, 4 efficiency; 40-core GPU), 48 GB, 546 GB/s rated, macOS 26.6.2, iogpu.wired_limit_mb 40960, 2026-12-17:

| prompt | eryth speculative exact | eryth --exact-plain | mometal | filliptm | llama.cpp | mlx-vlm |
|---|---|---|---|---|---|---|
| 2K | 199.4 | 166.6 | 159.0 | 163.5 | 82.5 | 81.9 |
| 16K | 179.4 | 156.5 | 156.5 | 160.9 | 78.1 | 64.9 |
| 64K | 188.8 | 149.6 | 150.4 | 151.1 | 68.6 | 46.4 |
| 128K | 175.6 | 140.8 |  |  |  | 33.4 |
| 256K | 138.9 | 117.5 |  |  |  | 17.5 |

Every engine here is in an exact configuration (16-bit KV, full lm_head, no approximate path) or a drafted one whose output was measured identical to its own greedy decoding; per engine and length the fastest such configuration measured. eryth's default drafts (MTP at 4 bits, DFlash at 8 bits) and its output equals `--exact-plain`; it decodes 15-26% faster than `--exact-plain` here. llama.cpp: llama-server on the Q4_0 GGUF (the GGUF closest in size to MLX 4-bit). Clocks: eryth is timed in the engine, mometal, filliptm and llama.cpp on the client over their HTTP stream, mlx-vlm in Python. † marks a cell with no uncontended attempt.

Lossy modes of the other engines (8-bit KV, approximate lm_head, drafting whose output differs from their own greedy) decode faster, up to 256.5 tok/s here (mometal server, KV16, DFlash, 2K: output differs from its own greedy at token 88 of 256 at 64K). They are listed separately in the benchmarks and are not comparable with exact numbers.

Other machines (M5 Max, M4 Pro), every row, clock and the method: [docs/benchmarks.md](docs/benchmarks.md).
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

`eryth drafters` builds the drafters on your Mac from the upstream repos (we do not redistribute them; licenses in
`THIRD_PARTY.md`): the MTP head of `Qwen/Qwen4-35B-A3B`, read with HTTP range requests (1.7 GB) and quantized to
the model's bits, and with `--with-dflash` the DFlash 2 drafter at a pinned revision (used by the CLI at 8 bits); both
are checked by SHA-256. It stores them in `~/.cache/eryth` (`$ERYTH_CACHE`), where `eryth`, `eryth serve` and
`eryth server` find them without flags. No Python needed.

One native binary, no Python. On a 48 GB Mac, raise the GPU memory limit for long context
(`--ctx auto` uses the model's 1M context, capped by GPU memory):

```
sudo sysctl iogpu.wired_limit_mb=40960
```

The drafters can also be given by path (`--mtp-weights FILE`, `--dflash DIR`); `tools/mtp_extract.py` (Python, mlx)
makes an MTP head with the same tensors.

## From source

Needs Xcode Command Line Tools and Rust's cargo.

```
./build.sh
build/eryth --model <snapshot dir> --ids prompt_ids.txt --gen 128 [--exact-plain] [--mtp K] [--df K]
build/eryth tune --model <snapshot dir>      # per-chip tuning
build/eryth serve --model <snapshot dir>     # engine protocol, JSON lines (docs/protocol.md)
server/setup.sh                              # server tests, no GPU
```

## Contribute a tuning profile for your Mac

`eryth tune` searches the launch settings of the hot kernels on your GPU and keeps only those whose tokens and top-5
logits are identical to the defaults and that are measurably faster. The result is a small JSON profile, and the
engine applies it on every Mac with the same GPU. No profiles ship yet: if you have an Apple Silicon Mac, run it on an
idle Mac on power, from a source checkout, and open a pull request with the file it writes to `tune/`:

```
./build.sh
build/eryth chip                               # this GPU's key
build/eryth tune --model <snapshot dir>        # writes tune/<gpu>-<cores>c-<arch>.json
```

How it measures, what counts as exact, and the profile format: [docs/design.md](docs/design.md#per-chip-tuning-eryth-tune).

## Limits

- One model, one request at a time, text only.
- DFlash is CLI only; the server drafts with MTP.

## Roadmap and license

[ROADMAP.md](ROADMAP.md). MIT. Not affiliated with Qwen or Alibaba; credits in [THIRD_PARTY.md](THIRD_PARTY.md).
