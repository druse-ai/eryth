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
- **8-bit KV cache.** `--kv 8` cuts cache memory 42%, for longer context.
- **Per-chip tuning.** `eryth tune` keeps only kernel settings that are exact and faster on your GPU.

## Performance

![Decode and prefill tok/s on the M4 Max, eryth vs mlx-vlm and llama.cpp](docs/perf-m4max.svg)

Decode tok/s, Qwen4-35B-A3B 4-bit, greedy, 128 tokens, same prompt ids for every engine. M4 Max (Mac16,6, 40-core
GPU, 48 GB, 546 GB/s), macOS 26.6.2, 2026-12-16:

| prompt tokens | eryth | mlx-vlm | llama.cpp |
|---|---|---|---|
| 2,044 | 125.8 | 75.6 | 69.3 |
| 16,380 | 124.0 | 64.9 | 61.7 |
| 65,535 | 113.6 | 45.4 | 50.8 |
| 131,071 | 109.1 | 31.7 | 45.8 |

One run per cell, uncontended. llama.cpp uses the UD-Q4_K_M GGUF (8-bit dense layers), so its weights differ.
These rows predate the canonical prompt set `eryth-prompts-v1` (public books and CPython source, pinned and hashed);
reruns on it for M4 Max, M4 Pro and M5 Max are being published. Method, machines, versions and every command:
[docs/benchmarks.md](docs/benchmarks.md).

## Install

macOS 15+ on Apple Silicon:

```
brew install druse-ai/tap/eryth     # or: uv tool install eryth / pip install eryth
eryth drafters --model <snapshot dir>              # drafter weights: ~20% faster decoding, identical output
eryth server --model <snapshot dir> --port 8105    # OpenAI-compatible server (docs/server.md)
```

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

## Limits

- One model, one request at a time, text only.
- DFlash is CLI only; the server drafts with MTP.

## Roadmap and license

[ROADMAP.md](ROADMAP.md). MIT. Not affiliated with Qwen or Alibaba; credits in [THIRD_PARTY.md](THIRD_PARTY.md).
