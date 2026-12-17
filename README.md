# eryth

eryth is a Metal inference engine for large language models on Apple Silicon, from Druse AI. Each model gets
hand-written kernels, and a token's whole forward pass runs in one command buffer with no CPU sync inside it.

| Model | Weights | Context |
|---|---|---|
| Qwen4-35B-A3B | MLX 4-bit, 8-bit | 1M tokens (the model's native context) |

## Features

- **Token streaming.** `eryth server` streams OpenAI server-sent events token by token (reasoning, content, tool
  calls); a client that disconnects or a stop string stops generation at the next token. Underneath, the engine's
  serve protocol v1 sends each decoded token as it completes and takes a `cancel` ([docs/protocol.md](docs/protocol.md)).
- **M5 neural accelerators.** On GPUs with neural accelerators (M5 and later, macOS 26.2+) the prefill matmuls run as
  Metal 4 tensor ops, on by default; `--no-nax` turns them off. Earlier GPUs keep the simdgroup-matrix kernels
  unchanged ([docs/design.md](docs/design.md#tensor-op-prefill-m5-and-later)).
- **MTP speculative decoding.** `--mtp K --mtp-weights FILE` drafts up to 3 tokens per pass with the model's own
  multi-token-prediction head and verifies them in one pass; greedy output is the plain greedy output token for
  token, sampled output follows the model's distribution. `tools/mtp_extract.py` makes the head's weights file
  (the common MLX conversions drop it). Also in serve mode (`"mtp": K`) and in `eryth server`
  (`--mtp K --mtp-weights FILE`).
- **DFlash speculative decoding.** `--dflash DIR` drafts with a DFlash 2 block drafter
  ([RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), downloaded separately)
  and verifies the drafts in one pass. The number of drafts adapts every round to what is accepted and what a round
  costs, down to none; the output is the plain greedy output token for token. With both drafters loaded, 8-bit
  weights draft with DFlash and 4-bit weights with MTP; `--draft auto` measures both and picks one
  ([docs/design.md](docs/design.md#dflash-speculative-decoding)).
- **Exact prompt cache.** The server reuses earlier prompts through engine snapshots, and a cached prompt gives the
  same logits as a fresh prefill ([docs/correctness.md](docs/correctness.md#prompt-caching)).
- **8-bit KV cache.** `--kv 8` stores the cache in q8_0, 13,780 bytes per token instead of 23,680.
- **Per-chip tuning.** `eryth tune --model DIR` (from a source checkout) searches the kernel launch geometry for the
  GPU it runs on, keeps only knobs that are exact and faster end to end, and writes a profile the engine loads at
  start; `eryth chip` prints the GPU's key ([docs/design.md](docs/design.md#per-chip-tuning-eryth-tune)).

## Performance

![Decode and prefill tok/s on the M4 Max, eryth vs mlx-vlm and llama.cpp](docs/perf-m4max.svg)

Decode tok/s, Qwen4-35B-A3B, MLX 4-bit weights for eryth and mlx-vlm, greedy, 128 tokens, all three engines on the
same prompt token ids. MacBook Pro (Mac16,6), M4 Max with 16-core CPU (12P + 4E) and 40-core GPU, 48 GB, 546 GB/s
rated, macOS 26.6.2, `iogpu.wired_limit_mb` 40960; measured 2026-12-16:

| prompt tokens | eryth | mlx-vlm | llama.cpp (llama-server) |
|---|---|---|---|
| 2,044 | 125.8 | 75.6 | 69.3 |
| 16,380 | 124.0 | 64.9 | 61.7 |
| 65,535 | 113.6 | 45.4 | 50.8 |
| 131,071 | 109.1 | 31.7 | 45.8 |

Each value is one timed run, so there is no run-to-run distribution; no row was contended (no foreign process at 20%
CPU or more). The engines ran in a fixed order at each length (mlx-vlm, eryth, llama.cpp). llama.cpp runs the
UD-Q4_K_M GGUF, whose dense layers and output head stay at 8 bits: by a count of tensor sizes from the file headers
(an estimate, not measured memory traffic) it reads about 3.2 GB of weights per token against 1.9 GB for the MLX
4-bit weights, so the weights are not the same.

The prompts are public and pinned: chat-templated requests over the Python source of mlx-vlm at commit ec9a754,
rebuilt from the public files with matching SHA-256 (docs/benchmarks.md, section 1). They are not yet the canonical
prompt set, so these rows are marked "legacy prompts, rerun pending".

From now on every benchmark here uses one canonical prompt set, `eryth-prompts-v1`: public-domain books from the
PG-19 test set and CPython 3.13.1 source files, fetched from pinned URLs, tokenized with the Qwen4 tokenizer at a
pinned revision, at 2K to 1M tokens (`tools/prompts.py`; hashes in `tools/prompt_set/manifest.json`).
`tools/bench.sh` refuses prompt files outside the set and records the prompt's SHA-256 in every row. Numbers for the
other machines (an M4 Pro and an M5 Max) were measured on prompts that cannot be rebuilt from public text and have
been taken out; they will be published after the rerun on the canonical set, and so will the M4 Max rerun.
[docs/benchmarks.md](docs/benchmarks.md) has the method, the machine specs, the exact versions, weights and commands
for every engine, prefill, and the `results.jsonl` row behind each number; `tools/bench_compare.sh` reruns one
machine's table on the canonical set.

## Install

macOS 15 or later on Apple Silicon:

```
brew install druse-ai/tap/eryth     # or: uv tool install eryth / pip install eryth
eryth server --model <snapshot dir> --port 8105    # OpenAI-compatible server, docs/server.md
eryth serve --model <snapshot dir> --ctx auto      # the engine itself, JSON lines, docs/protocol.md
```

One native binary, no Python: `eryth server` is the OpenAI-compatible server (Rust, linked into the engine binary),
which runs `eryth serve` as its engine process.

## Running it from source

It needs macOS on Apple Silicon, the clang++ from Xcode's Command Line Tools and Rust's cargo (for the server;
`ERYTH_NO_SERVER=1 ./build.sh` builds the engine alone). Python only for the tests and the reference tools.

```
./build.sh
build/eryth --model <snapshot dir> --ids prompt_ids.txt --gen 128
build/eryth --model <snapshot dir> --ids prompt_ids.txt --gen 128 --mtp 2 --mtp-weights mtp-4bit.safetensors
build/eryth --model <snapshot dir> --ids prompt_ids.txt --gen 128 --dflash dflash2
build/eryth tune --model <snapshot dir>                    # per-chip tune profile into tune/
build/eryth serve --model <snapshot dir> --ctx auto        # JSON lines on stdin/stdout, docs/protocol.md
build/eryth server --model <snapshot dir> --port 8105      # OpenAI-compatible server, docs/server.md
server/setup.sh                                            # server tests (mock engine, no GPU)
```

`--ctx auto` takes the model's native 1M context, capped by the GPU memory left after the weights. macOS lets the
GPU wire about 75% of RAM by default, which leaves a 48 GB Mac 285K tokens with the 16-bit KV cache. Raise the
limit to RAM minus 8 GB first:

```
sudo sysctl iogpu.wired_limit_mb=40960      # 48 GB Mac
```

### Draft models

Both are optional and neither ships with eryth (`THIRD_PARTY.md` has their licenses):

```
# MTP head: read from the original Qwen/Qwen4-35B-A3B checkpoint (HTTP range requests, about 1.7 GB), quantized
# to the main weights' bit width; needs mlx and numpy
python tools/mtp_extract.py --bits 4 --out mtp-4bit.safetensors
# DFlash 2 drafter (Apache-2.0), at the revision eryth was tested with
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --revision 162f0a55c9d0649a91eaf7d4514df15f6c5c95c8 --local-dir dflash2
```

## Limits

- One model so far, one request at a time, text only (no vision encoder).
- DFlash drafting is greedy and CLI only (not in serve mode or `eryth server`, which can use MTP drafting).
- Prompt-lookup speculation (`--spec`) breaks even on prose and reasoning text.

## Roadmap

See [ROADMAP.md](ROADMAP.md).

## License

MIT. Not affiliated with Qwen or Alibaba. Code and ideas taken from other projects, and the third-party draft
weights, are credited in [THIRD_PARTY.md](THIRD_PARTY.md).
