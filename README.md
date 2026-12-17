# eryth

eryth is the Metal inference engine for large language models on Apple Silicon from smaltine.ai. Each model gets its own
hand-written kernels, and the whole forward pass runs in one command buffer per token with no CPU sync inside it.
The first model it supports is Qwen4-35B-A3B, from the 4-bit or 8-bit MLX safetensors. See
[performance numbers](#performance). It is not affiliated with Qwen or Alibaba.

| Model | Weights | Context | Status |
|---|---|---|---|
| Qwen4-35B-A3B | MLX 4-bit, 8-bit | 1,048,576 tokens (native), measured to 1,039,996 | supported |

## What is here

- `src/engine.mm`: the host code, which loads the weights with mmap into no-copy Metal buffers, holds the KV cache and the
  gated-delta states, encodes each pass and samples the next token.
- `src/kernels.metal`: every kernel, compiled at startup for the weight width and the GPU (simdgroups per
  threadgroup: 2 on Pro, 4 on Max and Ultra).
- `server/`: an OpenAI-compatible chat server in front of the engine (chat template, reasoning and tool-call
  parsing, prefix cache).
- `tools/`: reference checks against mlx-vlm, benchmarks, the serve-mode test.
- `results.jsonl`: every measured run, one row each, with the machine's state during the run.
- `docs/`: design, correctness, serve protocol, server.

## Performance

![Decode and prefill tok/s by prompt length, eryth vs mlx-vlm and llama.cpp](docs/perf.svg)

Measured on a MacBook Pro (Mac16,7) with an M4 Pro (14-core CPU, 20-core GPU, 273 GB/s rated memory bandwidth),
48 GB, macOS 26.7.3, 4-bit mlx-community weights, greedy, 128 tokens, 2026-12-16. mlx-vlm main 0.8.5 on
mlx 0.32.5, with `MLX_MAX_MB_PER_BUFFER=2048` where that was faster. llama.cpp master (add4be3, Metal) with the
unsloth UD-Q4_K_M GGUF: `llama-bench -fa on -ngl 99 -r 3`, prefill `-p 2048,16384,65536 -n 0`, decode
`-p 0 -n 128 -d 2048,16384,65536` (prompt lengths 2,048 / 16,384 / 65,536).

| prompt tokens | decode, eryth | decode, mlx-vlm | decode, llama.cpp | prefill, eryth | prefill, mlx-vlm | prefill, llama.cpp |
|---|---|---|---|---|---|---|
| 2,045 | 79.8 tok/s | 57.7 tok/s | 43.6 tok/s | 740 tok/s | 386 tok/s | 693 tok/s |
| 16,381 | 79.1 tok/s | 47.9 tok/s | 42.4 tok/s | 674 tok/s | 586 tok/s | 632 tok/s |
| 65,530 | 77.1 tok/s | 30.9 tok/s | 38.1 tok/s | 648 tok/s | 619 tok/s | 597 tok/s |

The weights are not the same size. MLX 4-bit quantizes every matrix to 4 bits, while the GGUF keeps the dense
layers and the output head at 8 bits, so llama.cpp reads about 3.2 GB of weights per token against 1.9 GB here.
Most of the decode gap to llama.cpp comes from that, not from the kernels (`docs/vs-llama.md`).

Decode stays flat with depth because attention above 2,048 keys is sparse and the model's own indexer picks 512
blocks of 4 tokens to attend to. The large matrix-vector kernels run at 200 to 250 GB/s, against 242 GB/s
measured for a plain GPU read on this machine, and the rest of the time goes to small per-layer kernels.

With `--kv 8` the KV cache is stored in 8 bits (13,780 bytes per token instead of 23,680), so the same 48 GB Mac
holds 490,496 tokens instead of 285,696. Speed does not change. At 262,142 tokens prefill runs at 576 tok/s with
the 8-bit cache and 578 tok/s with the 16-bit one, and decode at 76.7 and 74.4 tok/s. A 524,286-token prompt fits
only with the 8-bit cache. It prefills at 519 tok/s and decodes at 69.7 tok/s. The 8-bit cache picks the same top
token as the 16-bit one at 58 to 64 of 64 positions, with a mean KL of 0.019 to 0.043, about the spread between
two runs of the 16-bit cache.

### M4 Max

Measured on a MacBook Pro (Mac16,6) with an M4 Max (16-core CPU, 40-core GPU, 546 GB/s rated memory bandwidth),
48 GB, macOS 26.6.2, with the same weights, builds and settings as above and the same prompt for all three.

![Decode and prefill tok/s on the M4 Max](docs/perf-m4max.svg)

| prompt tokens | decode, eryth | decode, mlx-vlm | decode, llama.cpp | prefill, eryth | prefill, mlx-vlm | prefill, llama.cpp |
|---|---|---|---|---|---|---|
| 2,044 | 125.8 tok/s | 75.6 tok/s | 70.1 tok/s | 1,438 tok/s | 1,288 tok/s | 1,308 tok/s |
| 16,380 | 124.0 tok/s | 64.9 tok/s | 56.7 tok/s | 1,218 tok/s | 1,195 tok/s | 925 tok/s |
| 65,535 | 113.6 tok/s | 45.4 tok/s | 52.3 tok/s | 954 tok/s | 905 tok/s | 799 tok/s |
| 131,071 | 109.1 tok/s | 31.7 tok/s | pending | 899 tok/s | 835 tok/s | pending |

### M5 Max, 8-bit weights

mlx-vlm and llama.cpp rows for this machine are still running and will be added.

Measured on a Mac Studio (Mac17,14) with an M5 Max (18-core CPU: 6 Super and 12 Performance cores, 40-core GPU,
614 GB/s rated memory bandwidth), 128 GB, macOS 27.2, GPU wired limit 120 GB, 8-bit mlx-community weights,
greedy, 128 tokens, 2026-12-16.

| prompt tokens | decode, 16-bit KV | decode, 8-bit KV | prefill, 16-bit KV | prefill, 8-bit KV |
|---|---|---|---|---|
| 2,045 | 107.9 tok/s | 109.2 tok/s | 1,598 tok/s | 1,591 tok/s |
| 16,381 | 108.4 tok/s | 109.7 tok/s | 1,482 tok/s | 1,482 tok/s |
| 65,535 | 105.8 tok/s | 107.0 tok/s | 1,444 tok/s | 1,451 tok/s |
| 262,143 | 96.8 tok/s | 98.0 tok/s | 1,320 tok/s | 1,357 tok/s |
| 524,286 (64 tokens) | 87.1 tok/s | 89.8 tok/s | 1,164 tok/s | 1,240 tok/s |
| 1,039,996 | 74.6 tok/s | | 868 tok/s | |

With 8-bit weights the engine picks the same token as mlx-vlm at 124 of 128 teacher-forced steps at 16K, and every
disagreement is within 0.375 nats.

## Correctness

The engine follows mlx-vlm's numerics: bf16 rounding at the same points, the same router tie-break and the same
argmax. Each layer matches mlx-vlm to about 2e-3 relative L2 on the same input. Token-for-token identity over long
generations is out of reach for any implementation of this model, because about 40% of tokens have an exact bf16 tie
between the 8th and 9th expert, so one rounding difference swaps an expert. mlx-vlm's own prefill and
token-by-token paths differ by 39% at the last layer. Fed the engine's output, mlx-vlm picks the same token at
125 of 128 steps at 2K and 126 of 128 at 16K, and every disagreement is within 0.25 nats. Details in
`docs/correctness.md`.

## Install

macOS 15 or later on Apple Silicon:

```
brew install smaltine/tap/eryth     # or: uv tool install eryth / pip install eryth
eryth server --model <snapshot dir> --port 8105    # OpenAI-compatible server, docs/server.md
eryth serve --model <snapshot dir> --ctx auto      # the engine itself, JSON lines, docs/protocol.md
```

One `eryth` command: `server` runs the Python server on the bundled engine, anything else goes to the engine binary.

## Running it from source

It needs macOS on Apple Silicon and the clang++ from Xcode's Command Line Tools. Python only for the server and the reference tools.

```
./build.sh
build/eryth --model <snapshot dir> --ids prompt_ids.txt --gen 128
build/eryth serve --model <snapshot dir> --ctx auto        # JSON lines on stdin/stdout, docs/protocol.md
server/setup.sh && server/.venv/bin/python server/server.py --model <snapshot dir> --port 8105
```

`--ctx auto` takes the model's native 1M context, capped by the GPU memory left after the weights. macOS lets the
GPU wire about 75% of RAM by default, which leaves a 48 GB Mac 285K tokens with the 16-bit KV cache. Raise the
limit to RAM minus 8 GB first:

```
sudo sysctl iogpu.wired_limit_mb=40960      # 48 GB Mac
```

## Limits

- Qwen4-35B-A3B is the only model so far, from 4-bit or 8-bit MLX weights.
- It serves one request at a time, with no batching across requests.
- Prompt-lookup speculative decoding, `--spec`, breaks even on prose and reasoning text.
- The model's multi-token-prediction head is not used yet. The common MLX conversions drop it; mlx-community/Qwen4-35B-A3B-oQ4e-mtp keeps it.
- Text only. The model also takes images and video, but the engine does not load its vision encoder.

## Related work

- [mlx-vlm](https://github.com/Blaizzy/mlx-vlm): the reference this engine checks against.
- [llama.cpp](https://github.com/ggml-org/llama.cpp): Qwen4 support since PR #33626 (2026-12-03).
- [ds4](https://github.com/antirez/ds4): another Metal engine that runs Qwen4-35B-A3B, with a write-up of its memory
  bandwidth in `docs/QWEN4_35B.md`.

## License

MIT.
