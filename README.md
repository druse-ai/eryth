# eryth

eryth is a Metal inference engine for large language models on Apple Silicon, from Druse AI. Each model gets
hand-written kernels, and a token's whole forward pass runs in one command buffer with no CPU sync inside it.

| Model | Weights | Context |
|---|---|---|
| Qwen4-35B-A3B | MLX 4-bit, 8-bit | 1M tokens (tested to 1,039,996) |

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

Other machines, with llama.cpp measured by llama-bench on its own synthetic tokens (a different workload from the
prompt ids above; mean of its repetitions):

| Machine | Weights | eryth 2K / 64K | mlx-vlm 2K / 64K | llama-bench 2K / 64K |
|---|---|---|---|---|
| MacBook Pro (Mac16,7), M4 Pro, 14-core CPU (10P + 4E), 20-core GPU, 48 GB, 273 GB/s, macOS 26.7.3 | 4-bit | 79.8 / 77.1 † | 57.7 / 30.9 † | 43.6 † / 38.1 † |
| Mac Studio (Mac17,14), M5 Max, 18-core CPU (6 super + 12 performance), 40-core GPU, 128 GB, 614 GB/s, macOS 27.2 | 8-bit | 107.9 / 105.8 | 64.9 / 45.5 | 84.4 / 76.4 |

† from a run during which a macOS background service used 20% CPU or more. On the M4 Pro, eryth and mlx-vlm read
different prompts at 2K, mlx-vlm had no warm-up there and its 2K value is the faster of two runs, and the eryth build
predates later kernel changes. On the M5 Max, mlx-vlm and llama.cpp prefill faster than eryth; both use the GPU's
matrix accelerators and eryth does not yet, which is the likely reason (not isolated by a measurement).
[docs/benchmarks.md](docs/benchmarks.md) has the method, full machine specs, the exact versions, weights and commands
for every engine, prefill, the 8-bit KV cache and the 1M-token runs, and the `results.jsonl` row behind each number;
`tools/bench_compare.sh` reruns one machine's table.

## Install

macOS 15 or later on Apple Silicon:

```
brew install druse-ai/tap/eryth     # or: uv tool install eryth / pip install eryth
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

- One model so far, one request at a time, text only (no vision encoder).
- The multi-token-prediction head is not used yet.

## License

MIT. Not affiliated with Qwen or Alibaba.
