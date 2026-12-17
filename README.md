# eryth

eryth is a Metal inference engine for large language models on Apple Silicon, from Druse AI. Each model gets
hand-written kernels, and a token's whole forward pass runs in one command buffer with no CPU sync inside it.

| Model | Weights | Context |
|---|---|---|
| Qwen4-35B-A3B | MLX 4-bit, 8-bit | 1M tokens (tested to 1,039,996) |

## Performance

![Decode and prefill tok/s on the M4 Max, eryth vs mlx-vlm and llama.cpp](docs/perf-m4max.svg)

Decode tok/s, Qwen4-35B-A3B, greedy, measured 2026-12-16:

| Machine | Weights | eryth 2K / 64K | mlx-vlm 2K / 64K | llama.cpp 2K / 64K |
|---|---|---|---|---|
| MacBook Pro, M4 Pro, 20-core GPU, 48 GB | 4-bit | 79.8 / 77.1 | 57.7 / 30.9 | 43.6 / 38.1 |
| MacBook Pro, M4 Max, 40-core GPU, 48 GB | 4-bit | 125.8 / 113.6 | 75.6 / 45.4 | 70.1 / 52.3 |
| Mac Studio, M5 Max, 40-core GPU, 128 GB | 8-bit | 107.9 / 105.8 | 64.9 / 45.5 | 84.4 / 76.4 |

llama.cpp (llama-bench) runs the UD-Q4_K_M GGUF at 4 bits (dense layers kept at 8 bits, so it reads more bytes per token) and Q8_0 at 8 bits. On the M5 Max, mlx-vlm and llama.cpp prefill faster than eryth because they use the GPU's matrix accelerators; eryth does not yet. The M4 Pro values at 64K, and its llama.cpp values, come from runs that overlapped busy macOS background services.
[docs/benchmarks.md](docs/benchmarks.md) marks every such value and has the method, full machine specs, the exact versions, weights and commands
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
