# Benchmarks

All rows are in `results.jsonl`, each with the machine's state during the run.

## M4 Pro


![Decode and prefill tok/s by prompt length, eryth vs mlx-vlm and llama.cpp](perf.svg)

Measured on a MacBook Pro (Mac16,7) with an M4 Pro (14-core CPU, 20-core GPU, 273 GB/s rated memory bandwidth),
48 GB, macOS 26.7.3, 4-bit mlx-community weights, greedy, 128 tokens, 2026-12-16. mlx-vlm main 0.8.5 on
mlx 0.32.5, with `MLX_MAX_MB_PER_BUFFER=2048` where that was faster. llama.cpp master (add4be3, Metal) with the
unsloth UD-Q4_K_M GGUF: `llama-bench -fa on -ngl 99 -r 3`, prefill `-p 2048,16384,65536,131072 -n 0`, decode
`-p 0 -n 128 -d 2048,16384,65536,131072` (prompt lengths 2,048 / 16,384 / 65,536 / 131,072).

| prompt tokens | decode, eryth | decode, mlx-vlm | decode, llama.cpp | prefill, eryth | prefill, mlx-vlm | prefill, llama.cpp |
|---|---|---|---|---|---|---|
| 2,045 | 79.8 tok/s | 57.7 tok/s | 43.6 tok/s | 740 tok/s | 386 tok/s | 693 tok/s |
| 16,381 | 79.1 tok/s | 47.9 tok/s | 42.4 tok/s | 674 tok/s | 586 tok/s | 632 tok/s |
| 65,530 | 77.1 tok/s | 30.9 tok/s | 38.1 tok/s | 648 tok/s | 619 tok/s | 597 tok/s |
| 131,069 | 75.0 tok/s | 20.9 tok/s | 33.7 tok/s | 625 tok/s | 579 tok/s | 575 tok/s |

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

## M4 Max

Measured on a MacBook Pro (Mac16,6) with an M4 Max (16-core CPU, 40-core GPU, 546 GB/s rated memory bandwidth),
48 GB, macOS 26.6.2, with the same weights, builds and settings as above. eryth and mlx-vlm read the same prompt ids; the llama.cpp column is llama-bench (synthetic tokens). llama-server fed the same ids decodes at 69.3 / 61.7 / 50.8 / 45.8 tok/s and prefills at 1,219 / 958 / 784 / 738 tok/s.

![Decode and prefill tok/s on the M4 Max](perf-m4max.svg)

| prompt tokens | decode, eryth | decode, mlx-vlm | decode, llama.cpp | prefill, eryth | prefill, mlx-vlm | prefill, llama.cpp |
|---|---|---|---|---|---|---|
| 2,044 | 125.8 tok/s | 75.6 tok/s | 70.1 tok/s | 1,438 tok/s | 1,288 tok/s | 1,308 tok/s |
| 16,380 | 124.0 tok/s | 64.9 tok/s | 56.7 tok/s | 1,218 tok/s | 1,195 tok/s | 925 tok/s |
| 65,535 | 113.6 tok/s | 45.4 tok/s | 52.3 tok/s | 954 tok/s | 905 tok/s | 799 tok/s |
| 131,071 | 109.1 tok/s | 31.7 tok/s | 47.2 tok/s | 899 tok/s | 835 tok/s | 768 tok/s |

## M5 Max, 8-bit weights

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

![Decode and prefill tok/s on the M5 Max, 8-bit weights](perf-m5max.svg)

Against mlx-vlm 0.8.5 (8-bit mlx-community weights, same prompt ids) and llama.cpp c4b6890 (Q8_0 GGUF,
`llama-bench -fa on -ngl 99 -ctk f16 -ctv f16 -r 3`, synthetic tokens), 16-bit KV for all three:

| prompt tokens | decode, eryth | decode, mlx-vlm | decode, llama.cpp | prefill, eryth | prefill, mlx-vlm | prefill, llama.cpp |
|---|---|---|---|---|---|---|
| 2K | 107.9 tok/s | 64.9 tok/s | 84.4 tok/s | 1,598 tok/s | 2,497 tok/s | 2,013 tok/s |
| 16K | 108.4 tok/s | 57.6 tok/s | 82.5 tok/s | 1,482 tok/s | 2,369 tok/s | 2,041 tok/s |
| 64K | 105.8 tok/s | 45.5 tok/s | 76.4 tok/s | 1,444 tok/s | 2,251 tok/s | 1,927 tok/s |
| 256K | 96.8 tok/s | 24.3 tok/s | 59.3 tok/s | 1,320 tok/s | 1,572 tok/s | 1,691 tok/s |

mlx-vlm and llama.cpp use the M5 GPU's matrix accelerators (Metal 4 tensor ops) for prefill; eryth's kernels do
not yet, which is why it prefills slower here and faster on the M4 chips. Some 2K and 256K rows here had Spotlight
running and are marked contended in `results.jsonl`; they are being rerun.

With 8-bit weights the engine picks the same token as mlx-vlm at 124 of 128 teacher-forced steps at 16K, and every
disagreement is within 0.375 nats.


## Correctness summary

The engine follows mlx-vlm's numerics: bf16 rounding at the same points, the same router tie-break and the same
argmax. Each layer matches mlx-vlm to about 2e-3 relative L2 on the same input. Token-for-token identity over long
generations is out of reach for any implementation of this model, because about 40% of tokens have an exact bf16 tie
between the 8th and 9th expert, so one rounding difference swaps an expert. mlx-vlm's own prefill and
token-by-token paths differ by 39% at the last layer. Fed the engine's output, mlx-vlm picks the same token at
125 of 128 steps at 2K and 126 of 128 at 16K, and every disagreement is within 0.25 nats. Details in
`docs/correctness.md`.

