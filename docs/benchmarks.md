# Benchmarks

Speed of Qwen4-35B-A3B on three Macs, eryth against mlx-vlm and llama.cpp on the same machine, measured on
2026-12-16. This page gives the method, the machines, the exact software and weights, the commands with every flag
that was set, and the results. Every number in the result tables is a row in [`results.jsonl`](../results.jsonl);
each machine's section lists the timestamps of those rows. Where something was not recorded, the page says so.

1. [Method](#1-method)
2. [Machines](#2-machines)
3. [Software and weights](#3-software-and-weights)
4. [Commands](#4-commands)
5. [Results](#5-results): [M4 Max](#m4-max-4-bit-weights) (same prompt ids for every engine), [M4 Pro](#m4-pro-4-bit-weights), [M5 Max](#m5-max-8-bit-weights)
6. [Correctness summary](#6-correctness-summary)

## 1. Method

### What is measured

- **Prefill tok/s**: prompt tokens divided by the time from the start of prompt processing until the first generated
  token is available. eryth and mlx-vlm time this on the client side, in the same process (`tools/ref.py` for
  mlx-vlm). llama-bench reports it for its `pp` test (`-p N -n 0`: N tokens from an empty cache). llama-server
  reports it as `timings.prompt_per_second`.
- **Decode tok/s**: greedy (temperature 0) generation of 128 tokens after the prompt, batch size 1. In eryth and
  mlx-vlm the first token comes out of prefill, so decode tok/s is 127 divided by the time for the 127 tokens after
  it (`gen: 127` in the rows). llama-bench reports it for its `tg` test (`-p 0 -n 128 -d N`: 128 tokens after an
  N-token context that llama-bench fills first). llama-server reports it as `timings.predicted_per_second`, with
  `ignore_eos` so that all 128 tokens are generated.
- **Warm-up**: eryth `--warmup 1024` (the default) prefills the first 1,024 prompt tokens, resets, and then starts the
  timed run. `tools/ref.py gen --warmup 1024` does the same for mlx-vlm (1,024 prompt tokens and 8 generated tokens,
  untimed). llama-server gets one untimed request with the first 1,024 ids and 8 generated tokens. llama-bench runs
  its own untimed warm-up. Exception: the M4 Pro mlx-vlm rows at 2K and 16K had no warm-up.
- **Repetitions**: eryth, mlx-vlm and llama-server are one timed run per row, so their values have no run-to-run
  distribution, and how far a repeat would move them was not measured. llama-bench averages `-r` runs (3, 2 or 1,
  given per machine below) and the row keeps the standard deviation (`stddev_tps` or `prefill_tps_sd`,
  `decode_tps_sd`); the M4 Max 16K decode value has 5.6 tok/s over 2 runs. The engines ran in a fixed order at each
  length (on the M4 Max: mlx-vlm, eryth, llama-bench, llama-server), not alternated.
- **KV cache**: 16-bit for all engines unless a table says otherwise (eryth `--kv 16`, mlx-vlm's default bf16 cache,
  llama.cpp `-ctk f16 -ctv f16`).

### Prompts

A prompt is a file of token ids: one chat-templated user message that asks for an explanation of a source text,
followed by the generation prefix `<|im_start|>assistant\n<think>` (thinking on). The text is cut by a binary search
on its length so that the whole prompt has close to the target number of tokens, which is why the counts are a few
tokens under 2,048, 16,384 and so on. On each machine eryth, mlx-vlm and llama-server read the same id file (one
exception, on the M4 Pro, is noted in its section). llama-bench does not read prompts; it generates its own tokens.

Two tools make the id files:

- `tools/ref.py mkids --model <MLX snapshot> --depth N --out ids_N.txt` (needs mlx-vlm and transformers). The text is
  the Python source of the installed mlx-vlm package: `models/qwen*/*.py`, then `generate/*.py`, sorted by path,
  each file preceded by `# file: <path>`. The request is "Read the following Python source and explain, step by
  step, what the Qwen4 decode path does." The model's own chat template is applied through transformers'
  `apply_chat_template(add_generation_prompt=True)`, which adds the template's default system line
  `Reasoning effort is set to high.`
- `tools/mkids.py --model <MLX snapshot> --depth N --out ids_N.txt TEXT_FILE...` (needs only `tokenizers`). The text
  is the given files, each preceded by `# file: <name>`. The request is "Read the following source and explain, step
  by step, what it does." The template is written out by hand, without a system line.

The prompts behind each table:

| machine, rows | prompt tokens | made with | text | public |
|---|---|---|---|---|
| M4 Max, all rows | 2,044 / 16,380 / 65,535 / 131,071 | `tools/ref.py mkids` | mlx-vlm source at commit ec9a754 | yes |
| M4 Pro eryth 2K and 16K; M5 Max 2K and 16K | 2,045 / 16,381 | `tools/mkids.py` | an earlier development version of eryth's `src/kernels.metal` | no |
| M4 Pro eryth and mlx-vlm 64K | 65,530 | `tools/mkids.py` | earlier development versions of `src/kernels.metal` and `src/engine.mm` | no |
| M4 Pro mlx-vlm 2K and 16K | 2,044 / 16,380 | `tools/ref.py mkids` (inferred from the counts; the files were overwritten later) | mlx-vlm source, commit not recorded | yes, but not pinned |
| M4 Pro 128K; M4 Pro 8-bit KV rows at 64K and above; M5 Max 64K and above | 65,534 to 1,039,996 | `tools/mkids.py` | internal notes and scripts | no |

The SHA-256 of each id file, so a regenerated file can be checked against the one that was used:

| file | tokens | SHA-256 |
|---|---|---|
| M4 Max `ids_2048.txt` | 2,044 | `d7ccc5b9241e99519a6ef6bbfe6eb7909a461607c144b7aecb7bc72c961baf54` |
| M4 Max `ids_16384.txt` | 16,380 | `7d7f757c45af55998580b03f65c9dfc55649dff5a991263f79372520dd7563b8` |
| M4 Max `ids_65536.txt` | 65,535 | `5d51ff17d7935f227bf64d00884beea1452fbf01fccf58e1e7eff7e00f08628d` |
| M4 Max `ids_131072.txt` | 131,071 | `20cafde9329179582d0817a2c5740ea5a690a175c6e807292d13ca639680574d` |
| M4 Pro and M5 Max `ids_2048.txt` | 2,045 | `99168e7efb892e6e5495bc3935e1c31511a0a09d1dd45ed6ae0620d6b5e8ed54` |
| M4 Pro and M5 Max `ids_16384.txt` | 16,381 | `ba8cc8e69f608901824fa62cf9e6b941822718032b3850ce29c162f0e3b364f1` |
| M4 Pro `ids_65536.txt` | 65,530 | `b403067bdc7ca5ad6c6f3bd349d102a4afa41aa0f9586192d61f4567a93d61dd` |
| M4 Pro `ids_131072.txt` | 131,069 | `4c1d0c667f50e7bbd83b6a95e9c17345208018de69c89a27eff0ad1fdb166c2c` |
| M5 Max `corpus_65536.txt` | 65,535 | `c575f927374f08636f608c994b1a24cd7803e04b48b7d8a8027235d26932d723` |
| M5 Max `corpus_262144.txt` | 262,143 | `718362cd0beffb669e0b094be9c6f46e8b1def9b163064d77a7092f5d20c8732` |
| M5 Max `corpus_524288.txt` | 524,286 | `0b4f295674595059aadf17b6fff5e266529005201234457bd9afd214a0416b8a` |
| M5 Max `corpus_1040000.txt` | 1,039,996 | `895702f83367353f51b79db94176f2989a68e1b8214d0e9cef8511dc29187835` |

The M4 Max prompts can be rebuilt exactly: install mlx-vlm at commit ec9a754 and run `tools/ref.py mkids` with the
4-bit snapshot below (the transformers version on that machine was not recorded; 5.27.1 was installed on the other
machines). The other prompts cannot be rebuilt from public text. To rerun those machines, build prompts of the same
lengths from a public text, for example a Project Gutenberg book, with `tools/mkids.py`. That is not what the
published rows used. The speed of this model can depend on the token content, because the router picks experts per
token and the sparse attention indexer picks key blocks per token; how much the M4 Pro and M5 Max numbers would
move with a different text was not measured.

### Machine state and contention

Every row was run through `tools/bench.sh`, which samples the machine every 5 s with `tools/machine_state.py`
(load, memory pressure, swap, GPU utilisation, disk MB/s, thermal warnings and the top processes) and merges a
summary into the row as `machine_state`. A row is marked `"contended": true` when any process other than the
benchmark's own used 20% CPU or more in any sample. The processes are listed in
`machine_state.foreign_procs_cpu_ge20`: macOS services by name, other processes as `other user process`.

- **M4 Max**: the machine was rebooted with no GUI login, the macOS analysers `spotlightknowledged`,
  `mediaanalysisd`, `photoanalysisd` and `cloudphotod` were disabled, and other user jobs were stopped. Before every
  row the driver waited until the 1-minute load was under 1.5 and no process used 20% CPU or more, and it ran a
  contended row again, up to 3 times. Four rows were redone. Every M4 Max number below comes from an uncontended
  row. That driver is now `tools/bench_compare.sh`.
- **M4 Pro and M5 Max**: rows were run one at a time, without the wait and without redoing contended rows.
  Contended values are marked † in the tables, and the notes under each table name the processes.

What `"contended": false` does and does not show: the sampler sees only the 6 busiest processes of each 5 s sample,
never counts `WindowServer` and `kernel_task`, and misses bursts between samples. Other processes' GPU work and disk
I/O that use little CPU are not detected, and the GPU utilisation it records includes the benchmark itself, so an
uncontended row does not establish an idle GPU or disk. Overlapping work that is known from elsewhere is written in
the row's `note`; where that applies to a row the sampler did not mark, its values carry ‡.

An earlier M4 Max pass, in which `spotlightknowledged` used a full CPU core throughout, is also in `results.jsonl`
(rows from 17:13 to 17:53 with `"superseded_by"`); none of its numbers are used here.

### Finding the rows

`results.jsonl` has one JSON object per line. The fields used here are `ts` (local time, UTC-5), `kind` (`eryth`,
`mlx-vlm`, `llama-bench`, `llama-server-ids`, `kv_run`, `kv_compare`, `correctness`), `machine`, `prompt` or
`depth`, `prefill_tps`, `decode_tps`, `tag`, `contended` and `machine_state`. llama-bench rows also keep the command
line (`cmd`) or the settings (`settings`) and llama-bench's own JSON (`llama`). To list one machine's rows:

```
python3 -c 'import json, sys
for r in map(json.loads, open("results.jsonl")):
    if sys.argv[1] in r["machine"]:
        print(r["ts"][11:19], r["kind"], r.get("tag"), r.get("prompt"), r.get("depth"),
              r.get("decode_tps"), r.get("prefill_tps"), "contended" if r.get("contended") else "")' "M4 Max"
```

Paths in the rows (`state_dir`, `tokens_file`, `ref_tokens`, `.scratch/...`) point to disposable files on the machine
that ran them; they are not in this repository and were not kept, so they cannot be used as evidence. The rows
themselves, with their `machine_state` summaries, are the record.

`tools/bench.sh` appends rows to `.scratch/results.jsonl` unless `RESULTS` names another file; adding to the
published `results.jsonl` takes `RESULTS=results.jsonl`. It names processes in `machine_state` by program only, and
replaces a host name in a row's `machine` field with the hardware description; the full per-sample file with
command lines stays in `.scratch/state/`. The published rows predate that and were edited by hand to the same form.

## 2. Machines

| | M4 Pro | M4 Max | M5 Max |
|---|---|---|---|
| computer (model identifier) | MacBook Pro (Mac16,7) | MacBook Pro (Mac16,6) | Mac Studio (Mac17,14) |
| CPU | 14 cores: 10 performance, 4 efficiency | 16 cores: 12 performance, 4 efficiency | 18 cores: 6 super, 12 performance |
| GPU | 20 cores | 40 cores | 40 cores |
| memory | 48 GB | 48 GB | 128 GB |
| rated memory bandwidth | 273 GB/s | 546 GB/s | 614 GB/s |
| macOS | 26.7.3 | 26.6.2 | 27.2 |
| GPU wired limit (`iogpu.wired_limit_mb`) | 40960 | 40960 | 122880 |

The model identifier, core counts, memory, macOS version and wired limit were read from the machines
(`tools/machine_state.py`, `sysctl`, `ioreg`); the M4 Pro and M4 Max values are recorded in the state files of the
runs, the M5 Max core counts and wired limit were read after the runs. The bandwidth figures are Apple's rated
numbers, not measurements. Whether the laptops ran on battery or mains power was not recorded.

## 3. Software and weights

### eryth

The public source is `src/engine.mm` (SHA-1 `c17319f2ce69`) and `src/kernels.metal` (SHA-1 `e17ea31fc20b`),
unchanged since the first commit, 09537a4. The engine had a different internal name before release, and the
benchmarked builds print that name instead of `eryth`. Putting the old name in place of `eryth` in the public
`engine.mm` gives SHA-1 `4e5b6ba9c4fd`, the file some of the runs were built from.

| rows | `engine.mm` | `kernels.metal` | how this is known |
|---|---|---|---|
| M4 Max, all | `aade371d8af7` | `e17ea31fc20b` | recorded in the rows (`engine_src_sha1`, binary SHA-1 `4192c022f1ed`). This `engine.mm` is the public one without support for a quantized tensor whose scales and biases sit in another safetensors shard (needed only for the 8-bit weights), and with the old name. |
| M4 Pro 128K (18:36) | `4e5b6ba9c4fd` | `e17ea31fc20b` | source files on the machine, older than the binary |
| M5 Max, all | not recorded | `e17ea31fc20b` | kernel source embedded in the binary; the binary's strings match the public `engine.mm` |
| M4 Pro 2K, 16K, 64K (15:07 to 15:13) | not recorded | not recorded | built from an earlier working copy; `kernels.metal` changed after these rows (16:43) |

Build: `./build.sh` (clang++ `-std=c++17 -O2` from the Xcode Command Line Tools). The Metal kernels are compiled at
startup with Metal language 3.2 and the safe math mode. The clang version used was not recorded.

### mlx-vlm and MLX

mlx-vlm 0.8.5 from git (github.com/Neywa-Labs/mlx-vlm, formerly Blaizzy/mlx-vlm; GitHub redirects the old name),
on mlx 0.32.5 and mlx-metal 0.32.5, Python 3.12.13.

| rows | mlx-vlm commit | other versions |
|---|---|---|
| M4 Max, all | `ec9a754288d3d6eeca34777c38bc918b497b513b` (main, 2026-12-16) | recorded in the rows' `config` field; transformers and tokenizers not recorded |
| M4 Pro 64K and 128K | `ec9a754288d3d6eeca34777c38bc918b497b513b` | transformers 5.27.1, tokenizers 0.23.3 |
| M4 Pro 2K and 16K (13:03 to 13:05) | not recorded (the rows say 0.8.5 on mlx 0.32.5) | not recorded |
| M5 Max, all | `f1033c4b9046106f46288bf3eefcb86452dba32a` (main, 2026-12-15) | transformers 5.27.1, tokenizers 0.23.3 |

### llama.cpp

| rows | commit | compiler |
|---|---|---|
| M4 Pro and M4 Max | `add4be32f486fccc6fa992d6bb8ea4c70cb37340` (master, 2026-12-16) | not recorded |
| M5 Max | `c4b6890f8ae6051f1e6be32637de1319fc58fb61` (master, 2026-12-16) | AppleClang 21.0.0 |

Build: `cmake -B build -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF && cmake --build build -j`. The CMake caches of the
M4 Pro and M5 Max builds show `LLAMA_CURL=OFF` as the only option given on the command line and these values that
matter: `CMAKE_BUILD_TYPE=Release`, `GGML_METAL=ON`, `GGML_METAL_EMBED_LIBRARY=ON`, `GGML_BLAS=ON` (Apple
Accelerate), `GGML_NATIVE=ON`, `BUILD_SHARED_LIBS=ON`. The M4 Max build tree was removed after the run, so only its
commit is known.

### Weights

| weights | Hugging Face repo, revision | files (bytes, SHA-256) | used for |
|---|---|---|---|
| MLX 4-bit (affine, group 64), 32.2 GB | `mlx-community/Qwen4-35B-A3B-4bit` at `8f55c0174eea7d6ee46ccaefdc1b59b219800209` | 7 safetensors shards | eryth and mlx-vlm, M4 Pro and M4 Max |
| MLX 8-bit (affine, group 64), 59.9 GB | `mlx-community/Qwen4-35B-A3B-8bit` at `b53e4e4ca4baad8b669c019e3d84f5235bbc3f91` | safetensors shards | eryth and mlx-vlm, M5 Max |
| GGUF UD-Q4_K_M, 35.2 GB | `unsloth/Qwen4-35B-A3B-GGUF` at `3260a77d6f04ad2a5b227b1915b6a1d148140fad` | `UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf` (23,664,328,800, `d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433`), `-00002-of-00002.gguf` (11,520,258,240, `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4`) | llama.cpp, M4 Pro and M4 Max |
| GGUF Q8_0, 60.0 GB | same repo and revision | `Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf` (38,232,743,776, `6c05843b3969dfe5cddd363859390cbd3c945442feee71928c03a15ac539ba04`), `-00002-of-00002.gguf` (21,760,487,616, `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e`) | llama.cpp, M5 Max |

The SHA-256 values are the Hugging Face file hashes of that revision; the copies on the benchmark machines have the
same sizes.

## 4. Commands

### Setup

```
git clone https://github.com/druse-ai/eryth && cd eryth && ./build.sh
python3.12 -m venv .venv
.venv/bin/pip install "mlx==0.32.5" \
  "mlx-vlm @ git+https://github.com/Neywa-Labs/mlx-vlm@ec9a754288d3d6eeca34777c38bc918b497b513b"
hf download mlx-community/Qwen4-35B-A3B-4bit --revision 8f55c0174eea7d6ee46ccaefdc1b59b219800209 --local-dir models/mlx-4bit
hf download unsloth/Qwen4-35B-A3B-GGUF --revision 3260a77d6f04ad2a5b227b1915b6a1d148140fad \
  --include "UD-Q4_K_M/*" --local-dir models/gguf
git clone https://github.com/ggml-org/llama.cpp ../llama.cpp
git -C ../llama.cpp checkout add4be32f486fccc6fa992d6bb8ea4c70cb37340
cmake -S ../llama.cpp -B ../llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF
cmake --build ../llama.cpp/build -j --target llama-bench llama-server
sudo sysctl iogpu.wired_limit_mb=40960      # what the 48 GB machines used; 122880 on the 128 GB one
```

For the M5 Max table use `mlx-community/Qwen4-35B-A3B-8bit` at `b53e4e4ca4baad8b669c019e3d84f5235bbc3f91`, the
`Q8_0/*` GGUF files, mlx-vlm `f1033c4b9046106f46288bf3eefcb86452dba32a` and llama.cpp
`c4b6890f8ae6051f1e6be32637de1319fc58fb61`.

### One command for a whole table

```
MLX=models/mlx-4bit PY=.venv/bin/python NSG=4 LLAMA_BIN=../llama.cpp/build/bin \
  GGUF=models/gguf/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf tools/bench_compare.sh
```

`tools/bench_compare.sh` is the M4 Max method: it builds eryth if needed, makes the prompts with `tools/ref.py mkids`
(or `tools/mkids.py` from `TEXT=<file>`), then for each length runs mlx-vlm, eryth, llama-bench and llama-server
with the settings below, each through `tools/bench.sh`, waiting for an idle machine and redoing contended rows. It
writes the rows to `<OUT>/results.jsonl`, the machine description to `<OUT>/host.json` and prints the table
(`tools/bench_table.py`). All settings are environment variables listed at the top of the script (`DEPTHS`, `GEN`,
`NSG`, `KV`, `MB`, `WHAT`, `OUT`, `TEXT`). The mlx-vlm source runs out somewhere above 131,072 tokens; the script
stops with a message if a prompt comes out short, and `TEXT` then has to name a longer text.

The M4 Pro and M5 Max rows were run one at a time with the commands below, not with this script. To repeat them with
it, set `NSG=2` (M4 Pro) or `NSG=8` (M5 Max) and the M5 Max weights, and expect these differences from what was run:
the script redoes contended rows, uses the M4 Max llama-bench flags (`-r 2`/`-r 1`, `-t` = performance cores, the
same as llama-bench's default thread count), sets eryth's `--ctx` to the target length plus 1,152, and gives mlx-vlm
a warm-up.

### eryth

```
build/eryth --model models/mlx-4bit --ids ids_16384.txt --gen 128 --nsg 4 --ctx 17536 --kv 16 --warmup 1024 \
  --quiet --results -
```

It prints `[eryth] prefill N tokens in S s (X tok/s)` and `[eryth] decode 127 tokens in S s: X tok/s` on stderr
(without `--quiet`), and with `--results -` one JSON row on stdout with `prefill_tps` and `decode_tps`.

| machine | `--nsg` | `--ctx` | `--kv` | other flags |
|---|---|---|---|---|
| M4 Pro | 2 (eryth's default on Pro chips) | 32768 at 2K and 16K, 70000 at 64K, 131328 at 128K | 16 | `--gen 128`, `--warmup 1024` (default) |
| M4 Max | 4 (the default on Max chips) | target length + 1,152 (3200, 17536, 66688, 132224) | 16 | same |
| M5 Max | 8 | target length + 4,096; 1048576 at 1M | 16 and 8 | same |

`--nsg` is the number of SIMD groups per threadgroup in the matrix-vector kernels. On the M5 Max it was chosen by a
sweep at 2K (`--nsg 2`, `4`, `8`: 107.97, 107.68 and 108.56 tok/s decode). `--ctx` sets the size of the KV cache
that is allocated. The M5 Max 512K rows came from `tools/kv_compare.py`, which runs `eryth serve` and generates 64
tokens instead of 128:

```
python3 tools/kv_compare.py --kv 16 --nsg 8 --save DIR --model models/mlx-8bit --ids corpus_524288.txt
python3 tools/kv_compare.py --kv 8  --nsg 8 --ref DIR  --model models/mlx-8bit --ids corpus_524288.txt
```

### mlx-vlm

```
.venv/bin/python tools/ref.py gen --model models/mlx-4bit --ids ids_16384.txt --gen 128 --warmup 1024 \
  --out tokens_16384.txt --results -
```

`tools/ref.py gen` loads the model with `mlx_vlm.load` and calls `mlx_vlm.generate.ar.generate_step` with
`temperature=0.0`, `max_tokens=128` and mlx-vlm's default `prefill_step_size` of 2048, on the token ids as given (no
chat template is applied again). It prints one JSON row with `prefill_tps` and `decode_tps`.

| machine | flags and environment |
|---|---|
| M4 Pro 2K, 16K | `tools/ref_speed.sh MODEL 128 ids_2048.txt ids_16384.txt`: each prompt twice, with `MLX_MAX_MB_PER_BUFFER` unset and set to 2048; no warm-up. The table takes the faster value of the two runs for each number (see the M4 Pro notes). |
| M4 Pro 64K, 128K | `WARMUP=1024 tools/ref_speed.sh MODEL 128 ids_65536.txt` (and `ids_131072.txt`); the table uses the run with `MLX_MAX_MB_PER_BUFFER` unset. |
| M4 Max | as above, `MLX_MAX_MB_PER_BUFFER` unset |
| M5 Max | as above with `--bits 8` (a label in the row only), `MLX_MAX_MB_PER_BUFFER` unset |

### llama.cpp: llama-bench

M4 Pro (through `tools/llama_bench.sh`, which adds `-o jsonl` and turns each test into a row):

```
llama-bench -m Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf -fa on -ngl 99 -p 2048,16384,65536 -n 0 -r 3
llama-bench -m Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf -fa on -ngl 99 -p 0 -n 128 -d 2048,16384,65536 -r 3
llama-bench -m Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf -fa on -ngl 99 -p 131072 -n 0 -r 3
llama-bench -m Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf -fa on -ngl 99 -p 0 -n 128 -d 131072 -r 3
```

Defaults in effect, as recorded in the rows: `-b 2048 -ub 512 -ctk f16 -ctv f16 -t 10`.

M4 Max (through `tools/llama_h2h.py bench`; `-r 2` at 2K and 16K, `-r 1` at 64K and 128K):

```
llama-bench -m Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf -fa 1 -r 2 -ngl 99 -b 2048 -ub 512 -ctk f16 -ctv f16 -t 12 -p 16384 -n 0 -o json
llama-bench -m Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf -fa 1 -r 2 -ngl 99 -b 2048 -ub 512 -ctk f16 -ctv f16 -t 12 -p 0 -n 128 -d 16384 -o json
```

M5 Max (through `tools/llama_bench.sh`; `-r 3` at 2K and 16K, `-r 1` at 64K and 256K; defaults `-b 2048 -ub 512
-t 6` as recorded):

```
llama-bench -m Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf -fa on -ngl 99 -ctk f16 -ctv f16 -p 16384 -n 0 -r 3
llama-bench -m Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf -fa on -ngl 99 -ctk f16 -ctv f16 -p 0 -n 128 -d 16384 -r 3
```

The same commands with `-ctk q8_0 -ctv q8_0` were also run on the M5 Max; those rows are in `results.jsonl` and not in
the tables. In llama-bench's text output the `t/s` column of the `pp16384` line is prefill and of the `tg128 @ d16384`
line is decode; in its JSON output the value is `avg_ts`.

### llama.cpp: llama-server on the same prompt ids (M4 Max)

`tools/llama_h2h.py ids` starts the server, waits for `/health`, sends one warm-up request and then one timed request
with the prompt ids:

```
llama-server -m Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf -c 17664 -fa on -np 1 --host 127.0.0.1 --port 8110 \
  --no-webui -t 12 -ngl 99 -b 2048 -ub 512 -ctk f16 -ctv f16
# warm-up: the first 1,024 ids, 8 tokens
curl -s 127.0.0.1:8110/completion -d '{"prompt": [<first 1024 ids>], "n_predict": 8, "temperature": 0, "cache_prompt": false}'
# timed
curl -s 127.0.0.1:8110/completion -d '{"prompt": [<all ids>], "n_predict": 128, "temperature": 0, "top_k": 1,
  "cache_prompt": false, "ignore_eos": true, "return_tokens": true}' | jq .timings
```

`-c` is the prompt length plus 1,152, rounded up to a multiple of 256 (3328, 17664, 66816, 132352). Prefill is
`timings.prompt_per_second`, decode `timings.predicted_per_second`. `cache_prompt: false` keeps the warm-up request
from leaving part of the prompt in the cache.

### Runtime behaviour to know about

- llama.cpp turns flash attention off for this model on Metal even with `-fa on`. llama-server at add4be3 logs
  `resolve_fused_ops: layer 3 is assigned to device MTL0 but Flash Attention over K/V rows is assigned to device CPU
  (usually due to missing support)` and `Flash Attention over K/V rows not supported, set to disabled`. llama-bench
  does not print this and its rows still say `flash_attn: 1`. Whether c4b6890 (M5 Max) does the same was not checked.
- llama-bench uses its own generated tokens, not text, for both the prompt and the context of the decode test. The
  M4 Max llama-server columns show the same engine on the real prompt ids.
- llama-bench's default thread count is the number of performance cores (10 on the M4 Pro, 6 super cores on the
  M5 Max); the M4 Max runs set `-t 12`.
- eryth's `--nsg` default is 2, or 4 on chips whose name contains Max or Ultra.
- `MLX_MAX_MB_PER_BUFFER` changes MLX's command-buffer size; it is unset except in the M4 Pro rows tagged `mb2048`.
- None of the runs use a prefix cache: eryth and mlx-vlm start each timed run from an empty cache, and llama-server
  requests set `cache_prompt: false`.

## 5. Results

All values are tok/s. † marks a value from a contended row (a process outside the benchmark at 20% CPU or more
during it); the processes are named under each table. ‡ marks a row the sampler did not mark contended although
other work is known to have overlapped it (section 1). Row timestamps are 2026-12-16, UTC-5. Every eryth, mlx-vlm and
llama-server value is a single run.

The M4 Max table comes first because it is the only one where eryth, mlx-vlm and llama.cpp (llama-server) read the
same prompt id files, in uncontended rows from one build. llama-bench columns measure a different workload (its own
synthetic tokens; prefill from an empty cache, decode after a context it fills itself) and are kept in separate
columns.

### M4 Max, 4-bit weights

![Decode and prefill tok/s on the M4 Max](perf-m4max.svg)

| prompt | decode, eryth | decode, mlx-vlm | decode, llama-bench | decode, llama-server | prefill, eryth | prefill, mlx-vlm | prefill, llama-bench | prefill, llama-server |
|---|---|---|---|---|---|---|---|---|
| 2K | 125.8 | 75.6 | 70.1 | 69.3 | 1,438 | 1,288 | 1,308 | 1,219 |
| 16K | 124.0 | 64.9 | 56.7 | 61.7 | 1,218 | 1,195 | 925 | 958 |
| 64K | 113.6 | 45.4 | 52.3 | 50.8 | 954 | 905 | 799 | 784 |
| 128K | 109.1 | 31.7 | 47.2 | 45.8 | 899 | 835 | 768 | 738 |

Prompt tokens: eryth, mlx-vlm and llama-server 2,044 / 16,380 / 65,535 / 131,071 (the same id files); llama-bench
2,048 / 16,384 / 65,536 / 131,072 (synthetic). Both llama.cpp columns use the UD-Q4_K_M GGUF. The chart shows
llama-bench.

- No value comes from a contended row. Four runs were contended and redone: llama-bench 2K (`XprotectService` 73%),
  eryth 64K (`launchd` 23%), llama-bench 64K (`launchd` 32%) and mlx-vlm 128K (`searchpartyd` 31%). The contended
  runs stay in `results.jsonl`.
- The llama-bench 16K decode value has a standard deviation of 5.6 tok/s over its 2 runs (`decode_tps_sd`).

<details><summary>Rows behind each value</summary>

| prompt | eryth | mlx-vlm | llama-bench | llama-server |
|---|---|---|---|---|
| 2K | 18:24:09 | 18:23:56 | 18:26:23 | 18:26:51 |
| 16K | 18:28:05 | 18:27:42 | 18:29:29 | 18:29:53 |
| 64K | 18:34:09 | 18:31:31 | 18:42:37 | 18:44:12 |
| 128K | 18:52:37 | 18:50:03 | 19:01:19 | 19:04:23 |

`python3 tools/bench_table.py results.jsonl --machine "M4 Max" --since 2026-12-16T18:19` prints this table from
those rows.

</details>

### M4 Pro, 4-bit weights

![Decode and prefill tok/s by prompt length, eryth vs mlx-vlm and llama.cpp](perf.svg)

| prompt | decode, eryth | decode, mlx-vlm | decode, llama.cpp | prefill, eryth | prefill, mlx-vlm | prefill, llama.cpp |
|---|---|---|---|---|---|---|
| 2K | 79.8 | 57.7 | 43.6 † | 740 | 386 | 693 † |
| 16K | 79.1 | 47.9 | 42.4 † | 674 | 586 | 632 † |
| 64K | 77.1 † | 30.9 † | 38.1 † | 648 † | 619 † | 597 † |
| 128K | 75.0 † | 20.9 † | 33.7 | 625 † | 579 † | 575 † |

Prompt tokens: eryth 2,045 / 16,381 / 65,530 / 131,069; mlx-vlm 2,044 / 16,380 / 65,530 / 131,069; llama-bench
2,048 / 16,384 / 65,536 / 131,072 (synthetic). llama.cpp is llama-bench on the UD-Q4_K_M GGUF.

- At 2K and 16K, mlx-vlm read different prompts from eryth (2,044 and 16,380 tokens from `tools/ref.py mkids`
  against eryth's 2,045 and 16,381 from `tools/mkids.py`) and had no warm-up. Its numbers there are the faster of
  two runs: 2K decode and prefill from the `MLX_MAX_MB_PER_BUFFER=2048` run (default: 57.5 and 346); 16K decode from
  the `=2048` run (default 47.3) and prefill from the default run (`=2048`: 420).
- Contended rows: eryth 64K (`mobileassetd` 32%), eryth 128K (Spotlight metadata server 22%), mlx-vlm 64K (`helpd`
  63%; the run with `MLX_MAX_MB_PER_BUFFER=2048`, uncontended, gave 30.8 and 599), mlx-vlm 128K (`PerfPowerServices`
  104%, `top` 63%, `runningboardd` 38% and others), llama-bench prefill 2K to 64K (one run; Spotlight metadata server
  53%, `log` 44%, a metrics exporter 23%), llama-bench decode 2K to 64K (one run; Spotlight metadata server 123%,
  WeatherWidget 25%), llama-bench prefill 128K (`MTLCompilerService` 100%, `PerfPowerServices` 97% and others).

<details><summary>Rows behind each value</summary>

| prompt | eryth | mlx-vlm decode | mlx-vlm prefill | llama-bench prefill | llama-bench decode |
|---|---|---|---|---|---|
| 2K | 15:07:00 `final` | 13:03:53 `mb2048` | 13:03:53 `mb2048` | 17:48:25 (`pp2048`) | 17:51:14 (`tg128 @ d2048`) |
| 16K | 15:07:38 `final` | 13:05:35 `mb2048` | 13:04:37 `default` | 17:48:25 (`pp16384`) | 17:51:14 (`tg128 @ d16384`) |
| 64K | 15:13:48 `final` | 17:53:26 `default` | 17:53:26 `default` | 17:48:25 (`pp65536`) | 17:51:14 (`tg128 @ d65536`) |
| 128K | 18:36:32 `final` | 19:00:15 `default` | 19:00:15 `default` | 18:52:01 (`pp131072`) | 18:56:06 (`tg128 @ d131072`) |

</details>

The weights are not the same size. MLX 4-bit quantizes every matrix to 4 bits, while the UD-Q4_K_M GGUF keeps the
dense layers and the output head at 8 bits. Counted from the tensor sizes in the file headers (`tools/active_bytes.py`,
`docs/vs-llama.md`), llama.cpp reads about 3.2 GB of weights per token against 1.9 GB for eryth and mlx-vlm. That is
an estimate of logical weight bytes, not measured memory traffic, and how much of the decode gap to llama.cpp it
accounts for was not measured; it is consistent with most of it.

Decode stays flat with depth because attention above 2,048 keys is sparse: the model's own indexer picks 512 blocks
of 4 tokens to attend to. In eryth's per-kernel profile (`build/eryth ... --profile`) the large matrix-vector kernels
run at 200 to 250 GB/s, and a plain GPU read (`build/eryth --model M --bw`) measures 242 GB/s on this machine; the
rest of the time goes to small per-layer kernels. These two measurements are described in `docs/correctness.md` and
are not rows in `results.jsonl`.

#### 8-bit KV cache (M4 Pro)

With `--kv 8` the KV cache takes 13,780 bytes per token instead of 23,680, so the same 48 GB Mac holds 490,496
tokens instead of 285,696 (the `ctx` that `--ctx auto` picks, recorded in the `kv_compare` rows; the 524K row set
`--ctx 528384`).

| prompt tokens | decode, 16-bit KV | decode, 8-bit KV | prefill, 16-bit KV | prefill, 8-bit KV | rows (16-bit, 8-bit) |
|---|---|---|---|---|---|
| 2,045 | 79.5 ‡ | 80.1 ‡ | 739 ‡ | 717 ‡ | 16:49:59, 16:50:18 |
| 16,381 | 79.0 ‡ | 79.4 † | 674 ‡ | 653 † | 16:50:58, 16:51:39 |
| 65,534 | 81.4 † | 81.5 † | 650 † | 635 † | 16:53:34, 16:55:34 |
| 262,142 | 74.4 † | 71.9 † | 578 † | 586 † | 16:13:12, 17:08:29 |
| 524,286 | does not fit | 69.7 † | does not fit | 519 † | 16:38:26 |

The 2K to 64K rows are eryth CLI runs (`--ctx 70000`); the 262K and 524K rows are `tools/kv_compare.py` runs with 64
generated tokens. The 524K row was measured with an earlier 8-bit attention kernel and was not rerun with the
released one; with that earlier kernel the 262K row gave 76.7 decode and 576 prefill (16:21:12). The contended rows
ran next to other jobs on the machine (disk scans, a 21 GB copy, file deletion, Spotlight); each row's `note` and
`machine_state` say which. The rows 16:49:59, 16:50:18 and 16:50:58 (‡) have `"contended": false`, because no
foreign process reached 20% CPU in a sample, but their `note` records overlapping file operations by another job (a
21 GB copy to a network share during the first; `find`/`rm` on the model cache directory during the other two, with
disk throughput peaking at 3.5 GB/s in `machine_state.disk_mb_s_max`). The records are left as measured. Every pair here
is one run of each setting. The 64K and longer prompts here are the internal-notes prompts (section 1).

Teacher-forced over 64 steps against the 16-bit cache, the 8-bit cache picks the same top token at 59, 64, 58 and 59
of 64 positions at 2K, 16K, 64K and 262K, with a mean KL divergence of 0.019, 0.020, 0.043 and 0.021 (`kv_compare`
rows 16:56:33 to 17:08:29). The control, the 16-bit cache with attention's fp32 sums reordered (`QW_KS=32`), gives
0.019 at 2K and 0.011 at 16K (rows 15:55:42 and 15:59:17, both contended): the same at 2K and about half of the 8-bit cache's at
16K. It measures sensitivity to summation order only, and no control was run at 64K or 262K, so the 64K value of
0.043 has nothing to be compared with. One prompt per length.

### M5 Max, 8-bit weights

eryth with the 16-bit and the 8-bit KV cache:

| prompt tokens | decode, 16-bit KV | decode, 8-bit KV | prefill, 16-bit KV | prefill, 8-bit KV |
|---|---|---|---|---|
| 2,045 | 107.9 | 109.2 | 1,598 | 1,591 |
| 16,381 | 108.4 † | 109.7 | 1,482 † | 1,482 |
| 65,535 | 105.8 | 107.0 | 1,444 | 1,451 |
| 262,143 | 96.8 † | 98.0 † | 1,320 † | 1,357 † |
| 524,286 (64 tokens generated) | 87.1 † | 89.8 † | 1,164 † | 1,240 † |
| 1,039,996 | 74.6 † | 78.6 † | 868 † | 1,053 † |

![Decode and prefill tok/s on the M5 Max, 8-bit weights](perf-m5max.svg)

Against mlx-vlm (8-bit MLX weights, the same id files) and llama.cpp (llama-bench, Q8_0 GGUF, synthetic tokens),
16-bit KV for all three:

| prompt | decode, eryth | decode, mlx-vlm | decode, llama.cpp | prefill, eryth | prefill, mlx-vlm | prefill, llama.cpp |
|---|---|---|---|---|---|---|
| 2K | 107.9 | 64.9 | 84.4 | 1,598 | 2,497 | 2,013 † |
| 16K | 108.4 † | 57.6 | 82.5 | 1,482 † | 2,369 | 2,041 |
| 64K | 105.8 | 45.5 | 76.4 | 1,444 | 2,251 | 1,927 |
| 256K | 96.8 † | 24.3 | 59.3 † | 1,320 † | 1,572 | 1,691 † |

Prompt tokens: eryth and mlx-vlm 2,045 / 16,381 / 65,535 / 262,143; llama-bench 2,048 / 16,384 / 65,536 / 262,144.

- mlx-vlm and llama.cpp use the M5 GPU's matrix accelerators (Metal 4 tensor ops) for prefill; eryth's kernels do
  not yet. That is the likely reason eryth prefills slower than both here and faster than both on the M4 chips; it
  was not isolated (no runs with the accelerators disabled).
- The MLX 8-bit weights (59.9 GB) and the Q8_0 GGUF (60.0 GB) are close in size, so here the three engines should
  read about the same weight bytes per token, unlike the 4-bit comparison (not counted per tensor for these files).
- Contended rows: eryth 16K, 16-bit KV (`launchd` 22%); eryth 256K, 16-bit KV (`MTLCompilerService` 29%); eryth 256K,
  8-bit KV (Spotlight metadata server 286% and others); eryth 512K and 1M (Spotlight, `spotlightknowledged`, `routined`
  and others); llama-bench prefill 2K (a metrics exporter, 21%); llama-bench 256K prefill (`PerfPowerServices` 169%
  and others) and decode (Spotlight metadata server 279%). The 256K, 512K and 1M eryth runs were repeated between
  19:52 and 20:48 and were contended again; those rows are also in `results.jsonl`.
- mlx-vlm at 524,286 tokens: 14.6 decode and 1,178 prefill (contended, 20:55:50). llama.cpp was not run above 256K.

<details><summary>Rows behind each value</summary>

| prompt | eryth 16-bit KV | eryth 8-bit KV | mlx-vlm | llama-bench prefill | llama-bench decode |
|---|---|---|---|---|---|
| 2K | 17:59:55 | 18:00:02 | 19:01:28 | 19:06:00 | 19:06:09 |
| 16K | 18:00:18 | 18:00:38 | 19:01:45 | 19:07:08 | 19:07:28 |
| 64K | 18:01:32 | 18:02:25 | 19:02:28 | 19:09:42 | 19:10:22 |
| 256K | 18:05:52 | 18:09:17 | 19:05:29 | 19:17:27 | 19:20:08 |
| 512K | 18:17:01 (`kv_run`) | 18:24:28 (`kv_compare`) | | | |
| 1M | 18:44:40 | 19:01:18 | | | |

</details>

With 8-bit weights eryth picks the same token as mlx-vlm at 119 of 128 teacher-forced steps at 2K (every
disagreement within 0.75 nats) and 124 of 128 at 16K (within 0.375 nats); `correctness` rows 17:55:40 and 17:56:14.

## 6. Correctness summary

The engine follows mlx-vlm's numerics: bf16 rounding at the same points, the same router tie-break and the same
argmax. The three layers compared (0, 2 and 3 of 40) match mlx-vlm to 1.6-1.8e-3 (attention or delta half) and
2.8-3.8e-3 (MoE half) relative L2 on the same input; the other layers, including the PLE layer 1, were not compared
one by one. Token-for-token identity over long generations is not to be expected: in layer 2 on a 498-token prompt,
183 of 498 tokens (37%) had an exact bf16 tie between the 8th and 9th expert, so one rounding difference swaps an
expert. mlx-vlm's own prefill and token-by-token paths differ by 39% at the last layer. Fed the engine's output,
mlx-vlm picks the same token at 125 of 128 steps at 2K and 126 of 128 at 16K, and every disagreement is within 0.25
nats (M4 Pro, one prompt per length, `correctness` rows 13:06:31 and 13:11:31). These comparisons used the build of
13:06; attention's block size and the `hc_pre` split changed later that day (fp32 summation order only) and the
comparison was not rerun. Details in `docs/correctness.md`.
