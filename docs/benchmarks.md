# Benchmarks

Speed of Qwen4-35B-A3B, eryth against mometal, filliptm, mlx-vlm and llama.cpp on the same machine. This page gives
the method, the prompts, the machines, the exact software and weights, the commands, and the results. Every number in
the result tables of section 5 is a row in [`bench/canon-2026-12-17.jsonl`](bench/canon-2026-12-17.jsonl), with its
run id, configuration, clocks and number of attempts. Where something was not recorded, the page says so.

Status, 2026-12-17:

- Every benchmark uses one canonical prompt set, `eryth-prompts-v1` (section 1): public text from pinned URLs,
  tokenized with the model's own tokenizer at a pinned revision, at seven lengths from 2K to 1M tokens, the same token
  ids for every engine on every machine.
- Section 5 has the canonical rerun of 2026-12-17: eryth 0.2.2 and four other engines on an M5 Max, an M4 Max and an
  M4 Pro, each engine in exact configurations and, separately, in its fast (lossy) ones. Sections 2-4 below describe
  the earlier M4 Max run of 2026-12-16 on legacy prompts, whose numbers are superseded; the settings of the rerun
  are in section 5 and in its rows.
- Numbers measured on an M4 Pro and an M5 Max were published here before 2026-12-16 on prompts that are not public
  (earlier development versions of this repository's source files, internal notes); nobody can rebuild them, so they
  were taken out (they remain in the git history). The M4 Pro and M5 Max numbers in section 5 replace them.

1. [Method](#1-method)
2. [Machine](#2-machine)
3. [Software and weights](#3-software-and-weights)
4. [Commands](#4-commands)
5. [Results](#5-results)
6. [Correctness](#6-correctness)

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
  its own untimed warm-up.
- **Repetitions**: eryth, mlx-vlm and llama-server are one timed run per row, so their values have no run-to-run
  distribution, and how far a repeat would move them was not measured. llama-bench averages `-r` runs (2 at 2K and
  16K, 1 at 64K and 128K on the M4 Max) and the row keeps the standard deviation (`prefill_tps_sd`,
  `decode_tps_sd`); the M4 Max 16K decode value has 5.6 tok/s over 2 runs. The engines ran in a fixed order at each
  length (mlx-vlm, eryth, llama-bench, llama-server), not alternated.
- **KV cache**: 16-bit for all engines (eryth `--kv 16`, mlx-vlm's default bf16 cache, llama.cpp `-ctk f16 -ctv f16`).

### The canonical prompt set (`eryth-prompts-v1`)

Every prompt is one chat-templated user message in the model's own template, built from public text that anyone can
download and check:

- **Books**: the first 8 books, by ascending Project Gutenberg number, of the PG-19 test split (Rae et al., 2019),
  from the dataset authors' public bucket with each object's generation pinned in the URL. PG-19 is the standard
  long-document language-modelling set: whole public-domain books published before 1919, unchanged since
  2019-09-16. The 8 books give 909,358 tokens of prose.
- **Code**: 25 standard-library modules of CPython v3.13.1 (commit `067145177975eadd61a0c907d0d177f7b6a5a3de`), from
  GitHub's raw files at that commit, sorted by path. They give 412,336 tokens of Python.
- **Tokenizer**: `tokenizer-compat/tokenizer.json` of `Qwen/Qwen4-35B-A3B` at revision
  `c93e56b88723044caa5fb44d752795e41f7a0cc8` (SHA-256 `acfb8b5f1aef...`, the same file as in the mlx-community 4-bit
  and 8-bit repositories used below).

Why this text: real prose and real code are what this model reads at long context (books and documents, coding
agents working through a repository), and both are needed because the speed of a mixture-of-experts model can depend
on the token content: the router picks experts per token, and the sparse attention indexer picks key blocks per
token. Synthetic or repeated text does not behave like either. Both sources are large enough that even the 1M prompt
repeats nothing, are fixed at a pinned revision, and allow redistribution (public domain books, Apache 2.0 for PG-19,
the PSF License for CPython).

The layout, the same at every length (`tools/prompt_set/sources.json` holds the recipe, URLs and SHA-256 of every
input):

```
<|im_start|>system
Reasoning effort is set to high.<|im_end|>
<|im_start|>user
The text below has two parts: excerpts from public-domain books, then Python source files from the CPython
standard library. Read all of it. Then summarize each book excerpt in a few sentences, and explain what each source
file does and how its main functions work.

# Part 1: books

## Baby Mine by Margaret Mayo (1910). Project Gutenberg ebook 860, PG-19 test set.

<book text ...>

# Part 2: source files

## file: Lib/argparse.py (CPython v3.13.1)

<source ...><|im_end|>
<|im_start|>assistant
<think>
```

(The request is one line in the files.) The system line is what the model's template and Qwen's reference encoder
add by default (reasoning effort high), and the prompt ends in the generation prefix with thinking on. A quarter of
the body tokens come from the code and three quarters from the books, at every length, each cut from the start of
its stream, so every shorter prompt's book part and code part are prefixes of the longer prompts' parts. The cuts
are at token boundaries chosen so that every prompt has exactly its length minus 256 tokens. The 256-token margin
lets 128 generated tokens plus 128 spare (for speculative drafts and engine bookkeeping) fit in a context of exactly
the nominal length, so every engine is given `--ctx L` (or `-c L`) and nothing more; 1,048,576 is the model's native
context. Text preparation: UTF-8, CRLF and CR to LF, runs of three or more newlines in the books to two, each
document stripped of leading and trailing white space.

| length (context) | prompt tokens | of which code | SHA-256 of `ids_<length>.txt` |
|---|---|---|---|
| 2,048 | 1,792 | 425 | `153ca78e76ac3d296beb2769dd70abc80a4f81051a8e67d6e2d786fa48171e87` |
| 16,384 | 16,128 | 4,009 | `d04e961c8bbd0e597ed1d2ef88bbb159335d09a0d60f527984570a9e2d4661dc` |
| 65,536 | 65,280 | 16,297 | `224e81a99b7375d6a1e63cd3cec823ca1f3613e03ed9c25092e79d4d17279be4` |
| 131,072 | 130,816 | 32,681 | `04dea7cde1224df58bc5b4d310ad2460004cd9ff7c3b88dfaddb585cac704b87` |
| 262,144 | 261,888 | 65,449 | `108ccbc621c965115e7d7bee366f09d416ac15864bb6d6a4628969b2219bb319` |
| 524,288 | 524,032 | 130,985 | `9054541a56aedb7068f4d2170971bbcc3222dfcc173ced193709c8803c83aea9` |
| 1,048,576 | 1,048,320 | 262,057 | `859334bb4f4346f187acd120a691fdf266f47e997184e94e73bfde6f9db48cf7` |

"Of which code" counts the code tokens in the cut; the request, headings and template take the remaining few dozen
tokens outside the two cuts. `tools/prompt_set/manifest.json` has these and the SHA-256 of the text files. The
generated files (25 MB for all seven lengths) are not in the repository; they are rebuilt and checked:

```
pip install tokenizers                       # the only dependency of the build
python3 tools/prompts.py build               # fetches the pinned inputs, checks them, builds every length
python3 tools/prompts.py verify --template --official   # optional checks, need jinja2 and tiktoken
```

`build` writes to `.scratch/prompts/eryth-prompts-v1/` (or `--out DIR`, or `PROMPTS_DIR`) and stops if any input
or output differs from the pinned hashes, so a built set is either exactly the published one or nothing. Per length it
writes three files:

| file | what | how an engine gets it |
|---|---|---|
| `ids_<L>.txt` | token ids, space separated | eryth `--ids`; mlx-vlm through `tools/ref.py gen --ids` (no template applied again); llama-server `/completion` with `"prompt": [ids]` (`tools/llama_h2h.py ids`); any server whose OpenAI `/v1/completions` takes a token-id array |
| `prompt_<L>.txt` | the same prompt as text, control tokens written out | a raw-text completion endpoint that parses control tokens; tokenizing it gives `ids_<L>.txt` exactly |
| `user_<L>.txt` | the user message alone | a server that only takes chat messages: send it as the one user message, with no system message and no reasoning-effort setting, and check that the server's `usage.prompt_tokens` equals the prompt tokens above |

Checks run on 2026-12-16 (`tools/prompts.py verify`), all passed at all seven lengths: tokenizing the prompt text
with `tokenizer.json` gives the id file and decoding the ids gives the text back; Qwen's reference tokenizer
(`tiktoken.model` with the split pattern of `tokenization_qwen4.py`, message text encoded without control tokens, as
its chat encoder does) gives the same ids; and the pinned `chat_template.jinja`, rendered for the user message with
the generation prompt, gives exactly the prompt text. Builds with `tokenizers` 0.23.3 and 1.0.0 are identical. The
text contains none of the tokenizer's control-token strings (the build checks this), which is where the compatibility
tokenizer and Qwen's encoder are documented to differ. llama.cpp's own tokenizer has not been checked on the text;
`tools/prompts.py verify --llama-tokenize <llama-tokenize> --gguf <file>` does that, and until it passes for a build,
llama.cpp is fed the id files, never the text. llama-bench cannot read a prompt at all: it is run with `-p N` and
`-d N` at the same token counts N (1,792 and so on) on its own synthetic tokens, and its numbers stay in separate
columns.

`tools/bench.sh` looks up every file given after `--ids` or `--chat-user` in the manifest before it runs a command,
and refuses to run if one is not part of the set, unless `ALLOW_UNPINNED=1`. Every row gets `prompt_set`,
`prompt_length`, `prompt_tokens`, `prompt_sha256` (of the id file) and `prompt_pinned`; rows of commands without a
prompt (llama-bench) say `synthetic (llama-bench)` or `none`.

### Legacy prompts (the M4 Max rows)

The M4 Max rows were made before the canonical set, with `tools/ref.py mkids --model <MLX snapshot> --depth N`. A
prompt is the Python source of mlx-vlm at commit `ec9a754288d3d6eeca34777c38bc918b497b513b` (`models/qwen*/*.py`,
then `generate/*.py`, sorted by path, each file preceded by `# file: <path>`), behind the request "Read the following
Python source and explain, step by step, what the Qwen4 decode path does.", in the model's chat template applied
through transformers' `apply_chat_template(add_generation_prompt=True)` (with the default system line
`Reasoning effort is set to high.`), cut by a binary search on the text length to a little under N tokens.

| file | tokens | SHA-256 |
|---|---|---|
| `ids_2048.txt` | 2,044 | `d7ccc5b9241e99519a6ef6bbfe6eb7909a461607c144b7aecb7bc72c961baf54` |
| `ids_16384.txt` | 16,380 | `7d7f757c45af55998580b03f65c9dfc55649dff5a991263f79372520dd7563b8` |
| `ids_65536.txt` | 65,535 | `5d51ff17d7935f227bf64d00884beea1452fbf01fccf58e1e7eff7e00f08628d` |
| `ids_131072.txt` | 131,071 | `20cafde9329179582d0817a2c5740ea5a690a175c6e807292d13ca639680574d` |

On 2026-12-16 these four files were rebuilt from public files only (the mlx-vlm sources at that commit from GitHub,
`chat_template.jinja` and `tokenizer.json` of the 4-bit snapshot below, the same cut) and all four SHA-256 values
matched. They are public and reproducible, but they differ from the canonical set (one source, a code-only text,
inexact lengths, nothing above 131K), so the M4 Max rows are kept as legacy rows until the rerun on the canonical set.
The rows record the hashes in `prompt_sha256` (added after the run).

### Machine state and contention

See [benchmark-method.md](benchmark-method.md) for the full isolation checklist (GPU locking with `lockf -k`, PID-tree contention, CPU-seconds thresholds, daemon quieting, laptop thermal gating, preflight checks) and the counts of disturbed and redone rows from 2026-12-16 and 2026-12-17.

Every row was run through `tools/bench.sh`, which samples the machine every 5 s with `tools/machine_state.py`
(load, memory pressure, swap, GPU utilisation, disk MB/s, thermal warnings and the top processes) and merges a
summary into the row as `machine_state`. A row is marked `"contended": true` when any process other than the
benchmark's own used 20% CPU or more in any sample. The processes are listed in
`machine_state.foreign_procs_cpu_ge20`: macOS services by name, other processes as `other user process`.
The sampler also records temperatures and power without sudo (CPU/GPU from the SMC, PMU and SSD from IOKit HID, fan
RPM, thermal pressure, SMC system watts, battery or mains, and an optional ambient/wall-watts JSON endpoint set in
`MACHINE_STATE_AMBIENT_URL`); the summary adds min/mean/max of each under `thermal_power` and `energy_j` for tokens
per joule. Rows recorded before this change do not have these keys.

On the M4 Max the machine was rebooted with no GUI login, the macOS analysers `spotlightknowledged`,
`mediaanalysisd`, `photoanalysisd` and `cloudphotod` were disabled, and other user jobs were stopped. Before every
row the driver waited until the 1-minute load was under 1.5 and no process used 20% CPU or more, and it ran a
contended row again, up to 3 times. Four rows were redone. Every M4 Max number below comes from an uncontended row.
That driver is now `tools/bench_compare.sh`.

`tools/bench_compare.sh` now runs every row through `tools/rowguard.py`, inside a GPU lock file shared by all
benchmark jobs on the machine (`GPU_LOCK`, default `~/.cache/gpu.lock`, taken with `lockf -k`), and judges contention
by process id and measured use instead of the 20% ps peak:

- Before a row: memory clean (swap at most 2 GB, normal memory pressure), the GPU idle for 3 s (no utilisation and no
  process gaining GPU time), thermal pressure nominal, and, when `tools/rowguard.conf` sets them, `rest_s` seconds
  since the previous row or the GPU below `gpu_temp_max` C (laptops throttle when rows run back to back; we use
  `{"rest_s": 60, "gpu_temp_max": 60}` on MacBook Pros), and the whole machine quiet over the last 10 s: all other
  processes together under 50% of one core and the system disk under 20 MB/s (a GPU-idle check alone misses a copy
  or a build that is still running when the row starts). If these do not come within 10 minutes the attempt is
  refused, not run.
- During the row: the row's own processes are the command's process tree and group, followed by pid. Any other
  process is foreign CPU when the CPU seconds it used during the row average more than 5% of one core, or exceed 3 s
  in a row shorter than 60 s; foreign GPU when it gains more than 50 ms (and 1% of the row) of GPU time, or opens a
  GPU client during the row and does GPU work or exits before the row ends. System helpers that macOS attributes to
  the row (its "responsible pid", e.g. `MTLCompilerService` compiling the row's shaders) count as the row's own.
- Disk I/O outside the row's tree: per process from `proc_pid_rusage` (bytes read and written, mmap page-ins
  included), foreign above 200 MB over the row or 50 MB/s over any 10 s window. Other users' processes (root daemons)
  cannot be read per process, so the I/O no readable process accounts for (system counters minus every readable
  process, minus swap I/O) gets the same limits, its total allowed 0.5 MB more per second of the row (an idle M5 Max
  moves about 0.09 MB/s of it).
- The row records the evidence per process (`rowguard.cpu_evidence`, `foreign_cpu`, `foreign_gpu_ms`,
  `disk_evidence`, `foreign_disk`, `disk_unattributed`), the machine's CPU and disk before the start (`idle_pre`), the thermal
  state at the start and the worst during the row, and swap and vm_stat deltas around it (`tools/rowannotate.py`).
  `contended` is the pid rule or a start above nominal thermal pressure; the old name-based flag is kept as
  `contended_name_rule`, a record only (ps %CPU is a short-window estimate, and flagged rows for daemons that used
  well under 1% of a core over the row).
- A refused attempt, a failed pre-check and a contended row all count as one of the 3 tries and are retried.
- `pause_during_row` in `tools/rowguard.conf` lists desktop apps under `/Applications` to stop (SIGSTOP) for the
  length of each row, e.g. a chat app that wakes often; they run at least `pause_min_run_s` (20) s between rows and
  are continued on any exit of the guard. A guard killed with SIGKILL cannot continue them: the next guard start
  does, and `python3 tools/rowguard.py --cont-leftovers` does it by hand.

What `"contended": false` does and does not show: the sampler sees only the 6 busiest processes of each 5 s sample,
never counts `WindowServer` and `kernel_task`, and misses bursts between samples. Other processes' GPU work and disk
I/O that use little CPU are not detected, and the GPU utilisation it records includes the benchmark itself, so an
uncontended row does not establish an idle GPU or disk.

An earlier M4 Max pass, in which `spotlightknowledged` used a full CPU core throughout, is also in `results.jsonl`
(rows from 17:13 to 17:53 with `"superseded_by"`); none of its numbers are used here.

### Finding the rows

`results.jsonl` has one JSON object per line. The fields used here are `ts` (local time, UTC-5), `kind` (`eryth`,
`mlx-vlm`, `llama-bench`, `llama-server-ids`), `machine`, `prompt` or `depth`, `prompt_set` and `prompt_sha256`,
`prefill_tps`, `decode_tps`, `tag`, `contended` and `machine_state`. llama-bench rows also keep the settings
(`settings`). To list the rows:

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

## 2. Machine

Sections 2-4 describe the M4 Max run of 2026-12-16 (legacy prompts, superseded). The machines and settings of the
canonical rerun are given in section 5, each machine in full above its results.

| | M4 Max |
|---|---|
| computer (model identifier) | MacBook Pro (Mac16,6) |
| CPU | 16 cores: 12 performance, 4 efficiency |
| GPU | 40 cores |
| memory | 48 GB |
| rated memory bandwidth | 546 GB/s |
| macOS | 26.6.2 |
| GPU wired limit (`iogpu.wired_limit_mb`) | 40960 |

The model identifier, core counts, memory, macOS version and wired limit were read from the machine
(`tools/machine_state.py`, `sysctl`, `ioreg`) and are recorded in the state files of the runs. The bandwidth figure
is Apple's rated number, not a measurement. Whether the laptop ran on battery or mains power was not recorded.

## 3. Software and weights

### eryth

The M4 Max rows below were measured with the engine of the first public release: `src/engine.mm` (SHA-1
`c17319f2ce69`) and `src/kernels.metal` (SHA-1 `e17ea31fc20b`), unchanged from the first commit, 09537a4, until
0.2.0. eryth 0.2.0 changed both files (streaming, tensor-op prefill on M5, decode kernel variants, MTP drafting,
per-chip tuning; `docs/design.md`), and 0.2.1 changed the decode kernels again (bit-identical outputs) and added
DFlash drafting. The rerun on the canonical set records the source hashes of the engine each row ran. The engine
had a different name before release, and the benchmarked build prints that name instead of `eryth`. The M4 Max rows record `engine_src_sha1` `aade371d8af7` for
`engine.mm` and `e17ea31fc20b` for `kernels.metal` (binary SHA-1 `4192c022f1ed`). That `engine.mm` is the public one
with the old name and without support for a quantized tensor whose scales and biases sit in another safetensors
shard (needed only for 8-bit weights).

Build: `./build.sh` (clang++ `-std=c++17 -O2` from the Xcode Command Line Tools). The Metal kernels are compiled at
startup with Metal language 3.2 and the safe math mode. The clang version used was not recorded.

### mlx-vlm and MLX

mlx-vlm 0.8.5 from git (github.com/Neywa-Labs/mlx-vlm, formerly Blaizzy/mlx-vlm; GitHub redirects the old name) at
commit `ec9a754288d3d6eeca34777c38bc918b497b513b` (main, 2026-12-16), on mlx 0.32.5 and mlx-metal 0.32.5, Python
3.12.13. The versions are recorded in the rows' `config` field; the transformers and tokenizers versions were not
recorded.

### llama.cpp

Commit `add4be32f486fccc6fa992d6bb8ea4c70cb37340` (master, 2026-12-16); the compiler was not recorded.

Build: `cmake -B build -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF && cmake --build build -j`. The M4 Max build tree
was removed after the run, so only its commit is known.

### Weights

| weights | Hugging Face repo, revision | files (bytes, SHA-256) |
|---|---|---|
| MLX 4-bit (affine, group 64), 32.2 GB | `mlx-community/Qwen4-35B-A3B-4bit` at `8f55c0174eea7d6ee46ccaefdc1b59b219800209` | 7 safetensors shards |
| GGUF UD-Q4_K_M, 35.2 GB | `unsloth/Qwen4-35B-A3B-GGUF` at `3260a77d6f04ad2a5b227b1915b6a1d148140fad` | `UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf` (23,664,328,800, `d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433`), `-00002-of-00002.gguf` (11,520,258,240, `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4`) |

The SHA-256 values are the Hugging Face file hashes of that revision. MLX 4-bit is used by eryth and mlx-vlm, the
GGUF by llama.cpp.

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
sudo sysctl iogpu.wired_limit_mb=40960      # what the 48 GB machine used
.venv/bin/python tools/prompts.py build     # the canonical prompt set
```

### One command for a whole table

```
MLX=models/mlx-4bit PY=.venv/bin/python NSG=4 LLAMA_BIN=../llama.cpp/build/bin \
  GGUF=models/gguf/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf tools/bench_compare.sh
```

`tools/bench_compare.sh` builds eryth if needed and builds and checks the canonical prompt set, then for each length
runs mlx-vlm, eryth, llama-bench and llama-server with the settings below, each through `tools/bench.sh` under
`tools/rowguard.py` (above), waiting for an idle machine and redoing refused and contended rows. It writes the rows to `<OUT>/results.jsonl`, the machine description to
`<OUT>/host.json` and prints the table (`tools/bench_table.py`). All settings are environment variables listed at the
top of the script (`DEPTHS`, `GEN`, `NSG`, `KV`, `MB`, `WHAT`, `OUT`, `PROMPTS`). `DEPTHS` takes any of the seven
lengths; how many fit depends on the machine's memory.

The published M4 Max rows were made by an earlier version of this script, which differed in three ways: the prompts
were the legacy files above (`tools/ref.py mkids`), eryth's `--ctx` and llama-server's `-c` were the target length
plus 1,152 (rounded up to 256 for llama-server) instead of exactly the length, and llama-bench ran at the round
length (`-p 2048`, `-d 2048`, ...) instead of the prompt's token count. To repeat those rows exactly, put the legacy
id files in a directory and run with `ALLOW_UNPINNED=1 PROMPTS=<dir>`, and expect the other two differences.

### eryth

```
build/eryth --model models/mlx-4bit --ids ids_16384.txt --gen 128 --nsg 4 --ctx 16384 --kv 16 --warmup 1024 \
  --quiet --results -
```

It prints `[eryth] prefill N tokens in S s (X tok/s)` and `[eryth] decode 127 tokens in S s: X tok/s` on stderr, and
one JSON row on stdout with `prefill_tps` and `decode_tps`; `--results FILE` also appends the row to a file. The M4 Max
rows used `--nsg 4` (the default on Max chips), `--kv 16`, and `--ctx` 3200, 17536, 66688 and 132224. `--nsg` is the
number of SIMD groups per threadgroup in the matrix-vector kernels; `--ctx` sets the size of the KV cache that is
allocated.

### mlx-vlm

```
.venv/bin/python tools/ref.py gen --model models/mlx-4bit --ids ids_16384.txt --gen 128 --warmup 1024 \
  --out tokens_16384.txt --results -
```

`tools/ref.py gen` loads the model with `mlx_vlm.load` and calls `mlx_vlm.generate.ar.generate_step` with
`temperature=0.0`, `max_tokens=128` and mlx-vlm's default `prefill_step_size` of 2048, on the token ids as given (no
chat template is applied again). It prints one JSON row with `prefill_tps` and `decode_tps`. The M4 Max rows ran
with `MLX_MAX_MB_PER_BUFFER` unset.

### llama.cpp: llama-bench

Through `tools/llama_h2h.py bench` (`-r 2` at 2K and 16K, `-r 1` at 64K and 128K):

```
llama-bench -m Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf -fa 1 -r 2 -ngl 99 -b 2048 -ub 512 -ctk f16 -ctv f16 -t 12 -p 16384 -n 0 -o json
llama-bench -m Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf -fa 1 -r 2 -ngl 99 -b 2048 -ub 512 -ctk f16 -ctv f16 -t 12 -p 0 -n 128 -d 16384 -o json
```

In llama-bench's text output the `t/s` column of the `pp16384` line is prefill and of the `tg128 @ d16384` line is
decode; in its JSON output the value is `avg_ts`. With the canonical set the script passes the prompt's token count
(`-p 16128`, `-d 16128`).

### llama.cpp: llama-server on the same prompt ids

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

On the M4 Max `-c` was the prompt length plus 1,152, rounded up to a multiple of 256 (3328, 17664, 66816, 132352);
with the canonical set it is the nominal length (`--ctx`). Prefill is `timings.prompt_per_second`, decode
`timings.predicted_per_second`. `cache_prompt: false` keeps the warm-up request from leaving part of the prompt in
the cache.

### Runtime behaviour to know about

- llama.cpp turns flash attention off for this model on Metal even with `-fa on`. llama-server at add4be3 logs
  `resolve_fused_ops: layer 3 is assigned to device MTL0 but Flash Attention over K/V rows is assigned to device CPU
  (usually due to missing support)` and `Flash Attention over K/V rows not supported, set to disabled`. llama-bench
  does not print this and its rows still say `flash_attn: 1`.
- llama-bench uses its own generated tokens, not text, for both the prompt and the context of the decode test. The
  llama-server columns show the same engine on the real prompt ids.
- llama-bench's default thread count is the number of performance cores; the M4 Max runs set `-t 12`, the same.
- eryth's `--nsg` default is 2, or 4 on chips whose name contains Max or Ultra.
- `MLX_MAX_MB_PER_BUFFER` changes MLX's command-buffer size; it is unset in the M4 Max rows.
- None of the runs use a prefix cache: eryth and mlx-vlm start each timed run from an empty cache, and llama-server
  requests set `cache_prompt: false`.

## 5. Results

The canonical rerun, 2026-12-17. Every row ran under one GPU lock per machine with the machine sampled throughout
(section 1, "Machine state and contention"). From 13:25 the rows ran under `tools/rowguard.py` (contention judged by
process id; from 15:15 a nominal thermal state at the start, with 60 s rest between rows on the M4 Max; from about
19:05 CPU and disk quiet before the start and foreign disk I/O flagged); earlier rows were judged afterwards by the
same process-id rule from their machine-state samples. A contended attempt was retried. Settings of the other
engines:

- **mometal** (d757431) and **filliptm** (`qwen4-metal4`, 76923b3), through their own HTTP servers. Exact:
  `--kv-bits 16 --invariant --ane-models off --no-dflash --no-pld` (mometal; its own "same math" tier) and
  `--kv-bits 16 --ane-models off --no-dflash --mtp off --no-pld` (filliptm). Fast: each project's recommended launch
  (8-bit KV and DFlash 2 with the RadixArk drafter; mometal's default FastLmHead and ANE paths), and exact flags plus
  DFlash. Their `bench` CLIs ran the same prompt text (their tokenizers give exactly the canonical ids at every
  length).
- **llama.cpp** (add4be3 on the MacBook Pros, c4b6890 on the Mac Studio): `llama-server -fa on -ngl 99 -b 2048 -ub 512
  -ctk f16 -ctv f16 -np 1 -c <length>`, `-t` = performance cores, fed the canonical ids, timed on the client;
  drafted modes with unsloth's MTP and DFlash 2 GGUFs (`--spec-type draft-mtp --spec-draft-n-max 2`,
  `--spec-type draft-dflash2 --spec-draft-n-max 7`). llama-bench on its synthetic tokens at the same token counts.
- **mlx-vlm** 0.8.5 (ec9a754): `generate_step` as in section 4, and its MTP drafter (made by mlx-vlm's
  own `convert --mtp` splitter from Qwen/Qwen4-35B-A3B; draft block 2 and 3, the faster one per cell). mlx-vlm
  0.8.5 refuses the causal DFlash 2 drafter, so it has no DFlash rows.
- **Losslessness** is measured: the greedy streams of every drafted configuration (256 tokens at 2K-64K; eryth also
  128 tokens at every length it ran) were compared with the same engine's plain greedy streams on the same machine.
  A drafted configuration counts as lossless only if every stream is identical; a drafted configuration of mometal or filliptm whose plain
  streams were not yet compared on a machine is left out of that machine's tables.

<!-- canon:results -->
All values are tok/s, 2026-12-17 (UTC-5), Qwen4-35B-A3B, greedy, 128 tokens, canonical prompts `eryth-prompts-v1`. eryth is 0.2.2 (0e552c9). Every value is one row of [`bench/canon-2026-12-17.jsonl`](bench/canon-2026-12-17.jsonl) (run id, config, clocks, attempts); `tools/canon_publish.py` makes the tables and charts from it.

How to read the tables:

- **Classes.** Exact: 16-bit KV (bf16 for mlx-vlm, f16 for llama.cpp), full lm_head, no approximate path, no drafting. Measured lossless: an exact target plus a drafter, where every recorded stream of the configuration (every length it ran, 128 tokens, and 256 tokens where run) is token-identical to the same engine's plain greedy stream. Lossy: everything else, including drafted modes whose stream differs from their own greedy stream anywhere. Classes follow measurement, not the vendor's claim.
- **Tables.** Two comparisons, never mixed. Plain decode: eryth `--exact-plain` and each other engine's exact configurations with no drafting. Fastest decode with drafting: the eryth 0.2.2 default (drafts with the drafter it picks: MTP at 4 bits, DFlash at 8 bits) and, per engine and length, the fastest drafted configuration, lossy or not, with how its greedy stream compares to the same engine's plain greedy stream. Each JSONL row is the last clean attempt of one configuration at one length (with †, the last attempt); where several configurations fill one cell, the cell takes the clean one with the highest decode. mometal d757431 and filliptm 76923b3 run through their HTTP servers (drafted rows also through their bench CLIs); llama.cpp is llama-server on the canonical ids; mlx-vlm 0.8.5 is `generate_step` (and its MTP drafter in the drafted table).
- **Clocks.** eryth: engine wall clock (prefill ends with the first token; decode is (N-1)/t after it). mometal, filliptm and llama-server: client wall clock over the HTTP stream (prefill = prompt / time to the first streamed token, so it includes HTTP; decode between the first and last streamed token). mlx-vlm: Python wall clock around the generator. llama-bench (‡): its own internal rate on synthetic tokens, separate runs. filliptm's bench CLI prints GPU time for prefill, so those values are marked "GPU time" and are not wall clock.
- **Marks.** † = no attempt of the cell passed the contention check (foreign process by pid, foreign GPU or disk work, or a start above nominal thermal pressure); the value is from the last attempt. Empty = not measured (the competitors ran 2K-64K; their 128K and longer rows exist only where listed).
- **Weights.** eryth, mometal, filliptm and mlx-vlm read the same MLX 4-bit files. llama.cpp reads GGUF: Q4_0 (32.17 GB, 4.56 bits/weight, the closest in size) and unsloth UD-Q4_K_M (35.18 GB, 4.99).

### M4 Max, 4-bit weights

MacBook Pro (Mac16,6), Apple M4 Max (16-core CPU: 12 performance, 4 efficiency; 40-core GPU), 48 GB, 546 GB/s rated, macOS 26.6.2, iogpu.wired_limit_mb 40960.

![Decode and prefill tok/s on the M4 Max](perf-m4max.svg)

Plain decode (no drafting; 16-bit KV, full lm_head), decode tok/s:

| engine | 2K | 16K | 64K | 128K | 256K |
|---|---|---|---|---|---|
| eryth --exact-plain | 166.6 | 156.5 | 149.6 | 140.8 | 117.5 |
| mometal | 159.0 | 156.5 | 150.4 |  |  |
| filliptm | 163.5 | 160.9 | 151.1 |  |  |
| llama.cpp Q4_0 | 82.5 | 78.1 | 68.6 |  |  |
| mlx-vlm | 80.0 | 64.9 | 46.4 | 33.4 | 17.5 |
| llama.cpp UD-Q4_K_M | 70.0 | 65.4 | 59.5 | 45.3 | 37.4 |
| llama-bench Q4_0 ‡ | 83.1 | 77.6 | 62.8 |  |  |

Prefill tok/s, same cells (prefill and decode of a cell come from the same attempt):

| engine | 2K | 16K | 64K | 128K | 256K |
|---|---|---|---|---|---|
| eryth --exact-plain | 1,433 | 1,312 | 1,125 | 1,100 | 926.8 |
| mometal | 1,522 | 1,539 | 1,408 |  |  |
| filliptm | 1,905 | 1,890 | 1,635 |  |  |
| llama.cpp Q4_0 | 1,216 | 1,139 | 979.1 |  |  |
| mlx-vlm | 1,187 | 1,058 | 972.6 | 967.7 | 724.5 |
| llama.cpp UD-Q4_K_M | 1,164 | 1,086 | 929.0 | 888.2 | 802.3 |
| llama-bench Q4_0 ‡ | 1,258 | 1,049 | 983.6 |  |  |

At 4 bits eryth's default decodes 15-26% faster than `--exact-plain` here (5 lengths), with identical output; its prefill differs by -5.0% to -1.3%.

Fastest decode with drafting, decode tok/s. Per engine, each drafted configuration that is the engine's fastest at one length or more, lossy or not:

| engine, drafting | 2K | 16K | 64K | 128K | 256K | greedy output vs the engine's plain greedy |
|---|---|---|---|---|---|---|
| eryth speculative exact (MTP) | 199.4 | 179.4 | 188.8 | 175.6 | 138.9 | identical in 10 checks (2K-256K, 128 and 256 tokens) |
| mometal, DFlash | 256.5 | 208.3 | 194.1 |  |  | diverges at token 88 of 256 (64K); 3 of 3 streams differ |
| mometal, DFlash + PLD; 8-bit KV, approximate lm_head, ANE prefill | 255.2 | 221.5 | 196.0 |  |  | diverges at token 56 of 254 (16K); 2 of 2 streams differ |
| filliptm, DFlash | 253.3 | 218.9 | 195.8 |  |  | diverges at token 89 of 256 (64K); 3 of 3 streams differ |
| filliptm, DFlash + PLD; 8-bit KV | 246.6 | 206.7 | 232.6 |  |  | not compared |
| llama.cpp UD-Q4_K_M, MTP | 93.5 | 77.7 | 70.0 |  |  | diverges at token 177 of 256 (16K); 1 of 5 streams differ |
| mlx-vlm, MTP | 81.9 | 62.0 | 43.2 |  |  | identical in 5 checks (2K-64K, 128 and 256 tokens) |

Lossy configurations (never equal to an exact number: 8-bit KV, approximate lm_head or ANE paths, or drafting whose output differs from the engine's own greedy decoding). Per engine and length the fastest lossy configuration measured, decode tok/s with the configuration in brackets:

| prompt | mometal decode | mometal prefill | filliptm decode | filliptm prefill | llama.cpp decode | llama.cpp prefill |
|---|---|---|---|---|---|---|
| 2K | 256.5 [1] | 1,578 | 253.3 [3] | 1,913 | 93.5 [5] | 1,131 |
| 16K | 221.5 [2] | 2,273 | 218.9 [3] | 1,875 | 77.7 [5] | 1,003 |
| 64K | 196.0 [2] | 2,077 | 232.6 [4] | 1,500 | 70.0 [5] | 882.1 |

1. mometal server, KV16, DFlash (`--kv-bits 16 --invariant --ane-models off --no-pld --dflash dflash2`): output differs from its own greedy at token 88 of 256 at 64K
2. mometal server, KV8 (default), DFlash + PLD (`--ane-unaligned --dflash dflash2`): output differs from its own greedy at token 56 of 254 at 16K
3. filliptm server, KV16, DFlash (`--kv-bits 16 --ane-models off --mtp off --no-pld --dflash dflash2`): output differs from its own greedy at token 89 of 256 at 64K
4. filliptm server, KV8, DFlash + PLD (`--no-keep-warm --ane-models off --kv-bits 8 --dflash dflash2 env MOMETAL_DISABLE_METAL4=1`): lossy defaults on: 8-bit KV
5. llama.cpp server, KV f16, MTP: output differs from its own greedy at token 177 of 256 at 16K

<details><summary>Rows behind each value</summary>

| column | prompt | run id | config | prefill clock / decode clock | attempts |
|---|---|---|---|---|---|
| eryth --exact-plain | 2K | `20261217-214045-eryth022-plain-2048` | eryth CLI, W4, KV 16, plain | engine host wall (mach time around the GPU-synced prefill, ends with the first token) / engine host wall over the decode loop, (N-1)/t after the first token | 2 |
| eryth --exact-plain | 16K | `20261217-214323-eryth022-plain-16384` | eryth CLI, W4, KV 16, plain | engine host wall (mach time around the GPU-synced prefill, ends with the first token) / engine host wall over the decode loop, (N-1)/t after the first token | 2 |
| eryth --exact-plain | 64K | `20261217-204656-eryth022-plain-65536` | eryth CLI, W4, KV 16, plain | engine host wall (mach time around the GPU-synced prefill, ends with the first token) / engine host wall over the decode loop, (N-1)/t after the first token | 1 |
| eryth --exact-plain | 128K | `20261217-205129-eryth022-plain-131072` | eryth CLI, W4, KV 16, plain | engine host wall (mach time around the GPU-synced prefill, ends with the first token) / engine host wall over the decode loop, (N-1)/t after the first token | 1 |
| eryth --exact-plain | 256K | `20261217-205810-eryth022-plain-262144` | eryth CLI, W4, KV 16, plain | engine host wall (mach time around the GPU-synced prefill, ends with the first token) / engine host wall over the decode loop, (N-1)/t after the first token | 1 |
| eryth speculative exact (drafted) | 2K | `20261217-214204-eryth022-default-2048` | eryth CLI, W4, KV 16, rule:mtp1 | engine host wall (mach time around the GPU-synced prefill, ends with the first token) / engine host wall over the decode loop, (N-1)/t after the first token | 2 |
| eryth speculative exact (drafted) | 16K | `20261217-214458-eryth022-default-16384` | eryth CLI, W4, KV 16, rule:mtp1 | engine host wall (mach time around the GPU-synced prefill, ends with the first token) / engine host wall over the decode loop, (N-1)/t after the first token | 2 |
| eryth speculative exact (drafted) | 64K | `20261217-204913-eryth022-default-65536` | eryth CLI, W4, KV 16, rule:mtp1 | engine host wall (mach time around the GPU-synced prefill, ends with the first token) / engine host wall over the decode loop, (N-1)/t after the first token | 1 |
| eryth speculative exact (drafted) | 128K | `20261217-205445-eryth022-default-131072` | eryth CLI, W4, KV 16, rule:mtp1 | engine host wall (mach time around the GPU-synced prefill, ends with the first token) / engine host wall over the decode loop, (N-1)/t after the first token | 1 |
| eryth speculative exact (drafted) | 256K | `20261217-210411-eryth022-default-262144` | eryth CLI, W4, KV 16, rule:mtp1 | engine host wall (mach time around the GPU-synced prefill, ends with the first token) / engine host wall over the decode loop, (N-1)/t after the first token | 1 |
| filliptm | 2K | `20261217-115229-filliptm-plain-2048` | filliptm-qwen4-metal4 HTTP server (race_client), W4, KV 16, plain, `--no-keep-warm --ane-models off --kv-bits 16 --no-dflash --mtp off --no-pld env MOMETAL_DISABLE_METAL4=1` | client wall (time.time from request send to the first non-empty SSE text; prompt / TTFT) / client wall between the first and last SSE text, (usage - 1) / t; server-logged rate kept as server_decode_tps | 1 |
| filliptm | 16K | `20261217-161730-filliptm-exact-16384` | filliptm-qwen4-metal4 HTTP server (race_client), W4, KV 16, plain, `--kv-bits 16 --ane-models off --mtp off --no-pld --no-dflash` | client wall (time.time from request send to the first non-empty SSE text; prompt / TTFT) / client wall between the first and last SSE text, (usage - 1) / t; server-logged rate kept as server_decode_tps | 3 |
| filliptm | 64K | `20261217-174722-filliptm-plain-65536` | filliptm-qwen4-metal4 HTTP server (race_client), W4, KV 16, plain, `--no-keep-warm --ane-models off --kv-bits 16 --no-dflash --mtp off --no-pld env MOMETAL_DISABLE_METAL4=1` | client wall (time.time from request send to the first non-empty SSE text; prompt / TTFT) / client wall between the first and last SSE text, (usage - 1) / t; server-logged rate kept as server_decode_tps | 2 |
| filliptm (drafted) | 2K | `20261217-115244-filliptm-df-2048` | filliptm-qwen4-metal4 HTTP server (race_client), W4, KV 8, dflash+pld, `--no-keep-warm --ane-models off --kv-bits 8 --dflash dflash2 env MOMETAL_DISABLE_METAL4=1` | client wall (time.time from request send to the first non-empty SSE text; prompt / TTFT) / client wall between the first and last SSE text, (usage - 1) / t; server-logged rate kept as server_decode_tps | 1 |
| filliptm (drafted) | 2K | `20261217-161011-filliptm-exact-df-2048` | filliptm-qwen4-metal4 HTTP server (race_client), W4, KV 16, dflash, `--kv-bits 16 --ane-models off --mtp off --no-pld --dflash dflash2` | client wall (time.time from request send to the first non-empty SSE text; prompt / TTFT) / client wall between the first and last SSE text, (usage - 1) / t; server-logged rate kept as server_decode_tps | 1 |
| filliptm (drafted) | 16K | `20261217-115454-filliptm-df-16384` | filliptm-qwen4-metal4 HTTP server (race_client), W4, KV 8, dflash+pld, `--no-keep-warm --ane-models off --kv-bits 8 --dflash dflash2 env MOMETAL_DISABLE_METAL4=1` | client wall (time.time from request send to the first non-empty SSE text; prompt / TTFT) / client wall between the first and last SSE text, (usage - 1) / t; server-logged rate kept as server_decode_tps | 1 |
| filliptm (drafted) | 16K | `20261217-161849-filliptm-exact-df-16384` | filliptm-qwen4-metal4 HTTP server (race_client), W4, KV 16, dflash, `--kv-bits 16 --ane-models off --mtp off --no-pld --dflash dflash2` | client wall (time.time from request send to the first non-empty SSE text; prompt / TTFT) / client wall between the first and last SSE text, (usage - 1) / t; server-logged rate kept as server_decode_tps | 1 |
| filliptm (drafted) | 64K | `20261217-120028-filliptm-df-65536` | filliptm-qwen4-metal4 HTTP server (race_client), W4, KV 8, dflash+pld, `--no-keep-warm --ane-models off --kv-bits 8 --dflash dflash2 env MOMETAL_DISABLE_METAL4=1` | client wall (time.time from request send to the first non-empty SSE text; prompt / TTFT) / client wall between the first and last SSE text, (usage - 1) / t; server-logged rate kept as server_decode_tps | 2 |
| filliptm (drafted) | 64K | `20261217-162811-filliptm-exact-df-65536` | filliptm-qwen4-metal4 HTTP server (race_client), W4, KV 16, dflash, `--kv-bits 16 --ane-models off --mtp off --no-pld --dflash dflash2` | client wall (time.time from request send to the first non-empty SSE text; prompt / TTFT) / client wall between the first and last SSE text, (usage - 1) / t; server-logged rate kept as server_decode_tps | 1 |
| llama-bench Q4_0 ‡ | 2K | `20261217-153405-llamabench-q40-2048` | llama-bench (synthetic), Q4_0, KV f16, plain, `{"backends": "MTL,BLAS", "fa": 1, "n_batch": 2048, "n_ubatch": 512, "ngl": 99, "threads": 12, "type_k": "f16", "type_v": "f16"}` | llama-bench internal (separate -p run, synthetic tokens, avg_ts) / llama-bench internal (separate -n run at depth, avg_ts) | 2 |
| llama-bench Q4_0 ‡ | 16K | `20261217-153658-llamabench-q40-16384` | llama-bench (synthetic), Q4_0, KV f16, plain, `{"backends": "MTL,BLAS", "fa": 1, "n_batch": 2048, "n_ubatch": 512, "ngl": 99, "threads": 12, "type_k": "f16", "type_v": "f16"}` | llama-bench internal (separate -p run, synthetic tokens, avg_ts) / llama-bench internal (separate -n run at depth, avg_ts) | 1 |
| llama-bench Q4_0 ‡ | 64K | `20261217-213249-llamabench-q40-65536` | llama-bench (synthetic), Q4_0, KV f16, plain, `{"backends": "MTL,BLAS", "fa": 1, "n_batch": 2048, "n_ubatch": 512, "ngl": 99, "threads": 12, "type_k": "f16", "type_v": "f16"}` | llama-bench internal (separate -p run, synthetic tokens, avg_ts) / llama-bench internal (separate -n run at depth, avg_ts) | 4 |
| llama.cpp Q4_0 | 2K | `20261217-202443-llamarc-q40-2048` | llama-server HTTP (race_client, client clock), Q4_0, KV f16, plain, `{"cache_prompt": false, "fa": "on", "ignore_eos": true, "kv": "f16", "n_batch": 2048, "n_ubatch": 512, "ngl": 99, "slots": 1, "temperature": 0}` | client wall (race_client.py: request send to the first streamed token; prompt / TTFT); llama-server's own rate kept as server_prefill_tps / client wall between the first and last streamed token, (usage - 1) / t; llama-server's own rate kept as server_decode_tps | 1 |
| llama.cpp Q4_0 | 16K | `20261217-202615-llamarc-q40-16384` | llama-server HTTP (race_client, client clock), Q4_0, KV f16, plain, `{"cache_prompt": false, "fa": "on", "ignore_eos": true, "kv": "f16", "n_batch": 2048, "n_ubatch": 512, "ngl": 99, "slots": 1, "temperature": 0}` | client wall (race_client.py: request send to the first streamed token; prompt / TTFT); llama-server's own rate kept as server_prefill_tps / client wall between the first and last streamed token, (usage - 1) / t; llama-server's own rate kept as server_decode_tps | 1 |
| llama.cpp Q4_0 | 64K | `20261217-202749-llamarc-q40-65536` | llama-server HTTP (race_client, client clock), Q4_0, KV f16, plain, `{"cache_prompt": false, "fa": "on", "ignore_eos": true, "kv": "f16", "n_batch": 2048, "n_ubatch": 512, "ngl": 99, "slots": 1, "temperature": 0}` | client wall (race_client.py: request send to the first streamed token; prompt / TTFT); llama-server's own rate kept as server_prefill_tps / client wall between the first and last streamed token, (usage - 1) / t; llama-server's own rate kept as server_decode_tps | 1 |
| llama.cpp UD-Q4_K_M | 2K | `20261217-200003-llamarc-plain-2048` | llama-server HTTP (race_client, client clock), UD-Q4_K_M, KV f16, plain, `{"cache_prompt": false, "fa": "on", "ignore_eos": true, "kv": "f16", "n_batch": 2048, "n_ubatch": 512, "ngl": 99, "slots": 1, "temperature": 0}` | client wall (race_client.py: request send to the first streamed token; prompt / TTFT); llama-server's own rate kept as server_prefill_tps / client wall between the first and last streamed token, (usage - 1) / t; llama-server's own rate kept as server_decode_tps | 1 |
| llama.cpp UD-Q4_K_M | 16K | `20261217-200359-llamarc-plain-16384` | llama-server HTTP (race_client, client clock), UD-Q4_K_M, KV f16, plain, `{"cache_prompt": false, "fa": "on", "ignore_eos": true, "kv": "f16", "n_batch": 2048, "n_ubatch": 512, "ngl": 99, "slots": 1, "temperature": 0}` | client wall (race_client.py: request send to the first streamed token; prompt / TTFT); llama-server's own rate kept as server_prefill_tps / client wall between the first and last streamed token, (usage - 1) / t; llama-server's own rate kept as server_decode_tps | 1 |
| llama.cpp UD-Q4_K_M | 64K | `20261217-200838-llamarc-plain-65536` | llama-server HTTP (race_client, client clock), UD-Q4_K_M, KV f16, plain, `{"cache_prompt": false, "fa": "on", "ignore_eos": true, "kv": "f16", "n_batch": 2048, "n_ubatch": 512, "ngl": 99, "slots": 1, "temperature": 0}` | client wall (race_client.py: request send to the first streamed token; prompt / TTFT); llama-server's own rate kept as server_prefill_tps / client wall between the first and last streamed token, (usage - 1) / t; llama-server's own rate kept as server_decode_tps | 1 |
| llama.cpp UD-Q4_K_M | 128K | `20261217-203019-llamarc-plain-131072` | llama-server HTTP (race_client, client clock), UD-Q4_K_M, KV f16, plain, `{"cache_prompt": false, "fa": "on", "ignore_eos": true, "kv": "f16", "n_batch": 2048, "n_ubatch": 512, "ngl": 99, "slots": 1, "temperature": 0}` | client wall (race_client.py: request send to the first streamed token; prompt / TTFT); llama-server's own rate kept as server_prefill_tps / client wall between the first and last streamed token, (usage - 1) / t; llama-server's own rate kept as server_decode_tps | 1 |
| llama.cpp UD-Q4_K_M | 256K | `20261217-203427-llamarc-plain-262144` | llama-server HTTP (race_client, client clock), UD-Q4_K_M, KV f16, plain, `{"cache_prompt": false, "fa": "on", "ignore_eos": true, "kv": "f16", "n_batch": 2048, "n_ubatch": 512, "ngl": 99, "slots": 1, "temperature": 0}` | client wall (race_client.py: request send to the first streamed token; prompt / TTFT); llama-server's own rate kept as server_prefill_tps / client wall between the first and last streamed token, (usage - 1) / t; llama-server's own rate kept as server_decode_tps | 1 |
| llama.cpp UD-Q4_K_M (drafted) | 2K | `20261217-200122-llamarc-mtp-2048` | llama-server HTTP (race_client, client clock), UD-Q4_K_M, KV f16, draft-mtp, `{"cache_prompt": false, "fa": "on", "ignore_eos": true, "kv": "f16", "n_batch": 2048, "n_ubatch": 512, "ngl": 99, "slots": 1, "temperature": 0} -md mtp-Qwen4-35B-A3B-Q8_0.gguf --spec-type draft-mtp --spec-draft-n-max 2` | client wall (race_client.py: request send to the first streamed token; prompt / TTFT); llama-server's own rate kept as server_prefill_tps / client wall between the first and last streamed token, (usage - 1) / t; llama-server's own rate kept as server_decode_tps | 1 |
| llama.cpp UD-Q4_K_M (drafted) | 16K | `20261217-200532-llamarc-mtp-16384` | llama-server HTTP (race_client, client clock), UD-Q4_K_M, KV f16, draft-mtp, `{"cache_prompt": false, "fa": "on", "ignore_eos": true, "kv": "f16", "n_batch": 2048, "n_ubatch": 512, "ngl": 99, "slots": 1, "temperature": 0} -md mtp-Qwen4-35B-A3B-Q8_0.gguf --spec-type draft-mtp --spec-draft-n-max 2` | client wall (race_client.py: request send to the first streamed token; prompt / TTFT); llama-server's own rate kept as server_prefill_tps / client wall between the first and last streamed token, (usage - 1) / t; llama-server's own rate kept as server_decode_tps | 1 |
| llama.cpp UD-Q4_K_M (drafted) | 64K | `20261217-201103-llamarc-mtp-65536` | llama-server HTTP (race_client, client clock), UD-Q4_K_M, KV f16, draft-mtp, `{"cache_prompt": false, "fa": "on", "ignore_eos": true, "kv": "f16", "n_batch": 2048, "n_ubatch": 512, "ngl": 99, "slots": 1, "temperature": 0} -md mtp-Qwen4-35B-A3B-Q8_0.gguf --spec-type draft-mtp --spec-draft-n-max 2` | client wall (race_client.py: request send to the first streamed token; prompt / TTFT); llama-server's own rate kept as server_prefill_tps / client wall between the first and last streamed token, (usage - 1) / t; llama-server's own rate kept as server_decode_tps | 1 |
| mlx-vlm | 2K | `20261217-090017-mlxvlm-2048` | mlx-vlm Python (ref.py), W4, KV bf16, plain, `prefill_step 2048` | Python perf_counter wall (tools/ref.py: input array built before t0, ends at the first yielded token) / Python perf_counter wall over the yielded tokens, (N-1)/(t_last - t_first) | 1 |
| mlx-vlm | 16K | `20261217-090231-mlxvlm-16384` | mlx-vlm Python (ref.py), W4, KV bf16, plain, `prefill_step 2048` | Python perf_counter wall (tools/ref.py: input array built before t0, ends at the first yielded token) / Python perf_counter wall over the yielded tokens, (N-1)/(t_last - t_first) | 1 |
| mlx-vlm | 64K | `20261217-151246-mlxvlm-nodraft-65536` | mlx-vlm Python (mlxspec.py), W4, KV bf16, plain, `no draft` | Python perf_counter wall (array built before t0; ends at the first yielded token) / Python perf_counter wall over the yielded tokens ((N-1)/(t_last-t_first)) | 3 |
| mlx-vlm | 128K | `20261217-181701-mlxvlm-131072` | mlx-vlm Python (ref.py), W4, KV bf16, plain, `prefill_step 2048` | Python perf_counter wall (tools/ref.py: input array built before t0, ends at the first yielded token) / Python perf_counter wall over the yielded tokens, (N-1)/(t_last - t_first) | 2 |
| mlx-vlm | 256K | `20261217-100259-mlxvlm-262144` | mlx-vlm Python (ref.py), W4, KV bf16, plain, `prefill_step 2048` | Python perf_counter wall (tools/ref.py: input array built before t0, ends at the first yielded token) / Python perf_counter wall over the yielded tokens, (N-1)/(t_last - t_first) | 1 |
| mlx-vlm (drafted) | 2K | `20261217-213927-mlxvlm-mtp-2048` | mlx-vlm Python (mlxspec.py), W4, KV bf16, mtp, `block default (2)` | Python perf_counter wall (array built before t0; ends at the first yielded token) / Python perf_counter wall over the yielded tokens ((N-1)/(t_last-t_first)) | 4 |
| mlx-vlm (drafted) | 16K | `20261217-165424-mlxvlm-mtp-b3-16384` | mlx-vlm Python (mlxspec.py), W4, KV bf16, mtp, `block 3` | Python perf_counter wall (array built before t0; ends at the first yielded token) / Python perf_counter wall over the yielded tokens ((N-1)/(t_last-t_first)) | 1 |
| mlx-vlm (drafted) | 64K | `20261217-151654-mlxvlm-mtp-65536` | mlx-vlm Python (mlxspec.py), W4, KV bf16, mtp, `block default (2)` | Python perf_counter wall (array built before t0; ends at the first yielded token) / Python perf_counter wall over the yielded tokens ((N-1)/(t_last-t_first)) | 2 |
| mometal | 2K | `20261217-115102-mometal-exact-2048` | mometal HTTP server (race_client), W4, KV 16, plain, `--no-keep-warm --kv-bits 16 --invariant --ane-models off --fast-lmhead off --no-dflash --no-pld` | client wall (time.time from request send to the first non-empty SSE text; prompt / TTFT) / client wall between the first and last SSE text, (usage - 1) / t; server-logged rate kept as server_decode_tps | 1 |
| mometal | 16K | `20261217-115300-mometal-exact-16384` | mometal HTTP server (race_client), W4, KV 16, plain, `--no-keep-warm --kv-bits 16 --invariant --ane-models off --fast-lmhead off --no-dflash --no-pld` | client wall (time.time from request send to the first non-empty SSE text; prompt / TTFT) / client wall between the first and last SSE text, (usage - 1) / t; server-logged rate kept as server_decode_tps | 1 |
| mometal | 64K | `20261217-162008-mometal-exact-65536` | mometal HTTP server (race_client), W4, KV 16, plain, `--kv-bits 16 --invariant --ane-models off --no-pld --no-dflash` | client wall (time.time from request send to the first non-empty SSE text; prompt / TTFT) / client wall between the first and last SSE text, (usage - 1) / t; server-logged rate kept as server_decode_tps | 1 |
| mometal (drafted) | 2K | `20261217-133432-mometal-rec-df-2048` | mometal HTTP server (race_client), W4, KV engine default, dflash+pld, `--ane-unaligned --dflash dflash2` | client wall (time.time from request send to the first non-empty SSE text; prompt / TTFT) / client wall between the first and last SSE text, (usage - 1) / t; server-logged rate kept as server_decode_tps | 2 |
| mometal (drafted) | 2K | `20261217-160732-mometal-exact-df-2048` | mometal HTTP server (race_client), W4, KV 16, dflash, `--kv-bits 16 --invariant --ane-models off --no-pld --dflash dflash2` | client wall (time.time from request send to the first non-empty SSE text; prompt / TTFT) / client wall between the first and last SSE text, (usage - 1) / t; server-logged rate kept as server_decode_tps | 1 |
| mometal (drafted) | 16K | `20261217-133636-mometal-rec-df-16384` | mometal HTTP server (race_client), W4, KV engine default, dflash+pld, `--ane-unaligned --dflash dflash2` | client wall (time.time from request send to the first non-empty SSE text; prompt / TTFT) / client wall between the first and last SSE text, (usage - 1) / t; server-logged rate kept as server_decode_tps | 2 |
| mometal (drafted) | 16K | `20261217-161304-mometal-exact-df-16384` | mometal HTTP server (race_client), W4, KV 16, dflash, `--kv-bits 16 --invariant --ane-models off --no-pld --dflash dflash2` | client wall (time.time from request send to the first non-empty SSE text; prompt / TTFT) / client wall between the first and last SSE text, (usage - 1) / t; server-logged rate kept as server_decode_tps | 1 |
| mometal (drafted) | 64K | `20261217-134200-mometal-rec-df-65536` | mometal HTTP server (race_client), W4, KV engine default, dflash+pld, `--ane-unaligned --dflash dflash2` | client wall (time.time from request send to the first non-empty SSE text; prompt / TTFT) / client wall between the first and last SSE text, (usage - 1) / t; server-logged rate kept as server_decode_tps | 2 |
| mometal (drafted) | 64K | `20261217-162222-mometal-exact-df-65536` | mometal HTTP server (race_client), W4, KV 16, dflash, `--kv-bits 16 --invariant --ane-models off --no-pld --dflash dflash2` | client wall (time.time from request send to the first non-empty SSE text; prompt / TTFT) / client wall between the first and last SSE text, (usage - 1) / t; server-logged rate kept as server_decode_tps | 1 |

</details>

### M5 Max, 4-bit weights

Mac Studio (Mac17,14), Apple M5 Max (18-core CPU: 6 super, 12 performance; 40-core GPU), 128 GB, 614 GB/s rated, macOS 27.2, iogpu.wired_limit_mb 122880.

![Decode and prefill tok/s on the M5 Max](perf-m5max.svg)

Plain decode (no drafting; 16-bit KV, full lm_head), decode tok/s:

| engine | 2K | 16K | 64K | 128K | 256K |
|---|---|---|---|---|---|
| eryth --exact-plain | 187.4 | 179.6 | 175.4 | 169.0 | 149.2 |
| mometal | 181.6 | 169.7 | 173.6 |  |  |
| filliptm | 179.8 | 172.0 | 176.3 |  |  |
| llama.cpp Q4_0 | 103.0 | 100.0 | 92.7 |  |  |
| mlx-vlm | 89.3 | 75.9 | 56.5 |  |  |
| llama.cpp UD-Q4_K_M | 88.5 | 85.2 | 79.6 |  |  |
| llama-bench Q4_0 ‡ | 106.1 | 102.6 | 93.6 |  |  |

Prefill tok/s, same cells (prefill and decode of a cell come from the same attempt):

| engine | 2K | 16K | 64K | 128K | 256K |
|---|---|---|---|---|---|
| eryth --exact-plain | 3,199 | 2,928 | 2,808 | 2,665 | 2,351 |
| mometal | 1,814 | 1,364 | 1,816 |  |  |
| filliptm | 2,872 | 2,871 | 2,833 |  |  |
| llama.cpp Q4_0 | 2,182 | 2,143 | 2,031 |  |  |
| mlx-vlm | 2,785 | 2,663 | 2,469 |  |  |
| llama.cpp UD-Q4_K_M | 2,140 | 2,019 | 1,910 |  |  |
| llama-bench Q4_0 ‡ | 2,417 | 2,153 | 2,023 |  |  |

At 4 bits eryth's default decodes 12-31% faster than `--exact-plain` here (5 lengths), with identical output; its prefill differs by -5.0% to -3.2%.

Fastest decode with drafting, decode tok/s. Per engine, each drafted configuration that is the engine's fastest at one length or more, lossy or not:

| engine, drafting | 2K | 16K | 64K | 128K | 256K | greedy output vs the engine's plain greedy |
|---|---|---|---|---|---|---|
| eryth speculative exact (MTP) | 228.6 | 208.2 | 195.5 | 192.9 | 194.9 | identical in 8 checks (2K-256K, 128 and 256 tokens) |
| mometal, DFlash | 293.8 | 228.2 | 242.2 |  |  | diverges at token 88 of 256 (64K); 3 of 3 streams differ |
| mometal, DFlash + PLD; 8-bit KV, approximate lm_head | 260.4 | 269.2 | 223.8 |  |  | diverges at token 74 of 256 (16K); 2 of 2 streams differ |
| mometal CLI, DFlash; 8-bit KV, approximate lm_head | 282.2 | 246.3 | 255.9 |  |  | not compared |
| filliptm, DFlash + PLD; 8-bit KV (`--no-keep-warm --ane-models off --kv-bits 8 --dflash dflash2`) | 266.7 | 263.1 | 227.6 |  |  | not compared |
| filliptm, DFlash + PLD; 8-bit KV (`--kv-bits 8 --dflash dflash2`) | 266.4 | 277.3 | 225.1 |  |  | diverges at token 8 of 256 (2K); 2 of 2 streams differ |
| filliptm, DFlash | 254.9 | 219.7 | 251.1 |  |  | diverges at token 50 of 256 (64K); 3 of 3 streams differ |
| llama.cpp UD-Q4_K_M, MTP | 117.3 | 105.2 | 99.9 |  |  | diverges at token 58 of 128 (64K); 1 of 5 streams differ |
| mlx-vlm, MTP | 86.5 | 73.0 | 56.9 |  |  | diverges at token 33 of 128 (2K); 4 of 5 streams differ |

8-bit weights (eryth only; no other engine was run at 8 bits), decode tok/s:

| prompt | eryth default | eryth --exact-plain |
|---|---|---|
| 2K | 158.0 | 123.1 |
| 16K | 138.8 | 119.3 |
| 64K | 136.9 | 117.9 |
| 128K | 138.3 | 114.3 |
| 256K | 123.9 | 104.8 |
| 512K | 113.8 | 94.1 |
| 1M | 92.1 | 77.9 |

Prefill tok/s:

| prompt | eryth default | eryth --exact-plain |
|---|---|---|
| 2K | 2,809 | 3,062 |
| 16K | 2,788 | 2,818 |
| 64K | 2,700 | 2,709 |
| 128K | 2,572 | 2,576 |
| 256K | 2,283 | 2,283 |
| 512K | 1,852 | 1,854 |
| 1M | 1,188 | 1,187 |

At 8 bits the default decodes 16-28% faster than `--exact-plain` (7 lengths); prefill differs by -8.2% to +0.1%.

Lossy configurations (never equal to an exact number: 8-bit KV, approximate lm_head or ANE paths, or drafting whose output differs from the engine's own greedy decoding). Per engine and length the fastest lossy configuration measured, decode tok/s with the configuration in brackets:

| prompt | mometal decode | mometal prefill | filliptm decode | filliptm prefill | llama.cpp decode | llama.cpp prefill | mlx-vlm decode | mlx-vlm prefill |
|---|---|---|---|---|---|---|---|---|
| 2K | 293.8 [1] | 1,764 | 266.7 [4] | 2,919 | 117.3 [7] | 1,969 | 86.5 [8] | 2,939 |
| 16K | 269.2 [2] | 1,807 | 277.3 [5] | 2,798 | 105.2 [7] | 1,830 | 73.0 [8] | 2,680 |
| 64K | 255.9 [3] | 2,094 | 251.1 [6] | 2,822 | 99.9 [7] | 1,736 | 56.9 [8] | 2,480 |

1. mometal server, KV16, DFlash (`--kv-bits 16 --invariant --ane-models off --no-pld --dflash dflash2`): output differs from its own greedy at token 88 of 256 at 64K
2. mometal server, KV8 (default), DFlash + PLD (`--no-keep-warm --dflash dflash2`): output differs from its own greedy at token 74 of 256 at 16K
3. mometal CLI, KV8 (default), DFlash (`--ane-unaligned --dflash dflash2`): lossy defaults on: 8-bit KV, approximate lm_head (FastLmHead)
4. filliptm server, KV8, DFlash + PLD (`--no-keep-warm --ane-models off --kv-bits 8 --dflash dflash2`): lossy defaults on: 8-bit KV
5. filliptm server, KV8, DFlash + PLD (`--kv-bits 8 --dflash dflash2`): output differs from its own greedy at token 8 of 256 at 2K
6. filliptm server, KV16, DFlash (`--kv-bits 16 --ane-models off --mtp off --no-pld --dflash dflash2`): output differs from its own greedy at token 50 of 256 at 64K
7. llama.cpp server, KV f16, MTP: output differs from its own greedy at token 58 of 128 at 64K
8. mlx-vlm Python, KV bf16, MTP: output differs from its own greedy at token 33 of 128 at 2K

<details><summary>Rows behind each value</summary>

| column | prompt | run id | config | prefill clock / decode clock | attempts |
|---|---|---|---|---|---|
| eryth --exact-plain | 2K | `20261217-190721-eryth022-plain-2048` | eryth CLI, W4, KV 16, plain | engine host wall (mach time around the GPU-synced prefill, ends with the first token) / engine host wall over the decode loop, (N-1)/t after the first token | 1 |
| eryth --exact-plain | 16K | `20261217-190814-eryth022-plain-16384` | eryth CLI, W4, KV 16, plain | engine host wall (mach time around the GPU-synced prefill, ends with the first token) / engine host wall over the decode loop, (N-1)/t after the first token | 1 |
| eryth --exact-plain | 64K | `20261217-190910-eryth022-plain-65536` | eryth CLI, W4, KV 16, plain | engine host wall (mach time around the GPU-synced prefill, ends with the first token) / engine host wall over the decode loop, (N-1)/t after the first token | 1 |
| eryth --exact-plain | 128K | `20261217-191033-eryth022-plain-131072` | eryth CLI, W4, KV 16, plain | engine host wall (mach time around the GPU-synced prefill, ends with the first token) / engine host wall over the decode loop, (N-1)/t after the first token | 1 |
| eryth --exact-plain | 256K | `20261217-191302-eryth022-plain-262144` | eryth CLI, W4, KV 16, plain | engine host wall (mach time around the GPU-synced prefill, ends with the first token) / engine host wall over the decode loop, (N-1)/t after the first token | 1 |
| eryth --exact-plain W8 | 2K | `20261217-192051-eryth022-w8-plain-2048` | eryth CLI, W8, KV 16, plain | engine host wall (mach time around the GPU-synced prefill, ends with the first token) / engine host wall over the decode loop, (N-1)/t after the first token | 1 |
| eryth --exact-plain W8 | 16K | `20261217-192147-eryth022-w8-plain-16384` | eryth CLI, W8, KV 16, plain | engine host wall (mach time around the GPU-synced prefill, ends with the first token) / engine host wall over the decode loop, (N-1)/t after the first token | 1 |
| eryth --exact-plain W8 | 64K | `20261217-192243-eryth022-w8-plain-65536` | eryth CLI, W8, KV 16, plain | engine host wall (mach time around the GPU-synced prefill, ends with the first token) / engine host wall over the decode loop, (N-1)/t after the first token | 1 |
| eryth --exact-plain W8 | 128K | `20261217-192433-eryth022-w8-plain-131072` | eryth CLI, W8, KV 16, plain | engine host wall (mach time around the GPU-synced prefill, ends with the first token) / engine host wall over the decode loop, (N-1)/t after the first token | 1 |
| eryth --exact-plain W8 | 256K | `20261217-192705-eryth022-w8-plain-262144` | eryth CLI, W8, KV 16, plain | engine host wall (mach time around the GPU-synced prefill, ends with the first token) / engine host wall over the decode loop, (N-1)/t after the first token | 1 |
| eryth --exact-plain W8 | 512K | `20261217-193140-eryth022-w8-plain-524288` | eryth CLI, W8, KV 16, plain | engine host wall (mach time around the GPU-synced prefill, ends with the first token) / engine host wall over the decode loop, (N-1)/t after the first token | 1 |
| eryth --exact-plain W8 | 1M | `20261217-194156-eryth022-w8-plain-1048576` | eryth CLI, W8, KV 16, plain | engine host wall (mach time around the GPU-synced prefill, ends with the first token) / engine host wall over the decode loop, (N-1)/t after the first token | 1 |
| eryth speculative exact (drafted) | 2K | `20261217-190748-eryth022-default-2048` | eryth CLI, W4, KV 16, rule:mtp2 | engine host wall (mach time around the GPU-synced prefill, ends with the first token) / engine host wall over the decode loop, (N-1)/t after the first token | 1 |
| eryth speculative exact (drafted) | 16K | `20261217-190842-eryth022-default-16384` | eryth CLI, W4, KV 16, rule:mtp2 | engine host wall (mach time around the GPU-synced prefill, ends with the first token) / engine host wall over the decode loop, (N-1)/t after the first token | 1 |
| eryth speculative exact (drafted) | 64K | `20261217-190952-eryth022-default-65536` | eryth CLI, W4, KV 16, rule:mtp2 | engine host wall (mach time around the GPU-synced prefill, ends with the first token) / engine host wall over the decode loop, (N-1)/t after the first token | 1 |
| eryth speculative exact (drafted) | 128K | `20261217-191141-eryth022-default-131072` | eryth CLI, W4, KV 16, rule:mtp2 | engine host wall (mach time around the GPU-synced prefill, ends with the first token) / engine host wall over the decode loop, (N-1)/t after the first token | 1 |
| eryth speculative exact (drafted) | 256K | `20261217-191517-eryth022-default-262144` | eryth CLI, W4, KV 16, rule:mtp2 | engine host wall (mach time around the GPU-synced prefill, ends with the first token) / engine host wall over the decode loop, (N-1)/t after the first token | 1 |
| eryth speculative exact W8 | 2K | `20261217-192119-eryth022-w8-default-2048` | eryth CLI, W8, KV 16, rule:dflash | engine host wall (mach time around the GPU-synced prefill, ends with the first token) / engine host wall over the decode loop, (N-1)/t after the first token | 1 |
| eryth speculative exact W8 | 16K | `20261217-192215-eryth022-w8-default-16384` | eryth CLI, W8, KV 16, rule:dflash | engine host wall (mach time around the GPU-synced prefill, ends with the first token) / engine host wall over the decode loop, (N-1)/t after the first token | 1 |
| eryth speculative exact W8 | 64K | `20261217-192337-eryth022-w8-default-65536` | eryth CLI, W8, KV 16, rule:dflash | engine host wall (mach time around the GPU-synced prefill, ends with the first token) / engine host wall over the decode loop, (N-1)/t after the first token | 1 |
| eryth speculative exact W8 | 128K | `20261217-192555-eryth022-w8-default-131072` | eryth CLI, W8, KV 16, rule:dflash | engine host wall (mach time around the GPU-synced prefill, ends with the first token) / engine host wall over the decode loop, (N-1)/t after the first token | 1 |
| eryth speculative exact W8 | 256K | `20261217-192922-eryth022-w8-default-262144` | eryth CLI, W8, KV 16, rule:dflash | engine host wall (mach time around the GPU-synced prefill, ends with the first token) / engine host wall over the decode loop, (N-1)/t after the first token | 1 |
| eryth speculative exact W8 | 512K | `20261217-193645-eryth022-w8-default-524288` | eryth CLI, W8, KV 16, rule:dflash | engine host wall (mach time around the GPU-synced prefill, ends with the first token) / engine host wall over the decode loop, (N-1)/t after the first token | 1 |
| eryth speculative exact W8 | 1M | `20261217-195711-eryth022-w8-default-1048576` | eryth CLI, W8, KV 16, rule:dflash | engine host wall (mach time around the GPU-synced prefill, ends with the first token) / engine host wall over the decode loop, (N-1)/t after the first token | 1 |
| filliptm | 2K | `20261217-160836-filliptm-exact-2048` | filliptm-qwen4-metal4 HTTP server (race_client), W4, KV 16, plain, `--kv-bits 16 --ane-models off --mtp off --no-pld --no-dflash` | client wall (time.time from request send to the first non-empty SSE text; prompt / TTFT) / client wall between the first and last SSE text, (usage - 1) / t; server-logged rate kept as server_decode_tps | 3 |
| filliptm | 16K | `20261217-102139-filliptm-plain-16384` | filliptm-qwen4-metal4 HTTP server (race_client), W4, KV 16, plain, `--no-keep-warm --ane-models off --kv-bits 16 --no-dflash --mtp off --no-pld` | client wall (time.time from request send to the first non-empty SSE text; prompt / TTFT) / client wall between the first and last SSE text, (usage - 1) / t; server-logged rate kept as server_decode_tps | 1 |
| filliptm | 64K | `20261217-170743-filliptm-plain-65536` | filliptm-qwen4-metal4 HTTP server (race_client), W4, KV 16, plain, `--no-keep-warm --ane-models off --kv-bits 16 --no-dflash --mtp off --no-pld` | client wall (time.time from request send to the first non-empty SSE text; prompt / TTFT) / client wall between the first and last SSE text, (usage - 1) / t; server-logged rate kept as server_decode_tps | 2 |
| filliptm (drafted) | 2K | `20261217-160920-filliptm-exact-df-2048` | filliptm-qwen4-metal4 HTTP server (race_client), W4, KV 16, dflash, `--kv-bits 16 --ane-models off --mtp off --no-pld --dflash dflash2` | client wall (time.time from request send to the first non-empty SSE text; prompt / TTFT) / client wall between the first and last SSE text, (usage - 1) / t; server-logged rate kept as server_decode_tps | 1 |
| filliptm (drafted) | 2K | `20261217-165720-filliptm-rec-df-2048` | filliptm-qwen4-metal4 HTTP server (race_client), W4, KV 8, dflash+pld, `--kv-bits 8 --dflash dflash2` | client wall (time.time from request send to the first non-empty SSE text; prompt / TTFT) / client wall between the first and last SSE text, (usage - 1) / t; server-logged rate kept as server_decode_tps | 4 |
| filliptm (drafted) | 2K | `20261217-174425-filliptm-df-2048` | filliptm-qwen4-metal4 HTTP server (race_client), W4, KV 8, dflash+pld, `--no-keep-warm --ane-models off --kv-bits 8 --dflash dflash2` | client wall (time.time from request send to the first non-empty SSE text; prompt / TTFT) / client wall between the first and last SSE text, (usage - 1) / t; server-logged rate kept as server_decode_tps | 6 |
| filliptm (drafted) | 16K | `20261217-102154-filliptm-df-16384` | filliptm-qwen4-metal4 HTTP server (race_client), W4, KV 8, dflash+pld, `--no-keep-warm --ane-models off --kv-bits 8 --dflash dflash2` | client wall (time.time from request send to the first non-empty SSE text; prompt / TTFT) / client wall between the first and last SSE text, (usage - 1) / t; server-logged rate kept as server_decode_tps | 1 |
| filliptm (drafted) | 16K | `20261217-141137-filliptm-rec-df-16384` | filliptm-qwen4-metal4 HTTP server (race_client), W4, KV 8, dflash+pld, `--kv-bits 8 --dflash dflash2` | client wall (time.time from request send to the first non-empty SSE text; prompt / TTFT) / client wall between the first and last SSE text, (usage - 1) / t; server-logged rate kept as server_decode_tps | 1 |
| filliptm (drafted) | 16K | `20261217-161428-filliptm-exact-df-16384` | filliptm-qwen4-metal4 HTTP server (race_client), W4, KV 16, dflash, `--kv-bits 16 --ane-models off --mtp off --no-pld --dflash dflash2` | client wall (time.time from request send to the first non-empty SSE text; prompt / TTFT) / client wall between the first and last SSE text, (usage - 1) / t; server-logged rate kept as server_decode_tps | 2 |
| filliptm (drafted) | 64K | `20261217-144101-filliptm-rec-df-65536` | filliptm-qwen4-metal4 HTTP server (race_client), W4, KV 8, dflash+pld, `--kv-bits 8 --dflash dflash2` | client wall (time.time from request send to the first non-empty SSE text; prompt / TTFT) / client wall between the first and last SSE text, (usage - 1) / t; server-logged rate kept as server_decode_tps | 2 |
| filliptm (drafted) | 64K | `20261217-163136-filliptm-exact-df-65536` | filliptm-qwen4-metal4 HTTP server (race_client), W4, KV 16, dflash, `--kv-bits 16 --ane-models off --mtp off --no-pld --dflash dflash2` | client wall (time.time from request send to the first non-empty SSE text; prompt / TTFT) / client wall between the first and last SSE text, (usage - 1) / t; server-logged rate kept as server_decode_tps | 2 |
| filliptm (drafted) | 64K | `20261217-170828-filliptm-df-65536` | filliptm-qwen4-metal4 HTTP server (race_client), W4, KV 8, dflash+pld, `--no-keep-warm --ane-models off --kv-bits 8 --dflash dflash2` | client wall (time.time from request send to the first non-empty SSE text; prompt / TTFT) / client wall between the first and last SSE text, (usage - 1) / t; server-logged rate kept as server_decode_tps | 2 |
| llama-bench Q4_0 ‡ | 2K | `20261217-155329-llamabench-q40-2048` | llama-bench (synthetic), Q4_0, KV f16, plain, `{"backends": "MTL,BLAS", "fa": 1, "n_batch": 2048, "n_ubatch": 512, "ngl": 99, "threads": 6, "type_k": "f16", "type_v": "f16"}` | llama-bench internal (separate -p run, synthetic tokens, avg_ts) / llama-bench internal (separate -n run at depth, avg_ts) | 2 |
| llama-bench Q4_0 ‡ | 16K | `20261217-155404-llamabench-q40-16384` | llama-bench (synthetic), Q4_0, KV f16, plain, `{"backends": "MTL,BLAS", "fa": 1, "n_batch": 2048, "n_ubatch": 512, "ngl": 99, "threads": 6, "type_k": "f16", "type_v": "f16"}` | llama-bench internal (separate -p run, synthetic tokens, avg_ts) / llama-bench internal (separate -n run at depth, avg_ts) | 1 |
| llama-bench Q4_0 ‡ | 64K | `20261217-170452-llamabench-q40-65536` | llama-bench (synthetic), Q4_0, KV f16, plain, `{"backends": "MTL,BLAS", "fa": 1, "n_batch": 2048, "n_ubatch": 512, "ngl": 99, "threads": 6, "type_k": "f16", "type_v": "f16"}` | llama-bench internal (separate -p run, synthetic tokens, avg_ts) / llama-bench internal (separate -n run at depth, avg_ts) | 4 |
| llama.cpp Q4_0 | 2K | `20261217-181613-llamarc-q40-2048` | llama-server HTTP (race_client, client clock), Q4_0, KV f16, plain, `{"cache_prompt": false, "fa": "on", "ignore_eos": true, "kv": "f16", "n_batch": 2048, "n_ubatch": 512, "ngl": 99, "slots": 1, "temperature": 0}` | client wall (race_client.py: request send to the first streamed token; prompt / TTFT); llama-server's own rate kept as server_prefill_tps / client wall between the first and last streamed token, (usage - 1) / t; llama-server's own rate kept as server_decode_tps | 1 |
| llama.cpp Q4_0 | 16K | `20261217-181631-llamarc-q40-16384` | llama-server HTTP (race_client, client clock), Q4_0, KV f16, plain, `{"cache_prompt": false, "fa": "on", "ignore_eos": true, "kv": "f16", "n_batch": 2048, "n_ubatch": 512, "ngl": 99, "slots": 1, "temperature": 0}` | client wall (race_client.py: request send to the first streamed token; prompt / TTFT); llama-server's own rate kept as server_prefill_tps / client wall between the first and last streamed token, (usage - 1) / t; llama-server's own rate kept as server_decode_tps | 1 |
| llama.cpp Q4_0 | 64K | `20261217-181648-llamarc-q40-65536` | llama-server HTTP (race_client, client clock), Q4_0, KV f16, plain, `{"cache_prompt": false, "fa": "on", "ignore_eos": true, "kv": "f16", "n_batch": 2048, "n_ubatch": 512, "ngl": 99, "slots": 1, "temperature": 0}` | client wall (race_client.py: request send to the first streamed token; prompt / TTFT); llama-server's own rate kept as server_prefill_tps / client wall between the first and last streamed token, (usage - 1) / t; llama-server's own rate kept as server_decode_tps | 1 |
| llama.cpp UD-Q4_K_M | 2K | `20261217-180903-llamarc-plain-2048` | llama-server HTTP (race_client, client clock), UD-Q4_K_M, KV f16, plain, `{"cache_prompt": false, "fa": "on", "ignore_eos": true, "kv": "f16", "n_batch": 2048, "n_ubatch": 512, "ngl": 99, "slots": 1, "temperature": 0}` | client wall (race_client.py: request send to the first streamed token; prompt / TTFT); llama-server's own rate kept as server_prefill_tps / client wall between the first and last streamed token, (usage - 1) / t; llama-server's own rate kept as server_decode_tps | 2 |
| llama.cpp UD-Q4_K_M | 16K | `20261217-180959-llamarc-plain-16384` | llama-server HTTP (race_client, client clock), UD-Q4_K_M, KV f16, plain, `{"cache_prompt": false, "fa": "on", "ignore_eos": true, "kv": "f16", "n_batch": 2048, "n_ubatch": 512, "ngl": 99, "slots": 1, "temperature": 0}` | client wall (race_client.py: request send to the first streamed token; prompt / TTFT); llama-server's own rate kept as server_prefill_tps / client wall between the first and last streamed token, (usage - 1) / t; llama-server's own rate kept as server_decode_tps | 1 |
| llama.cpp UD-Q4_K_M | 64K | `20261217-181053-llamarc-plain-65536` | llama-server HTTP (race_client, client clock), UD-Q4_K_M, KV f16, plain, `{"cache_prompt": false, "fa": "on", "ignore_eos": true, "kv": "f16", "n_batch": 2048, "n_ubatch": 512, "ngl": 99, "slots": 1, "temperature": 0}` | client wall (race_client.py: request send to the first streamed token; prompt / TTFT); llama-server's own rate kept as server_prefill_tps / client wall between the first and last streamed token, (usage - 1) / t; llama-server's own rate kept as server_decode_tps | 1 |
| llama.cpp UD-Q4_K_M (drafted) | 2K | `20261217-180922-llamarc-mtp-2048` | llama-server HTTP (race_client, client clock), UD-Q4_K_M, KV f16, draft-mtp, `{"cache_prompt": false, "fa": "on", "ignore_eos": true, "kv": "f16", "n_batch": 2048, "n_ubatch": 512, "ngl": 99, "slots": 1, "temperature": 0} -md mtp-Qwen4-35B-A3B-Q8_0.gguf --spec-type draft-mtp --spec-draft-n-max 2` | client wall (race_client.py: request send to the first streamed token; prompt / TTFT); llama-server's own rate kept as server_prefill_tps / client wall between the first and last streamed token, (usage - 1) / t; llama-server's own rate kept as server_decode_tps | 1 |
| llama.cpp UD-Q4_K_M (drafted) | 16K | `20261217-181017-llamarc-mtp-16384` | llama-server HTTP (race_client, client clock), UD-Q4_K_M, KV f16, draft-mtp, `{"cache_prompt": false, "fa": "on", "ignore_eos": true, "kv": "f16", "n_batch": 2048, "n_ubatch": 512, "ngl": 99, "slots": 1, "temperature": 0} -md mtp-Qwen4-35B-A3B-Q8_0.gguf --spec-type draft-mtp --spec-draft-n-max 2` | client wall (race_client.py: request send to the first streamed token; prompt / TTFT); llama-server's own rate kept as server_prefill_tps / client wall between the first and last streamed token, (usage - 1) / t; llama-server's own rate kept as server_decode_tps | 1 |
| llama.cpp UD-Q4_K_M (drafted) | 64K | `20261217-181139-llamarc-mtp-65536` | llama-server HTTP (race_client, client clock), UD-Q4_K_M, KV f16, draft-mtp, `{"cache_prompt": false, "fa": "on", "ignore_eos": true, "kv": "f16", "n_batch": 2048, "n_ubatch": 512, "ngl": 99, "slots": 1, "temperature": 0} -md mtp-Qwen4-35B-A3B-Q8_0.gguf --spec-type draft-mtp --spec-draft-n-max 2` | client wall (race_client.py: request send to the first streamed token; prompt / TTFT); llama-server's own rate kept as server_prefill_tps / client wall between the first and last streamed token, (usage - 1) / t; llama-server's own rate kept as server_decode_tps | 1 |
| mlx-vlm | 2K | `20261217-151638-mlxvlm-nodraft-2048` | mlx-vlm Python (mlxspec.py), W4, KV bf16, plain, `no draft` | Python perf_counter wall (array built before t0; ends at the first yielded token) / Python perf_counter wall over the yielded tokens ((N-1)/(t_last-t_first)) | 1 |
| mlx-vlm | 16K | `20261217-151803-mlxvlm-nodraft-16384` | mlx-vlm Python (mlxspec.py), W4, KV bf16, plain, `no draft` | Python perf_counter wall (array built before t0; ends at the first yielded token) / Python perf_counter wall over the yielded tokens ((N-1)/(t_last-t_first)) | 1 |
| mlx-vlm | 64K | `20261217-152239-mlxvlm-nodraft-65536` | mlx-vlm Python (mlxspec.py), W4, KV bf16, plain, `no draft` | Python perf_counter wall (array built before t0; ends at the first yielded token) / Python perf_counter wall over the yielded tokens ((N-1)/(t_last-t_first)) | 3 |
| mlx-vlm (drafted) | 2K | `20261217-164357-mlxvlm-mtp-b3-2048` | mlx-vlm Python (mlxspec.py), W4, KV bf16, mtp, `block 3` | Python perf_counter wall (array built before t0; ends at the first yielded token) / Python perf_counter wall over the yielded tokens ((N-1)/(t_last-t_first)) | 1 |
| mlx-vlm (drafted) | 16K | `20261217-164437-mlxvlm-mtp-b3-16384` | mlx-vlm Python (mlxspec.py), W4, KV bf16, mtp, `block 3` | Python perf_counter wall (array built before t0; ends at the first yielded token) / Python perf_counter wall over the yielded tokens ((N-1)/(t_last-t_first)) | 1 |
| mlx-vlm (drafted) | 64K | `20261217-164538-mlxvlm-mtp-b3-65536` | mlx-vlm Python (mlxspec.py), W4, KV bf16, mtp, `block 3` | Python perf_counter wall (array built before t0; ends at the first yielded token) / Python perf_counter wall over the yielded tokens ((N-1)/(t_last-t_first)) | 1 |
| mometal | 2K | `20261217-160428-mometal-exact-2048` | mometal HTTP server (race_client), W4, KV 16, plain, `--kv-bits 16 --invariant --ane-models off --no-pld --no-dflash` | client wall (time.time from request send to the first non-empty SSE text; prompt / TTFT) / client wall between the first and last SSE text, (usage - 1) / t; server-logged rate kept as server_decode_tps | 1 |
| mometal | 16K | `20261217-102013-mometal-exact-16384` | mometal HTTP server (race_client), W4, KV 16, plain, `--no-keep-warm --kv-bits 16 --invariant --ane-models off --fast-lmhead off --no-dflash --no-pld` | client wall (time.time from request send to the first non-empty SSE text; prompt / TTFT) / client wall between the first and last SSE text, (usage - 1) / t; server-logged rate kept as server_decode_tps | 1 |
| mometal | 64K | `20261217-170645-mometal-exact-65536` | mometal HTTP server (race_client), W4, KV 16, plain, `--kv-bits 16 --invariant --ane-models off --no-pld --no-dflash` | client wall (time.time from request send to the first non-empty SSE text; prompt / TTFT) / client wall between the first and last SSE text, (usage - 1) / t; server-logged rate kept as server_decode_tps | 4 |
| mometal (drafted) | 2K | `20261217-160609-mometal-exact-df-2048` | mometal HTTP server (race_client), W4, KV 16, dflash, `--kv-bits 16 --invariant --ane-models off --no-pld --dflash dflash2` | client wall (time.time from request send to the first non-empty SSE text; prompt / TTFT) / client wall between the first and last SSE text, (usage - 1) / t; server-logged rate kept as server_decode_tps | 2 |
| mometal (drafted) | 2K | `20261217-174331-mometal-df-2048` | mometal HTTP server (race_client), W4, KV engine default, dflash+pld, `--no-keep-warm --dflash dflash2` | client wall (time.time from request send to the first non-empty SSE text; prompt / TTFT) / client wall between the first and last SSE text, (usage - 1) / t; server-logged rate kept as server_decode_tps | 5 |
| mometal (drafted) | 16K | `20261217-102125-mometal-df-16384` | mometal HTTP server (race_client), W4, KV engine default, dflash+pld, `--no-keep-warm --dflash dflash2` | client wall (time.time from request send to the first non-empty SSE text; prompt / TTFT) / client wall between the first and last SSE text, (usage - 1) / t; server-logged rate kept as server_decode_tps | 2 |
| mometal (drafted) | 16K | `20261217-161100-mometal-exact-df-16384` | mometal HTTP server (race_client), W4, KV 16, dflash, `--kv-bits 16 --invariant --ane-models off --no-pld --dflash dflash2` | client wall (time.time from request send to the first non-empty SSE text; prompt / TTFT) / client wall between the first and last SSE text, (usage - 1) / t; server-logged rate kept as server_decode_tps | 1 |
| mometal (drafted) | 64K | `20261217-143345-mometal-rec-df-65536` | mometal HTTP server (race_client), W4, KV engine default, dflash+pld, `--ane-unaligned --dflash dflash2` | client wall (time.time from request send to the first non-empty SSE text; prompt / TTFT) / client wall between the first and last SSE text, (usage - 1) / t; server-logged rate kept as server_decode_tps | 3 |
| mometal (drafted) | 64K | `20261217-162319-mometal-exact-df-65536` | mometal HTTP server (race_client), W4, KV 16, dflash, `--kv-bits 16 --invariant --ane-models off --no-pld --dflash dflash2` | client wall (time.time from request send to the first non-empty SSE text; prompt / TTFT) / client wall between the first and last SSE text, (usage - 1) / t; server-logged rate kept as server_decode_tps | 3 |
| mometal CLI (drafted) | 2K | `20261217-150045-mometal-cli-df-2048` | mometal bench CLI (canonical text), W4, KV engine default, dflash, `--ane-unaligned --dflash dflash2` | engine wall (steady_clock around the GPU-synced prefill, includes the first token) / engine wall (steady_clock over the decode loop; N tokens after the first, no EOS stop) | 1 |
| mometal CLI (drafted) | 16K | `20261217-150159-mometal-cli-df-16384` | mometal bench CLI (canonical text), W4, KV engine default, dflash, `--ane-unaligned --dflash dflash2` | engine wall (steady_clock around the GPU-synced prefill, includes the first token) / engine wall (steady_clock over the decode loop; N tokens after the first, no EOS stop) | 1 |
| mometal CLI (drafted) | 64K | `20261217-165739-mometal-cli-df-65536` | mometal bench CLI (canonical text), W4, KV engine default, dflash, `--ane-unaligned --dflash dflash2` | engine wall (steady_clock around the GPU-synced prefill, includes the first token) / engine wall (steady_clock over the decode loop; N tokens after the first, no EOS stop) | 4 |

</details>

### M4 Pro, 4-bit weights

MacBook Pro (Mac16,7), Apple M4 Pro (14-core CPU: 10 performance, 4 efficiency; 20-core GPU), 48 GB, 273 GB/s rated, macOS 26.7.3, iogpu.wired_limit_mb 40960.

![Decode and prefill tok/s on the M4 Pro](perf-m4pro.svg)

Plain decode (no drafting; 16-bit KV, full lm_head), decode tok/s:

| engine | 2K | 16K | 64K | 128K | 256K |
|---|---|---|---|---|---|
| eryth --exact-plain | 98.8 | 95.1 | 92.9 | 90.3 | 80.9 |
| mometal | 94.3 | 94.3 | 92.8 |  |  |
| filliptm | 94.4 | 96.5 | 93.4 |  |  |
| llama.cpp Q4_0 | 56.4 | 54.5 | 48.0 |  |  |
| mlx-vlm | 61.0 | 47.5 | 31.3 |  |  |
| llama.cpp UD-Q4_K_M | 44.3 | 42.6 | 38.2 |  |  |
| llama-bench Q4_0 ‡ | 57.7 | 55.1 | 48.4 |  |  |

Prefill tok/s, same cells (prefill and decode of a cell come from the same attempt):

| engine | 2K | 16K | 64K | 128K | 256K |
|---|---|---|---|---|---|
| eryth --exact-plain | 742.1 | 697.2 | 678.7 | 657.8 | 606.4 |
| mometal | 804.7 | 823.5 | 836.5 |  |  |
| filliptm | 925.3 | 973.3 | 938.5 |  |  |
| llama.cpp Q4_0 | 669.6 | 644.6 | 616.6 |  |  |
| mlx-vlm | 612.7 | 594.4 | 606.4 |  |  |
| llama.cpp UD-Q4_K_M | 661.5 | 621.6 | 594.9 |  |  |
| llama-bench Q4_0 ‡ | 690.9 | 651.6 | 619.4 |  |  |

At 4 bits eryth's default decodes 17-28% faster than `--exact-plain` here (5 lengths), with identical output; its prefill differs by -4.5% to -3.2%.

Fastest decode with drafting, decode tok/s. Per engine, each drafted configuration that is the engine's fastest at one length or more, lossy or not:

| engine, drafting | 2K | 16K | 64K | 128K | 256K | greedy output vs the engine's plain greedy |
|---|---|---|---|---|---|---|
| eryth speculative exact (MTP) | 119.4 | 111.2 | 118.4 | 114.0 | 101.7 | identical in 8 checks (2K-256K, 128 and 256 tokens) |
| mometal, DFlash | 149.7 | 114.5 | 133.9 |  |  | diverges at token 36 of 256 (16K); 3 of 3 streams differ |
| mometal, DFlash + PLD; 8-bit KV, approximate lm_head | 142.9 | 136.4 | 119.0 |  |  | diverges at token 75 of 256 (16K); 1 of 2 streams differ |
| mometal CLI, DFlash; 8-bit KV, approximate lm_head | 143.8 | 127.0 | 134.3 |  |  | not compared |
| filliptm CLI, DFlash; 8-bit KV, ANE FP16-copy projections | 153.5 | 128.7 | 138.6 |  |  | not compared |
| filliptm, DFlash | 146.7 | 134.8 | 144.9 |  |  | diverges at token 21 of 256 (64K); 3 of 3 streams differ |
| llama.cpp UD-Q4_K_M, MTP | 58.3 | 51.0 | 46.5 |  |  | diverges at token 177 of 256 (16K); 1 of 5 streams differ |
| mlx-vlm, MTP | 55.7 | 44.7 | 27.7 |  |  | identical in 5 checks (2K-64K, 128 and 256 tokens) |

Lossy configurations (never equal to an exact number: 8-bit KV, approximate lm_head or ANE paths, or drafting whose output differs from the engine's own greedy decoding). Per engine and length the fastest lossy configuration measured, decode tok/s with the configuration in brackets:

| prompt | mometal decode | mometal prefill | filliptm decode | filliptm prefill | llama.cpp decode | llama.cpp prefill |
|---|---|---|---|---|---|---|
| 2K | 149.7 [1] | 800.5 | 153.5 [4] | (1,131 GPU time) | 58.3 [6] | 611.9 |
| 16K | 136.4 [2] | 814.1 | 134.8 [5] | 972.8 | 51.0 [6] | 568.6 |
| 64K | 134.3 [3] | 955.4 | 144.9 [5] | 939.3 | 46.5 [6] | 542.0 |

1. mometal server, KV16, DFlash (`--kv-bits 16 --invariant --ane-models off --no-pld --dflash dflash2`): output differs from its own greedy at token 36 of 256 at 16K
2. mometal server, KV8 (default), DFlash + PLD (`--ane-unaligned --dflash dflash2`): output differs from its own greedy at token 75 of 256 at 16K
3. mometal CLI, KV8 (default), DFlash (`--ane-unaligned --dflash dflash2`): lossy defaults on: 8-bit KV, approximate lm_head (FastLmHead)
4. filliptm CLI, KV8, DFlash (`--kv-bits 8 --dflash dflash2`): lossy defaults on: 8-bit KV, ANE FP16-copy projections
5. filliptm server, KV16, DFlash (`--kv-bits 16 --ane-models off --mtp off --no-pld --dflash dflash2`): output differs from its own greedy at token 21 of 256 at 64K
6. llama.cpp server, KV f16, MTP: output differs from its own greedy at token 177 of 256 at 16K

<details><summary>Rows behind each value</summary>

| column | prompt | run id | config | prefill clock / decode clock | attempts |
|---|---|---|---|---|---|
| eryth --exact-plain | 2K | `20261217-203012-eryth022-plain-2048` | eryth CLI, W4, KV 16, plain | engine host wall (mach time around the GPU-synced prefill, ends with the first token) / engine host wall over the decode loop, (N-1)/t after the first token | 1 |
| eryth --exact-plain | 16K | `20261217-203251-eryth022-plain-16384` | eryth CLI, W4, KV 16, plain | engine host wall (mach time around the GPU-synced prefill, ends with the first token) / engine host wall over the decode loop, (N-1)/t after the first token | 1 |
| eryth --exact-plain | 64K | `20261217-203622-eryth022-plain-65536` | eryth CLI, W4, KV 16, plain | engine host wall (mach time around the GPU-synced prefill, ends with the first token) / engine host wall over the decode loop, (N-1)/t after the first token | 1 |
| eryth --exact-plain | 128K | `20261217-204218-eryth022-plain-131072` | eryth CLI, W4, KV 16, plain | engine host wall (mach time around the GPU-synced prefill, ends with the first token) / engine host wall over the decode loop, (N-1)/t after the first token | 1 |
| eryth --exact-plain | 256K | `20261217-210058-eryth022-plain-262144` | eryth CLI, W4, KV 16, plain | engine host wall (mach time around the GPU-synced prefill, ends with the first token) / engine host wall over the decode loop, (N-1)/t after the first token | 2 |
| eryth speculative exact (drafted) | 2K | `20261217-203132-eryth022-default-2048` | eryth CLI, W4, KV 16, rule:mtp1 | engine host wall (mach time around the GPU-synced prefill, ends with the first token) / engine host wall over the decode loop, (N-1)/t after the first token | 1 |
| eryth speculative exact (drafted) | 16K | `20261217-203436-eryth022-default-16384` | eryth CLI, W4, KV 16, rule:mtp1 | engine host wall (mach time around the GPU-synced prefill, ends with the first token) / engine host wall over the decode loop, (N-1)/t after the first token | 1 |
| eryth speculative exact (drafted) | 64K | `20261217-203919-eryth022-default-65536` | eryth CLI, W4, KV 16, rule:mtp1 | engine host wall (mach time around the GPU-synced prefill, ends with the first token) / engine host wall over the decode loop, (N-1)/t after the first token | 1 |
| eryth speculative exact (drafted) | 128K | `20261217-204652-eryth022-default-131072` | eryth CLI, W4, KV 16, rule:mtp1 | engine host wall (mach time around the GPU-synced prefill, ends with the first token) / engine host wall over the decode loop, (N-1)/t after the first token | 1 |
| eryth speculative exact (drafted) | 256K | `20261217-210940-eryth022-default-262144` | eryth CLI, W4, KV 16, rule:mtp1 | engine host wall (mach time around the GPU-synced prefill, ends with the first token) / engine host wall over the decode loop, (N-1)/t after the first token | 1 |
| filliptm | 2K | `20261217-165607-filliptm-exact-2048` | filliptm-qwen4-metal4 HTTP server (race_client), W4, KV 16, plain, `--kv-bits 16 --ane-models off --mtp off --no-pld --no-dflash` | client wall (time.time from request send to the first non-empty SSE text; prompt / TTFT) / client wall between the first and last SSE text, (usage - 1) / t; server-logged rate kept as server_decode_tps | 1 |
| filliptm | 16K | `20261217-170040-filliptm-exact-16384` | filliptm-qwen4-metal4 HTTP server (race_client), W4, KV 16, plain, `--kv-bits 16 --ane-models off --mtp off --no-pld --no-dflash` | client wall (time.time from request send to the first non-empty SSE text; prompt / TTFT) / client wall between the first and last SSE text, (usage - 1) / t; server-logged rate kept as server_decode_tps | 2 |
| filliptm | 64K | `20261217-170845-filliptm-exact-65536` | filliptm-qwen4-metal4 HTTP server (race_client), W4, KV 16, plain, `--kv-bits 16 --ane-models off --mtp off --no-pld --no-dflash` | client wall (time.time from request send to the first non-empty SSE text; prompt / TTFT) / client wall between the first and last SSE text, (usage - 1) / t; server-logged rate kept as server_decode_tps | 1 |
| filliptm (drafted) | 2K | `20261217-165648-filliptm-exact-df-2048` | filliptm-qwen4-metal4 HTTP server (race_client), W4, KV 16, dflash, `--kv-bits 16 --ane-models off --mtp off --no-pld --dflash dflash2` | client wall (time.time from request send to the first non-empty SSE text; prompt / TTFT) / client wall between the first and last SSE text, (usage - 1) / t; server-logged rate kept as server_decode_tps | 1 |
| filliptm (drafted) | 16K | `20261217-170131-filliptm-exact-df-16384` | filliptm-qwen4-metal4 HTTP server (race_client), W4, KV 16, dflash, `--kv-bits 16 --ane-models off --mtp off --no-pld --dflash dflash2` | client wall (time.time from request send to the first non-empty SSE text; prompt / TTFT) / client wall between the first and last SSE text, (usage - 1) / t; server-logged rate kept as server_decode_tps | 1 |
| filliptm (drafted) | 64K | `20261217-171039-filliptm-exact-df-65536` | filliptm-qwen4-metal4 HTTP server (race_client), W4, KV 16, dflash, `--kv-bits 16 --ane-models off --mtp off --no-pld --dflash dflash2` | client wall (time.time from request send to the first non-empty SSE text; prompt / TTFT) / client wall between the first and last SSE text, (usage - 1) / t; server-logged rate kept as server_decode_tps | 1 |
| filliptm CLI (drafted) | 2K | `20261217-181604-filliptm-cli-df-2048` | filliptm bench CLI (canonical text), W4, KV 8, dflash, `--kv-bits 8 --dflash dflash2` | GPU time only (command-buffer GPU ms summed by the engine; no wall clock printed) / engine wall (steady_clock over the decode loop; N tokens after the first, no EOS stop) | 5 |
| filliptm CLI (drafted) | 16K | `20261217-182148-filliptm-cli-df-16384` | filliptm bench CLI (canonical text), W4, KV 8, dflash, `--kv-bits 8 --dflash dflash2` | GPU time only (command-buffer GPU ms summed by the engine; no wall clock printed) / engine wall (steady_clock over the decode loop; N tokens after the first, no EOS stop) | 4 |
| filliptm CLI (drafted) | 64K | `20261217-182938-filliptm-cli-df-65536` | filliptm bench CLI (canonical text), W4, KV 8, dflash, `--kv-bits 8 --dflash dflash2` | GPU time only (command-buffer GPU ms summed by the engine; no wall clock printed) / engine wall (steady_clock over the decode loop; N tokens after the first, no EOS stop) | 4 |
| llama-bench Q4_0 ‡ | 2K | `20261217-162346-llamabench-q40-2048` | llama-bench (synthetic), Q4_0, KV f16, plain, `{"backends": "MTL,BLAS", "fa": 1, "n_batch": 2048, "n_ubatch": 512, "ngl": 99, "threads": 10, "type_k": "f16", "type_v": "f16"}` | llama-bench internal (separate -p run, synthetic tokens, avg_ts) / llama-bench internal (separate -n run at depth, avg_ts) | 1 |
| llama-bench Q4_0 ‡ | 16K | `20261217-162539-llamabench-q40-16384` | llama-bench (synthetic), Q4_0, KV f16, plain, `{"backends": "MTL,BLAS", "fa": 1, "n_batch": 2048, "n_ubatch": 512, "ngl": 99, "threads": 10, "type_k": "f16", "type_v": "f16"}` | llama-bench internal (separate -p run, synthetic tokens, avg_ts) / llama-bench internal (separate -n run at depth, avg_ts) | 1 |
| llama-bench Q4_0 ‡ | 64K | `20261217-190513-llamabench-q40-65536` | llama-bench (synthetic), Q4_0, KV f16, plain, `{"backends": "MTL,BLAS", "fa": 1, "n_batch": 2048, "n_ubatch": 512, "ngl": 99, "threads": 10, "type_k": "f16", "type_v": "f16"}` | llama-bench internal (separate -p run, synthetic tokens, avg_ts) / llama-bench internal (separate -n run at depth, avg_ts) | 4 |
| llama.cpp Q4_0 | 2K | `20261217-202323-llamarc-q40-2048` | llama-server HTTP (race_client, client clock), Q4_0, KV f16, plain, `{"cache_prompt": false, "fa": "on", "ignore_eos": true, "kv": "f16", "n_batch": 2048, "n_ubatch": 512, "ngl": 99, "slots": 1, "temperature": 0}` | client wall (race_client.py: request send to the first streamed token; prompt / TTFT); llama-server's own rate kept as server_prefill_tps / client wall between the first and last streamed token, (usage - 1) / t; llama-server's own rate kept as server_decode_tps | 1 |
| llama.cpp Q4_0 | 16K | `20261217-202457-llamarc-q40-16384` | llama-server HTTP (race_client, client clock), Q4_0, KV f16, plain, `{"cache_prompt": false, "fa": "on", "ignore_eos": true, "kv": "f16", "n_batch": 2048, "n_ubatch": 512, "ngl": 99, "slots": 1, "temperature": 0}` | client wall (race_client.py: request send to the first streamed token; prompt / TTFT); llama-server's own rate kept as server_prefill_tps / client wall between the first and last streamed token, (usage - 1) / t; llama-server's own rate kept as server_decode_tps | 1 |
| llama.cpp Q4_0 | 64K | `20261217-202644-llamarc-q40-65536` | llama-server HTTP (race_client, client clock), Q4_0, KV f16, plain, `{"cache_prompt": false, "fa": "on", "ignore_eos": true, "kv": "f16", "n_batch": 2048, "n_ubatch": 512, "ngl": 99, "slots": 1, "temperature": 0}` | client wall (race_client.py: request send to the first streamed token; prompt / TTFT); llama-server's own rate kept as server_prefill_tps / client wall between the first and last streamed token, (usage - 1) / t; llama-server's own rate kept as server_decode_tps | 1 |
| llama.cpp UD-Q4_K_M | 2K | `20261217-195459-llamarc-plain-2048` | llama-server HTTP (race_client, client clock), UD-Q4_K_M, KV f16, plain, `{"cache_prompt": false, "fa": "on", "ignore_eos": true, "kv": "f16", "n_batch": 2048, "n_ubatch": 512, "ngl": 99, "slots": 1, "temperature": 0}` | client wall (race_client.py: request send to the first streamed token; prompt / TTFT); llama-server's own rate kept as server_prefill_tps / client wall between the first and last streamed token, (usage - 1) / t; llama-server's own rate kept as server_decode_tps | 1 |
| llama.cpp UD-Q4_K_M | 16K | `20261217-195855-llamarc-plain-16384` | llama-server HTTP (race_client, client clock), UD-Q4_K_M, KV f16, plain, `{"cache_prompt": false, "fa": "on", "ignore_eos": true, "kv": "f16", "n_batch": 2048, "n_ubatch": 512, "ngl": 99, "slots": 1, "temperature": 0}` | client wall (race_client.py: request send to the first streamed token; prompt / TTFT); llama-server's own rate kept as server_prefill_tps / client wall between the first and last streamed token, (usage - 1) / t; llama-server's own rate kept as server_decode_tps | 1 |
| llama.cpp UD-Q4_K_M | 64K | `20261217-200414-llamarc-plain-65536` | llama-server HTTP (race_client, client clock), UD-Q4_K_M, KV f16, plain, `{"cache_prompt": false, "fa": "on", "ignore_eos": true, "kv": "f16", "n_batch": 2048, "n_ubatch": 512, "ngl": 99, "slots": 1, "temperature": 0}` | client wall (race_client.py: request send to the first streamed token; prompt / TTFT); llama-server's own rate kept as server_prefill_tps / client wall between the first and last streamed token, (usage - 1) / t; llama-server's own rate kept as server_decode_tps | 1 |
| llama.cpp UD-Q4_K_M (drafted) | 2K | `20261217-195618-llamarc-mtp-2048` | llama-server HTTP (race_client, client clock), UD-Q4_K_M, KV f16, draft-mtp, `{"cache_prompt": false, "fa": "on", "ignore_eos": true, "kv": "f16", "n_batch": 2048, "n_ubatch": 512, "ngl": 99, "slots": 1, "temperature": 0} -md mtp-Qwen4-35B-A3B-Q8_0.gguf --spec-type draft-mtp --spec-draft-n-max 2` | client wall (race_client.py: request send to the first streamed token; prompt / TTFT); llama-server's own rate kept as server_prefill_tps / client wall between the first and last streamed token, (usage - 1) / t; llama-server's own rate kept as server_decode_tps | 1 |
| llama.cpp UD-Q4_K_M (drafted) | 16K | `20261217-200042-llamarc-mtp-16384` | llama-server HTTP (race_client, client clock), UD-Q4_K_M, KV f16, draft-mtp, `{"cache_prompt": false, "fa": "on", "ignore_eos": true, "kv": "f16", "n_batch": 2048, "n_ubatch": 512, "ngl": 99, "slots": 1, "temperature": 0} -md mtp-Qwen4-35B-A3B-Q8_0.gguf --spec-type draft-mtp --spec-draft-n-max 2` | client wall (race_client.py: request send to the first streamed token; prompt / TTFT); llama-server's own rate kept as server_prefill_tps / client wall between the first and last streamed token, (usage - 1) / t; llama-server's own rate kept as server_decode_tps | 1 |
| llama.cpp UD-Q4_K_M (drafted) | 64K | `20261217-200723-llamarc-mtp-65536` | llama-server HTTP (race_client, client clock), UD-Q4_K_M, KV f16, draft-mtp, `{"cache_prompt": false, "fa": "on", "ignore_eos": true, "kv": "f16", "n_batch": 2048, "n_ubatch": 512, "ngl": 99, "slots": 1, "temperature": 0} -md mtp-Qwen4-35B-A3B-Q8_0.gguf --spec-type draft-mtp --spec-draft-n-max 2` | client wall (race_client.py: request send to the first streamed token; prompt / TTFT); llama-server's own rate kept as server_prefill_tps / client wall between the first and last streamed token, (usage - 1) / t; llama-server's own rate kept as server_decode_tps | 1 |
| mlx-vlm | 2K | `20261217-121322-mlxvlm-2048` | mlx-vlm Python (ref.py), W4, KV bf16, plain, `prefill_step 2048` | Python perf_counter wall (tools/ref.py: input array built before t0, ends at the first yielded token) / Python perf_counter wall over the yielded tokens, (N-1)/(t_last - t_first) | 7 |
| mlx-vlm | 16K | `20261217-134008-mlxvlm-16384` | mlx-vlm Python (ref.py), W4, KV bf16, plain, `prefill_step 2048` | Python perf_counter wall (tools/ref.py: input array built before t0, ends at the first yielded token) / Python perf_counter wall over the yielded tokens, (N-1)/(t_last - t_first) | 7 |
| mlx-vlm | 64K | `20261217-121633-mlxvlm-65536` | mlx-vlm Python (ref.py), W4, KV bf16, plain, `prefill_step 2048` | Python perf_counter wall (tools/ref.py: input array built before t0, ends at the first yielded token) / Python perf_counter wall over the yielded tokens, (N-1)/(t_last - t_first) | 1 |
| mlx-vlm (drafted) | 2K | `20261217-172929-mlxvlm-mtp-b3-2048` | mlx-vlm Python (mlxspec.py), W4, KV bf16, mtp, `block 3` | Python perf_counter wall (array built before t0; ends at the first yielded token) / Python perf_counter wall over the yielded tokens ((N-1)/(t_last-t_first)) | 1 |
| mlx-vlm (drafted) | 16K | `20261217-173019-mlxvlm-mtp-b3-16384` | mlx-vlm Python (mlxspec.py), W4, KV bf16, mtp, `block 3` | Python perf_counter wall (array built before t0; ends at the first yielded token) / Python perf_counter wall over the yielded tokens ((N-1)/(t_last-t_first)) | 1 |
| mlx-vlm (drafted) | 64K | `20261217-173414-mlxvlm-mtp-b3-65536` | mlx-vlm Python (mlxspec.py), W4, KV bf16, mtp, `block 3` | Python perf_counter wall (array built before t0; ends at the first yielded token) / Python perf_counter wall over the yielded tokens ((N-1)/(t_last-t_first)) | 2 |
| mometal | 2K | `20261217-165444-mometal-exact-2048` | mometal HTTP server (race_client), W4, KV 16, plain, `--kv-bits 16 --invariant --ane-models off --no-pld --no-dflash` | client wall (time.time from request send to the first non-empty SSE text; prompt / TTFT) / client wall between the first and last SSE text, (usage - 1) / t; server-logged rate kept as server_decode_tps | 1 |
| mometal | 16K | `20261217-165731-mometal-exact-16384` | mometal HTTP server (race_client), W4, KV 16, plain, `--kv-bits 16 --invariant --ane-models off --no-pld --no-dflash` | client wall (time.time from request send to the first non-empty SSE text; prompt / TTFT) / client wall between the first and last SSE text, (usage - 1) / t; server-logged rate kept as server_decode_tps | 1 |
| mometal | 64K | `20261217-170456-mometal-exact-65536` | mometal HTTP server (race_client), W4, KV 16, plain, `--kv-bits 16 --invariant --ane-models off --no-pld --no-dflash` | client wall (time.time from request send to the first non-empty SSE text; prompt / TTFT) / client wall between the first and last SSE text, (usage - 1) / t; server-logged rate kept as server_decode_tps | 2 |
| mometal (drafted) | 2K | `20261217-134309-mometal-rec-df-2048` | mometal HTTP server (race_client), W4, KV engine default, dflash+pld, `--ane-unaligned --dflash dflash2` | client wall (time.time from request send to the first non-empty SSE text; prompt / TTFT) / client wall between the first and last SSE text, (usage - 1) / t; server-logged rate kept as server_decode_tps | 1 |
| mometal (drafted) | 2K | `20261217-165527-mometal-exact-df-2048` | mometal HTTP server (race_client), W4, KV 16, dflash, `--kv-bits 16 --invariant --ane-models off --no-pld --dflash dflash2` | client wall (time.time from request send to the first non-empty SSE text; prompt / TTFT) / client wall between the first and last SSE text, (usage - 1) / t; server-logged rate kept as server_decode_tps | 1 |
| mometal (drafted) | 16K | `20261217-165839-mometal-exact-df-16384` | mometal HTTP server (race_client), W4, KV 16, dflash, `--kv-bits 16 --invariant --ane-models off --no-pld --dflash dflash2` | client wall (time.time from request send to the first non-empty SSE text; prompt / TTFT) / client wall between the first and last SSE text, (usage - 1) / t; server-logged rate kept as server_decode_tps | 1 |
| mometal (drafted) | 16K | `20261217-175440-mometal-rec-df-16384` | mometal HTTP server (race_client), W4, KV engine default, dflash+pld, `--ane-unaligned --dflash dflash2` | client wall (time.time from request send to the first non-empty SSE text; prompt / TTFT) / client wall between the first and last SSE text, (usage - 1) / t; server-logged rate kept as server_decode_tps | 4 |
| mometal (drafted) | 64K | `20261217-170645-mometal-exact-df-65536` | mometal HTTP server (race_client), W4, KV 16, dflash, `--kv-bits 16 --invariant --ane-models off --no-pld --dflash dflash2` | client wall (time.time from request send to the first non-empty SSE text; prompt / TTFT) / client wall between the first and last SSE text, (usage - 1) / t; server-logged rate kept as server_decode_tps | 1 |
| mometal (drafted) | 64K | `20261217-175804-mometal-rec-df-65536` | mometal HTTP server (race_client), W4, KV engine default, dflash+pld, `--ane-unaligned --dflash dflash2` | client wall (time.time from request send to the first non-empty SSE text; prompt / TTFT) / client wall between the first and last SSE text, (usage - 1) / t; server-logged rate kept as server_decode_tps | 4 |
| mometal CLI (drafted) | 2K | `20261217-181207-mometal-cli-df-2048` | mometal bench CLI (canonical text), W4, KV engine default, dflash, `--ane-unaligned --dflash dflash2` | engine wall (steady_clock around the GPU-synced prefill, includes the first token) / engine wall (steady_clock over the decode loop; N tokens after the first, no EOS stop) | 3 |
| mometal CLI (drafted) | 16K | `20261217-181843-mometal-cli-df-16384` | mometal bench CLI (canonical text), W4, KV engine default, dflash, `--ane-unaligned --dflash dflash2` | engine wall (steady_clock around the GPU-synced prefill, includes the first token) / engine wall (steady_clock over the decode loop; N tokens after the first, no EOS stop) | 2 |
| mometal CLI (drafted) | 64K | `20261217-182453-mometal-cli-df-65536` | mometal bench CLI (canonical text), W4, KV engine default, dflash, `--ane-unaligned --dflash dflash2` | engine wall (steady_clock around the GPU-synced prefill, includes the first token) / engine wall (steady_clock over the decode loop; N tokens after the first, no EOS stop) | 4 |

</details>
<!-- /canon:results -->

The M4 Max rows of 2026-12-16 on the legacy prompts (section 1) are superseded by the rows above; they stay in
`results.jsonl` and in the git history of this page.

## 6. Correctness

How closely eryth follows mlx-vlm's numerics (bf16 rounding points, router tie-break, argmax, per-layer error) is
described in [`docs/correctness.md`](correctness.md). Those comparisons, and the teacher-forced token agreement
figures that were on this page, used prompts that are not public; their rows are not in `results.jsonl`. They will
be redone on the canonical prompt set.
