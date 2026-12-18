# Benchmarks

Speed of Qwen4-35B-A3B, eryth against mlx-vlm and llama.cpp on the same machine. This page gives the method, the
prompts, the machine, the exact software and weights, the commands with every flag that was set, and the results.
Every number in the result tables is a row in [`results.jsonl`](../results.jsonl); the results section lists the
timestamps of those rows. Where something was not recorded, the page says so.

Status, 2026-12-16:

- From now on every benchmark uses one canonical prompt set, `eryth-prompts-v1` (section 1): public text from pinned
  URLs, tokenized with the model's own tokenizer at a pinned revision, at seven lengths from 2K to 1M tokens, the
  same token ids for every engine on every machine. `tools/bench.sh` refuses prompt files outside the set unless
  told otherwise and records the prompt's SHA-256 in every row.
- The only numbers published here are the M4 Max rows of 2026-12-16. Their prompts are public and pinned (the
  legacy set in section 1, rebuilt from public files with matching hashes) but are not the canonical set, so every
  M4 Max value is marked "legacy prompts, rerun pending".
- Numbers measured on an M4 Pro and an M5 Max were published here earlier. Their prompts were made from text that
  is not public (earlier development versions of this repository's source files, internal notes), several id files
  were overwritten later, and some were made at a commit that was not recorded, so nobody can rebuild them. Those
  numbers and their rows have been taken out of this page, the README, the charts and `results.jsonl` (they remain in
  the git history). The M4 Pro and M5 Max numbers will be published after the rerun on the canonical set.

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

It prints `[eryth] prefill N tokens in S s (X tok/s)` and `[eryth] decode 127 tokens in S s: X tok/s` on stderr
(without `--quiet`), and with `--results -` one JSON row on stdout with `prefill_tps` and `decode_tps`. The M4 Max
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

All values are tok/s. Row timestamps are 2026-12-16, UTC-5. Every eryth, mlx-vlm and llama-server value is a single
run.

### M4 Max, 4-bit weights (legacy prompts, rerun pending)

![Decode and prefill tok/s on the M4 Max](perf-m4max.svg)

| prompt | decode, eryth | decode, mlx-vlm | decode, llama-bench | decode, llama-server | prefill, eryth | prefill, mlx-vlm | prefill, llama-bench | prefill, llama-server |
|---|---|---|---|---|---|---|---|---|
| 2K | 125.8 | 75.6 | 70.1 | 69.3 | 1,438 | 1,288 | 1,308 | 1,219 |
| 16K | 124.0 | 64.9 | 56.7 | 61.7 | 1,218 | 1,195 | 925 | 958 |
| 64K | 113.6 | 45.4 | 52.3 | 50.8 | 954 | 905 | 799 | 784 |
| 128K | 109.1 | 31.7 | 47.2 | 45.8 | 899 | 835 | 768 | 738 |

Prompt tokens: eryth, mlx-vlm and llama-server 2,044 / 16,380 / 65,535 / 131,071 (the same legacy id files, section
1); llama-bench 2,048 / 16,384 / 65,536 / 131,072 (synthetic). Both llama.cpp columns use the UD-Q4_K_M GGUF. The
chart shows llama-bench.

- No value comes from a contended row. Four runs were contended and redone: llama-bench 2K (`XprotectService` 73%),
  eryth 64K (`launchd` 23%), llama-bench 64K (`launchd` 32%) and mlx-vlm 128K (`searchpartyd` 31%). The contended
  runs stay in `results.jsonl`.
- The llama-bench 16K decode value has a standard deviation of 5.6 tok/s over its 2 runs (`decode_tps_sd`).
- The weights are not the same size. MLX 4-bit quantizes every matrix to 4 bits, while the UD-Q4_K_M GGUF keeps the
  dense layers and the output head at 8 bits. Counted from the tensor sizes in the file headers
  (`tools/active_bytes.py`), llama.cpp reads about 3.2 GB of weights per token against 1.9 GB for eryth and mlx-vlm.
  That is an estimate of logical weight bytes, not measured memory traffic, and how much of the decode gap to
  llama.cpp it accounts for was not measured.
- Decode stays nearly flat with depth in eryth because attention above 2,048 keys is sparse: the model's own indexer
  picks 512 blocks of 4 tokens to attend to.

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

### Rerun on the canonical set

Pending: every engine above on the M4 Max, M4 Pro and M5 Max at every length of `eryth-prompts-v1` that fits in the
machine's memory, with the method of this page. Results will be added here with their rows; nothing measured on other
prompts will be published.

## 6. Correctness

How closely eryth follows mlx-vlm's numerics (bf16 rounding points, router tie-break, argmax, per-layer error) is
described in [`docs/correctness.md`](correctness.md). Those comparisons, and the teacher-forced token agreement
figures that were on this page, used prompts that are not public; their rows are not in `results.jsonl`. They will
be redone on the canonical prompt set.
