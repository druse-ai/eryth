# Benchmark method: keeping a Mac quiet

A reference for how we isolate a Mac, verify a benchmark row was not disturbed, and record what else happened while it ran. For prompt construction, exact engine commands, and published speed tables, see [benchmarks.md](benchmarks.md).

At 125.8 tok/s plain decode on Qwen4-35B-A3B 4-bit (2,044 prompt tokens, MacBook Pro Mac16,6, Apple M4 Max 16-core CPU / 40-core GPU, 48 GB, 546 GB/s rated, macOS 26.6.2; about 8 ms per token, roughly 1.0 s for the 127 timed decode intervals; [README.md](../README.md)), machine state moves the numbers: back-to-back thermal throttling slowed M4 Max MacBook Pro rows by 11%, and about 25 GB of swap on the M4 Pro MacBook Pro halved `mlx-vlm` prefill speed. Every rule below comes from a failure observed during our 2026-12-16 and 2026-12-17 benchmark runs. Counts from the 2026-12-17 canonical 0.2.1 pass come from an in-progress snapshot on 2026-12-17; no final 0.2.1 run totals or 0.2.1 speed numbers are published here.

## 1. Machines

The incidents and counts in this document come from three Apple Silicon Macs, all on mains power during the runs:

| Machine | Model ID | Chip | CPU cores | GPU cores | Memory | Rated bandwidth | macOS | `iogpu.wired_limit_mb` |
|---|---|---|---|---|---|---|---|---|
| MacBook Pro (M4 Max) | Mac16,6 | Apple M4 Max | 16 (12 Performance + 4 Efficiency) | 40 | 48 GB | 546 GB/s | 26.6.2 (25G83) | 40960 |
| MacBook Pro (M4 Pro) | Mac16,7 | Apple M4 Pro | 14 (10 Performance + 4 Efficiency) | 20 | 48 GB | 273 GB/s | 26.7.3 (25G342) | 40960 |
| Mac Studio (M5 Max) | Mac17,14 | Apple M5 Max | 18 (6 Super + 12 Performance) | 40 | 128 GB | 614 GB/s | 27.2 (26B118) | 122880 |

Model identifier, chip, core counts, memory, macOS version, and `iogpu.wired_limit_mb` are read from each machine and written to the first line of every state file. Bandwidth values are Apple's rated numbers, not measurements. By default (`iogpu.wired_limit_mb=0`), macOS lets the GPU wire roughly 75% of RAM (about 36 GB on a 48 GB Mac), so we raise the limit explicitly and record it with every run.

## 2. Failure modes observed

- **macOS analysis daemons (2026-12-16 and 2026-12-17).** On the M4 Max MacBook Pro (2026-12-16), `spotlightknowledged` took 43-60% CPU (584 launches) even with Spotlight indexing turned off (`mdutil -a -i off` does not cover it) and the job disabled in the `gui/` domain, because it launches from `user/`. An entire earlier pass (17:13-17:53) had `spotlightknowledged` holding a full CPU core throughout and was superseded. Even after disabling it in both `gui/` and `user/`, XPC events relaunched it to 100% CPU within the hour (585 runs) on the M4 Max MacBook Pro, and back to 100% CPU mid-benchmark hours later on the M5 Max Mac Studio. On the M5 Max Mac Studio (2026-12-16), `mediaanalysisd` took about 108% CPU for a minute mid-run, with `cloudphotod` and `photoanalysisd` also present. On 2026-12-17, the M5 Max Mac Studio's canonical rerun had every row over 5 minutes contended, driven by `corespotlightd` at 156% CPU (504 CPU-minutes; CoreSpotlight's per-app index, untouched by `mdutil -a -i off`), `searchpartyd` at 40-80% CPU (Find My network scanning, a root daemon), `biomesyncd`, and `launchd` relaunch churn.
- **Scheduled cleanup job (2026-12-17).** On the M5 Max Mac Studio, a periodic cleanup `LaunchAgent` running `git fetch` and repository API calls fired mid-row and left foreign processes inside timed windows.
- **Same-engine overlap hidden by name filtering (2026-12-17).** Between 10:16:17 and 10:16:45 on the M5 Max Mac Studio, two `eryth` rows from a separate job ran on the GPU during a 2K server row of another engine. The other job had killed its `lockf` holder while its row loop kept running, releasing the shared GPU lock early. The row-level contention check ignored processes by name, and `eryth` was on the ignore list, so the collision passed the check. The affected row was invalidated by run ID and the whole 2K block was redone under one exclusive lock hold. On the same day (14:40-14:42) on the M4 Max MacBook Pro, another `eryth` job overlapped a 64K `llama.cpp` row while our row held both lock files; swap went from 0.2 GB to 10.5 GB while it ran, and the PID-based guard caught the overlap and retried the row once the GPU was idle and swap cleared.
- **Split and duplicate lock files (2026-12-17).** Plain `lockf` deletes the lock file on exit, so the next waiter creates a new inode and two holders run concurrently on different files. On the M4 Max MacBook Pro, a tuning job overlapped a benchmark row that way. Separately, holding only an older per-repo lock file overlapped a job holding `~/.cache/gpu.lock` on the same machine. Conversely, holding the GPU lock during a 69 GB GGUF weight transfer blocked ten queued jobs for about 45 minutes.
- **Large file moves and side jobs (2026-12-16).** A 313 GB file move ran at roughly 300 MB/s on the M5 Max Mac Studio during two Qwen4 GGUF long-context runs, and a `pytest` suite ran on the M4 Pro MacBook Pro during engine work. Neither was recorded by the runs themselves.
- **Swap from an idle process (2026-12-17).** On the M4 Pro MacBook Pro, the machine carried about 25 GB of swap until an idle 23 GB voice server was quit around 12:00; that swap halved `mlx-vlm` prefill speed.
- **Laptop thermal throttling (2026-12-17).** Back-to-back rows on the M4 Max MacBook Pro pushed GPU sensors to 74-104 C and frequently into `moderate` or `heavy` thermal pressure, running 11% slower. Engines at the same prompt length also started in mismatched states: at 16K, `llama-server` and another engine's row started at `heavy` pressure while `eryth` started at `nominal`.
- **Missing server timings (2026-12-16 audit of 2026-11-24 rows).** Earlier long-session rows against a server that sends no `timings` field contained no speed measurements at all because the client harness only summed server timings.
- **Silent runtime defaults (2026-12-16).** A long `mlx-vlm` run started with prefix caching off (`APC_ENABLED=0`): across 157 requests it got 0 cached tokens and spent 2.6 hours of a 3.9-hour run re-reading the same context (spotted at turn 23 of 30 in one session), whereas `llama.cpp` caches by default. On the same day, Qwen4-35B-A3B (1M native context, 60 GB at 8 bits) was launched with an older 131K context copied from a previous run and hit `context_overflow` at turn 23 of 30, forcing a redo at 1M. In addition, `mlx-vlm` disables thinking unless `--enable-thinking` is passed, and `llama.cpp` (commit `add4be3`) disables flash attention for Qwen4-35B-A3B on Metal even with `-fa on` (`llama-server` logs the fallback; `llama-bench` still prints `flash_attn: 1`, see [benchmarks.md](benchmarks.md#runtime-behaviour-to-know-about)).

## 3. Checklist

### One GPU lock per Mac, always `lockf -k`

Every GPU job on a Mac takes `~/.cache/gpu.lock`. Any script that also acquires a legacy per-repo lock takes `~/.cache/gpu.lock` first. Always pass `-k` so `lockf` keeps the file on exit instead of unlinking it and splitting waiters onto separate inodes. Take the lock only around GPU work, never around network transfers, copies, or builds. Hold the lock until every descendant process of the row has exited.

### Start only on an idle GPU and clean memory

Inside the lock, before starting the benchmark command, `rowguard.py` polls every 0.5 s until every pre-start gate holds continuously for 3 s (`GPU_IDLE_S = 3`):

- `ioreg -r -d 1 -c IOAccelerator` reports `"Device Utilization %"` equal to 0.
- `ioreg -l -w0 -r -c AGXDeviceUserClient` shows no other process gaining more than 50 ms of `accumulatedGPUTime` in a poll step (`FOREIGN_GPU_MS = 50`).
- `sysctl vm.swapusage` shows `used <= 2048` MB (2 GB) and `sysctl -n kern.memorystatus_vm_pressure_level` equals `1` (normal), unless `ALLOW_SWAP=1` is set explicitly.
- The thermal gate passes (below).

If the machine does not clear these checks within 600 s (`GPU_IDLE_MAX = 600`), `rowguard.py` refuses the row with exit code 75 without running the command. Before and after each row, we also record `swap_mb_start`, `swap_mb_end`, `mem_pressure_level_start`, and `vm_stat` deltas (`Swapins`, `Swapouts`, `Pageins`, `Pageouts`, `Compressions`, `Decompressions`).

### Judge contention by process ID tree, never by name

`rowguard.py` starts the benchmark command in its own session and process group (`start_new_session=True`). Every 1 s it scans `ps -Ao pid=,ppid=,pgid=,pcpu=,time=,command=` and builds the row's own set from the command's PID, all descendants followed via `ppid`, all processes sharing `pgid == p.pid`, and previously recorded PIDs of the row. Any other `eryth` process or benchmark job sits outside the tree and is treated as foreign regardless of its name.

For system helpers spawned by `launchd` (such as `MTLCompilerService` compiling Metal shaders), `rowguard.py` queries macOS `responsibility_get_pid_responsible_for_pid` via `ctypes`. A helper is counted as `own_helpers` only when its responsible PID is inside the row's tree, or equals `rowguard.py`'s own responsible PID while every descendant of that responsible PID belongs to `rowguard.py`'s own wrapper chain or the row's tree. Under `ssh` with `nohup`, the outermost `lockf` is its own responsible PID, so this matches exclusively; inside a GUI terminal, the terminal app is the shared responsible PID, so helpers stay foreign.

After the command exits, `rowguard.py` waits up to 15 s for any recorded leftover PID (verified against the first 60 characters of its command to guard against PID reuse) to exit on its own, sends `SIGTERM` to the process group and leftovers after 15 s, and sends `SIGKILL` after 30 s. Only then is the lock released.

### Judge foreign CPU by measured CPU seconds, not `ps` %CPU peaks

`ps` `%CPU` is a decaying short-window estimate that exaggerates brief bursts. In a probe on 2026-12-17 (30 s each, with and without a 1 Hz `ps -Ao` poll):

- On the M5 Max Mac Studio, `sysmond` rose from 0.26 to 0.94 CPU s (about 3% average), while `ps` reported a 20.7% peak. Earlier `sysmond` peaks of 20-46% had flagged rows on that machine.
- On the M4 Max MacBook Pro, `sysmond` rose from 0.11 to 0.49 CPU s, with a 10.2% `ps` peak.

Our own polling was triggering the old 20% peak rule. Likewise, `node_exporter` uses about 50 ms of CPU per scrape on the M4 Pro MacBook Pro even though it can look busy in a single 5 s `ps` sample.

`rowguard.py` snapshots cumulative `ps TIME` for every PID before launching the command, tracks the delta per PID across the row (starting from the pre-start snapshot for existing PIDs, or `0.0` for PIDs created during the row or reused for a different command prefix), and divides by wall duration. A process outside the row's tree, wrapper chain, and `own_helpers` is flagged foreign if its average exceeds 5% of one core (`CPU_AVG_MAX = 5`; the condition also tests `dur < 60 and used > 3` CPU seconds, `CPU_S_MAX = 3`). The `ps` `%CPU` peak is kept only in `cpu_evidence` for inspection.

### Judge foreign GPU clients by GPU time and new clients

Every 2 s during the row (and once right before and after), `rowguard.py` sums `accumulatedGPUTime` per PID across `AGXDeviceUserClient` entries in `ioreg`. A PID outside the row's tree is flagged if it gains both more than 50 ms (`FOREIGN_GPU_MS = 50`) and more than 1% of the row's wall time (`max(50, 10 * wall_s)` ms), which keeps an idle GUI session's `WindowServer` and `loginwindow` under threshold.

Because macOS credits `accumulatedGPUTime` lazily (observed on the M4 Pro MacBook Pro: 99% utilization with no process gaining time for several seconds, followed by 4.4 s credited at once), `rowguard.py` also records `foreign_gpu_clients_new`: any PID outside the row's tree that was absent before start and opened an `AGXDeviceUserClient` during the row. A new client is placed in `foreign_gpu_clients_new_flagged` and marks the row contended only if it gained GPU time (`accumulatedGPUTime > 0`) or exited before the row ended (absent from the post-row `AGXDeviceUserClient` snapshot); a new client still alive with 0 ns GPU time is recorded only (changed at 17:50 on 2026-12-17). Rows also record `own_gpu_ms` and whether per-process GPU attribution saw nonzero own time.

### Quiet macOS analysis daemons (and expect respawns until login or reboot)

On dedicated benchmark Macs (not daily-driver machines), we disable the background analysis agents in both `gui/$UID` and `user/$UID` via `launchctl disable`: `spotlightknowledged`, `spotlightknowledged.updater`, `photoanalysisd`, `mediaanalysisd`, `cloudphotod`, `corespotlightd`, `corespotlightservice`, `managedcorespotlightd`, `biomesyncd`, and `icloud.searchpartyuseragent`. On the system domain, `sudo launchctl disable system/com.apple.icloud.searchpartyd` targets the Find My network daemon.

System Integrity Protection refuses `launchctl bootout` for these jobs, and `launchctl disable` only stops already-loaded jobs completely after the next login or reboot; until then, XPC events relaunch them. To bridge the gap without logging out or rebooting, the script installs a permanent user `LaunchAgent` (`RunAtLoad`, never removed automatically) that runs every 20 s and sends `SIGSTOP` to `spotlightknowledged`, `photoanalysisd`, `mediaanalysisd`, `cloudphotod`, `mediaanalysisd-access`, `corespotlightd`, `biomesyncd`, and `searchpartyuseragent` (leaving out `spotlightknowledged.updater`, `corespotlightservice`, and `managedcorespotlightd`, as well as the root `searchpartyd` daemon; a stopped process still exists, so `launchd` does not respawn it, and it uses no CPU). Spotlight search may hang while they are frozen. After an unattended reboot with no GUI login, `launchctl print-disabled` on `user/$UID` can report them as enabled even while none run; re-running the disable script re-applies the state.

### Pause chatty user apps during a row and always resume them

On machines that keep desktop apps open, `rowguard.py`'s `Pauser` accepts `pause_during_row` executable path prefixes from `rowguard.conf`. Only prefixes starting with `/Applications/` are accepted, so system daemons and telemetry exporters are never paused. Before a row starts (and again every 2 s in case a helper spawns mid-row), matching processes receive `SIGSTOP` and their PIDs are written to `~/.cache/rowguard.paused`. Once the row's whole tree has exited, they receive `SIGCONT` and the timestamp is saved to `~/.cache/rowguard.paused_cont_at`.

Resume runs in four places: on normal completion after the tree exits, if spawning the command raises an exception, through `atexit`, and from a signal handler installed for `SIGTERM`, `SIGINT`, and `SIGHUP` before re-raising with `SIG_DFL`. Because `SIGKILL` cannot be trapped, every `Pauser` startup first checks `~/.cache/rowguard.paused` and any stopped (`T*`) process under the configured `/Applications/` prefixes and sends `SIGCONT`, logging any recoveries in `paused_leftover_continued`. Between rows, `pause_min_run_s` (default 20 s) enforces a minimum running window before the next row stops the app again, recording any wait in `pause_wait_s`.

### Defer background jobs while the GPU lock is held

Our cleanup `LaunchAgent` (ticking every minute; normal passes run `git fetch` and repository API checks) skips normal passes on all three Macs while `~/.cache/gpu.lock` is held; the low-disk aggressive pass still runs. This deferral is deployed on all three benchmark Macs and is not yet committed to our cleanup script. Avoidable copies, moves, and builds stay off the machine during benchmarks. When a file transfer is unavoidable, it runs outside the GPU lock at background priority (`taskpolicy -b`), extracts into a temporary directory, and renames finished files into place.

### Cool down laptops and record thermal state

`rowguard.py`'s `Thermal` gate reads SMC CPU and GPU temperatures and the macOS thermal pressure level (`nominal`, `moderate`, `heavy`, `trapping`, `sleeping`) without `sudo` through [tools/machine_state.py](../tools/machine_state.py) (its `SMC` and `ThermalPressure` probes). It reads `rowguard.conf` on every row so a running driver picks up changes.

A row may start only when thermal pressure is `nominal` (or unavailable) and either `rest_s` seconds have elapsed since the previous row's process tree exited (mtime of `~/.cache/rowguard.last_row_end`) or the hottest GPU sensor reads below `gpu_temp_max` C. On the M4 Max MacBook Pro, `rest_s` is 60 s and `gpu_temp_max` is 60 C. While the GPU is power-gated, its SMC sensors read near 0 and are dropped; an absent reading never counts as cool, so the 60 s rest is what governs in practice.

Each row records `thermal_start` (pressure, GPU C, CPU C, seconds since last row) and `thermal_max_during` (sampled every 2 s). Pressure rising during a long prompt (for example, a 64K `mlx-vlm` row on the M4 Max MacBook Pro moved from `nominal` to `moderate` at 99 C GPU) is recorded without failing the row because the gate evaluates the start. A row started above `nominal` gets `contended_thermal` and is retried. On the M4 Max MacBook Pro thermal redo, competitors ran first and `eryth` ran last at each length so `eryth` never received the cooler slot by ordering alone.

### Sample the machine every 5 s for the whole run

[tools/bench.sh](../tools/bench.sh) runs [tools/machine_state.py](../tools/machine_state.py) (`sample --interval 5 --until-pid`) beside every row, and our long drivers also sample across the entire run. Samples include load average, memory pressure free %, swap, wired and compressed GB, GPU device and renderer utilization %, GPU memory in use (`ioreg`), `pmset` thermal and performance warnings, disk MB/s (`iostat`), top 6 processes by CPU, and (without `sudo`, via `ctypes` to IOKit, CoreFoundation, and libSystem) SMC CPU/GPU temperatures, IOKit HID PMU and SSD temperatures, fan RPM, thermal pressure, SMC system watts (`PSTR`) and DC input (`PDTR`), battery state every 60 s, and optional ambient temperature and wall watts via `MACHINE_STATE_AMBIENT_URL`.

The `summary` step outputs min/mean/max values, trapezoidal `energy_j` (for tokens per joule), and `foreign_procs_cpu_ge20` with processes reduced to program names only. Full command lines remain in local `.scratch/state/` files and are not published.

### Retry disturbed rows up to 3 times, else mark them

The published [tools/bench_compare.sh](../tools/bench_compare.sh) runs up to `TRIES` attempts (default 3) per row. Before each attempt, it waits on `gate` (1-minute load `< LOADMAX`, default 1.5, and none of the four analysis daemons `spotlightknowledged`, `mediaanalysisd`, `photoanalysisd`, `cloudphotod`, up to `GATE_MAX` 900 s, with no `ps >= 20%` check) and `memgate` from [tools/memgate.inc](../tools/memgate.inc) (swap `<= SWAP_MAX_MB`, default 2048 MB, and normal memory pressure level 1, up to `MEMGATE_WAIT` 900 s, unless `ALLOW_SWAP=1`). It then runs [tools/bench.sh](../tools/bench.sh) inside `lockf -k` (`GPU_LOCK`, default `~/.cache/gpu.lock`) under [tools/rowguard.py](../tools/rowguard.py) (unless `NO_ROWGUARD=1`), writing a per-try `rowguard/<label>.tN.json`, and annotates the appended row with [tools/rowannotate.py](../tools/rowannotate.py) (setting `contended` from `contended_pid_rule` or `contended_thermal` for v5 rows, keeping `bench.sh`'s flag in `contended_name_rule`). A `gate` or `memgate` timeout, a `rowguard.py` exit-75 refusal, or a contended row each counts as a try and is retried; contended rows stay in `results.jsonl`, and rows still contended or refused in all `TRIES` tries (as well as failed commands or rows without speeds) are listed in `failed.txt` and cause exit 1. (Our unpublished 2026-12-17 row runner still pre-gates on 1-minute load `< LOADMAX` and `ps >= 20%` CPU with a name ignore list, skipping a row on `GATE_MAX` timeout instead of retrying; inside the lock it retries exit 75 and contended rows up to `TRIES` times, including the name rule on earlier pre-v5 rows, and copies extra per-try evidence files with a `.tN` suffix.) For each configuration and length, the ledger lists every attempt and keeps the last clean one (prefill and decode from the same attempt), or the last attempt marked `†` if none is clean. Where several configurations of one engine fill one table cell (flag variants such as `--no-keep-warm`, or mlx-vlm draft block 2 and 3), [tools/canon_publish.py](../tools/canon_publish.py) shows the clean one with the highest decode; the rows list under each table names the configuration of every cell. Since 17:15 on 2026-12-17, exactness for drafted modes is also measured rather than taken from flags: a drafted mode on an exact target keeps `speculative-exact-target` only when every recorded stream matches its own plain greedy stream on the same host (uncompared modes sit in `unverified` tables, and any divergence puts the mode in `lossy`).

### Record speed client-side and label every clock

Do not rely on server-reported timings alone. For HTTP servers, our streaming client records `prefill_tps` as prompt tokens divided by time to the first streamed token, `decode_tps` as `(completion tokens - 1)` divided by time from the first streamed token to the last, and `client_wall_s` for the full request, while saving the server's own reported rate separately. Every merged row records `prefill_clock` and `decode_clock` so GPU-only timings (such as a CLI printing GPU ms for prefill) are never silently mixed with wall-clock timings. Check the first row of any new server for speed before running a long batch.

### Preflight runtime defaults and pin prompts

Before a long server run, `llm_preflight.py` sends two chat requests (the second extending the first), saves `preflight.json`, and exits 1 if any check fails:

- `timings`: response includes `timings.predicted_n` and `predicted_ms`, or `usage.completion_tokens`.
- `thinking` (with `--thinking`): reply contains `reasoning_content` or `<think>`.
- `cache`: second request's `timings.cache_n` or `usage.prompt_tokens_details.cached_tokens` is at least `--min-cache-frac` (default 0.8) of the first prompt's tokens. (For single-prompt throughput rows in [benchmarks.md](benchmarks.md), prefix caching is explicitly disabled instead, such as `cache_prompt: false` on `llama-server`, so warm-up tokens are not reused.)
- `ctx`: when `--ctx` is set and `/props` exposes `n_ctx`, verifies `n_ctx >= --ctx`.

Set prefix caching, thinking, context length, KV type, and batch/ubatch explicitly in every driver, verify the chosen context fits the machine instead of copying an older run's setting, and read the server log of the first rows. [tools/bench.sh](../tools/bench.sh) also checks every `--ids` and `--chat-user` file against the pinned `eryth-prompts-v1` manifest SHA-256 and refuses unpinned files unless `ALLOW_UNPINNED=1`.

## 4. Cost and counts

### 2026-12-16 legacy M4 Max MacBook Pro pass

From [benchmarks.md](benchmarks.md): one earlier pass (17:13-17:53) was superseded because `spotlightknowledged` used a full CPU core throughout. In the subsequent 16-cell pass, 4 rows were contended and redone (`XprotectService` 73%, `launchd` 23%, `launchd` 32%, and `searchpartyd` 31%).

### 2026-12-17 canonical 0.2.1 pass (in-progress snapshot)

Before `rowguard.py` was added (at 13:25), 268 rows across the three Macs were re-evaluated offline using the 5 s machine-state samples (top 6 processes) and 15 s GPU-busy samples (on the M4 Pro MacBook Pro and M5 Max Mac Studio):

| Machine | Rows scanned | Contended (name rule) | Contended (strict PID rule) | Flipped to contended | Flipped to clean | Flipped (material rule) |
|---|---|---|---|---|---|---|
| MacBook Pro (M4 Max) | 84 | 15 | 54 | 39 | 0 | 6 |
| MacBook Pro (M4 Pro) | 104 | 25 | 81 | 56 | 0 | 9 |
| Mac Studio (M5 Max) | 80 | 11 | 56 | 47 | 2 | 14 |
| Total | 268 | 51 | 191 | 142 | 2 | 29 |

The strict offline rule flagged any foreign process at `>= 20%` CPU or GPU busy `> 0` in the sample before start; most flips came from `MTLCompilerService` (before responsible-PID attribution was added at 13:45) and the GPU tail of our own previous row. The material rule counted non-helper foreign processes, compilers or exporters inside the timed window, and pre-start GPU busy not explained by our previous row (6 of the 9 flips on the M4 Pro MacBook Pro were in two superseded phases).

Additional redos and flags recorded on 2026-12-17:

- **Collision block redo:** 1 invalidated 2K server row on the M5 Max Mac Studio; the entire 2K competitor block was redone under one exclusive lock hold.
- **Superseded fairness phases:** 2 early fairness phases were superseded and rerun (one aborted to add the memory gate, one recorded before `rowguard.py`).
- **Thermal rescan (at 15:15, before the thermal gate):** On the M4 Max MacBook Pro, 56 of 169 scanned rows started above `nominal` pressure (phases: A 18, B 10, C 4, D 2, COMP 5, FAIR 17). On the M4 Pro MacBook Pro and the M5 Max Mac Studio, 0 rows started above `nominal`. The redo queue on the M4 Max MacBook Pro covered 10 fairness cells (`llama.cpp` redoing the full paired triple), 5 competitor cells, canonical 16-bit KV cells at 16K-256K, and `eryth` 8-bit KV cells at 2K, 16K, 128K, 256K, and 512K. At 256K, a single `llama-bench` attempt took about 18 minutes.
- **Pre-CPU-seconds flag rate (after 15:15):** Roughly half of rows were flagged under the 20% `ps` peak rule across the three Macs: on the M4 Pro MacBook Pro, a single background desktop app (9 rows), another agent's `metal` builds (since moved off that machine), `launchd`, and `node_exporter`; on the M5 Max Mac Studio, `sysmond` and `node_exporter`; and on the M4 Max MacBook Pro, `launchd` and `PerfPowerServices`. App pausing was added first in v4 (about 15:50), followed by measured CPU seconds in v5 (16:44) and deferring normal cleanup passes. Between 16:44 and 17:20, the 5 s sampler's 20% `ps`-peak name rule still marked v5 rows contended (for example, `aned` at 26% on a 64K row on the M4 Max MacBook Pro, which v5 found not foreign by CPU seconds). From 17:20, the annotator keeps that check in `contended_name_rule` as a record only on v5 rows, and the merge script re-applies that verdict to earlier v5 rows; rows before v5 lack per-process CPU seconds for all processes and keep their original verdicts.

## 5. Tools

Published in this repository:

- [tools/bench_compare.sh](../tools/bench_compare.sh): runs the comparison table across prompt lengths. Pre-checks wait on 1-minute load (`LOADMAX` 1.5) and four analysis daemons (`spotlightknowledged`, `mediaanalysisd`, `photoanalysisd`, `cloudphotod`; `GATE_MAX` 900 s, with the `ps >= 20%` check removed), plus `memgate` from `tools/memgate.inc`. Each attempt runs `tools/bench.sh` inside `lockf -k` (`GPU_LOCK`, default `~/.cache/gpu.lock`) under `tools/rowguard.py` (unless `NO_ROWGUARD=1`), writes a per-try `rowguard/<label>.tN.json`, and annotates the row with `tools/rowannotate.py`. A `gate` or `memgate` timeout, an exit-75 refusal from `rowguard.py`, or a contended row each counts as a try and is retried up to `TRIES` (default 3) times.
- [tools/rowguard.py](../tools/rowguard.py): `rowguard.py` v5 wrapper for one benchmark row inside the GPU lock (idle-GPU, memory, and thermal pre-start gates with exit 75 on refusal; PID-tree, responsible-PID helper, measured CPU-seconds, and GPU-time / new-GPU-client checks; `SIGTERM`/`SIGKILL` cleanup of leftovers; optional `pause_during_row` for `/Applications/` apps in gitignored `tools/rowguard.conf` and `--cont-leftovers` for manual recovery after `SIGKILL`).
- [tools/rowannotate.py](../tools/rowannotate.py): annotates the last row of a results JSONL with `swap_mb_start`/`swap_mb_end`, `mem_pressure_level_start`, `vm_stat` deltas, the `rowguard.py` record, and thermal fields; for v5 rows, moves `bench.sh`'s flag to `contended_name_rule` (record only) and sets `contended` from `contended_pid_rule` or `contended_thermal` (pre-v5 rows keep the older OR including `bench.sh`'s flag).
- [tools/memgate.inc](../tools/memgate.inc): shell helpers sourced by `tools/bench_compare.sh` (`memgate` pre-check on swap `<= 2048` MB and normal memory pressure level 1 up to `MEMGATE_WAIT` 900 s unless `ALLOW_SWAP=1`; `vmsnap` and `vmrow` calling `tools/rowannotate.py`).
- [tools/bench.sh](../tools/bench.sh): checks pinned prompts against the manifest, samples machine state every 5 s, merges the summary, and replaces hostnames with hardware descriptions. Run standalone (or with `NO_ROWGUARD=1`), it still sets `contended` from the older `>= 20%` `ps`-peak name rule (`foreign_procs_cpu_ge20`) plus `foreign_at_start`; under `tools/bench_compare.sh`, `tools/rowannotate.py` overrides `contended` with the `rowguard.py` verdict and keeps `bench.sh`'s flag in `contended_name_rule`.
- [tools/machine_state.py](../tools/machine_state.py): stdlib-only Python 3.9+ sampler and summarizer for load, memory, GPU, disk, processes, temperatures, thermal pressure, power, and energy.
- [docs/benchmarks.md](benchmarks.md): prompt set, exact commands, and published results.

Not yet published in `tools/` (used in our 2026-12-17 harness): the 2026-12-17 row runner, `llm_preflight.py`, and the daemon-quieting setup script.

## 6. Known limits

- `tools/machine_state.py` sees only the 6 busiest processes per 5 s sample and skips `WindowServer` and `kernel_task`, so short bursts between samples and low-CPU GPU or disk work are missed by the 5 s sampler alone.
- Offline rescans cannot see a GPU-only foreign job that finishes between 5 s or 15 s samples; the 2026-12-17 2K collision was invalidated by run ID rather than relying only on the rescan.
- Shared system daemons such as `aned` (serving the Apple Neural Engine) are not child processes of the row. Under the older 20% `ps`-peak rule they could flag ANE-using rows; under `rowguard.py` v5, `aned` is flagged only if it averages more than 5% of one core over the row. In the observed case above (`aned` at 26% `ps` peak on a 64K M4 Max MacBook Pro row), v5 cleared it by CPU seconds.
- When `rowguard.py` v5 is layered over `tools/bench.sh`, since 17:20 on 2026-12-17 the row annotator sets `contended` from `contended_pid_rule` OR `contended_thermal` only (when `rowguard.rule` includes `foreign CPU by CPU seconds`); the 5 s sampler's 20% `ps`-peak flag is kept in `contended_name_rule` as a record only, and the merge script applies the same verdict to earlier v5 rows. Rows from before v5 keep the older OR that included the sampler's flag.
