# Benchmark method

How a benchmark row is run and judged clean. What is measured, the engines and the results are in
[benchmarks.md](benchmarks.md). `tools/bench_compare.sh` runs one machine's table; each row runs through
`tools/rowguard.py` inside the GPU lock, `tools/bench.sh` samples the machine with `tools/machine_state.py`, and
`tools/rowannotate.py` merges the verdict into the row. The harness behind the published tables is in
[tools/bench/](../tools/bench/) (see [Harness](#harness)).

## Machine

- Run on mains power. Set `iogpu.wired_limit_mb` explicitly (by default macOS lets the GPU wire about 75% of RAM)
  and record it; every state file starts with the model id, chip, cores, memory, macOS version and wired limit.
- On a dedicated benchmark Mac, disable the macOS analysis agents with `tools/bench/quiet-daemons.sh`, in both
  `gui/$UID` and `user/$UID` (`spotlightknowledged`, `photoanalysisd`, `mediaanalysisd`, `cloudphotod`,
  `corespotlightd`, `biomesyncd`, `searchpartyuseragent` and their helpers, and
  `system/com.apple.icloud.searchpartyd`), and reboot: `launchctl disable` takes full effect only at the next login,
  and until then XPC events relaunch them.
- No copies, builds or scheduled jobs during a run. A transfer that cannot wait runs outside the GPU lock at
  background priority (`taskpolicy -b`).
- Laptops throttle when rows run back to back: give them `{"rest_s": 60, "gpu_temp_max": 60}` in
  `tools/rowguard.conf` (gitignored, read on every row).

## One GPU lock per Mac

Every GPU job on the Mac holds the same lock file, `~/.cache/gpu.lock` (`GPU_LOCK`), and holds it only around GPU
work, never around transfers or builds, and until the row's whole process tree has exited. `tools/gpu_queue.py`
(shell side `tools/gpu_queue.inc`) decides how each job waits for it, the same way in every script:

- When a GPU job queue is installed (`GPU_QUEUE_CMD`, or the first line of `~/.cache/gpu.queue`, names a command
  whose help names `--bench`), each row is `QUEUE --bench --name LABEL -- python3 tools/rowguard.py ...`. The queue
  holds the lock, waits for a quiet machine, pauses or deprioritizes the services its policy names, and writes a
  contention record for the job (the contract is in `tools/job_record.py`).
- Otherwise each row is `lockf -k LOCK ... python3 tools/rowguard.py ...`. Without `-k`, `lockf` deletes the file
  on exit, the next waiter creates a new one, and two jobs run at once.
- Inside a running queue job (`P_JOB_ID` and `P_JOB_RECORD` set, e.g. a block of rows queued as one job by
  `block.sh`) a row takes no lock: the job holds it, and a second `lockf` on it would wait for itself forever.

Every row records how it was queued (`queue_mode`: `<queue> --bench`, `lockf`, `none`).

## Before a row

`tools/bench_compare.sh` waits up to `GATE_MAX` (900 s) for a 1-minute load under `LOADMAX` (1.5), no macOS media or
knowledge analyser running, swap at most 2 GB and normal memory pressure (`tools/memgate.inc`). Then `rowguard.py`,
inside the lock, pauses the listed desktop apps (below), then waits up to 600 s until all of these hold together:

- swap at most 2 GB and memory pressure level 1 (normal);
- GPU utilization 0 for 3 s, with no process gaining more than 50 ms of GPU time between polls;
- over the last 10 s, all other processes together under 50% of one core and the system disk under 20 MB/s;
- thermal pressure nominal, and either `rest_s` seconds since the previous row ended or the hottest GPU sensor below
  `gpu_temp_max` C. A missing sensor reading never counts as cool.

A probe that fails or returns nothing (`ioreg`, `ps`, `vm_stat`, `sysctl`, thermal pressure) never counts as idle or
zero: the gate stays closed and the refusal names the probe. If the gates do not hold in time, the attempt is refused
(exit 75) and nothing runs. The row's baselines (per-process GPU time, CPU seconds and disk bytes, system disk and swap
I/O) are taken right after the gates pass, and the command starts at once. The order is pause, gates, baselines,
start.

## During a row

The row's own processes are the command's pid, its descendants and its process group, plus system helpers whose
macOS responsible pid belongs to the row (for example `MTLCompilerService` compiling the row's shaders). Every other
process is foreign, whatever its name, including another job of the same engine. A row is contended when any of
these is true:

- **CPU:** a foreign process uses more than 5% of one core on average over the row (from its cumulative CPU seconds,
  not `ps` %CPU), or more than 3 CPU seconds in a row shorter than 60 s;
- **GPU:** a foreign process gains more than 50 ms and more than 1% of the row's wall time of GPU time, or opens a GPU
  client during the row and gains GPU time or exits before the row ends;
- **disk:** a foreign process moves more than 200 MB over the row or more than 50 MB/s over any 10 s window; I/O no
  readable process accounts for gets the same limits plus 0.5 MB/s of allowance;
- **thermal:** the row started above nominal thermal pressure;
- **probe:** a probe failed during the row (`contended_probe`). Every failure is listed in `probe_failures` with its
  phase and count;
- **job record:** in a queue job, the queue's contention record over the row's window says so
  (`contended_job_record`, below).

In a queue job, `rowguard.py` still runs every check above, and after the row's tree has exited it reads the job's
record (`P_JOB_RECORD`: samples of every process outside the job, 1 s apart). It waits up to 3 s for a sample that
ends at or after the row end, takes the samples whose interval overlaps the row (a sample across an edge counts
whole), and judges them by the record's thresholds, or where it has none by rowguard's: a foreign process using over 5% of one
core on average or over 3 s in a row shorter than 60 s (per process from `top`, aggregate if absent), foreign GPU over 50 ms, foreign disk over 200 MB. The row is
contended when rowguard's own rule (`contended_rowguard`) or the window (`contended_job_record`) says so: the record
can add contention, never remove it. A record that is missing, malformed or does not cover the window adds nothing
and says why in `job_record.error`. The record as read (with its sha256) and the window's samples are kept next to
the row's rowguard file.

Desktop apps listed in `pause_during_row` (paths under `/Applications` only) are stopped with SIGSTOP before the gates
run (the pause can wait up to `pause_min_run_s`, 20 s) and again every 2 s, and always continued after the row, also
after an exception or a signal; `rowguard.py --cont-leftovers` continues apps a killed guard left stopped. After the command exits, its leftovers get SIGTERM, then SIGKILL after 30 s.

## Repeats and the pick rule

- Each row gets up to `TRIES` (3) attempts. A failed gate, a refusal and a contended row each count as one. Contended
  rows stay in the results file, marked; a row with no clean attempt is listed in `failed.txt` and the script exits 1.
- A published value is one attempt: the last clean attempt of one configuration at one length (N=1). If no attempt is
  clean, the last one is used and marked †.
- Where several configurations of one engine fill a cell, the cell takes the clean one with the highest decode, and
  prefill comes from the same attempt. The same rule applies to every engine.

## Clocks

Time on the client (`tools/bench/race_client.py` for servers) and label every clock: each row records
`prefill_clock` and `decode_clock`, and a server's own reported rate is kept in a separate field. A GPU-time value is
marked as such and never mixed into a wall-clock column unmarked.

## What each row records

`machine_state` (5 s samples: load, memory pressure, swap, GPU utilization, disk MB/s, the busiest processes, SMC
temperatures, thermal pressure, system power and `energy_j` for tokens per joule), the guard's evidence per process
(`cpu_evidence`, `foreign_cpu`, `foreign_gpu_ms`, `disk_evidence`, `foreign_disk`, `idle_pre`), the thermal state at
the start and the worst during the row, swap and `vm_stat` deltas around it, `queue_mode`, and in a queue job the
`job_record` block: job id, services present and paused, the record's foreign CPU, GPU and disk over the row, whether
the window was covered, and `mem_bw` (memory bandwidth per process is not measured without root; the record keeps
swap I/O and foreign page-ins as proxies).

## Known limits

- One attempt per cell, with the engines in a fixed order at each length, not interleaved.
- Warm-up is recorded for eryth and mlx-vlm only; the HTTP-server engines' warm-up is not in their rows.
- macOS credits GPU time to processes late, so a short foreign GPU job is caught only by the new-client rule; a new
  client still alive with no GPU time is recorded, not flagged.
- Under a GUI terminal, helpers' responsible pid is the terminal app, so helpers count as foreign. Run over ssh.
- The 5 s sampler sees only the six busiest processes per sample; the per-pid verdict comes from `rowguard.py`.

## Harness

[tools/bench/](../tools/bench/) holds the scripts that made the published rows. Paths, lock files and machine labels
(`m4max`, `m4pro`, `m5max`) are settings, documented in `env.inc`.

- Row runners: `comp_driver.sh` (mometal and filliptm), `fair_driver.sh` (recommended and exact modes, CLI rows,
  llama-server and mlx-vlm drafters), `e022_driver.sh` (eryth 0.2.2), `canon_driver.sh` (eryth through
  `tools/bench_compare.sh`), `block.sh` (one GPU job for a block of rows). They share `env.inc`, `locks.inc`
  (`tools/gpu_queue.inc`) and `rowlib.inc` (gate, queue, `tools/rowguard.py`, retries, per-try evidence).
- Row commands: `race_client.py` (servers), `mlxspec.py` (mlx-vlm with a drafter), `clibench.sh` with
  `clibench_parse.py` and `tokcheck/` (bench CLIs, input ids checked), `mombench.sh`, `llm_preflight.py` (two chat
  requests before a long server run; exit 1 on a failed check).
- Rows to tables: `merge_canon.py` (with `thermal_rescan.py` and `stream_lossless.py`), `canon_table.py`,
  `make_tables.sh`, `first_div.py`; then `tools/canon_publish.py --import`.
- Setup: `setup_comp.sh` (competitors at the measured commits), `quiet-daemons.sh`.

To reproduce one Mac's rows:

```sh
export HOSTKIND=m4max W=~/canon MODEL4=<mlx-community 4-bit snapshot>   # more settings: tools/bench/env.inc
python3 tools/prompts.py build --out $W/prompts
tools/bench/setup_comp.sh
tools/bench/comp_driver.sh speed streams
tools/bench/fair_driver.sh smoke rec streams cli llfast mlxfast q40 exact llrc
E=$W/eryth022 tools/bench/e022_driver.sh build pre rows
```

Then copy `$W/out/<phase>/` to `<record>/raw/$HOSTKIND/<phase>/` and `.scratch/state/` to `<record>/state/$HOSTKIND/`,
and run `merge_canon.py`, `make_tables.sh` and `tools/canon_publish.py --import` on the record. `merge_canon.py`
holds the run's commits, weights and invalidated run ids; edit them for a new run.
