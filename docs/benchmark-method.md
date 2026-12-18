# Benchmark method

How a benchmark row is run and judged clean. What is measured, the engines and the results are in
[benchmarks.md](benchmarks.md). `tools/bench_compare.sh` runs one machine's table; each row runs through
`tools/rowguard.py` inside the GPU lock, `tools/bench.sh` samples the machine with `tools/machine_state.py`, and
`tools/rowannotate.py` merges the verdict into the row.

## Machine

- Run on mains power. Set `iogpu.wired_limit_mb` explicitly (by default macOS lets the GPU wire about 75% of RAM)
  and record it; every state file starts with the model id, chip, cores, memory, macOS version and wired limit.
- On a dedicated benchmark Mac, disable the macOS analysis agents in both `gui/$UID` and `user/$UID`
  (`spotlightknowledged`, `photoanalysisd`, `mediaanalysisd`, `cloudphotod`, `corespotlightd`, `biomesyncd`,
  `searchpartyuseragent` and their helpers, and `system/com.apple.icloud.searchpartyd`) and reboot: `launchctl disable` takes full effect only at the next login, and until then XPC events
  relaunch them.
- No copies, builds or scheduled jobs during a run. A transfer that cannot wait runs outside the GPU lock at
  background priority (`taskpolicy -b`).
- Laptops throttle when rows run back to back: give them `{"rest_s": 60, "gpu_temp_max": 60}` in
  `tools/rowguard.conf` (gitignored, read on every row).

## One GPU lock per Mac

Every GPU job on the Mac holds the same lock file, `~/.cache/gpu.lock` (`GPU_LOCK`), through `lockf -k`. Without
`-k`, `lockf` deletes the file on exit, the next waiter creates a new one, and two jobs run at once. Hold the lock
only around GPU work, never around transfers or builds, and until the row's whole process tree has exited.

## Before a row

`tools/bench_compare.sh` waits up to `GATE_MAX` (900 s) for a 1-minute load under `LOADMAX` (1.5), no macOS media or
knowledge analyser running, swap at most 2 GB and normal memory pressure (`tools/memgate.inc`). Then `rowguard.py`,
inside the lock, waits up to 600 s until all of these hold together:

- swap at most 2 GB and memory pressure level 1 (normal);
- GPU utilization 0 for 3 s, with no process gaining more than 50 ms of GPU time between polls;
- over the last 10 s, all other processes together under 50% of one core and the system disk under 20 MB/s;
- thermal pressure nominal, and either `rest_s` seconds since the previous row ended or the hottest GPU sensor below
  `gpu_temp_max` C. A missing sensor reading never counts as cool.

If they do not hold in time, the attempt is refused (exit 75) and nothing runs.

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
- **thermal:** the row started above nominal thermal pressure.

Desktop apps listed in `pause_during_row` (paths under `/Applications` only) are stopped with SIGSTOP for the row
and always continued after it, also after an exception or a signal; `rowguard.py --cont-leftovers` continues apps a
killed guard left stopped. After the command exits, its leftovers get SIGTERM, then SIGKILL after 30 s.

## Repeats and the pick rule

- Each row gets up to `TRIES` (3) attempts. A failed gate, a refusal and a contended row each count as one. Contended
  rows stay in the results file, marked; a row with no clean attempt is listed in `failed.txt` and the script exits 1.
- A published value is one attempt: the last clean attempt of one configuration at one length (N=1). If no attempt is
  clean, the last one is used and marked †.
- Where several configurations of one engine fill a cell, the cell takes the clean one with the highest decode, and
  prefill comes from the same attempt. The same rule applies to every engine.

## Clocks

Time on the client and label every clock: each row records `prefill_clock` and `decode_clock`, and a server's own
reported rate is kept in a separate field. A GPU-time value is marked as such and never mixed into a wall-clock
column unmarked.

## What each row records

`machine_state` (5 s samples: load, memory pressure, swap, GPU utilization, disk MB/s, the busiest processes, SMC
temperatures, thermal pressure, system power and `energy_j` for tokens per joule), the guard's evidence per process
(`cpu_evidence`, `foreign_cpu`, `foreign_gpu_ms`, `disk_evidence`, `foreign_disk`, `idle_pre`), the thermal state at
the start and the worst during the row, and swap and `vm_stat` deltas around it.

## Known limits

- One attempt per cell, with the engines in a fixed order at each length, not interleaved.
- Warm-up is recorded for eryth and mlx-vlm only; the HTTP-server engines' warm-up is not in their rows.
- A GPU-utilization probe that returns nothing counts as idle.
- With `pause_during_row` set, the guard can wait up to `pause_min_run_s` (20 s) after the gates pass and before the
  start, without checking them again.
- macOS credits GPU time to processes late, so a short foreign GPU job is caught only by the new-client rule; a new
  client still alive with no GPU time is recorded, not flagged.
- Under a GUI terminal, helpers' responsible pid is the terminal app, so helpers count as foreign. Run over ssh.
- The 5 s sampler sees only the six busiest processes per sample; the per-pid verdict comes from `rowguard.py`.
