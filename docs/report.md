# eryth report

`eryth report` collects what a bug or speed report needs into one JSON object, prints it and writes it to a file.
Paste the file into the issue.

```
eryth report [--model DIR] [--quick] [--out FILE]
```

- `--model DIR`: the model snapshot. Default: the newest Qwen4-35B-A3B MLX snapshot (4-bit, then 8-bit) in the
  Hugging Face cache (`$HF_HUB_CACHE`, `$HF_HOME/hub` or `~/.cache/huggingface/hub`).
- `--quick`: one run per mode instead of 3 rounds.
- `--out FILE`: default `eryth-report-<unix time>.json` in the current directory.

The full sweep takes a few minutes on a Mac that holds the model in memory: every run is its own engine process,
which loads the weights.

## What it holds

The fields and their types are in [report-schema.json](report-schema.json); the server tests check them
(`server/tests/test_report.py`, run by `tools/ci/native.sh`).

- **`eryth`**: version, commit (from the build; null for a build outside a git checkout), and how it was installed:
  `brew`, `pip` (the wheel, also through uv), `source` (`build/eryth` in a checkout) or `unknown`.
- **`machine`**: Mac model id, chip, CPU performance and efficiency cores, GPU cores (`system_profiler`), RAM,
  macOS, `iogpu.wired_limit_mb` (0 means the macOS default), power source (`ac`, `battery`, `ups`), swap in use,
  thermal pressure (what macOS throttles on: `nominal`, `moderate`, `heavy`, ...) at the start and the end, the
  names of other processes (not eryth or its children: the server's engine, the sweep's runs) that used at least 5%
  of the GPU over a 1 s sample at the start or the end, and `probe_errors`: each probe that failed, by name. A
  failed probe gives null, never a default: `gpu_busy_processes` is null when either sample failed.
- **`model`**: the Hugging Face repo and revision (from the snapshot path), `model_type`, the SHA-256 of
  `config.json`, quantization bits and group size, weights in GB (null, with the error in `probe_errors`, when a
  weight file's size can't be read), and the drafters the engine finds for it (as
  `eryth drafters --list` does): the MTP head's file name and SHA-256 (or `builtin`: in the model's own files), the
  DFlash dir's name and the SHA-256 of its `config.json` and `model.safetensors`.
- **`presets`**: what `eryth presets --json --model DIR` resolves each preset to on this Mac, the default preset's
  settings and why (`settings.why`).
- **`sweep`**: the modes on one fixed public prompt, greedy, 128 tokens.

## The sweep

The prompt is `eryth-prompts-v1` at 2K (1,792 tokens, the same ids as the [benchmarks](benchmarks.md); the binary
holds them, `server-rs/data/eryth-prompts-v1-ids_2048.txt`). The modes: `--exact-plain`, the default (the preset),
`--mtp 1`, `--mtp 2` and `--mtp 3` when an MTP head is found, `--dflash` when a DFlash drafter is found, and
`--draft auto` when both are.

Untimed warm-up runs come first, one per set of weights the modes read: `--exact-plain` (the model), `--mtp 1`
(the MTP head) and `--dflash` (the DFlash drafter), each when found, so the weights are in the page cache before
the first timed run. A warm-up that fails is not a run: its error is the first in its mode's `errors`.
Then 3 rounds (1 with `--quick`). Round k runs the modes in order starting at mode k, so no mode always runs
first. Each row gives the median, min and max of prefill and decode tok/s over the runs that worked,
the acceptance (accepted over drafted tokens, all runs), the SHA-256 of the tokens (one id per line), whether
every run gave the same tokens, and whether they match `--exact-plain`'s of the same round (`first_diff`: the
first token that differs; both null in `--exact-plain`'s own row).
`claims_exact` is the mode's own claim: a mismatch is a bug only where it is true. A run that fails, or whose
result row lacks a field or has the wrong type, counts in `failed` with its error in `errors`.

## Privacy

The report holds no absolute path, no host name and no prompt of the user's. The model is named by repo and
revision, drafters by file name, other processes by name only. Every string and key is also scrubbed, engine and
tool messages included: the model dir becomes `<model>`, the DFlash dir `<dflash>`, the MTP head `<mtp>`,
`$ERYTH_CACHE` `<cache>`, the temp dir (`$TMPDIR`) `<tmp>`, the home directory `~`; any other absolute path then
becomes `<path>`, and the host name `<host>`. A path starts at a `/`, a `~/` or a `~user/` after anything but a
path character (a space, any quote, `=`, the start, `file://`; only the `//` of an http or https URL is kept), and
`/Users/`, `/Volumes/`, `/private/`, `/var/folders/` and `/Library/` start one wherever they are.
Limits: a host name of 1-3 letters (say `m4`) is left as it is, since it is also a word of the report
(`Apple M4`); in an unknown path, words after a space in its last component stay.
The tests put the model, the drafters, the cache, the temp dir and the home dir outside `/Users`, make the engine
fail with messages that name them (macOS's error text included), and check that none of them, the user name, the
host name, `/Users/`, `/Volumes/`, `/private/`, `/var/folders/` or `/tmp/` appears anywhere in the report.

## The server: GET /report

`eryth server` answers `GET /report` with the same object without `sweep`, plus `server`: the `preset`, `settings`
and `ctx` its engine reported (`null` until it has loaded; `ready` says which). The model section (with the
drafter hashes) is computed on the first request and kept once it is made without errors; until then each request
computes it again and reports the errors. One report is made at a time (each takes over a second, most of it the
GPU sample): a request that comes meanwhile gets 503 (`unavailable_error`) and can try again.
