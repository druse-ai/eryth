# eryth report

`eryth report` collects what a bug or speed report needs into one JSON object, prints it and writes it to a file.
Paste the file into the issue.

```
eryth report [--model DIR] [--quick] [--out FILE]
```

- `--model DIR`: the model snapshot, Qwen4-35B-A3B or Muse Glimmer 1.5. Default: the newest snapshot in the
  Hugging Face cache (`$HF_HUB_CACHE`, `$HF_HOME/hub` or `~/.cache/huggingface/hub`) of Qwen4-35B-A3B MLX 4-bit,
  then 8-bit, then Muse Glimmer 1.5 INT4.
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
- **`model`**: the Hugging Face repo and revision (from the snapshot path), `model_type`, the `shape` (layers,
  hidden size, vocabulary, experts: null for a dense model; from `config.json`'s `text_config` when it has one), the
  SHA-256 of `config.json`, quantization bits and group size (`quantization`, or `quantization_config`), weights in
  GB (null, with the error in `probe_errors`, when a weight file's size can't be read), and the drafters the engine
  finds for it (as `eryth drafters --list` does): the MTP head's file name and SHA-256 (or `builtin`: in the model's
  own files), the DFlash dir's name and the SHA-256 of its `config.json` and `model.safetensors`.
- **`presets`**: what `eryth presets --json --model DIR` resolves each preset to on this Mac, the default preset's
  settings and why (`settings.why`). Muse Glimmer has no presets: `{"default": "none", "settings": null, "all": {}}`.
- **`sweep`**: the modes on one fixed public prompt, greedy, 128 tokens.

`model_type` picks the engine, as the binary does (`src/models.mm`): `muse_glimmer` is Muse Glimmer, anything else
the Qwen4 engine. Its modes, prompt ids and result row differ (below).

## The sweep

The prompt is `eryth-prompts-v1` at 2K (1,792 tokens), built with the model's own tokenizer and chat template: the
ids of the [benchmarks](benchmarks.md) (`server-rs/data/eryth-prompts-v1-ids_2048.txt`) for Qwen4, those of
[Muse Glimmer's](muse-glimmer.md) (`server-rs/data/eryth-prompts-v1-glimmer-ids_2048.txt`, pinned by
`tools/prompt_set/glimmer_manifest.json`) for Glimmer. The binary holds both. The first mode is the plain one, no
drafting. The modes:

- **Qwen4**: `--exact-plain`, the default (the preset), `--mtp 1`, `--mtp 2` and `--mtp 3` when an MTP head is
  found, `--dflash` when a DFlash drafter is found, and `--draft auto` when both are.
- **Muse Glimmer**: `plain` (no flags: its CLI drafts only when given `--dflash`), and when its DFlash 2 drafter is
  found, `--dflash` (with prompt lookup and, on M5 and later, tensor-op verify: what `eryth server` does by
  default), `--dflash --pld 0` (no prompt lookup) and `--dflash --fast-verify 0` (verify bit-identical to plain
  greedy). [muse-glimmer-dflash.md](muse-glimmer-dflash.md) explains each.

Untimed warm-up runs come first, one per set of weights the modes read: the plain mode (the model), `--mtp 1`
(the MTP head) and `--dflash` (the DFlash drafter), each when found, so the weights are in the page cache before
the first timed run. A warm-up that fails is not a run: its error is the first in its mode's `errors`.
Then 3 rounds (1 with `--quick`). Round k runs the modes in order starting at mode k, so no mode always runs
first. Each row gives the median, min and max of prefill and decode tok/s over the runs that worked,
the acceptance (accepted over drafted tokens, all runs; null for Muse Glimmer, whose row has no totals), tokens per
verify round (all runs that drafted), the SHA-256 of the tokens (one id per line), whether every run gave the same
tokens, and whether they match the plain mode's of the same round (`matches_exact_plain`; `first_diff`: the
first token that differs; both null in the plain mode's own row).
`claims_exact` is the mode's own claim: a mismatch is a bug only where it is true. Qwen4's comes from its row's
`settings.exact`; Muse Glimmer's is true for plain decoding and for drafted runs whose row says no verify pass ran
as tensor ops (`knobs.fast_verify` 0: `--fast-verify 0`, or a GPU without tensor ops). A run that fails, or whose
result row lacks a field or has the wrong type (a Glimmer row must also say `model_type` `muse_glimmer`), counts in
`failed` with its error in `errors`.

## Privacy

The report holds no path, no host or user name and no prompt of the user's. The model is named by repo and
revision, drafters by file name, other processes by name only. `eryth report` and the server's report make
the model dir absolute (symlinks resolved) before their engine probes see it, so a relative `--model` is found in
their text like any other. Every string is scrubbed, engine and tool messages included
(`server-rs/src/report_scrub.rs`), in four steps:

1. **Known paths** become placeholders: the model dir `<model>`, the DFlash dir `<dflash>`, the MTP head `<mtp>`,
   `$ERYTH_CACHE` `<cache>`, the temp dir (`$TMPDIR`) `<tmp>`, the home directory `~`. A placeholder keeps one
   file name after it (`<model>/config.json`); a longer path becomes `<model>/<path>`, and nothing after `~` is
   shown (`~/<path>`).
2. **Names**: the host name (in full and its first label), the ComputerName and LocalHostName (`scutil`) become
   `<host>`, the user name `<user>`, as whole words. A name of 3 characters or fewer (`m5`, `max`) is also a
   word of the report, so it is replaced only with the same case and only in free-text fields: every field but
   the ones eryth writes from probes and constants (`machine.chip`, `sweep.rule`, the hashes, ...; the list is
   `STRUCTURED` in the source). `Apple M4 Max` survives on a Mac named `max`; on one named `Max`, a reason that says
   `M4 Max` reads `M4 <host>`. Keys are never renamed. When a lookup fails (an unset name is no failure),
   `probe_errors` says so and every free-text field reads `<withheld>`, since the name could be in it.
3. **Every other path, failing closed.** Text splits into tokens at whitespace only, so a path never takes the
   words after it and a quote in a file name never ends it (`/a/O'Brien.pdf` gives `<path>`). A token becomes
   `<path>` when it holds `/`, `\`, a Unicode character that looks like one (U+2044, U+2215, U+2216, U+29F5,
   U+FE68, ...), one of these encoded, or `~` before a name (`~bob`, `~.ssh`), and is not on the allow-list. Encoded
   means an HTML entity (`&#47;`, `&#x002F;`, `&sol;`, `&amp;#47;`), percent-encoded (`%2F`, `%252F`, `%u002F`,
   `%E2%88%95`) or quoted-printable in capitals (`=2F`); an encoded `~` counts too. The brackets and quotes around
   the path and the punctuation after it stay, and so does a label (`NSFilePath=<path>`, `smb:<path>`,
   `open(<path>)`) that an absolute path, or after `=` a `user@host:/path`, follows. Anything else before the first slash goes with the path
   (`Client(AcmeCorp)/x`, `AcmeCorp,Inc/x` and `bob@nas.local:/x` give `<path>`). The allow-list: slashes alone,
   `draft/verify`, `accepted/drafted`, `prefill/decode`, `application/json`, `text/event-stream`, `and/or`, `n/a`,
   `I/O`; a fraction (`1/2`, `~2/3`); a unit ratio (`tok/s`, `~10/s`, `5GB/s`); `eryth` or a version over a version
   (`eryth/0.4.1`, `v0.1/0.2`); a repo id `mlx-community/NAME` or `meta-models/NAME`; and https URLs on
   `huggingface.co` and `github.com` that are the host alone, `github.com/druse-ai/eryth` or its `/issues`, or one of
   those two orgs or their repos on `huggingface.co`, also after a label (`url=https://github.com/druse-ai/eryth`).
   Any other path or query on the two hosts is cut (`https://github.com/<path>`), and any other URL becomes
   `http:<path>` and so on.
4. **Names of other users and machines** become `<name>` where their form shows them: `bob@nas.local`, and what
   follows `host=`, `hostname=`, `user=` or `username=` (or `:`) with no space between, unless it is a number,
   `localhost`, `127.0.0.1`, `0.0.0.0`, or `true`, `false`, `none` or `null`. A size or a version after `@` is no
   host (`decode@2K`).

Limits, the forms that still show a name:

- A path with spaces keeps the words between its spaces that hold no `/`: `/Volumes/Disk/My File.txt` gives
  `<path> File.txt`, and a folder's name can show: `/Volumes/Client AcmeCorp Data/x` gives
  `<path> AcmeCorp <path>`.
- A label before an absolute path stays, also when it is a machine's name: `nas:/x` gives `nas:<path>`.
- A classic Mac (HFS) path has no slash and stays whole: `Macintosh HD:Users:bob:secret`.
- A file, machine or user name alone, in no form of step 4, stays: `AcmeCorp.pdf`, `no route to bobs-nas.local`,
  `host: nas`, `10.0.0.7`.
- This Mac's and the user's own names are found only as macOS spells them: the same name with its accents as
  separate characters (Unicode NFD, as some file systems store it) stays when it stands outside a path.
- Any other encoding stays: Base64, `bob%40nas.local`, `=2f` in small letters.

A model repo outside `mlx-community` and `meta-models` shows as `<path>`.

The tests put the model, the drafters, the cache, the temp dir and the home dir outside `/Users`, run with a
relative `--model`, make the engine fail with messages that name them (macOS's error text included) and print
every form above with a marker word in it, and check that none of them, the marker, the user and machine names,
`models--`, `/Users/`, `/Volumes/`, `/private/`, `/var/folders/` or `/tmp/` appears anywhere in the report, and
that the allow-listed text, every preset reason in `src/presets.mm` and Muse Glimmer's settings text in
`src/glimmer_serve.mm` stay as they are.

## The server: GET /report

`eryth server` answers `GET /report` with the same object without `sweep`, plus `server`: the `preset`, `settings`
and `ctx` its engine reported (`null` until it has loaded; `ready` says which). The model section (with the
drafter hashes) is computed on the first request and kept once it is made without errors; until then each request
computes it again and reports the errors. One report is made at a time (each takes over a second, most of it the
GPU sample): a request that comes meanwhile gets 503 (`unavailable_error`) and can try again. A report not done
after 120 s (a probe or a drafter hash that hangs, as on a stuck volume) gives 504 (`timeout_error`) and frees the
next request, which does not wait for the stuck one. Every probe stops reading a child's output 2 s after the child
exits, even if a process it left behind holds the pipe open.
