# eryth: rules for every agent (Claude, Codex, Kimi, ...)

eryth is a native Metal inference engine for one model at a time (now Qwen4-35B-A3B) on Apple Silicon, with an
OpenAI-compatible server in the same binary. The repo is public: write for outside readers.

## Docs describe the project as it is now
- Write in the present tense, for a reader new to the repo. No timestamps, no account of what was tried in what
  order, no notes about other agents or sessions. History goes in git commits.
- Budgets: README 3-4 KB, any other doc 15 KB or less. When a doc goes over its budget, cut it instead of adding a
  section. Row-level evidence goes in a data file (JSONL) that the doc links to.
- Missing data: record it on the next run, or leave it out. Don't write "X was not recorded".
- Experiments that lost: delete the code and leave a short paragraph in `docs/design.md` with the measured reason.
- One name for one thing. If a word could mean two things, define both once and use different words.
- Every number in a doc matches the code or data it describes. When you change a constant or a default, search the
  docs for the old value. Two docs that explain the same number give the same cause.
- A maintainer reads every changed doc before it is released.

## Benchmarks compare like with like
- Headline tables compare the same kind of mode: plain against plain, drafted against drafted. Show every other
  engine's fastest mode, lossy ones included, with a column for how far its output matches its own plain greedy
  output (or its KL against a reference).
- If a result is a tie within noise, say so.
- Time every engine on the same clock, at the same place.
- At least 3 interleaved repeats per cell, in rotated order, on the same machine and day. Publish the median and the
  spread. A single run is labelled N=1 with the measured run-to-run spread.
- Write down the rule that picks each cell's number, make the code do exactly that, and apply it to every engine.
- Every engine gets the same warm-up and cache handling. No cache clears or cold starts inside one engine's timed
  region that another engine skips.
- Disclose any default that trades other resources for speed (a busy-waiting CPU core, a raised wired limit) next to
  the table it helps, and report tokens per joule.
- Every script behind a published number is in this repo and runs without private hosts or paths. If a script can't
  be published, its numbers aren't either.

## Measurement tools fail closed
- A probe that fails or returns nothing marks the row as contended and records which probe failed. A missing
  reading never counts as idle.
- Run every gate immediately before launch: pause, check, take the baselines, start. Nothing sleeps in between.
- Parse structured tool output (ioreg, plists, JSON) one object at a time.
- A reference run states its mode explicitly (for example, drafting off) and asserts it in its result.

## Code follows the spec, not the hardware's tolerance
- Follow the language and platform rules even where today's hardware forgives breaking them (Metal vector
  alignment, for example). If the data can't meet the rule, copy it into a buffer that does, or use the packed type.
- Check the model's `config.json` at load, and stop with a clear error on a mismatch.
- Diagnostic outputs refuse modes they can't record. They never write a truncated file.
- Every bug fix comes with a test that fails before the fix. State tests (snapshots, caches, rollback) branch,
  restore and compare everything the state affects.
- Files the project writes meet the alignment its own reader needs for its fast path.
- Keep source files small enough to review: split a file by subsystem before it passes about 1,500 lines, instead
  of appending to it.
- C, C++ and Objective-C: own every resource with RAII (buffers, mappings, file handles), check every `snprintf`
  return or build strings with `std::string`, and build CI with `-Wformat-truncation` and AddressSanitizer.
- Messages between our own processes (stdin JSON lines, HTTP between our parts) are validated against a written
  schema on the receiving side, with wrong types rejected, not defaulted.

## Enforce the rules in CI, not only in this file
Prose rules decay across long sessions and many agents. Every rule here that a script can check is a CI gate that
fails the build:
- Doc size budgets (README and each `docs/*.md`).
- Every script or file a doc names exists in the repo.
- One version: the package metadata, the crate and `--version` agree.
- File length ceiling for source files.
- GPU tests run with `MTL_SHADER_VALIDATION=1`; C++ tests build with AddressSanitizer.
- The measurement tools' fail-closed unit tests.
- Generated doc sections regenerate with no diff.
A rule that can't be checked by a script stays here, and an outside review checks it before each release.

## Data and naming
- Never rename with a blind search and replace across data files. Fix result rows with a script that records what it
  changed.
- Keep the version in one place. Update ROADMAP when a release ships.
- A size claim says which build it means (stripped or not).
