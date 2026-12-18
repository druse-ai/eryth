# eryth serve protocol (engine <-> server), v1

v1 (eryth 0.2.0) adds token streaming: `generate` with `"stream": true`, and the `cancel` command. Without
`stream` every command behaves and replies as in v0 (eryth 0.1). `info` says `"protocol": 1` and `"stream": true`.

`eryth serve --model <dir> [--preset NAME] [--ctx N|auto] [--kv 8|16] [--nsg N] [--mtp-weights FILE|off]
[--dflash DIR|off] [--exact-plain] [--quiet] [--log-requests|--no-log-requests] [--no-nax] [--tune FILE|off]
[--dump-dir DIR]` loads the model once and reads commands from stdin, one JSON object per line, answering each with
one JSON line on stdout (logs go to stderr). The preset (default balanced, see Presets below) loads the drafters
`eryth drafters` made, if it finds them (docs/design.md, fast exact decoding), unless `--exact-plain`; without any it
prints one hint line to stderr (`--quiet` silences it).

Status lines on stderr, for a person watching: one when loading starts (with the preset), one when ready (load time,
preset, bits, context, KV bits, the default drafter), one per `generate` (a counter, the tokens in the state, how many
of them came from a restored snapshot or the state before rather than from `prefill` since then, prefill and decode
speed, MTP or prompt-lookup acceptance when it drafted, `stop`/`length`/`cancelled`) and one per refused command, e.g.
`[20:51:07] #12 prompt 16384 (cache 16000) prefill 2803 t/s · decode 128 @ 208.2 t/s · mtp2 acc 0.71 · stop`.
On when stderr is a terminal, else off; `--log-requests` / `--no-log-requests` decide, else `ERYTH_LOG=1|0`;
`--quiet` turns them off too. Never on stdout. `eryth server` runs its engine with `ERYTH_LOG=0` and writes its
own (docs/server.md). The OpenAI-compatible server (`eryth server`, `server-rs/`) owns tokenization, the chat
template, tool-call and reasoning parsing and the prompt cache; the engine only sees token ids.

All replies carry `"ok": true|false` and, on error, `"error": "<text>"`. Times are milliseconds, measured on the
engine side around GPU work (command buffer completion), not including the pipe.

| cmd | request fields | reply fields |
|---|---|---|
| `info` | | `model`, `bits`, `vocab`, `ctx`, `n_tokens` (tokens in the live state), `snapshots` (list of names), `mtp` (MTP head loaded), `mtp_default` (MTP drafts per pass of a greedy `generate` that names no drafter; 0 = none), `mtp_default_sampled` (the same for sampled requests), `dflash` (DFlash drafter loaded), `dflash_default` (DFlash drafts per pass at most of a greedy `generate` that names no drafter), `preset` and `settings` (see Presets below), `protocol` (1), `stream` (true), `kv_bits`, `bk_bits`, `kv_bytes_per_token`, `nax` (tensor-op prefill on), `gpu_alloc_bytes`, `snapshot_budget_bytes` |
| `reset` | | clears the live state (`n_tokens` 0) |
| `prefill` | `ids` (list of int), optional `path` (`batched` or `chunk8`; default by length: under 16 tokens `chunk8`) | appends to the live state; `n_tokens`, `prompt_n`, `prompt_ms` |
| `generate` | `max_tokens`, `temperature`, `top_p`, `top_k`, `min_p`, `seed`, `stop_ids` (list), optional `spec` (prompt-lookup draft length, 0-3) or `mtp` (MTP drafts per pass, 0-3; needs an MTP head) or `dflash` (DFlash drafts per pass at most, 0-7; greedy only; needs the drafter); a request that names none of them gets the defaults in `info` (so `"mtp": 0` asks for plain decoding); optional `draft` (`"none"`: plain; `"preset"`: the default), optional `stream` (bool, see below) | `ids` (generated, the stop id included if hit), `draft` (what drafted: `mtp`, `dflash`, `lookup` or `none`), `finish` (`stop`/`length`), `predicted_n`, `predicted_ms`, `n_tokens`; with drafts also `spec_drafted`, `spec_accepted`, `passes`, `gpu_draft_ms`, `gpu_verify_ms`, `drafted_at`/`accepted_at` (by draft position) |
| `snapshot` | `name` | saves the live state under `name`: KV of the attention layers up to `n_tokens`, the gated-delta recurrent and conv states, the QSA indexer state, PLE n-gram history, position (and the pending MTP row when an MTP head is loaded). Reply: `n_tokens`, `bytes`; `ok: false` with an error containing "memory" if it does not fit in the snapshot memory budget even after evicting the others |
| `restore` | `name` | the live state becomes the snapshot (snapshot kept). Reply: `n_tokens` |
| `truncate` | `n` | only if `n` equals the position of a snapshot or `n_tokens`; otherwise `ok: false` (the delta-net state cannot be rewound arbitrarily) |
| `drop` | `name` | frees a snapshot (`ok: false`, "no such snapshot", if there is none) |
| `cancel` | | `{"ok": true}`; stops a streaming `generate` (see below), otherwise a no-op |

**Snapshot sizes and the memory budget.** The replies of `info`, `reset`, `prefill`, `generate`, `snapshot`,
`restore`, `truncate` and `drop` carry `snapshot_bytes` (`{"name": bytes, ...}`, every snapshot the engine holds
after the command, at its current size) and, when the command evicted any, `evicted` (names). A snapshot grows when
the live state overwrites positions it still shares (copy-on-write). Before allocating such a copy, or a new
snapshot, the engine checks the device's allocated bytes plus the new allocation against a budget (the GPU working
set minus a reserve for activations; `QW_SNAP_BUDGET` / `QW_SNAP_HEADROOM` for tests) and evicts the least recently
used snapshots (created or restored) first; it never allocates past the budget for snapshots. A name missing from
`snapshot_bytes` is gone.

**Request validation.** A line that is not one JSON object, an `ids` / `stop_ids` that is not a list of integers, an
id outside the vocabulary, a non-integer or out-of-range `max_tokens`, `seed`, `top_k`, `spec`, `mtp`, `dflash` or `n`,
a `temperature`, `top_p` or `min_p` that is not a number, a `stream` that is not a boolean, a `draft` other than
`"preset"` or `"none"`, or `temperature` < 0, `top_p` outside (0, 1], `min_p` outside [0, 1] give `ok: false` with an error and leave the state unchanged. A field
that is null counts as absent. `seed` absent or null: random. A GPU command buffer that fails stops the engine (exit 1)
before any state is published; the server restarts it.

Generated tokens are part of the live state after `generate` (their KV and recurrent state are in), so a follow-up
`prefill` continues from them.

**Prompt cache (server side).** Keep the token ids of the live state. For a new request, find the longest common
prefix with (a) the live state and (b) each snapshot; restore the best one at or below the prefix and prefill the
rest. Exact caching (`eryth server`'s default) sends `"path": "batched"` on every prefill and never reuses a live
state whose tail was generated: batched prefill is split-invariant, but the 8-token path and decode use different
arithmetic (`tools/cache_exact_test.py`, [correctness](correctness.md#prompt-caching)). Take a snapshot at the end
of every request's prompt (before generation) and keep the newest K. Attention KV snapshots share storage with the
live KV (copy-on-write by position), so a snapshot of a long context is cheap; the recurrent states are small (fixed
size per delta layer).

## Presets

`serve --preset fastest|balanced|max-context|exact|none` (default balanced, or `$QW_PRESET`) picks the KV width, the
context, the drafter and its weights; `--kv`, `--ctx`, `--mtp-weights` and `--dflash` override it. The rules are in
[design](design.md#presets). `info` reports `preset` (the name) and `settings`, the values it resolved to on this Mac:

| field | meaning |
|---|---|
| `kv_bits`, `ctx`, `ctx_auto` | KV width, the real context, whether the engine picked it |
| `draft`, `draft_max` | what drafts greedy requests (`none`, `mtp`, `dflash`, `lookup`, `auto`) and tokens per pass at most |
| `draft_sampled_mtp` | MTP drafts per pass for sampled requests (0: none) |
| `mtp_weights`, `dflash` | file and directory names of the loaded draft weights, or null |
| `rsplit`, `puniq`, `fast_exact` | exact kernel levers, and whether fast exact decoding is on (false: `exact`, `--exact-plain`) |
| `exact` | greedy tokens equal plain greedy decoding with the 16-bit KV cache |
| `fits` | false: the weights do not fit the GPU working set |
| `overrides` | flags that replaced a preset value |
| `why` | one sentence each for `draft`, `kv`, `ctx`, `kernels` |

A `generate` that names no drafter (no `spec` above 0, no `mtp`, no `dflash`) drafts as the preset chose: `info`'s
`mtp_default` or `dflash_default` for greedy requests, `mtp_default_sampled` for sampled ones. `"draft": "none"` decodes
plainly, as does `"mtp": 0`; `"draft": "preset"` is the default. Every reply says what drafted (`draft`). Greedy tokens
are the same in every case. Sampled tokens follow the same distribution, but a given `seed` gives different tokens with
and without MTP drafts.

## Streaming (v1)

`generate` with `"stream": true` writes event lines before its reply: `{"event": "token", "ids": [...]}`, one per
batch of tokens as they are decoded: one token per decode step (plain greedy or sampled), the accepted run plus the
model's next token per verify pass with `spec` or `mtp`. The first token (sampled from the prompt's logits) comes
before any decode pass. Events are written after the pass that produced their tokens has completed (the same wait
the non-streaming loop does; greedy keeps its second pass in flight meanwhile), so streaming adds no GPU sync. They
never go past the first stop token (which is included, as in `ids`). Then the usual reply follows; its `ids` equal
the concatenation of the events' ids. Event lines have no `ok` field; the reply does.

Cancel: a line written to stdin while a streaming `generate` runs (the server sends `{"cmd": "cancel"}`) stops it at
the next token boundary. The reply then looks as if `max_tokens` had been reached (`finish: "length"`, `ids` = the
tokens generated so far, all fed: the live state is the prompt plus exactly those ids, `n_tokens` says so). The
cancel line is then read as an ordinary command and answered `{"ok": true}`, so the client always reads exactly one
reply per line it wrote, also when the cancel arrives after generation had already ended. The engine checks with a
non-blocking `poll` on stdin after each event, so a cancel needs streaming on.

A v0 engine (eryth 0.1) ignores `stream` and replies once; `eryth server` then sends the whole answer as the
stream's deltas when it arrives.

One request at a time (the server queues).


## Serve mode

`build/eryth serve --model <snapshot dir> [--ctx N|auto] [--nsg N] [--kv 8|16] [--mtp-weights FILE] [--exact-plain]
[--dump-dir DIR]` implements the
protocol above (v1): `info`, `reset`, `prefill`, `generate` (streaming or not), `snapshot`, `restore`, `truncate`,
`drop`, `cancel`, plus a debug `logits` command (`k`, and an optional `dump`: a file name under which the raw fp32
next-token row is written inside `--dump-dir`; without that flag, or with a path instead of a name, it is an error).

- **Ready signal.** Loading and paging in the weights takes ~10-20 s; the first reply comes after that. Send
  `info` first and wait for it.
- **Live state.**
  - Every generated token is fed, so after `generate` the state holds the stop token too, and the next-token logits
    are kept for the next `generate`.
  - `prefill` with an empty list is a no-op.
  - `generate` with `n_tokens == 0` fails: prefill first.
- **Sampling.**
  - `temperature` 0 (or absent) is greedy: on-GPU argmax, first maximum, two passes in flight.
  - Otherwise, on the CPU: temperature, top-k, softmax, top-p, min-p, then a draw from a `seed`-ed mt19937_64.
    No seed means a random one.
  - Reply speed fields are `predicted_tps` and `prompt_tps`. Times are engine-side wall time (GPU work plus
    encoding), not the pipe.
- **Snapshots.**
  - Copied: the delta recurrent state (slot `cur`), the delta and PLE conv states, token history and next-token
    logits. That is ~65 MB per snapshot.
  - Attention KV and indexer keys are shared with the live buffers by position. A snapshot gets its own copy of
    positions `[q, n)` only when the live state is about to overwrite them (copy-on-write at the next
    `prefill`/`generate`/`restore`). So `bytes` grows when you restore an older snapshot and write past it.
  - `restore` takes ~1 ms plus the copy-back of any private KV; `snapshot` takes ~6 ms.
- **`truncate n`.** Accepts `n == n_tokens`, or the length of a snapshot whose tokens are a prefix of the live
  tokens; that restores the snapshot.
- **`--ctx auto`** (the serve default) picks the native 1M context, capped by the GPU working set left after the
  weights minus a 4 GB reserve. The KV costs 23,680 bytes per token (13,780 with `--kv 8`). Pass `--ctx N` to cap
  it lower. On the M4 Pro (iogpu.wired_limit_mb 40960): 285,696 tokens, or 490,496 with `--kv 8`.
- **Test.** `tools/serve_test.py --model M --ids ids.txt` (stdlib only), run through `tools/bench.sh`. It checks:
  - restore gives identical greedy tokens;
  - A+B in one prefill vs A then B: same greedy tokens and next-token logprobs (max diff reported);
  - copy-on-write survives overwriting positions past a snapshot, for both a longer and a shorter snapshot;
  - seeded sampling is reproducible;
  - stop_ids, and continuing after a stop;
  - truncate, and drop;
  - `generate` with `spec: 3` (prompt lookup) gives the plain greedy tokens, stops, and continues exactly;
  - streaming: the events add up to the reply's ids, which equal the non-streamed ones (greedy, `spec`, seeded
    sampling, `stop_ids`), and a cancel leaves exactly the streamed tokens in the live state;
  - with `--mtp-weights`: MTP drafts (`mtp` 1-3) give the plain greedy tokens, also after a restore, a split prefill
    and a stop; seeded MTP sampling is reproducible and follows the model's distribution.

  It also reports, without asserting, the batched prefill against the 8-token path (see "Prefill exactness").

  Runs on the M4 Pro (all checks pass, split-prefill logprob diff 0.0 every time; development measurements on prompts that are not public (`docs/benchmarks.md`, section 1); their rows were taken out of `results.jsonl`, and the numbers will be replaced after the rerun on the canonical prompt set):

  | prompt | prefill (8-token path) | prefill (batched) | greedy | sampled | spec 3 drafted/accepted |
  |---|---|---|---|---|---|
  | 511 | 125 tok/s | | 81.8 tok/s | 76.3 tok/s | |
  | 2,045 | 117 tok/s | 737 tok/s | 82.7 tok/s | 77.3 tok/s | 63 / 38 |
  | 16,381 | 114 tok/s | 674 tok/s | 80.9 tok/s | 73.9 tok/s | 49 / 27 |

  Snapshot 65.5 MB in 2.5-2.9 ms; restore 0.8 ms.
- **`spec`.** `generate` takes an optional `spec` (0-3, capped at 3 because a verify pass may span at most 4 of
  the 5 delta-state slots). Greedy only; ignored when sampling. Replies add `spec_drafted`, `spec_accepted` and
  `passes`. On thinking-mode text it is about even with plain greedy (which keeps two passes in flight).
- **`mtp`.** `generate` takes an optional `mtp` (1-3) when the engine has an MTP head (the
  model's multi-token-prediction head: found by the preset, or `--mtp-weights FILE`). Each pass verifies the next token plus up to `mtp`
  drafts from the MTP head. Greedy keeps the longest prefix the model agrees with; sampled uses speculative sampling,
  so the output follows the model's own distribution. Greedy output is the plain greedy output token for token
  (see [correctness](correctness.md#speculative-decoding)). With both `spec` and `mtp`, `mtp` is used.
- **Prompt ids without mlx-vlm.** `tools/mkids.py` needs only `tokenizers`. Benchmarks use the canonical prompt set instead
  (`tools/prompts.py`, `docs/benchmarks.md`).

