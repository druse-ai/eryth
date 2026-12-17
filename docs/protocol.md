# eryth serve protocol (engine <-> server), v0

`eryth serve --model <dir> [--ctx N]` loads the model once and reads commands from stdin, one JSON object per
line, answering each with one JSON line on stdout (logs go to stderr). The OpenAI-compatible server
(`eryth server`, `server-rs/`) owns tokenization, the chat template, tool-call and reasoning parsing and the prompt cache;
the engine only sees token ids.

All replies carry `"ok": true|false` and, on error, `"error": "<text>"`. Times are milliseconds, measured on the
engine side around GPU work (command buffer completion), not including the pipe.

| cmd | request fields | reply fields |
|---|---|---|
| `info` | | `model`, `bits`, `vocab`, `ctx`, `n_tokens` (tokens in the live state), `snapshots` (list of names) |
| `reset` | | clears the live state (`n_tokens` 0) |
| `prefill` | `ids` (list of int) | appends to the live state; `n_tokens`, `prompt_n`, `prompt_ms` |
| `generate` | `max_tokens`, `temperature`, `top_p`, `top_k`, `min_p`, `seed`, `stop_ids` (list), optional `spec` (draft len) | `ids` (generated, the stop id included if hit), `finish` (`stop`/`length`), `predicted_n`, `predicted_ms`, `n_tokens` |
| `snapshot` | `name` | saves the live state under `name`: KV of the attention layers up to `n_tokens`, the gated-delta recurrent and conv states, the QSA indexer state, PLE n-gram history, position. Reply: `n_tokens`, `bytes` |
| `restore` | `name` | the live state becomes the snapshot (snapshot kept). Reply: `n_tokens` |
| `truncate` | `n` | only if `n` equals the position of a snapshot or `n_tokens`; otherwise `ok: false` (the delta-net state cannot be rewound arbitrarily) |
| `drop` | `name` | frees a snapshot |

Generated tokens are part of the live state after `generate` (their KV and recurrent state are in), so a follow-up
`prefill` continues from them.

Prompt cache (server side): keep the token ids of the live state. For a new request, find the longest common prefix
with (a) the live state and (b) each snapshot; restore the best one at or below the prefix and prefill the rest.
Take a snapshot at the end of every request's prompt (before generation) and keep the newest K (memory bound: report
`bytes`). Attention KV snapshots may share storage with the live KV (copy-on-write by position) so a snapshot of a
long context is cheap; the recurrent states are small (fixed size per delta layer).

Streaming is out of scope for v0. One request at a time (the server queues). `eryth server` already sends
`generate` with `"stream": true` (one `{"event": "token", "ids": [...]}` line per decoded batch before the reply,
and a `{"cmd": "cancel"}` line to stop early, answered `{"ok": true}`: protocol v1); an engine that does not stream
replies once, and the server then sends the whole answer as the stream's deltas when it arrives.


## Serve mode

Works (2026-12-16, the M4 Pro, 4-bit): `build/eryth serve --model <snapshot dir> [--ctx N|auto] [--nsg N]` implements
PROTOCOL.md v0: `info`, `reset`, `prefill`, `generate`, `snapshot`, `restore`, `truncate`, `drop`, plus a debug
`logits` command (`k`, optional `dump` path for the raw fp32 next-token row).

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
  - `generate` with `spec: 3` (prompt lookup) gives the plain greedy tokens, stops, and continues exactly.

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
- **Prompt ids without mlx-vlm.** `tools/mkids.py` needs only `tokenizers`. Benchmarks use the canonical prompt set instead
  (`tools/prompts.py`, `docs/benchmarks.md`).

