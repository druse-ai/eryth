# Server

## Server (OpenAI API)

`eryth server` is an OpenAI-compatible chat server in front of `eryth serve`. It is written in Rust (`server-rs/`:
hyper on a single-threaded tokio runtime, minijinja for the chat template, Hugging Face's `tokenizers` crate) and
`build.sh` links it into the `eryth` binary, so the engine and the server ship as one native file with no Python.
The server runs the same binary's `serve` as its engine process and speaks [the protocol](protocol.md) to it.

```
eryth server --model <snapshot dir> [--preset balanced] [--port 8104] [--ctx auto] [--kv 8] [--spec N | --mtp K]
             [--mtp-weights FILE|off] [--dflash DIR|off] [--exact-plain] [--engine CMD] [--stats-log FILE]
             [--cache-generated] [--max-queue N] [--max-connections N] [--http-timeout S] [--keep-alive S]
             [--log-requests | --no-log-requests]
```

It replaced the Python server of eryth 0.1 (removed in 0.2.0), giving the same answers on the real engine
(below) and passing the same tests.

- **Endpoints.**
  - `POST /v1/chat/completions`, streaming or not.
  - `GET /v1/models`; its `meta` has the context, the preset and the settings it resolved to.
  - `GET /props`: `preset`, `settings` ([fields](protocol.md#presets)), `default_generation_settings.n_ctx` and
    `draft_default` (`"preset"`, or the `--spec` / `--mtp` values).
  - `GET /health` answers 503 until the engine's first `info` reply, then 200 with the cache totals.
  - Requests run one at a time, in arrival order, on one worker thread that owns the engine.
- **Prompt.** The model's own `chat_template.jinja` is rendered the way transformers' `apply_chat_template` does it:
  trim_blocks/lstrip_blocks, `{% generation %}` rendered as its body, transformers' `tojson` (Python's
  `json.dumps`, byte for byte), Python's `str()` for printed values, `dict.get`, `raise_exception`. The prompt is
  then tokenized with `tokenizer.json`.
  - `chat_template_kwargs` are passed through: `enable_thinking`, `preserve_thinking` (template default true) and
    `reasoning_effort`. A top-level `reasoning_effort` is accepted too; `medium` maps to `high`.
  - String tool-call arguments are JSON-decoded first, because the template reads them only as dicts.
  - Checked against transformers 5.27.1: the text and the ids are identical for 10 message lists (tools, tool
    results out of order, reasoning kept or dropped, thinking off, every effort). See `tests/ref.json`.
- **Output.**
  - `</think>` splits off `reasoning_content`. A reply with no `</think>` is all reasoning.
  - `<tool_call><function=..><parameter=..>` blocks become OpenAI `tool_calls`. Parameter values stay strings unless
    the tool schema says otherwise, as in llama.cpp's Qwen3-Coder parser.
  - Only when the request has `tools` and `tool_choice` is not `none` (then the model is not shown the tools
    either). A call must name a declared tool, be complete (a closed function block holding only closed
    parameters; only the final `</tool_call>` may be missing, and only when the reply ended on the stop token) and
    have object arguments. Anything else, a call that was cut off included, stays in `content` as text. Text before,
    between and after the calls is `content`. Argument values are not checked against the schema.
  - `finish_reason` is `stop`, `length` or `tool_calls`.
  - `stop` strings cut the text at the match that is completed first (ties: the one that starts first), the same
    streamed or not: output `abc` with stops `["bc", "abc"]` gives `""`, output `abcd` with `["abcd", "bc"]` gives
    `a`. The engine is stopped there (with a v1 engine; also for non-streaming requests). `usage.completion_tokens`
    counts the tokens up to the one that completed the stop string; `timings.predicted_n` counts what the engine
    computed, and `timings.discarded_n` the difference when there is one.
- **Requests are checked** before they are queued, with HTTP 400 and a message naming the field: `temperature`
  (a number >= 0), `top_p` and `min_p` (0 to 1), `top_k` (an integer >= -1; 0 and -1 are off), `seed` (an
  integer), `max_tokens`/`max_completion_tokens` (an integer >= 1, or -1 for no limit), `stop` (a string or a list
  of strings), `chat_template_kwargs` (an object). `null` means not set: the model's `generation_config.json`
  default, or a random seed. Values the engine's 32-bit numbers cannot hold are clamped, and a `top_p` of 0 means
  greedy. A request the engine still refuses fails alone: the prompt cache stays.
- **Limits.** There is no authentication: `--host` other than the default 127.0.0.1 lets everyone who reaches the
  port use the model. One client cannot block the others for long, though:
  - Bodies over 64 MB get 413. All bodies being read, waiting or worked on share 256 MB; beyond that, and with more
    than `--max-queue` (64) requests waiting, the answer is 503. More than `--max-connections` (256) are refused.
  - `--http-timeout` (60 s) ends a connection that stalls: sending the next part of its body (408; the whole body
    gets ten times as long), or not reading the reply. Waiting for the model is not stalling.
  - `--keep-alive` (300 s) ends a connection that has sent no new request for that long, or has not finished sending
    a request's headers in that long. Clients that keep connections in a pool longer than this should expect the
    server to close them.
  - A client that disconnects, streaming or not, gives its place in the queue back, or stops its request at the next
    token, or during prefill at the next 8,192 tokens (what is in stays usable for a retry).
- **Streaming** (`stream: true`). OpenAI's chunk format: a role chunk, `reasoning_content` deltas while the model
  thinks, `content` deltas, each tool call as one `tool_calls` delta once its `</tool_call>` arrived (markup is never
  sent as content), a chunk with `finish_reason`, with `stream_options.include_usage` a chunk with `usage`, then
  `timings` on the last chunk (plus `engine_streamed`, `ttft_ms`, `stream_per_second`, `stream_deltas`,
  `cancelled`) and `[DONE]`.
  - The engine speaks protocol v1 (eryth 0.2.0): `generate` with `stream` sends each decoded token as its pass
    completes, and `cancel` stops it. The server reads the engine's `info` (`"stream": true` or `"protocol": 1`)
    and otherwise finds out from the first streamed reply.
  - Text is detokenized incrementally without splitting UTF-8 characters, and held back while it could still
    become a stop string or a tag. The deltas add up to the non-streaming answer. A stop string stops the engine
    early, and a client that stops reading stops generation at the next token with the engine's `cancel`.
  - With a v0 engine (eryth 0.1, through `--engine`), `stream: true` still gets a valid event stream, but all deltas
    arrive together after generation ends; `engine_streamed` is false and `ttft_ms` and `stream_per_second` are null
    (they would only time the server's own parsing), and a stop string or a disconnect cannot stop it early.
  - The 200 and the event-stream headers go out with the first generated token (or with the final reply), so an
    error before the first token is a plain JSON error with its status; a later one is an `error` event.
  - One known difference from the non-streaming parse: a malformed tool call after earlier ones were already sent
    becomes content on its own; the sent calls stay.
- **Prompt cache.**
  - The server keeps the token ids of the engine's live state and of the newest K snapshots (`--snapshots`,
    default 4).
  - For each request it uses the longest of those that is a prefix of the new prompt, restoring a snapshot if
    that is the one, and prefills only the rest. Then it snapshots the end of the prompt.
  - Exact by default: a cached state gives the same logits as a fresh engine prefilling the whole prompt. Every
    prefill uses the engine's batched path (`"path": "batched"`, which gives the same result however the prompt is
    split; the short-prompt 8-token path does not), and a state holding generated tokens is never reused, because
    decoding and prefilling the same tokens use different arithmetic. So the next turn restores the snapshot of the
    previous prompt and prefills the reply along with the new messages.
  - `--cache-generated` reuses the live state with the reply's generated tokens when the next prompt extends it
    (Qwen4 writes its replies in the template's own layout, so it usually does): fewer tokens to prefill per agent
    turn, but not exact; answers can differ from a fresh engine's.
  - Snapshot memory: an engine that manages a snapshot budget reports every snapshot's current size
    (`snapshot_bytes`) in its replies and may evict snapshots; the server follows those sizes (`--snapshot-gb`
    uses them) and forgets evicted snapshots. A snapshot the engine cannot fit leaves that prompt uncached and the
    request goes on. The bundled engine reports sizes and evicts by its GPU memory budget (docs/protocol.md); with an
    engine that does not, the size at snapshot time is used.
- **Speculative decoding, by default.** The engine's preset (`--preset fastest|balanced|max-context|exact|none`,
  default balanced; [design](design.md#presets)) loads the drafters `eryth drafters --model DIR` made, and every
  request drafts with them: MTP or DFlash for greedy requests, MTP for sampled ones (fast exact decoding). Greedy
  replies are the plain greedy replies, sampled ones follow the model's distribution (a `seed` gives other tokens
  than without drafts). `--exact-plain` (or `--preset exact`) turns drafting off. `timings.draft` says what drafted
  a reply, and `draft_n` / `draft_n_accepted` how many draft tokens there were and how many were kept.
- **Draft flags** replace the preset's choice for every request: `--mtp K` (1-3; the preset finds the head, or
  `--mtp-weights FILE` names it), `--spec N` (prompt lookup, greedy requests only), or 0 for either to decode plainly.
  The two are exclusive. `--mtp K` without an MTP head is an error at startup.
- **Engine crashes.** A dead engine is restarted and the request retried once from an empty cache (not when tokens
  were already streamed). One that does not come up again is tried again after 1 s, 2 s and so on up to every
  minute; until then requests get 503.
- **Timings.** Every reply carries llama-server-style `timings`, measured by the engine:
  - `prompt_n` (the tokens actually prefilled), `prompt_ms`, `predicted_n`, `predicted_ms` and `cache_n`;
  - plus `cache_source`, `cache_ms`, `render_ms`, `tokenize_ms` and `wall_ms`.
  - `--stats-log` writes one row per request.
- **Status lines.** For a person watching, the server writes one short line per event to stderr: the engine ready
  (load time, model, preset, bits, context, KV bits, the default drafter), each request done (a counter, prompt tokens and how many came
  from the cache, prefill and decode speed, the drafter's acceptance rate when it drafted, the finish reason or
  `client gone` / `client not reading`, wall time), a client that leaves while queued or during prefill, and
  requests refused or failed. The numbers are the reply's `usage` and `timings`.

  ```
  [20:51:02] engine ready in 14.2 s: mlx-community/Qwen4-35B-A3B-4bit (balanced) 4-bit · ctx 240640 · kv 16 · mtp2
  [20:51:07] #12 prompt 16384 (cache 16000) prefill 2803 t/s · decode 128 @ 208.2 t/s · mtp2 acc 0.71 · stop · 0.8 s
  [20:51:09] #13 prompt 16530 (cache 16384) prefill 2911 t/s · decode 40 @ 207.5 t/s · mtp2 acc 0.70 · client gone · 0.3 s
  [20:51:10] #14 client gone while queued
  [20:51:12] refused 400: temperature must be at least 0, got -1.0
  ```

  On when stderr is a terminal, off otherwise (tests, logs redirected to a file); `--log-requests` /
  `--no-log-requests` decide, else `ERYTH_LOG=1` / `ERYTH_LOG=0`. When off, the engine's start is logged as before
  (`engine ready: {info}`), and so are engine crashes and failed requests. The engine the server runs gets
  `ERYTH_LOG=0`: its own per-generate lines would repeat the server's.
- **Tests.** `server/setup.sh` runs them on any Mac, with no GPU, against `mock_engine.py`, a fake engine that speaks
  the protocol: 97 tests (template, parsing, cache hits and fallbacks checked against the engine's actual token
  state, context overflow, crash and restart, streaming, disconnects, stalled and greedy clients, malformed model
  files and options). They drive `build/eryth` as a black box
  (`ERYTH_BIN=<binary>` for another one; `tests/backend.py`): the HTTP API, the formatting through
  `eryth server --harness` and the server's internals through `--test-hooks`, both for the tests only.
  `tests/ref.json` holds the transformers renderings and token ids the template tests compare against.

### Rust vs the 0.1 Python server on the real engine

On a MacBook Pro M4 Pro (14-core CPU, 20-core GPU, 48 GB), the same engine and weights (4-bit, `--ctx auto` =
285,696 tokens) behind each server in turn, driven by `server/chat_check.py --stream`: the same greedy answers
(reasoning, content, tool calls) for all six requests, the same cache hits, and the streamed turn equal to the plain
one. Server overhead per request, Rust vs Python (ms; rows and machine state in
`server/results/m4pro-2026-12-16/`). These runs predate exact caching: turns 2 and 3 reused the
live state with the generated reply, as `--cache-generated` does now. Streaming numbers come from the `engine-v1`
run, whose v1 engine was built outside this branch.

| request | prompt | cache | render + tokenize | wall minus engine time |
|---|---|---|---|---|
| tool-call turn 1 | 1,210 | none | 1.7 vs 3.2 | 6.3 vs 8.9 |
| turn 2 (tool result) | 1,275 | live, 1,253 | 1.6 vs 2.8 | 3.6 vs 5.2 |
| turn 3 (user) | 1,350 | live, 1,328 | 0.8 vs 1.0 | 2.7 vs 3.5 |
| thinking off | 39 | none | 0.0 vs 0.2 | 3.3 vs 3.8 |
| its retry | 39 | snapshot, 39 | 0.0 vs 0.1 | 0.8 vs 1.1 |
| turn 1 streamed | 1,210 | snapshot, 1,210 | 0.7 vs 0.9 | 2.4 vs 3.6 |

On long prompts (mock engine, this Mac) render + tokenize of a 139K-token agent history takes 90 ms in Rust and
161 ms in Python.

The binary: `eryth` with the server is 4.9 MB stripped (the engine alone 0.4 MB); `cargo build` with opt-level "s"
(3.5 MB standalone server vs 4.1 MB at opt-level 3, ~8% slower render + tokenize). The wheel is 1.9 MB.
