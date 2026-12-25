# Server

`eryth server` is an OpenAI-compatible chat server in front of `eryth serve`. It is written in Rust (`server-rs/`:
hyper on a single-threaded tokio runtime, minijinja for the chat template, Hugging Face's `tokenizers` crate) and
`build.sh` links it into the `eryth` binary, so the engine and the server ship as one native file with no Python.
The server runs the same binary's `serve` as its engine process and speaks [the protocol](protocol.md) to it.

```
eryth server --model <snapshot dir> [--preset balanced] [--port 8104] [--ctx auto] [--kv 8] [--spec N | --mtp K]
             [--mtp-weights FILE|off] [--dflash DIR|off] [--exact-plain] [--engine CMD] [--stats-log FILE]
             [--cache-generated] [--max-queue N] [--max-connections N] [--http-timeout S] [--keep-alive S]
             [--log-requests | --no-log-requests] [--unix PATH] [--tls]
```

- **Endpoints.**
  - `POST /v1/chat/completions`, streaming or not.
  - `GET /v1/models`; its `meta` has the context, the preset and the settings it resolved to.
  - `GET /props`: `preset`, `settings` ([fields](protocol.md#presets)), `default_generation_settings.n_ctx` and
    `draft_default` (`"preset"`, or the `--spec` / `--mtp` values).
  - `GET /report`: [`eryth report`](report.md) without the sweep, plus the preset and settings this server runs.
    One at a time: a request while a report is being made gets 503.
  - `GET /health` answers 503 until the engine's first `info` reply, then 200 with the cache totals.
  - Generation requests run one at a time, in arrival order, on one worker thread that owns the engine.
- **Prompt.** The model's own `chat_template.jinja` is rendered the way transformers' `apply_chat_template` does it:
  trim_blocks/lstrip_blocks, `{% generation %}` rendered as its body, transformers' `tojson` (Python's
  `json.dumps`, byte for byte), Python's `str()` for printed values, `dict.get`, `raise_exception`, `strftime_now`.
  The prompt is then tokenized with `tokenizer.json`.
  - The chat format follows the model: Muse Glimmer when `config.json`'s `model_type` is `muse_glimmer` (or, with no
    `model_type`, when the template writes `<atem:function_calls>`), Qwen4 otherwise. Output parsing below is
    Qwen4's; [Glimmer's](muse-glimmer.md#chat-format) has its own.
  - `chat_template_kwargs` are passed through: `enable_thinking`, `preserve_thinking` (template default true) and
    `reasoning_effort`. A top-level `reasoning_effort` is accepted too; for Qwen4 `medium` maps to `high`.
  - Qwen4 and Glimmer accept `response_format` with `json_schema` or `json_object` for
    [constrained JSON answers](json.md). Reasoning remains free text.
  - String tool-call arguments are JSON-decoded first, because the template reads them only as dicts.
  - Checked against transformers 5.27.1: the text and the ids are identical for 10 message lists (tools, tool
    results out of order, reasoning kept or dropped, thinking off, every effort). See `tests/ref.json`; Glimmer's
    10 are in `tests/ref_glimmer.json`.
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
- **Limits.** Plain HTTP has no encryption and no authentication: `--host` other than the default 127.0.0.1 lets
  everyone who reaches the port use the model, and the network read the chats (the server warns). `--unix` and `--tls`
  close both ([secure channel](secure-channel.md)). Requests are answered one at a time, in the order they came: a
  client with many or long ones makes the others wait. These limits keep a stalled or broken client from doing so:
  - Bodies over 64 MB get 413. All bodies being read, waiting or worked on share 256 MB; beyond that, and with more
    than `--max-queue` (64) requests waiting, the answer is 503. More than `--max-connections` (256) are refused, or
    than the system's limit of open files has room for, which the server raises as needed and logs if it cannot.
  - Text that cannot fit the context gets its 400 before it is tokenized once it is clearly too long: for words, from
    about 50 bytes per token of the context. A shorter one is tokenized first, which takes about 120 times its size in
    memory (1.5 GB for 12 MB); the server keeps that memory for later requests.
  - `--http-timeout` (60 s) ends a connection that stalls: sending the next part of its body (408; the whole body
    gets ten times as long), or not reading the reply. Waiting for the model is not stalling.
  - `--keep-alive` (300 s) ends a connection that has sent no new request, or not finished a request's headers, in
    that long. Clients that pool connections longer should expect the server to close them.
  - A client that disconnects, streaming or not, gives its place in the queue back, or stops its request: at the next
    token, during prefill at the next 8,192 tokens (what is in stays usable for a retry), and before it at the end of
    the step it is in (chat template, tokenizer).
- **Streaming** (`stream: true`). OpenAI's chunk format: a role chunk, `reasoning_content` deltas while the model
  thinks, `content` deltas, each tool call as one `tool_calls` delta once its `</tool_call>` arrived (markup is never
  sent as content), a chunk with `finish_reason`, with `stream_options.include_usage` a chunk with `usage`, then
  `timings` on the last chunk (plus `engine_streamed`, `ttft_ms`, `stream_per_second`, `stream_deltas`,
  `cancelled`) and `[DONE]`.
  - The engine speaks protocol v1: `generate` with `stream` sends each decoded token as its pass completes, and
    `cancel` stops it. The server learns this from the engine's `info` (`"stream": true` or `"protocol": 1`)
    or else from the first streamed reply.
  - Text is detokenized incrementally without splitting UTF-8 characters, and held back while it could still
    become a stop string or a tag. The deltas add up to the non-streaming answer. A stop string stops the engine
    early, and a client that stops reading stops generation at the next token with the engine's `cancel`.
  - With a v0 engine (through `--engine`), `stream: true` gets all deltas together after generation ends
    (`engine_streamed` false, `ttft_ms` and `stream_per_second` null), and a stop string or a disconnect cannot stop
    it early.
  - The 200 and the event-stream headers go out with the first generated token (or with the final reply), so an
    error before the first token is a plain JSON error with its status; a later one is an `error` event.
  - One difference from the non-streaming parse: a malformed tool call after earlier ones were sent becomes content
    on its own; the sent calls stay.
- **Prompt cache.**
  - The server keeps the token ids of the engine's live state and of the newest K snapshots (`--snapshots`,
    default 4).
  - Each request uses the longest of those that is a prefix of its prompt (a snapshot is restored) and prefills only
    the rest. Then the server snapshots the end of the prompt.
  - An engine whose `info` has `rewind` > 0 (Muse Glimmer) also reuses one that the prompt leaves at most that many
    tokens before its end: restore, `truncate` to the shared prefix, prefill the rest (at least one token).
  - Exact by default: a cached state gives the same logits as a fresh engine prefilling the whole prompt. Every
    prefill uses the engine's batched path (`"path": "batched"`, which gives the same result however the prompt is
    split; the short-prompt 8-token path does not), and a state holding generated tokens is never reused, because
    decoding and prefilling the same tokens use different arithmetic. So the next turn restores the snapshot of the
    previous prompt and prefills the reply with the new messages.
  - `--cache-generated` reuses the live state with the reply's generated tokens when the next prompt extends it
    (Qwen4 writes its replies in the template's layout, so it usually does): less to prefill per agent turn, but not
    exact; answers can differ from a fresh engine's.
  - Snapshot memory: an engine with a snapshot budget reports every snapshot's current size (`snapshot_bytes`) in its
    replies and may evict some; the server follows those sizes (`--snapshot-gb` uses them) and forgets evicted ones.
    A snapshot the engine cannot fit leaves that prompt uncached and the request goes on. The bundled engine reports
    sizes and evicts by its GPU memory budget (docs/protocol.md); with an engine that does not, the size at snapshot
    time is used. In secure mode `--snapshot-gb` is for all clients together: the one just served gives up its older
    snapshots first, then the longest idle one does.
- **Images.** `image_url` content parts with `data:` URLs (PNG, JPEG, WebP, GIF); the server never fetches a URL.
  Limits, resizing and the timing fields: [vision](vision.md), [Muse Glimmer](glimmer-vision.md).
- **Speculative decoding, by default.** The engine's preset (`--preset fastest|balanced|fast-lossy|max-context|exact|none`,
  default balanced; [presets](presets.md)) loads the drafters `eryth drafters --model DIR` made, and every request
  drafts with them: MTP or DFlash for greedy requests, MTP for sampled ones (fast exact decoding); Muse Glimmer drafts
  both with DFlash 2 and prompt lookup ([Glimmer drafting](muse-glimmer-dflash.md)). Greedy replies are the plain
  greedy replies (Glimmer's default on M5 checks them against the reference instead), except with a relaxed acceptance
  margin: `fast-lossy` where it sets one ([rules](presets.md#rules)), or `--fast-accept M` (finite, >= 0) above 0
  where something drafts. Those are lossy (`settings.lossy` in `/props`, LOSSY in the engine ready line). They depend on
  neither timing nor cache history, except with `--cache-generated` or `QW_DFADAPT=1`
  ([correctness](correctness.md#what-exact-means)). Sampled replies follow the model's distribution (a `seed` gives
  other tokens than without drafts). `--exact-plain` (or `--preset exact`) turns drafting off. `timings.draft` says
  what drafted a reply, `draft_n` / `draft_n_accepted` how many tokens were drafted and kept.
- **Draft flags** replace the preset's choice for every request: `--mtp K` (1-3; the preset finds the head, or
  `--mtp-weights FILE` names it), `--spec N` (prompt lookup, greedy requests only), or 0 for either to decode plainly
  (Qwen4; Muse Glimmer's prompt lookup is part of its DFlash drafting, and it refuses both). The two are exclusive.
  `--mtp K` without an MTP head is an error at startup. `settings` in `/props` describes the drafts
  requests get: `fast-lossy` sets no margin for a chain length it was not timed with.
- **Engine crashes.** A dead engine is restarted and the request retried once from an empty cache (not when tokens
  were already streamed). One that does not come up again is tried again after 1 s, 2 s and so on up to every
  minute; until then requests get 503.
- **Timings.** Every reply carries llama-server-style `timings`, measured by the engine:
  - `prompt_n` (the tokens actually prefilled), `prompt_ms`, `predicted_n`, `predicted_ms` and `cache_n`;
  - plus `cache_source`, `cache_ms`, `render_ms`, `tokenize_ms` and `wall_ms`.
  - `--stats-log` writes one row per request.
- **Status lines.** For a person watching, the server writes one line per event to stderr: the engine ready
  (load time, model, preset, bits, context, KV bits, the default drafter, LOSSY and the margin if lossy), each
  request done (a counter, prompt tokens and how many came from the cache, prefill and decode speed, the drafter's
  acceptance rate, the finish reason or `client gone` / `client not reading`, wall time), a client that leaves while
  queued or during prefill, and requests refused or failed. The numbers are the reply's `usage` and `timings`.

  ```
  [20:51:02] engine ready in 14.2 s: mlx-community/Qwen4-35B-A3B-4bit (balanced) 4-bit · ctx 240640 · kv 16 · mtp2
  [20:51:07] #12 prompt 16384 (cache 16000) prefill 2803 t/s · decode 128 @ 208.2 t/s · mtp2 acc 0.71 · stop · 0.8 s
  [20:51:10] #14 client gone while queued
  [20:51:12] refused 400: temperature must be at least 0, got -1.0
  ```

  On when stderr is a terminal, off otherwise; `--log-requests` / `--no-log-requests` decide, else `ERYTH_LOG=1|0`. When off,
  the engine's start (`engine ready: {info}`), engine crashes and failed requests are still logged. The server's engine
  gets `ERYTH_LOG=0`.
- **Tests.** `server/setup.sh` runs them on any Mac, with no GPU, against `mock_engine.py`, a fake engine that speaks
  the protocol: 277 tests (template, parsing, secure mode, cache hits and fallbacks checked against the engine's
  actual token state, context overflow, crash and restart, streaming, disconnects, stalled and greedy clients, malformed model
  files and options, drafter downloads from a local server, a Glimmer tool-call round trip). They drive `build/eryth` as a black box
  (`ERYTH_BIN=<binary>` for another one; `tests/backend.py`): the HTTP API, the formatting through
  `eryth server --harness` and the server's internals through `--test-hooks`, both for the tests only.
  `tests/make_ref.py` makes `tests/ref.json` and `tests/ref_glimmer.json`, the transformers renderings and token ids
  the template tests compare against.

The `eryth` binary with the server is 9.2 MB stripped (`ERYTH_STRIP=1 ./build.sh`; 12.5 MB unstripped); the
server is built with opt-level "s". The wheel is 3.8 MB.
