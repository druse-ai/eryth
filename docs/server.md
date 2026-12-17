# Server

## Server (OpenAI API)

`eryth server` is an OpenAI-compatible chat server in front of `eryth serve`. It is written in Rust (`server-rs/`:
hyper on a single-threaded tokio runtime, minijinja for the chat template, Hugging Face's `tokenizers` crate) and
`build.sh` links it into the `eryth` binary, so the engine and the server ship as one native file with no Python.
The server runs the same binary's `serve` as its engine process and speaks [the protocol](protocol.md) to it.

```
eryth server --model <snapshot dir> [--ctx auto] [--kv 8] [--port 8104] [--engine CMD] [--stats-log FILE]
```

`server/server.py` (with `qwen4chat.py`, `engine.py`) is the Python reference implementation the Rust server was
ported from. The tests run against both, and the two give the same answers on the real engine (below).

- **Endpoints.**
  - `POST /v1/chat/completions`, streaming or not.
  - `GET /v1/models`.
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
  - A tool call that was cut off is left in `content`, not returned as a call.
  - `finish_reason` is `stop`, `length` or `tool_calls`; `stop` strings cut the text.
- **Streaming** (`stream: true`). OpenAI's chunk format: a role chunk, `reasoning_content` deltas while the model
  thinks, `content` deltas, each tool call as one `tool_calls` delta once its `</tool_call>` arrived (markup is never
  sent as content), a chunk with `finish_reason`, with `stream_options.include_usage` a chunk with `usage`, then
  `timings` on the last chunk (plus `ttft_ms`, `stream_per_second`, `stream_deltas`, `cancelled`) and `[DONE]`.
  - The engine sends each decoded token (protocol v1, `generate` with `stream`). Text is detokenized incrementally
    without splitting UTF-8 characters, and held back while it could still become a stop string or a tag. The deltas
    add up to the non-streaming answer.
  - A stop string stops the engine early. A client that disconnects (while queued, prefilling or generating) stops
    generation at the next token with the engine's `cancel`; the engine keeps every token it made, so the prompt
    cache stays exact.
  - An error before the first token is a plain JSON error with its status; a later one is an `error` event.
  - One known difference from the non-streaming parse: a malformed tool call after earlier ones were already sent
    becomes content on its own; the sent calls stay.
- **Prompt cache.**
  - The server keeps the token ids of the engine's live state and of the newest K snapshots (`--snapshots`,
    default 4).
  - For each request it uses the longest of those that is a prefix of the new prompt, restoring a snapshot if
    that is the one, and prefills only the rest. Then it snapshots the end of the prompt.
  - Qwen4 writes its replies in the template's own layout, so the next turn's prompt usually extends the live
    state, generated tokens included. The snapshot is the fallback for when it doesn't, or when the history was
    edited.
- **Engine crashes.** A dead engine is restarted and the request retried once from an empty cache (not when tokens
  were already streamed).
- **Timings.** Every reply carries llama-server-style `timings`, measured by the engine:
  - `prompt_n` (the tokens actually prefilled), `prompt_ms`, `predicted_n`, `predicted_ms` and `cache_n`;
  - plus `cache_source`, `cache_ms`, `render_ms`, `tokenize_ms` and `wall_ms`.
  - `--stats-log` writes one row per request.
- **Tests.** `server/setup.sh` runs them on any Mac, with no GPU, against `mock_engine.py`, a fake engine that speaks
  the protocol: 40 tests (template, parsing, cache hits and fallbacks checked against the engine's actual token
  state, context overflow, crash and restart, streaming, disconnects). They run against the Python server, then
  against `build/eryth` (`ERYTH_RUST=<binary>` in `tests/backend.py`; the Rust server exposes its formatting through
  `eryth server --harness` and its internals through `--test-hooks`, both for the tests only).

### Rust and Python on the real engine

On a MacBook Pro M4 Pro (14-core CPU, 20-core GPU, 48 GB), the same engine and weights (4-bit, `--ctx auto` =
285,696 tokens) behind each server in turn, driven by `server/chat_check.py --stream`: the same greedy answers
(reasoning, content, tool calls) for all six requests, the same cache hits, and the streamed turn equal to the plain
one. Server overhead per request, Rust vs Python (ms; rows and machine state in
`server/results/pro16-2026-12-16/`):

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
