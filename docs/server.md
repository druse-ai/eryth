# Server

## Server (OpenAI API)

`server/` is an OpenAI-compatible chat server in front of `eryth serve`. It is Python (stdlib `http.server`,
`jinja2`, `tokenizers`), and `server/setup.sh` makes its `.venv`.

```
server/.venv/bin/python server/server.py --model <snapshot dir> [--engine build/eryth] [--ctx auto] [--port 8105]
```

- **Endpoints.**
  - `POST /v1/chat/completions` is non-streaming. With `stream: true` the finished answer comes back as one SSE chunk.
  - `GET /v1/models`.
  - `GET /health` answers 503 until the engine's first `info` reply, then 200 with the cache totals.
  - Requests run one at a time, in arrival order.
- **Prompt.** The model's own `chat_template.jinja` is rendered the way transformers' `apply_chat_template` does it:
  same jinja environment, `tojson`, and `{% generation %}` handling. The prompt is then tokenized with
  `tokenizer.json`.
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
  - `finish_reason` is `stop`, `length` or `tool_calls`.
- **Prompt cache.**
  - The server keeps the token ids of the engine's live state and of the newest K snapshots (`--snapshots`,
    default 4).
  - For each request it uses the longest of those that is a prefix of the new prompt, restoring a snapshot if
    that is the one, and prefills only the rest. Then it snapshots the end of the prompt.
  - Qwen4 writes its replies in the template's own layout, so the next turn's prompt usually extends the live
    state, generated tokens included. The snapshot is the fallback for when it doesn't, or when the history was
    edited.
- **Timings.** Every reply carries llama-server-style `timings`, measured by the engine:
  - `prompt_n` (the tokens actually prefilled), `prompt_ms`, `predicted_n`, `predicted_ms` and `cache_n`;
  - plus `cache_source`, `render_ms`, `tokenize_ms` and `wall_ms`.
  - `--stats-log` writes one row per request.
- **Tests.** `server/setup.sh` runs them on any Mac, with no GPU: 24 tests against `mock_engine.py`, a fake
  engine that speaks PROTOCOL.md. They cover:
  - template rendering;
  - tool-call parsing;
  - cache hits and fallbacks, checked against the engine's actual token state;
  - context overflow;
  - engine crash and restart;
