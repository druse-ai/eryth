# Rust vs Python server on the real engine, M4 Pro, 2026-12-16

The Python server compared here was eryth 0.1's; 0.2.0 removed it (`eryth server` is the Rust one).

MacBook Pro Mac16,7, Apple M4 Pro (10P+4E CPU, 20-core GPU), 48 GB (273 GB/s), macOS 26.7.3,
iogpu.wired_limit_mb=40960. Weights mlx-community/Qwen4-35B-A3B-4bit (snapshot 8f55c01), `--ctx auto` (285,696
tokens, 16-bit KV: the native 1M capped by the GPU working set), same engine binary for both servers, one after the
other under the GPU lock. `../../chat_check.py --stream` drove both: a greedy three-turn tool-call session, a
thinking-off question and its retry, and turn 1 again streamed.

- `engine-v0/`: the engine without streaming (the existing engine build) and the v0 Python server; the Rust server
  falls back to one catch-up at the end of a streamed request. In that run the streamed row's `ttft_ms` and
  `stream_per_second` (e.g. 827,586 tok/s in `rust.jsonl`) time the server's own catch-up at the end, not the
  engine; the server now reports both as null with `engine_streamed: false` when the engine sends no token events.
- `engine-v1/`: an engine with protocol v1 (token events, cancel) built from a newer development tree, not the
  engine in this branch (which is v0), and this branch's Python server (`run.sh` is that run's driver).

Result: identical greedy answers (reasoning, content, tool calls, finish) for all 6 requests in both runs, the same
cache sources and cached-token counts, timings on every reply; streamed turn 1 equals the plain one (v1: 20 SSE
chunks, 18 deltas, first token 2.8 ms after arrival with Rust, 3.9 ms with Python). `state.txt`: load ~1.2-1.5,
nothing else using the CPU or GPU during the runs.
