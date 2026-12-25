# Roadmap

What is planned for eryth, roughly in order. Every item keeps eryth's rule: greedy output stays exact unless an
option or a documented default says otherwise (and is then checked against a reference), and every published number
comes with the commands and prompts to reproduce it.

## Shipped

- 0.2.0: one native binary, with the OpenAI-compatible server in Rust; SSE token streaming with cancel on client
  disconnect; prefill on Metal 4 tensor ops on M5 Macs; faster decode kernels; lossless MTP drafting; `eryth tune`.
- 0.2.1: DFlash 2 drafting in the CLI, greedy and lossless.
- 0.2.2: drafting by default, with output equal to plain greedy decoding; `eryth drafters` builds the drafter
  weights. Benchmarks on the public, hash-pinned prompt set on three Macs.
- 0.2.3: hardening. Model files, options and drafter downloads are checked before use; the server bounds what one
  client can hold (connections, body memory, timeouts) and writes one status line per request.
- 0.3.0: Muse Glimmer 1.5 (30B dense, Meta's INT4 checkpoint) as a second model, picked by `config.json`, with its own
  Metal kernels, in the CLI, `eryth serve` and `eryth server`. Greedy and sampled requests draft with DFlash 2 and
  prompt lookup by default (sampled ones by speculative sampling); on M5 Macs verify passes run as tensor ops. `eryth
  drafters --model` fetches Glimmer's drafter. Images in the prompt for Qwen4 and Glimmer. Breeze TTS 2, a speech
  model, with a streaming speech server. `response_format` (`json_schema`, `json_object`) holds while tokens are
  sampled and drafts verified. `eryth report` writes one JSON for bug and speed reports (the Mac, the build, the model
  and a sweep of its drafting modes), with no path or name of the user's.

## Serving

- Several users at once: continuous batching, with long prompts prefilled in chunks between other users' tokens.
- Structured output: constrained tool calls, and grammars other than JSON schema.
- API completeness: logprobs, penalties, `n`, `/v1/completions`, and an Anthropic Messages-compatible endpoint.
- `eryth pull`: download and verify a model, and pick a weight width that fits the machine.
- 1M-token context on 48 GB Macs.

## Speed

- Block-drafter (DFlash) speculative decoding for Qwen4's sampled output; its greedy requests and all of Muse
  Glimmer's have it.
- Faster long-prompt prefill and long-context decode.
- Tune profiles for the measured Macs, and per-chip kernel search beyond launch settings.
- Multi-Mac inference over Thunderbolt.

## Models

- Video input for Qwen4 ([what it needs](docs/vision.md#video)).
- More models, each with its own kernels, an exactness check against a reference, and speed on every machine.

## Quality of the project

- CI on every pull request, including GPU exactness tests on real Macs.
- Benchmarks with at least 3 interleaved repeats per cell, medians and spread, `eryth server` over HTTP, and tokens
  per joule; every script behind them in this repository.
