# Roadmap

What is planned for eryth, roughly in order. Every item keeps eryth's rule: greedy output stays exact unless an
option says otherwise, and every published number comes with the commands and prompts to reproduce it.

## Next release (0.2)

- One native binary: the OpenAI-compatible server is now Rust, linked into `eryth`. No Python at runtime.
- Token streaming over SSE, with cancel on client disconnect.
- Faster prefill on M5 Macs using the GPU's matrix units (Metal 4 tensor operations).
- Faster decode kernels and multi-token prediction (MTP) speculative decoding, lossless.
- `eryth tune`: per-chip tuning of kernel launch settings, verified exact before it is applied.
- Benchmarks rerun on a public, hash-pinned prompt set on every supported machine.

## Serving

- Several users at once: continuous batching, with long prompts prefilled in chunks between other users' tokens.
- Structured output: JSON schema and grammar-constrained decoding, including tool calls.
- API completeness: logprobs, penalties, `n`, `/v1/completions`, and an Anthropic Messages-compatible endpoint.
- `eryth pull`: download and verify a model, and pick a weight width that fits the machine.
- 1M-token context on 48 GB Macs.

## Speed

- Block-drafter (DFlash) speculative decoding in `eryth server` and for sampled output; the CLI has it, greedy and
  lossless, since 0.2.1.
- Faster long-prompt prefill and long-context decode.
- Per-chip kernel search beyond launch settings.
- Multi-Mac inference over Thunderbolt.

## Models

- Image and video input for Qwen4.
- More models, each with its own kernels, an exactness check against a reference, and speed on every machine.

## Quality of the project

- CI on every pull request, including GPU exactness tests on real Macs.
- Energy per token and thermal behavior recorded with benchmarks.
