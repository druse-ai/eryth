# Constrained JSON answers

The HTTP server passes the response format to the engine in one `generate` command. Qwen4 gets
a system instruction with the schema. Glimmer gets the format through its template. If a system,
developer or user message already contains the schema, the server skips the extra copy.

The Rust grammar runs inside the engine through the server library linked into eryth.
This keeps logits, random draws, speculative acceptance and KV updates together. Sending
a mask through the pipe for each token would put a round trip on the decode path.

Qwen4 uses the last prompt token to select the starting state, including after a cache restore.
With `<think>` the model writes free text until the `</think>` token. With `</think>` already in
the prompt, the first generated token starts the object. Other prompt endings fail validation.
The grammar permits `<|im_end|>` only after the complete object.

Glimmer starts at the recipient choice. Only the body to `user` follows the JSON grammar.
A `self` body can contain arbitrary reasoning, then its message end returns to the recipient
choice. The final brace forces the turn end. The grammar belongs to the generation, so cache
restores and subsequent requests start with no parser state.

The engine reads the model's ByteLevel vocabulary once on first use. It indexes raw token bytes
(including partial UTF-8) by first byte and preclassifies ordinary string pieces. At a choice it
masks a vocabulary row before greedy selection or temperature and top-k filtering. Work scales
with vocabulary size plus the bytes of candidate pieces needing a parser check. It advances only
on committed tokens. A forbidden draft has zero target probability, including for prompt lookup.
Fixed stretches such as keys and literal suffixes use the model's tokenizer. Glimmer batches
these tokens up to the verify width. Streaming and the token budget count these ids normally.

## Request and protocol

On chat completions, set `response_format` at the top level (takes precedence) or in
`chat_template_kwargs`. Omit it or use `{"type":"text"}` for ordinary chat. Use
`{"type":"json_object"}` for an arbitrary object, or supply an object schema, for example

```json
{
  "response_format": {
    "type": "json_schema",
    "json_schema": {
      "name": "review",
      "strict": true,
      "schema": {
        "type": "object",
        "properties": {
          "verdict": {"type": "string", "enum": ["pass", "concerns", "block"]},
          "findings": {"type": "array", "items": {"type": "string"}}
        },
        "required": ["verdict", "findings"],
        "additionalProperties": false
      }
    }
  }
}
```

The linked engine advertises `"qwen_json":true` or `"glimmer_json":true` in `info`.
`generate.response_format` accepts the two JSON formats above. The schema wrapper accepts optional
string `name` and `description` and boolean `strict`. Both values of `strict` enforce the grammar.
Use the model's `stop_ids`, including the turn end. HTTP rejects stop strings with either JSON format.
An invalid format gives HTTP 400 or a protocol error before generation. A server using an older
engine refuses structured requests.

The root has `type: object`. Supported schema fields are

- `type` for object, array, string, number, integer, boolean and null. Nullable fields also accept a
  two-type list or two `anyOf` branches with one null alternative.
- `properties`, `required` (unique declared names), boolean `additionalProperties`. A fixed object
  emits all declared keys in order, even optional keys, and no others. Without declared keys the
  object is free-form unless closed with `additionalProperties: false`. For an open root, the
  sampler also rejects a closing token that would reproduce the schema itself.
- `items` (one schema), nonnegative integer `minItems` and `maxItems`.
- Scalar `enum` and `const`, with optional matching type. String `description` and `title`, and
  `default`, are annotations. Unsupported keywords and schema nesting beyond 24 levels are errors.

Structured requests select reasoning and a user answer only. They omit commentary and tool calls.
Check `finish_reason` before parsing the assembled content. A token or context limit still returns
`length` and may cut a JSON value short. A successful `stop` ends exactly one object.

## Verification

Qwen4 uses greedy proposals for MTP, DFlash and prompt lookup, even for sampled requests.
Glimmer uses greedy DFlash or lookup proposals. Plain decoding and DFlash rounds without
drafts also use the masked target row. Qwen4 skips GPU argmax chaining and relaxed acceptance
while the constraint is active.

For each verified row the engine draws from the masked target distribution and compares the result to
the proposal. On the first mismatch the draw replaces the draft and the remaining rows are
discarded. The engine feeds the last emitted token and leaves its continuation logits unmasked.

`tools/json_e2e.py` checks a local server started with `--test-hooks`. Give it the server URL,
`--qwen` for Qwen4, and `--expect-draft` with the active mode (`none`, `dflash`, `mtp` or
`lookup`). The mock server tests exercise the same sampler with a premature stop ranked first.

`tools/check_unconstrained.py` compares two Qwen4 builds without a response format. It takes
`--baseline` and `--candidate` binary paths, `--model`, `--mtp-weights` and `--dflash`.
It compares every generated id and reports the median and range of engine decode rates
over three interleaved runs per build, resetting the prompt after each warm-up.

The [M4 Pro regression rows](../server/results/qwen4-json-m4pro.jsonl) compare the default
release builds of `aff34de` and this change on Qwen4-35B-A3B 4-bit with 16-bit KV.
Each mode uses one coding prompt and a 64-token continuation. All 960 token positions
match their baseline across the five modes and three repeats. The timing ranges overlap
in every mode. The comparison covers this prompt and machine only.
