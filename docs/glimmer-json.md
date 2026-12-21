# Glimmer JSON answers

The HTTP server passes the response format to the engine in one `generate` command. It also
passes the format to the template unless the exact compact schema already appears in a system
message. The Rust grammar runs inside the engine through the server library linked into
eryth. This keeps logits, random draws, speculative acceptance and KV updates together. Sending
a mask through the pipe for each token would put a round trip on the decode path.

A request starts at the recipient choice. Only the body to `user` follows the JSON grammar.
A `self` body can contain arbitrary reasoning, then its message end returns to the recipient
choice. The final brace forces the turn end. The grammar belongs to the generation, so cache
restores and subsequent requests start with no parser state.

The engine reads the model's ByteLevel vocabulary once on first use. It indexes raw token bytes
(including partial UTF-8) by first byte and preclassifies ordinary string pieces. At a choice it
masks a vocabulary row before greedy selection or temperature and top-k filtering. Work scales
with vocabulary size plus the bytes of candidate pieces needing a parser check. It advances only
on committed tokens. A forbidden draft has zero target probability, including for prompt lookup.
Fixed stretches such as keys and literal suffixes use the model's tokenizer and enter a single
multi-row pass up to the verify width. Streaming and the token budget count these ids normally.

## Request and protocol

On Glimmer chat completions, set `response_format` at the top level (takes precedence) or in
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

The engine advertises `"glimmer_json":true` in `info` when linked with the server library.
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
  object is free-form unless closed with `additionalProperties: false`.
- `items` (one schema), nonnegative integer `minItems` and `maxItems`.
- Scalar `enum` and `const`, with optional matching type. String `description` and `title`, and
  `default`, are annotations. Unsupported keywords and schema nesting beyond 24 levels are errors.

Structured requests select reasoning and a user answer only. They omit commentary and tool calls.
Check `finish_reason` before parsing the assembled content. A token or context limit still returns
`length` and may cut a JSON value short. A successful `stop` ends exactly one object.

## Verification

In constrained mode the engine uses greedy DFlash or lookup proposals even for sampled requests.
For each verified row it draws from the masked target distribution and compares the result to
the proposal. On the first mismatch the draw replaces the draft and the remaining rows are
discarded. Forced ids use the same verify buffer without counting as speculative proposals.
The last emitted token gets a final decode to leave the continuation logits unmasked.

`tools/glimmer_json_e2e.py` checks a local Glimmer server started with `--test-hooks`. Give it the
server URL and `--expect-draft dflash` or `--expect-draft none` for a server with `--dflash off`.
The mock server tests exercise the same CPU sampler with a premature stop ranked first.
