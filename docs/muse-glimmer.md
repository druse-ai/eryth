# Muse Glimmer 1.5

eryth runs Muse Glimmer 1.5 (30B dense, text and [images](glimmer-vision.md)) from Meta's official INT4 checkpoint
(`meta-models/Muse-Glimmer-1.5-30B-INT4`) with its own Metal kernels. `eryth --model DIR` picks the engine by the
`model_type` in the snapshot's `config.json` (`src/models.mm`); the Qwen4 engine is separate. Community bf16 variants
run after [a conversion](glimmer-convert.md).

## What runs

- **Weights.** `fractional_q4`: 4-bit codes, an fp16 scale and offset per 256 weights, dequantized as
  `bf16((q + offset) * scale)`, which gives the trained bf16 weights exactly. Only the language-model shards are
  opened until an image arrives. Activations stay bf16 (W4A16).
- **Layers.** 52 layers, three sliding-window layers (2,048 keys, RoPE) to every global layer (full context, no
  RoPE). A local layer keeps its KV in a 4,096-slot ring; a global layer keeps every position, so the KV cache grows
  by 13 layers x 2 KV heads x 128 x 2 x 2 B = 13 KB per token.
- **Passes.** Each 2,048-token prefill chunk or decode token uses one command buffer. Decode reads each weight once
  per token in 4-bit matvecs (`GL_MVS` sets launch shapes). Decode attention packs 16 query heads per KV head into bf16
  MMAs over 8 keys. Prefill matmuls dequantize to half in threadgroup memory. M5 and later (GPU generation 17+,
  macOS 26.2+) use Metal 4 tensor ops (`g_mmn`, 32-token x 128-row bf16 tiles, `GL_NAX=0` disables them).
  On M4, global attention for chunks of at least 1,024 tokens shares each 32-key tile across 64 queries of
  one head. Each simdgroup reuses K and V for two sets of eight queries and skips unit softmax rescales.
  Each query keeps the same key order and reductions.
- **Serving.** `eryth serve` and `eryth server` run it with the engine protocol of `docs/protocol.md`: prefill, greedy
  or sampled generate, streaming and cancel, snapshots, restore and truncate (the server's prompt cache), and logits.
  A snapshot copies the global layers' KV up to its length and the local rings (and the drafter's ring). `truncate`
  also rewinds up to 2,048 positions (`info` `rewind`: the local ring is window plus one chunk), so the server reuses
  a cached prompt that the new one leaves near its end (a review's critic and judge). Rewinding into overwritten
  rows is refused, also after a restore (`tools/glimmer_rewind_check.py`). It has no
  presets: `info` reports preset `none`. Greedy and sampled generates draft with DFlash 2 and prompt lookup (below)
  when the drafter is found beside the model (`<model>-assistant`, or the same repo in the Hugging Face cache), where
  `eryth drafters --model DIR` downloads it (pinned revision, SHA-256 checked), or given with `--dflash DIR`;
  `--dflash off` or `--exact-plain` turns drafting off, and `"dflash": 0` or `"draft": "none"` in a request. On M5 and
  later drafted output is checked against the reference, not bit-identical to plain greedy, and `info.settings.exact`
  is false; `--fast-verify 0` makes it bit-identical. `spec` and `mtp` above 0 are refused. `tools/serve_test.py
  --no-spec --dflash DIR` passes on it, with and without `--engine-args "--fast-verify 0"`.

## Chat format

`eryth server` renders Glimmer's own `chat_template.jinja` (byte-identical to transformers' `apply_chat_template` for
the 10 message lists in `server/tests/cases_glimmer.py`: reasoning, commentary with parallel tool calls, tool results
matched by `tool_call_id`, namespace and deferred tools, every `reasoning_effort`, `response_format`) and parses the
reply into OpenAI fields (`server-rs/src/glimmer.rs`). `tools/glimmer_server_e2e.py` runs a tool call, its result and
the streamed answer through a running server and the real model, at the card's sampling.

- **Request.** `reasoning_effort` (top level or in `chat_template_kwargs`) is `low`, `medium`, `high` or `xhigh`
  (the template default); `none` and `minimal` map to `low`, anything else is a 400. Other template variables
  (`current_date`, which defaults to today, `cutoff_date`, `deferred_render_mode`, `response_format`) go in
  `chat_template_kwargs`. [Structured answers](json.md) also take top-level `response_format` and
  constrain the user message to JSON. Tools may be OpenAI functions or `{"type": "namespace", "name", "tools": [...]}`
  groups, whose functions the model calls as `NAMESPACE.NAME`.
- **Reply.** The generation prompt ends in `<|start|>assistant`; the model writes messages
  ` to=RECIPIENT<|message|>BODY`, each ended by `<|eom|>` (more follow) or `<|eot|>` (the turn ends; it and
  `<|end_of_text|>` are the stop tokens, from `generation_config.json`). `self` messages are `reasoning_content`,
  `commentary` and `user` messages are `content` (several are joined with a blank line), and a message to a
  declared tool holding one `<atem:invoke>` of that tool is a tool call. The model often doubles a plain function's
  name: `read.read` means `read` when only `read` is declared. Parameter values are strings unless the
  tool's schema says otherwise; the template's escapes (`< |` for `<|`, HTML entities in names) are undone.
- **What stays text.** Without `tools` (or with `tool_choice: "none"`) a tool message is content. So is one that
  does not parse, names another tool, or was cut off by `max_tokens`, and a call block in a message to the user
  (it may be quoted from a file); earlier messages keep their meaning.
  Output with no `<|message|>` at all is content, unless it is only a cut-off header.
- **Streaming.** Reasoning and content stream as they arrive, with a possible `<|eom|>` or `<|start|>` held back;
  each tool call goes out whole when its message ends. The deltas add up to the non-streamed reply.
- **Prompt cache.** A reply sent back unchanged re-renders as the model wrote it (reasoning, commentary, then one
  message per call), so `--cache-generated` reuses the live state across agent turns.

## Exactness

The reference (`tools/glimmer_ref.py`) runs transformers 5.27.1 `muse_glimmer` on the GPU with the same dequantized
weights, bf16 with fp32 attention and LM head. `tools/glimmer_check.sh MODEL IDS OUT` runs both checks.

- **Teacher-forced.** How often the reference picks the same token given eryth's 128 greedy tokens. The gap is the
  reference's top logprob minus its logprob for eryth's token.
- **Per layer.** Relative L2 per token for each half-layer's prefill output. The reference starts each half at
  eryth's dumped hidden state so errors do not compound.

`tools/glimmer_prompts.py` builds eryth-prompts-v1 with Glimmer's tokenizer and template (hashes in
`tools/prompt_set/glimmer_manifest.json`). `tools/glimmer_exact_row.py` records host, commit and model hashes for
[M4 Max](bench/glimmer-exactness-m4max.jsonl) (Mac16,6, macOS 26.6.2) and
[M5 Max](bench/glimmer-exactness-m5max.jsonl) (Mac17,14, macOS 27.2, tensor ops). Both have 40 GPU cores.

| machine | prompt (tokens) | greedy agreement | max logprob gap | top-20 abs dlogprob, mean / max | attention half rel. L2, mean / worst token | MLP half rel. L2, mean / worst token |
|---|---|---|---|---|---|---|
| M4 Max | 2K (1,792) | 128 / 128 | 0 | 0.069 / 2.34 | 5.7e-4 / 4.9e-3 (52 layers) | 2.8e-5 / 5.9e-3 (52 layers) |
| M4 Max | 8K (7,936) | 128 / 128 | 0 | 0.069 / 1.75 | 5.9e-4 / 5.3e-3 (9 layers) | 2.7e-5 / 3.7e-3 (9 layers) |
| M4 Max | 16K (16,128) | 128 / 128 | 0 | 0.073 / 1.08 | 6.0e-4 / 5.3e-3 (9 layers) | 2.7e-5 / 3.7e-3 (9 layers) |
| M4 Max | 32K (32,512) | 127 / 128 | 0.026 | 0.079 / 1.07 | 6.3e-4 / 6.7e-3 (9 layers) | 2.7e-5 / 3.7e-3 (9 layers) |
| M5 Max | 2K (1,792) | 128 / 128 | 0 | 0.079 / 1.69 | 5.7e-4 / 5.0e-3 (52 layers) | 2.7e-5 / 3.0e-3 (52 layers) |
| M5 Max | 8K (7,936) | 128 / 128 | 0 | 0.081 / 3.61 | 5.9e-4 / 5.3e-3 (9 layers) | 2.4e-5 / 3.7e-3 (9 layers) |
| M5 Max | 16K (16,128) | 128 / 128 | 0 | 0.084 / 2.54 | 6.0e-4 / 5.3e-3 (9 layers) | 2.4e-5 / 3.5e-3 (9 layers) |
| M5 Max | 32K (32,512) | 128 / 128 | 0 | 0.080 / 1.14 | 6.3e-4 / 6.7e-3 (9 layers) | 2.4e-5 / 4.0e-3 (9 layers) |

Rows marked 9 layers check layers 0-3, 25-27, 50 and 51 (local and global layers at both ends and the middle). The
MLP half is nearly bit-exact (median 0); the attention half carries the difference between fp32 and half/bf16 MMA
inputs. On the M4 Max at 32K, eryth's 87th token is a near-tie: the reference's top logprob is 0.026 above that of
eryth's token, and teacher-forced from eryth's token the next 41 agree.

Plain greedy rows: M4 Max eryth 7fde2d6, M5 Max 84f7b21. The M5 default (DFlash 2 and prompt lookup, tensor-op verify,
84f7b21), 256 tokens teacher-forced: 256 / 256 at 2K and 8K, 254 / 256 at 16K (gaps 0.052 and 0.031), 255 / 256 at
32K (0.037, at token 87, the near-tie above); every disagreement is a token whose logprob is within 0.06 of the top.

## Speed

`tools/glimmer_bench.sh` rotates eryth and llama.cpp's `llama-server` (`-fa on -ngl 99 -b 2048 -ub 512`, f16 KV,
one slot, `tools/llama_h2h.py ids`) over identical ids for three rounds per length. Both warm up on the first
1,024 tokens, prefill the full prompt and generate 128 plain greedy tokens. Time to first token is prefill wall
time. Decode counts tokens after the first. `tools/glimmer_table.py` reports median (min-max) from
[M5 Max](bench/glimmer-speed-m5max.jsonl) and [M4 Max](bench/glimmer-speed-m4max.jsonl), counting and excluding
rows `tools/rowguard.py` marks contended. llama.cpp uses Meta's `meta-models/Muse-Glimmer-1.5-30B-GGUF` at
`916bf4e` with `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (SHA-256 `ded20b3b...`) and, for drafting,
`dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (`f60ab6de...`). Decode tokens per joule use SMC system power
(`tools/power_log.py`), including eryth's CPU core polling the GPU (`QW_SPIN`, [design.md](design.md)).

M5 Max (Mac17,14, 40-core GPU, 128 GB, macOS 27.2), eryth 0300a92, llama.cpp 79513e8fb. llama.cpp's 128 tokens
equal eryth's in every row.

| prompt (tokens) | engine | prefill tok/s | time to first token, s | decode tok/s | decode tokens per joule | rounds (contended) |
|---|---|---|---|---|---|---|
| 2K (1,792) | eryth | 990.3 (990.1-990.4) | 1.8 (1.8-1.8) | 37.4 (37.4-37.4) | 0.27 (0.26-0.28) | 3 (0) |
| 2K (1,792) | llama.cpp | 734.6 (734.4-734.8) | 2.4 (2.4-2.4) | 34.2 (34.2-34.3) | 0.24 (0.24-0.25) | 3 (0) |
| 8K (7,936) | eryth | 911.6 (911.5-911.8) | 8.7 (8.7-8.7) | 37.2 (37.2-37.2) | 0.27 (0.26-0.27) | 3 (0) |
| 8K (7,936) | llama.cpp | 725.5 (725.3-725.7) | 10.9 (10.9-10.9) | 33.6 (33.6-33.6) | 0.24 (0.23-0.24) | 3 (1) |
| 16K (16,128) | eryth | 856.6 (856.6-856.6) | 18.8 (18.8-18.8) | 36.7 (36.7-36.8) | 0.27 (0.26-0.28) | 3 (1) |
| 16K (16,128) | llama.cpp | 705.4 (705.4-705.5) | 22.9 (22.9-22.9) | 32.6 (32.6-32.6) | 0.24 (0.23-0.24) | 3 (1) |
| 32K (32,512) | eryth | 768.6 (768.5-768.7) | 42.3 (42.3-42.3) | 36.0 (36.0-36.1) | 0.25 (0.24-0.27) | 3 (0) |
| 32K (32,512) | llama.cpp | 666.5 (666.3-666.6) | 48.8 (48.8-48.8) | 31.3 (31.3-31.3) | 0.22 (0.21-0.23) | 3 (0) |

M4 Max (Mac16,6, 40-core GPU, 48 GB, macOS 26.6.2), eryth 7fde2d6, llama.cpp 79513e8fb. llama.cpp's tokens equal
eryth's at 2K-16K; at 32K the first 86 do, and token 87 is the near-tie of the Exactness section.

| prompt (tokens) | engine | prefill tok/s | time to first token, s | decode tok/s | rounds (contended) |
|---|---|---|---|---|---|
| 2K (1,792) | eryth | 244.7 (244.7-245.4) | 7.3 (7.3-7.3) | 24.2 (24.1-24.5) | 3 (0) |
| 2K (1,792) | llama.cpp | 215.2 (209.0-216.5) | 8.3 (8.3-8.6) | 23.2 (23.1-23.3) | 3 (0) |
| 8K (7,936) | eryth | 219.3 (219.0-220.3) | 36.2 (36.0-36.2) | 22.9 (22.7-22.9) | 3 (0) |
| 8K (7,936) | llama.cpp | 194.9 (194.2-195.1) | 40.7 (40.7-40.9) | 22.2 (22.2-22.2) | 3 (0) |
| 16K (16,128) | eryth | 211.7 (207.5-211.8) | 76.2 (76.2-77.7) | 22.5 (19.6-22.7) | 3 (0) |
| 16K (16,128) | llama.cpp | 188.1 (187.4-188.5) | 85.8 (85.6-86.0) | 21.6 (21.6-21.7) | 3 (0) |
| 32K (32,512) | eryth | 200.5 (200.5-200.8) | 162.2 (161.9-162.2) | 21.7 (20.9-21.8) | 3 (0) |
| 32K (32,512) | llama.cpp | 173.1 (165.4-177.6) | 187.8 (183.0-196.5) | 14.3 (13.8-19.8) | 3 (0) |

The M4 Max is a laptop: every row's GPU peaked at 101-107 C and both engines throttled (eryth's decode pass takes
30.8 ms cool at depth 2K, 32 tok/s).

On M4 Pro, `tools/glimmer_prefill.py` compares [32 and 64 queries](bench/glimmer-prefill-m4pro.jsonl)
(bbf6e8d and c4173b5). `--long` compares [8 and 16 queries per simdgroup](bench/glimmer-prefill-long-m4pro.jsonl)
against c4173b5 through depth 1,000,000. Both time 1,792 tokens over zero KV in plain mode (three rotated rounds,
median and range, system energy, one CPU core polling up to 50 ms). `tools/glimmer_attn_check.mm --long` compares
output bits on nonzero KV.

## DFlash drafting

[DFlash and prompt lookup](muse-glimmer-dflash.md) covers verification, exactness and speed against llama.cpp.

## Kept off, and why

Measured on M4 Max unless specified, 2K prefill or decode at depth 2,048 / 131,072 (`--profile`,
`--profile-prefill`, `--decode-at`).

- **M4 Pro global attention**, 1,792 queries at depth 131,072, three rotated runs (median and range in GPU ms).
  Sharing a tile across 128 queries takes 686 (684-687) versus 599.6 (599.2-599.8) for 64 with the same masking.
  Prefetching the next K/V tile at 64 takes 604 (603.7-604.1).
  At depth 1,000,000 on M4 Pro, pairing query fragments without reordering the QK and PV loops takes
  4514 (4505-4515) versus 4448 (4447-4460) for c4173b5. Skipping unit rescales alone ties at 4459 (4443-4490).
- **Prefill matmul tiles other than 64x64 (2x2 simdgroups, BK 32):** BK 64, 128x64 and 64x128 within 2% (N=1 to
  2), 128x128 9% slower. 64x64 runs at 12.5-13.2 TFLOP/s cool, 81-85% of the 15.5 a register-only half MMA loop gets.
- **Prefill attention with the GQA heads packed** (each K/V tile staged once for 128 query rows, not 32): 8.9 against
  9.8 TFLOP/s at depth 0, 9.1 against 9.4 at 14K; it is bound by MMAs and softmax. M5 Max, 2 or 4 heads sharing each
  tile: 906 and 903 against 905 tok/s prefill at 8K, 763 (2 heads) against 761 at 32K (N=1).
- **M5 prefill matmul variants:** K steps of 64 or 128, 64x128 tiles, 8 simdgroups, reads two or four K steps ahead,
  split K: none beat 32x128 tiles, K step 32, reads a step ahead.
- **M5 decode with 32 weights per lane** (`GL_MVS="qkvg=1,1,32;gu=2,1,32;head=2,1,32"`) ties at one row
  (26.71 vs 26.65 ms). Exact verify (`g_mvn`) must sum K in the same lanes, slowing 4 / 8 / 16 rows to
  37.6 / 80.0 / 351 from 35.0 / 70.5 / 219 ms (`--verify-bench 7 --fast-verify 0`, depth 1,792).
  Tensor-op verify is unaffected.
- **Decode attention prefetching the next K and V:** 8.3 against 5.7 ms at 131K; M5 passes 26.8 against 26.6 ms at
  2K, 28.5 against 27.5 at 32K.
- **Prefill attention as tensor ops (M5)** with 32-query x 32-key tiles (S = QK^T and O += PV as matmul2d, the
  online softmax through threadgroup memory): 13.1 against 12.7 TFLOP/s for the simdgroup kernel at depth 63K, too
  little for its code; 64-query x 16-key tiles (to fit 32 KB of threadgroup memory) ran at 3.3 TFLOP/s.
- **Decode attention merging its own key blocks** (the last threadgroup of a KV head merges, no combine dispatch):
  28.7 and 30.0 against 26.8 ms per token at depth 2,048 on the M5 Max (16 and 32 blocks), the merge being serial. Decode attention with 8 or 16 simdgroups per threadgroup instead of 4: no faster at depth 2,048 or 32K.
