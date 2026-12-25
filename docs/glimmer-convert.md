# Converting a bf16 Muse Glimmer 1.5

eryth runs Muse Glimmer 1.5 from Meta's INT4 layout ([muse-glimmer.md](muse-glimmer.md)). Community variants, such as
fine-tunes and abliterated models, are published as bf16 safetensors. `tools/glimmer_convert.py` (numpy only) turns
one into a directory that `eryth --model DIR` loads, with Meta's shards, tensor names, offsets and index. It reads the
bf16 checkpoints tensor by tensor with HTTP range requests, so they are never on disk, and runs no code from a model
repo.

```
tools/glimmer_convert.py transfer --base meta-models/Muse-Glimmer-1.5-30B@REV --edited ORG/NAME@REV \
    --int4 DIR/Muse-Glimmer-1.5-30B-INT4 --out DIR/NAME-INT4
tools/glimmer_convert.py plain --src ORG/NAME@REV --int4 DIR/Muse-Glimmer-1.5-30B-INT4 --out DIR/NAME-INT4
```

REV is a full commit hash. `--int4` is a local copy of Meta's checkpoint: the output starts as a copy of it (on APFS a
clone, which takes space only for the tensors that change). The directory gets its name once it is complete, and its
`conversion.json` holds the sources, the numbers of every changed tensor and the shards' SHA-256s.

## Which mode

Meta trained its INT4 weights with quantization in the loop, so they are not the bf16 checkpoint rounded.

- **`transfer`** is for a checkpoint that is the original plus a low-rank edit of some matrices: directional ablation, or
  a merged LoRA. It compares every tensor of the two bf16 checkpoints, recovers each edit from the difference, and
  carries it to Meta's INT4 matrix. Scales, offsets and every other tensor stay Meta's bytes. It stops if a changed
  tensor is not a quantized language-model matrix, or if an edit is not low-rank.
- **`plain`** quantizes any bf16 checkpoint of this architecture with the formula of Meta's
  `qat_quantization_spec.json`: 4 bits, groups of 256, fp16 scale and fractional offset. The vision shard is copied
  from `--int4`, since Meta calibrated it separately; a checkpoint with a changed vision encoder needs more than this.

`check --int4 DIR` requantizes Meta's dequantized weights with that formula: all 27,853,389,824 codes come back.

## How an edit is carried over

An edit of this kind changes most weights by far less than a 4-bit step (about 2% of a matrix's norm, where rounding to
4 bits moves it by 12%), so adding it to the INT4 weights and rounding to nearest returns almost the same codes: the
edit is lost. Instead:

1. Both bf16 matrices are rounded on Meta's grid, and each INT4 code moves by the difference. The bf16 weights lie
   anywhere between two grid points, so the edit pushes the right share of them over a rounding boundary.
2. A few more codes move, picked at random (seeded) with probability |what is left| / step, until the weights hold the
   edit in its own output subspace.

If the edit is a projection (W' = W - P M P'W, as in directional ablation), the same projection is applied to the INT4
matrix itself, so that what it removes is measured on the weights that run.

## Results for one abliterated checkpoint

`mrfakename/Muse-Glimmer-1.5-30B-abliterated@ab706eaa` against `meta-models/Muse-Glimmer-1.5-30B@4bc2b405`: of 1,436
tensors 104 differ (`self_attn.o_proj` and `mlp.down_proj` of all 52 layers), each by a rank-2 projection. The transfer
moves 4.0% of the codes of those matrices on average (2.6% to 5.5%), 1.12% of all codes.

`tools/glimmer_quality.py` runs the bf16 and INT4 weights through the transformers layers on the CPU (fp32 activations).
On the 1,792-token prompt of eryth-prompts-v1 (`ids_2048`):

| Reference | Weights | Mean KL | Same top token | Perplexity (reference) |
|---|---|---:|---:|---:|
| original bf16 | Meta's INT4 | 0.160 | 85.3% | 21.51 (22.74) |
| original bf16 | `plain` | 0.262 | 80.9% | 20.92 (22.74) |
| edited bf16 | Meta's INT4 + edit, not rounded again | 0.176 | 81.5% | 20.64 (22.46) |
| edited bf16 | `transfer` | 0.183 | 80.7% | 20.93 (22.46) |
| edited bf16 | `plain` | 0.253 | 77.7% | 20.68 (22.46) |

The third row is the best a transfer can do, so rounding the edit costs 0.007 of KL. Perplexity on one prompt does not
separate the conversions; KL does. In eryth itself (`tools/glimmer_ppl.py`, tokens 1,024 to 1,535 of the same prompt)
perplexity is 15.53 for Meta's INT4 and 15.63 for the transferred checkpoint.

On four ordinary prompts (a story, a function, a sum, an explanation; 384 greedy tokens each) drafted output with
`--fast-verify 0` is token for token plain greedy's for both checkpoints. DFlash 2 alone gives 3.0 tokens per round on
the transferred checkpoint and 3.1 on Meta's. With the default fast verify on an M5, 3 of 4 outputs differ from plain
greedy's on the transferred checkpoint and 2 of 4 on Meta's.

## What the transfer changes: doubled tool names

The transferred checkpoint writes `read.read` for a tool `read` more often than Meta's INT4: in 27 of 40 sampled
replies to one request, against 10 of 40. The server reads both names ([muse-glimmer.md](muse-glimmer.md)). Mean
probability of doubling the name, at the same points of four of those replies (the method of
`tools/glimmer_quality.py`):

| Weights | In the recipient | In the invoke |
|---|---:|---:|
| original bf16 | 0.00 | 0.13 |
| edited bf16 | 0.00 | 0.11 |
| Meta's INT4 | 0.00 | 0.26 |
| Meta's INT4 + edit, not rounded again | 0.11 | 0.57 |
| `transfer` | 0.16 | 0.61 |

The edit alone does not cause it, and neither does rounding: most of it comes from the edit on top of Meta's INT4
weights. So a low KL on prose does not rule out changes in rare, sharp choices.

## Drafting

The DFlash 2 drafter belongs to the target's hidden states, which an edit changes a little. The target verifies every
draft, so `--fast-verify 0` output stays plain greedy's ([muse-glimmer-dflash.md](muse-glimmer-dflash.md)); only the
share of accepted drafts can fall. eryth looks for the drafter at `<model>-assistant`: link Meta's
`Muse-Glimmer-1.5-30B-INT4-assistant` there, or pass `--dflash DIR`.
