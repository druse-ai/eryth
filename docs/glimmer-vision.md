# Images with Muse Glimmer 1.5

eryth takes still images in Muse Glimmer 1.5's prompts, through the server and the CLI. Requests, limits, the sandboxed
decoder, the engine protocol and the timing fields are those of [images](vision.md); this page has what differs.

## Use

Server: `image_url` parts with `data:` URLs, as for every model with a vision tower. The template writes one
`<|patch|>` per image; the server puts `<|image_start|>` and `<|image_end|>` around it, as the model's processor does.

CLI: `--image FILE`, once per image; the ids of `--ids` hold one `<|patch|>` per image, between those marks.

A model directory without the vision weights answers text as before, and `info` says `"vision": false`.

## How it works

1. **Pixels** (`server-rs/src/vision.rs`). An image becomes a grid of 28 x 28 pixel tokens, at most 4,096 of them: the
   grid whose aspect ratio is nearest to the image's, at about its own size. The resize is torch's antialiased
   Lanczos on 8-bit values. Two grids can be equally near (common with square images); eryth takes the larger one,
   where transformers takes whichever its set yields first.
2. **Tower** (`src/glimmer_vision.mm`, `src/kernels_glimmer_vision.metal`). 50 blocks over 14 x 14 patches. 13 blocks
   attend to the whole image, the others inside windows of 32 x 32 patches. Four patches make one token, and an
   adapter brings it to the text model's width. The tower's INT4 and INT8 weights are dequantized to bf16 one block at
   a time; activations are fp32.
3. **Position grid.** Glimmer 1.5 samples its learned positions by (row, column) (`use_ij_pos_encoding`), 1.0 by
   (column, row). eryth refuses images with a config that lacks the option.
4. **Merge.** Rows of image tokens are replaced with the features after the embedding step of the prefill. Image
   tokens take ordinary positions and ordinary causal attention.
5. **Memory.** The vision file (1.66 GB) is mapped and the kernels compiled when the first image arrives.

Snapshots and the live state know which images they hold, so two images of the same size are different prompts.

## Checks

The reference is transformers' `muse_glimmer` with torchvision. Its 5.28.0.dev0 ignores `use_ij_pos_encoding`;
`tools/glimmer_vision_ref.py` corrects that (`ij_positions`).

| what | passes when | command |
|---|---|---|
| pixels vs transformers | the same bytes | `tools/glimmer_vision_ref.py pixels --eryth build/eryth` |
| image sizes vs transformers | 400 random sizes give the same grid, ties aside | `tools/glimmer_vision_ref.py sizes --eryth build/eryth` |
| tower vs transformers in fp32 | the relative L2 error is no larger than that of transformers' own bf16 run, and every token's cosine is at least 0.999 | `tools/glimmer_vision_ref.py tower`, `build/eryth --image FILE --dump-vision DIR`, `tools/glimmer_vision_ref.py compare` |
| greedy text vs transformers, teacher-forced | reported, as for [text](muse-glimmer.md#exactness) | `tools/glimmer_ref.py tf --features NAME.npy` |
| split prefill, snapshots, truncate, refused images, text after images, DFlash with images | as for [Qwen4](vision.md#checks) | `tools/vision_check.py --model M --dflash DIR` |
| server on the real model | as for Qwen4 | `tools/vision_server_check.py --model M` |

Greedy text against the reference, plain, M4 Max: a photo 101 of 101 tokens, a chart 90 of 90, a window with a table
202 of 204. At the two others the reference's top logprob is at most 0.106 above that of eryth's token.

A prefill of one token runs the decode kernels, which round differently, with or without images, so the split check
leaves two tokens or more.

Video is not accepted ([why](vision.md#video)).
