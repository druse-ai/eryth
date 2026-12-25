# Images

eryth takes still images in the prompt of models with a vision tower, through the server and the CLI. This page
describes Qwen4-35B-A3B; [Muse Glimmer 1.5](glimmer-vision.md) shares the requests, limits and protocol.
A text-only context doesn't use any of this: the tower's kernels and buffers are made when the first image arrives.
Snapshots may keep the tower as mlx-lm or as mlx-vlm writes it: they differ in tensor names and in the order of the patch
embedding's weights, which eryth reorders before the first image.

## Use

Server: OpenAI content parts with `data:` URLs, several per message and in any turn.

```
{"role": "user", "content": [
  {"type": "text", "text": "What is in this picture?"},
  {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}]}
```

`/props` says `"modalities": {"vision": true}` when the model takes images. OpenAI's `detail` is ignored. The reply's
`timings` add `image_n` and `image_tokens` (images in the prompt and their tokens), `image_decode_ms`,
`image_encoded_n` (images that went through the tower; the others were in the prompt cache) and `image_encode_ms`.

CLI: `--image FILE`, once per image. The ids of `--ids` hold one image token (`<|image_pad|>`, between
`<|vision_start|>` and `<|vision_end|>`) per image, and eryth repeats it as often as the image needs.

## Limits

An image file is untrusted input.

| | |
|---|---|
| sources | `data:` URLs only. `http(s)`, `file` and other URLs get a 400: a server that fetches any URL can be used to reach the network behind it |
| formats | PNG, JPEG, WebP, GIF (the first frame); EXIF orientation is applied, transparency is put on white |
| file | 32 MB, 64 megapixels, 32,768 pixels per side, aspect ratio 200, checked before pixels are decoded |
| after resizing | `--image-max-pixels`, default 4,194,304 (4,096 tokens); the model's own limit is 16,777,216 (Muse Glimmer: 4,096 tokens of 28 x 28) |
| smaller images | `--image-min-pixels`, Qwen4 only, default the model's own 65,536: smaller images are enlarged to at least that; at most a quarter of `--image-max-pixels` |
| request | 64 images, 64 megapixels after resizing |

The server decodes in a helper process per image (`eryth server --image-helper`), which has no access to files or the
network (macOS sandbox), a memory limit in the decoder, and at most 20 s of CPU and 30 s of wall time. If the sandbox
can't be entered, the image is refused. The CLI uses the same helper.

## What Qwen4 reads well and badly

Qwen4-35B-A3B in 4 bits misreads, drops or joins words of plain signs at some letter sizes. This is the model, not the
resize or the tower: mlx-vlm with the same weights and llama.cpp with another 4-bit file make the same kind of mistakes.
`--image-min-pixels 524288` enlarges small images before the tower, which helps and costs tokens. It is off by default.

Signs read word for word, greedy, thinking off, on an M4 Max:

| | 24 signs of different sizes and shapes | their image tokens | six signs of 640 x 320, white on red |
|---|---|---|---|
| default | 18 (uncensored variant: 17) | 6,468 | 0 (0) |
| `--image-min-pixels 262144` | 22 (23) | 8,510 | 6 (6) |
| `--image-min-pixels 524288` | 24 (24) | 13,890 | 6 (6) |
| `--image-min-pixels 1048576` | 23 (24) | 25,642 | 6 (6) |
| mlx-vlm, default size | 18 | | 0 |
| llama.cpp, default size | | | 0 |
| Muse Glimmer 1.5, default size | 24 (24) | 8,453 | (6, on an M5 Max) |

The 24 signs are `fixtures/signs`: short texts in one typeface. Small print, handwriting and photos of text were not
measured, and neither was an 8-bit or bf16 text model, so whether 4 bits are the reason is open. Check text that
matters, names and numbers above all.

## How it works

1. **Pixels** (`server-rs/src/vision.rs`). Both sides are rounded to multiples of 32 with 65,536 pixels (`--image-min-pixels`) at least, then
   the image is resized with torch's antialiased bicubic on 8-bit values, as transformers' processor does it.
2. **Tower** (`src/vision.mm`, `src/kernels_vision.metal`). 27 blocks over 16 x 16 patches, and a merger that makes one
   row of the text model's width out of 2 x 2 patches. Weights are read as stored (bf16); activations are fp32. Every
   patch attends to every other, so the time grows with the square of the pixel count.
3. **Merge.** After the embedding step of the batched prefill, rows of image tokens are replaced with the features.
   A prompt with images always takes the batched path.
4. **Positions.** Text counts up on all three rotary axes. An image that starts at position p gives its tokens
   (p, p + row, p + column), and the text after it goes on at p + max(rows, columns). Contexts with images use variants
   of the two kernels that rotate (`src/kernels_rope.metal`), which read the positions from a table.
   Text-only contexts run the same kernels as without this feature.
5. **Prompt cache.** The server compares image tokens by a hash of the resized pixels, so two images of the same size
   are different prompts, and an image of an earlier turn is not encoded again. Snapshots carry the positions.

## Protocol

`prefill` takes `images`, a list in prompt order:

| field | |
|---|---|
| `at` | index in this message's `ids` of the image's first token |
| `width`, `height` | pixels, multiples of 32 (Muse Glimmer: 28); the image covers `width / 32 * height / 32` image tokens |
| `rgb` | base64 of `width * height * 3` bytes, row by row |
| `hash` | 64 characters that identify the content |

The reply adds `image_n` and `image_ms`. An image can't be split between two `prefill` commands. A refused image leaves
the live state as it was.

## Checks

References: transformers 5.27.1 with torchvision (pixels, tower, positions) and mlx-vlm 0.8.5 (text). The images in
`fixtures/vision` and `fixtures/signs` are drawn by `tools/vision_images.py`.

| what | passes when | command |
|---|---|---|
| pixels vs transformers | lossless files: the same bytes; JPEG and lossy WebP: mean difference at most 1 of 255, largest 24, because decoders may round differently | `tools/vision_ref.py pixels --eryth build/eryth`, also with `--min-pixels N` |
| tower vs transformers in fp32 | the relative L2 error is no larger than that of transformers' own bf16 run, and every token's cosine is at least 0.999 | `tools/vision_ref.py tower`, `build/eryth --image FILE --dump-vision DIR`, `tools/vision_ref.py compare` |
| positions vs transformers | 200 random layouts of text and images are equal | `tools/vision_ref.py positions --eryth build/eryth` |
| greedy text vs mlx-vlm, teacher-forced | reported, not a pass or fail: mlx-vlm's text is not bit-identical to eryth's without images either ([correctness](correctness.md)) | `tools/vision_ref.py text` |
| a model on a Mac, through the server: does image input work at all. One large sign, so it doesn't show how well a model reads (see above) | a photo, a sign, a chart, a follow-up in a second turn and a tool call are answered correctly | `tools/vision_cell.py --model DIR` |
| reading: 24 signs of different sizes and shapes | reported per model and setting: every word of a sign must be right (see above) | `tools/vision_signs.py --model DIR` |
| split prefill, snapshots, truncate, refused images, text after images | the full next-token logits are the same bytes as one fresh prefill's | `tools/vision_check.py --model M` |
| drafters with images | lookup, MTP and DFlash give the plain greedy tokens | `tools/vision_check.py --mtp-weights FILE --dflash DIR` |
| server on the real model | the answers name what the images show; cached and drafted equal uncached and plain | `tools/vision_server_check.py --model M` |
| messages, refusals, prompt cache | mock engine, no GPU | `server/setup.sh` |

## Video

Video parts are not accepted. They would need:

- decoding untrusted video files (a far larger attack surface than still images), and limits on duration and frames;
- frame sampling as in the model's `video_preprocessor_config.json`, with pairs of different frames per patch (an
  image fills both with the same pixels);
- tower attention inside each frame pair instead of over the whole input;
- the chat template's video tokens with a timestamp before each frame pair, and positions per frame pair;
- a pixel budget over all frames, and the same checks against the references.
