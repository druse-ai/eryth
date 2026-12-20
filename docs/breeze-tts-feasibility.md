# Breeze TTS 2 in eryth: feasibility and plan

Feasibility analysis for running Breeze TTS 2 (`mlx-community/Breeze-TTS-2-mlx-8bit`, derived from
`BreezeBlue/Breeze-TTS-2`, research and non-commercial license) natively in eryth on Apple Silicon, with an
OpenAI-compatible streaming speech server.

**Verdict: build (expected 2.4-2.9x speedup at cfg 4 on M4 Max, 2.2-2.5x on M4 Pro).** Measured `mlx-audio 0.6.12`
on M4 Max runs at RTF 0.561 (44.9 ms/frame) and 360 ms time to first audio (TTFA) at `cfg_scale=4` with voice cloning.
In `mlx-audio`, 73.6% of frame time sits in the depth decoder running 32 separate batch-1 passes per frame. Batching
CFG into one weight read, fusing depth positions 0 and 1, running each frame in one Metal command buffer with on-GPU
sampling, converting the F32 codec decoder to FP16 weights with fused SnakeBeta, and caching the reference voice
prefix KV state yields expected **RTF 0.19-0.23** on M4 Max (target <= 0.30), **RTF 0.37-0.43** on M4 Pro (target
<= 0.50), and TTFA **50-100 ms** on M4 Max / **120-190 ms** on M4 Pro (target <= 250 ms).

## 1. Breeze TTS 2 architecture

Checkpoint `mlx-community/Breeze-TTS-2-mlx-8bit` (`model_type: "breeze_tts"`, 3,886 MB `model.safetensors` plus
682 MB `audio_tokenizer/model.safetensors`) uses OCP MXFP8 (`group_size: 32`, `bits: 8`, `mode: "mxfp8"`): four FP8
E4M3FN bytes packed little-endian per `uint32` word, with one `uint8` E8M0 shared exponent (`2^(e - 127)`) per 32
weights (1.03125 bytes/param; no bias). Verified bit-for-bit against `mlx.core.dequantize`.

| Component | Architecture & dimensions | Disk size | Active / frame |
|---|---|---:|---:|
| Text encoder | Bidirectional T5Gemma2 (`t5gemma2_text`) + `text_encoder_proj`: 26 L, H=1152, FF=6912, 4Q/1KV, HD=256, 5:1 sliding(512)/full, offset RMSNorm (`1+w`), approx GELU, linear full RoPE (8x), proj 1152->2048 | 1,326.3 MB (embed BF16, layers MXFP8) | prompt only |
| Backbone | Qwen3-1.7B (`qwen3`) + 16-codebook summed audio embedding (`32816x2048`) + `lm_head` (`2048->2052`): 28 L, H=2048, FF=6144, 16Q/8KV, HD=128, Q/K RMSNorm, RoPE theta=1e6 | 1,527.2 MB (MXFP8) | 1,457.6 MB / pass |
| Depth decoder | Llama codebook decoder (`breeze_depth_decoder_model`): 12 L, H=1024, FF=8192, 8Q/2KV, HD=128, Llama3 RoPE theta=5e5, proj `2048->1024`, 15 `codebooks_head` `1024->2051` BF16 | 478.4 MB (layers MXFP8, heads BF16) | 350.3 MB / step (15-16 steps) |
| Unused `embed_text_tokens` | Present in checkpoint (`262158x2048` MXFP8), never called at inference | 553.7 MB | 0 MB (skip) |
| Codec encoder | Mimi SEANet + 8L causal transformer (H=512, 8H, win 250) + SplitRVQ (16 codebooks, 24 kHz -> 12.5 Hz) | 224.9 MB (F32) | ref clip only |
| Codec decoder | `Qwen3TTSTokenizerV2` (`qwen3_tts_tokenizer_12hz`): SplitRVQ -> `pre_conv`(k=3) -> 8L sliding(72) transformer (H=512, 16H, FF=1024) -> 2x ConvT+ConvNeXt (2x,2x) -> 4-stage SEANet SnakeBeta `[8,5,4,3]` (1536->96->1) | 457.3 MB F32 (228.6 MB FP16) | 421.5 MB F32 / chunk (211 MB FP16) |

### CFG, instruct, and voice cloning

At 12.5 frames/s (80.0 ms of 24 kHz audio per frame), each frame emits 16 RVQ codes (`[0, 2048)` valid; `[2048, 2051)`
masked to `-inf`; `2051` is backbone EOS):

1. **Prompt layout.** Given `(ref_audio, ref_text)` and speaker tag `[S0]`:
   - `prefix = [proj(text_enc("[S0]" + ref_text)), sum_cb(embed_audio(mimi_encode(ref_audio))), embed_audio(eos_codes)]`.
   - Conditional prompt: `prefix || proj(text_enc("[S0]<ins_bos>" + instruct + "<ins_eos>" + text))`.
   - Unconditional prompt (when `instruct` is set and `cfg_scale != 1`): `prefix || proj(text_enc("[S0]" + text))`.
   - `prefix` is identical for both branches and across every line in the same voice.
2. **Per-frame loop.** Backbone outputs `cond_hidden` (and `uncond_hidden`). `lm_head` mixes logits as
   `uncond + cfg_scale * (cond - uncond)` and samples codebook 0 (`temp=0.9`, `top_k=50`, `top_p=1.0`). Depth decoder
   starts a fresh KV cache per frame, feeds position 0 (`backbone_hidden`), then runs 15 sequential steps feeding
   codebook `k` to predict `k+1` via `codebooks_head[k]` with the same CFG mix. All 16 codebooks are embedded, summed,
   and fed back to the backbone.
3. **Streaming decode.** Every `chunk_frames` frames (4 frames = 320 ms in `mlx-audio` server; 1 frame = 80 ms on
   CUDA), `streaming_step` decodes incrementally with causal conv ring buffers, ConvTranspose overlap-add tails, and an
   8-layer sliding-72 KV cache.

### Profile of `mlx-audio 0.6.12` on M4 Max

Measured uncontended on an M4 Max (40-core GPU, 48 GB, 546 GB/s rated; local speech server stopped during
timing), N=3 warm repeats per cell, voice "Diana" (11.06 s clip = 139 audio frames + 53 ref text tokens = 193 shared
prefix tokens), 26-token test line, `instruct = "Speak warmly and clearly, at an easy pace."` (38 cond tokens), seed 42.

| Mode | Median RTF (range) | ms / frame | TTFA (ms) | Steady chunk (ms) | Audio (s) / frames |
|---|---:|---:|---:|---:|---:|
| `cfg=1`, chunk 4 (320 ms) | 0.419 (0.419-0.422) | 33.53 | 223.3 | 128.1 | 5.52 / 69 |
| `cfg=4`, chunk 4 (320 ms) | 0.561 (0.561-0.562) | 44.89 | 360.3 | 170.9 | 7.44 / 93 |
| `cfg=4`, chunk 1 (80 ms) | 0.624 (0.624-0.624) | 49.93 | 237.0 | 47.9 | 7.44 / 93 |
| `cfg=4`, no ref, chunk 4 | 0.554 (0.547-0.557) | 44.35 | 225.7 | 174.3 | 6.32 / 79 |

Per-frame and prompt breakdown (medians over 30 warm frames):

| Stage | `cfg=1` (ms) | `cfg=4` (ms) | Share (`cfg=4`) | Cause in `mlx-audio` |
|---|---:|---:|---:|---|
| Depth decoder (`start_frame` + 15 steps) | 25.33 | 33.03 | 73.6% | 32 separate batch-1 passes (11.14 GB/frame), 15 `async_eval` boundaries |
| Backbone decode (28L Qwen3) | 5.68 | 8.02 | 17.9% | 2 separate batch-1 passes (2.91 GB/frame) |
| Codec `streaming_step` (4f amortized) | 2.60 | 2.59 | 5.8% | 10.37 ms/4f (SEANet 8.21, transformer 1.58, upsample 0.83, RVQ+pre 0.76); F32 |
| `lm_head` + codebook 0 sample | 0.33 | 0.35 | 0.8% | Host readback `.item()` |
| **Steady sum per frame** | **33.94** | **43.99** | **98.0%** | (+2.57 ms/frame amortized prompt over 93 frames) |
| Prompt total (before frame 0) | 112.27 | 238.61 | (66% TTFA) | Encodes `ref_audio` (2x18.7 ms) and `ref_text` (2x17.0 ms) twice; prefills 193-tok prefix twice (2x72.4 ms) |

An MLX microbenchmark confirmed the mechanism: batching `cfg=4` to `batch=2` cut backbone decode from 8.02 to 5.44 ms,
and batching depth to `batch=2` while fusing positions 0 and 1 (15 passes vs 32) cut depth time from 33.03 to 21.22 ms.

## 2. Fit with eryth and expected speedup

### What applies from eryth

- **Model unit dispatch (`src/models.h`, `src/models.mm`).** Matches `model_type == "breeze_tts"` in `config.json` and
  reads all shapes, layer counts, RoPE configs, and quantization fields at load (`AGENTS.md`).
- **Zero-copy safetensors (`src/store.h`) and single-CB passes.** One Metal command buffer per frame (backbone +
  `lm_head` + 15 depth steps) with `QW_SPIN=1` polling keeps SoC fabric clocks high and removes per-layer MLX/Python
  dispatch overhead.
- **Multi-row fused-weight decode matvecs.** `cfg=4` reads every weight once for `[cond, uncond]` (`batch=2`, same
  weight traffic as `cfg=1`). Depth step 0 fuses position 0 (`backbone_hidden`) and position 1 (`embed(cb0)`) as a
  4-row matvec (`batch=2 x seq=2`), cutting depth passes from 32 to **15** (5.25 GB vs 11.14 GB).
- **Exact prompt KV caching.** The 193-token voice prefix KV for Qwen3-1.7B is 22.1 MB (bf16). Caching it per voice
  cuts prompt time from 238.6 ms to ~27 ms (suffix text encoder + suffix prefill only), shared by both CFG branches.
- **Rust server (`server-rs/`).** `tokenizers` loads `tokenizer.json` natively with no Python runtime.

### Why MTP / DFlash speculative decoding does not apply

Breeze TTS 2 ships no MTP head or DFlash drafter. Backbone decode is only ~21% of batched-CFG frame time (depth is
~72%), and frame `t+1` cannot enter the backbone until all 16 sampled (`temp=0.9`, `top_k=50`) codebooks of frame `t`
are summed. Prompt-lookup drafting does not apply to high-entropy acoustic RVQ tokens.

### What is new

1. **MXFP8 kernels.** E4M3FN byte LUT + E8M0 scale (`uint(s) << 23`) per 32 weights, specialized for 1/2/4 rows per
   weight read, plus tiled prefill matmul.
2. **T5Gemma2 bidirectional text encoder.** 26 layers with offset RMSNorm (`1+w`), `eoi_embedding`, Q/K norm, 5:1
   sliding/full attention masks, linear full RoPE (8x), and approximate GELU.
3. **On-GPU deterministic CFG + sampling.** One threadgroup per codebook mixes CFG, masks `[2048, 2051)`, applies
   optional repetition penalty, top-k/top-p, temperature, and draws from a counter-based PRNG keyed by
   `(seed, frame, codebook)`. Zero host syncs mid-frame; identical seed yields bit-identical audio.
4. **Metal audio codec.** Streaming `Qwen3TTSTokenizerV2` decoder with FP16 weights (211 MB, FP32 accum), fused
   SnakeBeta, causal conv buffers, ConvTranspose overlap-add, and sliding-72 transformer in one CB per chunk; plus
   Mimi encoder in Metal run once per unseen reference clip and cached.
5. **Speech HTTP API, voice library, and loudness (`server-rs/`).**

### Expected speedup (8-bit MXFP8 checkpoint, no requantization)

Active autoregressive weight reads per frame at `cfg=4`: **1.458 GB (backbone) + 5.254 GB (15-pass depth) = 6.712 GB**.
At eryth's 80-88% sustained matvec bandwidth (440-480 GB/s on M4 Max; 220-240 GB/s on M4 Pro):

| Metric (`cfg=4`, voice "Diana") | `mlx-audio` measured | eryth expected (M4 Max) | eryth expected (M4 Pro) | Target |
|---|---:|---:|---:|---:|
| Backbone decode (ms/frame) | 8.02 | 3.0-3.5 | 6.1-6.8 | — |
| Depth decoder (ms/frame) | 33.03 | 11.0-13.0 | 21.9-24.5 | — |
| Codec decode, 4f amortized (ms/frame) | 2.59 | 0.9-1.4 | 1.8-2.8 | — |
| **Total steady ms/frame** | **44.89** | **15.0-18.0** | **29.8-34.1** | <= 24 / <= 40 |
| **Steady RTF (chunk 4)** | **0.561** / **0.88-1.00** | **0.19-0.23** | **0.37-0.43** | **<= 0.30 / <= 0.50** |
| **Speedup vs `mlx-audio`** | 1.0x | **2.4-2.9x** | **2.2-2.5x** | >= 1.5x |
| Prompt time, warm voice (ms) | 238.6 | 25-32 | 45-55 | — |
| **TTFA: 1f / 2f / 4f first chunk (ms)** | **237 / — / 360** | **45 / 65 / 100** | **85 / 120 / 190** | **<= 250** |

Adaptive chunking (1-2 frames = 80-160 ms for the first chunk, then 4 frames = 320 ms steady) gives <100 ms TTFA with
minimal codec amortization cost.

## 3. Build plan and streaming API

### Modules (each <= 1,500 lines)

1. **Config and MXFP8 loader (~450 lines):** parse `breeze_tts` and `audio_tokenizer` configs, validate shapes and
   quantization, mmap safetensors (skipping `embed_text_tokens`), precompute codec FP16 weights and codebook embeddings.
2. **Transformer kernels (~900 lines Metal):** MXFP8 1/2/4-row matvec and tiled matmul, T5Gemma2 bidirectional encoder,
   Qwen3 backbone, Llama3-RoPE depth decoder, and on-GPU deterministic CFG + top-k/top-p/temp sampler.
3. **Codec kernels (~850 lines Metal):** streaming `Qwen3TTSTokenizerV2` decoder and Mimi reference encoder.
4. **Runner, prefix cache, CLI, and `serve` (~900 lines ObjC++):** per-voice LRU KV prefix cache, single-CB frame loop,
   streaming codec decode, CLI (`--text`, `--voice`, `--instruct`, `--cfg`, `--seed`, `--out-wav`), and JSON-lines
   `serve` protocol with cancel on disconnect.
5. **Speech server in `server-rs` (~800 lines Rust):** enabled automatically by `eryth server` on `breeze_tts` models.

### Streaming HTTP API

- `POST /v1/audio/speech`: JSON `{input, model, voice, speed, response_format, instruct, ref_audio, ref_text, seed,
  cfg_scale, stream, normalize}`. Defaults: `seed=42`, `cfg_scale=4.0` when `instruct` is non-empty else `1.0`
  (clamped <= 10.0), `normalize=true`, `input` trimmed to 4,000 chars. Applies the accent-retention hint before
  selecting `cfg_scale`.
  - `stream: true`: `audio/wav` with `X-Sample-Rate: 24000`, `X-Stream: 1`, `Cache-Control: no-store`; sends a 44-byte
    16-bit mono 24 kHz WAV header with RIFF and data sizes `0xFFFFFFFF`, then little-endian PCM16 chunks. Disconnect
    cancels generation at the next frame boundary.
  - `stream: false`: bounded 16-bit mono 24 kHz WAV. Returns HTTP 503 if the engine stays busy past 20 s.
- **Voice library and loudness:** reads `voices.json` from `--voices-dir` (repeatable), restricting clip paths inside
  their library dir. Exposes `GET /v1/voices?model=` (`voices` + `details`: `name`, `gender`, `language`,
  `description`) and `GET /v1/voices/loudness`. Applies ITU-R BS.1770-4 K-weighted LUFS + `gains.json` (-20 LUFS,
  +-12 dB clamp) + `whole_line` / streaming `StreamLevel` (6 dB/s ramp within +-6 dB of voice gain) + smooth `tanh`
  limiter above -1 dBFS.
- `GET /v1/models` and `GET /health`: report `breeze` (`kind: "tts"`, `loaded`, `loadable`, `backend: "eryth"`) and
  machine/busy status (503 until ready).

### Verification plan

- **Component exactness vs `mlx-audio` on M4 Max:** T5Gemma2 embeddings (rel L2 < 5e-3), Mimi ref codes (>99% match),
  backbone and 15-step depth teacher-forced logits (KL and top-1 agreement), codec waveform on fixed codes (SNR > 45
  dB), and prefix KV cache vs fresh prefill (0.0 logit diff).
- **Determinism and audio quality:** same-seed runs produce bit-identical WAVs; Whisper transcription check on `cfg=1`
  and `cfg=4` Diana outputs.
- **CI and GPU checks:** `python3 tools/ci/check.py`, `tools/ci/native.sh` (ASan/UBSan + `-Wall -Wextra -Werror` + CPU
  selftests), GPU runs with `MTL_SHADER_VALIDATION=1`, and N=3 rotated interleaved benchmarks vs `mlx-audio` on M4 Max.
