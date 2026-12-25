# Breeze TTS 2 in eryth

Native Metal inference and OpenAI-compatible streaming speech server for Breeze TTS 2
(`mlx-community/Breeze-TTS-2-mlx-8bit`, `model_type: "breeze_tts"`, research and non-commercial license) on Apple
Silicon. Shapes, layer counts, RoPE parameters, and quantization fields are read from `config.json` and
`audio_tokenizer/config.json` at load.

## Performance

Measured against `mlx-audio 0.6.12` on the same 8-bit MXFP8 weights, 3 rotated interleaved rounds per cell on idle
Macs (local speech servers stopped during timing), voice cloning with an 11.06 s reference clip (193 shared prefix
tokens: 53 reference text tokens, 139 Mimi audio frames, 1 audio EOS), `instruct = "Speak warmly and clearly, at an
easy pace."`, seed 42. Both engines receive identical warm-up with the same reference voice. Clock: wall time from
request start to first audio chunk (TTFA) and final audio frame (RTF = wall time / audio duration).

Reproducible script: [breeze_check.py](../tools/breeze_check.py). Raw rows:
[breeze-tts-bench.jsonl](breeze-tts-bench.jsonl).

### Apple M4 Max (40-core GPU, 48 GB)

| Mode (chunk / first chunk) | `mlx-audio` RTF (range) | `eryth` RTF (range) | Speedup | `mlx-audio` TTFA (ms) | `eryth` TTFA (ms, range) |
|---|---:|---:|---:|---:|---:|
| `cfg=1`, chunk 4 (first 1) | 0.425 (0.423-0.427) | **0.275** (0.274-0.284) | **1.55x** | 241 | **63** (62-104) |
| `cfg=4`, chunk 4 (first 1, default) | 0.565 (0.564-0.576) | **0.299** (0.293-0.299) | **1.89x** | 376 | **107** (74-111) |
| `cfg=4`, chunk 4 (first 4) | 0.577 (0.570-0.584) | **0.304** (0.300-0.308) | **1.90x** | 405 | **171** (141-172) |
| `cfg=4`, chunk 1 (first 1) | 0.638 (0.630-0.641) | **0.330** (0.329-0.330) | **1.93x** | 274 | **107** (74-108) |

Back-to-back over HTTP streaming (`eryth server`, warm prefix cache without interleaved MLX SLC eviction), M4 Max
sustains **RTF 0.283** and **69 ms TTFA** at `cfg=4`.

### Apple M4 Pro (20-core GPU, 48 GB)

| Mode (chunk / first chunk) | `mlx-audio` RTF (range) | `eryth` RTF (range) | Speedup | `mlx-audio` TTFA (ms) | `eryth` TTFA (ms, range) |
|---|---:|---:|---:|---:|---:|
| `cfg=1`, chunk 4 (first 1) | 0.589 (0.588-0.604) | **0.449** (0.445-0.453) | **1.31x** | 349 | **86** (85-128) |
| `cfg=4`, chunk 4 (first 1, default) | 0.915 (0.907-0.915) | **0.465** (0.456-0.465) | **1.97x** | 629 | **144** (107-145) |
| `cfg=4`, chunk 4 (first 4) | 0.918 (0.917-0.919) | **0.464** (0.457-0.464) | **1.98x** | 633 | **243** (209-245) |
| `cfg=4`, chunk 1 (first 1) | 1.002 (1.000-1.009) | **0.503** (0.493-0.506) | **1.99x** | 427 | **146** (109-181) |

Back-to-back over HTTP streaming on M4 Pro, warm `cfg=4` runs at **RTF 0.458-0.470** and **103-143 ms TTFA**.
At 1-frame streaming (`80 ms` chunks), `mlx-audio` exceeds real time (`RTF 1.002`) on M4 Pro while `eryth` runs at
**2x real time (`RTF 0.503`)**.

## Exactness and quality

Checked against `mlx-audio 0.6.12` on real weights (`tools/breeze_check.py exact`):

| Check | Result |
|---|---|
| Text encoder (26-layer T5Gemma2 + projection) | cosine `0.99991`, relative L2 `0.0134` |
| Mimi reference encoder (139 frames, 16 codebooks) | `100.0%` codebook-0 match, `100.0%` all-16-codebook match |
| Streaming codec decoder (30,720 samples, fixed codes) | SNR `62.62 dB`, correlation `1.000000`, max abs `0.0005` |
| Backbone teacher-forced logits (`cfg=4`, 16 frames) | `16/16` top-1 agree, mean KL `0.00407`, max KL `0.01252` |
| Depth decoder teacher-forced logits (`cfg=4`, 16x15 heads) | `216/240` top-1 agree, mean KL `0.01059` |
| Voice prefix KV cache vs fresh prefill | exact (`0.0` diff) |
| Seed determinism & `MTL_SHADER_VALIDATION=1` | identical WAV SHA-256, zero shader validation errors |
| Whisper `large-v3-turbo` intelligibility (`cfg=4`, voice clone) | `0.0%` WER (word-for-word match on both `eryth` and `mlx-audio`) |

## Architecture and kernels

Breeze TTS 2 streams 6.71 GB of MXFP8 weights per 80 ms frame (1.45 GB across 28 Qwen3 backbone layers plus 5.16 GB
across 15 passes of the 12-layer Llama depth decoder and 0.10 GB of embeddings/heads).

- **Pure-ALU 16-bit MXFP8 decode (`src/kernels_breeze.metal`):** OCP FP8 E4M3FN bytes decode directly via
  `uchar4` unpack and FP16 FMA subnormal adjustment (bit-exact across all 256 E4M3FN values, zero LUTs). Both
  threadgroup SRAM LUTs (32-way bank conflicts, ~109 GB/s) and constant-cache LUTs (divergent stalls on real
  weights, ~160 GB/s) lost on M4 Pro; pure-ALU decode sustains 221-238 GB/s on M4 Pro (~90% of DRAM roof).
- **Batched CFG and fused depth step 0+1 (`src/breeze_run.mm`):** Conditional and unconditional CFG branches share a
  single weight read (`batch=2`, matching `cfg=1` decode bandwidth). Depth step 0 fuses position 0 (`backbone_hidden`)
  and position 1 (`audio_embed(cb0)`) into one 4-row pass, reducing depth execution from 32 batch-1 passes to 15
  batched passes per frame.
- **Single-CB overlapped frame loop:** Each frame encodes `lm_head`, all 15 depth steps, on-GPU deterministic
  CFG + zero-sort parallel top-k sampling, and the next backbone step into one Metal command buffer; CPU command
  encoding for frame `f+1` overlaps GPU execution of frame `f`. Separate vectorized RMSNorm beat fusing RMSNorm into
  `gate+up`/`qkv` (which added barrier overhead across 2,048 threadgroups).
- **Split-K shared-prefix decode attention (`b_causal_attn_split`):** Splits backbone attention across 8 threadgroups
  per KV head and stages shared voice-prefix K/V tiles in threadgroup SRAM across all GQA heads and both CFG branches,
  cutting 28-layer backbone decode attention from 2.37 ms to 0.29 ms on M4 Pro.
- **Per-voice immutable KV prefix cache:** Encodes `(ref_text, ref_audio)` once per voice with Mimi + T5Gemma2 +
  backbone prefill and reuses the immutable prefix KV across both CFG branches and subsequent lines (bounded LRU).
- **Streaming Metal audio codec (`src/breeze_codec.mm`, `src/kernels_breeze_codec.metal`):** Runs
  `Qwen3TTSTokenizerV2` incrementally in one command buffer per chunk with FP16 convolution/linear weights (FP32
  accumulation), pipelined `simdgroup_matrix` convolutions, fused `SnakeBeta` activations, causal conv ring buffers,
  ConvTranspose overlap-add tails, and an 8-layer sliding-72 transformer. Default streaming emits the first chunk
  after 1 frame (80 ms) and steady chunks every 4 frames (320 ms).
- **Mimi reference encoder:** Runs on Metal in FP32 (clamping fast-math GELU `tanh` inputs to `[-6.5, 6.5]` to
  prevent `INF/INF` NaNs in fast math), matching `mlx-audio` bit-for-bit on all 16 codebooks.

## Usage

### Streaming speech server

`eryth server` detects `model_type: "breeze_tts"` automatically (`server-rs/src/speech.rs`,
`server-rs/src/voices.rs`, `server-rs/src/loudness.rs`):

```sh
./build.sh
build/eryth server \
  --model <breeze-tts-2-mlx-8bit-dir> \
  --host 127.0.0.1 --port 8771 \
  --voices-dir <voices-dir> \
  --gains <voices-dir>/gains.json
```

Options: `--voices-dir DIR` (repeatable, loads `voices.json`), `--gains FILE`, `--first-chunk N` (1-8, default `1`),
`--stream-chunk N` (1-8, default `4`).

Endpoints:

- `GET /health`: HTTP 503 until loaded, then `{"ok": true, "machine": ..., "busy": ..., "loaded": ["breeze"]}`.
- `GET /v1/models`: lists `breeze` (`kind: "tts"`, `backend: "eryth"`).
- `GET /v1/voices?model=`: lists registered voices and metadata (`name`, `gender`, `language`, `description`).
- `GET /v1/voices/loudness`: per-voice gain table (ITU-R BS.1770-4 K-weighted LUFS, `-20 LUFS` target, `+-12 dB`
  clamp).
- `POST /v1/audio/speech`: accepts `{input, model, voice, instruct, ref_audio, ref_text, cfg_scale, temperature,
  top_p, top_k, repetition_penalty, seed, stream, normalize}`.
  - `stream: true` returns `audio/wav` (`X-Stream: 1`, `X-Sample-Rate: 24000`, `Cache-Control: no-store`) with an
    open-length (`0xFFFFFFFF`) 16-bit mono 24 kHz WAV header followed by streaming PCM16 chunks leveled by
    `StreamLevel` (6 dB/s ramp, smooth `tanh` limiter above `-1 dBFS`). When the client disconnects, the server
    cancels generation and reads the rest of that reply out of the engine before the next request starts.
  - Refused with HTTP 400 and the reason in `detail`, before any audio: a `temperature`, `top_p`, `top_k` or
    `repetition_penalty` out of range, a reference clip that is not a WAV file the engine reads, a segment of the
    text (at most 600 characters, with `instruct`) or a `ref_text` over 512 tokens, or a reference voice, text and
    `max_tokens` (750) that together do not fit `--ctx` (1536). The server asks the engine with its `check` command,
    a `synthesize` request that is validated and not run.
  - A body over 4 MB gets 413. One that stops arriving for `--http-timeout` seconds, or takes ten times as long in
    all, gets 408. Bodies being read or prepared take at most 64 MB together; beyond that, 503.
  - `stream: false` returns a bounded 16-bit mono 24 kHz WAV with `whole_line` loudness leveling.
  - Stalled lines: a sampled line sometimes stops mid-sentence, then murmurs quietly and emits zeros until
    `max_tokens`. The engine's speech gate (`src/breeze_gate.h`) treats a 40 ms window more than 22 dB under the
    loudest window so far as silence, keeps at most 0.6 s of any pause, and ends the line after 4 s of silence.
    The server also ends each line at 2.5 times its estimated spoken length (`max_audio_s` in
    `server-rs/src/voices.rs`, at least 5 s). The engine's reply names why the line ended (`stop`: `eos`,
    `max_tokens`, `length`, `silence` or `cancelled`) and how many samples the gate dropped (`trimmed_samples`);
    the request fields `max_audio_s`, `max_pause_s` (-1 keeps every pause) and `stop_silence_s` (0: never) change
    the limits, as do the CLI's `--max-audio-s`, `--max-pause-s` and `--stop-silence-s`.

### CLI and verification

```sh
# CPU self-tests (no GPU)
build/eryth selftest-breeze

# Component exactness, prefix cache, determinism, and MTL_SHADER_VALIDATION=1
python3 tools/breeze_check.py exact --model <dir> --eryth build/eryth \
  --ref-audio <ref.wav> --ref-text "<transcript>"

# End-to-end HTTP server check
python3 tools/breeze_check.py server --model <dir> --eryth build/eryth \
  --voices-dir <voices-dir> --voice <name>

# Clients that leave mid-stream or ask for too much: the next one gets its own audio, from the same engine
python3 tools/breeze_check.py clients --model <dir> --eryth build/eryth \
  --voices-dir <voices-dir> --voice <name>

# N=3 rotated interleaved benchmark vs mlx-audio
python3 tools/breeze_check.py bench --model <dir> --eryth build/eryth \
  --ref-audio <ref.wav> --ref-text "<transcript>" --repeats 3
```
