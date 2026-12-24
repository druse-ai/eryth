// Breeze TTS 2 (model_type breeze_tts): bidirectional T5Gemma2 text encoder, Qwen3-1.7B backbone, 12-layer
// Llama-style depth decoder (16 codebooks, 12.5 Hz), Mimi reference encoder, and Qwen3-TTS streaming codec decoder
// (24 kHz). MXFP8 weights (group_size 32, E4M3FN + E8M0), batched CFG (batch=2), fused depth step 0+1, per-voice
// immutable backbone KV prefix cache, one Metal command buffer per frame with on-GPU deterministic sampling.
#pragma once
#include "common.h"
#include "json.h"
#include "store.h"
#include "breeze_gate.h"
#include <array>
#include <list>
#include <memory>

// All architecture shapes read from config.json and audio_tokenizer/config.json at load (AGENTS.md).
struct BShape {
  // Wrapper & quantization
  int num_codebooks = 0;       // 16
  int vocab_size = 0;          // 2051 (codec entries + reserved pad/control; backbone EOS is vocab_size)
  int codec_vocab_size = 0;    // 2048
  int audio_embed_size = 0;    // 2048
  int codebook_eos_id = 0;     // 0
  int codebook_pad_id = 2050;
  int sample_rate = 24000;
  int upsample_rate = 1920;    // 24000 / 12.5
  int quant_bits = 8;
  int quant_group = 32;
  std::string quant_mode;      // "mxfp8"

  // Backbone (Qwen3)
  int bb_nl = 0, bb_h = 0, bb_ff = 0, bb_nqh = 0, bb_nkv = 0, bb_hd = 0, bb_maxpos = 0;
  double bb_eps = 1e-6, bb_theta = 1e6;

  // Depth decoder (Llama3-RoPE)
  int dd_nl = 0, dd_h = 0, dd_ff = 0, dd_nqh = 0, dd_nkv = 0, dd_hd = 0, dd_maxpos = 0;
  int dd_vocab = 0, dd_ncb = 0, dd_aemb = 0, dd_bbh = 0;
  double dd_eps = 1e-5, dd_theta = 5e5;
  bool dd_has_rope_scaling = false;
  double dd_rope_factor = 32.0, dd_rope_high = 0.0078125, dd_rope_low = 0.001953125;
  int dd_rope_orig = 16;

  // Text encoder (bidirectional T5Gemma2)
  int te_nl = 0, te_h = 0, te_ff = 0, te_nqh = 0, te_nkv = 0, te_hd = 0, te_vocab = 0;
  int te_win = 512, te_eoi = 256000;
  double te_eps = 1e-6, te_qscalar = 256.0;
  double te_slide_theta = 10000.0, te_full_theta = 1e6, te_full_factor = 8.0;
  std::vector<bool> te_full;   // true = full_attention, false = sliding_attention

  // Codec decoder (Qwen3TTSTokenizerV2)
  int cd_latent = 0, cd_cbdim = 0, cd_vqdim = 0, cd_cbsize = 0, cd_dim = 0;
  int cd_tf_nl = 0, cd_tf_h = 0, cd_tf_ff = 0, cd_tf_nqh = 0, cd_tf_nkv = 0, cd_tf_hd = 0, cd_tf_win = 72;
  double cd_tf_eps = 1e-5, cd_tf_theta = 10000.0;
  int cd_nq = 16, cd_nsem = 1;
  std::vector<int> cd_up_ratios;  // [2, 2]
  std::vector<int> cd_up_rates;   // [8, 5, 4, 3]

  // Codec encoder (Mimi)
  int ce_h = 0, ce_ff = 0, ce_nl = 0, ce_nh = 0, ce_hd = 0, ce_win = 250;
  double ce_eps = 1e-5, ce_theta = 10000.0;
  int ce_nfilters = 64, ce_compress = 2, ce_ksize = 7, ce_res_ksize = 3, ce_last_ksize = 3;
  int ce_cbdim = 256, ce_cbsize = 2048, ce_nq = 16, ce_nsem = 1;
  std::vector<int> ce_ratios;     // [8, 6, 5, 4] (encoder iterates reversed: 4, 5, 6, 8)
  int ce_downsample_stride = 2;
};

std::string breeze_shape(const std::string& dir, BShape& s);  // "" or error reason
bool is_breeze(const std::string& dir);                       // config.json model_type == "breeze_tts"
int breeze_main(int argc, char** argv);
int selftest_breeze();
// "" or why a segment does not fit: the text encoder takes max_te tokens per text; the voice prefix, the longer of
// the two prompts and max_tokens share max_ctx positions
std::string breeze_fit(int cond, int uncond, int ref_text, int prefix, int max_tokens, int max_te, int max_ctx);

// MXFP8 weight matrix: packed E4M3FN bytes [rows, K/4] uint32 + E8M0 scales [rows, K/32] uint8
struct BMat {
  id<MTLBuffer> wb = nil, sb = nil;
  size_t w = 0, s = 0;
  int rows = 0, K = 0;
};

// Contiguous typed GPU buffer slice (FP16, BF16, or FP32)
struct BBuf {
  id<MTLBuffer> b = nil;
  size_t off = 0;
  int rows = 0, cols = 0;
};

// Cached immutable voice prefix KV state (ref_text + ref_audio + audio_eos) for backbone
struct VoicePrefix {
  std::string key;
  int prefix_len = 0;
  size_t bytes = 0;
  std::vector<id<MTLBuffer>> K, V;   // [bb_nl], each [bb_nkv][prefix_len][bb_hd] bf16
  std::vector<int32_t> ref_codes;    // [ref_frames * num_codebooks]
};

// Streaming state for Qwen3TTSTokenizerV2 decoder
struct CodecState {
  int tf_pos = 0;
  std::vector<id<MTLBuffer>> tf_K, tf_V;  // [cd_tf_nl], ring [cd_tf_nkv][cd_tf_win][cd_tf_hd] f32
  id<MTLBuffer> pre_conv_hist = nil;      // [2, cd_cbdim] f32
  std::vector<id<MTLBuffer>> up_dw_hist;  // [2], each [6, cd_latent] f32
  id<MTLBuffer> init_conv_hist = nil;     // [6, cd_latent] f32
  std::vector<id<MTLBuffer>> dec_up_prev; // [4], each [1, in_dim] f32 (previous input vector for k=2*r ConvTranspose1d!)
  // [4 blocks][3 res units], conv1 dilation 1,3,9 -> hist len 6*d
  std::vector<std::array<id<MTLBuffer>, 3>> res_hist;
  id<MTLBuffer> out_conv_hist = nil;      // [6, out_dim] f32
};

// Generation parameters for one segment
struct BreezeReq {
  std::vector<int> cond_ids;        // tokenized "[S0]<ins_bos>instruct<ins_eos>text" (or "[S0]text")
  std::vector<int> uncond_ids;      // tokenized "[S0]text" (non-empty iff use_cfg)
  std::vector<int> ref_text_ids;    // tokenized "[S0]ref_text" (optional)
  std::string ref_audio_path;       // WAV path (optional)
  std::vector<float> ref_pcm;       // 24 kHz mono float32 (alternative to path)
  std::string voice_key;            // cache key for immutable VoicePrefix
  float cfg_scale = 1.0f;
  float temperature = 0.9f;
  float top_p = 1.0f;
  int top_k = 50;
  float repetition_penalty = 1.0f;
  uint64_t seed = 42;
  int max_tokens = 750;
  bool stream = false;
  int first_chunk_frames = 1;       // emit first audio chunk after 1 frame (80 ms) for low TTFA
  int chunk_frames = 4;             // steady streaming chunk (320 ms)
  float max_audio_s = 0.0f;         // end the line past this much generated audio (0: max_tokens only)
  float max_pause_s = 0.6f;         // silence kept per pause; longer pauses are cut (< 0: keep all)
  float stop_silence_s = 4.0f;      // silence that ends the line (0: never); see breeze_gate.h
};

struct BreezeStats {
  int frames = 0;
  int samples = 0;
  double prompt_ms = 0;
  double decode_ms = 0;
  double codec_ms = 0;
  double ttfa_ms = 0;
  double total_ms = 0;
  double rtf = 0;
  bool cache_hit = false;
  bool cancelled = false;
  int trimmed_samples = 0;          // silence dropped by the gate
  const char* stop = "eos";         // eos, max_tokens, length (max_audio_s), silence, cancelled
};

struct Breeze {
  std::string model_dir;
  BShape S;
  id<MTLDevice> dev = nil;
  id<MTLCommandQueue> queue = nil;
  id<MTLLibrary> lib = nil;
  id<MTLLibrary> codec_lib = nil;
  Store st;        // model.safetensors
  Store codec_st;  // audio_tokenizer/model.safetensors
  std::map<std::string, id<MTLComputePipelineState>> P;
  // Direct cached PSO handles for zero-overhead encoding in the hot frame loop
  struct BPso {
    id<MTLComputePipelineState> mv[3] = {};
    id<MTLComputePipelineState> mv_gu[3] = {};
    id<MTLComputePipelineState> mv_qkv[3] = {};
    id<MTLComputePipelineState> qmm = nil, qmm64 = nil, act_mul = nil, head = nil, norm = nil;
    id<MTLComputePipelineState> text_emb = nil, aud_emb = nil, dd_emb = nil;
    id<MTLComputePipelineState> rope_kv = nil, dd_attn = nil, te_attn = nil, causal_attn = nil;
    id<MTLComputePipelineState> causal_split = nil, causal_combine = nil;
    id<MTLComputePipelineState> copy_row = nil, sample = nil;
  } K;

  // --- Text encoder (T5Gemma2) ---
  BBuf te_embed;       // [te_vocab, te_h] bf16
  BBuf te_eoi;         // [te_h] bf16
  struct TeLay {
    BMat q, k, v, o, gate, up, down;
    BBuf q_norm, k_norm, pre_attn, post_attn, pre_ff, post_ff; // bf16
    bool full = false;
  };
  std::vector<TeLay> te_L;
  BBuf te_norm;
  BMat te_proj;        // [bb_h, te_h] MXFP8

  // --- Backbone (Qwen3) ---
  BMat audio_embed;    // [num_codebooks * vocab_size, audio_embed_size] MXFP8 (tied with depth_decoder)
  BMat audio_emb_proj; // optional if audio_embed_size != bb_h
  struct BbLay {
    BMat q, k, v, o, gate, up, down;
    BBuf q_norm, k_norm, in_norm, post_norm; // bf16
  };
  std::vector<BbLay> bb_L;
  BBuf bb_norm;
  BMat lm_head;        // [vocab_size + 1, bb_h] MXFP8

  // --- Depth decoder (Llama) ---
  BMat dd_bb_proj;     // optional if dd_bbh != dd_aemb
  BMat dd_in_proj;     // [dd_h, dd_aemb] MXFP8
  struct DdLay {
    BMat q, k, v, o, gate, up, down;
    BBuf in_norm, post_norm; // bf16
  };
  std::vector<DdLay> dd_L;
  BBuf dd_norm;
  id<MTLBuffer> dd_heads_f16 = nil; // [15, dd_vocab, dd_h] fp16 transposed at load!

  // --- Precomputed RoPE inv_freq tables (fp32) ---
  id<MTLBuffer> rope_bb = nil;
  id<MTLBuffer> rope_dd = nil;
  id<MTLBuffer> rope_te_slide = nil;
  id<MTLBuffer> rope_te_full = nil;
  id<MTLBuffer> rope_cd = nil;
  id<MTLBuffer> rope_ce = nil;

  // --- Codec decoder weights (preconverted FP16 matrices + FP32 biases/norms/snake) ---
  struct CdRvq {
    id<MTLBuffer> emb_f32 = nil;   // [nq, cbsize, vqdim] f32
    id<MTLBuffer> proj_f16 = nil;  // [cbdim, vqdim] f16
    int nq = 0;
  };
  CdRvq cd_rvq_first, cd_rvq_rest;
  struct CdConv {
    id<MTLBuffer> w_f16 = nil;     // [out_c, k * in_c] f16 (or dwconv [c, k] f32)
    id<MTLBuffer> b_f32 = nil;     // [out_c] f32
    int in_c = 0, out_c = 0, k = 0, dilation = 1, stride = 1, groups = 1;
  };
  struct CdConvT {
    // Phase-decomposed for k=stride (1 tap) or k=2*stride (2 taps):
    // [stride, out_c, taps * in_c] f16!
    id<MTLBuffer> w_f16 = nil;
    id<MTLBuffer> b_f32 = nil;
    int in_c = 0, out_c = 0, stride = 1, taps = 1;
  };
  struct CdSnake {
    id<MTLBuffer> alpha_f32 = nil;    // exp(alpha) [c]
    id<MTLBuffer> inv_beta_f32 = nil; // 1 / (exp(beta) + 1e-9) [c]
    int c = 0;
  };
  struct CdTfLay {
    id<MTLBuffer> q_f16 = nil, k_f16 = nil, v_f16 = nil, o_f16 = nil;
    id<MTLBuffer> gate_f16 = nil, up_f16 = nil, down_f16 = nil;
    id<MTLBuffer> in_norm = nil, post_norm = nil, ls_attn = nil, ls_mlp = nil; // f32
  };
  struct CdConvNeXt {
    CdConv dw; // groups = dim, k = 7
    id<MTLBuffer> ln_w = nil, ln_b = nil, gamma = nil; // f32
    id<MTLBuffer> pw1_w = nil, pw1_b = nil, pw2_w = nil, pw2_b = nil; // w f16, b f32
    int dim = 0;
  };
  struct CdResUnit {
    CdSnake act1, act2;
    CdConv conv1; // k=7, dilation=1,3,9
    CdConv conv2; // k=1
  };
  struct CdBlock {
    CdSnake act;
    CdConvT up;
    std::array<CdResUnit, 3> res;
  };
  CdConv cd_pre_conv;
  id<MTLBuffer> cd_tf_in_w = nil, cd_tf_in_b = nil;   // [tf_h, latent] f16, [tf_h] f32
  id<MTLBuffer> cd_tf_out_w = nil, cd_tf_out_b = nil; // [latent, tf_h] f16, [latent] f32
  id<MTLBuffer> cd_tf_norm = nil;                     // [tf_h] f32
  std::vector<CdTfLay> cd_tf_L;
  std::vector<CdConvT> cd_up_convt;
  std::vector<CdConvNeXt> cd_up_cnext;
  CdConv cd_init_conv;
  std::vector<CdBlock> cd_blocks;
  CdSnake cd_out_snake;
  CdConv cd_out_conv;

  // --- Mimi encoder weights (for reference audio cloning) ---
  struct CeResBlock {
    CdConv c1, c2; // k=3, k=1 (stored f32/f16)
  };
  struct CeStage {
    CeResBlock res;
    CdConv down; // k=2*r, stride=r
  };
  struct CeTfLay {
    id<MTLBuffer> ln1_w = nil, ln1_b = nil, ln2_w = nil, ln2_b = nil;
    id<MTLBuffer> qkv_w = nil, o_w = nil, fc1_w = nil, fc2_w = nil; // f16
    id<MTLBuffer> ls1 = nil, ls2 = nil; // f32
  };
  CdConv ce_init_conv, ce_final_conv, ce_downsample;
  std::vector<CeStage> ce_stages;
  std::vector<CeTfLay> ce_tf_L;
  id<MTLBuffer> ce_rvq_first_in = nil;  // [256, 512] f32
  id<MTLBuffer> ce_rvq_rest_in = nil;   // [256, 512] f32
  id<MTLBuffer> ce_rvq_emb = nil;       // [16, 2048, 256] f32
  id<MTLBuffer> ce_rvq_c2 = nil;        // [16, 2048] f32

  // --- Working GPU buffers ---
  int max_ctx = 1536;    // max prompt + generated tokens in backbone suffix/prefix
  int max_te_len = 512;  // max text encoder tokens in one segment
  int max_chunk = 8;     // max frames per streaming codec step
  // Backbone branch KV caches: [2][bb_nl], each [bb_nkv][max_ctx][bb_hd] bf16
  std::vector<id<MTLBuffer>> bb_K[2], bb_V[2];
  // Depth decoder KV cache: [dd_nl], each [2][dd_nkv][20][dd_hd] bf16
  std::vector<id<MTLBuffer>> dd_K, dd_V;
  // Shared scratch activations (backbone + depth + text encoder)
  id<MTLBuffer> buf_H = nil, buf_X = nil, buf_Q = nil, buf_K = nil, buf_V = nil;
  id<MTLBuffer> buf_O = nil, buf_MLP = nil, buf_logits = nil, buf_attn_part = nil;
  id<MTLBuffer> buf_dd_H = nil, buf_dd_X = nil, buf_dd_Q = nil, buf_dd_K = nil, buf_dd_V = nil;
  id<MTLBuffer> buf_dd_O = nil, buf_dd_MLP = nil, buf_dd_logits = nil;
  id<MTLBuffer> buf_te_H = nil, buf_te_X = nil, buf_te_Q = nil, buf_te_K = nil, buf_te_V = nil;
  id<MTLBuffer> buf_te_O = nil, buf_te_MLP = nil, buf_te_ids = nil, buf_te_out = nil;
  id<MTLBuffer> buf_frame = nil;      // [16] int32 (shared, GPU writes cb0..cb15 in one CB!)
  id<MTLBuffer> buf_prior_cb0 = nil;  // [max_ctx] int32 (for repetition penalty)
  id<MTLBuffer> buf_bb_hidden = nil;  // [2, bb_h] bf16 (cond/uncond hidden fed into depth & lm_head)
  id<MTLBuffer> buf_ref_codes = nil;  // [max_ctx * 16] int32

  // Codec decoder scratch buffers (double-buffered ping-pong f32)
  id<MTLBuffer> cd_a = nil, cd_b = nil, cd_c = nil, cd_d = nil;
  id<MTLBuffer> cd_codes = nil;       // [max_chunk * 16] int32 (shared)
  id<MTLBuffer> cd_wav = nil;         // [max_chunk * 1920] f32 (shared)
  CodecState cstate;

  // Voice prefix LRU cache (bounded by max_prefix_bytes)
  size_t max_prefix_bytes = 512ull << 20;
  size_t prefix_bytes = 0;
  std::list<std::unique_ptr<VoicePrefix>> prefix_lru;
  std::unordered_map<std::string, std::list<std::unique_ptr<VoicePrefix>>::iterator> prefix_map;

  // Lifecycle & helpers
  void init(const std::string& dir, int max_ctx_in = 1536);
  void compile();
  void load_weights();
  void load_codec_weights();
  void alloc_buffers();
  void alloc_codec_state();
  void reset_codec_state();
  BMat bmat(const std::string& prefix, int rows, int K);
  BBuf bbuf(const std::string& name, int rows, int cols, const char* expect_dtype);
  id<MTLBuffer> mk(size_t bytes, bool shared = false);
  id<MTLComputePipelineState> pso(const char* name, bool codec = false);
  static void wait_ok(id<MTLCommandBuffer> cb, const char* what);

  // Subsystems (breeze_run.mm & breeze_codec.mm)
  std::vector<float> run_text_encoder_f32(const std::vector<int>& ids);
  void encode_text_to_buf(id<MTLComputeCommandEncoder> en, const std::vector<int>& ids,
                          id<MTLBuffer> out_bf16, size_t out_off_rows, int split_idx = 0);
  std::vector<int32_t> encode_mimi_ref(const std::vector<float>& pcm_24k);
  const VoicePrefix* get_or_build_prefix(const std::string& key, const std::vector<int>& ref_text_ids,
                                         const std::vector<float>& ref_pcm, bool* cache_hit);
  long long ref_frames(size_t n_samples) const;      // of a reference clip, without encoding it
  std::string prefix_key(const BreezeReq& r) const;  // the voice cache's key for this request
  // "" or why the engine cannot run r with a reference clip of that many samples (breeze_fit on its lengths)
  std::string too_long(const BreezeReq& r, size_t ref_samples) const;
  void codec_streaming_step(const int32_t* codes_t16, int n_frames, std::vector<float>& out_pcm);
  BreezeStats generate(const BreezeReq& req,
                       const std::function<bool(const float*, int, int)>& on_chunk,
                       const std::function<bool()>& is_cancelled);

  // Teacher-forced diagnostic helpers (exactness verification)
  void dump_teacher_forced(const BreezeReq& req, const std::vector<int32_t>& codes_t16, int n_frames,
                           const std::string& bb_out_path, const std::string& dd_out_path);
};

// WAV file I/O (24 kHz mono float32 <-> PCM16 WAV)
bool read_wav_mono_24k(const std::string& path, std::vector<float>& out, std::string& err);
bool write_wav_pcm16(const std::string& path, const float* pcm, size_t n, int rate, std::string& err);

// Embedded Metal kernel sources (generated by build.sh)
extern unsigned char kernels_breeze_metal[];
extern unsigned int kernels_breeze_metal_len;
extern unsigned char kernels_breeze_codec_metal[];
extern unsigned int kernels_breeze_codec_metal_len;
