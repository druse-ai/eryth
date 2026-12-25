// Breeze TTS 2 config validation, MXFP8/codec weight loading, RoPE tables, WAV I/O, and buffer allocation.
#include "breeze.h"
#include "kernels_breeze_src.h"
#include "kernels_breeze_codec_src.h"

namespace {

std::string slurp_file(const std::string& path) {
  FILE* f = fopen(path.c_str(), "rb");
  if (!f) return "";
  std::string out;
  char buf[16384];
  while (size_t n = fread(buf, 1, sizeof(buf), f)) out.append(buf, n);
  fclose(f);
  return out;
}

bool read_json_file(const std::string& path, JV& out, std::string& err) {
  std::string s = slurp_file(path);
  if (s.empty()) { err = "cannot read " + path; return false; }
  JP jp{s.data(), s.data() + s.size()};
  out = jp.doc();
  if (jp.bad || out.t != JV::OBJ) { err = "malformed JSON in " + path; return false; }
  return true;
}

bool get_int(const JV& o, const char* k, int& dst, int lo, int hi, std::string& err, const char* ctx) {
  const JV* v = o.get(k);
  long long x = 0;
  if (!v || !v->is_int(lo, hi, &x)) {
    err = std::string(ctx) + ": missing or invalid int " + k;
    return false;
  }
  dst = (int)x;
  return true;
}

bool get_num(const JV& o, const char* k, double& dst, std::string& err, const char* ctx) {
  const JV* v = o.get(k);
  if (!v || v->t != JV::NUM) {
    err = std::string(ctx) + ": missing or invalid number " + k;
    return false;
  }
  dst = v->n;
  return true;
}

bool get_int_vec(const JV& o, const char* k, std::vector<int>& dst, int lo, int hi, std::string& err, const char* ctx) {
  const JV* v = o.get(k);
  if (!v || v->t != JV::ARR || v->a.empty()) {
    err = std::string(ctx) + ": missing or invalid array " + k;
    return false;
  }
  dst.clear();
  for (const JV& e : v->a) {
    long long x = 0;
    if (!e.is_int(lo, hi, &x)) { err = std::string(ctx) + ": bad element in " + k; return false; }
    dst.push_back((int)x);
  }
  return true;
}

// IEEE-754 float32 -> float16 (round to nearest even), pure C++ (no FP16 hardware assumption).
uint16_t f32_to_f16(float f) {
  uint32_t x;
  memcpy(&x, &f, 4);
  uint32_t sign = (x >> 16) & 0x8000u;
  uint32_t exp = (x >> 23) & 0xFFu;
  uint32_t mant = x & 0x7FFFFFu;
  if (exp == 0xFFu) {
    return (uint16_t)(sign | 0x7C00u | (mant ? 0x0200u : 0u));
  }
  int e = (int)exp - 127 + 15;
  if (e >= 31) return (uint16_t)(sign | 0x7BFFu); // clamp finite overflow to max half
  if (e <= 0) {
    if (e < -10) return (uint16_t)sign;
    mant |= 0x800000u;
    int shift = 14 - e;
    uint32_t half_m = mant >> shift;
    uint32_t rem = mant & ((1u << shift) - 1u);
    uint32_t mid = 1u << (shift - 1);
    if (rem > mid || (rem == mid && (half_m & 1u))) ++half_m;
    return (uint16_t)(sign | half_m);
  }
  uint32_t half_m = mant >> 13;
  uint32_t rem = mant & 0x1FFFu;
  if (rem > 0x1000u || (rem == 0x1000u && (half_m & 1u))) {
    ++half_m;
    if (half_m == 0x400u) { half_m = 0; ++e; if (e >= 31) return (uint16_t)(sign | 0x7BFFu); }
  }
  return (uint16_t)(sign | ((uint32_t)e << 10) | half_m);
}

id<MTLBuffer> make_f32_buf(id<MTLDevice> dev, const std::vector<float>& v) {
  id<MTLBuffer> b = [dev newBufferWithLength:std::max<size_t>(v.size() * 4, 16) options:MTLResourceStorageModeShared];
  if (!b) die("breeze: failed to alloc %zu bytes", v.size() * 4);
  if (!v.empty()) memcpy(b.contents, v.data(), v.size() * 4);
  return b;
}

id<MTLBuffer> make_f16_buf(id<MTLDevice> dev, const std::vector<float>& v) {
  std::vector<uint16_t> h(v.size());
  for (size_t i = 0; i < v.size(); ++i) h[i] = f32_to_f16(v[i]);
  id<MTLBuffer> b = [dev newBufferWithLength:std::max<size_t>(h.size() * 2, 16) options:MTLResourceStorageModeShared];
  if (!b) die("breeze: failed to alloc %zu bytes", h.size() * 2);
  if (!h.empty()) memcpy(b.contents, h.data(), h.size() * 2);
  return b;
}

// Convert PyTorch Conv1d weight [out_c, in_c, k] F32 -> [out_c, k * in_c] FP16 (tap 0 = oldest).
Breeze::CdConv load_conv1d(id<MTLDevice> dev, const Store& st, const std::string& base,
                           int in_c, int out_c, int k, int dilation = 1, int stride = 1,
                           int groups = 1, bool has_bias = true, bool keep_f32 = false) {
  Breeze::CdConv c;
  c.in_c = in_c; c.out_c = out_c; c.k = k; c.dilation = dilation; c.stride = stride; c.groups = groups;
  const int cin_g = in_c / groups;
  const std::vector<float> w = st.f32(base + ".weight", (size_t)out_c * cin_g * k);
  std::vector<float> packed((size_t)out_c * k * cin_g);
  for (int o = 0; o < out_c; ++o) {
    for (int tap = 0; tap < k; ++tap) {
      for (int ic = 0; ic < cin_g; ++ic) {
        packed[((size_t)o * k + tap) * cin_g + ic] = w[((size_t)o * cin_g + ic) * k + tap];
      }
    }
  }
  c.w_f16 = keep_f32 ? make_f32_buf(dev, packed) : make_f16_buf(dev, packed);
  if (has_bias) {
    c.b_f32 = make_f32_buf(dev, st.f32(base + ".bias", (size_t)out_c));
  } else {
    std::vector<float> z(out_c, 0.0f);
    c.b_f32 = make_f32_buf(dev, z);
  }
  return c;
}

// Convert PyTorch ConvTranspose1d weight [in_c, out_c, k] F32 -> [stride, out_c, taps * in_c] FP16.
// For k == stride (taps=1): tap 0 uses kw = p (x[t]).
// For k == 2*stride (taps=2): tap 0 uses kw = stride + p (x[t-1]), tap 1 uses kw = p (x[t]).
Breeze::CdConvT load_convt1d(id<MTLDevice> dev, const Store& st, const std::string& base,
                             int in_c, int out_c, int k, int stride) {
  if (k != stride && k != 2 * stride) die("breeze: unsupported ConvTranspose1d k=%d stride=%d", k, stride);
  Breeze::CdConvT c;
  c.in_c = in_c; c.out_c = out_c; c.stride = stride; c.taps = k / stride;
  const std::vector<float> w = st.f32(base + ".weight", (size_t)in_c * out_c * k);
  std::vector<float> packed((size_t)stride * out_c * c.taps * in_c);
  for (int p = 0; p < stride; ++p) {
    for (int o = 0; o < out_c; ++o) {
      for (int tap = 0; tap < c.taps; ++tap) {
        int kw = (c.taps == 1) ? p : ((tap == 0) ? (stride + p) : p);
        size_t dst_row = (((size_t)p * out_c + o) * c.taps + tap) * in_c;
        for (int ic = 0; ic < in_c; ++ic) {
          packed[dst_row + ic] = w[((size_t)ic * out_c + o) * k + kw];
        }
      }
    }
  }
  c.w_f16 = make_f16_buf(dev, packed);
  c.b_f32 = make_f32_buf(dev, st.f32(base + ".bias", (size_t)out_c));
  return c;
}

Breeze::CdSnake load_snake(id<MTLDevice> dev, const Store& st, const std::string& base, int c) {
  Breeze::CdSnake s;
  s.c = c;
  std::vector<float> a = st.f32(base + ".alpha", (size_t)c);
  std::vector<float> b = st.f32(base + ".beta", (size_t)c);
  for (int i = 0; i < c; ++i) {
    a[i] = expf(a[i]);
    b[i] = 1.0f / (expf(b[i]) + 1e-9f);
  }
  s.alpha_f32 = make_f32_buf(dev, a);
  s.inv_beta_f32 = make_f32_buf(dev, b);
  return s;
}

} // namespace

// ------------------------------------------------------------------ config validation
std::string breeze_shape(const std::string& dir, BShape& s) {
  JV cfg;
  std::string err;
  if (!read_json_file(dir + "/config.json", cfg, err)) return err;
  const JV* mt = cfg.get("model_type");
  if (!mt || mt->t != JV::STR || mt->s != "breeze_tts") return "config.json model_type is not breeze_tts";

  // Quantization config
  const JV* qc = cfg.get("quantization");
  if (!qc) qc = cfg.get("quantization_config");
  if (!qc || qc->t != JV::OBJ) return "breeze: missing quantization config";
  const JV* qm = qc->get("mode");
  if (!qm || qm->t != JV::STR || qm->s != "mxfp8") return "breeze: only quantization.mode == mxfp8 is supported";
  s.quant_mode = qm->s;
  if (!get_int(*qc, "bits", s.quant_bits, 8, 8, err, "quantization")) return err;
  if (!get_int(*qc, "group_size", s.quant_group, 32, 32, err, "quantization")) return err;

  // Wrapper fields (prefer audio_* aliases when present, matching Breeze ModelConfig)
  const char* ncb_k = cfg.get("audio_num_codebooks") ? "audio_num_codebooks" : "num_codebooks";
  const char* voc_k = cfg.get("audio_vocab_size") ? "audio_vocab_size" : "vocab_size";
  if (!get_int(cfg, ncb_k, s.num_codebooks, 1, 64, err, "wrapper")) return err;
  if (!get_int(cfg, voc_k, s.vocab_size, 16, 65536, err, "wrapper")) return err;
  if (cfg.get("audio_embed_size")) {
    if (!get_int(cfg, "audio_embed_size", s.audio_embed_size, 64, 16384, err, "wrapper")) return err;
  }
  if (cfg.get("codebook_eos_token_id")) {
    if (!get_int(cfg, "codebook_eos_token_id", s.codebook_eos_id, 0, s.vocab_size, err, "wrapper")) return err;
  }
  if (cfg.get("codebook_pad_token_id")) {
    if (!get_int(cfg, "codebook_pad_token_id", s.codebook_pad_id, 0, s.vocab_size, err, "wrapper")) return err;
  }
  s.codec_vocab_size = s.vocab_size - 3;
  if (const JV* cc = cfg.get("codec_config"); cc && cc->t == JV::OBJ) {
    if (cc->get("codebook_size") && !get_int(*cc, "codebook_size", s.codec_vocab_size, 1, s.vocab_size, err, "codec_config")) return err;
    if (cc->get("sampling_rate") && !get_int(*cc, "sampling_rate", s.sample_rate, 8000, 96000, err, "codec_config")) return err;
  }

  // Backbone (Qwen3)
  const JV* bb = cfg.get("backbone_config");
  if (!bb || bb->t != JV::OBJ) return "breeze: missing backbone_config";
  if (!get_int(*bb, "num_hidden_layers", s.bb_nl, 1, 128, err, "backbone")) return err;
  if (!get_int(*bb, "hidden_size", s.bb_h, 64, 16384, err, "backbone")) return err;
  if (!get_int(*bb, "intermediate_size", s.bb_ff, 64, 65536, err, "backbone")) return err;
  if (!get_int(*bb, "num_attention_heads", s.bb_nqh, 1, 128, err, "backbone")) return err;
  if (!get_int(*bb, "num_key_value_heads", s.bb_nkv, 1, 128, err, "backbone")) return err;
  if (!get_int(*bb, "head_dim", s.bb_hd, 32, 512, err, "backbone")) return err;
  if (!get_int(*bb, "max_position_embeddings", s.bb_maxpos, 128, 1048576, err, "backbone")) return err;
  if (!get_num(*bb, "rms_norm_eps", s.bb_eps, err, "backbone")) return err;
  if (!get_num(*bb, "rope_theta", s.bb_theta, err, "backbone")) return err;
  if (s.audio_embed_size == 0) s.audio_embed_size = s.bb_h;
  if (s.bb_h % 32 || s.bb_ff % 32 || s.bb_nqh % s.bb_nkv || s.bb_hd != 128)
    return "breeze: unsupported backbone shape (requires hd=128, h/ff multiple of 32)";

  // Depth decoder (Llama)
  const JV* dd = cfg.get("depth_decoder_config");
  if (!dd || dd->t != JV::OBJ) return "breeze: missing depth_decoder_config";
  if (!get_int(*dd, "num_hidden_layers", s.dd_nl, 1, 64, err, "depth_decoder")) return err;
  if (!get_int(*dd, "hidden_size", s.dd_h, 64, 16384, err, "depth_decoder")) return err;
  if (!get_int(*dd, "intermediate_size", s.dd_ff, 64, 65536, err, "depth_decoder")) return err;
  if (!get_int(*dd, "num_attention_heads", s.dd_nqh, 1, 128, err, "depth_decoder")) return err;
  if (!get_int(*dd, "num_key_value_heads", s.dd_nkv, 1, 128, err, "depth_decoder")) return err;
  if (!get_int(*dd, "head_dim", s.dd_hd, 32, 512, err, "depth_decoder")) return err;
  if (!get_int(*dd, "max_position_embeddings", s.dd_maxpos, 16, 4096, err, "depth_decoder")) return err;
  if (!get_num(*dd, "rms_norm_eps", s.dd_eps, err, "depth_decoder")) return err;
  if (!get_num(*dd, "rope_theta", s.dd_theta, err, "depth_decoder")) return err;
  s.dd_vocab = s.vocab_size; s.dd_ncb = s.num_codebooks; s.dd_aemb = s.audio_embed_size; s.dd_bbh = s.bb_h;
  if (dd->get("vocab_size") && !get_int(*dd, "vocab_size", s.dd_vocab, 16, 65536, err, "depth_decoder")) return err;
  if (dd->get("num_codebooks") && !get_int(*dd, "num_codebooks", s.dd_ncb, 1, 64, err, "depth_decoder")) return err;
  if (dd->get("audio_embed_size") && !get_int(*dd, "audio_embed_size", s.dd_aemb, 64, 16384, err, "depth_decoder")) return err;
  if (dd->get("backbone_hidden_size") && !get_int(*dd, "backbone_hidden_size", s.dd_bbh, 64, 16384, err, "depth_decoder")) return err;
  if (const JV* rs = dd->get("rope_scaling"); rs && rs->t == JV::OBJ) {
    const JV* rt = rs->get("rope_type");
    if (rt && rt->t == JV::STR && rt->s == "llama3") {
      s.dd_has_rope_scaling = true;
      if (!get_num(*rs, "factor", s.dd_rope_factor, err, "depth_rope")) return err;
      if (!get_num(*rs, "high_freq_factor", s.dd_rope_high, err, "depth_rope")) return err;
      if (!get_num(*rs, "low_freq_factor", s.dd_rope_low, err, "depth_rope")) return err;
      if (!get_int(*rs, "original_max_position_embeddings", s.dd_rope_orig, 1, 65536, err, "depth_rope")) return err;
    }
  }
  if (s.dd_h % 32 || s.dd_ff % 32 || s.dd_nqh % s.dd_nkv || s.dd_hd != 128)
    return "breeze: unsupported depth_decoder shape (requires hd=128, h/ff multiple of 32)";

  // Text encoder (T5Gemma2)
  const JV* te = cfg.get("text_encoder_config");
  if (!te || te->t != JV::OBJ) return "breeze: missing text_encoder_config";
  if (!get_int(*te, "num_hidden_layers", s.te_nl, 1, 128, err, "text_encoder")) return err;
  if (!get_int(*te, "hidden_size", s.te_h, 64, 16384, err, "text_encoder")) return err;
  if (!get_int(*te, "intermediate_size", s.te_ff, 64, 65536, err, "text_encoder")) return err;
  if (!get_int(*te, "num_attention_heads", s.te_nqh, 1, 128, err, "text_encoder")) return err;
  if (!get_int(*te, "num_key_value_heads", s.te_nkv, 1, 128, err, "text_encoder")) return err;
  if (!get_int(*te, "head_dim", s.te_hd, 32, 512, err, "text_encoder")) return err;
  if (!get_int(*te, "vocab_size", s.te_vocab, 16, 1000000, err, "text_encoder")) return err;
  if (!get_num(*te, "rms_norm_eps", s.te_eps, err, "text_encoder")) return err;
  if (te->get("query_pre_attn_scalar") && !get_num(*te, "query_pre_attn_scalar", s.te_qscalar, err, "text_encoder")) return err;
  if (te->get("sliding_window") && !get_int(*te, "sliding_window", s.te_win, 1, 131072, err, "text_encoder")) return err;
  if (te->get("eoi_token_index") && !get_int(*te, "eoi_token_index", s.te_eoi, 0, s.te_vocab, err, "text_encoder")) return err;
  s.te_full.assign(s.te_nl, false);
  if (const JV* lt = te->get("layer_types"); lt && lt->t == JV::ARR) {
    if ((int)lt->a.size() != s.te_nl) return "text_encoder: layer_types length != num_hidden_layers";
    for (int i = 0; i < s.te_nl; ++i) {
      if (lt->a[i].t != JV::STR) return "text_encoder: bad layer_types entry";
      if (lt->a[i].s == "full_attention") s.te_full[i] = true;
      else if (lt->a[i].s != "sliding_attention") return "text_encoder: unknown layer_type " + lt->a[i].s;
    }
  }
  if (const JV* rp = te->get("rope_parameters"); rp && rp->t == JV::OBJ) {
    if (const JV* sl = rp->get("sliding_attention"); sl && sl->t == JV::OBJ) {
      if (sl->get("rope_theta") && !get_num(*sl, "rope_theta", s.te_slide_theta, err, "te_rope_slide")) return err;
    }
    if (const JV* fl = rp->get("full_attention"); fl && fl->t == JV::OBJ) {
      if (fl->get("rope_theta") && !get_num(*fl, "rope_theta", s.te_full_theta, err, "te_rope_full")) return err;
      if (fl->get("factor") && !get_num(*fl, "factor", s.te_full_factor, err, "te_rope_full")) return err;
    }
  }
  if (s.te_h % 32 || s.te_ff % 32 || s.te_nqh % s.te_nkv || s.te_hd % 32 || s.te_hd > 256)
    return "breeze: unsupported text_encoder shape";

  // Audio tokenizer config (Qwen3TTSTokenizerV2)
  JV acfg;
  if (!read_json_file(dir + "/audio_tokenizer/config.json", acfg, err)) return err;
  if (acfg.get("decode_upsample_rate") && !get_int(acfg, "decode_upsample_rate", s.upsample_rate, 16, 16384, err, "audio_tokenizer")) return err;
  if (acfg.get("output_sample_rate") && !get_int(acfg, "output_sample_rate", s.sample_rate, 8000, 96000, err, "audio_tokenizer")) return err;
  const JV* dc = acfg.get("decoder_config");
  if (!dc || dc->t != JV::OBJ) return "audio_tokenizer: missing decoder_config";
  if (!get_int(*dc, "latent_dim", s.cd_latent, 32, 8192, err, "codec_dec")) return err;
  if (!get_int(*dc, "codebook_dim", s.cd_cbdim, 32, 4096, err, "codec_dec")) return err;
  if (!get_int(*dc, "codebook_size", s.cd_cbsize, 16, 65536, err, "codec_dec")) return err;
  if (!get_int(*dc, "decoder_dim", s.cd_dim, 64, 8192, err, "codec_dec")) return err;
  if (!get_int(*dc, "hidden_size", s.cd_tf_h, 32, 4096, err, "codec_dec")) return err;
  if (!get_int(*dc, "intermediate_size", s.cd_tf_ff, 32, 16384, err, "codec_dec")) return err;
  if (!get_int(*dc, "num_hidden_layers", s.cd_tf_nl, 1, 64, err, "codec_dec")) return err;
  if (!get_int(*dc, "num_attention_heads", s.cd_tf_nqh, 1, 64, err, "codec_dec")) return err;
  if (!get_int(*dc, "num_key_value_heads", s.cd_tf_nkv, 1, 64, err, "codec_dec")) return err;
  if (!get_int(*dc, "head_dim", s.cd_tf_hd, 16, 256, err, "codec_dec")) return err;
  if (!get_int(*dc, "sliding_window", s.cd_tf_win, 1, 4096, err, "codec_dec")) return err;
  if (!get_num(*dc, "rms_norm_eps", s.cd_tf_eps, err, "codec_dec")) return err;
  if (!get_num(*dc, "rope_theta", s.cd_tf_theta, err, "codec_dec")) return err;
  if (!get_int(*dc, "num_quantizers", s.cd_nq, 1, 64, err, "codec_dec")) return err;
  if (!get_int(*dc, "num_semantic_quantizers", s.cd_nsem, 1, s.cd_nq, err, "codec_dec")) return err;
  if (!get_int_vec(*dc, "upsampling_ratios", s.cd_up_ratios, 1, 16, err, "codec_dec")) return err;
  if (!get_int_vec(*dc, "upsample_rates", s.cd_up_rates, 1, 32, err, "codec_dec")) return err;
  s.cd_vqdim = s.cd_cbdim / 2;
  if (s.cd_tf_hd != 64) return "audio_tokenizer: decoder_config requires head_dim=64";

  const JV* ec = acfg.get("encoder_config");
  if (!ec || ec->t != JV::OBJ) return "audio_tokenizer: missing encoder_config";
  if (!get_int(*ec, "hidden_size", s.ce_h, 32, 4096, err, "codec_enc")) return err;
  if (!get_int(*ec, "intermediate_size", s.ce_ff, 32, 16384, err, "codec_enc")) return err;
  if (!get_int(*ec, "num_hidden_layers", s.ce_nl, 1, 64, err, "codec_enc")) return err;
  if (!get_int(*ec, "num_attention_heads", s.ce_nh, 1, 64, err, "codec_enc")) return err;
  if (!get_int(*ec, "head_dim", s.ce_hd, 16, 256, err, "codec_enc")) return err;
  if (!get_int(*ec, "sliding_window", s.ce_win, 1, 4096, err, "codec_enc")) return err;
  if (!get_num(*ec, "norm_eps", s.ce_eps, err, "codec_enc")) return err;
  if (!get_num(*ec, "rope_theta", s.ce_theta, err, "codec_enc")) return err;
  if (!get_int(*ec, "num_filters", s.ce_nfilters, 8, 512, err, "codec_enc")) return err;
  if (!get_int(*ec, "compress", s.ce_compress, 1, 8, err, "codec_enc")) return err;
  if (!get_int(*ec, "kernel_size", s.ce_ksize, 1, 31, err, "codec_enc")) return err;
  if (!get_int(*ec, "residual_kernel_size", s.ce_res_ksize, 1, 31, err, "codec_enc")) return err;
  if (!get_int(*ec, "last_kernel_size", s.ce_last_ksize, 1, 31, err, "codec_enc")) return err;
  if (!get_int(*ec, "codebook_dim", s.ce_cbdim, 32, 4096, err, "codec_enc")) return err;
  if (!get_int(*ec, "codebook_size", s.ce_cbsize, 16, 65536, err, "codec_enc")) return err;
  if (!get_int_vec(*ec, "upsampling_ratios", s.ce_ratios, 1, 32, err, "codec_enc")) return err;
  s.ce_nq = s.num_codebooks;
  int enc_prod = 1;
  for (int r : s.ce_ratios) enc_prod *= r;
  double enc_fr = (double)s.sample_rate / enc_prod;
  double target_fr = (double)s.sample_rate / s.upsample_rate;
  s.ce_downsample_stride = (int)llround(enc_fr / target_fr);
  if (s.ce_downsample_stride < 1 || s.ce_hd != 64) return "audio_tokenizer: invalid encoder shape";
  return "";
}

bool is_breeze(const std::string& dir) {
  JV cfg; std::string err;
  if (!read_json_file(dir + "/config.json", cfg, err)) return false;
  const JV* mt = cfg.get("model_type");
  return mt && mt->t == JV::STR && mt->s == "breeze_tts";
}

// ------------------------------------------------------------------ WAV I/O (24 kHz mono float32)
bool read_wav_mono_24k(const std::string& path, std::vector<float>& out, std::string& err) {
  std::string data = slurp_file(path);
  if (data.size() < 44 || memcmp(data.data(), "RIFF", 4) != 0 || memcmp(data.data() + 8, "WAVE", 4) != 0) {
    err = "not a RIFF/WAVE file: " + path;
    return false;
  }
  uint16_t audio_fmt = 0, channels = 0, bits = 0;
  uint32_t rate = 0;
  const uint8_t* pcm = nullptr;
  size_t pcm_bytes = 0;
  size_t pos = 12;
  while (pos + 8 <= data.size()) {
    uint32_t sz = 0;
    memcpy(&sz, data.data() + pos + 4, 4);
    const char* tag = data.data() + pos;
    pos += 8;
    if (pos + sz > data.size()) sz = (uint32_t)(data.size() - pos);
    if (!memcmp(tag, "fmt ", 4) && sz >= 16) {
      memcpy(&audio_fmt, data.data() + pos + 0, 2);
      memcpy(&channels, data.data() + pos + 2, 2);
      memcpy(&rate, data.data() + pos + 4, 4);
      memcpy(&bits, data.data() + pos + 14, 2);
    } else if (!memcmp(tag, "data", 4)) {
      pcm = (const uint8_t*)data.data() + pos;
      pcm_bytes = sz;
    }
    pos += sz + (sz & 1u);
  }
  if (!pcm || channels == 0 || rate == 0) { err = "missing fmt/data chunk in " + path; return false; }
  std::vector<float> mono;
  if (audio_fmt == 1 && bits == 16) {
    size_t frames = pcm_bytes / (2u * channels);
    mono.resize(frames);
    for (size_t i = 0; i < frames; ++i) {
      float acc = 0.0f;
      for (uint16_t c = 0; c < channels; ++c) {
        int16_t s; memcpy(&s, pcm + (i * channels + c) * 2, 2);
        acc += (float)s / 32768.0f;
      }
      mono[i] = acc / (float)channels;
    }
  } else if (audio_fmt == 3 && bits == 32) {
    size_t frames = pcm_bytes / (4u * channels);
    mono.resize(frames);
    for (size_t i = 0; i < frames; ++i) {
      float acc = 0.0f;
      for (uint16_t c = 0; c < channels; ++c) {
        float s; memcpy(&s, pcm + (i * channels + c) * 4, 4);
        acc += s;
      }
      mono[i] = acc / (float)channels;
    }
  } else if (audio_fmt == 1 && bits == 24) {
    size_t frames = pcm_bytes / (3u * channels);
    mono.resize(frames);
    for (size_t i = 0; i < frames; ++i) {
      float acc = 0.0f;
      for (uint16_t c = 0; c < channels; ++c) {
        const uint8_t* p = pcm + (i * channels + c) * 3;
        int32_t v = (int32_t)p[0] | ((int32_t)p[1] << 8) | ((int32_t)(int8_t)p[2] << 16);
        acc += (float)v / 8388608.0f;
      }
      mono[i] = acc / (float)channels;
    }
  } else {
    err = "unsupported WAV format in " + path;
    return false;
  }
  if (rate == 24000 || mono.empty()) {
    out = std::move(mono);
    return true;
  }
  // Linear resample to 24 kHz
  size_t out_n = (size_t)llround((double)mono.size() * 24000.0 / (double)rate);
  out.resize(out_n);
  double step = (mono.size() > 1 && out_n > 1) ? (double)(mono.size() - 1) / (double)(out_n - 1) : 0.0;
  for (size_t i = 0; i < out_n; ++i) {
    double f = i * step;
    size_t j = (size_t)f;
    float frac = (float)(f - j);
    float a = mono[j];
    float b = mono[std::min(j + 1, mono.size() - 1)];
    out[i] = a + (b - a) * frac;
  }
  return true;
}

bool write_wav_pcm16(const std::string& path, const float* pcm, size_t n, int rate, std::string& err) {
  FILE* f = fopen(path.c_str(), "wb");
  if (!f) { err = "cannot write " + path + ": " + strerror(errno); return false; }
  uint32_t data_bytes = (uint32_t)(n * 2);
  uint32_t riff_size = 36 + data_bytes;
  uint16_t fmt = 1, ch = 1, align = 2, bits = 16;
  uint32_t fmt_sz = 16, sr = (uint32_t)rate, byte_rate = sr * 2;
  uint8_t hdr[44];
  memcpy(hdr + 0, "RIFF", 4); memcpy(hdr + 4, &riff_size, 4);
  memcpy(hdr + 8, "WAVEfmt ", 8); memcpy(hdr + 16, &fmt_sz, 4);
  memcpy(hdr + 20, &fmt, 2); memcpy(hdr + 22, &ch, 2);
  memcpy(hdr + 24, &sr, 4); memcpy(hdr + 28, &byte_rate, 4);
  memcpy(hdr + 32, &align, 2); memcpy(hdr + 34, &bits, 2);
  memcpy(hdr + 36, "data", 4); memcpy(hdr + 40, &data_bytes, 4);
  std::vector<int16_t> s16(n);
  for (size_t i = 0; i < n; ++i) {
    float x = std::max(-1.0f, std::min(1.0f, pcm[i]));
    s16[i] = (int16_t)(x * 32767.0f);
  }
  bool ok = fwrite(hdr, 1, 44, f) == 44 && (n == 0 || fwrite(s16.data(), 2, n, f) == n);
  if (fclose(f) != 0) ok = false;
  if (!ok) err = "write failed: " + path;
  return ok;
}

// ------------------------------------------------------------------ Breeze init & loaders
id<MTLBuffer> Breeze::mk(size_t bytes, bool shared) {
  MTLResourceOptions opt = shared ? MTLResourceStorageModeShared : MTLResourceStorageModePrivate;
  id<MTLBuffer> b = [dev newBufferWithLength:std::max<size_t>(bytes, 16) options:opt];
  if (!b) die("breeze: Metal alloc failed (%zu bytes)", bytes);
  return b;
}

void Breeze::wait_ok(id<MTLCommandBuffer> cb, const char* what) {
  gpu_wait(cb);
  if (cb.status != MTLCommandBufferStatusCompleted) {
    NSError* e = cb.error;
    die("breeze GPU failure in %s: %s", what, e ? e.localizedDescription.UTF8String : "unknown");
  }
}

id<MTLComputePipelineState> Breeze::pso(const char* name, bool codec) {
  auto it = P.find(name);
  if (it != P.end()) return it->second;
  id<MTLLibrary> L = codec ? codec_lib : lib;
  id<MTLFunction> fn = [L newFunctionWithName:[NSString stringWithUTF8String:name]];
  if (!fn) die("breeze: missing Metal kernel %s", name);
  NSError* err = nil;
  id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&err];
  if (!p) die("breeze: pipeline %s failed: %s", name, err ? err.localizedDescription.UTF8String : "?");
  P[name] = p;
  return p;
}

BMat Breeze::bmat(const std::string& prefix, int rows, int K) {
  const Tensor& w = st.get(prefix + ".weight");
  const Tensor& sc = st.get(prefix + ".scales");
  if (w.dtype != "U32" || sc.dtype != "U8")
    die("breeze: %s expects MXFP8 (U32/U8), got %s/%s", prefix.c_str(), w.dtype.c_str(), sc.dtype.c_str());
  if (w.shape.size() != 2 || sc.shape.size() != 2)
    die("breeze: %s must be 2D", prefix.c_str());
  if (w.shape[0] != rows || w.shape[1] != K / 4 || sc.shape[0] != rows || sc.shape[1] != K / 32)
    die("breeze: %s shape mismatch (got w[%lld,%lld] s[%lld,%lld], want rows=%d K=%d)",
        prefix.c_str(), (long long)w.shape[0], (long long)w.shape[1],
        (long long)sc.shape[0], (long long)sc.shape[1], rows, K);
  BMat m;
  m.wb = st.bufs[w.file]; m.sb = st.bufs[sc.file];
  m.w = w.off + st.bdelta[w.file]; m.s = sc.off + st.bdelta[sc.file];
  m.rows = rows; m.K = K;
  if (m.w % 4 != 0) die("breeze: %s.weight not 4-byte aligned", prefix.c_str());
  return m;
}

BBuf Breeze::bbuf(const std::string& name, int rows, int cols, const char* expect_dtype) {
  const Tensor& t = st.get(name);
  if (t.dtype != expect_dtype)
    die("breeze: %s dtype %s, expected %s", name.c_str(), t.dtype.c_str(), expect_dtype);
  int64_t total = 1;
  for (int64_t d : t.shape) total *= d;
  if (total != (int64_t)rows * cols)
    die("breeze: %s has %lld elems, expected %dx%d", name.c_str(), (long long)total, rows, cols);
  BBuf b;
  b.b = st.bufs[t.file];
  b.off = t.off + st.bdelta[t.file];
  b.rows = rows; b.cols = cols;
  return b;
}

void Breeze::compile() {
  auto build_lib = [&](const unsigned char* src_bytes, unsigned int src_len, const char* tag) -> id<MTLLibrary> {
    NSString* src = [[NSString alloc] initWithBytes:src_bytes length:src_len encoding:NSUTF8StringEncoding];
    MTLCompileOptions* opt = [MTLCompileOptions new];
    opt.languageVersion = MTLLanguageVersion3_2;
    opt.mathMode = MTLMathModeSafe;
    opt.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsFast;
    NSError* err = nil;
    id<MTLLibrary> out = [dev newLibraryWithSource:src options:opt error:&err];
    if (!out) die("breeze: Metal compile (%s) failed: %s", tag, err ? err.localizedDescription.UTF8String : "?");
    return out;
  };
  lib = build_lib(kernels_breeze_metal, kernels_breeze_metal_len, "breeze");
  codec_lib = build_lib(kernels_breeze_codec_metal, kernels_breeze_codec_metal_len, "breeze_codec");
  K.mv[0] = pso("b_mxfp8_mv_1"); K.mv[1] = pso("b_mxfp8_mv_2"); K.mv[2] = pso("b_mxfp8_mv_4");
  K.mv_gu[0] = pso("b_mxfp8_mv_gu_1"); K.mv_gu[1] = pso("b_mxfp8_mv_gu_2"); K.mv_gu[2] = pso("b_mxfp8_mv_gu_4");
  K.mv_qkv[0] = pso("b_mxfp8_mv_qkv_1"); K.mv_qkv[1] = pso("b_mxfp8_mv_qkv_2"); K.mv_qkv[2] = pso("b_mxfp8_mv_qkv_4");
  K.qmm = pso("b_mxfp8_qmm"); K.qmm64 = pso("b_mxfp8_qmm64"); K.act_mul = pso("b_act_mul");
  K.head = pso("b_bf16_head"); K.norm = pso("b_rmsnorm");
  K.text_emb = pso("b_text_embed"); K.aud_emb = pso("b_audio_embed_sum"); K.dd_emb = pso("b_depth_embed");
  K.rope_kv = pso("b_qknorm_rope_kv"); K.dd_attn = pso("b_dd_rope_attn");
  K.te_attn = pso("b_te_attn"); K.causal_attn = pso("b_causal_attn");
  K.causal_split = pso("b_causal_attn_split"); K.causal_combine = pso("b_causal_attn_combine");
  K.copy_row = pso("b_copy_row"); K.sample = pso("b_cfg_sample");
}

void Breeze::load_weights() {
  st.open(model_dir, dev);

  // Text encoder (T5Gemma2)
  te_embed = bbuf("text_encoder.embed_tokens.weight", S.te_vocab, S.te_h, "BF16");
  te_eoi = bbuf("text_encoder.embed_tokens.eoi_embedding", 1, S.te_h, "BF16");
  te_norm = bbuf("text_encoder.norm.weight", 1, S.te_h, "BF16");
  te_proj = bmat("text_encoder_proj", S.bb_h, S.te_h);
  te_L.resize(S.te_nl);
  for (int i = 0; i < S.te_nl; ++i) {
    std::string p = "text_encoder.layers." + std::to_string(i);
    auto& l = te_L[i];
    l.full = S.te_full[i];
    l.q = bmat(p + ".self_attn.q_proj", S.te_nqh * S.te_hd, S.te_h);
    l.k = bmat(p + ".self_attn.k_proj", S.te_nkv * S.te_hd, S.te_h);
    l.v = bmat(p + ".self_attn.v_proj", S.te_nkv * S.te_hd, S.te_h);
    l.o = bmat(p + ".self_attn.o_proj", S.te_h, S.te_nqh * S.te_hd);
    l.gate = bmat(p + ".mlp.gate_proj", S.te_ff, S.te_h);
    l.up = bmat(p + ".mlp.up_proj", S.te_ff, S.te_h);
    l.down = bmat(p + ".mlp.down_proj", S.te_h, S.te_ff);
    l.q_norm = bbuf(p + ".self_attn.q_norm.weight", 1, S.te_hd, "BF16");
    l.k_norm = bbuf(p + ".self_attn.k_norm.weight", 1, S.te_hd, "BF16");
    l.pre_attn = bbuf(p + ".pre_self_attn_layernorm.weight", 1, S.te_h, "BF16");
    l.post_attn = bbuf(p + ".post_self_attn_layernorm.weight", 1, S.te_h, "BF16");
    l.pre_ff = bbuf(p + ".pre_feedforward_layernorm.weight", 1, S.te_h, "BF16");
    l.post_ff = bbuf(p + ".post_feedforward_layernorm.weight", 1, S.te_h, "BF16");
  }

  // Tied audio embedding: canonical tensor is depth_decoder.model.embed_tokens (matches Breeze sanitize)
  const std::string aemb_key = st.has("depth_decoder.model.embed_tokens.weight")
      ? "depth_decoder.model.embed_tokens"
      : "backbone_model.embed_tokens.embed_audio_tokens";
  audio_embed = bmat(aemb_key, S.num_codebooks * S.vocab_size, S.audio_embed_size);
  if (S.audio_embed_size != S.bb_h) {
    audio_emb_proj = bmat("backbone_model.embed_tokens.audio_embeds_projector", S.bb_h, S.audio_embed_size);
  }

  // Backbone (Qwen3)
  bb_norm = bbuf("backbone_model.norm.weight", 1, S.bb_h, "BF16");
  lm_head = bmat("lm_head", S.vocab_size + 1, S.bb_h);
  bb_L.resize(S.bb_nl);
  for (int i = 0; i < S.bb_nl; ++i) {
    std::string p = "backbone_model.layers." + std::to_string(i);
    auto& l = bb_L[i];
    l.q = bmat(p + ".self_attn.q_proj", S.bb_nqh * S.bb_hd, S.bb_h);
    l.k = bmat(p + ".self_attn.k_proj", S.bb_nkv * S.bb_hd, S.bb_h);
    l.v = bmat(p + ".self_attn.v_proj", S.bb_nkv * S.bb_hd, S.bb_h);
    l.o = bmat(p + ".self_attn.o_proj", S.bb_h, S.bb_nqh * S.bb_hd);
    l.gate = bmat(p + ".mlp.gate_proj", S.bb_ff, S.bb_h);
    l.up = bmat(p + ".mlp.up_proj", S.bb_ff, S.bb_h);
    l.down = bmat(p + ".mlp.down_proj", S.bb_h, S.bb_ff);
    l.q_norm = bbuf(p + ".self_attn.q_norm.weight", 1, S.bb_hd, "BF16");
    l.k_norm = bbuf(p + ".self_attn.k_norm.weight", 1, S.bb_hd, "BF16");
    l.in_norm = bbuf(p + ".input_layernorm.weight", 1, S.bb_h, "BF16");
    l.post_norm = bbuf(p + ".post_attention_layernorm.weight", 1, S.bb_h, "BF16");
  }

  // Depth decoder (Llama)
  if (S.dd_bbh != S.dd_aemb) {
    dd_bb_proj = bmat("depth_decoder.model.backbone_hidden_state_projector", S.dd_aemb, S.dd_bbh);
  }
  dd_in_proj = bmat("depth_decoder.model.inputs_embeds_projector", S.dd_h, S.dd_aemb);
  dd_norm = bbuf("depth_decoder.model.norm.weight", 1, S.dd_h, "BF16");
  dd_L.resize(S.dd_nl);
  for (int i = 0; i < S.dd_nl; ++i) {
    std::string p = "depth_decoder.model.layers." + std::to_string(i);
    auto& l = dd_L[i];
    l.q = bmat(p + ".self_attn.q_proj", S.dd_nqh * S.dd_hd, S.dd_h);
    l.k = bmat(p + ".self_attn.k_proj", S.dd_nkv * S.dd_hd, S.dd_h);
    l.v = bmat(p + ".self_attn.v_proj", S.dd_nkv * S.dd_hd, S.dd_h);
    l.o = bmat(p + ".self_attn.o_proj", S.dd_h, S.dd_nqh * S.dd_hd);
    l.gate = bmat(p + ".mlp.gate_proj", S.dd_ff, S.dd_h);
    l.up = bmat(p + ".mlp.up_proj", S.dd_ff, S.dd_h);
    l.down = bmat(p + ".mlp.down_proj", S.dd_h, S.dd_ff);
    l.in_norm = bbuf(p + ".input_layernorm.weight", 1, S.dd_h, "BF16");
    l.post_norm = bbuf(p + ".post_attention_layernorm.weight", 1, S.dd_h, "BF16");
  }

  // Transpose depth_decoder.codebooks_head.weight [num_heads, dd_h, dd_vocab] BF16 -> [num_heads, dd_vocab, dd_h] BF16
  {
    const Tensor& ch = st.get("depth_decoder.codebooks_head.weight");
    const int nheads = S.dd_ncb - 1;
    if (ch.dtype != "BF16" || ch.shape.size() != 3 ||
        ch.shape[0] != nheads || ch.shape[1] != S.dd_h || ch.shape[2] != S.dd_vocab)
      die("breeze: unexpected depth_decoder.codebooks_head.weight shape/dtype");
    dd_heads_f16 = mk((size_t)nheads * S.dd_vocab * S.dd_h * 2, true);
    const uint16_t* src = (const uint16_t*)st.ptr(ch);
    uint16_t* dst = (uint16_t*)dd_heads_f16.contents;
    for (int h = 0; h < nheads; ++h) {
      for (int r = 0; r < S.dd_h; ++r) {
        const uint16_t* srow = src + ((size_t)h * S.dd_h + r) * S.dd_vocab;
        for (int v = 0; v < S.dd_vocab; ++v) {
          dst[((size_t)h * S.dd_vocab + v) * S.dd_h + r] = srow[v];
        }
      }
    }
  }

  // Precompute RoPE inverse frequency tables
  auto make_rope = [&](int hd, double theta, double scale) {
    std::vector<float> inv(hd / 2);
    for (int i = 0; i < hd / 2; ++i)
      inv[i] = (float)(scale / pow(theta, (2.0 * i) / (double)hd));
    return make_f32_buf(dev, inv);
  };
  rope_bb = make_rope(S.bb_hd, S.bb_theta, 1.0);
  rope_te_slide = make_rope(S.te_hd, S.te_slide_theta, 1.0);
  rope_te_full = make_rope(S.te_hd, S.te_full_theta, 1.0 / S.te_full_factor);
  rope_cd = make_rope(S.cd_tf_hd, S.cd_tf_theta, 1.0);
  rope_ce = make_rope(S.ce_hd, S.ce_theta, 1.0);
  {
    // Depth decoder Llama3RoPE
    std::vector<float> inv(S.dd_hd / 2);
    for (int i = 0; i < S.dd_hd / 2; ++i) {
      double freq = pow(S.dd_theta, (2.0 * i) / (double)S.dd_hd);
      if (S.dd_has_rope_scaling) {
        double wl = 2.0 * M_PI * freq;
        double low_wl = (double)S.dd_rope_orig / S.dd_rope_low;
        double high_wl = (double)S.dd_rope_orig / S.dd_rope_high;
        if (wl > low_wl) {
          freq *= S.dd_rope_factor;
        } else if (wl > high_wl) {
          double sm = ((double)S.dd_rope_orig / wl - S.dd_rope_low) / (S.dd_rope_high - S.dd_rope_low);
          freq = freq / ((1.0 - sm) / S.dd_rope_factor + sm);
        }
      }
      inv[i] = (float)(1.0 / freq);
    }
    rope_dd = make_f32_buf(dev, inv);
  }
}

void Breeze::load_codec_weights() {
  codec_st.open(model_dir + "/audio_tokenizer", dev);

  // --- Decoder SplitRVQ ---
  auto load_dec_rvq = [&](const std::string& base, int nq) -> CdRvq {
    CdRvq r;
    r.nq = nq;
    std::vector<float> emb((size_t)nq * S.cd_cbsize * S.cd_vqdim);
    for (int q = 0; q < nq; ++q) {
      std::string p = base + ".vq.layers." + std::to_string(q) + "._codebook";
      std::vector<float> cu = codec_st.f32(p + ".cluster_usage", (size_t)S.cd_cbsize);
      std::vector<float> es = codec_st.f32(p + ".embedding_sum", (size_t)S.cd_cbsize * S.cd_vqdim);
      float* dst = emb.data() + (size_t)q * S.cd_cbsize * S.cd_vqdim;
      for (int c = 0; c < S.cd_cbsize; ++c) {
        float inv = 1.0f / std::max(cu[c], 1e-5f);
        for (int d = 0; d < S.cd_vqdim; ++d) dst[(size_t)c * S.cd_vqdim + d] = es[(size_t)c * S.cd_vqdim + d] * inv;
      }
    }
    r.emb_f32 = make_f32_buf(dev, emb);
    // output_proj.weight: [cd_cbdim, cd_vqdim, 1] F32 -> [cd_cbdim, cd_vqdim] FP16
    r.proj_f16 = make_f16_buf(dev, codec_st.f32(base + ".output_proj.weight", (size_t)S.cd_cbdim * S.cd_vqdim));
    return r;
  };
  cd_rvq_first = load_dec_rvq("decoder.quantizer.rvq_first", S.cd_nsem);
  cd_rvq_rest = load_dec_rvq("decoder.quantizer.rvq_rest", S.cd_nq - S.cd_nsem);

  cd_pre_conv = load_conv1d(dev, codec_st, "decoder.pre_conv.conv", S.cd_cbdim, S.cd_latent, 3);

  // Decoder pre-transformer
  cd_tf_in_w = make_f16_buf(dev, codec_st.f32("decoder.pre_transformer.input_proj.weight", (size_t)S.cd_tf_h * S.cd_latent));
  cd_tf_in_b = make_f32_buf(dev, codec_st.f32("decoder.pre_transformer.input_proj.bias", (size_t)S.cd_tf_h));
  cd_tf_out_w = make_f16_buf(dev, codec_st.f32("decoder.pre_transformer.output_proj.weight", (size_t)S.cd_latent * S.cd_tf_h));
  cd_tf_out_b = make_f32_buf(dev, codec_st.f32("decoder.pre_transformer.output_proj.bias", (size_t)S.cd_latent));
  cd_tf_norm = make_f32_buf(dev, codec_st.f32("decoder.pre_transformer.norm.weight", (size_t)S.cd_tf_h));
  cd_tf_L.resize(S.cd_tf_nl);
  const int qd = S.cd_tf_nqh * S.cd_tf_hd, kvd = S.cd_tf_nkv * S.cd_tf_hd;
  for (int i = 0; i < S.cd_tf_nl; ++i) {
    std::string p = "decoder.pre_transformer.layers." + std::to_string(i);
    auto& l = cd_tf_L[i];
    l.q_f16 = make_f16_buf(dev, codec_st.f32(p + ".self_attn.q_proj.weight", (size_t)qd * S.cd_tf_h));
    l.k_f16 = make_f16_buf(dev, codec_st.f32(p + ".self_attn.k_proj.weight", (size_t)kvd * S.cd_tf_h));
    l.v_f16 = make_f16_buf(dev, codec_st.f32(p + ".self_attn.v_proj.weight", (size_t)kvd * S.cd_tf_h));
    l.o_f16 = make_f16_buf(dev, codec_st.f32(p + ".self_attn.o_proj.weight", (size_t)S.cd_tf_h * qd));
    l.gate_f16 = make_f16_buf(dev, codec_st.f32(p + ".mlp.gate_proj.weight", (size_t)S.cd_tf_ff * S.cd_tf_h));
    l.up_f16 = make_f16_buf(dev, codec_st.f32(p + ".mlp.up_proj.weight", (size_t)S.cd_tf_ff * S.cd_tf_h));
    l.down_f16 = make_f16_buf(dev, codec_st.f32(p + ".mlp.down_proj.weight", (size_t)S.cd_tf_h * S.cd_tf_ff));
    l.in_norm = make_f32_buf(dev, codec_st.f32(p + ".input_layernorm.weight", (size_t)S.cd_tf_h));
    l.post_norm = make_f32_buf(dev, codec_st.f32(p + ".post_attention_layernorm.weight", (size_t)S.cd_tf_h));
    l.ls_attn = make_f32_buf(dev, codec_st.f32(p + ".self_attn_layer_scale.scale", (size_t)S.cd_tf_h));
    l.ls_mlp = make_f32_buf(dev, codec_st.f32(p + ".mlp_layer_scale.scale", (size_t)S.cd_tf_h));
  }

  // Upsampling ConvTranspose + ConvNeXt stages
  cd_up_convt.resize(S.cd_up_ratios.size());
  cd_up_cnext.resize(S.cd_up_ratios.size());
  for (size_t i = 0; i < S.cd_up_ratios.size(); ++i) {
    std::string p = "decoder.upsample." + std::to_string(i);
    int r = S.cd_up_ratios[i];
    cd_up_convt[i] = load_convt1d(dev, codec_st, p + ".0.conv", S.cd_latent, S.cd_latent, r, r);
    auto& cn = cd_up_cnext[i];
    cn.dim = S.cd_latent;
    cn.dw = load_conv1d(dev, codec_st, p + ".1.dwconv.conv", S.cd_latent, S.cd_latent, 7, 1, 1, S.cd_latent, true, true);
    cn.ln_w = make_f32_buf(dev, codec_st.f32(p + ".1.norm.weight", (size_t)S.cd_latent));
    cn.ln_b = make_f32_buf(dev, codec_st.f32(p + ".1.norm.bias", (size_t)S.cd_latent));
    cn.gamma = make_f32_buf(dev, codec_st.f32(p + ".1.gamma", (size_t)S.cd_latent));
    cn.pw1_w = make_f16_buf(dev, codec_st.f32(p + ".1.pwconv1.weight", (size_t)4 * S.cd_latent * S.cd_latent));
    cn.pw1_b = make_f32_buf(dev, codec_st.f32(p + ".1.pwconv1.bias", (size_t)4 * S.cd_latent));
    cn.pw2_w = make_f16_buf(dev, codec_st.f32(p + ".1.pwconv2.weight", (size_t)S.cd_latent * 4 * S.cd_latent));
    cn.pw2_b = make_f32_buf(dev, codec_st.f32(p + ".1.pwconv2.bias", (size_t)S.cd_latent));
  }

  // Main SEANet decoder
  cd_init_conv = load_conv1d(dev, codec_st, "decoder.decoder.0.conv", S.cd_latent, S.cd_dim, 7);
  cd_blocks.resize(S.cd_up_rates.size());
  const int dilations[3] = {1, 3, 9};
  for (size_t i = 0; i < S.cd_up_rates.size(); ++i) {
    int in_d = S.cd_dim >> i;
    int out_d = S.cd_dim >> (i + 1);
    int r = S.cd_up_rates[i];
    std::string p = "decoder.decoder." + std::to_string(i + 1) + ".block";
    auto& blk = cd_blocks[i];
    blk.act = load_snake(dev, codec_st, p + ".0", in_d);
    blk.up = load_convt1d(dev, codec_st, p + ".1.conv", in_d, out_d, 2 * r, r);
    for (int u = 0; u < 3; ++u) {
      std::string up = p + "." + std::to_string(u + 2);
      blk.res[u].act1 = load_snake(dev, codec_st, up + ".act1", out_d);
      blk.res[u].conv1 = load_conv1d(dev, codec_st, up + ".conv1.conv", out_d, out_d, 7, dilations[u]);
      blk.res[u].act2 = load_snake(dev, codec_st, up + ".act2", out_d);
      blk.res[u].conv2 = load_conv1d(dev, codec_st, up + ".conv2.conv", out_d, out_d, 1);
    }
  }
  int out_d = S.cd_dim >> S.cd_up_rates.size();
  cd_out_snake = load_snake(dev, codec_st, "decoder.decoder." + std::to_string(S.cd_up_rates.size() + 1), out_d);
  cd_out_conv = load_conv1d(dev, codec_st, "decoder.decoder." + std::to_string(S.cd_up_rates.size() + 2) + ".conv",
                            out_d, 1, 7, 1, 1, 1, true, true);

  // --- Mimi Encoder (for reference audio voice cloning) ---
  ce_init_conv = load_conv1d(dev, codec_st, "encoder.encoder.layers.0.conv", 1, S.ce_nfilters, S.ce_ksize, 1, 1, 1, true, true);
  ce_stages.resize(S.ce_ratios.size());
  int mult = 1;
  for (size_t i = 0; i < S.ce_ratios.size(); ++i) {
    int ratio = S.ce_ratios[S.ce_ratios.size() - 1 - i]; // reversed: 4, 5, 6, 8
    int dim = mult * S.ce_nfilters;
    int hid = dim / S.ce_compress;
    int res_n = (int)(1 + 3 * i);
    int down_n = (int)(3 + 3 * i);
    ce_stages[i].res.c1 = load_conv1d(dev, codec_st, "encoder.encoder.layers." + std::to_string(res_n) + ".block.1.conv",
                                      dim, hid, S.ce_res_ksize, 1, 1, 1, true, true);
    ce_stages[i].res.c2 = load_conv1d(dev, codec_st, "encoder.encoder.layers." + std::to_string(res_n) + ".block.3.conv",
                                      hid, dim, 1, 1, 1, 1, true, true);
    ce_stages[i].down = load_conv1d(dev, codec_st, "encoder.encoder.layers." + std::to_string(down_n) + ".conv",
                                    dim, dim * 2, ratio * 2, 1, ratio, 1, true, true);
    mult *= 2;
  }
  ce_final_conv = load_conv1d(dev, codec_st, "encoder.encoder.layers." + std::to_string(2 + 3 * S.ce_ratios.size()) + ".conv",
                              mult * S.ce_nfilters, S.ce_h, S.ce_last_ksize, 1, 1, 1, true, true);
  ce_downsample = load_conv1d(dev, codec_st, "encoder.downsample.conv", S.ce_h, S.ce_h,
                              2 * S.ce_downsample_stride, 1, S.ce_downsample_stride, 1, false, true);

  ce_tf_L.resize(S.ce_nl);
  for (int i = 0; i < S.ce_nl; ++i) {
    std::string p = "encoder.encoder_transformer.layers." + std::to_string(i);
    auto& l = ce_tf_L[i];
    l.ln1_w = make_f32_buf(dev, codec_st.f32(p + ".input_layernorm.weight", (size_t)S.ce_h));
    l.ln1_b = make_f32_buf(dev, codec_st.f32(p + ".input_layernorm.bias", (size_t)S.ce_h));
    l.ln2_w = make_f32_buf(dev, codec_st.f32(p + ".post_attention_layernorm.weight", (size_t)S.ce_h));
    l.ln2_b = make_f32_buf(dev, codec_st.f32(p + ".post_attention_layernorm.bias", (size_t)S.ce_h));
    l.ls1 = make_f32_buf(dev, codec_st.f32(p + ".self_attn_layer_scale.scale", (size_t)S.ce_h));
    l.ls2 = make_f32_buf(dev, codec_st.f32(p + ".mlp_layer_scale.scale", (size_t)S.ce_h));
    std::vector<float> q = codec_st.f32(p + ".self_attn.q_proj.weight", (size_t)S.ce_h * S.ce_h);
    std::vector<float> k = codec_st.f32(p + ".self_attn.k_proj.weight", (size_t)S.ce_h * S.ce_h);
    std::vector<float> v = codec_st.f32(p + ".self_attn.v_proj.weight", (size_t)S.ce_h * S.ce_h);
    std::vector<float> qkv;
    qkv.reserve(q.size() * 3);
    qkv.insert(qkv.end(), q.begin(), q.end());
    qkv.insert(qkv.end(), k.begin(), k.end());
    qkv.insert(qkv.end(), v.begin(), v.end());
    l.qkv_w = make_f32_buf(dev, qkv);
    l.o_w = make_f32_buf(dev, codec_st.f32(p + ".self_attn.o_proj.weight", (size_t)S.ce_h * S.ce_h));
    l.fc1_w = make_f32_buf(dev, codec_st.f32(p + ".mlp.fc1.weight", (size_t)S.ce_ff * S.ce_h));
    l.fc2_w = make_f32_buf(dev, codec_st.f32(p + ".mlp.fc2.weight", (size_t)S.ce_h * S.ce_ff));
  }

  // Mimi encoder RVQ (1 semantic + 15 acoustic, exact f32)
  ce_rvq_first_in = make_f32_buf(dev, codec_st.f32("encoder.quantizer.semantic_residual_vector_quantizer.input_proj.weight",
                                                   (size_t)S.ce_cbdim * S.ce_h));
  ce_rvq_rest_in = make_f32_buf(dev, codec_st.f32("encoder.quantizer.acoustic_residual_vector_quantizer.input_proj.weight",
                                                  (size_t)S.ce_cbdim * S.ce_h));
  std::vector<float> e_emb((size_t)S.ce_nq * S.ce_cbsize * S.ce_cbdim);
  std::vector<float> e_c2((size_t)S.ce_nq * S.ce_cbsize);
  for (int q = 0; q < S.ce_nq; ++q) {
    std::string p = (q == 0)
        ? "encoder.quantizer.semantic_residual_vector_quantizer.layers.0.codebook"
        : "encoder.quantizer.acoustic_residual_vector_quantizer.layers." + std::to_string(q - 1) + ".codebook";
    std::vector<float> cu = codec_st.f32(p + ".cluster_usage", (size_t)S.ce_cbsize);
    std::vector<float> es = codec_st.f32(p + ".embed_sum", (size_t)S.ce_cbsize * S.ce_cbdim);
    for (int c = 0; c < S.ce_cbsize; ++c) {
      float inv = 1.0f / std::max(cu[c], 1e-5f);
      float s2 = 0.0f;
      float* dst = e_emb.data() + ((size_t)q * S.ce_cbsize + c) * S.ce_cbdim;
      for (int d = 0; d < S.ce_cbdim; ++d) {
        float v = es[(size_t)c * S.ce_cbdim + d] * inv;
        dst[d] = v;
        s2 += v * v;
      }
      e_c2[(size_t)q * S.ce_cbsize + c] = 0.5f * s2;
    }
  }
  ce_rvq_emb = make_f32_buf(dev, e_emb);
  ce_rvq_c2 = make_f32_buf(dev, e_c2);
}

void Breeze::alloc_buffers() {
  // Backbone branch KV caches (2 branches for CFG, each [bb_nkv, max_ctx, bb_hd] bf16)
  size_t bb_kv_bytes = (size_t)S.bb_nkv * max_ctx * S.bb_hd * 2;
  for (int b = 0; b < 2; ++b) {
    bb_K[b].resize(S.bb_nl);
    bb_V[b].resize(S.bb_nl);
    for (int l = 0; l < S.bb_nl; ++l) {
      bb_K[b][l] = mk(bb_kv_bytes);
      bb_V[b][l] = mk(bb_kv_bytes);
    }
  }
  // Depth KV cache: [2, dd_nkv, 20, dd_hd] bf16
  size_t dd_kv_bytes = (size_t)2 * S.dd_nkv * 20 * S.dd_hd * 2;
  dd_K.resize(S.dd_nl); dd_V.resize(S.dd_nl);
  for (int l = 0; l < S.dd_nl; ++l) { dd_K[l] = mk(dd_kv_bytes); dd_V[l] = mk(dd_kv_bytes); }

  // Backbone scratch (supports prefill up to max_ctx tokens or decode batch=2)
  const int bb_qd = S.bb_nqh * S.bb_hd, bb_kvd = S.bb_nkv * S.bb_hd;
  buf_H = mk((size_t)max_ctx * S.bb_h * 2);
  buf_X = mk((size_t)max_ctx * S.bb_h * 2);
  buf_Q = mk((size_t)max_ctx * bb_qd * 2);
  buf_K = mk((size_t)max_ctx * bb_kvd * 2);
  buf_V = mk((size_t)max_ctx * bb_kvd * 2);
  buf_O = mk((size_t)max_ctx * bb_qd * 2);
  buf_MLP = mk((size_t)2 * max_ctx * S.bb_ff * 2); // holds gate + up for prefill
  buf_logits = mk((size_t)2 * (S.vocab_size + 1) * 4, true);
  buf_attn_part = mk((size_t)2 * S.bb_nqh * 8 * (S.bb_hd + 4) * 4);
  buf_bb_hidden = mk((size_t)2 * S.bb_h * 2);

  // Depth scratch (supports up to 4 rows: batch=2 x seq=2 for fused step 0+1)
  const int dd_qd = S.dd_nqh * S.dd_hd, dd_kvd = S.dd_nkv * S.dd_hd;
  buf_dd_H = mk((size_t)4 * std::max(S.dd_aemb, S.dd_h) * 2);
  buf_dd_X = mk((size_t)4 * std::max(S.dd_aemb, S.dd_h) * 2);
  buf_dd_Q = mk((size_t)4 * dd_qd * 2);
  buf_dd_K = mk((size_t)4 * dd_kvd * 2);
  buf_dd_V = mk((size_t)4 * dd_kvd * 2);
  buf_dd_O = mk((size_t)4 * dd_qd * 2);
  buf_dd_MLP = mk((size_t)4 * S.dd_ff * 2);
  buf_dd_logits = mk((size_t)2 * S.dd_vocab * 4, true);

  // Text encoder scratch
  const int te_qd = S.te_nqh * S.te_hd, te_kvd = S.te_nkv * S.te_hd;
  buf_te_H = mk((size_t)max_te_len * S.te_h * 2);
  buf_te_X = mk((size_t)max_te_len * S.te_h * 2);
  buf_te_Q = mk((size_t)max_te_len * te_qd * 2);
  buf_te_K = mk((size_t)max_te_len * te_kvd * 2);
  buf_te_V = mk((size_t)max_te_len * te_kvd * 2);
  buf_te_O = mk((size_t)max_te_len * te_qd * 2);
  buf_te_MLP = mk((size_t)2 * max_te_len * S.te_ff * 2); // holds gate + up for prefill
  buf_te_ids = mk((size_t)max_te_len * 4, true);
  buf_te_out = mk((size_t)max_te_len * S.bb_h * 2, true);

  buf_frame = mk((size_t)S.num_codebooks * 4, true);
  buf_prior_cb0 = mk((size_t)max_ctx * 4, true);
  buf_ref_codes = mk((size_t)max_ctx * S.num_codebooks * 4, true);

  // Codec scratch: worst case is max_chunk=8 frames at stage 4 (8 * 1920 = 15,360 steps x 96 ch) or stage 3 (8*640*192)
  // Largest intermediate: max_chunk * 1920 * 96 * 4 = 5.9 MB, or upsample ConvNeXt pw1: 8*4*4096*4 = 0.5 MB.
  // Allocate 16 MB each for cd_a, cd_b, cd_c, cd_d (covers up to 8 frames with generous margin for history concat).
  const size_t cd_sz = 16ull << 20;
  cd_a = mk(cd_sz); cd_b = mk(cd_sz); cd_c = mk(cd_sz); cd_d = mk(cd_sz);
  cd_codes = mk((size_t)max_chunk * S.num_codebooks * 4, true);
  cd_wav = mk((size_t)max_chunk * S.upsample_rate * 4, true);
  alloc_codec_state();
}

void Breeze::alloc_codec_state() {
  cstate.tf_pos = 0;
  cstate.tf_K.resize(S.cd_tf_nl);
  cstate.tf_V.resize(S.cd_tf_nl);
  size_t ring_bytes = (size_t)S.cd_tf_nkv * S.cd_tf_win * S.cd_tf_hd * 4;
  for (int i = 0; i < S.cd_tf_nl; ++i) {
    cstate.tf_K[i] = mk(ring_bytes);
    cstate.tf_V[i] = mk(ring_bytes);
  }
  cstate.pre_conv_hist = mk((size_t)2 * S.cd_cbdim * 4);
  cstate.up_dw_hist.resize(S.cd_up_ratios.size());
  for (size_t i = 0; i < S.cd_up_ratios.size(); ++i)
    cstate.up_dw_hist[i] = mk((size_t)6 * S.cd_latent * 4);
  cstate.init_conv_hist = mk((size_t)6 * S.cd_latent * 4);
  cstate.dec_up_prev.resize(S.cd_up_rates.size());
  cstate.res_hist.resize(S.cd_up_rates.size());
  const int dil[3] = {1, 3, 9};
  for (size_t i = 0; i < S.cd_up_rates.size(); ++i) {
    int in_d = S.cd_dim >> i;
    int out_d = S.cd_dim >> (i + 1);
    cstate.dec_up_prev[i] = mk((size_t)in_d * 4);
    for (int u = 0; u < 3; ++u)
      cstate.res_hist[i][u] = mk((size_t)(6 * dil[u]) * out_d * 4);
  }
  int out_d = S.cd_dim >> S.cd_up_rates.size();
  cstate.out_conv_hist = mk((size_t)6 * out_d * 4);
  reset_codec_state();
}

void Breeze::reset_codec_state() {
  cstate.tf_pos = 0;
  id<MTLCommandBuffer> cb = [queue commandBuffer];
  id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
  auto z = [&](id<MTLBuffer> b) { [bl fillBuffer:b range:NSMakeRange(0, b.length) value:0]; };
  for (auto& b : cstate.tf_K) z(b);
  for (auto& b : cstate.tf_V) z(b);
  z(cstate.pre_conv_hist);
  for (auto& b : cstate.up_dw_hist) z(b);
  z(cstate.init_conv_hist);
  for (auto& b : cstate.dec_up_prev) z(b);
  for (auto& arr : cstate.res_hist) for (auto& b : arr) z(b);
  z(cstate.out_conv_hist);
  [bl endEncoding];
  [cb commit];
  wait_ok(cb, "reset_codec_state");
}

void Breeze::init(const std::string& dir, int max_ctx_in) {
  model_dir = dir;
  max_ctx = max_ctx_in;
  std::string err = breeze_shape(dir, S);
  if (!err.empty()) die("breeze: %s", err.c_str());
  dev = MTLCreateSystemDefaultDevice();
  if (!dev) die("breeze: no Metal device");
  queue = [dev newCommandQueue];
  if (!queue) die("breeze: no Metal command queue");
  compile();
  load_weights();
  load_codec_weights();
  alloc_buffers();
}
