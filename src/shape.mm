#include "shape.h"
#include "json.h"

// ------------------------------------------------------------------ the model's config.json
static void shape_derive(Shape& s) {
  s.HCD = s.NHC * s.HID;
  s.PROJW = s.LR + s.NHC;
  s.KEYD = s.NKH * s.DK;
  s.VALD = s.NVH * s.DV;
  s.CONVD = 2 * s.KEYD + s.VALD;
  s.QPD = 2 * s.NQH * s.HD;
  s.BTOPK = s.BUDGET / s.CR;
}
// The kernels' own defaults (the #ifndef values in kernels.metal: Qwen4-35B-A3B). Only the self-tests that run
// without a model use them, because they compile the kernels without shape macros.
Shape builtin_shape() {
  Shape s;
  s.NLAYER = 40; s.HID = 2048; s.VOCAB = 248320; s.NHC = 4; s.LR = 256; s.NE = 256; s.TOPK = 8; s.FFN = 512;
  s.NKH = 16; s.NVH = 32; s.DK = 128; s.DV = 128; s.CONVK = 4; s.NQH = 16; s.NKV = 2; s.HD = 256; s.ROT = 64;
  s.THETA = 1e7; s.EPS = 1e-6; s.IH = 4; s.IHD = 128; s.CR = 4; s.BUDGET = 2048;
  shape_derive(s);
  return s;
}
// Reads the model's shapes from DIR/config.json into s (the fields of struct Shape). "" on success, else what is wrong.
// Whether the kernels support those shapes is shape_unsupported's question.
std::string load_shape(const std::string& dir, Shape& s) {
  const std::string p = dir + "/config.json";
  FILE* f = fopen(p.c_str(), "rb");
  if (!f) return p + ": " + strerror(errno) + " (--model must be a model snapshot directory)";
  std::string txt;
  char b[65536];
  for (size_t n; (n = fread(b, 1, sizeof b, f)) > 0 && txt.size() < (16u << 20);) txt.append(b, n);
  fclose(f);
  JP jp{txt.data(), txt.data() + txt.size()};
  JV c = jp.doc();
  if (jp.bad || c.t != JV::OBJ) return p + ": not a JSON object";
  const JV* tc = c.get("text_config");  // mlx-vlm layout; mlx-lm has the text model's fields at the top
  const JV& m = tc && tc->t == JV::OBJ ? *tc : c;
  std::string err;
  auto shown = [](const JV* v) { return v->t == JV::NUM || v->t == JV::STR ? v->s : std::string("not a number"); };
  // an integer field in [lo, hi]; absent: dflt, or an error when there is no default (dflt < lo)
  auto num = [&](const JV& o, const char* k, long long lo, long long hi, long long dflt = LLONG_MIN) -> long long {
    const JV* v = o.get(k);
    long long x = 0;
    if (!err.empty()) return 0;
    if (!v || v->t == JV::NUL) {
      if (dflt < lo) err = p + ": no " + k;
      return dflt;
    }
    if (!v->is_int(lo, hi, &x))
      err = p + ": " + k + " is " + shown(v) + ", expected an integer in [" + std::to_string(lo) + ", " + std::to_string(hi) + "]";
    return x;
  };
  auto real = [&](const JV* o, const char* k, double dflt) -> double {  // a number field; absent: dflt
    const JV* v = o ? o->get(k) : nullptr;
    if (!err.empty() || !v || v->t == JV::NUL) return dflt;
    if (v->t != JV::NUM) err = p + ": " + k + " is not a number";
    return v->n;
  };
  auto text = [&](const char* k) { const JV* v = m.get(k); return v && v->t == JV::STR ? v->s : std::string(); };
  s.NLAYER = (int)num(m, "num_hidden_layers", 1, 1024);
  s.HID = (int)num(m, "hidden_size", 64, 65536);
  s.VOCAB = (int)num(m, "vocab_size", 2, 1 << 24);
  s.NHC = (int)num(m, "hc_count", 2, 16);
  s.LR = (int)num(m, "hc_lowrank", 1, 4096);
  s.NE = (int)num(m, "num_experts", 1, 4096);
  s.TOPK = (int)num(m, "num_experts_per_tok", 1, 64);
  s.FFN = (int)num(m, "moe_intermediate_size", 64, 65536);
  if (num(m, "shared_expert_intermediate_size", 1, 65536, s.FFN) != s.FFN && err.empty())
    err = p + ": shared_expert_intermediate_size differs from moe_intermediate_size (the kernels need them equal)";
  s.NKH = (int)num(m, "linear_num_key_heads", 1, 256);
  s.NVH = (int)num(m, "linear_num_value_heads", 1, 256);
  s.DK = (int)num(m, "linear_key_head_dim", 1, 1024);
  s.DV = (int)num(m, "linear_value_head_dim", 1, 1024);
  s.CONVK = (int)num(m, "linear_conv_kernel_dim", 1, 16);
  s.NQH = (int)num(m, "num_attention_heads", 1, 256);
  s.NKV = (int)num(m, "num_key_value_heads", 1, 256);
  s.HD = (int)num(m, "head_dim", 1, 1024);
  s.IH = (int)num(m, "indexer_n_heads", 1, 64);
  s.IHD = (int)num(m, "indexer_head_dim", 1, 1024);
  s.CR = (int)num(m, "indexer_compress_ratio", 1, 64);
  s.BUDGET = (int)num(m, "indexer_budget", 1, 1 << 20);
  if (num(m, "indexer_kv_heads", 1, 64, 1) != 1 && err.empty()) err = p + ": indexer_kv_heads must be 1";
  if (!text("output_gate_type").empty() && text("output_gate_type") != "sigmoid" && err.empty())
    err = p + ": output_gate_type " + text("output_gate_type") + " (the kernels implement sigmoid)";
  // rope: rope_parameters (transformers 5), else the older top-level fields
  const JV* rp = m.get("rope_parameters");
  if (!rp || rp->t != JV::OBJ) rp = &m;
  s.THETA = real(rp, "rope_theta", real(&m, "rope_theta", 0));
  const double prf = real(rp, "partial_rotary_factor", real(&m, "partial_rotary_factor", 1));
  if (err.empty() && !(s.THETA > 0)) err = p + ": no rope_theta";
  if (err.empty() && !(prf > 0 && prf <= 1 && s.HD * prf == (int)(s.HD * prf) && (int)(s.HD * prf) % 2 == 0))
    err = p + ": partial_rotary_factor " + std::to_string(prf) + " does not give a whole, even number of rotary dimensions";
  s.ROT = (int)(s.HD * prf);
  s.EPS = real(&m, "rms_norm_eps", 0);
  if (err.empty() && !(s.EPS > 0)) err = p + ": no rms_norm_eps";
  // the n-gram embedding (PLE): one layer, hashed as mlx-vlm's qwen4_exp does
  if (const JV* ids = m.get("ple_layer_ids"); err.empty()) {
    long long x = 0;
    if (!ids || ids->t != JV::ARR || ids->a.size() != 1 || !ids->a[0].is_int(1, s.NLAYER, &x))
      err = p + ": ple_layer_ids must list exactly one layer (1-based)";
    s.PLE_LAYER = (int)x - 1;
  }
  s.NGRAM = (int)num(m, "ngram_size", 2, 8);
  s.PLE_HEADS = (s.NGRAM - 1) * (int)num(m, "heads_per_ngram", 1, 64);
  s.PLE_CONVK = (int)num(m, "ple_conv_kernel_size", 1, 16);
  s.PLE_BASE = (uint64_t)num(m, "ngram_vocab_size_base", 2, 1LL << 40);
  s.PLE_SEED = (uint64_t)num(m, "seed", 0, LLONG_MAX, 1234);  // mlx-vlm's default
  if (num(m, "ple_embed_dim", 1, 1 << 20, s.HID) != s.HID && err.empty()) err = p + ": ple_embed_dim differs from hidden_size";
  // layer kinds: layer_types, else every full_attention_interval-th layer is an attention layer
  if (const JV* lt = m.get("layer_types"); err.empty() && lt && lt->t != JV::NUL) {
    if (lt->t != JV::ARR || (int)lt->a.size() != s.NLAYER) err = p + ": layer_types must have num_hidden_layers entries";
    for (size_t i = 0; err.empty() && i < lt->a.size(); ++i) {
      const JV& k = lt->a[i];
      if (k.t != JV::STR || (k.s != "linear_attention" && k.s != "full_attention"))
        err = p + ": layer_types[" + std::to_string(i) + "] is " + shown(&k) + " (linear_attention or full_attention)";
      s.linear.push_back(k.s == "linear_attention");
    }
  } else if (const long long fi = num(m, "full_attention_interval", 1, 1024, 0); err.empty() && fi > 0) {
    for (int i = 0; i < s.NLAYER; ++i) s.linear.push_back((i + 1) % fi != 0);
  }
  // end-of-sequence ids: every one listed (top level and text model) stops the CLI; the text model's first also pads
  // the n-gram hash
  for (const JV* v : {c.get("eos_token_id"), tc ? tc->get("eos_token_id") : nullptr}) {
    if (!err.empty() || !v || v->t == JV::NUL) continue;
    std::vector<const JV*> ids;
    if (v->t == JV::ARR) for (auto& y : v->a) ids.push_back(&y);
    else ids.push_back(v);
    for (const JV* y : ids) {
      long long x;
      if (!y->is_int(0, s.VOCAB - 1, &x)) { err = p + ": eos_token_id " + shown(y) + " is not a token id"; break; }
      if (std::find(s.stop_ids.begin(), s.stop_ids.end(), (int)x) == s.stop_ids.end()) s.stop_ids.push_back((int)x);
      if (v == m.get("eos_token_id") && y == ids[0]) s.TEXT_EOS = (int)x;
    }
  }
  if (err.empty() && s.stop_ids.empty()) err = p + ": no eos_token_id";
  if (err.empty() && !m.get("eos_token_id")) err = p + ": no eos_token_id for the text model";
  if (!err.empty()) return err;
  if (s.BUDGET % s.CR) return p + ": indexer_budget is not a multiple of indexer_compress_ratio";
  shape_derive(s);
  return "";
}

// "" if the kernels support shape s, else why not. The kernels take every field as a compile-time constant, but their
// thread layouts and per-lane arrays were written for Qwen4-35B-A3B's values; each check names the kernels that assume
// one (the same list is a static_assert in kernels.metal). Free today: the layer count and kinds, the vocabulary, the
// n-gram layer and hash, rope theta and the end-of-sequence ids.
std::string shape_unsupported(const Shape& s) {
  struct Need { bool ok; const char* what; };
  const Need need[] = {
      {s.HID == 2048 && s.NHC == 4, "hidden_size 2048 with hc_count 4 (ple_mix, ple_a_p, ple_b_p, mtp_in, hc_post)"},
      {s.LR == 256, "hc_lowrank 256 (hc_post)"},
      {s.NE == 256 && s.TOPK == 8, "num_experts 256, num_experts_per_tok 8 (route_tg, route1, route_p, struct Route)"},
      {s.FFN == 512, "moe_intermediate_size 512 (moe_down)"},
      {s.DK == 128 && s.DV == 128 && s.NVH % s.NKH == 0,
       "linear_key_head_dim and linear_value_head_dim 128, value heads a multiple of key heads (delta_step, gnorm)"},
      {s.CONVK == 4, "linear_conv_kernel_dim 4 (delta_in, dconv_p)"},
      {s.HD == 256 && s.NQH == 8 * s.NKV && s.NQH * s.HD == s.VALD,
       "head_dim 256, 8 query heads per KV head, query width equal to the delta value width (attn_decode, out_inject)"},
      {s.ROT == 64, "64 rotary dimensions (norm_rope)"},
      {s.IH == 4 && s.IHD == 128 && s.CR == 4 && s.BUDGET == 2048,
       "indexer_n_heads 4, indexer_head_dim 128, indexer_compress_ratio 4, indexer_budget 2048 (attn_prep, idx_score, idx_topk)"},
      {s.NGRAM == 3 && s.PLE_HEADS == 16 && s.PLE_CONVK == 4, "ngram_size 3, heads_per_ngram 8, ple_conv_kernel_size 4 (ple_embed, ple_mix)"},
      {s.HID / 4 <= SSQS, "hidden_size / 4 sum-of-squares partials per stream at most SSQS"},
      {s.EPS == 1e-6, "rms_norm_eps 1e-6 (the kernels' EPS)"},
  };
  for (const Need& n : need)
    if (!n.ok) return std::string("the kernels need ") + n.what + "; this engine runs the Qwen4-35B-A3B shapes only";
  return "";
}
// the shape fields that are kernel macros (kernels.metal), by name
void shape_macros(const Shape& s, NSMutableDictionary* m) {
  const std::pair<const char*, int> f[] = {
      {"HID", s.HID},     {"NHC", s.NHC},     {"HCD", s.HCD},   {"LR", s.LR},     {"PROJW", s.PROJW}, {"NE", s.NE},
      {"TOPK", s.TOPK},   {"FFN", s.FFN},     {"DK", s.DK},     {"DV", s.DV},     {"NKH", s.NKH},     {"NVH", s.NVH},
      {"KEYD", s.KEYD},   {"VALD", s.VALD},   {"CONVD", s.CONVD}, {"CONVK", s.CONVK}, {"NQH", s.NQH},   {"NKV", s.NKV},
      {"HD", s.HD},       {"QPD", s.QPD},     {"IH", s.IH},     {"IHD", s.IHD},   {"CR", s.CR},       {"BTOPK", s.BTOPK},
      {"BUDGET", s.BUDGET}};
  for (auto& kv : f) m[@(kv.first)] = @(kv.second);
}
