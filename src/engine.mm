// eryth: standalone Metal inference engine for Qwen4-35B-A3B (MLX affine 4/8-bit safetensors).
// Loads the mlx-community snapshot directly (mlx-lm or mlx-vlm key layout), runs the full forward
// (hyper-connections, gated delta net, QSA sparse attention, PLE n-gram embedding, MoE) with own
// command-buffer encoding: one compute encoder per pass, no CPU sync inside a pass.
#import <Foundation/Foundation.h>
#include <simd/simd.h>
#import <Metal/Metal.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <dirent.h>
#include <mach/mach_time.h>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <map>
#ifndef ERYTH_TILE
#define ERYTH_TILE 0  // TILE mode (QW_DX 0x1000000 / 0x2000000) and the certified head (--fast-head 2); both negative
#endif                // results kept for tree drafting (docs/design.md, fast exact mode). Build with -DERYTH_TILE=1.
#include <unordered_map>
#include <algorithm>
#include <thread>
#include <random>
#include <functional>
#include <poll.h>
#include <iostream>
#include <chrono>
#include <ctime>
#include <sys/resource.h>
#include <mach-o/dyld.h>
#include <IOKit/IOKitLib.h>
#include <climits>
#include <cfloat>

#include "kernels_src.h"  // generated: kernels_metal[] / kernels_metal_len

// ------------------------------------------------------------------ engine constants (not the model's)
static const int ROUTE_STRIDE = 1024;  // bytes per layer of the route buffer (struct Route is 808); MTP block last
static const int NTMAX = 8, NSLOT = NTMAX + 1;  // a smode-0 pass of NTMAX tokens writes NTMAX slots after cur
static const int SSQS = 512;  // floats per (token, stream) of the sum-of-squares partials of H (the kernels' SSQS)

// ------------------------------------------------------------------ the model's shapes
// Read from the model's config.json at load (load_shape). The upper-case fields are also macros of the kernels
// (kernels.metal) and go to the Metal compile under the same names, so every kernel loop bound and array size stays a
// compile-time constant, set by the model's config rather than by an edit.
struct Shape {
  // from config.json (the text model's fields: text_config in the mlx-vlm layout, the top level in mlx-lm's)
  int NLAYER = 0;         // num_hidden_layers
  int HID = 0;            // hidden_size
  int VOCAB = 0;          // vocab_size
  int NHC = 0, LR = 0;    // hc_count (hyper-connection streams of HID each), hc_lowrank (rank of their mixer)
  int NE = 0, TOPK = 0;   // num_experts, num_experts_per_tok
  int FFN = 0;            // moe_intermediate_size (the shared expert's is the same)
  int NKH = 0, NVH = 0;   // gated delta net: linear_num_key_heads, linear_num_value_heads
  int DK = 0, DV = 0;     // linear_key_head_dim, linear_value_head_dim
  int CONVK = 0;          // linear_conv_kernel_dim
  int NQH = 0, NKV = 0;   // attention: num_attention_heads, num_key_value_heads
  int HD = 0, ROT = 0;    // head_dim; rotary dimensions (head_dim * partial_rotary_factor)
  double THETA = 0;       // rope_theta
  double EPS = 0;         // rms_norm_eps
  int IH = 0, IHD = 0;    // sparse-attention indexer: indexer_n_heads, indexer_head_dim
  int CR = 0, BUDGET = 0; // indexer_compress_ratio (keys per block), indexer_budget (keys attended)
  int PLE_LAYER = 0;      // the n-gram embedding's layer (ple_layer_ids, 1-based there)
  int NGRAM = 0;          // ngram_size
  int PLE_HEADS = 0;      // n-gram heads: (ngram_size - 1) * heads_per_ngram
  int PLE_CONVK = 0;      // ple_conv_kernel_size
  uint64_t PLE_BASE = 0;  // ngram_vocab_size_base
  uint64_t PLE_SEED = 0;  // seed (the n-gram hash multipliers)
  int TEXT_EOS = 0;       // text_config.eos_token_id: also pads the n-gram hash
  std::vector<int> stop_ids;      // every eos_token_id listed: the CLI stops at them
  std::vector<bool> linear;       // layer_types: true for a gated-delta layer (checked against the tensors)
  // derived
  int HCD = 0;    // NHC * HID: the hyper-connection state of one token
  int PROJW = 0;  // LR + NHC: rows of a hyper-connection's down projection and its injection gates
  int KEYD = 0;   // NKH * DK
  int VALD = 0;   // NVH * DV
  int CONVD = 0;  // 2 * KEYD + VALD: the delta net's q, k and v rows
  int QPD = 0;    // 2 * NQH * HD: query and output gate
  int BTOPK = 0;  // BUDGET / CR: the blocks the indexer keeps
};

struct StepP { int pos0, nt, cur, smode, nslot, chain, maxctx, write_logits, commit_m, ntmax; };
struct MM4P { uint32_t rows[4]; uint32_t K; };
struct PleP {
  uint64_t mult[3]; uint64_t sizes[16]; uint64_t offs[16]; uint64_t total;
  uint32_t per_head, nshard, bits; int32_t eos;
};
struct PleTab { uint64_t w, s, b, rows; };

static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static void die(const char* fmt, ...) {
  va_list ap; va_start(ap, fmt); vfprintf(stderr, fmt, ap); va_end(ap); fputc('\n', stderr); exit(1);
}
// Waiting for the GPU (QW_SPIN, default 1): poll the command buffer's status, yielding, instead of sleeping in
// waitUntilCompleted. With a CPU core kept busy the GPU runs the same kernels faster (presumably the SoC keeps its
// fabric and memory clocks up; the decode kernels are mostly latency bound): on an M4 Max (2026-12-17) the 2K
// decode pass takes 6.70 ms of GPU time with the CPU asleep and 6.01 ms polling (docs/design.md).
// mometal (github.com/tinjakr/mometal) waits the same way. Costs one core while the GPU works. QW_SPIN=0: sleep
// (the old behavior); QW_SPIN=2: spin without the 50 ms cap.
static void gpu_wait(id<MTLCommandBuffer> cb) {
  static const int spin = getenv("QW_SPIN") ? atoi(getenv("QW_SPIN")) : 1;
  if (spin) {
    const double t0 = now_s();
    uint32_t n = 0;
    while (cb.status < MTLCommandBufferStatusCompleted) {
#if defined(__aarch64__)
      __builtin_arm_yield();
#endif
      if (spin == 1 && (++n & 1023) == 0 && now_s() - t0 > 0.05) break;  // long waits (prefill): sleep
    }
  }
  [cb waitUntilCompleted];
}

// ------------------------------------------------------------------ minimal JSON (safetensors header / config)
struct JV {
  enum T { NUL, NUM, STR, ARR, OBJ, BOOL } t = NUL;
  double n = 0; std::string s; std::vector<JV> a; std::vector<std::pair<std::string, JV>> o;  // NUM: s = its text
  const JV* get(const std::string& k) const { for (auto& p : o) if (p.first == k) return &p.second; return nullptr; }
  // an integer in [lo, hi] written without fraction or exponent
  bool is_int(long long lo, long long hi, long long* out) const {
    if (t != NUM || s.empty() || s.find_first_of(".eE") != std::string::npos) return false;
    errno = 0; char* end; long long x = strtoll(s.c_str(), &end, 10);
    if (errno || *end || x < lo || x > hi) return false;
    *out = x; return true;
  }
};
// Strict, bounded JSON reader: on any syntax error `bad` is set (and parsing stops); \uXXXX escapes (with surrogate
// pairs) become UTF-8.
struct JP {
  const char* p; const char* e;
  bool bad = false;
  int depth = 0;
  void fail() { bad = true; p = e; }
  void ws() { while (p < e && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) ++p; }
  bool lit(const char* w) { size_t n = strlen(w); if ((size_t)(e - p) >= n && !strncmp(p, w, n)) { p += n; return true; } return false; }
  unsigned hex4() {
    if (e - p < 4) { fail(); return 0; }
    unsigned u = 0;
    for (int i = 0; i < 4; ++i) {
      char c = *p++; u <<= 4;
      if (c >= '0' && c <= '9') u |= c - '0'; else if (c >= 'a' && c <= 'f') u |= c - 'a' + 10;
      else if (c >= 'A' && c <= 'F') u |= c - 'A' + 10; else { fail(); return 0; }
    }
    return u;
  }
  static void utf8(std::string& r, unsigned c) {
    if (c < 0x80) r += (char)c;
    else if (c < 0x800) { r += (char)(0xC0 | c >> 6); r += (char)(0x80 | (c & 63)); }
    else if (c < 0x10000) { r += (char)(0xE0 | c >> 12); r += (char)(0x80 | (c >> 6 & 63)); r += (char)(0x80 | (c & 63)); }
    else { r += (char)(0xF0 | c >> 18); r += (char)(0x80 | (c >> 12 & 63)); r += (char)(0x80 | (c >> 6 & 63)); r += (char)(0x80 | (c & 63)); }
  }
  std::string str() {
    std::string r;
    if (p >= e || *p != '"') { fail(); return r; }
    ++p;
    while (p < e && *p != '"') {
      if (*p != '\\') { if ((unsigned char)*p < 0x20) { fail(); return r; } r += *p++; continue; }
      if (++p >= e) { fail(); return r; }
      char c = *p++;
      if (c == 'n') r += '\n'; else if (c == 't') r += '\t'; else if (c == 'r') r += '\r'; else if (c == 'b') r += '\b';
      else if (c == 'f') r += '\f'; else if (c == '"' || c == '\\' || c == '/') r += c;
      else if (c == 'u') {
        unsigned u = hex4();
        if (u >= 0xD800 && u < 0xDC00 && e - p >= 6 && p[0] == '\\' && p[1] == 'u') {
          p += 2; unsigned lo = hex4();
          if (lo >= 0xDC00 && lo < 0xE000) u = 0x10000 + ((u - 0xD800) << 10) + (lo - 0xDC00); else { fail(); return r; }
        } else if (u >= 0xD800 && u < 0xE000) { fail(); return r; }
        if (bad) return r;
        utf8(r, u);
      } else { fail(); return r; }
    }
    if (p >= e) { fail(); return r; }
    ++p; return r;
  }
  JV val() {
    ws(); JV v;
    if (p >= e || ++depth > 64) { fail(); return v; }
    if (*p == '{') {
      v.t = JV::OBJ; ++p; ws();
      if (p < e && *p == '}') ++p;
      else while (!bad) {
        ws(); std::string k = str(); ws();
        if (p >= e || *p != ':') { fail(); break; }
        ++p; JV x = val(); v.o.emplace_back(k, std::move(x)); ws();
        if (p < e && *p == ',') { ++p; continue; }
        if (p < e && *p == '}') { ++p; break; }
        fail();
      }
    } else if (*p == '[') {
      v.t = JV::ARR; ++p; ws();
      if (p < e && *p == ']') ++p;
      else while (!bad) {
        v.a.push_back(val()); ws();
        if (p < e && *p == ',') { ++p; continue; }
        if (p < e && *p == ']') { ++p; break; }
        fail();
      }
    } else if (*p == '"') { v.t = JV::STR; v.s = str(); }
    else if (lit("true")) { v.t = JV::BOOL; v.n = 1; }
    else if (lit("false")) { v.t = JV::BOOL; }
    else if (lit("null")) {}
    else {
      const char* q = p;
      while (q < e && (isdigit((unsigned char)*q) || *q == '-' || *q == '+' || *q == '.' || *q == 'e' || *q == 'E')) ++q;
      std::string num(p, q);
      char* end; v.t = JV::NUM; v.n = strtod(num.c_str(), &end);
      if (num.empty() || *end || !std::isfinite(v.n)) fail();
      v.s = num; p = q;
    }
    --depth;
    return v;
  }
  // a whole document: one value and nothing but whitespace after it
  JV doc() { JV v = val(); ws(); if (p != e) fail(); return v; }
};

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
static Shape builtin_shape() {
  Shape s;
  s.NLAYER = 40; s.HID = 2048; s.VOCAB = 248320; s.NHC = 4; s.LR = 256; s.NE = 256; s.TOPK = 8; s.FFN = 512;
  s.NKH = 16; s.NVH = 32; s.DK = 128; s.DV = 128; s.CONVK = 4; s.NQH = 16; s.NKV = 2; s.HD = 256; s.ROT = 64;
  s.THETA = 1e7; s.EPS = 1e-6; s.IH = 4; s.IHD = 128; s.CR = 4; s.BUDGET = 2048;
  shape_derive(s);
  return s;
}
// Reads the model's shapes from DIR/config.json into s (the fields of struct Shape). "" on success, else what is wrong.
// Whether the kernels support those shapes is shape_unsupported's question.
static std::string load_shape(const std::string& dir, Shape& s) {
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
static std::string shape_unsupported(const Shape& s) {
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
static void shape_macros(const Shape& s, NSMutableDictionary* m) {
  const std::pair<const char*, int> f[] = {
      {"HID", s.HID},     {"NHC", s.NHC},     {"HCD", s.HCD},   {"LR", s.LR},     {"PROJW", s.PROJW}, {"NE", s.NE},
      {"TOPK", s.TOPK},   {"FFN", s.FFN},     {"DK", s.DK},     {"DV", s.DV},     {"NKH", s.NKH},     {"NVH", s.NVH},
      {"KEYD", s.KEYD},   {"VALD", s.VALD},   {"CONVD", s.CONVD}, {"CONVK", s.CONVK}, {"NQH", s.NQH},   {"NKV", s.NKV},
      {"HD", s.HD},       {"QPD", s.QPD},     {"IH", s.IH},     {"IHD", s.IHD},   {"CR", s.CR},       {"BTOPK", s.BTOPK},
      {"BUDGET", s.BUDGET}};
  for (auto& kv : f) m[@(kv.first)] = @(kv.second);
}

// ------------------------------------------------------------------ safetensors store
struct Tensor { int file; size_t off; size_t nbytes; std::string dtype; std::vector<int64_t> shape; };
// weight, scales and biases: in one file usually, but a shard boundary may separate them (mlx-vlm 8-bit)
struct QMat { id<MTLBuffer> buf, sbuf, bbuf; size_t w = 0, s = 0, b = 0; int rows = 0, K = 0, bits = 0; };

struct Store {
  std::vector<std::string> paths;
  std::vector<uint8_t*> maps;
  std::vector<size_t> sizes, bdelta;
  std::vector<bool> copied;
  std::vector<id<MTLBuffer>> bufs;
  std::map<std::string, Tensor> t;
  void open(const std::string& dir, id<MTLDevice> dev) {
    DIR* d = opendir(dir.c_str());
    if (!d) die("cannot open %s", dir.c_str());
    std::vector<std::string> names;
    while (dirent* e = readdir(d)) {
      std::string n = e->d_name;
      if (n.size() > 12 && n.substr(n.size() - 12) == ".safetensors") names.push_back(n);
    }
    closedir(d);
    std::sort(names.begin(), names.end());
    for (auto& n : names) add_file(dir + "/" + n, dev);
    if (maps.empty()) die("no safetensors in %s", dir.c_str());
  }
  // map one safetensors file and index its tensors (names must not clash with the files already open)
  void add_file(const std::string& path, id<MTLDevice> dev) {
    size_t pg = getpagesize();
    int fd = ::open(path.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC);  // O_NONBLOCK: a FIFO must not hang the open
    if (fd < 0) die("cannot open %s: %s", path.c_str(), strerror(errno));
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) die("%s: not a regular file", path.c_str());
    uint64_t hl0 = 0;
    if (st.st_size < 8 || pread(fd, &hl0, 8, 0) != 8) die("%s: too short for a safetensors file", path.c_str());
    check_header_len(path, hl0, (uint64_t)st.st_size);
    // tensors are addressed with 4-byte loads on the GPU; data must start 16-aligned in the buffer.
    size_t delta = (16 - (8 + hl0) % 16) % 16;
    int fi = (int)maps.size();
    paths.push_back(path); sizes.push_back(st.st_size); bdelta.push_back(delta);
    id<MTLBuffer> b;
    uint8_t* m;
    if (delta == 0) {
      size_t len = ((size_t)st.st_size + pg - 1) / pg * pg;
      m = (uint8_t*)mmap(nullptr, len, PROT_READ, MAP_SHARED, fd, 0);
      if (m == MAP_FAILED) die("mmap failed %s", path.c_str());
      // the mapping lives as long as the buffer (the drafter's file is dropped once its weights are quantized)
      b = [dev newBufferWithBytesNoCopy:m length:len options:MTLResourceStorageModeShared
                            deallocator:^(void* p, NSUInteger n) { munmap(p, n); }];
      copied.push_back(false);
    } else {
      // misaligned header (not padded to 16): copy the file into a shifted GPU buffer, bypassing the page cache
      b = [dev newBufferWithLength:(size_t)st.st_size + 16 options:MTLResourceStorageModeShared];
      if (!b) die("alloc %lld for %s failed", (long long)st.st_size, path.c_str());
      m = (uint8_t*)b.contents + delta;
      fcntl(fd, F_NOCACHE, 1);
      const int NTH = 8;
      size_t chunk = ((size_t)st.st_size + NTH - 1) / NTH;
      std::vector<std::thread> th;
      for (int k = 0; k < NTH; ++k)
        th.emplace_back([&, k]() {
          size_t o = k * chunk, end = std::min((size_t)st.st_size, o + chunk);
          while (o < end) {
            ssize_t r = pread(fd, m + o, std::min<size_t>(end - o, 64 << 20), o);
            if (r <= 0) die("read failed %s", path.c_str());
            o += r;
          }
        });
      for (auto& t : th) t.join();
      copied.push_back(true);
    }
    ::close(fd);
    if (!b) die("buffer failed for %s", path.c_str());
    maps.push_back(m);
    bufs.push_back(b);
    index(path, m, (uint64_t)st.st_size, hl0, fi);
  }
  // the limit of the safetensors format's own reader
  static constexpr uint64_t MAX_HEADER = 100000000;
  static void check_header_len(const std::string& path, uint64_t hl, uint64_t size) {
    if (size < 8 || hl > size - 8) die("%s: header length %llu beyond the file", path.c_str(), (unsigned long long)hl);
    if (hl > MAX_HEADER) die("%s: header length %llu (at most %llu)", path.c_str(), (unsigned long long)hl, (unsigned long long)MAX_HEADER);
  }
  static int elem_size(const std::string& t) {  // bytes per element, 0: not a dtype we know
    if (t == "BOOL" || t == "U8" || t == "I8" || t == "F8_E4M3" || t == "F8_E5M2") return 1;
    if (t == "BF16" || t == "F16" || t == "I16" || t == "U16") return 2;
    if (t == "U32" || t == "F32" || t == "I32") return 4;
    if (t == "I64" || t == "U64" || t == "F64" || t == "C64") return 8;
    return 0;
  }
  // index the tensors of file fi, whose size bytes are at m. Everything in the header is checked: each tensor's bytes
  // lie inside the file and are exactly its shape times its element size (no product may overflow).
  void index(const std::string& path, const uint8_t* m, uint64_t size, uint64_t hl0, int fi) {
    uint64_t hl; memcpy(&hl, m, 8);
    if (hl != hl0) die("%s: changed while it was read", path.c_str());
    check_header_len(path, hl, size);
    JP jp{(const char*)m + 8, (const char*)m + 8 + hl};
    JV h = jp.doc();
    if (jp.bad || h.t != JV::OBJ) die("%s: malformed safetensors header", path.c_str());
    const uint64_t data = size - 8 - hl;  // bytes after the header
    for (auto& kv : h.o) {
      if (kv.first == "__metadata__") continue;
      const char* fn = path.c_str(); const char* tn = kv.first.c_str();
      const JV* dt = kv.second.get("dtype"); const JV* sh = kv.second.get("shape"); const JV* of = kv.second.get("data_offsets");
      if (!dt || dt->t != JV::STR || !sh || sh->t != JV::ARR || !of || of->t != JV::ARR || of->a.size() != 2)
        die("%s: tensor %s: bad header entry", fn, tn);
      Tensor x; x.file = fi; x.dtype = dt->s;
      const int esz = elem_size(x.dtype);
      if (!esz) die("%s: tensor %s: unknown dtype %s", fn, tn, x.dtype.c_str());
      if (sh->a.size() > 8) die("%s: tensor %s: %zu dimensions", fn, tn, sh->a.size());
      uint64_t bytes = (uint64_t)esz;
      for (auto& s : sh->a) {
        long long d;
        if (!s.is_int(0, 1LL << 40, &d)) die("%s: tensor %s: bad shape", fn, tn);
        x.shape.push_back(d);
        if (__builtin_mul_overflow(bytes, (uint64_t)d, &bytes)) die("%s: tensor %s: shape overflows", fn, tn);
      }
      long long o0 = 0, o1 = 0;
      if (!of->a[0].is_int(0, (long long)data, &o0) || !of->a[1].is_int(o0, (long long)data, &o1))
        die("%s: tensor %s: data offsets outside the file", fn, tn);
      x.off = 8 + hl + (size_t)o0; x.nbytes = (size_t)(o1 - o0);
      if (bytes != x.nbytes) die("%s: tensor %s: %llu bytes for its shape, header says %zu", fn, tn, (unsigned long long)bytes, x.nbytes);
      if (t.count(kv.first)) die("tensor %s appears twice (%s)", tn, fn);
      t[kv.first] = x;
    }
  }
  bool has(const std::string& n) const { return t.count(n) > 0; }
  const Tensor& get(const std::string& n) const {
    auto it = t.find(n);
    if (it == t.end()) die("missing tensor %s", n.c_str());
    return it->second;
  }
  const uint8_t* ptr(const Tensor& x) const { return maps[x.file] + x.off; }
  QMat q(const std::string& base) const {
    const Tensor& w = get(base + ".weight");
    const Tensor& s = get(base + ".scales");
    const Tensor& b = get(base + ".biases");
    if (w.dtype != "U32") die("%s.weight is %s, expected U32", base.c_str(), w.dtype.c_str());
    if (s.dtype != "BF16" || b.dtype != "BF16") die("%s: scales/biases are %s/%s, expected BF16", base.c_str(), s.dtype.c_str(), b.dtype.c_str());
    // affine quantization, groups of 64: w [..., K*bits/32], scales = biases [..., K/64]
    if (w.shape.empty() || s.shape != b.shape || s.shape.size() != w.shape.size() ||
        !std::equal(w.shape.begin(), w.shape.end() - 1, s.shape.begin()) || s.shape.back() <= 0)
      die("%s: weight/scales/biases shapes do not match", base.c_str());
    QMat m; m.buf = bufs[w.file]; m.sbuf = bufs[s.file]; m.bbuf = bufs[b.file];
    m.w = w.off + bdelta[w.file]; m.s = s.off + bdelta[s.file]; m.b = b.off + bdelta[b.file];
    int64_t rows = 1;  // dimensions and products are bounded (Store::index): a zero or an overflow is refused here
    for (size_t i = 0; i + 1 < w.shape.size(); ++i)
      if (__builtin_mul_overflow(rows, w.shape[i], &rows)) die("%s: bad row count", base.c_str());
    if (rows <= 0 || rows > INT32_MAX) die("%s: bad row count", base.c_str());
    if (s.shape.back() > INT32_MAX / 64 || w.shape.back() <= 0 || w.shape.back() > INT32_MAX)
      die("%s: bad row width (weight %lld, scales %lld)", base.c_str(), (long long)w.shape.back(), (long long)s.shape.back());
    m.rows = (int)rows;
    m.K = (int)(s.shape.back() * 64);
    if ((w.shape.back() * 32) % m.K) die("%s: weight width %lld is not a whole bit width of K %d", base.c_str(), (long long)w.shape.back(), m.K);
    m.bits = (int)(w.shape.back() * 32 / m.K);
    if (m.bits != 4 && m.bits != 8) die("%s: %d-bit weights (4 or 8 supported)", base.c_str(), m.bits);
    if (m.w % 4 || m.s % 2 || m.b % 2) die("misaligned tensor %s", base.c_str());
    // 4 bytes is all the kernels need: they load 16 4-bit or 8-bit values as packed_uint2/packed_uint4 (ldw, ldq in
    // kernels.metal), because mlx-community files place many tensors at 4 mod 8/16
    return m;
  }
  // q() of a matrix whose size the kernels fix
  QMat q(const std::string& base, int rows, int K) const {
    QMat m = q(base);
    if (m.rows != rows || m.K != K) die("%s is %dx%d, expected %dx%d", base.c_str(), m.rows, m.K, rows, K);
    return m;
  }
  // a BF16 or F32 tensor as floats; count: the number of elements the kernels read (0: any)
  std::vector<float> f32(const std::string& n, size_t count) const {
    std::vector<float> r = f32(n);
    if (count && r.size() != count) die("%s has %zu elements, expected %zu", n.c_str(), r.size(), count);
    return r;
  }
  std::vector<float> f32(const std::string& n) const {
    const Tensor& x = get(n);
    std::vector<float> r;
    const uint8_t* p = ptr(x);
    if (x.dtype == "BF16") {
      size_t cnt = x.nbytes / 2; r.resize(cnt);
      for (size_t i = 0; i < cnt; ++i) { uint16_t h; memcpy(&h, p + 2 * i, 2); uint32_t u = (uint32_t)h << 16; memcpy(&r[i], &u, 4); }
    } else if (x.dtype == "F32") {
      r.resize(x.nbytes / 4); memcpy(r.data(), p, r.size() * 4);
    } else die("unsupported dtype %s for %s", x.dtype.c_str(), n.c_str());
    return r;
  }
};

static QMat rows_view(const QMat& m, int r0, int nr) {
  QMat v = m;
  size_t rowbytes = (size_t)m.K * m.bits / 8, G = m.K / 64;
  v.w += r0 * rowbytes; v.s += r0 * G * 2; v.b += r0 * G * 2; v.rows = nr;
  return v;
}

// ------------------------------------------------------------------ PLE constants (n-gram hashing)
static uint64_t splitmix64(uint64_t v) {
  v += 0x9E3779B97F4A7C15ull;
  v = (v ^ (v >> 30)) * 0xBF58476D1CE4E5B9ull;
  v = (v ^ (v >> 27)) * 0x94D049BB133111EBull;
  return v ^ (v >> 31);
}
static bool is_prime(uint64_t v) {
  if (v < 2) return false;
  if (v % 2 == 0) return v == 2;
  for (uint64_t d = 3; d * d <= v; d += 2) if (v % d == 0) return false;
  return true;
}

static int draft_lookup(const std::vector<int>& h, int k, int* out) {
  int n = (int)h.size();
  for (int g = 3; g >= 2; --g) {
    if (n < g + 1) continue;
    for (int j = n - g - 1; j >= 0; --j) {
      bool ok = true;
      for (int q = 0; q < g; ++q) if (h[j + q] != h[n - g + q]) { ok = false; break; }
      if (!ok) continue;
      int c = 0;
      for (int q = j + g; q < n && c < k; ++q) out[c++] = h[q];
      if (c > 0) return c;
    }
  }
  return 0;
}

// ------------------------------------------------------------------ engine
struct Layer {
  bool linear;
  QMat hcA_down, hcA_inj, hcA_up, hcM_down, hcM_inj, hcM_up;
  size_t hcA_norm, hcM_norm;  // offsets (floats) into small buffer
  // delta
  QMat qkv, z, b, a, out;
  size_t d_normw, d_convw, d_A, d_dt;
  int lin_idx = -1;
  // attention
  QMat q, k, v, idx, o;
  size_t qn, kn, iqn, ikn;
  int att_idx = -1;
  // moe
  bool router_dense;
  id<MTLBuffer> rd_buf; size_t rd_off = 0;
  QMat router_q, sgate, eg, eu, ed, sg_, su, sd;
};

struct Engine {
  Shape S;  // the model's shapes (config.json), set in init before any weight is read
  id<MTLDevice> dev; id<MTLCommandQueue> queue; id<MTLLibrary> lib;
  Store st;
  bool vlm = false;  // mlx-vlm key layout
  std::string pre;   // "model." or "language_model.model."
  int bits = 4, nsg = 2, maxctx = 32768;
  std::vector<Layer> L;
  QMat embed, lmhead, mix_down, mix_up; size_t mix_norm = 0;
  // PLE
  QMat ple_key, ple_val; size_t ple_mk, ple_mq, ple_mc, ple_cw; PleP pleP{}; id<MTLBuffer> pleTabs;
  // buffers
  uint32_t ssq_np = 0;
  bool nossq = getenv("QW_NOSSQ") != nullptr;  // partial count of the sum-of-squares of H published by the last kernel that wrote H
  id<MTLBuffer> ssq, rdone, fcnt;
  int gusg = getenv("QW_GUSG") ? atoi(getenv("QW_GUSG")) : 4;
  int mdsg = getenv("QW_MDSG") ? atoi(getenv("QW_MDSG")) : 8;
  int hsplit = getenv("QW_HSPLIT") ? atoi(getenv("QW_HSPLIT")) : 4;
  int gur = getenv("QW_GUR") ? atoi(getenv("QW_GUR")) : 2;  // rows per simdgroup in moe_gate_up (GUR in kernels.metal)
  int dx = getenv("QW_DX") ? (int)strtol(getenv("QW_DX"), nullptr, 0) : 0x721301;  // decode kernel variants (DX in kernels.metal)
  // prefill matmuls on the GPU's neural accelerators (Metal 4 tensor ops): -1 auto (M5 and later, macOS 26.2+),
  // 0 off (--no-nax or QW_NAX=0: the simdgroup-matrix kernels), 1 forced (QW_NAX=1, for testing other GPUs)
  int nax_req = -1; bool nax = false; std::string gpu_arch;
  int nbk = getenv("QW_NBK") ? atoi(getenv("QW_NBK")) : 32;  // K step of the tensor-op tiles
  int qbk = getenv("QW_QBK") ? atoi(getenv("QW_QBK")) : 32;  // K step of the simdgroup-matrix prefill tiles
  id<MTLBuffer> small, H, proj, hcx, rinv, mixed, conv_out, zb, ba, yb, gx, dconv, dpend, dstate, logits_r, hout, route;
  id<MTLBuffer> qraw, kraw, vraw, iraw, Qb, IQ, Ob, ML, attn_x, scores, sel, emb, pk, pv, pconv, ppend, fx, part, amax, logits, tok_in, hist, invf;
  std::vector<id<MTLBuffer>> Kc, Vc, IK, BK;
  std::map<std::string, id<MTLComputePipelineState>> P;
  int nlin = 0, natt = 0;
  int cur = 0;            // delta-state slot holding the current state
  int pending_commit = 0; // tokens of the last pass not yet folded into conv states
  int lm_ntg = 0;
  bool dump_layers = false; id<MTLBuffer> dumpbuf;
  // QW_DUMP2=file: H of the last prompt token after each half layer (both prefill paths), for path comparisons
  id<MTLBuffer> dump2;
  void dump_h(id<MTLBuffer> src, size_t off, int idx) {
    if (!dump2 || profile) return;
    [enc endEncoding];
    id<MTLBlitCommandEncoder> bl = [pcb blitCommandEncoder];
    [bl copyFromBuffer:src sourceOffset:off toBuffer:dump2 destinationOffset:(size_t)idx * S.HCD * 2 size:S.HCD * 2];
    [bl endEncoding];
    enc = [pcb computeCommandEncoder];
    [enc useResources:st.bufs.data() count:st.bufs.size() usage:MTLResourceUsageRead];
  }
  // --probe L: H of every token before layer L, after its attention half, and after it ([3][ctx][8192] bf16)
  int probe_layer = -1, probe_cap = 0; id<MTLBuffer> probebuf;
  void snap(int which) {
    if (profile || probe_layer < 0 || sp.pos0 + nt > probe_cap) return;
    [enc endEncoding];
    id<MTLBlitCommandEncoder> bl = [pcb blitCommandEncoder];
    [bl copyFromBuffer:H sourceOffset:0 toBuffer:probebuf
          destinationOffset:((size_t)which * probe_cap + sp.pos0) * S.HCD * 2 size:(size_t)nt * S.HCD * 2];
    [bl endEncoding];
    enc = [pcb computeCommandEncoder];
    [enc useResources:st.bufs.data() count:st.bufs.size() usage:MTLResourceUsageRead];
  }
  std::vector<float> smallv;

  size_t put(const std::vector<float>& v) { size_t o = smallv.size(); smallv.insert(smallv.end(), v.begin(), v.end()); while (smallv.size() % 4) smallv.push_back(0); return o; }
  // Qwen4ExpRMSNorm weights: mlx-lm layout stores the multiplier (1 + w); mlx-vlm layout and the MTP file store w.
  std::vector<float> norm_mult(const std::string& n, size_t count, bool zero_centered) {
    std::vector<float> w = st.f32(n, count);
    if (zero_centered && (vlm || n.compare(0, 4, "mtp.") == 0)) for (auto& x : w) x = 1.f + x;
    return w;
  }
  // QW_MAXTG=1 (experiment, off by default): the decode kernels' pipelines are built on first use, each for the
  // threadgroup size it is always dispatched with (maxTotalThreadsPerThreadgroup), instead of all at init. Same code,
  // same arithmetic (outputs bit-identical). On an M4 Max (2026-12-17) 2K decode is
  // ~0.1 ms per token faster this way, but only when built on first use: the same pipelines built at init (in parallel
  // or serially, in dispatch order, before or after alloc) gain nothing, and the cause is not understood. The first
  // request pays the pipeline builds. A dispatch with a larger threadgroup than its pipeline allows stops in dispatch().
  int decode_tg(const std::string& name) const {
    static const bool on = getenv("QW_MAXTG") && atoi(getenv("QW_MAXTG")) != 0;
    if (!on) return 0;
    const std::pair<const char*, int> tab[] = {
        {"hc_pre", 128 * hsplit}, {"hc_post", 128}, {"mm4", 32 * nsg}, {"out_inject_", 128}, {"delta_in", 32 * nsg},
        {"delta_step", 256}, {"gnorm", 256}, {"attn_prep", 32}, {"idx_score", 256}, {"attn_decode", 256},
        {"attn_combine", 256}, {"router_", 32 * nsg}, {"moe_gate_up", 32 * gusg}, {"moe_down", 32 * mdsg},
        {"lm_head", 32 * nsg}, {"ple_embed", 32}, {"mtp_fuse", 32 * nsg}, {"commit", 256}, {"embed", 256}};
    for (const auto& t : tab) if (name.compare(0, strlen(t.first), t.first) == 0) return t.second;
    return 0;
  }
  id<MTLComputePipelineState> make_pso(id<MTLFunction> f, const std::string& name, NSError** err) {
    const int tg = decode_tg(name);
    if (tg <= 0) return [dev newComputePipelineStateWithFunction:f error:err];
    MTLComputePipelineDescriptor* d = [MTLComputePipelineDescriptor new];
    d.computeFunction = f;
    d.maxTotalThreadsPerThreadgroup = tg;
    return [dev newComputePipelineStateWithDescriptor:d options:MTLPipelineOptionNone reflection:nil error:err];
  }
  id<MTLComputePipelineState> pso(const std::string& name) {
    auto it = P.find(name);
    if (it != P.end()) return it->second;
    NSError* err = nil;
    id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithUTF8String:name.c_str()]];
    if (!f) die("no kernel %s", name.c_str());
    id<MTLComputePipelineState> p = make_pso(f, name, &err);
    if (!p) die("pipeline %s: %s", name.c_str(), err.localizedDescription.UTF8String);
    P[name] = p;
    return p;
  }
  id<MTLBuffer> mk(size_t bytes, bool shared = false) {
    id<MTLBuffer> b = [dev newBufferWithLength:std::max<size_t>(bytes, 16)
                                       options:shared ? MTLResourceStorageModeShared : MTLResourceStorageModePrivate];
    if (!b) die("alloc %zu failed", bytes);
    return b;
  }
  // Wait for a command buffer and stop the engine if the GPU did not complete it: state it was mutating (KV, delta
  // states, snapshot copies) is then unknown, so nothing may be published from it. The server restarts the engine.
  static void wait_ok(id<MTLCommandBuffer> cb, const char* what) {
    gpu_wait(cb);
    if (cb.status != MTLCommandBufferStatusCompleted || cb.error)
      die("%s: GPU command buffer failed (status %d): %s", what, (int)cb.status,
          cb.error ? cb.error.localizedDescription.UTF8String : "no error object");
  }

  // KV cache: 16 = bf16 (default, the reference numerics); 8 = q8_0 rows (HD int8 + HD/32 fp16 scales per position
  // and KV head). With kv 8 the indexer block keys are q8_0 too unless QW_BK8=0.
  int kvbits = 16;
  bool bk8 = false;
  int kspl = 64, NSPLIT = 0;  // attention keys per split (QW_KS) and splits per head
  size_t krow = 0, bkrow = 0;  // bytes per K/V row (one position, one KV head) and per BK block
  size_t kv_bytes_per_token() const { return (size_t)natt * (4 * krow + S.IHD * 2 + bkrow / S.CR); }
  void init(const std::string& dir, int nsg_override, int ctx) {
    if (kvbits != 8 && kvbits != 16) die("--kv must be 8 or 16");
    bk8 = kvbits == 8 && !(getenv("QW_BK8") && atoi(getenv("QW_BK8")) == 0);
    if (getenv("QW_KS")) kspl = atoi(getenv("QW_KS"));
    // tuning overrides: only geometries the kernels support (others divide by zero, skip work or overflow arrays)
    auto pow2 = [](int v, int lo, int hi) { return v >= lo && v <= hi && (v & (v - 1)) == 0; };
    if (!pow2(kspl, 16, 1024)) die("QW_KS must be a power of two in [16, 1024]");
    if (hsplit != 1 && hsplit != 2 && hsplit != 4) die("QW_HSPLIT must be 1, 2 or 4");
    if (!pow2(gusg, 1, 8)) die("QW_GUSG must be 1, 2, 4 or 8");
    if (!pow2(gur, 1, 4)) die("QW_GUR must be 1, 2 or 4");
    if (mdsg < 1 || mdsg > 32) die("QW_MDSG must be in [1, 32]");
    if (CMAX < 1 || CMAX > 4096) die("QW_CMAX must be in [1, 4096] (the batched kernels are compiled for 4096 tokens)");
    if (PMIN < 1) die("QW_PMIN must be >= 1");
    if (qbk != 32 && qbk != 64) die("QW_QBK must be 32 or 64");
    // these become array sizes, loop steps and divisors in the kernels
    auto knob = [](const char* k, int dflt) { const char* v = getenv(k); return v ? atoi(v) : dflt; };
    if (!pow2(knob("QW_MVTK", 4), 1, 8)) die("QW_MVTK must be 1, 2, 4 or 8");
    if (!pow2(knob("QW_MVTU", 4), 1, 16)) die("QW_MVTU must be a power of two in [1, 16]");
    if (!pow2(tlb, 1, 4)) die("QW_TLB must be 1, 2 or 4");
    if (!pow2(knob("QW_TLU", 2), 1, 16)) die("QW_TLU must be a power of two in [1, 16]");
    if (knob("QW_TLT", 0) < 0 || knob("QW_TLT", 0) > 2) die("QW_TLT must be 0, 1 or 2");
    if (df_vocab < 16) die("QW_DFVOCAB must be at least 16");  // the selector takes each slot's top 16
    if (ecap < 0 || ecap > 1000) die("QW_ECAP / --fast-ecap must be in [0, 1000]");
    if (nsg_override < 0 || nsg_override > 8 || (nsg_override & (nsg_override - 1))) die("--nsg must be 1, 2, 4 or 8");
    if (const std::string err = load_shape(dir, S); !err.empty()) die("%s", err.c_str());
    if (const std::string err = shape_unsupported(S); !err.empty()) die("%s/config.json: %s", dir.c_str(), err.c_str());
    krow = kvbits == 8 ? S.HD + S.HD / 16 : S.HD * 2;
    NSPLIT = (S.BUDGET + S.CR + kspl - 1) / kspl;
    bkrow = bk8 ? S.IHD + S.IHD / 16 : S.IHD * 2;
    dev = MTLCreateSystemDefaultDevice();
    if (!dev) die("no Metal device");
    queue = [dev newCommandQueue];
    if (!queue) die("no Metal command queue");
    maxctx = ctx;
    std::string name = dev.name.UTF8String;
    // per-machine defaults (override with --nsg)
    nsg = 2;
    if (name.find("Max") != std::string::npos || name.find("Ultra") != std::string::npos) nsg = 4;
    if (nsg_override > 0) nsg = nsg_override;
    // same test as MLX's is_nax_available(): architecture generation 17+ (18+ on phones), macOS 26.2+
    gpu_arch = dev.architecture.name.UTF8String;  // e.g. applegpu_g17s
    bool nax_hw = false;
    if (@available(macOS 26.2, *)) {
      size_t n = gpu_arch.size();
      if (n >= 3 && isdigit(gpu_arch[n - 3]) && isdigit(gpu_arch[n - 2]))
        nax_hw = (gpu_arch[n - 3] - '0') * 10 + (gpu_arch[n - 2] - '0') >= (gpu_arch[n - 1] == 'p' ? 18 : 17);
    }
    if (getenv("QW_NAX")) nax_req = atoi(getenv("QW_NAX"));
    nax = nax_req == 1 || (nax_req < 0 && nax_hw);
    if (nax && (nbk != 32 && nbk != 64)) die("QW_NBK must be 32 or 64");
    if (nax && !getenv("QW_CMAX")) CMAX = 4096;  // tensor-op matmuls: 4096-token chunks prefill 3-4% faster (M5 Max)
    double t0 = now_s();
    st.open(dir, dev);
    // tensors of a layer past the last one: a deeper model of the same width, which would load and run 40 layers
    const std::string extra = (st.has("language_model.model.embed_tokens.weight") ? "language_model.model.layers." : "model.layers.") +
                              std::to_string(S.NLAYER) + ".";
    auto ex = st.t.lower_bound(extra);
    if (ex != st.t.end() && ex->first.compare(0, extra.size(), extra) == 0)
      die("%s: tensor %s, but this engine is built for %d layers", dir.c_str(), ex->first.c_str(), S.NLAYER);
    if (!mtp_path.empty()) st.add_file(mtp_path, dev);
    vlm = st.has("language_model.model.embed_tokens.weight");
    pre = vlm ? "language_model.model." : "model.";
    embed = st.q(pre + "embed_tokens", S.VOCAB, S.HID);
    bits = embed.bits;
    fprintf(stderr, "[eryth] device %s, %s layout, %d-bit, nsg %d, %zu files\n", name.c_str(), vlm ? "mlx-vlm" : "mlx-lm",
            bits, nsg, st.maps.size());
    build_model();
    compile();
    if (maxctx <= 0) {
      // auto: the native 1M context, capped by what fits in the GPU working set next to the weights
      size_t per = kv_bytes_per_token() + NTMAX * 4 + 8;  // KV + indexer keys, scores row, token history
      double ws = dev.recommendedMaxWorkingSetSize, used = dev.currentAllocatedSize;
      double reserve = 4.0e9;  // activations, snapshots, logits
      long fit = (long)((ws - used - reserve) / per);
      maxctx = (int)std::max(4096L, std::min(1048576L, fit) / 1024 * 1024);
      fprintf(stderr, "[eryth] ctx auto: working set %.1f GB, weights %.1f GB, kv %d-bit, %zu B/token -> ctx %d\n",
              ws / 1e9, used / 1e9, kvbits, per, maxctx);
    }
    alloc();
    fprintf(stderr, "[eryth] init %.2fs\n", now_s() - t0);
  }

  // A weight matrix of the model or the MTP head. The kernels are compiled for its size and for the model's bit width
  // (that of embed_tokens), so anything else in the files would be read out of bounds or as noise.
  QMat mat(const std::string& n, int rows, int K) const {
    QMat m = st.q(n, rows, K);
    if (m.bits != bits) die("%s is %d-bit, the model %d-bit: mixed bit widths are not supported", n.c_str(), m.bits, bits);
    return m;
  }
  void hc_mats(const std::string& p, QMat& down, QMat& inj, QMat& up, size_t& norm) {
    const bool own_inj = st.has(p + ".block_inject_weight.weight");
    const int dr = st.q(p + ".input_mix_weight_down").rows;
    QMat d = mat(p + ".input_mix_weight_down", !own_inj && dr == S.LR + S.NHC ? S.LR + S.NHC : S.LR, S.HCD);
    if (own_inj) { down = d; inj = mat(p + ".block_inject_weight", S.NHC, S.HCD); }
    else if (d.rows == S.LR + S.NHC) { down = rows_view(d, 0, S.LR); inj = rows_view(d, S.LR, S.NHC); }
    else { down = d; inj = d; inj.rows = 0; }
    up = mat(p + ".input_mix_weight_up", S.HCD, S.LR);
    norm = put(norm_mult(p + ".hc_norm.weight", S.HCD, true));
  }

  // ------------------------------------------------------------ DFlash 2 block drafter (optional, --dflash DIR)
  // RadixArk/Qwen4-35B-A3B-Dflash2: 5 layers that draft a block of up to 7 tokens in one pass from the anchor token and
  // the features of 5 tapped target layers. Its linears are quantized here to the model's bit width (affine, g64), so
  // the drafter runs on the decode matvecs; the target's verify pass decides every emitted token.
  struct DFLayer { QMat q, k, v, o, gate, up, down, akp, mkp; size_t in_norm = 0, post_norm = 0, qn = 0, kn = 0, abase = 0, mbase = 0; };
  std::string df_path;
  bool has_df = false;
  int df_B = 8, df_W = 2048, df_mask = 248077, df_ntap = 5, df_tapmode = 0;
  std::vector<int> df_taps;
  std::vector<int> df_slot_of;  // capture slot by target layer index at which the tap is read, -1 if none
  float df_eps = 1e-6f, df_theta = 1e7f;
  QMat df_fc, df_selp;           // df_selp: candidate_selector.hidden_projection [256, 2048]
  size_t df_hnorm = 0, df_fnorm = 0, df_invf = 0;
  bool df_has_sel = false, df_sel_cfg = false;  // the file has the selector; its config is the supported one
  int df_bits = 8;               // drafter linears: the model's bits, or 4 (QW_DFBITS=4)
  id<MTLBuffer> df_selA, df_selB, dfCand, dfUn, dfHp;  // selector codebooks (bf16 [vocab, 256]) and scratch
  std::vector<DFLayer> DL;
  std::vector<id<MTLBuffer>> df_wbufs;
  id<MTLBuffer> dfRK, dfRV, dfCapP, dfH, dfXn, dfXc, dfDyn, dfQ, dfK, dfV, dfQo, dfKb, dfVb, dfOp, dfML, dfAo, dfO, dfGt, dfUp, dfAct, dfT;
  int df_n = 0;                  // context positions entered into the drafter's KV ring (positions 0..df_n-1)
  int df_from = INT_MAX;         // capture: target rows at positions >= df_from go to df_dst row (pos - df_from)
  id<MTLBuffer> df_dst;
  int df_k = 0;                  // drafts per round in live generation (0: off)
  struct DFP { uint32_t rows, pos0, nctx, W; float eps; uint32_t side, src_ld, dst_ld, cols; int32_t mask_tok; };

  // quantize a BF16 [rows, K] tensor of the drafter file to the model's affine format (groups of 64)
  QMat df_quant(const Store& s, const std::string& name, int rows_, int K_) {
    const Tensor& x = s.get(name);
    if (x.dtype != "BF16" || x.shape != std::vector<int64_t>{rows_, K_}) die("dflash: %s: expected a %dx%d BF16 tensor", name.c_str(), rows_, K_);
    const int rows = (int)x.shape[0], K = (int)x.shape[1], b = df_bits, G = K / 64, wpr = K * b / 32;
    if (K % 64 || rows % 4) die("dflash: %s shape %dx%d", name.c_str(), rows, K);
    const size_t wb = (size_t)rows * wpr * 4, sb = ((size_t)rows * G * 2 + 15) / 16 * 16;
    id<MTLBuffer> buf = [dev newBufferWithLength:wb + 2 * sb options:MTLResourceStorageModeShared];
    if (!buf) die("dflash: alloc failed for %s", name.c_str());
    uint32_t* W = (uint32_t*)buf.contents;
    uint16_t* S = (uint16_t*)((uint8_t*)buf.contents + wb);
    uint16_t* B = (uint16_t*)((uint8_t*)buf.contents + wb + sb);
    const uint8_t* src = s.ptr(x);  // any alignment
    auto bf2f = [](uint16_t h) { uint32_t u = (uint32_t)h << 16; float f; memcpy(&f, &u, 4); return f; };
    auto f2bf = [](float f) { uint32_t u; memcpy(&u, &f, 4); u += 0x7fff + ((u >> 16) & 1); return (uint16_t)(u >> 16); };
    const int qmax = (1 << b) - 1, per = 32 / b;
    auto work = [&](int r0, int r1) {
      for (int r = r0; r < r1; ++r)
        for (int g = 0; g < G; ++g) {
          float v[64], mn = INFINITY, mx = -INFINITY;
          for (int j = 0; j < 64; ++j) { uint16_t h; memcpy(&h, src + ((size_t)r * K + g * 64 + j) * 2, 2); v[j] = bf2f(h); mn = std::min(mn, v[j]); mx = std::max(mx, v[j]); }
          uint16_t sh = f2bf(mx > mn ? (mx - mn) / qmax : 1.f), bh = f2bf(mn);
          if (!(bf2f(sh) > 0)) sh = f2bf(1.f);  // a range so small that its step rounds to 0 (or not a number)
          float sc = bf2f(sh), bi = bf2f(bh);
          S[(size_t)r * G + g] = sh; B[(size_t)r * G + g] = bh;
          for (int j = 0; j < 64; j += per) {
            uint32_t w = 0;
            for (int i = 0; i < per; ++i) {
              const float fq = (v[j + i] - bi) / sc;  // clamped before the conversion: fq may be anything in a bad file
              const int q = !(fq > 0) ? 0 : fq >= (float)qmax ? qmax : (int)lrintf(fq);
              w |= (uint32_t)q << (i * b);
            }
            W[(size_t)r * wpr + (g * 64 + j) / per] = w;
          }
        }
    };
    std::vector<std::thread> th;
    const int NTH = 8, chunk = (rows + NTH - 1) / NTH;
    for (int k = 0; k < NTH; ++k) th.emplace_back(work, k * chunk, std::min(rows, (k + 1) * chunk));
    for (auto& t : th) t.join();
    df_wbufs.push_back(buf);
    QMat m; m.buf = m.sbuf = m.bbuf = buf; m.w = 0; m.s = wb; m.b = wb + sb; m.rows = rows; m.K = K; m.bits = b;
    return m;
  }
  // config.json of the drafter: every value the kernels index with is checked here
  void df_config() {
    std::string cp = df_path + "/config.json";
    FILE* f = fopen(cp.c_str(), "rb");
    if (!f) die("dflash: cannot open %s", cp.c_str());
    std::string txt; char buf[65536]; size_t n;
    while ((n = fread(buf, 1, sizeof(buf), f)) > 0) { txt.append(buf, n); if (txt.size() > (4u << 20)) die("dflash: %s is too large", cp.c_str()); }
    fclose(f);
    JP jp{txt.data(), txt.data() + txt.size()};
    JV c = jp.doc();
    if (jp.bad || c.t != JV::OBJ) die("dflash: malformed %s", cp.c_str());
    const JV* dc = c.get("dflash_config");
    if (!dc || dc->t != JV::OBJ) die("dflash: %s has no dflash_config", cp.c_str());
    // a number in [lo, hi], or dflt where the key is absent
    auto real = [&](const JV* o, const char* k, double dflt, double lo, double hi) {
      const JV* v = o->get(k);
      const double x = !v || v->t == JV::NUL ? dflt : v->t == JV::NUM ? v->n : NAN;
      if (!(x >= lo && x <= hi)) die("dflash: %s: %s must be a number in [%g, %g]", cp.c_str(), k, lo, hi);
      return x;
    };
    auto whole = [&](const JV* o, const char* k, double dflt, double lo, double hi) {
      const double x = real(o, k, dflt, lo, hi);
      if (x != std::floor(x)) die("dflash: %s: %s must be an integer", cp.c_str(), k);
      return (int)x;
    };
    auto is = [&](const JV* o, const char* k, int want, double dflt) { return whole(o, k, dflt, 0, INT32_MAX) == want; };
    if (!is(&c, "hidden_size", S.HID, 0) || !is(&c, "num_attention_heads", 16, 0) || !is(&c, "num_key_value_heads", 2, 0) ||
        !is(&c, "head_dim", 128, 0) || !is(&c, "intermediate_size", 6144, 0) || !is(&c, "num_hidden_layers", 5, 0))
      die("dflash: unsupported drafter shape in %s (expected the Qwen4-35B-A3B Dflash2 drafter)", cp.c_str());
    df_B = whole(dc, "block_size", 8, 2, NTMAX); df_mask = whole(dc, "mask_token_id", 248077, 0, S.VOCAB - 1);
    // the window is the drafter's KV ring and its capture buffer, which also holds up to 64 rows waiting for entry
    df_W = whole(&c, "sliding_window", 2048, 64, 65536);
    df_eps = (float)real(&c, "rms_norm_eps", 1e-6, 0, 1); df_theta = (float)real(&c, "rope_theta", 1e7, 1, 1e12);
    if (!is(dc, "conv_kernel_size", 2, 2) || !is(dc, "conv_group_size", 16, 16)) die("dflash: conv kernel 2 / group 16 expected");
    df_sel_cfg = is(dc, "selector_rank", 256, 0) && is(dc, "selector_top_k", 16, 0);
    const JV* tl = dc->get("target_layer_ids");
    if (!tl || tl->t != JV::ARR || tl->a.size() != 5) die("dflash: 5 target_layer_ids expected");
    // where the tapped feature of target layer L is read (QW_DFTAP): 0 = the attention-side hyper-connection mix of
    // layer L+1, i.e. layer L's output as the next layer sees it (mometal, filliptm); 2 = that mix at layer L
    // (layer L's input); 1 = the mean of the 4 streams entering layer L (the MLX port)
    df_tapmode = getenv("QW_DFTAP") ? atoi(getenv("QW_DFTAP")) : 0;
    if (df_tapmode < 0 || df_tapmode > 2) die("QW_DFTAP must be 0, 1 or 2");
    df_taps.clear();
    df_slot_of.assign(S.NLAYER + 1, -1);
    for (int s = 0; s < 5; ++s) {
      long long v;
      if (!tl->a[s].is_int(0, S.NLAYER - 1, &v)) die("dflash: target_layer_ids must be integers in [0, %d]", S.NLAYER - 1);
      const int at = (int)v + (df_tapmode == 0 ? 1 : 0);
      if (at >= S.NLAYER) die("dflash: target layer %d out of range", (int)v);
      if (df_slot_of[at] >= 0) die("dflash: target layer %d appears twice", (int)v);
      df_taps.push_back((int)v);
      df_slot_of[at] = s;
    }
  }
  void build_df() {
    double t0 = now_s();
    df_config();
    df_bits = getenv("QW_DFBITS") ? atoi(getenv("QW_DFBITS")) : bits;
    if (df_bits != bits && df_bits != 4) die("dflash: QW_DFBITS must be 4 or the model's %d", bits);
    @autoreleasepool {  // the file's buffer and mapping go with the pool: everything kept from it is copied
    Store ds;
    ds.add_file(df_path + "/model.safetensors", dev);
    df_fc = df_quant(ds, "fc.weight", S.HID, 5 * S.HID);
    df_hnorm = put(ds.f32("hidden_norm.weight", S.HID)); df_fnorm = put(ds.f32("norm.weight", S.HID));
    std::vector<float> inv(64);
    for (int i = 0; i < 64; ++i) inv[i] = (float)std::pow((double)df_theta, -2.0 * i / 128.0);
    df_invf = put(inv);
    DL.resize(5);
    for (int i = 0; i < 5; ++i) {
      std::string p = "layers." + std::to_string(i) + ".";
      DFLayer& l = DL[i];
      l.q = df_quant(ds, p + "self_attn.q_proj.weight", S.HID, S.HID); l.k = df_quant(ds, p + "self_attn.k_proj.weight", 256, S.HID);
      l.v = df_quant(ds, p + "self_attn.v_proj.weight", 256, S.HID); l.o = df_quant(ds, p + "self_attn.o_proj.weight", S.HID, S.HID);
      l.gate = df_quant(ds, p + "mlp.gate_proj.weight", 6144, S.HID); l.up = df_quant(ds, p + "mlp.up_proj.weight", 6144, S.HID);
      l.down = df_quant(ds, p + "mlp.down_proj.weight", S.HID, 6144);
      l.akp = df_quant(ds, p + "attention_conv.kernel_projection.weight", 512, S.HID);
      l.mkp = df_quant(ds, p + "mlp_conv.kernel_projection.weight", 512, S.HID);
      l.in_norm = put(ds.f32(p + "input_layernorm.weight", S.HID)); l.post_norm = put(ds.f32(p + "post_attention_layernorm.weight", S.HID));
      l.qn = put(ds.f32(p + "self_attn.q_norm.weight", 128)); l.kn = put(ds.f32(p + "self_attn.k_norm.weight", 128));
      l.abase = put(ds.f32(p + "attention_conv.base_kernel", 4 * S.HID)); l.mbase = put(ds.f32(p + "mlp_conv.base_kernel", 4 * S.HID));
    }
    // candidate selector (dflash_config.selector_rank 256, selector_top_k 16): the drafts take a greedy walk over
    // each slot's top-16 candidates instead of the plain argmax (QW_DFSEL=1; default off)
    if (ds.has("candidate_selector.hidden_projection.weight") && df_sel_cfg) {
      df_selp = df_quant(ds, "candidate_selector.hidden_projection.weight", 256, S.HID);
      auto table = [&](const char* name) {
        const Tensor& x = ds.get(name);
        if (x.dtype != "BF16" || x.shape.size() != 2 || x.shape[0] != (size_t)S.VOCAB || x.shape[1] != 256)
          die("dflash: %s shape", name);
        id<MTLBuffer> b = [dev newBufferWithBytes:ds.ptr(x) length:(size_t)S.VOCAB * 256 * 2 options:MTLResourceStorageModeShared];
        if (!b) die("dflash: alloc failed for %s", name);
        df_wbufs.push_back(b);
        return b;
      };
      df_selA = table("candidate_selector.predecessor_codebook");
      df_selB = table("candidate_selector.successor_codebook");
      df_has_sel = true;
    }
    }
    has_df = true;
    size_t wbytes = 0;
    for (auto& b : df_wbufs) wbytes += b.length;
    fprintf(stderr, "[eryth] dflash drafter %s: block %d, taps %d %d %d %d %d (mode %d), window %d, %d-bit linears %.0f MB, %.2fs\n",
            df_path.c_str(), df_B, df_taps[0], df_taps[1], df_taps[2], df_taps[3], df_taps[4], df_tapmode, df_W, df_bits,
            wbytes / 1e6, now_s() - t0);
  }
  void alloc_df() {
    const size_t bf = 2, R = NTMAX;
    dfRK = mk((size_t)5 * df_W * 2 * 128 * bf); dfRV = mk((size_t)5 * df_W * 2 * 128 * bf);
    dfCapP = mk((size_t)df_W * 5 * S.HID * bf);  // captured target rows: prefill chunks, and generation rows pending entry
    dfH = mk(R * S.HID * 4); dfXn = mk(R * S.HID * bf); dfXc = mk(R * S.HID * bf); dfDyn = mk(R * 512 * bf);
    dfQ = mk(R * S.HID * bf); dfK = mk(R * 256 * bf); dfV = mk(R * 256 * bf); dfQo = mk(R * S.HID * 4);
    dfKb = mk(R * 256 * bf); dfVb = mk(R * 256 * bf);
    dfOp = mk(R * 16 * 8 * 128 * 4); dfML = mk(R * 16 * 8 * 2 * 4);
    dfAo = mk(R * S.HID * bf); dfO = mk(R * S.HID * bf); dfGt = mk(R * 6144 * bf); dfUp = mk(R * 6144 * bf);
    dfAct = mk(R * 6144 * bf); dfT = mk(R * S.HID * bf);
    dfCand = mk(R * 16 * 4); dfUn = mk(R * 16 * 4); dfHp = mk(R * 256 * bf);
  }

  // ------------------------------------------------------------ MTP head (optional, --mtp-weights FILE)
  // Qwen4's multi-token-prediction block: one more decoder block (QSA attention + MoE behind hyper-connections, its
  // own KV cache) that predicts token p+2 from the target's final hyper-connection state at p (before the output
  // mixer) and the embedding of token p+1; then its own mixer and the shared lm_head. Mirrors mlx-vlm's
  // qwen4_exp_mtp drafter. The file comes from tools/mtp_extract.py.
  std::string mtp_path;
  bool has_mtp = false;
  Layer mtpL;
  QMat mtp_fce, mtp_fch, mtp_mixd, mtp_mixu;
  size_t mtp_me = 0, mtp_mh = 0, mtp_mixn = 0;
  void build_mtp() {
    const int mb = st.q("mtp.fc_embedding").bits;
    if (mb != bits) die("MTP weights are %d-bit, the model %d-bit: extract them with --bits %d", mb, bits, bits);
    load_block(mtpL, "mtp.layers.0.");
    if (mtpL.linear) die("MTP block is not an attention block");
    mtp_fce = mat("mtp.fc_embedding", S.HID, S.HID); mtp_fch = mat("mtp.fc_hidden", S.HID, S.HID);
    mtp_me = put(norm_mult("mtp.pre_fc_norm_embedding.weight", S.HID, true));
    mtp_mh = put(norm_mult("mtp.pre_fc_norm_hidden.weight", S.HCD, true));
    QMat jd;
    hc_mats("mtp.hyper_connection_mixer", mtp_mixd, jd, mtp_mixu, mtp_mixn);
    has_mtp = true;
  }
  // one decoder block (gated-delta or QSA attention, then MoE, each behind a hyper-connection); p ends with '.'
  void load_block(Layer& l, const std::string& p) {
    l.linear = st.has(p + "linear_attn.in_proj_qkv.weight");
    hc_mats(p + "attn_hyper_connection", l.hcA_down, l.hcA_inj, l.hcA_up, l.hcA_norm);
    hc_mats(p + "mlp_hyper_connection", l.hcM_down, l.hcM_inj, l.hcM_up, l.hcM_norm);
    // the block's residual injection reads NHC gates from proj[LR..LR+NHC): their rows must exist
    if (l.hcA_inj.rows != S.NHC || l.hcM_inj.rows != S.NHC) die("%s: hyper-connection injection rows missing (%d/%d, need %d)",
                                                             p.c_str(), l.hcA_inj.rows, l.hcM_inj.rows, S.NHC);
    if (l.linear) {
      std::string a = p + "linear_attn.";
      l.qkv = mat(a + "in_proj_qkv", S.CONVD, S.HID); l.z = mat(a + "in_proj_z", S.VALD, S.HID);
      l.b = mat(a + "in_proj_b", S.NVH, S.HID); l.a = mat(a + "in_proj_a", S.NVH, S.HID);
      l.out = mat(a + "out_proj", S.HID, S.VALD);
      l.d_normw = put(st.f32(a + "norm.weight", S.DV));
      l.d_convw = put(st.f32(a + "conv1d.weight", (size_t)S.CONVD * S.CONVK));  // [CONVD, CONVK, 1]
      std::vector<float> A = st.f32(a + "A_log", S.NVH);
      for (auto& x : A) x = expf(x);
      l.d_A = put(A);
      l.d_dt = put(st.f32(a + "dt_bias", S.NVH));
      l.lin_idx = nlin++;
    } else {
      std::string a = p + "self_attn.";
      l.q = mat(a + "q_proj", S.QPD, S.HID); l.k = mat(a + "k_proj", S.NKV * S.HD, S.HID); l.v = mat(a + "v_proj", S.NKV * S.HD, S.HID);
      l.o = mat(a + "o_proj", S.HID, S.NQH * S.HD);
      l.idx = mat(a + "indexer.index_qk_proj", (S.IH + 1) * S.IHD, S.HID);
      l.qn = put(norm_mult(a + "q_norm.weight", S.HD, true));
      l.kn = put(norm_mult(a + "k_norm.weight", S.HD, true));
      l.iqn = put(norm_mult(a + "indexer.q_layernorm.weight", S.IHD, true));
      l.ikn = put(norm_mult(a + "indexer.k_layernorm.weight", S.IHD, true));
      l.att_idx = natt++;
    }
    std::string m = p + "mlp.";
    const Tensor& gw = st.get(m + "gate.weight");
    l.router_dense = gw.dtype == "BF16";
    if (l.router_dense) {
      if (gw.shape != std::vector<int64_t>{S.NE, S.HID}) die("%sgate.weight: expected %dx%d", m.c_str(), S.NE, S.HID);
      l.rd_buf = st.bufs[gw.file]; l.rd_off = gw.off + st.bdelta[gw.file];
      if (l.rd_off % 2) die("misaligned tensor %sgate.weight", m.c_str());
    } else l.router_q = mat(m + "gate", S.NE, S.HID);
    l.sgate = mat(m + "shared_expert_gate", 1, S.HID);
    l.eg = mat(m + "switch_mlp.gate_proj", S.NE * S.FFN, S.HID); l.eu = mat(m + "switch_mlp.up_proj", S.NE * S.FFN, S.HID);
    l.ed = mat(m + "switch_mlp.down_proj", S.NE * S.HID, S.FFN);
    l.sg_ = mat(m + "shared_expert.gate_proj", S.FFN, S.HID); l.su = mat(m + "shared_expert.up_proj", S.FFN, S.HID);
    l.sd = mat(m + "shared_expert.down_proj", S.HID, S.FFN);
  }
  void build_model() {
    L.resize(S.NLAYER);
    for (int i = 0; i < S.NLAYER; ++i) {
      load_block(L[i], pre + "layers." + std::to_string(i) + ".");
      if (!S.linear.empty() && L[i].linear != S.linear[i])
        die("layer %d: config.json's layer_types says %s, the weights are %s", i, S.linear[i] ? "linear_attention" : "full_attention",
            L[i].linear ? "linear_attention" : "full_attention");
    }
    if (st.has("mtp.fc_embedding.weight")) build_mtp();
    else if (!mtp_path.empty()) die("%s has no mtp.* tensors", mtp_path.c_str());
    if (!df_path.empty()) build_df();
    QMat jd;
    hc_mats(pre + "hyper_connection_mixer", mix_down, jd, mix_up, mix_norm);
    lmhead = mat(vlm ? "language_model.lm_head" : "lm_head", S.VOCAB, S.HID);
    // PLE
    std::string pp = pre + "layers." + std::to_string(S.PLE_LAYER) + ".ple.";
    ple_key = mat(pp + "key_proj", S.HCD, S.HID); ple_val = mat(pp + "value_proj", S.HID, S.HID);
    ple_mk = put(norm_mult(pp + "norm_key.weight", S.HCD, true));
    ple_mq = put(norm_mult(pp + "norm_query.weight", S.HCD, true));
    ple_mc = put(norm_mult(pp + "norm_conv.weight", S.HCD, true));
    ple_cw = put(st.f32(pp + "conv1d.weight", (size_t)S.HCD * S.PLE_CONVK));
    setup_ple(pp);
    // rope inverse frequencies of the S.ROT rotary dimensions
    std::vector<float> inv(S.ROT / 2);
    for (int i = 0; i < S.ROT / 2; ++i) inv[i] = (float)(1.0 / pow(S.THETA, (2.0 * i) / S.ROT));
    small = [dev newBufferWithLength:smallv.size() * 4 options:MTLResourceStorageModeShared];
    memcpy(small.contents, smallv.data(), smallv.size() * 4);
    invf = [dev newBufferWithBytes:inv.data() length:inv.size() * 4 options:MTLResourceStorageModeShared];
    fprintf(stderr, "[eryth] %d delta layers, %d attention layers, router %s, hc_norm[0]=%.4f\n", nlin, natt,
            L[0].router_dense ? "bf16" : "quantized", smallv[L[0].hcA_norm]);
  }

  void setup_ple(const std::string& pp) {
    const uint64_t vocab = S.VOCAB, seed = S.PLE_SEED, base_n = S.PLE_BASE;
    uint64_t maxl = (1ull << 63) - 1, mmax = maxl / vocab, half = std::max<uint64_t>(1, mmax / 2);
    for (int i = 0; i < S.NGRAM; ++i) pleP.mult[i] = 2 * (splitmix64(seed + 0x9E3779B97F4A7C15ull * (uint64_t)(i + 1)) % half) + 1;
    uint64_t prime = base_n - 1, total = 0;
    for (int h = 0; h < S.PLE_HEADS; ++h) {
      prime += 1; while (!is_prime(prime)) prime += 1;
      pleP.sizes[h] = prime; pleP.offs[h] = total; total += prime;
    }
    pleP.eos = S.TEXT_EOS;
    std::string tb = pp + "ple_embedding.ngram_embedding.";
    std::vector<PleTab> tabs;
    int bits_ple = 0;
    auto add = [&](const std::string& n) {
      QMat m = st.q(n);
      if (m.K != S.HID / S.PLE_HEADS) die("%s: PLE rows are %d wide, expected %d", n.c_str(), m.K, S.HID / S.PLE_HEADS);
      if (bits_ple && m.bits != bits_ple) die("%s: PLE tables of mixed bit widths (%d vs %d)", n.c_str(), m.bits, bits_ple);
      bits_ple = m.bits;
      PleTab t{m.buf.gpuAddress + m.w, m.sbuf.gpuAddress + m.s, m.bbuf.gpuAddress + m.b, (uint64_t)m.rows};
      tabs.push_back(t);
    };
    if (st.has(tb + "0.weight")) {
      pleP.per_head = 1;
      for (int h = 0; h < S.PLE_HEADS; ++h) {
        add(tb + std::to_string(h));
        if (tabs.back().rows != pleP.sizes[h]) die("PLE head %d rows %llu != %llu", h, tabs.back().rows, pleP.sizes[h]);
      }
      pleP.total = total;
    } else {
      pleP.per_head = 0;
      uint64_t sum = 0;
      for (int i = 0;; ++i) {
        std::string n = tb + "shards." + std::to_string(i);
        if (!st.has(n + ".weight")) break;
        add(n); sum += tabs.back().rows;
      }
      pleP.nshard = (uint32_t)tabs.size();
      pleP.total = sum;
      if (tabs.empty()) die("no PLE tables under %s", tb.c_str());
      if (sum < total) die("PLE shard rows %llu < %llu", sum, total);
      // ple_embed addresses the shards as an even split (the first total % nshard shards one row longer)
      for (size_t i = 0; i < tabs.size(); ++i) {
        uint64_t want = sum / tabs.size() + (i < sum % tabs.size() ? 1 : 0);
        if (tabs[i].rows != want) die("PLE shard %zu has %llu rows, the even split needs %llu", i, tabs[i].rows, want);
      }
      if (st.has(pp + "ple_embedding.layer_multipliers")) {
        const Tensor& t = st.get(pp + "ple_embedding.layer_multipliers");
        int64_t m[3];  // S.NGRAM (shape_unsupported)
        if (t.dtype != "I64" || t.nbytes != sizeof(m)) die("%sple_embedding.layer_multipliers: expected 3 I64 values", pp.c_str());
        memcpy(m, st.ptr(t), sizeof(m));
        for (int i = 0; i < 3; ++i) if ((uint64_t)m[i] != pleP.mult[i]) die("PLE multiplier %d mismatch", i);
      }
    }
    pleP.bits = bits_ple;
    pleTabs = [dev newBufferWithBytes:tabs.data() length:tabs.size() * sizeof(PleTab) options:MTLResourceStorageModeShared];
    fprintf(stderr, "[eryth] PLE: %zu tables (%s), %d-bit, multipliers %llu %llu %llu\n", tabs.size(),
            pleP.per_head ? "per head" : "row shards", bits_ple, pleP.mult[0], pleP.mult[1], pleP.mult[2]);
  }

  void compile() {
    double t0 = now_s();
    NSString* src = [[NSString alloc] initWithBytes:kernels_metal length:kernels_metal_len encoding:NSUTF8StringEncoding];
    NSMutableDictionary* macros = @{@"MODEL_BITS" : @(bits), @"NSG" : @(nsg), @"EXP" : @(getenv("QW_EXP") ? atoi(getenv("QW_EXP")) : 0),
                                @"GUSG" : @(gusg), @"GUR" : @(gur), @"MDSG" : @(mdsg), @"HSPLIT" : @(hsplit), @"KV8" : @(kvbits == 8 ? 1 : 0), @"KS" : @(kspl), @"BK8" : @(bk8 ? 1 : 0), @"QBK" : @(qbk)}.mutableCopy;
    shape_macros(S, macros);  // the model's shapes, as compile-time constants
    macros[@"SSQS"] = @(SSQS);
    // decode kernel variants (bit mask, QW_DX overrides; see DX in kernels.metal)
    macros[@"DX"] = @(dx);
    macros[@"ERYTH_TILE"] = @(ERYTH_TILE);  // TILE mode and the certified head (compile-time, default 0)
#if !ERYTH_TILE
    if (dx & 0x3000000) die("QW_DX 0x1000000/0x2000000 (TILE mode) needs a build with -DERYTH_TILE=1");
    if (fhead == 2) die("--fast-head 2 (certified head) needs a build with -DERYTH_TILE=1");
#endif
    if (puniq) macros[@"PUNIQ"] = @1;
    if (mvh) macros[@"MVH"] = @1;  // weight words converted once per chunk for NT > 1 (same values; QW_MVH or --fast)
    if (ecap > 0) macros[@"ECAP"] = @(ecap);
    if (fhead) { macros[@"FHEAD"] = @1; macros[@"FHB"] = @(bits >= 8 ? 4 : 2); }  // approximate pre-head (lossy)  // fast mode: drop lone low-weight experts of verify rows (lossy)  // parallel unique-expert list in route_tg (same list; QW_PUNIQ or --fast)
    if (getenv("QW_MVTG")) macros[@"MVTG"] = @(atoi(getenv("QW_MVTG")));  // tile in place in all mv (DX & 0x800000)
    if (getenv("QW_MVTK")) macros[@"MVTK"] = @(atoi(getenv("QW_MVTK")));  // mm4 tile: K split (DX & 0x800000)
    if (getenv("QW_MVTU")) macros[@"MVTU"] = @(atoi(getenv("QW_MVTU")));  // mv_tile unroll (DX & 0x800000)
    macros[@"TLB"] = @(tlb);  // TILE mode (DX & 0x1000000): 8-row blocks per simdgroup (QW_TLB)
    if (getenv("QW_TLU")) macros[@"TLU"] = @(atoi(getenv("QW_TLU")));  // TILE mode: groups in flight (QW_TLU)
    if (getenv("QW_TLT")) macros[@"TLT"] = @(atoi(getenv("QW_TLT")));  // TILE mode: MMA input type (QW_TLT)
    std::vector<std::string> nv;
    std::vector<id<MTLLibrary>> nl;
    auto build = [&](NSDictionary* m, MTLLanguageVersion lv) {
      MTLCompileOptions* opt = [MTLCompileOptions new];
      opt.preprocessorMacros = m;
      opt.languageVersion = lv;
      opt.mathMode = getenv("QW_FASTMATH") ? MTLMathModeFast : MTLMathModeSafe;  // safe: no reassociation, so every NT gives the same per-token math
      opt.mathFloatingPointFunctions = getenv("QW_PRECISE") ? MTLMathFloatingPointFunctionsPrecise : MTLMathFloatingPointFunctionsFast;
      NSError* err = nil;
      id<MTLLibrary> l = [dev newLibraryWithSource:src options:opt error:&err];
      if (!l) die("metal compile failed: %s", err.localizedDescription.UTF8String);
      for (NSString* n in l.functionNames) { nv.push_back(n.UTF8String); nl.push_back(l); }
      return l;
    };
    lib = build(macros, MTLLanguageVersion3_2);
    if (nax) {
      // the tensor-op matmuls only, in their own Metal 4 library; every other kernel stays in the 3.2 library above,
      // so --no-nax changes nothing but the matmuls
      NSMutableDictionary* m2 = macros.mutableCopy;
      m2[@"NAX"] = @1; m2[@"NAXONLY"] = @1; m2[@"NBK"] = @(nbk);
      if (getenv("QW_NAXRELAX")) m2[@"NAXRELAX"] = @"true";  // let the tensor op trade accuracy for speed (experiment)
      build(m2, (MTLLanguageVersion)((4 << 16) + 0));
    }
    // build every pipeline now (in parallel), so no request pays a first-use compile
    std::vector<id<MTLComputePipelineState>> ps(nv.size());
    std::vector<std::thread> th;
    const int NTH = 8;
    for (int k = 0; k < NTH; ++k)
      th.emplace_back([&, k]() {
        for (size_t i = k; i < nv.size(); i += NTH) {
          @autoreleasepool {
            NSError* e2 = nil;
            if (decode_tg(nv[i]) > 0) continue;  // QW_MAXTG=1: built on first use (see decode_tg)
            id<MTLFunction> f = [nl[i] newFunctionWithName:[NSString stringWithUTF8String:nv[i].c_str()]];
            ps[i] = f ? make_pso(f, nv[i], &e2) : nil;
          }
        }
      });
    for (auto& t : th) t.join();
    for (size_t i = 0; i < nv.size(); ++i) if (ps[i]) P[nv[i]] = ps[i];
    fprintf(stderr, "[eryth] kernels compiled in %.2fs (%zu pipelines); prefill matmuls: %s (%s)\n", now_s() - t0, nv.size(),
            nax ? "tensor ops" : "simdgroup matrix", gpu_arch.c_str());
  }

  void alloc() {
    const size_t bf = 2;
    H = mk(NTMAX * S.HCD * bf); proj = mk(NTMAX * S.PROJW * 4); hcx = mk(NTMAX * S.PROJW * 4); rinv = mk(NTMAX * S.NHC * 4); mixed = mk(NTMAX * S.HID * bf);
    conv_out = mk(NTMAX * S.CONVD * bf); zb = mk(NTMAX * S.VALD * bf); ba = mk(NTMAX * 2 * S.NVH * bf); yb = mk(NTMAX * S.VALD * bf); gx = mk(NTMAX * S.VALD * bf);
    ssq = mk(NTMAX * S.NHC * SSQS * 4);
    rdone = mk(16, true); memset(rdone.contents, 0, 16);
    fcnt = mk(1024, true); memset(fcnt.contents, 0, 1024);  // last-threadgroup counters of the fused decode kernels
    dconv = mk((size_t)nlin * (S.CONVK - 1) * S.CONVD * bf, true); memset(dconv.contents, 0, dconv.length);
    dpend = mk((size_t)nlin * NTMAX * S.CONVD * bf);
    size_t SL = state_bytes();
    dstate = mk((size_t)nlin * NSLOT * SL, true); memset(dstate.contents, 0, dstate.length);
    logits_r = mk(NTMAX * (S.NE + 1) * 4); hout = mk(NTMAX * (S.TOPK + 1) * S.FFN * bf); route = mk((size_t)(S.NLAYER + 1) * ROUTE_STRIDE, true);
    qraw = mk(NTMAX * S.QPD * bf); kraw = mk(NTMAX * S.NKV * S.HD * bf); vraw = mk(NTMAX * S.NKV * S.HD * bf);
    iraw = mk(NTMAX * (S.IH + 1) * S.IHD * bf);
    Qb = mk(NTMAX * S.NQH * S.HD * bf); IQ = mk(NTMAX * S.IH * S.IHD * bf);
    Ob = mk((size_t)NTMAX * S.NQH * NSPLIT * S.HD * 4); ML = mk((size_t)NTMAX * S.NQH * NSPLIT * 2 * 4);
    attn_x = mk(NTMAX * S.NQH * S.HD * bf); scores = mk((size_t)NTMAX * (maxctx / S.CR) * 4); sel = mk(NTMAX * S.BTOPK * 4);
    for (int i = 0; i < natt; ++i) {
      Kc.push_back(mk((size_t)S.NKV * maxctx * krow)); Vc.push_back(mk((size_t)S.NKV * maxctx * krow));
      IK.push_back(mk((size_t)maxctx * S.IHD * bf)); BK.push_back(mk((size_t)(maxctx / S.CR) * bkrow));
    }
    emb = mk(NTMAX * S.HID * bf); pk = mk(NTMAX * S.HCD * bf); pv = mk(NTMAX * S.HID * bf);
    pconv = mk(pconv_bytes(), true);
    memset(pconv.contents, 0, pconv.length); ppend = mk(NTMAX * S.HCD * bf);
    fx = mk(NTMAX * S.HID * bf);
    lm_ntg = (S.VOCAB / rps() + nsg - 1) / nsg;
    part = mk((size_t)NTMAX * lm_ntg * 8);
    amax = mk(4096 * 4, true);  // ring of argmax outputs
    logits = mk((size_t)NTMAX * S.VOCAB * 4, true);
    tok_in = mk(NTMAX * 4 * 64, true);
    hist = mk((size_t)maxctx * 4, true);
    if (has_mtp) {
      mtpE = mk(NTMAX * S.HID * bf); mtpHn = mk(NTMAX * S.HCD * bf); hkeep = mk(NTMAX * S.HCD * bf);
      mtp_tok = mk(64 * 8 * 4, true); mtp_logits = mk((size_t)NTMAX * S.VOCAB * 4, true);
    }
    if (has_df) alloc_df();
    dumpbuf = mk((size_t)(S.NLAYER + 1) * S.HCD * bf, true);
  }

  void reset() {
    memset(dconv.contents, 0, dconv.length);
    memset(dstate.contents, 0, dstate.length);
    memset(pconv.contents, 0, pconv.length);
    cur = 0; pending_commit = 0; mtp_pend = 0; df_n = 0;
    n_tokens = 0; live_toks.clear(); nextlog.clear();
  }

  // ------------------------------------------------------------ live state + snapshots (serve mode)
  // The live state is: attention KV / indexer keys by position (Kc, Vc, IK, BK), the gated-delta recurrent state
  // (slot `cur` of dstate) and conv states (dconv), the PLE conv state (pconv), the token history (hist) and the
  // logits for the next token. A snapshot copies the small recurrent part; attention KV stays shared with the live
  // buffers for positions [0, s) and is copied out (copy-on-write) only when the live state is about to overwrite
  // positions below s. BK (block summaries of 4 keys) is position-indexed by block; only complete blocks matter.
  int n_tokens = 0;
  std::vector<int> live_toks;
  std::vector<float> nextlog;  // logits after live_toks (empty when n_tokens == 0)
  struct Snap {
    std::string name;
    int n = 0, s = 0;          // tokens; positions [0, s) shared with live, [s, n) in kv
    std::vector<int> toks;
    std::vector<float> nextlog;
    id<MTLBuffer> rec, kv;      // rec: delta states + delta conv + PLE conv; kv: private KV for [s, n)
    uint64_t used = 0;          // last created/restored (eviction order: least recently used first)
  };
  std::vector<Snap> snaps;
  uint64_t snap_tick = 0;
  // GPU memory budget for snapshots: copies (copy-on-write KV, recurrent state) are allocated only while the device's
  // allocated bytes plus the new allocation stay below it; otherwise least recently used snapshots are evicted first
  // (names in `evicted`, the server learns of them from snapshot_bytes). Budget: the GPU working set minus a reserve
  // for activations (and the batched-prefill buffers if not yet allocated). Tests: QW_SNAP_BUDGET=bytes, or
  // QW_SNAP_HEADROOM=bytes (the allocation at the first budget check plus that many bytes).
  std::vector<std::string> evicted;
  mutable size_t snap_base = 0;
  size_t snap_budget() const {
    if (const char* b = getenv("QW_SNAP_BUDGET")) return (size_t)strtoull(b, nullptr, 10);
    if (const char* h = getenv("QW_SNAP_HEADROOM")) {
      if (!snap_base) snap_base = dev.currentAllocatedSize;
      return snap_base + (size_t)strtoull(h, nullptr, 10);
    }
    double ws = dev.recommendedMaxWorkingSetSize, reserve = 1.0e9 + (pb_ready ? 0.0 : 0.8e9 + 128.0 * maxctx);
    return ws > reserve ? (size_t)(ws - reserve) : 0;
  }
  bool fits(size_t need) const { return (size_t)dev.currentAllocatedSize + need <= snap_budget(); }
  // evict the least recently used snapshot other than keep; false if there is none
  bool evict_lru(const Snap* keep) {
    int vi = -1;
    for (int i = 0; i < (int)snaps.size(); ++i)
      if (&snaps[i] != keep && (vi < 0 || snaps[i].used < snaps[vi].used)) vi = i;
    if (vi < 0) return false;
    fprintf(stderr, "[eryth] evicting snapshot %s (%zu bytes): GPU memory budget\n", snaps[vi].name.c_str(), snap_bytes(snaps[vi]));
    evicted.push_back(snaps[vi].name);
    snaps.erase(snaps.begin() + vi);
    return true;
  }
  // delta states, delta conv states, PLE conv state and, with an MTP head, the pending MTP row (hkeep row 0)
  size_t rec_bytes() const {
    return (size_t)nlin * state_bytes() + (size_t)nlin * (S.CONVK - 1) * S.CONVD * 2 + pconv_bytes() + (has_mtp ? S.HCD * 2 : 0);
  }
  size_t state_bytes() const { return (size_t)S.NVH * S.DV * S.DK * 4; }  // one delta layer's recurrent state
  size_t pconv_bytes() const { return (size_t)(S.PLE_CONVK - 1) * S.NGRAM * S.HCD * 2; }  // the PLE conv state
  // a snapshot's KV segment per attention layer: K and V rows of each KV head, indexer keys, block keys
  size_t kv_layer_bytes(int L, int B) const { return (size_t)2 * S.NKV * L * krow + (size_t)L * S.IHD * 2 + (size_t)B * bkrow; }
  size_t snap_bytes(const Snap& s) const { return (s.rec ? s.rec.length : 0) + (s.kv ? s.kv.length : 0) + s.nextlog.size() * 4 + s.toks.size() * 4; }
  // where the KV of position p / block b lives: the live buffers or a snapshot's private segment
  struct KVV { id<MTLBuffer> buf; int s, n; };  // buf nil = live
  void kv_loc(const KVV& v, int a, int kind, int h, int idx, __strong id<MTLBuffer>& b, size_t& off) {
    if (!v.buf) {
      if (kind == 0) { b = Kc[a]; off = ((size_t)h * maxctx + idx) * krow; }
      else if (kind == 1) { b = Vc[a]; off = ((size_t)h * maxctx + idx) * krow; }
      else if (kind == 2) { b = IK[a]; off = (size_t)idx * S.IHD * 2; }
      else { b = BK[a]; off = (size_t)idx * bkrow; }
      return;
    }
    int L = v.n - v.s, B = v.n / S.CR - v.s / S.CR;
    size_t base = (size_t)a * kv_layer_bytes(L, B);
    b = v.buf;
    if (kind <= 1) off = base + ((size_t)(kind * S.NKV + h) * L + (idx - v.s)) * krow;
    else if (kind == 2) off = base + (size_t)2 * S.NKV * L * krow + (size_t)(idx - v.s) * S.IHD * 2;
    else off = base + (size_t)2 * S.NKV * L * krow + (size_t)L * S.IHD * 2 + (size_t)(idx - v.s / S.CR) * bkrow;
  }
  // copy positions [p0, p1) and blocks [b0, b1) from view src to view dst
  void kv_copy(id<MTLBlitCommandEncoder> bl, const KVV& src, const KVV& dst, int p0, int p1, int b0, int b1) {
    for (int a = 0; a < natt; ++a) {
      for (int kind = 0; kind < 4; ++kind) {
        int lo = kind == 3 ? b0 : p0, hi = kind == 3 ? b1 : p1;
        if (hi <= lo) continue;
        size_t row = kind <= 1 ? krow : kind == 2 ? S.IHD * 2 : bkrow;
        for (int h = 0; h < (kind <= 1 ? S.NKV : 1); ++h) {
          id<MTLBuffer> sb, db; size_t so, dof;
          kv_loc(src, a, kind, h, lo, sb, so); kv_loc(dst, a, kind, h, lo, db, dof);
          [bl copyFromBuffer:sb sourceOffset:so toBuffer:db destinationOffset:dof size:(size_t)(hi - lo) * row];
        }
      }
    }
  }
  // the live state is about to write positions >= q (and block q/CR): give every snapshot still sharing them its copy.
  // With an MTP head it also writes the MTP layer's entry q - 1, which waits for the token at q: a snapshot that goes
  // past q holds that entry for its own next token, so its copy starts there.
  int kv_from(const Snap& y, int q) const { return has_mtp && y.n > q ? std::max(0, q - 1) : q; }
  void kv_release(int q, const Snap* except = nullptr) {
    // the private segments this needs (the old ones stay allocated until the copies complete): evict until they fit
    std::string keep = except ? except->name : std::string();
    while (true) {
      size_t need = 0;
      for (auto& y : snaps) {
        const int f = kv_from(y, q);
        if (y.name != keep && y.s > f) need += (size_t)natt * kv_layer_bytes(y.n - f, y.n / S.CR - f / S.CR);
      }
      if (need == 0 || fits(need)) break;
      const Snap* kp = nullptr;
      for (auto& y : snaps) if (y.name == keep) kp = &y;
      if (!evict_lru(kp)) break;
    }
    if (except) for (auto& y : snaps) if (y.name == keep) except = &y;  // erase may have moved it
    id<MTLCommandBuffer> cb = nil; id<MTLBlitCommandEncoder> bl = nil;
    struct Upd { Snap* y; id<MTLBuffer> kv; int s; };
    std::vector<Upd> upd;  // published once the copies completed
    for (auto& y : snaps) {
      const int f = kv_from(y, q);
      if (&y == except || y.s <= f) continue;
      if (!cb) { cb = [queue commandBuffer]; bl = [cb blitCommandEncoder]; }
      int L = y.n - f, B = y.n / S.CR - f / S.CR;
      id<MTLBuffer> nb = mk((size_t)natt * kv_layer_bytes(L, B));
      KVV live{nil, 0, 0}, old{y.kv, y.s, y.n}, nw{nb, f, y.n};
      kv_copy(bl, live, nw, f, y.s, f / S.CR, y.s / S.CR);
      if (y.kv) kv_copy(bl, old, nw, y.s, y.n, y.s / S.CR, y.n / S.CR);
      upd.push_back({&y, nb, f});
    }
    if (!cb) return;
    [bl endEncoding]; [cb commit];
    wait_ok(cb, "snapshot copy-on-write");
    for (auto& u : upd) { u.y->kv = u.kv; u.y->s = u.s; }
  }
  // fold the conv rows of the last pass into the conv states, so the live recurrent state is self-contained
  void flush_commit() {
    if (pending_commit <= 0) return;
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    enc = [cb computeCommandEncoder];
    sp = StepP{0, 0, cur, 1, NSLOT, 0, maxctx, 0, pending_commit, NTMAX};
    uint32_t nl = nlin;
    bind(dconv, 0, 0); bind(dpend, 0, 1); bind(pconv, 0, 2); bind(ppend, 0, 3); step_bytes(4); bytes(&nl, 4, 5);
    go_threads("commit", (nlin + 1) * S.CONVD, 256);
    [enc endEncoding]; [cb commit];
    wait_ok(cb, "conv commit");
    pending_commit = 0;
  }
  // copy the recurrent state between the live buffers and a snapshot's rec buffer
  void rec_copy(id<MTLBlitCommandEncoder> bl, id<MTLBuffer> rec, bool to_snap) {
    size_t SL = state_bytes(), o = 0;
    for (int l = 0; l < nlin; ++l, o += SL) {
      size_t lo = ((size_t)l * NSLOT + cur) * SL;
      if (to_snap) [bl copyFromBuffer:dstate sourceOffset:lo toBuffer:rec destinationOffset:o size:SL];
      else [bl copyFromBuffer:rec sourceOffset:o toBuffer:dstate destinationOffset:lo size:SL];
    }
    size_t cb = (size_t)nlin * (S.CONVK - 1) * S.CONVD * 2, pb = pconv_bytes();
    if (to_snap) {
      [bl copyFromBuffer:dconv sourceOffset:0 toBuffer:rec destinationOffset:o size:cb];
      [bl copyFromBuffer:pconv sourceOffset:0 toBuffer:rec destinationOffset:o + cb size:pb];
      if (has_mtp) [bl copyFromBuffer:hkeep sourceOffset:0 toBuffer:rec destinationOffset:o + cb + pb size:S.HCD * 2];
    } else {
      [bl copyFromBuffer:rec sourceOffset:o toBuffer:dconv destinationOffset:0 size:cb];
      [bl copyFromBuffer:rec sourceOffset:o + cb toBuffer:pconv destinationOffset:0 size:pb];
      if (has_mtp) [bl copyFromBuffer:rec sourceOffset:o + cb + pb toBuffer:hkeep destinationOffset:0 size:S.HCD * 2];
    }
  }
  Snap* find_snap(const std::string& name) {
    for (auto& s : snaps) if (s.name == name) return &s;
    return nullptr;
  }
  void drop_snap(const std::string& name) {
    for (size_t i = 0; i < snaps.size(); ++i) if (snaps[i].name == name) { snaps.erase(snaps.begin() + i); return; }
  }
  // the snapshot's size in bytes, or 0 if it does not fit in the memory budget even after evicting all others
  size_t take_snapshot(const std::string& name) {
    drop_snap(name);
    flush_commit();
    const size_t need = rec_bytes() + nextlog.size() * 4 + live_toks.size() * 4;
    while (!fits(need)) if (!evict_lru(nullptr)) return 0;
    Snap s;
    s.name = name; s.n = s.s = n_tokens; s.toks = live_toks; s.nextlog = nextlog; s.used = ++snap_tick;
    s.rec = mk(rec_bytes());
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    rec_copy(bl, s.rec, true);
    [bl endEncoding]; [cb commit];
    wait_ok(cb, "snapshot");
    snaps.push_back(s);
    return snap_bytes(snaps.back());
  }
  void restore_snapshot(Snap& x0) {
    const std::string nm = x0.name;
    kv_release(x0.s, &x0);
    Snap& x = *find_snap(nm);  // kv_release may have evicted others (moving x in the vector), never x
    x.used = ++snap_tick;
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    rec_copy(bl, x.rec, false);
    if (x.kv) kv_copy(bl, KVV{x.kv, x.s, x.n}, KVV{nil, 0, 0}, x.s, x.n, x.s / S.CR, x.n / S.CR);
    [bl endEncoding]; [cb commit];
    wait_ok(cb, "restore");
    x.kv = nil; x.s = x.n;  // live now holds all of it
    pending_commit = 0;
    mtp_pend = has_mtp && x.n > 0 ? 1 : 0;
    n_tokens = x.n; live_toks = x.toks; nextlog = x.nextlog;
    if (!live_toks.empty()) memcpy(hist.contents, live_toks.data(), live_toks.size() * 4);
  }

  // ------------------------------------------------------------ encoding helpers
  id<MTLComputeCommandEncoder> enc;
  StepP sp;
  int nt;
  std::string sfx() { return "_" + std::to_string(nt); }
  // row split (default 1; QW_RSPLIT=0 or --fast-rsplit 0 turns it off): a pass of nt > R rows runs hc_pre, hc_post and
  // out_inject as nt/R threadgroup rows of the R-row kernel (grid y), when R divides nt. Every token row's arithmetic
  // is the same as in the nt-row kernel (the kernels are row-invariant), so tokens and logits do not change; small
  // kernels whose cost grew with nt (per-row compute in few threadgroups) spread over the GPU instead. Default since
  // 2026-12-17: plain 1-token decode unchanged within noise on M5 Max and M4 Pro, verify passes 5-10% cheaper
  // (docs/design.md, fast exact mode).
  int rsplit = getenv("QW_RSPLIT") ? atoi(getenv("QW_RSPLIT")) : 1;
  // parallel sorted unique-expert list in route_tg (default 1; QW_PUNIQ=0 turns it off): the same list, built by all
  // threads instead of one
  int puniq = getenv("QW_PUNIQ") ? atoi(getenv("QW_PUNIQ")) : 1;
  int mvh = getenv("QW_MVH") ? atoi(getenv("QW_MVH")) : 0;
  // TILE mode (DX & 0x1000000): 8-row simdgroup-matrix blocks per simdgroup in the tiled dense kernels (1, 2 or 4)
  int tlb = getenv("QW_TLB") ? atoi(getenv("QW_TLB")) : 2;
  // TILE mode on M5+: the tiled kernels that have a tensor-op variant use it (QW_TLNX=1; needs tensor ops)
  int tlnx = getenv("QW_TLNX") ? atoi(getenv("QW_TLNX")) : 0;
  int ecap = getenv("QW_ECAP") ? atoi(getenv("QW_ECAP")) : 0;  // thousandths of the routing weight (ECAP)
  // approximate head (lossy, --fast-head): a 4-bit (8-bit model) or 2-bit (4-bit model) copy of lm_head scores the
  // vocab, the candidates within fh_delta logits of its maximum get exact logits (kernels.metal head_rescore)
  int fhead = getenv("QW_FHEAD") ? atoi(getenv("QW_FHEAD")) : 0;
  double fh_delta = getenv("QW_FHDELTA") ? atof(getenv("QW_FHDELTA")) : -1;  // -1: 4.0 (4-bit copy), 12.0 (2-bit: 8.0 missed once on prose 2K)
  id<MTLBuffer> fhW = nil, fhS = nil, fhB = nil, fhAlog = nil, fhStats = nil;
  // fhead 2 (certified head, exact): per vocab row the bound coefficient of kernels.metal head_cert, and device
  // scratch for its candidate ids and exact logits (NTMAX x vocab each)
  id<MTLBuffer> fhCerr = nil, fhCand = nil, fhCval = nil;
  double fh_build_s = 0;
  void fhead_build() {
    const double t0 = now_s();
    const int PB = bits >= 8 ? 4 : 2, SB = lmhead.bits ? lmhead.bits : bits;
    const size_t G = S.HID / 64, wps = (size_t)S.HID * SB / 32, wpd = (size_t)S.HID * PB / 32;
    if (fh_delta < 0) fh_delta = PB == 4 ? 4.0 : 12.0;
    fhW = mk((size_t)S.VOCAB * wpd * 4, true); fhS = mk((size_t)S.VOCAB * G * 2, true); fhB = mk((size_t)S.VOCAB * G * 2, true);
    fhAlog = mk((size_t)NTMAX * S.VOCAB * 4); fhStats = mk(64, true);
    float* cerr = nullptr;
    if (fhead == 2) {
      fhCerr = mk((size_t)S.VOCAB * 4, true); fhCand = mk((size_t)NTMAX * S.VOCAB * 4); fhCval = mk((size_t)NTMAX * S.VOCAB * 4);
      cerr = (float*)fhCerr.contents;
    }
    memset(fhStats.contents, 0, 64);
    if (!lmhead.buf.contents || !lmhead.sbuf.contents || !lmhead.bbuf.contents) die("--fast-head: lm_head is not CPU-visible");
    if (lmhead.bits && lmhead.bits != bits) die("--fast-head: lm_head is %d-bit, the model %d-bit", lmhead.bits, bits);
    const uint32_t* sw = (const uint32_t*)((const uint8_t*)lmhead.buf.contents + lmhead.w);
    const uint16_t* ss = (const uint16_t*)((const uint8_t*)lmhead.sbuf.contents + lmhead.s);
    const uint16_t* sb = (const uint16_t*)((const uint8_t*)lmhead.bbuf.contents + lmhead.b);
    uint32_t* dw = (uint32_t*)fhW.contents; uint16_t* ds = (uint16_t*)fhS.contents; uint16_t* db = (uint16_t*)fhB.contents;
    auto bf2f = [](uint16_t h) { uint32_t u = (uint32_t)h << 16; float f; memcpy(&f, &u, 4); return f; };
    auto f2bf = [](float f) { uint32_t u; memcpy(&u, &f, 4); u += 0x7fff + ((u >> 16) & 1); return (uint16_t)(u >> 16); };
    const uint32_t smask = (1u << SB) - 1, qmax = (1u << PB) - 1;
    const int NTH = 16;
    std::vector<std::thread> th;
    for (int k = 0; k < NTH; ++k)
      th.emplace_back([&, k]() {
        for (size_t r = k; r < (size_t)S.VOCAB; r += NTH) {
          memset(dw + r * wpd, 0, wpd * 4);
          double e2 = 0, a2 = 0, q2 = 0;
          for (size_t g = 0; g < G; ++g) {
            float v[64], mn = INFINITY, mx = -INFINITY;
            const float sc = bf2f(ss[r * G + g]), bi = bf2f(sb[r * G + g]);
            for (int d = 0; d < 64; ++d) {
              const size_t i = g * 64 + d;
              const uint32_t q = (sw[r * wps + i * SB / 32] >> ((i % (32 / SB)) * SB)) & smask;
              v[d] = fmaf(sc, (float)q, bi);
              mn = std::min(mn, v[d]); mx = std::max(mx, v[d]);
            }
            uint16_t s16 = f2bf(mx > mn ? (mx - mn) / qmax : 1e-6f);
            const uint16_t b16 = f2bf(mn);
            if (!(bf2f(s16) > 0)) s16 = f2bf(1e-6f);  // a step that rounds to 0
            ds[r * G + g] = s16; db[r * G + g] = b16;
            const float s2 = bf2f(s16), b2 = bf2f(b16);
            for (int d = 0; d < 64; ++d) {
              const size_t i = g * 64 + d;
              const long q = std::lround((v[d] - b2) / s2);
              const uint32_t qc = (uint32_t)std::min<long>(std::max<long>(q, 0), qmax);
              dw[r * wpd + i * PB / 32] |= qc << ((i % (32 / PB)) * PB);
              if (cerr) {  // head_cert bound terms, float64: the exact affine value and the copy's
                const uint32_t q0 = (sw[r * wps + i * SB / 32] >> ((i % (32 / SB)) * SB)) & smask;
                const double we = (double)sc * q0 + bi, wq = (double)s2 * qc + b2;
                e2 += (we - wq) * (we - wq);
                const double ae = std::fabs((double)sc * q0) + std::fabs((double)bi), aq = std::fabs((double)s2 * qc) + std::fabs((double)b2);
                a2 += ae * ae; q2 += aq * aq;
              }
            }
          }
          if (cerr) cerr[r] = std::nextafter((float)((std::sqrt(e2) + 3e-4 * (std::sqrt(a2) + std::sqrt(q2))) * (1 + 1e-6)), INFINITY);
        }
      });
    for (auto& t : th) t.join();
    fh_build_s = now_s() - t0;
    fprintf(stderr, "[eryth] fast head: %d-bit copy of lm_head (%.0f MB) built in %.2fs, delta %.2f\n", PB,
            (double)S.VOCAB * (wpd * 4 + G * 4) / 1e6, fh_build_s, fh_delta);
  }
  // tiled: a TILE-mode kernel (DX & 0x1000000) reads each weight once for all nt rows, so it is not split
  void go_rows(const std::string& k, int tgs, int threads, bool tiled = false) {
    if (rsplit > 0 && nt > rsplit && nt % rsplit == 0 && !(tiled && (dx & 0x1000000)))
      dispatch(k + "_" + std::to_string(rsplit), MTLSizeMake(tgs, nt / rsplit, 1), MTLSizeMake(threads, 1, 1), false);
    else
      go(k + sfx(), tgs, threads);
  }
  void setq(const QMat& m, int i) {
    bind(m.buf, m.w, i); bind(m.sbuf, m.s, i + 1); bind(m.bbuf, m.b, i + 2);
  }
  void setsm(size_t off, int i) { bind(small, off * 4, i); }
  // bindings are recorded and applied at dispatch, so profile mode can give every dispatch its own encoder
  struct Bind { __unsafe_unretained id<MTLBuffer> b; size_t off; int idx; int nbytes; };
  std::vector<Bind> pend;
  std::vector<uint8_t> arena;
  void bind(id<MTLBuffer> b, size_t off, int idx) { pend.push_back(Bind{b, off, idx, -1}); }
  void bytes(const void* p, size_t n, int idx) {
    size_t o = arena.size();
    arena.resize(o + n);
    memcpy(arena.data() + o, p, n);
    pend.push_back(Bind{nil, o, idx, (int)n});
  }
  // profiling: one encoder per dispatch with start/end timestamps
  bool profile = false;
  id<MTLCommandBuffer> pcb;
  id<MTLCounterSampleBuffer> csb;
  std::vector<std::string> pnames;
  std::string pname_override;
  static const int PROF_SAMPLES = 4096;  // timestamp slots: two per dispatch
  void open_enc() {
    if (!profile) return;
    MTLComputePassDescriptor* d = [MTLComputePassDescriptor computePassDescriptor];
    int i = (int)pnames.size();
    if (2 * i + 1 >= PROF_SAMPLES) die("profile: more than %d dispatches in one pass", PROF_SAMPLES / 2);
    d.sampleBufferAttachments[0].sampleBuffer = csb;
    d.sampleBufferAttachments[0].startOfEncoderSampleIndex = 2 * i;
    d.sampleBufferAttachments[0].endOfEncoderSampleIndex = 2 * i + 1;
    enc = [pcb computeCommandEncoderWithDescriptor:d];
    [enc useResources:st.bufs.data() count:st.bufs.size() usage:MTLResourceUsageRead];
  }
  void apply() {
    for (auto& x : pend) {
      if (x.nbytes < 0) [enc setBuffer:x.b offset:x.off atIndex:x.idx];
      else [enc setBytes:arena.data() + x.off length:x.nbytes atIndex:x.idx];
    }
    pend.clear();
    arena.clear();
  }
  long ndisp = 0;     // dispatches encoded so far
  double enc_s = 0;   // CPU seconds spent encoding passes
  // timing experiments only (outputs are garbage): QW_NULLK=1 runs an empty kernel in place of every dispatch,
  // QW_SKIP=a,b,... drops the dispatches whose kernel name starts with one of the prefixes
  const char* nullk = getenv("QW_NULLK");
  std::vector<std::string> skips = [] { std::vector<std::string> v; const char* e = getenv("QW_SKIP"); std::string x = e ? e : "", c;
    for (char ch : x + ",") { if (ch == ',') { if (!c.empty()) v.push_back(c); c.clear(); } else c += ch; } return v; }();
  void dispatch(const std::string& k, MTLSize grid, MTLSize tgsz, bool threads, id<MTLBuffer> ind = nil, size_t ind_off = 0) {
    for (auto& x : skips) if (k.compare(0, x.size(), x) == 0) { pend.clear(); arena.clear(); return; }
    ++ndisp;
    if (profile) {
      if (pstage) pstage_cut(k);
      else open_enc();
    }
    id<MTLComputePipelineState> ps = pso(nullk ? std::string("null_k") : k);
    if (tgsz.width * tgsz.height * tgsz.depth > ps.maxTotalThreadsPerThreadgroup)
      die("%s: %zu threads per threadgroup, the pipeline allows %zu", k.c_str(), (size_t)(tgsz.width * tgsz.height * tgsz.depth),
          (size_t)ps.maxTotalThreadsPerThreadgroup);
    [enc setComputePipelineState:ps];
    apply();
    if (ind) [enc dispatchThreadgroupsWithIndirectBuffer:ind indirectBufferOffset:ind_off threadsPerThreadgroup:tgsz];
    else if (threads) [enc dispatchThreads:grid threadsPerThreadgroup:tgsz];
    else [enc dispatchThreadgroups:grid threadsPerThreadgroup:tgsz];
    if (profile && !pstage) { [enc endEncoding]; pnames.push_back(pname_override.empty() ? k : pname_override); pname_override.clear(); }
  }
  // QW_PSTAGE=1 with --profile: one command buffer per run of dispatches of the same stage, each committed and waited
  // for, its GPU time summed per stage: mometal's MOMETAL_QWEN4_PROFILE method, so the two engines' stage times compare
  bool pstage = getenv("QW_PSTAGE") != nullptr, pst_open = false;
  std::string pst_cur;
  std::map<std::string, double> pst_us;
  static std::string stage_of(const std::string& k) {
    auto has = [&](const char* p) { return k.compare(0, strlen(p), p) == 0; };
    if (has("hc_")) return "hc mix";
    if (has("router") || has("moe_")) return "moe";
    if (has("delta_") || has("gnorm")) return "gdn";
    if (has("out_inject")) return "out_inject";
    if (has("attn_") || has("idx_") || has("mm4")) return "attn";
    if (has("lm_head") || has("argmax")) return "head";
    return "other";
  }
  void pstage_flush() {
    if (!pst_open) return;
    [enc endEncoding]; [pcb commit]; wait_ok(pcb, "profile");
    pst_us[pst_cur] += (pcb.GPUEndTime - pcb.GPUStartTime) * 1e6;
    pst_open = false;
  }
  void pstage_cut(const std::string& k) {
    std::string sn = stage_of(k);
    if (pst_open && sn == pst_cur) return;
    pstage_flush();
    pcb = [queue commandBuffer];
    enc = [pcb computeCommandEncoder];
    [enc useResources:st.bufs.data() count:st.bufs.size() usage:MTLResourceUsageRead];
    pst_open = true; pst_cur = sn;
  }
  void go(const std::string& k, int tgs, int threads) {
    dispatch(k, MTLSizeMake(tgs, 1, 1), MTLSizeMake(threads, 1, 1), false);
  }
  void go_threads(const std::string& k, int total, int tgsz) {
    dispatch(k, MTLSizeMake(total, 1, 1), MTLSizeMake(tgsz, 1, 1), true);
  }
  void step_bytes(int i) { bytes(&sp, sizeof(sp), i); }

  // hyper-connection of the nt rows of H starting at row h0 (pre: norm + down/inject projection; post: mix)
  void hc(const QMat& down, const QMat& inj, const QMat& up, size_t norm, id<MTLBuffer> out, int h0 = 0) {
    uint32_t nrows = S.LR + inj.rows;
    const size_t hoff = (size_t)h0 * S.HCD * 2;
    bind(H, hoff, 0); setsm(norm, 1); setq(down, 2);
    if (inj.rows) setq(inj, 5); else setq(down, 5);
    bind(proj, 0, 8); bind(rinv, 0, 9);
    bytes(&nrows, 4, 10); bind(ssq, 0, 11); uint32_t np = nossq ? 0 : ssq_np; bytes(&np, 4, 12); bind(hcx, 0, 13);
    go_rows("hc_pre", (dx & 0x1000000) ? (nrows + 7) / 8 : (nrows + 3) / 4, 128 * hsplit, true);  // TILE: 8 rows per TG
    bind((dx & 0x100000) ? hcx : proj, 0, 0); bind(H, hoff, 1); bind(rinv, 0, 2);
    setsm(norm, 3); setq(up, 4); bind(out, 0, 7);
    go_rows("hc_post", S.HID / 2 / 4, 128, (dx & 0x100000) != 0);  // TILE mode: 8 outputs per TG, the same grid
  }
  // rows per simdgroup of mm4 and lm_head: 8 with the tile matvec (DX & 0x800000), whose row blocks must not straddle
  // two matrices
  int rps() const { return (dx & 0x800000) ? 8 : 4; }
  int mm4_rps() const {  // rows per simdgroup of mm4: the tile spreads 8 rows over MVTK simdgroups
    if (!(dx & 0x800000)) return 4;
    const int k = std::min(getenv("QW_MVTK") ? atoi(getenv("QW_MVTK")) : 4, nsg);
    return std::max(1, 8 / k);
  }
  void mm4_check(const MM4P& p) const {
    for (int i = 0; i < 4; ++i)
      if (p.rows[i] % rps()) die("mm4: %u rows, not a multiple of %d (DX 0x800000)", p.rows[i], rps());
  }
  void mm4(id<MTLBuffer> x, std::vector<std::pair<QMat, id<MTLBuffer>>> mats) {
    MM4P p{}; p.K = mats[0].first.K;
    int total = 0;
    for (size_t i = 0; i < 4; ++i) {
      const auto& m = mats[std::min(i, mats.size() - 1)];
      p.rows[i] = i < mats.size() ? m.first.rows : 0;
      total += p.rows[i];
      setq(m.first, 2 + 4 * i); bind(m.second, 0, 5 + 4 * i);
    }
    bind(x, 0, 0); bytes(&p, sizeof(p), 1);
    mm4_check(p);
    go("mm4" + sfx(), (total / mm4_rps() + nsg - 1) / nsg, 32 * nsg);
  }
  void out_inject(int xm, id<MTLBuffer> x, size_t normw, const QMat& w) {
    bind(x, 0, 0); bind(zb, 0, 1); setsm(xm ? normw : 0, 2);
    setq(w, 3); bind(H, 0, 6); bind((dx & 0x100000) ? hcx : proj, 0, 7); bind(ssq, 0, 8);
    const bool tl = (dx & 0x1000000) && xm == 0;  // TILE mode: 8 rows (and sum-of-squares partial) per threadgroup
    if (xm == 0) go_rows("out_inject_0", tl ? S.HID / 8 : S.HID / 4, 32 * 4, true);
    else go("out_inject_" + std::to_string(xm) + sfx(), S.HID / 4, 32 * 4);
    ssq_np = tl ? S.HID / 8 : S.HID / 4;
  }

  void layer(int li) { block(L[li], li); }
  // one decoder block over the nt rows of H; li is the layer index (PLE, probes, dumps), -1 for the MTP block
  void block(Layer& l, int li) {
    if (li == probe_layer) snap(0);
    if (li == S.PLE_LAYER) {
      bind(hist, 0, 0); bind(pleTabs, 0, 1); bind(emb, 0, 2);
      step_bytes(3); bytes(&pleP, sizeof(pleP), 4);
      go("ple_embed" + sfx(), nt * S.PLE_HEADS, 32);
      mm4(emb, {{ple_key, pk}, {ple_val, pv}});
      bind(pk, 0, 0); bind(pv, 0, 1); bind(H, 0, 2);
      setsm(ple_mk, 3); setsm(ple_mq, 4); setsm(ple_mc, 5); setsm(ple_cw, 6);
      bind(pconv, 0, 7); bind(ppend, 0, 8); step_bytes(9); bind(ssq, 0, 10);
      go("ple_mix" + sfx(), 1, 1024);
      ssq_np = 1;
    }
    if (has_df && li >= 0 && df_from != INT_MAX && df_slot_of[li] >= 0 && df_tapmode == 1)
      df_capture(H, sp.pos0, nt, S.HCD, df_slot_of[li], true);
    hc(l.hcA_down, l.hcA_inj, l.hcA_up, l.hcA_norm, mixed);
    if (has_df && li >= 0 && df_from != INT_MAX && df_slot_of[li] >= 0 && df_tapmode != 1)
      df_capture(mixed, sp.pos0, nt, S.HID, df_slot_of[li], false);
    if (l.linear) {
      size_t bf = 2;
      bind(mixed, 0, 0);
      setq(l.qkv, 1); setq(l.z, 4); setq(l.b, 7); setq(l.a, 10); setsm(l.d_convw, 13);
      bind(dconv, (size_t)l.lin_idx * (S.CONVK - 1) * S.CONVD * bf, 14);
      bind(conv_out, 0, 15);
      bind(dpend, (size_t)l.lin_idx * NTMAX * S.CONVD * bf, 16);
      bind(zb, 0, 17); bind(ba, 0, 18); step_bytes(19);
      if ((dx & 0x1000000) && nax && tlnx) go("delta_in_nx" + sfx(), (S.CONVD + S.VALD + 2 * S.NVH) / 64, 128);  // tensor ops, 64 rows/TG
      else {
        const int rs = (dx & 0x1000000) ? 8 * tlb : 4;  // TILE mode: 8 tlb rows per simdgroup
        const int rows = S.CONVD + S.VALD + 2 * S.NVH;  // qkv, z, b and a
        go("delta_in" + sfx(), rows / rs / nsg + (rows / rs % nsg ? 1 : 0), 32 * nsg);
      }
      bind(conv_out, 0, 0); bind(ba, 0, 1); setsm(l.d_A, 2); setsm(l.d_dt, 3);
      size_t SL = state_bytes();
      bind(dstate, (size_t)l.lin_idx * NSLOT * SL, 4);
      bind(yb, 0, 5); step_bytes(6);
      if (dx & 4096) {  // gated norm done by the last threadgroup of each head
        bind(zb, 0, 7); setsm(l.d_normw, 8); bind(gx, 0, 9); bind(fcnt, 0, 10);
        go("delta_stepg" + sfx(), S.NVH * 4, 256);
      } else {
        go("delta_step" + sfx(), S.NVH * 4, 256);
        bind(yb, 0, 0); bind(zb, 0, 1); setsm(l.d_normw, 2); bind(gx, 0, 3);
        go("gnorm" + sfx(), (nt * S.NVH + 7) / 8, 256);
      }
      out_inject(0, gx, 0, l.out);
    } else {
      int ai = l.att_idx;
      mm4(mixed, {{l.q, qraw}, {l.k, kraw}, {l.v, vraw}, {l.idx, iraw}});
      bind(qraw, 0, 0); bind(kraw, 0, 1); bind(vraw, 0, 2);
      bind(iraw, 0, 3); setsm(l.qn, 4); setsm(l.kn, 5); setsm(l.iqn, 6); setsm(l.ikn, 7);
      bind(invf, 0, 8); bind(Qb, 0, 9);
      bind(Kc[ai], 0, 10); bind(Vc[ai], 0, 11); bind(IQ, 0, 12);
      bind(IK[ai], 0, 13); bind(BK[ai], 0, 14); step_bytes(15);
      go("attn_prep" + sfx(), nt * (S.NQH + S.NKV + S.IH) + 1, 32);
      int nb_last = (sp.pos0 + nt) / S.CR;
      if (nb_last > S.BTOPK) {
        uint32_t tpt = (nb_last + 255) / 256;
        bind(IQ, 0, 0); bind(BK[ai], 0, 1); bind(scores, 0, 2);
        step_bytes(3); bytes(&tpt, 4, 4);
        go("idx_score" + sfx(), nt * tpt, 256);
        bind(scores, 0, 0); bind(sel, 0, 1); step_bytes(2);
        go("idx_topk" + sfx(), nt, 1024);
      }
      bind(Qb, 0, 0); bind(Kc[ai], 0, 1); bind(Vc[ai], 0, 2);
      bind(sel, 0, 3); bind(Ob, 0, 4); bind(ML, 0, 5); step_bytes(6);
      go("attn_decode" + sfx(), nt * S.NKV * NSPLIT, 256);
      bind(Ob, 0, 0); bind(ML, 0, 1); bind(qraw, 0, 2);
      bind(attn_x, 0, 3);
      go("attn_combine" + sfx(), nt * S.NQH, 256);
      out_inject(0, attn_x, 0, l.o);
    }
    if (li == probe_layer) snap(1);
    if (li >= 0) dump_h(H, (size_t)(nt - 1) * S.HCD * 2, 2 * li);
    hc(l.hcM_down, l.hcM_inj, l.hcM_up, l.hcM_norm, mixed);
    // router (each layer keeps its own routing record, so the host can read u(NT) after a pass)
    const size_t ro = (size_t)(li >= 0 ? li : S.NLAYER) * ROUTE_STRIDE;
    bind(mixed, 0, 0);
    if (l.router_dense) { bind(l.rd_buf, l.rd_off, 1); setq(l.sgate, 2); }
    else { bind(small, 0, 1); setq(l.router_q, 2); }
    setq(l.sgate, 5); bind(logits_r, 0, 8); bind(route, ro, 9); bind(rdone, 0, 10);
    // dx & 256: the shared expert's gate/up runs as FFN/4/nsg extra threadgroups of the router dispatch
    setq(l.sg_, 11); setq(l.su, 14); bind(hout, 0, 17);
    go(std::string("router_") + (l.router_dense ? "1" : "0") + sfx(),
       (S.NE / 4 + 1 + nsg - 1) / nsg + ((dx & 256) ? S.FFN / ((dx & 0x1000000) ? 8 : 4) / nsg : 0), 32 * nsg);
    // gate/up (routing was computed by the router's last threadgroup)
    bind(mixed, 0, 0); bind(route, ro, 1);
    setq(l.eg, 2); setq(l.eu, 5); setq(l.sg_, 8); setq(l.su, 11);
    bind(hout, 0, 14);
    int rbk = S.FFN / (gusg * ((dx & 0x2000000) ? 8 : gur));  // TILE MoE (DX & 0x2000000): 8 gate/up rows per simdgroup
    go("moe_gate_up" + sfx(), (S.TOPK * nt + ((dx & 256) ? 0 : 1)) * rbk, 32 * gusg);
    bind(hout, 0, 0); bind(route, ro, 1); setq(l.ed, 2); setq(l.sd, 5);
    bind(H, 0, 8); bind((dx & 0x100000) ? hcx : proj, 0, 9); bind(ssq, 0, 10);
    go("moe_down" + sfx(), (dx & 0x2000000) ? S.HID / 8 : S.HID / 4, 32 * mdsg);  // TILE MoE: 8 rows per threadgroup
    ssq_np = (dx & 0x2000000) ? S.HID / 8 : S.HID / 4;
    if (li == probe_layer) snap(2);
    if (li >= 0) dump_h(H, (size_t)(nt - 1) * S.HCD * 2, 2 * li + 1);
  }

  // Encode one forward pass of nt tokens at positions pos0.. into cb. tokens come from tok_in (or the
  // previous argmax when chain). The argmax of every token lands in amax[ring_slot*8 + t].
  void encode_pass(id<MTLCommandBuffer> cb, int nt_, int pos0, int smode, bool chain, int chain_slot, int out_slot,
                   bool want_head, bool write_logits) {
    double t0 = now_s();
    encode_pass_(cb, nt_, pos0, smode, chain, chain_slot, out_slot, want_head, write_logits);
    enc_s += now_s() - t0;
  }
  void encode_pass_(id<MTLCommandBuffer> cb, int nt_, int pos0, int smode, bool chain, int chain_slot, int out_slot,
                    bool want_head, bool write_logits) {
    nt = nt_;
    sp = StepP{pos0, nt, cur, smode, NSLOT, chain ? 1 : 0, maxctx, write_logits ? 1 : 0, pending_commit, NTMAX};
    pcb = cb;
    if (!profile) {
      enc = [cb computeCommandEncoder];
      [enc useResources:st.bufs.data() count:st.bufs.size() usage:MTLResourceUsageRead];
    }
    if (pending_commit > 0) {
      uint32_t nl = nlin;
      bind(dconv, 0, 0); bind(dpend, 0, 1);
      bind(pconv, 0, 2); bind(ppend, 0, 3); step_bytes(4);
      bytes(&nl, 4, 5);
      go_threads("commit", (nlin + 1) * S.CONVD, 256);
    }
    setq(embed, 0); bind(tok_in, tok_off, 3); bind(amax, chain_slot * 32, 4);
    bind(hist, 0, 5); bind(H, 0, 6); step_bytes(7); bind(ssq, 0, 8);
    go_threads("embed" + sfx(), nt * S.HID, 256);
    ssq_np = S.HID / 256;
    for (int li = 0; li < S.NLAYER; ++li) {
      layer(li);
      if (dump_layers && !profile) {
        [enc endEncoding];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:H sourceOffset:(size_t)(nt - 1) * S.HCD * 2 toBuffer:dumpbuf destinationOffset:(size_t)li * S.HCD * 2 size:S.HCD * 2];
        [bl endEncoding];
        enc = [cb computeCommandEncoder];
        [enc useResources:st.bufs.data() count:st.bufs.size() usage:MTLResourceUsageRead];
      }
    }
    if (want_head) {
      QMat jd; jd.rows = 0;
      hc(mix_down, jd, mix_up, mix_norm, fx);
      uint32_t voc = S.VOCAB;
      if (fhead && fhW) {  // approximate pre-head, then exact logits for the candidates (lossy, --fast-head)
        StepP s2 = sp; s2.write_logits = 1;
        bind(fx, 0, 0); bind(fhW, 0, 1); bind(fhS, 0, 2); bind(fhB, 0, 3); bind(part, 0, 4);
        bind(fhAlog, 0, 5); bytes(&s2, sizeof(s2), 6); bytes(&voc, 4, 7);
        go("lm_headq" + sfx(), lm_ntg, 32 * nsg);
        if (fhead == 2) {  // certified candidates (exact; ERYTH_TILE builds)
          bind(fx, 0, 0); setq(lmhead, 1); bind(fhAlog, 0, 4); bind(logits, 0, 5); step_bytes(6);
          bind(amax, out_slot * 32, 7); bind(fhStats, 0, 8); bytes(&voc, 4, 9); bind(fhCerr, 0, 10);
          bind(fhCand, 0, 11); bind(fhCval, 0, 12);
          go("head_cert", nt, 1024);
        } else {  // candidates within fh_delta of the approximate maximum
          uint32_t ntg = lm_ntg; float dl = (float)fh_delta;
          bind(fx, 0, 0); setq(lmhead, 1); bind(part, 0, 4); bind(fhAlog, 0, 5); bind(logits, 0, 6); step_bytes(7);
          bytes(&ntg, 4, 8); bytes(&dl, 4, 9); bind(amax, out_slot * 32, 10); bind(fhStats, 0, 11); bytes(&voc, 4, 12);
          go("head_rescore", nt, 1024);
        }
      } else {
      bind(fx, 0, 0); setq(lmhead, 1); bind(part, 0, 4);
      bind(logits, 0, 5); step_bytes(6); bytes(&voc, 4, 7);
      go("lm_head" + sfx(), lm_ntg, 32 * nsg);
      uint32_t ntg = lm_ntg;
      bind(part, 0, 0); bind(amax, out_slot * 32, 1); bytes(&ntg, 4, 2);
      go("argmax_final", nt, 1024);
      }
    }
    if (!profile) [enc endEncoding];
    // host-side bookkeeping for the next pass (caller fixes cur/pending for verify passes)
    pending_commit = nt;
    if (smode == 1) cur = (cur + 1) % NSLOT;
  }

  // ------------------------------------------------------------ MTP passes
  // MTP entry p (its KV at position p) pairs the target's final state at p with token p+1, so the entry of the last
  // fed position waits for the next token: hkeep row 0 keeps that state (mtp_pend = 1 between calls).
  id<MTLBuffer> mtpE, mtpHn, hkeep, mtp_tok, mtp_logits;
  int mtp_pend = 0;
  void begin(id<MTLCommandBuffer> cb) {
    pcb = cb;
    enc = [cb computeCommandEncoder];
    [enc useResources:st.bufs.data() count:st.bufs.size() usage:MTLResourceUsageRead];
  }
  void end() { [enc endEncoding]; }
  void copy_buf(id<MTLBuffer> src, size_t so, id<MTLBuffer> dst, size_t dof, size_t nbytes) {
    bind(src, so, 0); bind(dst, dof, 1);
    go_threads("copy_u4", (int)(nbytes / 16), 256);
  }
  // Encode the MTP block (into the open encoder) over nr rows at positions pos0..pos0+nr-1: target states from hs
  // (rows of HCD bf16 at hs_off), the token after each row from tk (ints at tk_off). With head, the MTP mixer,
  // lm_head and argmax of the last row: the token lands in out (at out_off) and, with write_logits, its logits in
  // mtp_logits row lrow. Afterwards H holds the MTP block's own output state (what a chained draft step reads).
  void encode_mtp(int nr, int pos0, id<MTLBuffer> hs, size_t hs_off, id<MTLBuffer> tk, size_t tk_off, bool head = false,
                  id<MTLBuffer> out = nil, size_t out_off = 0, bool write_logits = false, int lrow = 0) {
    for (int r0 = 0; r0 < nr;) {  // passes of 8, 4 or 1-3 rows (the NT instantiations)
      int c = nr - r0 >= 8 ? 8 : nr - r0 >= 4 ? 4 : nr - r0;
      nt = c;
      sp = StepP{pos0 + r0, c, cur, 0, NSLOT, 0, maxctx, write_logits ? 1 : 0, 0, NTMAX};
      setq(embed, 0); bind(tk, tk_off + (size_t)r0 * 4, 3); bind(hs, hs_off + (size_t)r0 * S.HCD * 2, 4);
      setsm(mtp_me, 5); setsm(mtp_mh, 6); bind(mtpE, 0, 7); bind(mtpHn, 0, 8);
      go("mtp_in", c, 1024);
      bind(mtpE, 0, 0); bind(mtpHn, 0, 1); setq(mtp_fce, 2); setq(mtp_fch, 5); bind(H, 0, 8);
      go("mtp_fuse" + sfx(), S.HID / 4 / nsg, 32 * nsg);
      ssq_np = 0;  // the fused state has no published sum-of-squares partials: hc_pre reads H
      block(mtpL, -1);
      r0 += c;
    }
    if (!head) return;
    const int last = nt - 1;
    nt = 1;
    sp.nt = 1;
    ssq_np = 0;
    QMat jd; jd.rows = 0;
    hc(mtp_mixd, jd, mtp_mixu, mtp_mixn, fx, last);
    uint32_t voc = S.VOCAB;
    bind(fx, 0, 0); setq(lmhead, 1); bind(part, 0, 4);
    bind(mtp_logits, (size_t)lrow * S.VOCAB * 4, 5); step_bytes(6); bytes(&voc, 4, 7);
    go("lm_head_1", lm_ntg, 32 * nsg);
    uint32_t ntg = lm_ntg;
    bind(part, 0, 0); bind(out, out_off, 1); bytes(&ntg, 4, 2);
    go("argmax_final", 1, 1024);
  }
  // the pending MTP entry (last fed position, pos) once the token after it is known
  void mtp_flush_pending(int tok, int pos) {
    if (!has_mtp || mtp_pend == 0) return;
    ((int*)mtp_tok.contents)[0] = tok;
    id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
    begin(cb);
    encode_mtp(1, pos, hkeep, 0, mtp_tok, 0);
    end();
    [cb commit];
    wait_ok(cb, "mtp");
    mtp_pend = 0;
  }
  // The end of a generate with pend MTP rows waiting (hkeep rows [0, pend), the last of them at position pos_end - 1;
  // toks[r] follows row r): enter all but the last, which moves to hkeep row 0 and waits for the next token. Between
  // calls at most one row waits: the callers hold only that row's token (mtp_flush_pending, the generate loops).
  int mtp_settle(int pend, const std::vector<int>& toks, int pos_end) {
    if (pend <= 1) return pend;
    if (pend > NTMAX || (int)toks.size() < pend - 1) die("mtp: %d pending rows, %zu tokens", pend, toks.size());
    for (int r = 0; r < pend - 1; ++r) ((int*)mtp_tok.contents)[r] = toks[r];
    id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
    begin(cb);
    encode_mtp(pend - 1, pos_end - pend, hkeep, 0, mtp_tok, 0);
    copy_buf(hkeep, (size_t)(pend - 1) * S.HCD * 2, hkeep, 0, S.HCD * 2);
    end();
    [cb commit];
    wait_ok(cb, "mtp");
    return 1;
  }

  // ------------------------------------------------------------ DFlash 2 passes (into the open encoder)
  void df_bytes(const DFP& p, int i) { bytes(&p, sizeof(p), i); }
  DFP dfp(int rows) { DFP p{}; p.rows = rows; p.W = df_W; p.eps = df_eps; p.mask_tok = df_mask; p.src_ld = S.HID; p.dst_ld = S.HID; p.cols = S.HID; return p; }
  // mm4 with an input offset, over nt rows (nt is set by the caller)
  void mm4o(id<MTLBuffer> x, size_t xoff, std::vector<std::pair<QMat, id<MTLBuffer>>> mats) {
    MM4P p{}; p.K = mats[0].first.K;
    int total = 0;
    for (size_t i = 0; i < 4; ++i) {
      const auto& m = mats[std::min(i, mats.size() - 1)];
      p.rows[i] = i < mats.size() ? m.first.rows : 0;
      total += p.rows[i];
      setq(m.first, 2 + 4 * i); bind(m.second, 0, 5 + 4 * i);
    }
    bind(x, xoff, 0); bytes(&p, sizeof(p), 1);
    mm4_check(p);
    const int mb = mats[0].first.bits;  // a 4-bit drafter next to a wider model has its own 4-bit matvecs
    go((mb != bits ? "mm4b" + std::to_string(mb) : std::string("mm4")) + sfx(), (total / mm4_rps() + nsg - 1) / nsg, 32 * nsg);
  }
  // copy the tapped features of target rows (rows of src at stride src_ld bf16) into capture rows; mean: HC mean
  void df_capture(id<MTLBuffer> src, int pos0, int rows, size_t src_ld, int slot, bool mean) {
    int s = std::max(pos0, df_from) - pos0;
    if (s >= rows) return;
    DFP p = dfp(rows - s); p.src_ld = (uint32_t)src_ld; p.dst_ld = 5 * S.HID; p.cols = S.HID;
    bind(src, (size_t)s * src_ld * 2, 0); bind(df_dst, ((size_t)(pos0 + s - df_from) * 5 * S.HID + (size_t)slot * S.HID) * 2, 1); df_bytes(p, 2);
    go_threads(mean ? "df_hcmean" : "df_copy2d", (rows - s) * S.HID, 256);
  }
  // enter n captured rows (capture rows r0.., positions pos0..) into the drafter's KV ring: fc, hidden_norm, k/v
  void encode_df_inject(int n, int pos0, id<MTLBuffer> cap, int r0) {
    for (int i = 0; i < n;) {
      int c = std::min(NTMAX, n - i);
      nt = c;
      mm4o(cap, (size_t)(r0 + i) * 5 * S.HID * 2, {{df_fc, dfT}});
      DFP p = dfp(c);
      bind(dfT, 0, 0); setsm(df_hnorm, 1); bind(dfXn, 0, 2); df_bytes(p, 3);
      go("df_norm_b", c, 256);
      for (int li = 0; li < 5; ++li) {
        DFLayer& l = DL[li];
        mm4o(dfXn, 0, {{l.k, dfK}, {l.v, dfV}});
        DFP q = dfp(c); q.side = 1; q.pos0 = pos0 + i;
        const size_t ro = (size_t)li * df_W * 2 * 128 * 2;
        bind(dfQ, 0, 0); bind(dfK, 0, 1); bind(dfV, 0, 2); setsm(l.qn, 3); setsm(l.kn, 4); setsm(df_invf, 5);
        bind(dfQo, 0, 6); bind(dfRK, ro, 7); bind(dfRV, ro, 8); df_bytes(q, 9);
        go("df_qkv", c * 4, 32);
      }
      i += c;
    }
    df_n = pos0 + n;
  }
  // draft nd tokens after the anchor tok_in[0] (at position df_n): they land in tok_in[1..nd]
  void encode_df_draft(int nd) {
    const int rows = nd + 1;
    nt = rows;
    const int P = df_n;
    DFP p = dfp(rows); p.pos0 = P; p.nctx = P;
    setq(embed, 0); bind(tok_in, 0, 3); bind(dfH, 0, 4); df_bytes(p, 5);
    go("df_embed", rows, 256);
    for (int li = 0; li < 5; ++li) {
      DFLayer& l = DL[li];
      const size_t ro = (size_t)li * df_W * 2 * 128 * 2;
      // attention half
      bind(dfH, 0, 0); setsm(l.in_norm, 1); bind(dfXn, 0, 2); df_bytes(p, 3);
      go("df_norm_f", rows, 256);
      mm4o(dfXn, 0, {{l.akp, dfDyn}});
      DFP c0 = p; c0.side = 0;
      bind(dfXn, 0, 0); bind(dfDyn, 0, 1); setsm(l.abase, 2); bind(dfXc, 0, 3); bind(dfH, 0, 4); df_bytes(c0, 5);
      go_threads("df_conv", rows * S.HID, 256);
      mm4o(dfXc, 0, {{l.q, dfQ}, {l.k, dfK}, {l.v, dfV}});
      bind(dfQ, 0, 0); bind(dfK, 0, 1); bind(dfV, 0, 2); setsm(l.qn, 3); setsm(l.kn, 4); setsm(df_invf, 5);
      bind(dfQo, 0, 6); bind(dfKb, 0, 7); bind(dfVb, 0, 8); df_bytes(c0, 9);
      go("df_qkv", rows * 20, 32);
      bind(dfQo, 0, 0); bind(dfRK, ro, 1); bind(dfRV, ro, 2); bind(dfKb, 0, 3); bind(dfVb, 0, 4);
      bind(dfOp, 0, 5); bind(dfML, 0, 6); df_bytes(p, 7);
      go("df_attn", rows * 2 * 8, 256);
      bind(dfOp, 0, 0); bind(dfML, 0, 1); bind(dfAo, 0, 2); df_bytes(p, 3);
      go("df_attn_combine", rows * 16, 128);
      mm4o(dfAo, 0, {{l.o, dfO}});
      DFP c1 = p; c1.side = 1;
      bind(dfO, 0, 0); bind(dfDyn, 0, 1); setsm(l.abase, 2); bind(dfXc, 0, 3); bind(dfH, 0, 4); df_bytes(c1, 5);
      go_threads("df_conv", rows * S.HID, 256);
      // MLP half
      bind(dfH, 0, 0); setsm(l.post_norm, 1); bind(dfXn, 0, 2); df_bytes(p, 3);
      go("df_norm_f", rows, 256);
      mm4o(dfXn, 0, {{l.mkp, dfDyn}});
      bind(dfXn, 0, 0); bind(dfDyn, 0, 1); setsm(l.mbase, 2); bind(dfXc, 0, 3); bind(dfH, 0, 4); df_bytes(c0, 5);
      go_threads("df_conv", rows * S.HID, 256);
      mm4o(dfXc, 0, {{l.gate, dfGt}, {l.up, dfUp}});
      bind(dfGt, 0, 0); bind(dfUp, 0, 1); bind(dfAct, 0, 2); df_bytes(p, 3);
      go_threads("df_swiglu", rows * 6144, 256);
      mm4o(dfAct, 0, {{l.down, dfO}});
      bind(dfO, 0, 0); bind(dfDyn, 0, 1); setsm(l.mbase, 2); bind(dfXc, 0, 3); bind(dfH, 0, 4); df_bytes(c1, 5);
      go_threads("df_conv", rows * S.HID, 256);
    }
    bind(dfH, 0, 0); setsm(df_fnorm, 1); bind(dfXn, 0, 2); df_bytes(p, 3);
    go("df_norm_f", rows, 256);
    // the target's lm_head on rows 1..nd, argmax into tok_in[1..nd]. Drafts only need to be likely, not exact, so
    // only the first df_vocab token ids are scored (QW_DFVOCAB, default 65536: BPE ids are roughly in merge order, and
    // ids below 65536 are 98.8% of the tokens the 8-bit model generated on the canonical, code and prose prompts),
    // a quarter of the head's bytes. A draft outside them is simply wrong; the verify pass decides every token.
    nt = nd;
    sp = StepP{P + 1, nd, cur, 0, NSLOT, 0, maxctx, 0, 0, NTMAX};
    uint32_t voc = (uint32_t)std::min(std::max(df_vocab, rps() * nsg), S.VOCAB);
    const int dntg = ((int)voc / rps() + nsg - 1) / nsg;
    const bool sel = df_has_sel && df_sel;
    if (sel) sp.write_logits = 1;  // the selector takes each slot's top 16
    bind(dfXn, (size_t)S.HID * 2, 0); setq(lmhead, 1); bind(part, 0, 4);
    bind(logits, 0, 5); step_bytes(6); bytes(&voc, 4, 7);
    go("lm_head" + sfx(), dntg, 32 * nsg);
    if (sel) {
      bind(logits, 0, 0); bind(dfCand, 0, 1); bind(dfUn, 0, 2); bytes(&voc, 4, 3);
      go("df_topk", nd, 1024);
      mm4o(dfXn, (size_t)S.HID * 2, {{df_selp, dfHp}});
      uint32_t ndu = nd;
      bind(df_selA, 0, 0); bind(df_selB, 0, 1); bind(dfHp, 0, 2); bind(dfCand, 0, 3); bind(dfUn, 0, 4);
      bind(tok_in, 0, 5); bytes(&ndu, 4, 6);
      go("df_walk", 1, 256);
      return;
    }
    uint32_t ntg = dntg;
    bind(part, 0, 0); bind(tok_in, 4, 1); bytes(&ntg, 4, 2);
    go("argmax_final", nd, 1024);
  }

  // ------------------------------------------------------------ batched prefill: chunks of up to CMAX tokens per pass
  // Dense projections, hyper-connections, router and experts run as simdgroup-matrix matmuls over the whole chunk;
  // MoE pairs are grouped by expert so each expert's weights are read once per chunk tile; the gated-delta
  // recurrence, attention (dense and QSA sparse) and all norms/roundings reuse the decode math per token.
  int CMAX = getenv("QW_CMAX") ? atoi(getenv("QW_CMAX")) : 2048;
  int PMIN = getenv("QW_PMIN") ? atoi(getenv("QW_PMIN")) : 16;  // shorter prompts use the 8-token passes
  int prefill_mode = getenv("QW_PREFILL") ? (std::string(getenv("QW_PREFILL")) == "old" ? 1 : 2) : 0;
  static const int ATT_SUB = 128, BMG = 32;
  bool pb_ready = false;
  id<MTLBuffer> pTok, pH, pSsq, pRinv, pProj, pUp, pMixed, pQkv, pConv, pZ, pBa, pY, pGx, pBr, pK, pV, pIr, pQ, pIQ, pAx;
  id<MTLBuffer> pO, pML, pSel, pScores, pEmb, pPk, pPv, pPend, pSg, pLog, pRe, pRsc, pRsh, pList, pTiles, pArgs, pHout, pYd;
  void ensure_pbuf() {
    if (pb_ready) return;
    const size_t C = CMAX, bf = 2;
    pTok = mk((C + 1) * 4, true); pH = mk(C * S.HCD * bf); pSsq = mk(C * S.NHC * SSQS * 4); pRinv = mk(C * S.NHC * 4);
    pProj = mk(C * S.PROJW * 4); pUp = mk(C * S.HCD * bf); pMixed = mk(C * S.HID * bf); pQkv = mk(C * S.CONVD * bf);
    pConv = mk(C * S.CONVD * bf); pZ = mk(C * S.VALD * bf); pBa = mk(C * 2 * S.NVH * bf); pY = mk(C * S.VALD * bf); pGx = mk(C * S.VALD * bf);
    pBr = mk(C * S.HID * bf); pK = mk(C * S.NKV * S.HD * bf); pV = mk(C * S.NKV * S.HD * bf); pIr = mk(C * (S.IH + 1) * S.IHD * bf);
    pQ = mk(C * S.NQH * S.HD * bf); pIQ = mk(C * S.IH * S.IHD * bf); pAx = mk(C * S.NQH * S.HD * bf);
    pO = mk((size_t)ATT_SUB * S.NQH * NSPLIT * S.HD * 4); pML = mk((size_t)ATT_SUB * S.NQH * NSPLIT * 2 * 4);
    pSel = mk((size_t)ATT_SUB * S.BTOPK * 4); pScores = mk((size_t)ATT_SUB * (maxctx / S.CR) * 4);
    pEmb = mk(C * S.HID * bf); pPk = mk(C * S.HCD * bf); pPv = mk(C * S.HID * bf); pPend = mk(C * S.HCD * bf); pSg = mk(C * S.NHC * 4);
    pLog = mk(C * (S.NE + 1) * 4); pRe = mk(C * S.TOPK * 4); pRsc = mk(C * S.TOPK * 4); pRsh = mk(C * 4);
    pList = mk(C * S.TOPK * 4); pTiles = mk((C * S.TOPK / BMG + S.NE + 1) * 16); pArgs = mk(64);
    pHout = mk(C * (S.TOPK + 1) * S.FFN * bf); pYd = mk(C * (S.TOPK + 1) * S.HID * bf); pPart = mk(PART_BYTES);
    pb_ready = true;
  }
  struct QPh { uint64_t ew, es; uint32_t M, N, K, ldx, ldy, xmul, xadd, ymul, yadd, xdiv, ks; };
  static QPh qp(int M, int N, int K, int ldx, int ldy) { return QPh{0, 0, (uint32_t)M, (uint32_t)N, (uint32_t)K, (uint32_t)ldx, (uint32_t)ldy, 1, 0, 1, 0, 1, 1}; }
  id<MTLBuffer> pPart;
  static const size_t PART_BYTES = (size_t)32 << 20;
  // k: kernel host name; em 2 tiles are 32 outputs wide; args_off >= 0: grouped, indirect dispatch
  void qmm(const char* k, int bm, id<MTLBuffer> X, size_t xo, const QMat& w, const QMat* w2, id<MTLBuffer> Y, size_t yo,
           const QPh& q, size_t mult = 0, long args_off = -1) {
    if (!strcmp(k, "qmm_x") && getenv("QW_BM32")) { k = "qmm_x32"; bm = 32; }
    // split K when the output has too few tiles to fill the GPU (EM 0/1, non-grouped)
    QPh q2 = q;
    bool em2 = !strcmp(k, "qmm_gu") || !strncmp(k, "qmm_gug", 7);
    bool em01 = !em2 && strcmp(k, "qmm_pair") && args_off < 0;

    if (em01 && !getenv("QW_NOSPLITK")) {
      // depends on N and K only, so a row's arithmetic is the same whatever the chunk size (prefill A+B in one
      // call gives the same bits as A then B)
      int ntile = (q.N + 63) / 64, ks = 1;
      const int kstep = nax ? nbk : 32;  // each K slice a whole number of K steps
      // fast verify (pverify, 1..8 rows): one row tile, so split K much further to fill the GPU (fvk_tg threadgroups,
      // K slices down to fvk_min); the partials then hold only C rows
      const int tg_goal = pverify ? fvk_tg : 16, kmin = pverify ? fvk_min : 256;
      const size_t prow = pverify ? (size_t)q.M : (size_t)CMAX;
      while (ntile * ks < tg_goal && q.K / (ks * 2) >= (uint32_t)kmin && (q.K / (ks * 2)) % kstep == 0 &&
             (size_t)ks * 2 * prow * q.N * 4 <= PART_BYTES) ks *= 2;
      if (ks > 1 && (size_t)ks * prow * q.N * 4 > PART_BYTES) die("split-K partials exceed %zu bytes", PART_BYTES);
      q2.ks = ks;
    }
    bind(X, xo, 0); setq(w, 1);
    if (w2) setq(*w2, 4); else setq(w, 4);
    if (q2.ks > 1) bind(pPart, 0, 7); else bind(Y, yo, 7);
    bytes(&q2, sizeof(q2), 8); bind(pRinv, 0, 9); setsm(mult, 10); bind(pList, 0, 11); bind(pTiles, 0, 12);
    bind(pArgs, 0, 13);
    // grouped: worst-case tile count (every expert one partial tile plus full tiles); idle tiles exit at once
    int ty = args_off >= 0 ? nt * S.TOPK / bm + S.NE : (q.M + bm - 1) / bm;
    MTLSize grid = MTLSizeMake((q.N + (em2 ? 31 : 63)) / (em2 ? 32 : 64), ty, q2.ks);
    // profile names: kernel + output width, so the per-family table separates the projections
    std::string name = k;
    if (nax) name += "_n";
    if (profile) pname_override = name + "." + std::to_string(q.N) + "x" + std::to_string(q.K) + "_";
    dispatch(name, grid, MTLSizeMake(128, 1, 1), false);
    if (q2.ks > 1) {
      uint32_t em = !strcmp(k, "qmm_hc") || !strcmp(k, "qmm_f") || !strcmp(k, "qmm_fd") ? 1 : 0;
      bind(pPart, 0, 0); bind(Y, yo, 1); bytes(&q2, sizeof(q2), 2); bytes(&em, 4, 3);
      go_threads("ksum_p", q.M * q.N, 256);
    }
  }
  void hc_p(int C, uint32_t npart, const QMat& down, const QMat& inj, const QMat& up, size_t norm, id<MTLBuffer> out) {
    bind(pH, 0, 0); bind(pSsq, 0, 1); bind(pRinv, 0, 2); bytes(&npart, 4, 3);
    go("hc_rinv_p", C, 128);
    size_t rowb = (size_t)S.HCD * bits / 8;
    if (inj.rows && inj.buf == down.buf && inj.sbuf == down.sbuf && inj.bbuf == down.bbuf && inj.w == down.w + S.LR * rowb && inj.s == down.s + S.LR * (S.HCD / 64) * 2 &&
        inj.b == down.b + S.LR * (S.HCD / 64) * 2) {
      QMat both = down; both.rows = S.LR + inj.rows;
      qmm("qmm_hc", 64, pH, 0, both, nullptr, pProj, 0, qp(C, S.LR + inj.rows, S.HCD, S.HCD, S.PROJW), norm);
    } else {
      qmm("qmm_hc", 64, pH, 0, down, nullptr, pProj, 0, qp(C, S.LR, S.HCD, S.HCD, S.PROJW), norm);
      if (inj.rows) qmm("qmm_hc", 64, pH, 0, inj, nullptr, pProj, S.LR * 4, qp(C, inj.rows, S.HCD, S.HCD, S.PROJW), norm);
    }
    qmm("qmm_mix", 64, pProj, 0, up, nullptr, pUp, 0, qp(C, S.HCD, S.LR, S.PROJW, S.HCD));
    bind(pUp, 0, 0); bind(pH, 0, 1); bind(pRinv, 0, 2); setsm(norm, 3); bind(out, 0, 4);
    go_threads("hc_comb_p", C * S.HID, 256);
  }
  void layer_p(int li, int C, int pos0, uint32_t& npart) { block_p(L[li], li, C, pos0, npart); }
  void block_p(Layer& l, int li, int C, int pos0, uint32_t& npart) {
    // li = -1: the MTP layer (encode_prefill_mtp); it has no DFlash tap (df_slot_of[-1] would read outside the array)
    const size_t bf = 2;
    if (li == S.PLE_LAYER) {
      bind(hist, 0, 0); bind(pleTabs, 0, 1); bind(pEmb, 0, 2); step_bytes(3); bytes(&pleP, sizeof(pleP), 4);
      go("ple_embed_4096", C * S.PLE_HEADS, 32);
      qmm("qmm_x", 64, pEmb, 0, ple_key, nullptr, pPk, 0, qp(C, ple_key.rows, S.HID, S.HID, ple_key.rows));
      qmm("qmm_x", 64, pEmb, 0, ple_val, nullptr, pPv, 0, qp(C, ple_val.rows, S.HID, S.HID, ple_val.rows));
      // fast verify (pverify): the PLE conv rows stay pending in ppend (the next pass's commit folds the kept ones)
      id<MTLBuffer> pend_b = pverify ? ppend : pPend;
      bind(pPk, 0, 0); bind(pPv, 0, 1); bind(pH, 0, 2); setsm(ple_mk, 3); setsm(ple_mq, 4); setsm(ple_mc, 5);
      bind(pend_b, 0, 6); bind(pSg, 0, 7);
      go("ple_a_p", C, 1024);
      bind(pPv, 0, 0); bind(pH, 0, 1); setsm(ple_cw, 2); bind(pconv, 0, 3); bind(pend_b, 0, 4); bind(pSg, 0, 5); bind(pSsq, 0, 6);
      go("ple_b_p", C, 1024);
      if (!pverify) {
        uint32_t c = C, w = (S.PLE_CONVK - 1) * S.NGRAM, width = S.HCD;
        bind(pconv, 0, 0); bind(pPend, 0, 1); bytes(&c, 4, 2); bytes(&w, 4, 3); bytes(&width, 4, 4);
        go_threads("cstate_p", S.HCD, 256);
      }
      npart = 1;
    }
    if (has_df && li >= 0 && df_from != INT_MAX && df_slot_of[li] >= 0 && df_tapmode == 1) df_capture(pH, pos0, C, S.HCD, df_slot_of[li], true);
    hc_p(C, npart, l.hcA_down, l.hcA_inj, l.hcA_up, l.hcA_norm, pMixed);
    if (has_df && li >= 0 && df_from != INT_MAX && df_slot_of[li] >= 0 && df_tapmode != 1) df_capture(pMixed, pos0, C, S.HID, df_slot_of[li], false);
    if (l.linear) {
      // fast verify (pverify): the qkv rows go straight to the decode path's pending conv rows (dpend), and the conv
      // state is not advanced here (the next pass's commit folds the kept rows, as after a decode verify pass)
      id<MTLBuffer> qkv_b = pverify ? dpend : pQkv;
      const size_t qkv_o = pverify ? (size_t)l.lin_idx * NTMAX * S.CONVD * bf : 0;
      qmm("qmm_x", 64, pMixed, 0, l.qkv, nullptr, qkv_b, qkv_o, qp(C, S.CONVD, S.HID, S.HID, S.CONVD));
      qmm("qmm_x", 64, pMixed, 0, l.z, nullptr, pZ, 0, qp(C, S.VALD, S.HID, S.HID, S.VALD));
      if (pverify) {  // fast verify: two split-K matmuls fill the GPU better than one 64-column pair tile
        qmm("qmm_x", 64, pMixed, 0, l.b, nullptr, pBa, 0, qp(C, S.NVH, S.HID, S.HID, 2 * S.NVH));
        qmm("qmm_x", 64, pMixed, 0, l.a, nullptr, pBa, S.NVH * bf, qp(C, S.NVH, S.HID, S.HID, 2 * S.NVH));
      } else {
        qmm("qmm_pair", 64, pMixed, 0, l.b, &l.a, pBa, 0, qp(C, S.NVH, S.HID, S.HID, 2 * S.NVH));  // b -> cols 0..NVH-1, a -> NVH..2NVH-1
      }
      size_t co = (size_t)l.lin_idx * (S.CONVK - 1) * S.CONVD * bf;
      bind(qkv_b, qkv_o, 0); bind(dconv, co, 1); setsm(l.d_convw, 2); bind(pConv, 0, 3);
      go_threads("dconv_p", C * S.CONVD, 256);
      if (!pverify) {
        uint32_t c = C, w = S.CONVK - 1, width = S.CONVD;
        bind(dconv, co, 0); bind(pQkv, 0, 1); bytes(&c, 4, 2); bytes(&w, 4, 3); bytes(&width, 4, 4);
        go_threads("cstate_p", S.CONVD, 256);
      }
      size_t SL = state_bytes();
      bind(pConv, 0, 0); bind(pBa, 0, 1); setsm(l.d_A, 2); setsm(l.d_dt, 3);
      bind(dstate, (size_t)l.lin_idx * NSLOT * SL, 4); bind(pY, 0, 5); step_bytes(6);
      go("delta_step_0", S.NVH * 4, 256);
      bind(pY, 0, 0); bind(pZ, 0, 1); setsm(l.d_normw, 2); bind(pGx, 0, 3);
      go("gnorm_4096", (C * S.NVH + 7) / 8, 256);
      qmm("qmm_x", 64, pGx, 0, l.out, nullptr, pBr, 0, qp(C, S.HID, S.VALD, S.VALD, S.HID));
    } else {
      int ai = l.att_idx;
      qmm("qmm_x", 64, pMixed, 0, l.q, nullptr, pQkv, 0, qp(C, S.QPD, S.HID, S.HID, S.QPD));
      const int kvw = S.NKV * S.HD, iw = (S.IH + 1) * S.IHD;  // k and v rows; indexer q and k rows
      qmm("qmm_x", 64, pMixed, 0, l.k, nullptr, pK, 0, qp(C, kvw, S.HID, S.HID, kvw));
      qmm("qmm_x", 64, pMixed, 0, l.v, nullptr, pV, 0, qp(C, kvw, S.HID, S.HID, kvw));
      qmm("qmm_x", 64, pMixed, 0, l.idx, nullptr, pIr, 0, qp(C, iw, S.HID, S.HID, iw));
      bind(pQkv, 0, 0); bind(pK, 0, 1); bind(pV, 0, 2); bind(pIr, 0, 3);
      setsm(l.qn, 4); setsm(l.kn, 5); setsm(l.iqn, 6); setsm(l.ikn, 7); bind(invf, 0, 8); bind(pQ, 0, 9);
      bind(Kc[ai], 0, 10); bind(Vc[ai], 0, 11); bind(pIQ, 0, 12); bind(IK[ai], 0, 13); bind(BK[ai], 0, 14); step_bytes(15);
      go("attn_prep_0", C * (S.NQH + S.NKV + S.IH), 32);
      bind(pIr, 0, 0); bind(IK[ai], 0, 1); step_bytes(2);
      go("idx_keys_p", C, 32);
      int nblk = (pos0 + C) / S.CR - pos0 / S.CR;
      if (nblk > 0) {
        bind(IK[ai], 0, 0); bind(BK[ai], 0, 1); setsm(l.ikn, 2); bind(invf, 0, 3); step_bytes(4);
        go("idx_bk_p", nblk, 32);
      }
      for (int s0 = 0; s0 < C; s0 += ATT_SUB) {
        int ns = std::min(ATT_SUB, C - s0);
        StepP s2 = sp; s2.pos0 = pos0 + s0; s2.nt = ns;
        int nb_last = (s2.pos0 + ns) / S.CR;
        if (nb_last > S.BTOPK) {
          uint32_t tpt = (nb_last + 255) / 256;
          bind(pIQ, (size_t)s0 * S.IH * S.IHD * bf, 0); bind(BK[ai], 0, 1); bind(pScores, 0, 2); bytes(&s2, sizeof(s2), 3); bytes(&tpt, 4, 4);
          go("idx_score_8", ns * tpt, 256);
          bind(pScores, 0, 0); bind(pSel, 0, 1); bytes(&s2, sizeof(s2), 2);
          go("idx_topk_8", ns, 1024);
        }
        bind(pQ, (size_t)s0 * S.NQH * S.HD * bf, 0); bind(Kc[ai], 0, 1); bind(Vc[ai], 0, 2);
        bind(pSel, 0, 3); bind(pO, 0, 4); bind(pML, 0, 5); bytes(&s2, sizeof(s2), 6);
        go("attn_decode_8", ns * S.NKV * NSPLIT, 256);
        bind(pO, 0, 0); bind(pML, 0, 1); bind(pQkv, (size_t)s0 * S.QPD * bf, 2); bind(pAx, (size_t)s0 * S.NQH * S.HD * bf, 3);
        go("attn_combine_8", ns * S.NQH, 256);
      }
      qmm("qmm_x", 64, pAx, 0, l.o, nullptr, pBr, 0, qp(C, S.HID, S.NQH * S.HD, S.NQH * S.HD, S.HID));
    }
    bind(pBr, 0, 0); bind(pH, 0, 1); bind(pProj, 0, 2); bind(pSsq, 0, 3);
    go_threads("inj_p", C * S.HID / 4, 256);
    npart = S.HID / 4;
    if (li >= 0) dump_h(pH, (size_t)(C - 1) * S.HCD * 2, 2 * li);
    hc_p(C, npart, l.hcM_down, l.hcM_inj, l.hcM_up, l.hcM_norm, pMixed);
    // router logits (+ shared-expert gate in column 256), routing, grouping by expert
    if (l.router_dense) {
      QMat rd; rd.buf = rd.sbuf = rd.bbuf = l.rd_buf; rd.w = rd.s = rd.b = l.rd_off; rd.rows = S.NE; rd.K = S.HID; rd.bits = 16;
      qmm("qmm_fd", 64, pMixed, 0, rd, nullptr, pLog, 0, qp(C, S.NE, S.HID, S.HID, S.NE + 1));
    } else {
      qmm("qmm_f", 64, pMixed, 0, l.router_q, nullptr, pLog, 0, qp(C, S.NE, S.HID, S.HID, S.NE + 1));
    }
    qmm("qmm_f", 64, pMixed, 0, l.sgate, nullptr, pLog, S.NE * 4, qp(C, 1, S.HID, S.HID, S.NE + 1));
    // expert tiles of 64 pairs once the chunk averages enough pairs per expert (fewer weight re-reads)
    int bm_e = C * S.TOPK / S.NE >= (getenv("QW_BMG64") ? atoi(getenv("QW_BMG64")) : 1 << 30) ? 64 : 32;
    uint32_t c = C, bmg = bm_e;
    bind(pLog, 0, 0); bind(pRe, 0, 1); bind(pRsc, 0, 2); bind(pRsh, 0, 3); bytes(&c, 4, 4);
    go("route_p", (C + 7) / 8, 256);
    bind(pRe, 0, 0); bind(pList, 0, 1); bind(pTiles, 0, 2); bind(pArgs, 0, 3); bytes(&c, 4, 4); bytes(&bmg, 4, 5);
    go("moe_group_p", 1, 1024);
    // gate/up + SwiGLU: shared expert into slot 8, routed experts grouped
    QPh q = qp(C, S.FFN, S.HID, S.HID, S.FFN); q.ymul = S.TOPK + 1; q.yadd = S.TOPK;
    if (pverify) {  // fast verify: gate and up as split-K matmuls (16 pair tiles alone leave the GPU idle)
      if (!pFvGU) pFvGU = mk((size_t)NTMAX * 2 * S.FFN * 4);
      qmm("qmm_f", 64, pMixed, 0, l.sg_, nullptr, pFvGU, 0, qp(C, S.FFN, S.HID, S.HID, 2 * S.FFN));
      qmm("qmm_f", 64, pMixed, 0, l.su, nullptr, pFvGU, S.FFN * 4, qp(C, S.FFN, S.HID, S.HID, 2 * S.FFN));
      bind(pFvGU, 0, 0); bind(pHout, 0, 1); bytes(&q, sizeof(q), 2);
      go_threads("swiglu_p", C * S.FFN, 256);
    } else {
      qmm("qmm_gu", 64, pMixed, 0, l.sg_, &l.su, pHout, 0, q);
    }
    QPh g = qp(0, S.FFN, S.HID, S.HID, S.FFN); g.xdiv = S.TOPK + 1;
    g.ew = (uint64_t)S.FFN * (S.HID * bits / 32); g.es = (uint64_t)S.FFN * (S.HID / 64);
    qmm(bm_e == 64 ? "qmm_gug64" : "qmm_gug", bm_e, pMixed, 0, l.eg, &l.eu, pHout, 0, g, 0, 0);
    // down
    QPh d = qp(C, S.HID, S.FFN, S.FFN, S.HID); d.xmul = d.ymul = S.TOPK + 1; d.xadd = d.yadd = S.TOPK;
    qmm("qmm_x", 64, pHout, 0, l.sd, nullptr, pYd, 0, d);
    QPh dg = qp(0, S.HID, S.FFN, S.FFN, S.HID);
    dg.ew = (uint64_t)S.HID * (S.FFN * bits / 32); dg.es = (uint64_t)S.HID * (S.FFN / 64);
    qmm(bm_e == 64 ? "qmm_dng64" : "qmm_dng", bm_e, pHout, 0, l.ed, nullptr, pYd, 0, dg, 0, 16);
    bind(pYd, 0, 0); bind(pRsc, 0, 1); bind(pRsh, 0, 2); bind(pH, 0, 3); bind(pProj, 0, 4); bind(pSsq, 0, 5);
    go_threads("moe_comb_p", C * S.HID / 4, 256);
    npart = S.HID / 4;
    if (li >= 0) dump_h(pH, (size_t)(C - 1) * S.HCD * 2, 2 * li + 1);
  }
  // one chunk of C tokens at pos0 (tokens already in pTok); with want_head, the logits of the last token land in
  // logits row 0 and its argmax in amax[0]
  // next_tok: the token after the chunk (the next chunk's first), or -1 at the end of the prompt (MTP entries only)
  void encode_prefill_chunk(id<MTLCommandBuffer> cb, int C, int pos0, bool want_head, int next_tok = -1) {
    double t0 = now_s();
    nt = C;
    sp = StepP{pos0, C, cur, 1, NSLOT, 0, maxctx, 0, pending_commit, NTMAX};
    pcb = cb;
    if (!profile) {
      enc = [cb computeCommandEncoder];
      [enc useResources:st.bufs.data() count:st.bufs.size() usage:MTLResourceUsageRead];
    }
    if (pending_commit > 0) {
      uint32_t nl = nlin;
      bind(dconv, 0, 0); bind(dpend, 0, 1); bind(pconv, 0, 2); bind(ppend, 0, 3); step_bytes(4); bytes(&nl, 4, 5);
      go_threads("commit", (nlin + 1) * S.CONVD, 256);
    }
    pending_commit = 0;
    sp.commit_m = 0;
    setq(embed, 0); bind(pTok, 0, 3); bind(pTok, 0, 4); bind(hist, 0, 5); bind(pH, 0, 6); step_bytes(7); bind(pSsq, 0, 8);
    go_threads("embed_4096", C * S.HID, 256);
    uint32_t npart = S.HID / 256;
    for (int li = 0; li < S.NLAYER; ++li) layer_p(li, C, pos0, npart);
    if (want_head) {
      if (!profile) [enc endEncoding];
      id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
      [bl copyFromBuffer:pH sourceOffset:(size_t)(C - 1) * S.HCD * 2 toBuffer:H destinationOffset:0 size:S.HCD * 2];
      [bl copyFromBuffer:pSsq sourceOffset:(size_t)(C - 1) * S.NHC * SSQS * 4 toBuffer:ssq destinationOffset:0 size:S.NHC * SSQS * 4];
      [bl endEncoding];
      if (!profile) {
        enc = [cb computeCommandEncoder];
        [enc useResources:st.bufs.data() count:st.bufs.size() usage:MTLResourceUsageRead];
      }
      nt = 1;
      sp = StepP{pos0 + C - 1, 1, cur, 1, NSLOT, 0, maxctx, 1, 0, NTMAX};
      ssq_np = npart;
      QMat jd; jd.rows = 0;
      hc(mix_down, jd, mix_up, mix_norm, fx);
      uint32_t voc = S.VOCAB;
      bind(fx, 0, 0); setq(lmhead, 1); bind(part, 0, 4); bind(logits, 0, 5); step_bytes(6); bytes(&voc, 4, 7);
      go("lm_head_1", lm_ntg, 32 * nsg);
      uint32_t ntg = lm_ntg;
      bind(part, 0, 0); bind(amax, 0, 1); bytes(&ntg, 4, 2);
      go("argmax_final", 1, 1024);
    }
    if (has_mtp) encode_prefill_mtp(C, pos0, next_tok);
    if (!profile) [enc endEncoding];
    cur = (cur + 1) % NSLOT;
    enc_s += now_s() - t0;
  }
  // ------------------------------------------------------------ fast mode (--fast; lossy, off by default)
  // Fast verify (QW_FASTVP=1): a DFlash verify pass of C = 1 + drafts rows (C <= NTMAX) through the batched prefill
  // kernels, whose matmuls read each weight once for all rows. An exact pass through the decode kernels costs 3.75x
  // a 1-row pass at 8 rows (M5 Max, 4-bit, 2K, --verify-bench): about 37% of the added time is the MoE (8 rows reach
  // 28.7 distinct experts per layer instead of 8), the rest the dense kernels' per-row arithmetic (--profile;
  // docs/design.md, adaptive width). Rollback works as after a decode verify pass: the delta state
  // is written to one slot per row (smode 0), the conv and PLE rows stay pending in dpend/ppend for the next pass's
  // commit, KV is overwritten by position. The head runs on every row (logits + argmax into amax[out_slot]).
  // The prefill matmuls sum in a different order than the decode matvecs, so a verified row is not bit-identical
  // to sequential decode: near-ties can resolve differently. That is the lossy part.
  bool pverify = false;
  id<MTLBuffer> pFvGU = nil;  // fast verify: fp32 shared-expert gate/up rows
  int fast_head = getenv("QW_FASTHEAD") ? atoi(getenv("QW_FASTHEAD")) : 1;  // 1: batched head (qmm_f + argmax_rows)
  int fvk_tg = getenv("QW_FVKTG") ? atoi(getenv("QW_FVKTG")) : 512;   // fast verify: split-K threadgroup goal
  int fvk_min = getenv("QW_FVKMIN") ? atoi(getenv("QW_FVKMIN")) : 128;  // fast verify: smallest K slice
  void encode_verify_p(id<MTLCommandBuffer> cb, int C, int pos0, int out_slot) {
    if (C < 1 || C > NTMAX) die("fast verify: %d rows", C);
    double t0 = now_s();
    ensure_pbuf();
    nt = C;
    sp = StepP{pos0, C, cur, 0, NSLOT, 0, maxctx, 0, pending_commit, NTMAX};
    pcb = cb;
    if (!profile) {  // --profile (QW_PROFVP): one encoder per dispatch, opened by dispatch()
      enc = [cb computeCommandEncoder];
      [enc useResources:st.bufs.data() count:st.bufs.size() usage:MTLResourceUsageRead];
    }
    if (pending_commit > 0) {
      uint32_t nl = nlin;
      bind(dconv, 0, 0); bind(dpend, 0, 1); bind(pconv, 0, 2); bind(ppend, 0, 3); step_bytes(4); bytes(&nl, 4, 5);
      go_threads("commit", (nlin + 1) * S.CONVD, 256);
    }
    pending_commit = 0;
    sp.commit_m = 0;
    setq(embed, 0); bind(tok_in, tok_off, 3); bind(tok_in, tok_off, 4); bind(hist, 0, 5); bind(pH, 0, 6); step_bytes(7);
    bind(pSsq, 0, 8);
    go_threads("embed_4096", C * S.HID, 256);
    uint32_t npart = S.HID / 256;
    pverify = true;
    for (int li = 0; li < S.NLAYER; ++li) layer_p(li, C, pos0, npart);
    pverify = false;
    if (!profile) [enc endEncoding];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:pH sourceOffset:0 toBuffer:H destinationOffset:0 size:(size_t)C * S.HCD * 2];
    [bl copyFromBuffer:pSsq sourceOffset:0 toBuffer:ssq destinationOffset:0 size:(size_t)C * S.NHC * SSQS * 4];
    [bl endEncoding];
    if (!profile) {
      enc = [cb computeCommandEncoder];
      [enc useResources:st.bufs.data() count:st.bufs.size() usage:MTLResourceUsageRead];
    }
    sp = StepP{pos0, C, cur, 0, NSLOT, 0, maxctx, 1, 0, NTMAX};
    ssq_np = npart;
    QMat jd; jd.rows = 0;
    hc(mix_down, jd, mix_up, mix_norm, fx);
    uint32_t voc = S.VOCAB;
    if (fast_head) {  // the head as one batched matmul (fp32 logits rows), then an argmax per row
      qmm("qmm_f", 64, fx, 0, lmhead, nullptr, logits, 0, qp(C, S.VOCAB, S.HID, S.HID, S.VOCAB));
      bind(logits, 0, 0); bind(amax, out_slot * 32, 1); bytes(&voc, 4, 2);
      go("argmax_rows", C, 1024);
    } else {
      bind(fx, 0, 0); setq(lmhead, 1); bind(part, 0, 4); bind(logits, 0, 5); step_bytes(6); bytes(&voc, 4, 7);
      go("lm_head" + sfx(), lm_ntg, 32 * nsg);
      uint32_t ntg = lm_ntg;
      bind(part, 0, 0); bind(amax, out_slot * 32, 1); bytes(&ntg, 4, 2);
      go("argmax_final", C, 1024);
    }
    if (!profile) [enc endEncoding];
    pending_commit = C;  // the caller sets the kept count and the delta-state slot, as for encode_pass smode 0
    enc_s += now_s() - t0;
  }
  // relaxed acceptance (QW_FASTACC = margin in logits, 0 = exact argmax): draft d at verify row r is kept when the
  // target's logit for d is within the margin of the row's maximum (the same normalizer, so a log-prob margin)
  int fast_vp = getenv("QW_FASTVP") ? atoi(getenv("QW_FASTVP")) : 0;
  double fast_margin = getenv("QW_FASTACC") ? atof(getenv("QW_FASTACC")) : 0.0;
  int fast_relaxed = 0;  // drafts kept that were not the verify row's argmax
  double fast_slope = getenv("QW_FASTSLOPE") ? atof(getenv("QW_FASTSLOPE")) : 0.12;
  // near-tie guard (QW_FASTGUARD = tau in logits, 0 = off): a fast-verified row whose top-2 logit gap is below tau may
  // have its argmax flipped by the batched kernels' summation order, so its token is not taken from the fast pass:
  // the round keeps the rows before it and the next step decides that token with an exact decode pass
  double fast_guard = getenv("QW_FASTGUARD") ? atof(getenv("QW_FASTGUARD")) : 0.0;
  int fast_guarded = 0;  // rounds cut by the guard (each followed by one exact decode step)
  // prompt lookup in DFlash rounds (pld_n > 0, --fast-pld N): when the last N tokens (2 or 3) occurred earlier in the
  // prompt or output, the round drafts the up to pld_k tokens that followed that earlier occurrence instead of running
  // the drafter. Lossless (a draft only decides what the verify pass checks); saves the drafter pass on those rounds.
  int pld_n = getenv("QW_PLD") ? atoi(getenv("QW_PLD")) : 0;
  int pld_k = getenv("QW_PLDK") ? atoi(getenv("QW_PLDK")) : 4;
  int pld_rounds = 0, pld_drafted = 0, pld_accepted = 0;
  // max - second max of a logits row (0 when the maximum is tied); 16 lanes of (max, second), ~30 us per row on M5
  static float top2_gap(const float* L, int vocab) {
    simd_float16 a = -INFINITY, b = -INFINITY;
    int i = 0;
    for (; i + 16 <= vocab; i += 16) {
      simd_float16 v;
      memcpy(&v, L + i, sizeof(v));
      b = simd_max(b, simd_min(a, v)); a = simd_max(a, v);
    }
    float A = simd_reduce_max(a), S = simd_reduce_max(b);
    int na = 0;
    for (int j = 0; j < 16; ++j) { if (a[j] == A) ++na; else S = std::max(S, a[j]); }
    for (; i < vocab; ++i) { const float v = L[i]; if (v > A) { S = A; A = v; na = 1; } else if (v == A) ++na; else S = std::max(S, v); }
    return na > 1 ? 0.f : A - S;
  }
  bool draft_ok(const int* va, const int* ti, const float* lg, int r) const {
    if (va[r] == ti[1 + r]) return true;
    if (fast_margin <= 0) return false;
    const float* L = lg + (size_t)r * S.VOCAB;
    return L[ti[1 + r]] >= L[va[r]] - (float)fast_margin;
  }

  // MTP entries of a prefill chunk, batched like the chunk: row t pairs the target state at pos0+t (pH) with token
  // pos0+t+1. The prompt's last row waits in hkeep for the token after it.
  void encode_prefill_mtp(int C, int pos0, int next_tok) {
    const int rows = next_tok >= 0 ? C : C - 1;
    if (next_tok < 0) copy_buf(pH, (size_t)(C - 1) * S.HCD * 2, hkeep, 0, S.HCD * 2);
    if (rows <= 0) return;
    ((int*)pTok.contents)[C] = next_tok;
    nt = rows;
    sp = StepP{pos0, rows, cur, 1, NSLOT, 0, maxctx, 0, 0, NTMAX};
    setq(embed, 0); bind(pTok, 4, 3); bind(pH, 0, 4); setsm(mtp_me, 5); setsm(mtp_mh, 6);
    bind(pEmb, 0, 7); bind(pUp, 0, 8);
    go("mtp_in", rows, 1024);
    qmm("qmm_x", 64, pEmb, 0, mtp_fce, nullptr, pBr, 0, qp(rows, S.HID, S.HID, S.HID, S.HID));
    qmm("qmm_x", 64, pUp, 0, mtp_fch, nullptr, pQkv, 0, qp(rows * S.NHC, S.HID, S.HID, S.HID, S.HID));
    bind(pBr, 0, 0); bind(pQkv, 0, 1); bind(pH, 0, 2);
    go_threads("mtp_comb_p", rows * S.HCD, 256);
    uint32_t np0 = 0;
    block_p(mtpL, -1, rows, pos0, np0);
  }
  int prefill_batched(const std::vector<int>& toks, int pos0) {
    ensure_pbuf();
    int n = (int)toks.size();
    for (int i = 0; i < n; i += CMAX) {
      int C = std::min(CMAX, n - i);
      memcpy(pTok.contents, toks.data() + i, C * 4);
      if (getenv("QW_PPROF") && i / CMAX + 1 == atoi(getenv("QW_PPROF")) &&  // QW_PPROF=k profiles chunk k
          profile_run([&](id<MTLCommandBuffer> cb) { encode_prefill_chunk(cb, C, pos0 + i, i + C == n, i + C < n ? toks[i + C] : -1); },
                      "prefill chunk", C, pos0))
        continue;  // (without timestamp counters the chunk runs normally below)
      id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
      encode_prefill_chunk(cb, C, pos0 + i, i + C == n, i + C < n ? toks[i + C] : -1);
      [cb commit]; gpu_wait(cb);
      if (cb.error) die("prefill failed: %s", cb.error.localizedDescription.UTF8String);
    }
    last_c = 1;
    return ((int*)amax.contents)[0];
  }

  // ------------------------------------------------------------ prefill: batched, or chunks of 8 (then 4,2,1), one CB
  // with a DFlash drafter, the last df_W prompt positions' tapped features are captured and entered into its KV ring
  int prefill(const std::vector<int>& toks, int pos0, bool write_logits) {
    if (!has_df || toks.empty()) return prefill_(toks, pos0, write_logits);
    const int n = (int)toks.size();
    df_from = std::max(pos0, pos0 + n - df_W); df_dst = dfCapP;
    int r = prefill_(toks, pos0, write_logits);
    df_from = INT_MAX;
    const int from = std::max(pos0, pos0 + n - df_W);
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    begin(cb);
    encode_df_inject(pos0 + n - from, from, dfCapP, 0);
    end();
    [cb commit];
    wait_ok(cb, "dflash context");
    return r;
  }
  int prefill_(const std::vector<int>& toks, int pos0, bool write_logits) {
    bool batched = prefill_mode == 2 || (prefill_mode == 0 && (int)toks.size() >= PMIN);
    if (getenv("QW_DUMP2") && !dump2) dump2 = mk((size_t)2 * S.NLAYER * S.HCD * 2, true);
    struct DumpOut {
      Engine* e; ~DumpOut() {
        if (!e->dump2) return;
        FILE* f = fopen(getenv("QW_DUMP2"), "wb");
        if (f) { fwrite(e->dump2.contents, 2, (size_t)2 * e->S.NLAYER * e->S.HCD, f); fclose(f); }
      }
    } dump_out{this};
    if (toks.empty()) return 0;
    if (has_mtp) mtp_flush_pending(toks[0], pos0 - 1);
    if (batched && !dump_layers && probe_layer < 0) {
      int r = prefill_batched(toks, pos0);
      if (has_mtp) mtp_pend = 1;
      return r;
    }
    int n = (int)toks.size(), i = 0, ring = 0;
    id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
    int passes = 0;
    while (i < n) {
      int c = n - i >= 8 ? 8 : n - i >= 4 ? 4 : n - i >= 2 ? 2 : 1;
      bool last = i + c == n;
      if (last) last_c = c;
      // tok_in is read when the pass executes: give each pass its own slice
      int slot = passes % 64;
      memcpy((int*)tok_in.contents + slot * 8, toks.data() + i, c * 4);
      // (embed reads tok_in at offset 0; bind per-pass offset)
      encode_pass_tok(cb, c, pos0 + i, slot, last, last && write_logits);
      if (has_mtp) {  // MTP entries of this pass; the prompt's last row waits in hkeep for the token after it
        const int rows = last ? c - 1 : c;
        int* mt = (int*)mtp_tok.contents + slot * 8;
        for (int r = 0; r < rows; ++r) mt[r] = toks[i + r + 1];
        begin(cb);
        if (last) copy_buf(H, (size_t)(c - 1) * S.HCD * 2, hkeep, 0, S.HCD * 2);
        if (rows > 0) encode_mtp(rows, pos0 + i, H, 0, mtp_tok, (size_t)slot * 32);
        end();
      }
      i += c; ++passes;
      if (passes % 64 == 0 && i < n) { [cb commit]; wait_ok(cb, "prefill"); cb = [queue commandBufferWithUnretainedReferences]; }
    }
    [cb commit]; gpu_wait(cb);
    if (cb.error) die("prefill failed: %s", cb.error.localizedDescription.UTF8String);
    (void)ring;
    int* am = (int*)amax.contents;
    am[0] = am[last_c - 1];  // decode chains from slot 0, token 0
    if (has_mtp) mtp_pend = 1;
    return am[0];
  }
  void encode_pass_tok(id<MTLCommandBuffer> cb, int c, int pos0, int tok_slot, bool head, bool write_logits) {
    tok_off = tok_slot * 32;
    encode_pass(cb, c, pos0, 1, false, 0, 0, head, write_logits);
    tok_off = 0;
  }
  size_t tok_off = 0;
  int last_c = 1;

  // ------------------------------------------------------------ serve-mode operations on the live state
  // append ids to the live state; leaves the logits for the next token in nextlog
  void live_prefill(const std::vector<int>& ids) {
    if (ids.empty()) return;
    kv_release(n_tokens);
    prefill(ids, n_tokens, true);
    const float* lg = (const float*)logits.contents + (size_t)(last_c - 1) * S.VOCAB;
    nextlog.assign(lg, lg + S.VOCAB);
    live_toks.insert(live_toks.end(), ids.begin(), ids.end());
    n_tokens += (int)ids.size();
  }
  struct SampleP { float temperature = 0.f, top_p = 1.f, min_p = 0.f; int top_k = 0; uint64_t seed = 0; };
  static int argmax_first(const float* lg, int vocab) {
    int bi = 0;
    for (int i = 1; i < vocab; ++i) if (lg[i] > lg[bi]) bi = i;
    return bi;
  }
  // The sampling distribution: temperature, then top-k, softmax, top-p, min-p. idx is sorted by probability, w holds
  // the unnormalised weights of the kept tokens and tot their sum.
  struct Dist { std::vector<int> idx; std::vector<double> w; double tot = 0; };
  // a logit as the samplers order it: not a number counts as -infinity (it would break the sort's ordering)
  static float lkey(float x) { return x == x ? x : -INFINITY; }
  // below this logits / temperature can leave the range of a float; the distribution is the argmax long before
  static constexpr float MIN_TEMP = 1e-30f;
  static Dist dist(const float* lg, int vocab, const SampleP& p) {
    Dist d;
    std::vector<int>& idx = d.idx;
    int k = p.top_k > 0 && p.top_k < vocab ? p.top_k : vocab;
    idx.resize(vocab);
    for (int i = 0; i < vocab; ++i) idx[i] = i;
    auto cmp = [&](int a, int b) { const float x = lkey(lg[a]), y = lkey(lg[b]); return x > y || (x == y && a < b); };
    if (k < vocab) { std::nth_element(idx.begin(), idx.begin() + k, idx.end(), cmp); idx.resize(k); }
    std::sort(idx.begin(), idx.end(), cmp);
    std::vector<double>& pr = d.w;
    pr.resize(idx.size());
    double m = lkey(lg[idx[0]]) / p.temperature, sum = 0;
    if (!std::isfinite(m) || p.temperature < MIN_TEMP) {  // no softmax to take: the top token
      idx.resize(1); pr.assign(1, 1.0); d.tot = 1;
      return d;
    }
    for (size_t i = 0; i < idx.size(); ++i) { pr[i] = exp(lkey(lg[idx[i]]) / p.temperature - m); sum += pr[i]; }
    size_t keep = idx.size();
    if (p.top_p < 1.f) {
      double c = 0;
      for (size_t i = 0; i < idx.size(); ++i) { c += pr[i] / sum; if (c >= p.top_p) { keep = i + 1; break; } }
    }
    if (p.min_p > 0.f) {
      double th = p.min_p * pr[0];
      size_t j = 1;
      while (j < keep && pr[j] >= th) ++j;
      keep = j;
    }
    idx.resize(keep); pr.resize(keep);
    for (size_t i = 0; i < keep; ++i) d.tot += pr[i];
    return d;
  }
  static int draw(const Dist& d, std::mt19937_64& rng) {
    double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng) * d.tot;
    for (size_t i = 0; i < d.idx.size(); ++i) { u -= d.w[i]; if (u < 0) return d.idx[i]; }
    return d.idx.back();
  }
  static int sample(const float* lg, int vocab, const SampleP& p, std::mt19937_64& rng) {
    if (p.temperature <= 0.f) return argmax_first(lg, vocab);
    return draw(dist(lg, vocab, p), rng);
  }
  // Speculative sampling (Leviathan et al. 2023, Chen et al. 2023): draft d was drawn from q. Accept it with
  // probability min(1, p(d) / q(d)); otherwise draw the replacement from max(0, p - q), renormalised. The emitted token
  // is then distributed exactly as p. qv is q as a dense probability vector.
  static bool spec_accept(const Dist& p, const std::vector<double>& qv, int d, std::mt19937_64& rng, int* repl) {
    double pd = 0;
    for (size_t i = 0; i < p.idx.size(); ++i) if (p.idx[i] == d) { pd = p.w[i] / p.tot; break; }
    double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
    if (u * qv[d] < pd) return true;
    std::vector<double> r(p.idx.size());
    double tot = 0;
    for (size_t i = 0; i < p.idx.size(); ++i) { r[i] = std::max(0.0, p.w[i] / p.tot - qv[p.idx[i]]); tot += r[i]; }
    if (tot <= 0) { *repl = draw(p, rng); return false; }
    double v = std::uniform_real_distribution<double>(0.0, 1.0)(rng) * tot;
    *repl = p.idx.back();
    for (size_t i = 0; i < p.idx.size(); ++i) { v -= r[i]; if (v < 0) { *repl = p.idx[i]; break; } }
    return false;
  }
  static std::vector<double> dense(const Dist& d, int vocab) {
    std::vector<double> v(vocab, 0.0);
    for (size_t i = 0; i < d.idx.size(); ++i) v[d.idx[i]] = d.w[i] / d.tot;
    return v;
  }

  // serve-mode streaming (docs/protocol.md, generate "stream"): when set, live_generate hands over tokens as they become
  // known, after the pass that produced them has completed (no extra sync), never past the first stop token. A true
  // return stops generation as if maxn were reached: every token handed over is still fed. Reset per request.
  std::function<bool(const int*, int)> on_tokens;
  size_t streamed = 0;
  bool stream_out(const std::vector<int>& out, int stop_at) {
    size_t end = stop_at >= 0 ? std::min(out.size(), (size_t)stop_at + 1) : out.size();
    if (!on_tokens || end <= streamed) return false;
    bool stop = on_tokens(out.data() + streamed, (int)(end - streamed));
    streamed = end;
    return stop;
  }
  // ------------------------------------------------------------ generation on the live state
  struct GenStats {
    int passes = 0, drafted = 0, accepted = 0;
    int drafted_at[NTMAX] = {}, accepted_at[NTMAX] = {};    // by draft position
    int verify_n[NTMAX + 1] = {};                            // verify passes by tokens per pass
    double gpu_draft_s = 0, gpu_verify_s = 0, gpu_verify_at[NTMAX + 1] = {};
    std::vector<double> tok_t;                               // wall time at which each token after the first was known
  };
  GenStats gs;
  int mtp_wrong = getenv("QW_MTP_WRONG") ? atoi(getenv("QW_MTP_WRONG")) : 0;  // test: 1 every draft wrong, 2 some

  // Generate up to maxn tokens. Every emitted token is fed (feed_final: the last one too, so the live state holds it
  // and nextlog the logits after it). Plain greedy keeps two passes in flight, chained on the GPU argmax. spec: up to
  // spec prompt-lookup drafts per pass (greedy only); mtp: up to mtp MTP drafts per pass (greedy or sampled).
  std::vector<int> live_generate(int maxn, const SampleP& sp_, const std::vector<int>& stop_ids, bool& hit_stop,
                                 int spec = 0, int mtp = 0, bool feed_final = true) {
    hit_stop = false;
    gs = GenStats();
    std::vector<int> out;
    if (n_tokens == 0 || nextlog.empty() || maxn <= 0) return out;
    maxn = std::min(maxn, maxctx - n_tokens);
    if (maxn <= 0) return out;
    kv_release(n_tokens);
    std::mt19937_64 rng(sp_.seed);
    auto is_stop = [&](int t) { return std::find(stop_ids.begin(), stop_ids.end(), t) != stop_ids.end(); };
    out.push_back(sample(nextlog.data(), S.VOCAB, sp_, rng));
    if (stream_out(out, -1)) maxn = 1;
    int stop_at = is_stop(out[0]) ? 0 : -1;   // index of the first stop token, -1 if none yet
    const int pos = n_tokens;
    const int RING = 500;
    const bool greedy = sp_.temperature <= 0.f;
    if (!has_mtp) mtp = 0;
    if (has_df && df_k > 0 && greedy && mtp == 0) {
      dflash_loop(out, stop_at, maxn, feed_final, is_stop);
    } else if (mtp > 0 || (spec > 0 && greedy)) {
      spec_loop(out, stop_at, maxn, sp_, rng, mtp > 0 ? mtp : spec, mtp > 0, feed_final, is_stop);
    } else if (greedy) {
      // pass i feeds out[i]; it may run once out[0..i-1] are known to contain no stop and i < maxn
      std::vector<id<MTLCommandBuffer>> inflight;
      int issued = 0, done = 0;
      while (true) {
        while (issued - done < 2 && issued < maxn && issued <= (int)out.size() &&
               (stop_at < 0 || issued <= stop_at)) {
          @autoreleasepool {  // per pass, not per request: long generations must not pile up command buffers
            id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
            if (issued == 0) ((int*)tok_in.contents)[0] = out[0];
            if (has_mtp && (issued > 0 || mtp_pend)) {  // the previous position's MTP entry: its token is the one fed now
              begin(cb);
              if (issued == 0) encode_mtp(1, pos - 1, hkeep, 0, tok_in, 0);
              else encode_mtp(1, pos + issued - 1, hkeep, 0, amax, (size_t)(issued % RING) * 32);
              end();
            }
            if (issued == 0) encode_pass(cb, 1, pos, 1, false, 0, 1 % RING, true, true);
            else encode_pass(cb, 1, pos + issued, 1, true, issued % RING, (issued + 1) % RING, true, true);
            if (has_mtp) { begin(cb); copy_buf(H, 0, hkeep, 0, S.HCD * 2); end(); }
            [cb commit];
            inflight.push_back(cb);
          }
          ++issued;
        }
        if (done >= issued) break;
        id<MTLCommandBuffer> cb = inflight[done];
        inflight[done] = nil;  // only the passes in flight stay referenced
        wait_ok(cb, "decode");
        cb = nil;
        ++done;
        if ((int)out.size() == done && done < maxn && stop_at < 0) {
          int t = ((int*)amax.contents)[(done % RING) * 8];
          out.push_back(t);
          gs.tok_t.push_back(now_s());
          if (is_stop(t)) stop_at = (int)out.size() - 1;
          if (stream_out(out, stop_at)) maxn = (int)out.size();
        }
      }
      gs.passes = issued;
      const float* lg = (const float*)logits.contents;
      nextlog.assign(lg, lg + S.VOCAB);
      if (has_mtp) mtp_pend = 1;
    } else {
      for (int i = 0;; ++i) {
        ((int*)tok_in.contents)[0] = out[i];
        @autoreleasepool {
          id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
          if (has_mtp && (i > 0 || mtp_pend)) { begin(cb); encode_mtp(1, pos + i - 1, hkeep, 0, tok_in, 0); end(); }
          encode_pass(cb, 1, pos + i, 1, false, 0, 1, true, true);
          if (has_mtp) { begin(cb); copy_buf(H, 0, hkeep, 0, S.HCD * 2); end(); }
          [cb commit];
          wait_ok(cb, "decode");
        }
        ++gs.passes;
        if (stop_at >= 0 || i + 1 >= maxn) break;
        out.push_back(sample((const float*)logits.contents, S.VOCAB, sp_, rng));
        gs.tok_t.push_back(now_s());
        if (is_stop(out.back())) stop_at = i + 1;
        if (stream_out(out, stop_at)) maxn = (int)out.size();
      }
      const float* lg = (const float*)logits.contents;
      nextlog.assign(lg, lg + S.VOCAB);
      if (has_mtp) mtp_pend = 1;
    }
    if (stop_at >= 0) { out.resize(stop_at + 1); hit_stop = true; }
    stream_out(out, stop_at);
    live_toks.insert(live_toks.end(), out.begin(), out.end());
    n_tokens += (int)out.size();
    return out;
  }
  // DFlash 2 speculative decoding (greedy). Each round: enter the rows the last verify kept into the drafter's KV
  // ring, draft up to df_k tokens after the anchor (the last emitted token) in one drafter pass, then verify anchor +
  // drafts in one target pass (smode 0, delta state per row) that also captures the rows' tapped features. The
  // longest agreeing prefix plus the target's next token is kept. The verify pass runs the decode kernels, whose
  // per-row arithmetic does not depend on the pass width (MTLMathModeSafe), so the output equals plain greedy
  // decode token for token. Invariant at the top of the loop: every emitted token but the last is fed.
  template <typename StopF>
  void dflash_loop(std::vector<int>& out, int& stop_at, int maxn, bool feed_final, StopF is_stop) {
    const int pos = n_tokens;
    if (df_n != pos) fprintf(stderr, "[eryth] dflash: drafter context ends at %d, generation starts at %d\n", df_n, pos);
    int fed = 0, inj_n = 0, inj_pos = 0;
    int* ti = (int*)tok_in.contents;
    const float* lg = (const float*)logits.contents;
    const int K = std::min(df_k, df_B - 1);
    auto wait = [&](id<MTLCommandBuffer> cb, const char* what) {
      gpu_wait(cb);
      if (cb.error) die("%s failed: %s", what, cb.error.localizedDescription.UTF8String);
    };
    // prompt lookup (pld_n): history = live_toks + out; pl_map maps each N-gram that has a next token to the position
    // after its latest occurrence, indexed as tokens arrive
    const bool pld = pld_n >= 2 && pld_n <= 3 && pld_k > 0 && !df_wrong && !df_split && !(df_auto && has_mtp);
    std::vector<int> pl_h;
    std::unordered_map<uint64_t, int> pl_map;
    size_t pl_done = 0;  // N-grams ending before pl_done - 1 are indexed
    auto pl_key = [&](size_t end) {  // the N-gram ending at pl_h[end]
      uint64_t k = 0;
      for (int i = pld_n - 1; i >= 0; --i) k = (k << 21) | (uint64_t)(uint32_t)pl_h[end - i];
      return k;
    };
    auto pl_find = [&](int maxd) -> int {  // drafts into ti[1..], returns their count
      while (pl_h.size() < live_toks.size() + out.size()) {
        const size_t j = pl_h.size();
        pl_h.push_back(j < live_toks.size() ? live_toks[j] : out[j - live_toks.size()]);
      }
      for (; pl_done + 1 < pl_h.size(); ++pl_done)
        if (pl_done + 1 >= (size_t)pld_n) pl_map[pl_key(pl_done)] = (int)pl_done + 1;
      if (pl_h.size() < (size_t)pld_n + 1 || maxd <= 0) return 0;
      auto it = pl_map.find(pl_key(pl_h.size() - 1));
      if (it == pl_map.end()) return 0;
      int d = 0;
      for (size_t p = it->second; d < maxd && p < pl_h.size(); ++p) ti[1 + d++] = pl_h[p];
      return d;
    };
    // Auto mode (df_auto, --draft auto, with an MTP head loaded): DFlash or MTP (spec_loop with mtp=1) per run. The
    // first df_autop rounds probe both, keeping both drafters' contexts complete (the verify pass captures the
    // drafter's tapped rows; the MTP entries of every kept position are entered as spec_loop does: pending rows in
    // hkeep, the tokens after them in ptok). Every fourth probe round drafts one token with the MTP head, which
    // measures an MTP round's wall time cm; the others run adaptive DFlash, with the MTP entries in a command buffer of
    // their own that also drafts the MTP head's token (not used): its GPU time is taken out of the DFlash rounds' time,
    // and whether it equals the verify pass's token gives the MTP acceptance qm on every round. Then the run goes on
    // with MTP if (1 + qm) / cm beats DFlash's tokens per ms over its probe rounds, else with DFlash, and stops updating
    // the other's context (keeping both cost 5-8% per round, more than per-round switching gained on M5 Max). The
    // dropped context is stale for a later request: MTP state is marked missing (a later auto run drafts with DFlash
    // only), the drafter's KV ring has a gap (DFlash drafts after it are worse, still lossless).
    bool aut = df_auto && has_mtp, mk = aut;  // mk: MTP entries kept up to date
    if (aut && mtp_pend == 0) {
      fprintf(stderr, "[eryth] dflash auto: MTP state is stale (an earlier run chose DFlash); DFlash only\n");
      aut = mk = false;
    }
    int pend = mk ? mtp_pend : 0;  // <= 1 here (mtp_settle)
    std::vector<int> ptok;
    if (pend) ptok = {out[0]};
    int* pt = mk ? (int*)mtp_tok.contents : nullptr;
    double pm_ms = 0, pd_ms = 0, pd_x = 0;  // probe: wall ms of MTP rounds, of DFlash rounds (from the 4th), and
    int pm_n = 0, pd_tok = 0, sh_n = 0, sh_ok = 0;  // the MTP upkeep GPU ms in the latter; MTP drafts tried, accepted
    const size_t SHADOW = 4 * 504;  // mtp_tok bytes: the MTP draft of a DFlash probe round
    bool use_m = false, probing = aut;
    // Adaptive width (df_adapt): each round drafts the nd in [0, K] that maximizes expected tokens per GPU ms of the
    // round, (1 + P1 + ... + Pnd) / cost(nd), where Pk = q1 * ... * qk and qk is the running rate at which draft k is
    // accepted given draft k-1 was. cost(nd) is the mean measured wall time of rounds with nd drafts (drafter context
    // update + drafts + verify + the CPU sync gap; per step for nd = 0, which runs pipelined) once there are 3 of them; before that c0 * (1 + slope * nd) + dr, with c0 the measured
    // no-draft round, slope the extra verify row cost measured by --verify-bench on M5 Max (8-bit 0.37, 4-bit 0.5) and
    // dr the drafting cost implied by the rounds that drafted. The first rounds draft K, 0 and 1 to measure them; after
    // `gap` rounds in a row without drafts one round drafts 2 (gap starts at 16 and doubles, up to 256, each time that
    // probe does not bring drafting back), and rates of drafts not offered drift back to the prior, so a stretch
    // where drafting did not pay is retried. Only the draft count changes: every kept token is still the
    // verify pass's argmax.
    static const double qprior[7] = {0.75, 0.65, 0.6, 0.55, 0.5, 0.45, 0.4};
    double q[7], csum[NTMAX + 2] = {0};
    int ccnt[NTMAX + 2] = {0}, rnd = 0, idle = 0, gap = 16;
    bool probed = false;
    int force_plain = 0;  // fast mode: the near-tie guard asks for one exact decode step
    for (int i = 0; i < 7; ++i) q[i] = qprior[i];
    // extra verify-row cost per draft before 3 rounds of a width are measured; fast verify (batched kernels) is
    // much flatter (QW_FASTSLOPE)
    const double slope = fast_vp ? fast_slope : bits >= 8 ? 0.37 : 0.5;
    auto pick = [&]() -> int {
      if (!df_adapt) return K;
      if (force_plain) { use_m = false; return 0; }
      use_m = probing && rnd >= 4 && rnd % 4 == 0;  // an MTP probe round
      if (use_m) return 1;
      if (rnd < 3) return rnd == 0 ? K : rnd == 1 ? 0 : std::min(1, K);
      if (idle >= gap) { probed = true; return std::min(2, K); }
      const double c0 = csum[0] / std::max(ccnt[0], 1);
      double dn = 0; int dd = 0;
      for (int nd = 1; nd <= K; ++nd)
        if (ccnt[nd]) { dn += csum[nd] - ccnt[nd] * c0 * (1 + slope * nd); dd += ccnt[nd]; }
      const double dr = dd ? std::max(dn / dd, 0.0) : 0.3 * c0;
      int best = 0, best1 = std::min(1, K); double bv = 0, bv1 = 0, P = 1, e = 1, v0 = 0;
      for (int nd = 0; nd <= K; ++nd) {
        if (nd) { P *= q[nd - 1]; e += P; }
        const double c = ccnt[nd] >= 3 ? csum[nd] / ccnt[nd] : c0 * (1 + slope * nd) + (nd ? dr : 0);
        if (!nd) v0 = e / c;
        if (e / c > bv) { bv = e / c; best = nd; }
        if (nd && e / c > bv1) { bv1 = e / c; best1 = nd; }
      }
      if (probing) return best1;  // auto mode's probe measures DFlash drafting, not plain decode
      // hysteresis: keep drafting while the best width is within df_hyst (0.9) of plain decode (the estimates are noisy and a
      // switch to plain costs a whole stretch of steps before the next probe)
      if (idle == 0 && !best) {
        double P2 = 1, e2 = 1;
        for (int nd = 1; nd <= K; ++nd) {
          P2 *= q[nd - 1]; e2 += P2;
          const double c = ccnt[nd] >= 3 ? csum[nd] / ccnt[nd] : c0 * (1 + slope * nd) + dr;
          if (e2 / c > df_hyst * v0 && (!best || e2 / c > bv)) { bv = e2 / c; best = nd; }
        }
      }
      if (probed) { gap = best ? 16 : std::min(2 * gap, 256); probed = false; }
      return best;
    };
    for (;;) {
      for (int r = 0; r < pend; ++r) pt[r] = ptok[r];
      if (is_stop(out.back()) || (int)out.size() >= maxn) {
        if (is_stop(out.back())) stop_at = (int)out.size() - 1;
        if (!feed_final) break;
        ti[0] = out.back();
        id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
        if (inj_n) { begin(cb); encode_df_inject(inj_n, inj_pos, dfCapP, 0); end(); inj_n = 0; }
        if (pend) { begin(cb); encode_mtp(pend, pos + fed - pend, hkeep, 0, mtp_tok, 0); end(); }
        df_from = pos + fed; df_dst = dfCapP;
        encode_pass(cb, 1, pos + fed, 1, false, 0, 1, true, true);
        df_from = INT_MAX;
        if (mk) { begin(cb); copy_buf(H, 0, hkeep, 0, S.HCD * 2); end(); pend = 1; }
        [cb commit];
        wait(cb, "decode");
        ++gs.passes;
        inj_n = 1; inj_pos = pos + fed; ++fed;
        nextlog.assign(lg, lg + S.VOCAB);
        break;
      }
      if (probing && rnd >= df_autop && pm_n > 0 && sh_n > 0 && pd_ms > pd_x) {
        probing = false;
        df_auto_rate[0] = pd_tok / (pd_ms - pd_x); df_auto_rate[1] = (1.0 + (double)sh_ok / sh_n) / (pm_ms / pm_n);
        df_auto_pick = df_auto_rate[1] > df_auto_rate[0] ? 2 : 1;
        if (df_auto_pick == 2) {  // go on as spec_loop with mtp=1 from here (the drafter's context stays as it is)
          mtp_pend = pend;
          SampleP g;
          std::mt19937_64 rng0(0);
          spec_loop(out, stop_at, maxn, g, rng0, 1, true, feed_final, is_stop, fed, &ptok);
          return;
        }
        mk = false; pend = 0; mtp_pend = 0;  // DFlash: MTP state is now stale
      }
      const double tr0 = now_s();
      ti[0] = out.back();
      // prompt lookup first (not on a guard step): a match replaces this round's DFlash drafts
      const int pl_nd = pld && !force_plain ? pl_find(std::min({pld_k, NTMAX - 1, maxn - (int)out.size()})) : 0;
      const bool pl = pl_nd > 0;
      if (pl) use_m = false;
      const int nd = pl ? pl_nd : std::min(pick(), maxn - (int)out.size());
      if (nd == 0 && df_adapt && !df_wrong && !df_split) {
        // No drafts: run plain decode steps (smode 1, two in flight, each chained on the previous step's GPU argmax,
        // as live_generate's greedy loop) until the next probe is due, capturing their tapped rows as pending drafter
        // context. Step i feeds out[base + i]; as in the plain loop, a step may feed a stop token (the final feed).
        const int base = (int)out.size() - 1;
        const int B = force_plain ? 1 : rnd < 3 ? 4 : std::max(1, std::min({gap - idle, 32, 64 - 1}));
        const bool forced = force_plain;
        force_plain = 0;
        id<MTLCommandBuffer> fl[32];
        double gsum = 0;
        int issued = 0, done = 0, pushed = 0;
        while (true) {
          while (issued - done < 2 && issued < B && base + issued < maxn && stop_at < 0) {
            @autoreleasepool {
              id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
              if (issued == 0 && inj_n + B > 64) {
                begin(cb); encode_df_inject(inj_n, inj_pos, dfCapP, 0); end(); inj_n = 0;
              }
              if (issued == 0 && !inj_n) inj_pos = pos + fed;
              if (mk && (issued > 0 || pend)) {  // the previous position's MTP entry (token: the one fed now)
                begin(cb);
                if (issued == 0) encode_mtp(pend, pos + fed - pend, hkeep, 0, mtp_tok, 0);
                else encode_mtp(1, pos + fed + issued - 1, hkeep, 0, amax, (size_t)issued * 32);
                end();
              }
              df_from = inj_pos; df_dst = dfCapP;
              if (issued == 0) encode_pass(cb, 1, pos + fed, 1, false, 0, 1, true, true);
              else encode_pass(cb, 1, pos + fed + issued, 1, true, issued, issued + 1, true, true);
              df_from = INT_MAX;
              if (mk) { begin(cb); copy_buf(H, 0, hkeep, 0, S.HCD * 2); end(); }
              [cb commit];
              fl[issued] = cb;
            }
            ++issued;
          }
          if (done >= issued) break;
          wait(fl[done], "decode");
          gsum += fl[done].GPUEndTime - fl[done].GPUStartTime;
          fl[done] = nil;
          ++done;
          if (stop_at < 0 && (int)out.size() < maxn) {
            const int t = ((int*)amax.contents)[done * 8];  // step done-1 wrote slot done
            out.push_back(t);
            gs.tok_t.push_back(now_s());
            ++pushed;
            if (is_stop(t)) stop_at = (int)out.size() - 1;
            if (stream_out(out, stop_at)) maxn = (int)out.size();
          }
        }
        fed += issued; inj_n += issued;
        if (mk) { pend = 1; ptok = {out.back()}; }
        gs.passes += issued; gs.gpu_verify_s += gsum; gs.gpu_verify_at[1] += gsum; gs.verify_n[1] += issued;
        csum[0] += (now_s() - tr0) * 1e3; ccnt[0] += issued;  // wall ms per step
        if (df_trace) fprintf(stderr, "[eryth] df round %d: %d plain steps, %.2f ms each\n", rnd, issued, (now_s() - tr0) * 1e3 / issued);
        rnd += issued;
        if (!forced) {  // a guard step is not a stretch without drafts: the width estimates stay as they are
          idle += issued;
          for (int k = 0; k < 7; ++k) q[k] += (1.0 - std::pow(0.98, issued)) * (qprior[k] - q[k]);
        }
        if (issued > pushed) {  // the last step fed the final token (a stop or token maxn): its logits are nextlog
          nextlog.assign(lg, lg + S.VOCAB);
          break;
        }
        continue;
      }
      // One command buffer per round (context update, drafts, verify: the drafts reach the verify pass's embedding
      // through tok_in on the GPU), unless the drafts are corrupted on the CPU (df_wrong) or QW_DFSPLIT=1 asks for
      // separate draft and verify GPU times.
      const bool split = df_wrong || df_split;
      id<MTLCommandBuffer> cbd = [queue commandBufferWithUnretainedReferences];
      // The drafter's context is updated lazily: rounds without drafts leave their captured rows pending in dfCapP
      // (contiguous from inj_pos) and the next drafting round enters them all, 8 rows per matmul instead of 1.
      const bool dfd = nd > 0 && !use_m && !pl;  // a DFlash draft this round
      id<MTLCommandBuffer> cbm = nil;     // DFlash probe round: MTP entries and shadow draft
      if (probing && !use_m && pend) {
        cbm = [queue commandBufferWithUnretainedReferences];
        begin(cbm); encode_mtp(pend, pos + fed - pend, hkeep, 0, mtp_tok, 0, true, mtp_tok, SHADOW); end();
        [cbm commit];
      }
      begin(cbd);
      if (inj_n && (dfd || inj_n + 1 + K > 64)) { encode_df_inject(inj_n, inj_pos, dfCapP, 0); inj_n = 0; }
      if (pend && !cbm) encode_mtp(pend, pos + fed - pend, hkeep, 0, mtp_tok, 0, use_m, tok_in, 4);  // + the MTP draft
      if (dfd) encode_df_draft(nd);
      end();
      if (split) [cbd commit];
      if (df_wrong) {  // test: corrupt some drafts (the output must not change)
        wait(cbd, "draft");
        for (int j = 0; j < nd; ++j) if (df_wrong == 1 || (gs.passes * 7 + j) % 3 == 0) ti[1 + j] = (ti[1 + j] + 1) % S.VOCAB;
      }
      const int cur0 = cur;
      id<MTLCommandBuffer> cb = split ? [queue commandBufferWithUnretainedReferences] : cbd;
      if (!inj_n) inj_pos = pos + fed;
      df_from = inj_pos; df_dst = dfCapP;  // verify rows land after the pending ones
      // fast mode: drafting rounds verify through the batched kernels (lossy); MTP probe rounds (auto) stay exact
      if (fast_vp && nd > 0 && !mk) encode_verify_p(cb, 1 + nd, pos + fed, 1);
      else encode_pass(cb, 1 + nd, pos + fed, 0, false, 0, 1, true, true);
      df_from = INT_MAX;
      if (mk) { begin(cb); copy_buf(H, 0, hkeep, 0, (size_t)(1 + nd) * S.HCD * 2); end(); }
      [cb commit];
      wait(cb, "verify");
      if (split) wait(cbd, "draft");
      const double gd = split ? cbd.GPUEndTime - cbd.GPUStartTime : 0.0;
      gs.gpu_draft_s += gd;
      const double gv = cb.GPUEndTime - cb.GPUStartTime;
      gs.gpu_verify_s += gv; gs.gpu_verify_at[1 + nd] += gv; gs.verify_n[1 + nd]++;
      ++gs.passes;
      const int* va = (const int*)amax.contents + 8;  // the verify pass's argmax per row
      int n = 0;
      while (n < nd && draft_ok(va, ti, lg, n)) { fast_relaxed += va[n] != ti[1 + n]; ++n; }
      ++rnd;
      if (cbm) {
        wait(cbm, "mtp");
        if (rnd > 3) pd_x += (cbm.GPUEndTime - cbm.GPUStartTime) * 1e3;
        ++sh_n; sh_ok += ((const int*)mtp_tok.contents)[SHADOW / 4] == va[0];
      }
      if (use_m) {
        pm_ms += (now_s() - tr0) * 1e3; ++pm_n; ++sh_n; sh_ok += n; df_mtp_rounds++;
      } else if (pl) {  // prompt-lookup rounds stay out of the width estimates
        ++pld_rounds; pld_drafted += nd; pld_accepted += n;
      } else {
        idle = nd ? 0 : idle + 1;
        // wall ms of the round: GPU time plus the CPU sync gap. Not the first round (rnd 1 here): it carries the
        // drafter's first-use cost (up to 2x a steady round on M5 Max), and as the only sample of width K it set dr
        // and kept 8-bit DFlash on plain decode for most of a run (1.09 vs 2.65 tokens per round, code 2K)
        if (rnd > 1) { csum[nd] += (now_s() - tr0) * 1e3; ccnt[nd]++; }
        if (df_trace) fprintf(stderr, "[eryth] df round %d: %d drafts, %d kept, wall %.2f ms, gpu %.2f ms\n", rnd - 1, nd, n, (now_s() - tr0) * 1e3, (gv + gd) * 1e3);
        if (probing && rnd > 3) { pd_ms += (now_s() - tr0) * 1e3; pd_tok += 1 + n; }  // not the first rounds
      }
      for (int k = 0; k < 7; ++k) {
        if (use_m || pl) break;
        if (k < nd && k <= n) q[k] += df_alpha * ((k < n ? 1.0 : 0.0) - q[k]);  // offered after k accepted drafts
        else q[k] += 0.02 * (qprior[k] - q[k]);
      }
      const int next = va[n];
      gs.drafted += nd;
      for (int i = 0; i < nd; ++i) gs.drafted_at[i]++;
      for (int i = 0; i < n; ++i) gs.accepted_at[i]++;
      // fast mode near-tie guard: the first used row (0..n) whose top-2 gap is under tau ends the round before its token
      int g = -1;
      if (fast_guard > 0 && (fast_vp || ecap > 0) && nd > 0 && !mk && df_adapt)
        for (int r = 0; r <= n; ++r) if (top2_gap(lg + (size_t)r * S.VOCAB, S.VOCAB) < (float)fast_guard) { g = r; break; }
      int keep = g >= 0 ? g : n;
      bool stopped = false;
      for (int i = 0; i < keep; ++i) if (is_stop(ti[1 + i])) { keep = i + 1; stopped = true; break; }
      gs.accepted += keep;
      const double tnow = now_s();
      for (int i = 0; i < keep; ++i) { out.push_back(ti[1 + i]); gs.tok_t.push_back(tnow); }
      // cut by the guard: the last kept draft stays unfed (rows 0..keep-1 are kept) and the next round is one exact
      // decode step that feeds it and decides the token the fast pass was unsure of
      const bool cut = g >= 0 && !stopped && (int)out.size() < maxn;
      const int m = cut ? keep : 1 + keep;
      pending_commit = m;
      cur = (cur0 + m) % NSLOT;
      inj_n += m;
      fed += m;
      if (mk) { pend = m; ptok.assign(ti + 1, ti + 1 + keep); }
      if (cut) {
        ++fast_guarded; force_plain = 1;
        if (stream_out(out, stop_at)) maxn = (int)out.size();
        continue;
      }
      if (stopped || (int)out.size() >= maxn) {
        if (stopped) stop_at = (int)out.size() - 1;
        nextlog.assign(lg + (size_t)(m - 1) * S.VOCAB, lg + (size_t)m * S.VOCAB);
        break;
      }
      out.push_back(next);
      gs.tok_t.push_back(tnow);
      if (mk) ptok.push_back(next);
      if (stream_out(out, stop_at)) maxn = (int)out.size();
    }
    if (mk) mtp_pend = feed_final ? mtp_settle(pend, ptok, pos + fed) : 0;  // not fed to the end: no state to continue
    if (inj_n) {  // keep the drafter's context complete for a later request
      id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
      begin(cb); encode_df_inject(inj_n, inj_pos, dfCapP, 0); end();
      [cb commit];
      wait(cb, "dflash context");
    }
  }
  int df_wrong = getenv("QW_DF_WRONG") ? atoi(getenv("QW_DF_WRONG")) : 0;  // test: 1 every draft wrong, 2 some
  const bool df_trace = getenv("QW_DFTRACE") != nullptr;  // print every DFlash round's width and time
  int df_adapt = getenv("QW_DFADAPT") ? atoi(getenv("QW_DFADAPT")) : 1;  // 0: always draft df_k
  int df_vocab = getenv("QW_DFVOCAB") ? atoi(getenv("QW_DFVOCAB")) : 65536;  // token ids the drafter scores
  double df_alpha = getenv("QW_DFALPHA") ? atof(getenv("QW_DFALPHA")) : 0.03;  // acceptance-rate EMA weight
  double df_hyst = getenv("QW_DFHYST") ? atof(getenv("QW_DFHYST")) : 0.9;    // keep drafting above this x plain
  int df_auto = 0;        // --draft auto: DFlash or MTP per run, after probing both (needs --mtp-weights)
  int df_autop = getenv("QW_DFAUTOP") ? atoi(getenv("QW_DFAUTOP")) : 24;  // auto: probe rounds
  int df_mtp_rounds = 0;  // auto mode: probe rounds that drafted with the MTP head
  int df_auto_pick = 0;   // auto mode: 1 DFlash, 2 MTP (0: the run ended while probing)
  double df_auto_rate[2] = {0, 0};  // auto mode: probe tokens per wall ms of DFlash, MTP
  int df_sel = getenv("QW_DFSEL") ? atoi(getenv("QW_DFSEL")) : 0;  // 1: candidate selector walk (no gain at width 2-3 on M5 Max)
  int df_split = getenv("QW_DFSPLIT") ? atoi(getenv("QW_DFSPLIT")) : 0;  // 1: draft and verify in separate buffers

  // Speculative decoding. Each round verifies the next token plus up to K drafts in one pass and keeps the longest
  // prefix the model agrees with (greedy) or the speculative-sampling prefix (sampled), so the output is the target's
  // own: a verify pass reproduces sequential decode bit for bit (MTLMathModeSafe, see docs/design.md). The conv rows are
  // committed and the delta-state slot advanced only for kept tokens; KV is overwritten by position. Drafts come from
  // the MTP head (use_mtp) or prompt lookup. With an MTP head loaded, every round first enters the MTP entries of the
  // positions the last pass kept (drafting or not), so they stay complete for later requests.
  // Invariant at the top of the loop: every emitted token but the last is fed, none of them is a stop.
  template <typename StopF>
  void spec_loop(std::vector<int>& out, int& stop_at, int maxn, const SampleP& sp_, std::mt19937_64& rng, int K,
                 bool use_mtp, bool feed_final, StopF is_stop, int fed0 = 0, const std::vector<int>* ptok0 = nullptr) {
    const bool greedy = sp_.temperature <= 0.f;
    const int pos = n_tokens;  // fed0 > 0: a continued dflash_loop (auto mode) has fed out[0..fed0) already
    K = std::min(K, NSLOT - 2);  // smode 0 writes slot (cur+1+t)%NSLOT: a pass may hold at most NSLOT-1 tokens
    std::vector<int> h;          // token history for prompt lookup
    if (!use_mtp) { h = live_toks; h.insert(h.end(), out.begin(), out.end()); }
    int fed = fed0;
    // pending MTP rows: hkeep rows [0, pend) hold the target states of positions pos+fed-pend.., each followed by
    // ptok[r]; the last of them is out.back(), the next token to feed. A fresh call has at most one such row; a continued
    // dflash_loop hands over the tokens of all of its rows (ptok0): up to NTMAX after a round that kept its drafts
    int pend = has_mtp ? mtp_pend : 0;
    if (use_mtp && pend == 0) die("MTP state missing (no pending row)");
    std::vector<int> ptok;
    if (ptok0) ptok = *ptok0;
    else if (pend) ptok = {out.back()};
    if ((int)ptok.size() < pend) die("mtp: %d pending rows, %zu tokens", pend, ptok.size());
    int* ti = (int*)tok_in.contents;
    int* pt = has_mtp ? (int*)mtp_tok.contents : nullptr;
    const size_t SCRATCH = 4 * 504;  // mtp_tok bytes for the argmax of sampled drafts (unused)
    std::vector<std::vector<double>> qv;  // sampled drafts: their distributions
    const float* lg = (const float*)logits.contents;
    auto wait = [&](id<MTLCommandBuffer> cb, const char* what) {
      gpu_wait(cb);
      if (cb.error) die("%s failed: %s", what, cb.error.localizedDescription.UTF8String);
    };
    for (int round = 0;; ++round) @autoreleasepool {  // per round: the 1-3 command buffers of a round go with it
      for (int r = 0; r < pend; ++r) pt[r] = ptok[r];
      if (is_stop(out.back()) || (int)out.size() >= maxn) {
        if (is_stop(out.back())) stop_at = (int)out.size() - 1;
        if (!feed_final) break;
        // feed the last token alone (after the pending MTP entries); its logits become nextlog
        ti[0] = out.back();
        id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
        if (pend) { begin(cb); encode_mtp(pend, pos + fed - pend, hkeep, 0, mtp_tok, 0); end(); }
        encode_pass(cb, 1, pos + fed, 1, false, 0, 1, true, true);
        if (has_mtp) { begin(cb); copy_buf(H, 0, hkeep, 0, S.HCD * 2); end(); }
        [cb commit];
        wait(cb, "decode");
        ++gs.passes; ++fed;
        pend = has_mtp ? 1 : 0;
        nextlog.assign(lg, lg + S.VOCAB);
        break;
      }
      const int kmax = std::min(K, maxn - (int)out.size());
      ti[0] = out.back();
      int nd = 0;
      id<MTLCommandBuffer> cbd = nil;
      if (use_mtp) {
        nd = kmax;
        if (greedy) {
          // draft 1 from the last pending row, the others chained on the MTP block's own state: all on the GPU,
          // the drafts land in tok_in[1..nd] for the verify pass
          cbd = [queue commandBufferWithUnretainedReferences];
          begin(cbd);
          encode_mtp(pend, pos + fed - pend, hkeep, 0, mtp_tok, 0, true, tok_in, 4);
          for (int j = 1; j < nd; ++j)
            encode_mtp(1, pos + fed + j - 1, H, (size_t)(j == 1 ? pend - 1 : 0) * S.HCD * 2, tok_in, 4 * j, true, tok_in,
                       4 * (j + 1));
          end();
          [cbd commit];
          if (mtp_wrong) {
            wait(cbd, "draft");
            for (int j = 0; j < nd; ++j)
              if (mtp_wrong == 1 || (round * 7 + j) % 3 == 0) ti[1 + j] = (ti[1 + j] + 1) % S.VOCAB;
          }
        } else {
          // sampled: each draft is drawn on the CPU from the MTP head's distribution (same sampling settings)
          qv.clear();
          for (int j = 0; j < nd; ++j) {
            id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
            begin(cb);
            if (j == 0) encode_mtp(pend, pos + fed - pend, hkeep, 0, mtp_tok, 0, true, mtp_tok, SCRATCH, true, 0);
            else encode_mtp(1, pos + fed + j - 1, H, (size_t)(j == 1 ? pend - 1 : 0) * S.HCD * 2, tok_in, 4 * j, true,
                            mtp_tok, SCRATCH, true, j);
            end();
            [cb commit];
            wait(cb, "draft");
            gs.gpu_draft_s += cb.GPUEndTime - cb.GPUStartTime;
            Dist q = dist((const float*)mtp_logits.contents + (size_t)j * S.VOCAB, S.VOCAB, sp_);
            ti[1 + j] = draw(q, rng);
            qv.push_back(dense(q, S.VOCAB));
          }
        }
      } else {
        int dr[NTMAX];
        nd = draft_lookup(h, kmax, dr);
        for (int i = 0; i < nd; ++i) ti[1 + i] = dr[i];
        if (pend) {
          cbd = [queue commandBufferWithUnretainedReferences];
          begin(cbd);
          encode_mtp(pend, pos + fed - pend, hkeep, 0, mtp_tok, 0);
          end();
          [cbd commit];
        }
      }
      // verify: the next token and the drafts in one pass (delta state written per token, smode 0)
      const int cur0 = cur;
      id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
      encode_pass(cb, 1 + nd, pos + fed, 0, false, 0, 1, true, true);
      if (has_mtp) { begin(cb); copy_buf(H, 0, hkeep, 0, (size_t)(1 + nd) * S.HCD * 2); end(); }
      [cb commit];
      wait(cb, "verify");
      if (cbd) { wait(cbd, "draft"); gs.gpu_draft_s += cbd.GPUEndTime - cbd.GPUStartTime; }
      const double gv = cb.GPUEndTime - cb.GPUStartTime;
      gs.gpu_verify_s += gv; gs.gpu_verify_at[1 + nd] += gv; gs.verify_n[1 + nd]++;
      ++gs.passes;
      const int* am = (const int*)amax.contents + 8;
      int n = 0, next = -1;
      if (greedy) {  // fast_margin > 0 (--fast-accept): also keep a draft within the margin of the row's top logit
        while (n < nd && draft_ok(am, ti, lg, n)) { fast_relaxed += am[n] != ti[1 + n]; ++n; }
        next = am[n];
      } else {
        for (; n < nd; ++n) {
          int repl;
          if (!spec_accept(dist(lg + (size_t)n * S.VOCAB, S.VOCAB, sp_), qv[n], ti[1 + n], rng, &repl)) { next = repl; break; }
        }
        if (next < 0) next = draw(dist(lg + (size_t)nd * S.VOCAB, S.VOCAB, sp_), rng);
      }
      gs.drafted += nd;
      for (int i = 0; i < nd; ++i) gs.drafted_at[i]++;
      for (int i = 0; i < n; ++i) gs.accepted_at[i]++;
      int keep = n;
      bool stopped = false;
      for (int i = 0; i < n; ++i) if (is_stop(ti[1 + i])) { keep = i + 1; stopped = true; break; }
      gs.accepted += keep;
      const double tnow = now_s();
      for (int i = 0; i < keep; ++i) {
        out.push_back(ti[1 + i]);
        if (!use_mtp) h.push_back(ti[1 + i]);
        gs.tok_t.push_back(tnow);
      }
      const int m = 1 + keep;  // fed in this pass and kept
      pending_commit = m;
      cur = (cur0 + m) % NSLOT;
      fed += m;
      // the kept rows of this pass now wait for their MTP entries, followed by the kept drafts and the next token
      if (has_mtp) { pend = m; ptok.assign(ti + 1, ti + 1 + keep); }
      if (stopped || (int)out.size() >= maxn) {
        if (stopped) stop_at = (int)out.size() - 1;
        nextlog.assign(lg + (size_t)(m - 1) * S.VOCAB, lg + (size_t)m * S.VOCAB);
        break;
      }
      out.push_back(next);
      if (!use_mtp) h.push_back(next);
      if (has_mtp) ptok.push_back(next);
      gs.tok_t.push_back(tnow);
      if (stream_out(out, stop_at)) maxn = (int)out.size();
    }
    if (has_mtp) mtp_pend = feed_final ? mtp_settle(pend, ptok, pos + fed) : 0;
  }


  // One pass with an encoder per dispatch and GPU timestamps; prints time per kernel family.
  void profile_pass(int nt_, int pos0) {
    int cur0 = cur, pc0 = pending_commit;
    pending_commit = 0;
    profile_run([&](id<MTLCommandBuffer> cb) { encode_pass(cb, nt_, pos0, 0, false, 0, 1, true, false); }, "pass", nt_, pos0);
    cur = cur0; pending_commit = pc0;
  }
  // false (nothing encoded) when the device has no timestamp counters
  template <typename F> bool profile_run(F&& encode, const char* what, int nt_, int pos0) {
    id<MTLCounterSet> ts = nil;
    for (id<MTLCounterSet> c in dev.counterSets) if ([c.name isEqualToString:MTLCommonCounterSetTimestamp]) ts = c;
    if (!ts) { fprintf(stderr, "[profile] no timestamp counters\n"); return false; }
    MTLCounterSampleBufferDescriptor* d = [MTLCounterSampleBufferDescriptor new];
    d.counterSet = ts; d.storageMode = MTLStorageModeShared; d.sampleCount = PROF_SAMPLES;
    NSError* err = nil;
    csb = [dev newCounterSampleBufferWithDescriptor:d error:&err];
    if (!csb) { fprintf(stderr, "[profile] %s\n", err.localizedDescription.UTF8String); return false; }
    profile = true; pnames.clear();
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    if (pstage) {
      pst_us.clear();
      encode(cb);
      pstage_flush();
      profile = false;
      double tot = 0;
      for (auto& a : pst_us) tot += a.second;
      fprintf(stderr, "[profile] %s nt=%d pos=%d: stage command buffers, sum %.1f us\n", what, nt_, pos0, tot);
      for (auto& a : pst_us) fprintf(stderr, "  %-14s %8.1f us  %5.1f%%\n", a.first.c_str(), a.second, 100 * a.second / tot);
      return true;
    }
    encode(cb);
    profile = false;
    MTLTimestamp c0, g0, c1, g1;
    [dev sampleTimestamps:&c0 gpuTimestamp:&g0];
    [cb commit];
    wait_ok(cb, "profile");
    [dev sampleTimestamps:&c1 gpuTimestamp:&g1];
    double ns_per_tick = g1 > g0 ? (double)(c1 - c0) / (double)(g1 - g0) : 1.0;
    NSData* r = [csb resolveCounterRange:NSMakeRange(0, 2 * pnames.size())];
    const MTLCounterResultTimestamp* t = (const MTLCounterResultTimestamp*)r.bytes;
    std::map<std::string, std::pair<double, int>> agg;
    double tot = 0;
    for (size_t i = 0; i < pnames.size(); ++i) {
      double us = (double)(t[2 * i + 1].timestamp - t[2 * i].timestamp) * ns_per_tick / 1e3;
      std::string k = pnames[i];
      size_t u = k.rfind('_');
      if (u != std::string::npos) k = k.substr(0, u);
      agg[k].first += us; agg[k].second += 1; tot += us;
    }
    double span = (double)(t[2 * pnames.size() - 1].timestamp - t[0].timestamp) * ns_per_tick / 1e3;
    fprintf(stderr, "[profile] %s nt=%d pos=%d: %zu dispatches, sum of kernel times %.1f us, span %.1f us (GPU cb %.1f us)\n",
            what, nt_, pos0, pnames.size(), tot, span, (cb.GPUEndTime - cb.GPUStartTime) * 1e6);
    std::vector<std::pair<double, std::string>> v;
    for (auto& a : agg) v.push_back({a.second.first, a.first});
    std::sort(v.rbegin(), v.rend());
    for (auto& a : v) fprintf(stderr, "  %-16s %8.1f us  %5.1f%%  x%d\n", a.second.c_str(), a.first, 100 * a.first / tot, agg[a.second].second);
    return true;
  }
};


// ------------------------------------------------------------------ main / CLI
// token ids separated by whitespace and/or commas; every id must be in [0, vocab) and the whole file must parse
static std::vector<int> read_ids(const std::string& path, int vocab) {
  FILE* f = fopen(path.c_str(), "r");
  if (!f) die("cannot open %s", path.c_str());
  std::vector<int> v; long long x; int r;
  while ((r = fscanf(f, " %lld", &x)) == 1) {
    if (x < 0 || x >= vocab) die("%s: token id %lld at index %zu is outside [0, %d)", path.c_str(), x, v.size(), vocab);
    v.push_back((int)x);
    if (fscanf(f, " ,") == EOF) break;
  }
  bool clean = r == EOF || feof(f);
  long at = ftell(f);
  fclose(f);
  if (!clean) die("%s: malformed token ids at byte %ld (after %zu ids)", path.c_str(), at, v.size());
  if (v.empty()) die("%s: no token ids", path.c_str());
  return v;
}


static void bw_test(Engine& e) {
  size_t n = (size_t)2 << 30;
  id<MTLBuffer> a = e.mk(n, true), o = e.mk(64);
  {  // incompressible contents (pseudo-random), so the probe measures real reads of written memory
    std::vector<std::thread> th;
    uint64_t* w = (uint64_t*)a.contents;
    const size_t nw = n / 8, NTH = 8;
    for (size_t k = 0; k < NTH; ++k)
      th.emplace_back([=]() { for (size_t i = k * nw / NTH; i < (k + 1) * nw / NTH; ++i) w[i] = splitmix64(i); });
    for (auto& t : th) t.join();
  }
  uint32_t cnt = (uint32_t)(n / 16);
  id<MTLComputePipelineState> p = e.pso("bw_probe");
  for (int it = 0; it < 6; ++it) {
    id<MTLCommandBuffer> cb = [e.queue commandBuffer];
    id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
    [en setComputePipelineState:p]; [en setBuffer:a offset:0 atIndex:0]; [en setBuffer:o offset:0 atIndex:1];
    [en setBytes:&cnt length:4 atIndex:2];
    [en dispatchThreads:MTLSizeMake(1 << 20, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [en endEncoding]; [cb commit];
    Engine::wait_ok(cb, "bandwidth probe");
    double t = cb.GPUEndTime - cb.GPUStartTime;
    fprintf(stderr, "[bw] read %.1f GB in %.2f ms: %.1f GB/s\n", n / 1e9, t * 1e3, n / 1e9 / t);
  }
}

static void page_in(Engine& e) {
  std::vector<std::thread> th;
  for (size_t f = 0; f < e.st.maps.size(); ++f)
    th.emplace_back([&, f]() {
      volatile uint8_t acc = 0;
      size_t pg = getpagesize();
      for (size_t o = 0; o < e.st.sizes[f]; o += pg) acc ^= e.st.maps[f][o];
    });
  for (auto& t : th) t.join();
}

// ------------------------------------------------------------------ serve mode (docs/protocol.md): JSON lines on stdin/stdout
static std::string jstr(const std::string& s) {
  std::string r = "\"";
  for (char c : s) {
    if (c == '"' || c == '\\') { r += '\\'; r += c; }
    else if (c == '\n') r += "\\n";
    else if ((unsigned char)c < 0x20) { char b[8]; snprintf(b, sizeof(b), "\\u%04x", c); r += b; }
    else r += c;
  }
  return r + "\"";
}
static std::string jints(const std::vector<int>& v) {
  std::string r = "[";
  for (size_t i = 0; i < v.size(); ++i) { if (i) r += ","; r += std::to_string(v[i]); }
  return r + "]";
}
// Status lines (docs/protocol.md): one line on stderr per generate, model load and refused command, for a person
// watching. --log-requests / --no-log-requests (flag 1/0), else ERYTH_LOG (0/off/false/no: off, anything else: on,
// empty: unset), else on when stderr is a terminal. `eryth server` turns them off in its engine: it writes its own.
static bool g_status = false;
static bool status_wanted(int flag, const char* env, bool tty) {
  if (flag >= 0) return flag != 0;
  if (env && *env) { std::string v = env; return !(v == "0" || v == "off" || v == "false" || v == "no"); }
  return tty;
}
static void status(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
static void status(const char* fmt, ...) {
  if (!g_status) return;
  char ts[16], msg[1024];
  time_t t = time(nullptr);
  struct tm tm;
  localtime_r(&t, &tm);
  strftime(ts, sizeof(ts), "%H:%M:%S", &tm);
  va_list ap; va_start(ap, fmt); vsnprintf(msg, sizeof(msg), fmt, ap); va_end(ap);
  fprintf(stderr, "[%s] %s\n", ts, msg);
}
// ------------------------------------------------------------------ per-chip tuning profile (tools/autotune.py)
// A profile holds launch-geometry knobs (QW_* variables and --nsg) that tools/autotune.py found fastest on one chip
// and validated as exact there. Lookup: --tune FILE, else $QW_TUNE (a file; "off" disables), else every *.json in
// <binary dir>/tune and <binary dir>/../tune (the engine's tune/ for build/eryth). The first profile whose chip
// (GPU name, architecture, core count) matches this GPU is applied, otherwise the built-in defaults. Variables
// already set in the environment and --nsg on the command line win over the profile.
struct Chip { std::string name, arch, os; int cores = 0; };
static Chip chip_info() {
  Chip c;
  id<MTLDevice> d = MTLCreateSystemDefaultDevice();
  c.name = d.name.UTF8String;
  c.arch = d.architecture.name.UTF8String;
  NSOperatingSystemVersion v = [NSProcessInfo processInfo].operatingSystemVersion;
  c.os = std::to_string(v.majorVersion) + "." + std::to_string(v.minorVersion) + "." + std::to_string(v.patchVersion);
  io_iterator_t it = 0;
  if (IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceMatching("AGXAccelerator"), &it) == KERN_SUCCESS) {
    for (io_object_t o; !c.cores && (o = IOIteratorNext(it)); IOObjectRelease(o)) {
      CFTypeRef p = IORegistryEntryCreateCFProperty(o, CFSTR("gpu-core-count"), kCFAllocatorDefault, 0);
      if (p && CFGetTypeID(p) == CFNumberGetTypeID()) CFNumberGetValue((CFNumberRef)p, kCFNumberIntType, &c.cores);
      if (p) CFRelease(p);
    }
    IOObjectRelease(it);
  }
  return c;
}
static std::string kernels_fnv() {  // FNV-1a of the embedded kernel source: a profile notes the kernels it was tuned on
  uint64_t h = 1469598103934665603ull;
  for (unsigned i = 0; i < kernels_metal_len; ++i) { h ^= kernels_metal[i]; h *= 1099511628211ull; }
  char b[24]; snprintf(b, sizeof(b), "%016llx", (unsigned long long)h);
  return b;
}
static std::string chip_json(const Chip& c) {
  return "{\"name\": " + jstr(c.name) + ", \"arch\": " + jstr(c.arch) + ", \"gpu_cores\": " + std::to_string(c.cores) +
         ", \"macos\": " + jstr(c.os) + ", \"kernels_fnv\": \"" + kernels_fnv() + "\"}";
}
static std::string g_tune = "none";  // the applied profile (result rows)
static void apply_tune(const std::string& arg, int& nsg) {
  static const char* keys[] = {"QW_GUSG", "QW_GUR", "QW_MDSG", "QW_HSPLIT", "QW_DX", "QW_KS", "QW_CMAX", "QW_PMIN",
                               "QW_QBK", "QW_NBK", "QW_BM32", "QW_NOSPLITK", "QW_BMG64"};
  std::string spec = !arg.empty() ? arg : getenv("QW_TUNE") ? getenv("QW_TUNE") : "";
  if (spec == "off" || spec == "0") { g_tune = "off"; return; }
  const bool expl = !spec.empty();
  std::vector<std::string> files;
  if (expl) files.push_back(spec);
  else {
    char exe[4096], rp[PATH_MAX]; uint32_t sz = sizeof(exe);
    if (_NSGetExecutablePath(exe, &sz) == 0 && realpath(exe, rp)) {
      std::string d = rp; d = d.substr(0, d.find_last_of('/'));
      for (const std::string& td : {d + "/tune", d + "/../tune"}) {
        DIR* dd = opendir(td.c_str());
        if (!dd) continue;
        std::vector<std::string> fs;
        while (dirent* en = readdir(dd)) {
          std::string n = en->d_name;
          if (n.size() > 5 && n.compare(n.size() - 5, 5, ".json") == 0) fs.push_back(td + "/" + n);
        }
        closedir(dd);
        std::sort(fs.begin(), fs.end());
        files.insert(files.end(), fs.begin(), fs.end());
      }
    }
  }
  if (files.empty()) { fprintf(stderr, "[eryth] tune: no profile found, built-in defaults\n"); return; }
  Chip c = chip_info();
  for (const std::string& f : files) {
    FILE* fp = fopen(f.c_str(), "rb");
    if (!fp) { if (expl) die("--tune %s: cannot open", f.c_str()); continue; }
    std::string txt; char buf[65536]; size_t n;
    while ((n = fread(buf, 1, sizeof(buf), fp)) > 0) txt.append(buf, n);
    fclose(fp);
    JP jp{txt.data(), txt.data() + txt.size()};
    JV doc = jp.doc();
    const JV* ch = doc.get("chip"); const JV* env = doc.get("env");
    if (jp.bad || !ch || !env || env->t != JV::OBJ) {
      if (expl) die("--tune %s: not a tune profile (needs \"chip\" and \"env\" objects)", f.c_str());
      fprintf(stderr, "[eryth] tune: skipping %s (not a tune profile)\n", f.c_str());
      continue;
    }
    auto cs = [&](const char* k) { const JV* v = ch->get(k); return v && v->t == JV::STR ? v->s : std::string(); };
    long long cores = 0; const JV* cv = ch->get("gpu_cores");
    if (cs("name") != c.name || cs("arch") != c.arch || !cv || !cv->is_int(1, 1 << 20, &cores) || cores != c.cores) {
      if (expl) fprintf(stderr, "[eryth] tune: %s is for %s (%s, %lld GPU cores), this is %s (%s, %d): built-in defaults\n",
                        f.c_str(), cs("name").c_str(), cs("arch").c_str(), cores, c.name.c_str(), c.arch.c_str(), c.cores);
      continue;
    }
    std::string applied;
    for (auto& kv : env->o) {
      if (std::find_if(std::begin(keys), std::end(keys), [&](const char* k) { return kv.first == k; }) == std::end(keys))
        die("tune profile %s: unknown knob %s", f.c_str(), kv.first.c_str());
      if (kv.second.t != JV::STR && kv.second.t != JV::NUM) die("tune profile %s: %s must be a string or number", f.c_str(), kv.first.c_str());
      if (const char* cur = getenv(kv.first.c_str())) { applied += " " + kv.first + "=" + cur + "(env)"; continue; }
      setenv(kv.first.c_str(), kv.second.s.c_str(), 1);
      applied += " " + kv.first + "=" + kv.second.s;
    }
    long long pn = 0;
    if (const JV* nv = doc.get("nsg")) {
      if (!nv->is_int(1, 8, &pn)) die("tune profile %s: nsg must be 1, 2, 4 or 8", f.c_str());
      if (nsg == 0) nsg = (int)pn;
      applied += " nsg=" + std::to_string(nsg) + (nsg != pn ? "(cmdline)" : "");
    }
    const JV* idv = doc.get("id");
    g_tune = idv && idv->t == JV::STR ? idv->s : f.substr(f.find_last_of('/') + 1);
    fprintf(stderr, "[eryth] tune: applied %s (%s):%s\n", g_tune.c_str(), f.c_str(), applied.empty() ? " defaults kept" : applied.c_str());
    if (cs("macos") != c.os)
      fprintf(stderr, "[eryth] tune: profile measured on macOS %s, this is %s; re-run `eryth tune` to re-measure\n", cs("macos").c_str(), c.os.c_str());
    if (cs("kernels_fnv") != kernels_fnv())
      fprintf(stderr, "[eryth] tune: kernels changed since this profile was measured; re-run `eryth tune` to re-measure\n");
    return;
  }
  if (!expl)  // an explicit --tune that does not match has said so above
    fprintf(stderr, "[eryth] tune: no profile for %s (%s, %d GPU cores), built-in defaults\n", c.name.c_str(), c.arch.c_str(), c.cores);
}
// `eryth tune ARGS`: runs tools/autotune.py (next to the binary's directory) with this binary
static int tune_main(int argc, char** argv) {
  char exe[4096], rp[PATH_MAX]; uint32_t sz = sizeof(exe);
  if (_NSGetExecutablePath(exe, &sz) != 0 || !realpath(exe, rp)) die("tune: cannot locate the binary");
  std::string d = rp; d = d.substr(0, d.find_last_of('/'));
  std::string py;
  for (const std::string& p : {d + "/tools/autotune.py", d + "/../tools/autotune.py"})
    if (access(p.c_str(), R_OK) == 0) { py = p; break; }
  if (py.empty())  // the tool drives the reference and exactness tools of the source tree, so it needs a checkout
    die("tune: tools/autotune.py not found next to %s; `eryth tune` runs from a source checkout (build/eryth tune)", rp);
  std::vector<std::string> a = {"python3", py, "--exe", rp};
  for (int i = 2; i < argc; ++i) a.push_back(argv[i]);
  std::vector<char*> av;
  for (auto& s : a) av.push_back((char*)s.c_str());
  av.push_back(nullptr);
  execvp("python3", av.data());
  die("tune: cannot run python3: %s", strerror(errno));
  return 1;
}
#include "drafters.inc"

// serve's `logits` command writes its raw row only into the directory given with --dump-dir, under a plain file name:
// no path separators, no symbolic links, regular files with one name only. Returns an error text, empty if written.
static std::string write_dump(int dirfd, const std::string& name, const void* data, size_t n) {
  if (dirfd < 0) return "dump is off: start the engine with --dump-dir DIR";
  if (name.empty() || name.size() > 255 || name == "." || name == ".." || name.find('/') != std::string::npos ||
      name.find('\0') != std::string::npos)
    return "dump must be a plain file name (it is written inside --dump-dir)";
  // O_NONBLOCK: a FIFO of that name fails instead of blocking the engine; truncated only once known to be a plain file
  const int fd = openat(dirfd, name.c_str(), O_WRONLY | O_CREAT | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC, 0600);
  if (fd < 0) return "cannot write " + name + ": " + strerror(errno);
  struct stat st;
  std::string err;
  if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_nlink != 1) err = "cannot write " + name + ": not a plain file";
  else if (ftruncate(fd, 0) != 0) err = "cannot write " + name + ": " + strerror(errno);
  const uint8_t* p = (const uint8_t*)data;
  for (size_t o = 0; err.empty() && o < n;) {
    const ssize_t r = write(fd, p + o, n - o);
    if (r < 0 && errno == EINTR) continue;
    if (r <= 0) err = "cannot write " + name + ": " + strerror(errno);
    else o += (size_t)r;
  }
  if (close(fd) != 0 && err.empty()) err = "cannot write " + name + ": " + strerror(errno);
  return err;
}
static int open_dump_dir(const std::string& dir) {
  const int fd = open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
  if (fd < 0) die("--dump-dir %s: %s", dir.c_str(), strerror(errno));
  return fd;
}

#include "presets.h"  // --preset, `presets` (after drafters.inc: drafter_cache())

// One request line of `eryth serve` (docs/protocol.md). Fields are read by type: absent or null gives the default,
// a field of another type is the request's error (the first one found), never a silent default.
struct ServeReq {
  JV r;
  std::string bad;
  explicit ServeReq(const std::string& line) {
    JP jp{line.data(), line.data() + line.size()};
    r = jp.doc();
    if (jp.bad || r.t != JV::OBJ) bad = "malformed JSON request";
  }
  void fail(const std::string& m) { if (bad.empty()) bad = m; }
  const JV* field(const char* k) const { const JV* v = r.get(k); return v && v->t != JV::NUL ? v : nullptr; }
  double fnum(const char* k, double d) {
    const JV* v = field(k);
    if (!v) return d;
    if (v->t == JV::NUM) return v->n;
    fail(std::string(k) + " must be a number");
    return d;
  }
  // an integer field in [lo, hi]
  long long inum(const char* k, long long d, long long lo, long long hi) {
    const JV* v = field(k);
    long long x;
    if (!v) return d;
    if (v->is_int(lo, hi, &x)) return x;
    fail(std::string(k) + " must be an integer in [" + std::to_string(lo) + ", " + std::to_string(hi) + "]");
    return d;
  }
  bool flag(const char* k) {
    const JV* v = field(k);
    if (!v) return false;
    if (v->t == JV::BOOL) return v->n != 0;
    fail(std::string(k) + " must be true or false");
    return false;
  }
  std::vector<int> ints(const char* k) {
    std::vector<int> v;
    const JV* a = field(k);
    if (!a) return v;
    long long x;
    if (a->t == JV::ARR)
      for (auto& y : a->a) {
        if (!y.is_int(INT32_MIN, INT32_MAX, &x)) break;
        v.push_back((int)x);
      }
    if (a->t != JV::ARR || v.size() != a->a.size()) {
      fail(std::string(k) + " must be an array of integers");
      v.clear();
    }
    return v;
  }
  std::string str(const char* k) const { const JV* v = field(k); return v && v->t == JV::STR ? v->s : std::string(); }
};

// the fields of a `generate` request; errors go to q.bad
struct GenReq {
  Engine::SampleP p;
  long long seed = -1;  // -1: random
  int maxn = 256, spec = 0, mtp = -1, df = -1;  // mtp, dflash -1: not asked (the defaults)
  std::string draft;  // "", "preset" or "none"
  bool stream = false;
  std::vector<int> stop_ids;
};
static GenReq gen_req(ServeReq& q) {
  GenReq g;
  g.p.temperature = (float)q.fnum("temperature", 0);
  g.p.top_p = (float)q.fnum("top_p", 1);
  g.p.min_p = (float)q.fnum("min_p", 0);
  g.stream = q.flag("stream");
  g.seed = q.inum("seed", -1, 0, INT64_MAX);
  g.maxn = (int)q.inum("max_tokens", 256, 0, INT32_MAX);
  g.spec = (int)q.inum("spec", 0, 0, 3);
  g.mtp = (int)q.inum("mtp", -1, 0, 3);
  g.df = (int)q.inum("dflash", -1, 0, NTMAX - 1);
  if (const JV* v = q.field("draft"); v && (v->t != JV::STR || (v->s != "preset" && v->s != "none")))
    q.fail("draft must be \"preset\" or \"none\"");
  else g.draft = q.str("draft");
  g.p.top_k = (int)q.inum("top_k", 0, 0, INT32_MAX);
  g.stop_ids = q.ints("stop_ids");
  if (!(g.p.temperature >= 0.f && g.p.temperature <= FLT_MAX) || !(g.p.top_p > 0.f && g.p.top_p <= 1.f) ||
      !(g.p.min_p >= 0.f && g.p.min_p <= 1.f))
    q.fail("temperature must be >= 0 and finite, top_p in (0, 1], min_p in [0, 1]");
  return g;
}

// the `info` reply
struct ServeInfo {
  std::string model;
  int bits = 0, vocab = 0, ctx = 0, n_tokens = 0, kv_bits = 0, bk_bits = 0, mtp_default = 0, dflash_default = 0,
      mtp_default_sampled = 0;
  size_t kv_bytes_per_token = 0, gpu_alloc = 0, snap_budget = 0;
  bool nax = false, mtp = false, dflash = false;
  std::string preset, settings = "null";  // settings: preset_json()
  std::vector<std::string> snaps;
};
static std::string info_json(const ServeInfo& i) {
  auto n = [](auto x) { return std::to_string(x); };
  std::string sn = "[";
  for (size_t k = 0; k < i.snaps.size(); ++k) sn += (k ? "," : "") + jstr(i.snaps[k]);
  return "{\"ok\": true, \"model\": " + jstr(i.model) + ", \"bits\": " + n(i.bits) + ", \"vocab\": " + n(i.vocab) +
         ", \"ctx\": " + n(i.ctx) + ", \"n_tokens\": " + n(i.n_tokens) + ", \"kv_bits\": " + n(i.kv_bits) +
         ", \"bk_bits\": " + n(i.bk_bits) + ", \"kv_bytes_per_token\": " + n(i.kv_bytes_per_token) +
         ", \"nax\": " + (i.nax ? "true" : "false") + ", \"mtp\": " + (i.mtp ? "true" : "false") +
         ", \"mtp_default\": " + n(i.mtp_default) + ", \"protocol\": 1, \"stream\": true, \"gpu_alloc_bytes\": " +
         n(i.gpu_alloc) + ", \"snapshot_budget_bytes\": " + n(i.snap_budget) + ", \"snapshots\": " + sn + "]" +
         ", \"dflash\": " + (i.dflash ? "true" : "false") + ", \"dflash_default\": " + n(i.dflash_default) +
         ", \"mtp_default_sampled\": " + n(i.mtp_default_sampled) + ", \"preset\": " + jstr(i.preset) +
         ", \"settings\": " + i.settings + "}";
}

static int serve_main(int argc, char** argv) {
  std::string model, tune;
  PresetReq rq;  // --preset and the flags that override it (presets.h)
  rq.serve = true;
  int dump_dir = -1;
  int nsg = 0, logreq = -1;
  bool nonax = false, plain = false, quiet = false;
  const double t_load = now_s();
  for (int i = 2; i < argc; ++i) {
    std::string a = argv[i];
    auto nx = [&]() { if (i + 1 >= argc) die("missing value for %s", a.c_str()); return std::string(argv[++i]); };
    if (a == "--model") model = nx();
    else if (a == "--preset") rq.preset = nx();
    else if (a == "--ctx") { std::string v = nx(); rq.ctx = v == "auto" ? 0 : atoi(v.c_str()); }
    else if (a == "--nsg") nsg = atoi(nx().c_str());
    else if (a == "--kv") rq.kv = atoi(nx().c_str());
    else if (a == "--mtp-weights") rq.mtpw = nx();
    else if (a == "--dflash") rq.dfdir = nx();
    else if (a == "--no-nax") nonax = true;
    else if (a == "--tune") tune = nx();
    else if (a == "--exact-plain" || a == "--no-fast-exact") plain = true;
    else if (a == "--fast-exact") plain = false;
    else if (a == "--quiet") quiet = true;
    else if (a == "--log-requests") logreq = 1;
    else if (a == "--no-log-requests") logreq = 0;
    else if (a == "--dump-dir") dump_dir = open_dump_dir(nx());
    else die("unknown arg %s", a.c_str());
  }
  if (model.empty()) die("usage: eryth serve --model DIR [--preset fastest|balanced|max-context|exact|none] [--ctx N|auto] [--nsg N] [--kv 8|16]\n"
                           "  [--mtp-weights FILE|off] [--dflash DIR|off] [--exact-plain] [--quiet] [--log-requests|--no-log-requests]\n"
                           "  [--no-nax] [--tune FILE|off] [--dump-dir DIR]");
  g_status = status_wanted(logreq >= 0 ? logreq : quiet ? 0 : -1, getenv("ERYTH_LOG"), isatty(2));
  rq.nonax = nonax; rq.plain = plain;
  preset_env(rq);
  const Preset ps = preset_for(model, rq);
  if (ps.on()) status("loading %s (preset %s, ctx %s, kv %d)", model.c_str(), ps.name.c_str(), ps.ctx ? std::to_string(ps.ctx).c_str() : "auto", ps.kv);
  else status("loading %s (ctx %s, kv %d)", model.c_str(), ps.ctx ? std::to_string(ps.ctx).c_str() : "auto", ps.kv);
  // without presets (--preset none), fast exact decoding as the engine does it: the MTP head find_drafters
  // (src/drafters.inc) finds, unless given, off or --exact-plain
  std::string mtpw = ps.mtpw;
  if (!ps.on() && mtpw.empty() && !plain && rq.mtpw != "off") mtpw = find_drafters(model).mtp;
  apply_tune(tune, nsg);  // before Engine: its knobs are read from the environment when it is constructed
  Engine e;
  e.kvbits = ps.kv;
  e.mtp_path = mtpw;
  e.df_path = ps.dfdir;
  e.rsplit = ps.rsplit; e.puniq = ps.puniq;
  if (nonax) e.nax_req = 0;
  e.init(model, nsg, ps.ctx);
  // the drafts of a generate that names no drafter (no spec > 0, mtp or dflash): the preset's (greedy: its drafter;
  // sampled: MTP); without presets, MTP for both, 2 per pass at 4 bits on M5, else 1 (docs/design.md, fast exact)
  int mtp_g = 0, df_g = 0, mtp_s = 0;
  if (ps.on()) { mtp_g = ps.draft == "mtp" ? ps.k : 0; df_g = ps.draft == "dflash" ? ps.k : 0; mtp_s = ps.mtp_sampled; }
  else mtp_g = mtp_s = plain ? 0 : e.bits < 8 && e.nax ? 2 : 1;
  if (!e.has_mtp) mtp_g = mtp_s = 0;
  if (!e.has_df) df_g = 0;
  preset_log(ps, e.maxctx);
  if (!quiet && !e.has_mtp && !e.has_df && (ps.on() ? ps.name != "exact" && !ps.found && !plain : !plain)) drafter_hint();
  if (e.has_mtp && !quiet) fprintf(stderr, "[eryth] MTP head %s; default drafts per pass %d (sampled %d)\n", mtpw.empty() ? "in the model" : mtpw.c_str(), mtp_g, mtp_s);
  double tw = now_s();
  page_in(e);
  fprintf(stderr, "[eryth] weights paged in %.2fs; serving (ctx %d)\n", now_s() - tw, e.maxctx);
  {
    // the drafter a greedy generate that names none gets: the preset's, or (--preset none) the MTP default
    char dr[32];
    if (df_g) snprintf(dr, sizeof dr, "dflash%d", df_g);
    else if (mtp_g) snprintf(dr, sizeof dr, "mtp%d", mtp_g);
    else snprintf(dr, sizeof dr, "no drafter");
    status("ready in %.1f s: %s%s%d-bit · ctx %d · kv %d · %s", now_s() - t_load, ps.on() ? ps.name.c_str() : "",
           ps.on() ? " · " : "", e.bits, e.maxctx, e.kvbits, dr);
  }
  std::string mname = model;
  while (!mname.empty() && mname.back() == '/') mname.pop_back();
  {
    // hf snapshot dirs: report the repo name
    size_t p = mname.find("models--");
    if (p != std::string::npos) { mname = mname.substr(p + 8); mname = mname.substr(0, mname.find('/')); }
    else mname = mname.substr(mname.find_last_of('/') + 1);
    for (size_t i = 0; i + 1 < mname.size(); ++i) if (mname[i] == '-' && mname[i + 1] == '-') { mname.replace(i, 2, "/"); }
  }
  // for the status lines: tokens prefilled (and their time) since the live state was last restored, reset or generated
  // from; the rest of a generate's prompt came from the cache
  long pf_n = 0;
  double pf_ms = 0;
  int n_gen = 0;
  bool stopped = false;  // a streaming generate was stopped by a line on stdin (the server's cancel)
  std::string line;
  while (std::getline(std::cin, line)) {
    if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
    std::string reply, cmd_done;
    double t0 = now_s();
    @autoreleasepool {
      ServeReq q(line);
      e.evicted.clear();
      const std::string cmd = q.str("cmd");
      auto inum = [&](const char* k, long long d, long long lo, long long hi) { return q.inum(k, d, lo, hi); };
      auto ints = [&](const char* k) { return q.ints(k); };
      auto str = [&](const char* k) { return q.str(k); };
      std::string& bad = q.bad;
      const JV& r = q.r;
      char buf[512];
      if (!bad.empty()) {
        reply = "{\"ok\": false, \"error\": " + jstr(bad) + "}";
      } else if (cmd == "info") {
        ServeInfo in;
        in.model = mname; in.bits = e.bits; in.vocab = e.S.VOCAB; in.ctx = e.maxctx; in.n_tokens = e.n_tokens; in.kv_bits = e.kvbits;
        in.bk_bits = e.bk8 ? 8 : 16; in.kv_bytes_per_token = e.kv_bytes_per_token(); in.nax = e.nax; in.mtp = e.has_mtp;
        in.mtp_default = mtp_g; in.gpu_alloc = (size_t)e.dev.currentAllocatedSize; in.snap_budget = e.snap_budget();
        for (auto& sn : e.snaps) in.snaps.push_back(sn.name);
        in.dflash = e.has_df; in.dflash_default = df_g; in.mtp_default_sampled = mtp_s;
        in.preset = ps.name; in.settings = preset_json(ps, e.maxctx);
        reply = info_json(in);
      } else if (cmd == "reset") {
        e.flush_commit();
        e.reset();
        pf_n = 0, pf_ms = 0;
        reply = "{\"ok\": true, \"n_tokens\": 0}";
      } else if (cmd == "prefill") {
        std::vector<int> ids = ints("ids");
        bool oor = false;
        for (int x : ids) if (x < 0 || x >= e.S.VOCAB) oor = true;
        if (!bad.empty()) reply = "{\"ok\": false, \"error\": " + jstr(bad) + "}";
        else if (oor) reply = "{\"ok\": false, \"error\": \"token id out of range\"}";
        else if (e.n_tokens + (int)ids.size() > e.maxctx)
          reply = "{\"ok\": false, \"error\": \"context full: n_tokens + ids > ctx\"}";
        else {
          // optional "path": "chunk8" (8-token passes, bit-identical to decode) or "batched"; default: by length
          std::string path = str("path");
          int saved = e.prefill_mode;
          if (path == "chunk8") e.prefill_mode = 1; else if (path == "batched") e.prefill_mode = 2;
          e.live_prefill(ids);
          e.prefill_mode = saved;
          double ms = (now_s() - t0) * 1e3;
          pf_n += (long)ids.size(), pf_ms += ms;
          snprintf(buf, sizeof(buf), "{\"ok\": true, \"n_tokens\": %d, \"prompt_n\": %zu, \"prompt_ms\": %.3f, \"prompt_tps\": %.2f}",
                   e.n_tokens, ids.size(), ms, ms > 0 ? ids.size() / (ms / 1e3) : 0.0);
          reply = buf;
        }
      } else if (cmd == "generate") {
        if (e.n_tokens == 0) reply = "{\"ok\": false, \"error\": \"empty state: prefill first\"}";
        else {
          GenReq gr = gen_req(q);
          Engine::SampleP p = gr.p;
          // "stream": true -> one {"event": "token", "ids": [...]} line per batch of decoded tokens (docs/protocol.md). A line
          // arriving on stdin meanwhile (the server's cancel) stops generation at the next token; it is then read and
          // answered as a command of its own.
          e.streamed = 0;
          e.on_tokens = nullptr;
          stopped = false;
          if (gr.stream)
            e.on_tokens = [&stopped](const int* ids, int n) {
              std::string ev = "{\"event\": \"token\", \"ids\": " + jints(std::vector<int>(ids, ids + n)) + "}\n";
              fputs(ev.c_str(), stdout);
              fflush(stdout);
              struct pollfd pfd = {0, POLLIN, 0};
              return stopped = poll(&pfd, 1, 0) > 0;
            };
          p.seed = gr.seed >= 0 ? (uint64_t)gr.seed : (uint64_t)std::random_device{}();  // absent or null: random
          const int maxn = gr.maxn, spec = gr.spec;
          int mtp = gr.mtp;
          const std::vector<int>& stop_ids = gr.stop_ids;
          bool hit = false;
          int df = gr.df;
          // a request that names no drafter (spec > 0, mtp or dflash) gets the default drafts above; "draft": "none"
          // decodes plainly, "draft": "preset" is the default
          if (!(spec > 0 || mtp >= 0 || df >= 0) && gr.draft != "none") {
            if (p.temperature > 0.f) mtp = mtp_s;
            else { mtp = mtp_g; df = df_g; }
          }
          mtp = std::max(mtp, 0); df = std::max(df, 0);
          e.df_k = e.has_df ? std::min(df, e.df_B - 1) : 0;
          if (!bad.empty()) {
            e.on_tokens = nullptr;
            reply = "{\"ok\": false, \"error\": " + jstr(bad) + "}";
          } else if (mtp > 0 && !e.has_mtp) {
            reply = "{\"ok\": false, \"error\": \"mtp needs an MTP head: start the engine with --mtp-weights FILE\"}";
          } else if (df > 0 && !e.has_df) {
            reply = "{\"ok\": false, \"error\": \"dflash needs the DFlash drafter: start the engine with --dflash DIR\"}";
          } else {
            const int n0 = e.n_tokens;
            std::vector<int> out = e.live_generate(maxn, p, stop_ids, hit, spec, mtp);
            double ms = (now_s() - t0) * 1e3;
            const Engine::GenStats& g = e.gs;
            if (g_status) {
              char pf[64] = "", dr[64] = "";
              if (pf_n > 0) snprintf(pf, sizeof(pf), " prefill %.0f t/s", pf_ms > 0 ? pf_n / (pf_ms / 1e3) : 0.0);
              if (g.drafted > 0)
                snprintf(dr, sizeof(dr), " · %s%d acc %.2f", mtp > 0 ? "mtp" : "spec", mtp > 0 ? mtp : spec, (double)g.accepted / g.drafted);
              status("#%d prompt %d (cache %ld)%s · decode %zu @ %.1f t/s%s · %s", ++n_gen, n0, std::max(0L, n0 - pf_n), pf,
                     out.size(), ms > 0 ? out.size() / (ms / 1e3) : 0.0, dr, hit ? "stop" : stopped ? "cancelled" : "length");
            }
            pf_n = 0, pf_ms = 0;
            snprintf(buf, sizeof(buf), ", \"finish\": \"%s\", \"predicted_n\": %zu, \"predicted_ms\": %.3f, \"predicted_tps\": %.2f, "
                     "\"n_tokens\": %d, \"spec_drafted\": %d, \"spec_accepted\": %d, \"passes\": %d, \"gpu_draft_ms\": %.3f, "
                     "\"gpu_verify_ms\": %.3f", hit ? "stop" : "length", out.size(), ms, ms > 0 ? out.size() / (ms / 1e3) : 0.0,
                     e.n_tokens, g.drafted, g.accepted, g.passes, g.gpu_draft_s * 1e3, g.gpu_verify_s * 1e3);
            std::vector<int> dat(g.drafted_at, g.drafted_at + 3), aat(g.accepted_at, g.accepted_at + 3);
            reply = "{\"ok\": true, \"ids\": " + jints(out) + buf + ", \"drafted_at\": " + jints(dat) +
                    ", \"accepted_at\": " + jints(aat) +
                    ", \"draft\": \"" + (mtp > 0 ? "mtp" : df > 0 && p.temperature <= 0.f ? "dflash" : spec > 0 ? "lookup" : "none") + "\"}";
          }
        }
      } else if (cmd == "snapshot") {
        std::string name = str("name");
        if (name.empty()) reply = "{\"ok\": false, \"error\": \"name required\"}";
        else {
          size_t b = e.take_snapshot(name);
          snprintf(buf, sizeof(buf), "{\"ok\": true, \"n_tokens\": %d, \"bytes\": %zu, \"ms\": %.3f}", e.n_tokens, b, (now_s() - t0) * 1e3);
          reply = b ? std::string(buf) : "{\"ok\": false, \"error\": \"snapshot does not fit in the GPU memory budget\"}";
        }
      } else if (cmd == "restore") {
        Engine::Snap* s = e.find_snap(str("name"));
        if (!s) reply = "{\"ok\": false, \"error\": \"no such snapshot\"}";
        else {
          e.restore_snapshot(*s);
          pf_n = 0, pf_ms = 0;
          snprintf(buf, sizeof(buf), "{\"ok\": true, \"n_tokens\": %d, \"ms\": %.3f}", e.n_tokens, (now_s() - t0) * 1e3);
          reply = buf;
        }
      } else if (cmd == "truncate") {
        int n = (int)inum("n", -1, 0, INT32_MAX);
        Engine::Snap* hitp = nullptr;
        if (n != e.n_tokens)
          for (auto& s : e.snaps)
            if (s.n == n && n <= e.n_tokens && std::equal(s.toks.begin(), s.toks.end(), e.live_toks.begin())) hitp = &s;
        if (n == e.n_tokens) {
          snprintf(buf, sizeof(buf), "{\"ok\": true, \"n_tokens\": %d}", e.n_tokens);
          reply = buf;
        } else if (!hitp) {
          reply = "{\"ok\": false, \"error\": \"truncate needs n == n_tokens or the position of a snapshot of this prefix\"}";
        } else {
          e.restore_snapshot(*hitp);
          pf_n = 0, pf_ms = 0;
          snprintf(buf, sizeof(buf), "{\"ok\": true, \"n_tokens\": %d, \"ms\": %.3f}", e.n_tokens, (now_s() - t0) * 1e3);
          reply = buf;
        }
      } else if (cmd == "cancel") {
        reply = "{\"ok\": true}";  // stops a streaming generate (see above); on its own a no-op
      } else if (cmd == "drop") {
        std::string name = str("name");
        bool had = e.find_snap(name) != nullptr;
        e.drop_snap(name);
        reply = had ? "{\"ok\": true}" : "{\"ok\": false, \"error\": \"no such snapshot\"}";
      } else if (cmd == "logits") {
        // debugging/testing: top-k of the next-token logits, plus the full row's log-softmax normaliser
        int k = (int)inum("k", 5, 0, INT32_MAX);
        if (!bad.empty()) reply = "{\"ok\": false, \"error\": " + jstr(bad) + "}";
        else if (e.nextlog.empty()) reply = "{\"ok\": false, \"error\": \"empty state\"}";
        else {
          const float* lg = e.nextlog.data();
          std::vector<int> idx(e.S.VOCAB);
          for (int i = 0; i < e.S.VOCAB; ++i) idx[i] = i;
          k = std::max(1, std::min(k, e.S.VOCAB));
          std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) {
            const float x = Engine::lkey(lg[a]), y = Engine::lkey(lg[b]);
            return x > y || (x == y && a < b);
          });
          double m = lg[idx[0]], s = 0;
          for (int i = 0; i < e.S.VOCAB; ++i) s += exp(lg[i] - m);
          double lse = m + log(s);
          std::string ids = "[", vals = "[";
          for (int i = 0; i < k; ++i) {
            if (i) { ids += ","; vals += ","; }
            ids += std::to_string(idx[i]);
            snprintf(buf, sizeof(buf), "%.6f", lg[idx[i]] - lse); vals += buf;
          }
          const JV* dv = r.get("dump");
          std::string derr;
          if (!std::isfinite(lse)) derr = "the logits are not finite";  // and "nan" is not JSON
          else if (dv && dv->t != JV::NUL) derr = write_dump(dump_dir, str("dump"), lg, (size_t)e.S.VOCAB * 4);
          if (!derr.empty()) reply = "{\"ok\": false, \"error\": " + jstr(derr) + "}";
          else reply = "{\"ok\": true, \"ids\": " + ids + "], \"logprobs\": " + vals + "]}";
        }
      } else {
        reply = "{\"ok\": false, \"error\": " + jstr("unknown cmd '" + cmd + "'") + "}";
      }
      cmd_done = cmd;
    }
    if (g_status && reply.compare(0, 13, "{\"ok\": false") == 0) {
      size_t at = reply.find("\"error\": ");
      std::string why = at == std::string::npos ? reply : reply.substr(at + 9, reply.size() - at - 10);
      status("error %s: %s", cmd_done.empty() ? "(no cmd)" : cmd_done.c_str(), why.c_str());
    }
    // every command that can create, grow or evict snapshots reports their current sizes (a name missing here was
    // evicted to stay inside the GPU memory budget)
    static const char* SNAPCMDS[] = {"info", "reset", "prefill", "generate", "snapshot", "restore", "truncate", "drop"};
    bool snapcmd = false;
    for (const char* c : SNAPCMDS) if (cmd_done == c) snapcmd = true;
    if (snapcmd && !reply.empty() && reply.back() == '}') {
      std::string sb = "{";
      for (size_t i = 0; i < e.snaps.size(); ++i) {
        if (i) sb += ", ";
        sb += jstr(e.snaps[i].name) + ": " + std::to_string(e.snap_bytes(e.snaps[i]));
      }
      sb += "}";
      std::string ev;
      for (size_t i = 0; i < e.evicted.size(); ++i) ev += (i ? ", " : "") + jstr(e.evicted[i]);
      reply.insert(reply.size() - 1, ", \"snapshot_bytes\": " + sb + (ev.empty() ? "" : ", \"evicted\": [" + ev + "]"));
    }
    fprintf(stdout, "%s\n", reply.c_str());
    fflush(stdout);
  }
  return 0;
}


// Distribution check for speculative sampling (no GPU): drafts drawn from q, accepted or replaced by spec_accept
// against p, must come out distributed as p, and the accept rate must be sum_i min(p_i, q_i). Synthetic logits; q is
// p plus noise, with extra mass on tokens p does not have, so both the accept and the replacement path run.
static int selftest_spec() {
  const Shape sh = builtin_shape();  // no model: the kernels' default shapes
  std::mt19937_64 g(12345);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<float> lp(sh.VOCAB), lq(sh.VOCAB);
  for (int i = 0; i < sh.VOCAB; ++i) { lp[i] = -20.f; lq[i] = -20.f; }
  for (int i = 0; i < 64; ++i) { float x = 3.f * nd(g); lp[1000 + i] = x; lq[1000 + i] = x + 0.7f * nd(g); }
  for (int i = 0; i < 8; ++i) lq[1064 + i] = 3.f * nd(g) + 2.f;          // draft mass where p is 0
  struct Case { const char* name; Engine::SampleP p, q; };
  Engine::SampleP a; a.temperature = 0.8f; a.top_k = 40;
  Engine::SampleP b = a; b.top_p = 0.9f; b.min_p = 0.02f;
  Engine::SampleP c; c.temperature = 1.0f;
  Case cases[] = {{"top_k 40", a, a}, {"top_k 40 + top_p 0.9 + min_p 0.02", b, b}, {"p top_k 40, q full softmax", a, c}};
  const int N = 2000000;
  int fail = 0;
  for (auto& cs : cases) {
    Engine::Dist P = Engine::dist(lp.data(), sh.VOCAB, cs.p), Q = Engine::dist(lq.data(), sh.VOCAB, cs.q);
    std::vector<double> pv = Engine::dense(P, sh.VOCAB), qv = Engine::dense(Q, sh.VOCAB);
    double overlap = 0;
    for (int i = 0; i < sh.VOCAB; ++i) overlap += std::min(pv[i], qv[i]);
    std::vector<int> cnt(sh.VOCAB, 0);
    int acc = 0;
    for (int n = 0; n < N; ++n) {
      int d = Engine::draw(Q, g), r = -1;
      if (Engine::spec_accept(P, qv, d, g, &r)) { ++acc; ++cnt[d]; } else ++cnt[r];
    }
    double tv = 0, tv_base = 0;
    std::vector<int> base(sh.VOCAB, 0);
    for (int n = 0; n < N; ++n) ++base[Engine::draw(P, g)];
    for (int i = 0; i < sh.VOCAB; ++i) { tv += fabs(cnt[i] / (double)N - pv[i]); tv_base += fabs(base[i] / (double)N - pv[i]); }
    tv /= 2; tv_base /= 2;
    double ar = acc / (double)N;
    bool ok = tv < 2.5 * tv_base + 1e-3 && fabs(ar - overlap) < 0.003;
    fail += !ok;
    printf("%s %-36s p support %zu, q support %zu: TV(out, p) %.5f (plain draws from p: %.5f), accept %.4f "
           "(expected %.4f)\n", ok ? "PASS" : "FAIL", cs.name, P.idx.size(), Q.idx.size(), tv, tv_base, ar, overlap);
  }
  return fail ? 1 : 0;
}

// Sampling edge cases (no GPU): temperatures at the ends of the float range and logits that are not finite give a valid
// token and finite weights, and ordinary settings the distribution they always gave.
static int selftest_dist() {
  const Shape sh = builtin_shape();  // no model: the kernels' default shapes
  std::vector<float> lg(sh.VOCAB);
  std::mt19937_64 g(3);
  std::normal_distribution<float> nd(0.f, 5.f);
  for (auto& x : lg) x = nd(g);
  lg[777] = 60.f; lg[778] = 60.f;
  int fail = 0;
  auto check = [&](const char* name, const std::vector<float>& l, float temp, float top_p, int top_k, int want, size_t support) {
    Engine::SampleP p; p.temperature = temp; p.top_p = top_p; p.top_k = top_k;
    const Engine::Dist d = Engine::dist(l.data(), sh.VOCAB, p);
    bool ok = !d.idx.empty() && d.idx.size() == d.w.size() && std::isfinite(d.tot) && d.tot > 0;
    for (double w : d.w) ok &= std::isfinite(w) && w >= 0;
    if (want >= 0) ok &= d.idx[0] == want;
    if (support) ok &= d.idx.size() == support;
    for (int i = 0; ok && i < 100; ++i) { const int t = Engine::draw(d, g); ok &= t >= 0 && t < sh.VOCAB; }
    fail += !ok;
    printf("%s %s: support %zu, top %d\n", ok ? "PASS" : "FAIL", name, d.idx.size(), d.idx.empty() ? -1 : d.idx[0]);
  };
  check("temperature 1", lg, 1.f, 1.f, 0, 777, sh.VOCAB);
  check("temperature 1, top_k 40", lg, 1.f, 1.f, 40, 777, 40);
  check("temperature 1e-38", lg, 1e-38f, 1.f, 0, 777, 1);
  check("temperature 1e-38, top_p 0.9", lg, 1e-38f, 0.9f, 0, 777, 1);
  check("smallest temperature", lg, FLT_TRUE_MIN, 1.f, 5, 777, 1);
  check("largest temperature", lg, FLT_MAX, 1.f, 0, 777, sh.VOCAB);
  std::vector<float> n = lg;
  for (int i = 0; i < sh.VOCAB; i += 3) n[i] = NAN;  // 777 = 3 * 259 among them
  check("some logits NaN", n, 1.f, 0.95f, 0, 778, 0);
  check("some logits NaN, top_k 20", n, 1.f, 1.f, 20, 778, 20);
  n.assign(sh.VOCAB, NAN);
  check("all logits NaN", n, 1.f, 0.95f, 20, 0, 1);
  n = lg; n[5] = INFINITY;
  check("one logit +inf", n, 1.f, 1.f, 0, 5, 1);
  return fail ? 1 : 0;
}

// The safetensors checks on one file, without a GPU: index it, then view every quantized matrix and read every small
// BF16/F32 tensor as the loader does. A bad file ends in die() (exit 1 and a message).
static int selftest_store(const std::string& path) {
  FILE* f = fopen(path.c_str(), "rb");
  if (!f) die("cannot open %s", path.c_str());
  std::vector<uint8_t> d; uint8_t buf[65536]; size_t n;
  while ((n = fread(buf, 1, sizeof(buf), f)) > 0) d.insert(d.end(), buf, buf + n);
  fclose(f);
  Store s;
  uint64_t hl = 0;
  if (d.size() < 8) die("%s: too short for a safetensors file", path.c_str());
  memcpy(&hl, d.data(), 8);
  Store::check_header_len(path, hl, d.size());
  s.maps.push_back(d.data()); s.bufs.push_back(nil); s.bdelta.push_back((16 - (8 + hl) % 16) % 16);
  s.index(path, d.data(), d.size(), hl, 0);
  for (auto& kv : s.t) {
    const std::string& k = kv.first;
    if (k.size() > 7 && k.compare(k.size() - 7, 7, ".scales") == 0) {
      const QMat m = s.q(k.substr(0, k.size() - 7));
      printf("%s %dx%d %d-bit\n", k.substr(0, k.size() - 7).c_str(), m.rows, m.K, m.bits);
    } else if (kv.second.dtype == "BF16" || kv.second.dtype == "F32") {
      printf("%s %zu values\n", k.c_str(), s.f32(k).size());
    }
  }
  printf("ok %zu tensors\n", s.t.size());
  return 0;
}

// Routing and token selection on activations that are not numbers (small kernels on random weights, no model): every
// expert and token id they hand on must be in range, since the next kernels index weights with it. The same kernels on
// ordinary input: ids in range, the same for 1- and 8-row passes and the batched prefill, and a hash of all results
// to compare builds (the optional argument is a kernels.metal to run instead of the built-in one).
static int selftest_nan(const char* file) {
  const Shape sh = builtin_shape();  // no model: the kernels' default shapes
  @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) die("no Metal device");
    NSString* src = file ? [NSString stringWithContentsOfFile:@(file) encoding:NSUTF8StringEncoding error:nil]
                         : [[NSString alloc] initWithBytes:kernels_metal length:kernels_metal_len encoding:NSUTF8StringEncoding];
    if (!src) die("cannot read %s", file);
    const int nsg = 2, dxv = 0x721301;
    MTLCompileOptions* opt = [MTLCompileOptions new];
    opt.preprocessorMacros = @{@"MODEL_BITS" : @4, @"NSG" : @(nsg), @"EXP" : @0, @"GUSG" : @4, @"GUR" : @2, @"MDSG" : @8, @"HSPLIT" : @4,
                               @"KV8" : @0, @"KS" : @64, @"BK8" : @0, @"QBK" : @32, @"DX" : @(dxv), @"PUNIQ" : @1};
    opt.languageVersion = MTLLanguageVersion3_2;
    opt.mathMode = MTLMathModeSafe;
    NSError* err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opt error:&err];
    if (!lib) die("metal compile failed: %s", err.localizedDescription.UTF8String);
    id<MTLCommandQueue> q = [dev newCommandQueue];
    auto run = [&](const char* kn, std::vector<id<MTLBuffer>> bufs, std::vector<uint32_t> consts, int tgs, int threads) {
      id<MTLFunction> f = [lib newFunctionWithName:@(kn)];
      id<MTLComputePipelineState> ps = f ? [dev newComputePipelineStateWithFunction:f error:&err] : nil;
      if (!ps) die("no pipeline %s", kn);
      id<MTLCommandBuffer> cb = [q commandBuffer];
      id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
      [en setComputePipelineState:ps];
      for (size_t i = 0; i < bufs.size(); ++i) [en setBuffer:bufs[i] offset:0 atIndex:i];
      for (size_t i = 0; i < consts.size(); ++i) [en setBytes:&consts[i] length:4 atIndex:bufs.size() + i];
      [en dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
      [en endEncoding]; [cb commit]; [cb waitUntilCompleted];
      if (cb.status != MTLCommandBufferStatusCompleted) die("%s failed", kn);
    };
    auto buf = [&](size_t n) {
      id<MTLBuffer> b = [dev newBufferWithLength:n options:MTLResourceStorageModeShared];
      if (!b) die("alloc failed");
      memset(b.contents, 0, n);
      return b;
    };
    std::mt19937 g(11);
    std::normal_distribution<float> nd(0.f, 1.f);
    auto bf = [](float f) { uint32_t u; memcpy(&u, &f, 4); return (uint16_t)(u >> 16); };
    auto fill = [&](id<MTLBuffer> b, float scale) { for (size_t i = 0; i < b.length / 2; ++i) ((uint16_t*)b.contents)[i] = bf(scale * nd(g)); };
    const int R = NTMAX;
    id<MTLBuffer> X = buf((size_t)R * sh.HID * 2), D = buf((size_t)sh.NE * sh.HID * 2), W = buf((size_t)sh.FFN * sh.HID / 2),
                  S = buf((size_t)sh.FFN * sh.HID / 64 * 2), B = buf((size_t)sh.FFN * sh.HID / 64 * 2);
    fill(X, 1.f); fill(D, 0.03f); fill(S, 0.01f); fill(B, 0.01f);
    for (size_t i = 0; i < W.length / 4; ++i) ((uint32_t*)W.contents)[i] = g();
    uint64_t hash = 1469598103934665603ull;
    auto mix = [&](const void* p, size_t n) { for (size_t i = 0; i < n; ++i) hash = (hash ^ ((const uint8_t*)p)[i]) * 1099511628211ull; };
    struct RouteH { int e[8][8]; float sc[8][8]; float sh[8]; int nu; int uniq[65]; };
    int fail = 0;
    auto report = [&](bool ok, const std::string& what) { fail += !ok; printf("%s %s\n", ok ? "PASS" : "FAIL", what.c_str()); };
    const int ntg = (sh.NE / 4 + 1 + nsg - 1) / nsg + ((dxv & 256) ? sh.FFN / 4 / nsg : 0);
    for (int bad : {0, 1}) {
      const std::string tag = bad ? " (NaN rows)" : "";
      // the router: one 8-row pass, then each row alone
      std::vector<std::vector<int>> ids(R);
      id<MTLBuffer> lg8 = nil;
      if (bad) for (int t : {0, 3, 7}) ((uint16_t*)X.contents)[t * sh.HID + 5] = 0x7fc0;
      for (int width : {R, 1}) {
        bool ok = true, same = true;
        for (int t0 = 0; t0 < R; t0 += width) {
          id<MTLBuffer> x = buf((size_t)width * sh.HID * 2), lg = buf((size_t)width * (sh.NE + 1) * 4), rt = buf(ROUTE_STRIDE),
                        done = buf(16), ho = buf((size_t)width * (sh.TOPK + 1) * sh.FFN * 2);
          memcpy(x.contents, (uint8_t*)X.contents + (size_t)t0 * sh.HID * 2, x.length);
          memset(rt.contents, 0xa5, ROUTE_STRIDE);
          run(width == 1 ? "router_1_1" : "router_1_8", {x, D, W, S, B, W, S, B, lg, rt, done, W, S, B, W, S, B, ho}, {}, ntg, 32 * nsg);
          const RouteH& r = *(const RouteH*)rt.contents;
          std::vector<int> all;
          for (int t = 0; t < width; ++t) {
            std::vector<int> e(r.e[t], r.e[t] + sh.TOPK);
            for (int i : e) ok &= i >= 0 && i < sh.NE;
            all.insert(all.end(), e.begin(), e.end());
            if (width > 1) ids[t] = e; else same &= e == ids[t0];
            if (!bad) { mix(r.e[t], 32); mix(r.sc[t], 32); mix(&r.sh[t], 4); }
          }
          std::sort(all.begin(), all.end()); all.erase(std::unique(all.begin(), all.end()), all.end());
          ok &= r.nu == (int)all.size() && std::equal(all.begin(), all.end(), r.uniq);
          if (width > 1) lg8 = lg;
        }
        report(ok, "router, passes of " + std::to_string(width) + ": ids in range, unique list right" + tag);
        if (width == 1) report(same, "router: 1-row passes route as the 8-row pass" + tag);
      }
      id<MTLBuffer> re = buf(R * sh.TOPK * 4), rsc = buf(R * sh.TOPK * 4), rsh = buf(R * 4);
      run("route_p", {lg8, re, rsc, rsh}, {(uint32_t)R}, 1, 256);
      bool same = true;
      for (int t = 0; t < R; ++t)
        for (int j = 0; j < sh.TOPK; ++j) {
          const int i = ((int*)re.contents)[t * sh.TOPK + j];
          same &= i >= 0 && i < sh.NE && i == ids[t][j];
        }
      report(same, "route_p (prefill): the same ids, in range" + tag);
      // token selection over a vocabulary of 70000: the argmax kernels and the drafter's top 16
      const int V = 70000;
      id<MTLBuffer> lv = buf((size_t)2 * V * 4), part = buf((size_t)2 * V * 8), o1 = buf(16), o2 = buf(16), cand = buf(2 * 16 * 4), un = buf(2 * 16 * 4);
      float* l = (float*)lv.contents;
      int want[2] = {0, 0};
      for (int t = 0; t < 2; ++t) {
        for (int i = 0; i < V; ++i) { l[t * V + i] = bad ? NAN : nd(g); if (l[t * V + i] > l[t * V + want[t]]) want[t] = i; }
        for (int i = 0; i < V; ++i) { ((float*)part.contents)[2 * (t * V + i)] = bad ? -INFINITY : l[t * V + i]; ((float*)part.contents)[2 * (t * V + i) + 1] = bad ? 3.0e38f : i; }
      }
      run("argmax_rows", {lv, o1}, {(uint32_t)V}, 2, 1024);
      run("argmax_final", {part, o2}, {(uint32_t)V}, 2, 1024);
      run("df_topk", {lv, cand, un}, {(uint32_t)V}, 2, 1024);
      const int *a = (int*)o1.contents, *b = (int*)o2.contents, *c = (int*)cand.contents;
      report(a[0] == want[0] && a[1] == want[1] && b[0] == want[0] && b[1] == want[1], "argmax_rows, argmax_final: the first maximum, 0 without one" + tag);
      bool ok = c[0] == want[0] && c[16] == want[1];
      for (int i = 0; i < 32; ++i) ok &= c[i] >= 0 && c[i] < V;
      report(ok, "df_topk: ids in range" + tag);
      if (!bad) { mix(re.contents, re.length); mix(rsc.contents, rsc.length); mix(rsh.contents, rsh.length); mix(c, 128); mix(un.contents, 128); mix(a, 8); mix(b, 8); }
    }
    printf("hash of the results on ordinary input: %016llx\n", hash);
    return fail ? 1 : 0;
  }
}

// KV8 indexer block keys (no model): q8_0 rows of IHD int8 + IHD/32 halves = 136 bytes, so every odd block starts 8
// bytes off a 16-byte boundary. idx_score (decode _1 and prefill _8) over random blocks must equal a scalar CPU
// dequantization for odd and even blocks alike.
static int selftest_bk8() {
  const Shape sh = builtin_shape();  // no model: the kernels' default shapes
  @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    NSString* src = [[NSString alloc] initWithBytes:kernels_metal length:kernels_metal_len encoding:NSUTF8StringEncoding];
    MTLCompileOptions* opt = [MTLCompileOptions new];
    opt.preprocessorMacros = @{@"MODEL_BITS" : @4, @"NSG" : @2, @"EXP" : @0, @"GUSG" : @4, @"MDSG" : @8, @"HSPLIT" : @4,
                               @"KV8" : @1, @"KS" : @64, @"BK8" : @1, @"QBK" : @32, @"DX" : @0x1301};
    opt.languageVersion = MTLLanguageVersion3_2;
    opt.mathMode = MTLMathModeSafe;
    NSError* err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opt error:&err];
    if (!lib) die("metal compile failed: %s", err.localizedDescription.UTF8String);
    const int IH = 4, NB = 2051;  // > BTOPK blocks (sparse), odd count
    const size_t BKR = sh.IHD + sh.IHD / 16;
    std::mt19937 g(7);
    std::uniform_int_distribution<int> qd(-127, 127);
    std::uniform_real_distribution<float> ud(-1.f, 1.f);
    std::vector<uint8_t> bk(NB * BKR);
    for (int b = 0; b < NB; ++b) {
      for (int i = 0; i < sh.IHD; ++i) bk[b * BKR + i] = (uint8_t)(int8_t)qd(g);
      for (int s = 0; s < sh.IHD / 32; ++s) { __fp16 h = (__fp16)(0.001f + 0.02f * (ud(g) + 1.f)); memcpy(&bk[b * BKR + sh.IHD + 2 * s], &h, 2); }
    }
    std::vector<uint16_t> iq(IH * sh.IHD);
    std::vector<float> qf(IH * sh.IHD);
    for (int i = 0; i < IH * sh.IHD; ++i) {
      float x = ud(g); uint32_t u; memcpy(&u, &x, 4); u &= 0xffff0000u; memcpy(&qf[i], &u, 4); iq[i] = (uint16_t)(u >> 16);
    }
    id<MTLBuffer> bIQ = [dev newBufferWithBytes:iq.data() length:iq.size() * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bBK = [dev newBufferWithBytes:bk.data() length:bk.size() options:MTLResourceStorageModeShared];
    id<MTLBuffer> bS = [dev newBufferWithLength:NB * 4 options:MTLResourceStorageModeShared];
    StepP p{NB * sh.CR - 1, 1, 0, 0, NSLOT, 0, NB * sh.CR, 0, 0, NTMAX};  // the token right after block NB-1 completed
    uint32_t tpt = (NB + 255) / 256;
    int fail = 0;
    for (const char* kn : {"idx_score_1", "idx_score_8"}) {
      id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithUTF8String:kn]];
      id<MTLComputePipelineState> ps = f ? [dev newComputePipelineStateWithFunction:f error:&err] : nil;
      if (!ps) die("no pipeline %s", kn);
      memset(bS.contents, 0xff, NB * 4);
      id<MTLCommandBuffer> cb = [[dev newCommandQueue] commandBuffer];
      id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
      [en setComputePipelineState:ps];
      [en setBuffer:bIQ offset:0 atIndex:0]; [en setBuffer:bBK offset:0 atIndex:1]; [en setBuffer:bS offset:0 atIndex:2];
      [en setBytes:&p length:sizeof(p) atIndex:3]; [en setBytes:&tpt length:4 atIndex:4];
      [en dispatchThreadgroups:MTLSizeMake(tpt, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      [en endEncoding]; [cb commit]; [cb waitUntilCompleted];
      if (cb.error) die("%s failed: %s", kn, cb.error.localizedDescription.UTF8String);
      const float* s = (const float*)bS.contents;
      double maxe[2] = {0, 0}; int bad[2] = {0, 0};
      for (int b = 0; b < NB; ++b) {
        double a[4] = {0, 0, 0, 0};
        for (int h = 0; h < IH; ++h)
          for (int gq = 0; gq < sh.IHD / 32; ++gq) {
            __fp16 sc; memcpy(&sc, &bk[b * BKR + sh.IHD + 2 * gq], 2);
            double ag = 0;
            for (int i = 0; i < 32; ++i) ag += (double)qf[h * sh.IHD + gq * 32 + i] * (int8_t)bk[b * BKR + gq * 32 + i];
            a[h] += ag * (double)(float)sc;
          }
        double ref = 0;
        for (int h = 0; h < IH; ++h) ref += std::max(a[h], 0.0);
        ref /= sqrt((double)sh.IHD);
        double e = fabs(s[b] - ref) / std::max(1e-3, fabs(ref));
        maxe[b & 1] = std::max(maxe[b & 1], e);
        if (!(e < 1e-4)) ++bad[b & 1];
      }
      bool ok = bad[0] == 0 && bad[1] == 0;
      fail += !ok;
      printf("%s %s: %d blocks, max rel err even %.2e odd %.2e, mismatches even %d odd %d\n", ok ? "PASS" : "FAIL", kn, NB,
             maxe[0], maxe[1], bad[0], bad[1]);
    }
    return fail ? 1 : 0;
  }
}

#ifndef ERYTH_NO_SERVER
// server-rs (Rust, linked in by build.sh): `eryth server` (the OpenAI-compatible server, which runs this binary's
// `serve` as its engine), --version and --help
extern "C" int eryth_server_main(int argc, char** argv);
#endif

int main(int argc, char** argv) {
  if (argc > 1 && std::string(argv[1]) == "serve") return serve_main(argc, argv);
#ifndef ERYTH_NO_SERVER
  {
    std::string a = argc > 1 ? argv[1] : "help";
    if (a == "server" || a == "help" || a == "-h" || a == "--help" || a == "-V" || a == "--version")
      return eryth_server_main(argc, argv);
  }
#endif
  if (argc > 1 && std::string(argv[1]) == "selftest-spec") return selftest_spec();
  if (argc > 1 && std::string(argv[1]) == "selftest-bk8") return selftest_bk8();
  if (argc > 1 && std::string(argv[1]) == "selftest-dist") return selftest_dist();
  if (argc > 1 && std::string(argv[1]) == "selftest-nan") return selftest_nan(argc > 2 ? argv[2] : nullptr);
  if (argc == 3 && std::string(argv[1]) == "selftest-store") return selftest_store(argv[2]);
  if (argc == 3 && std::string(argv[1]) == "selftest-dflash") {  // DIR: the checks on a drafter's config.json
    Engine e; e.S = builtin_shape(); e.df_path = argv[2]; e.df_config();
    printf("ok\n");
    return 0;
  }
  if (argc == 4 && std::string(argv[1]) == "selftest-serve") {  // serve's request reader and info reply, no model
    const std::string what = argv[2];
    if (what == "info") {  // NAME: the info reply for a model of that name
      ServeInfo in;
      in.model = argv[3];
      in.snaps = {"a", argv[3]};
      printf("%s\n", info_json(in).c_str());
      return 0;
    }
    if (what != "generate") die("selftest-serve info NAME | generate LINE");
    ServeReq q(argv[3]);  // LINE: the fields a generate request carries, or the request's error
    GenReq g = gen_req(q);
    if (!q.bad.empty()) { printf("{\"ok\": false, \"error\": %s}\n", jstr(q.bad).c_str()); return 1; }
    printf("{\"ok\": true, \"temperature\": %.9g, \"top_p\": %.9g, \"min_p\": %.9g, \"top_k\": %d, \"seed\": %lld, "
           "\"max_tokens\": %d, \"spec\": %d, \"mtp\": %d, \"dflash\": %d, \"draft\": %s, \"stream\": %s, \"stop_ids\": %s}\n",
           g.p.temperature, g.p.top_p, g.p.min_p, g.p.top_k, g.seed, g.maxn, g.spec, g.mtp, g.df, jstr(g.draft).c_str(),
           g.stream ? "true" : "false", jints(g.stop_ids).c_str());
    return 0;
  }
  if (argc == 4 && std::string(argv[1]) == "selftest-dump") {  // DIR NAME: the serve `logits` dump, no model
    const std::string err = write_dump(open_dump_dir(argv[2]), argv[3], "eryth", 5);
    printf("%s\n", err.empty() ? "ok" : err.c_str());
    return err.empty() ? 0 : 1;
  }
  if (argc > 1 && std::string(argv[1]) == "chip") { printf("%s\n", chip_json(chip_info()).c_str()); return 0; }
  if (argc > 1 && std::string(argv[1]) == "tune") return tune_main(argc, argv);
  if (argc > 1 && std::string(argv[1]) == "drafters") return drafters_main(argc, argv);
  if (argc > 1 && std::string(argv[1]) == "selftest-drafters") return selftest_drafters(argc, argv);
  if (argc > 1 && std::string(argv[1]) == "presets") return presets_main(argc, argv);
  if (argc > 1 && std::string(argv[1]) == "selftest-presets") return selftest_presets();
  @autoreleasepool {
    std::string model, ids_path, out_path, dump_logits, dump_layers;
    int probe = -1;
    std::string draft_test, ref_tokens, results_path, tag;  // "FILE" (drafts are the true tokens) or "FILE:wrong" (drafts always wrong)
    std::string mtpw, tune, dfdir;
    int dfk = -1, dfauto = 0;
    int fast = 0, fastx = 1, fastvp = -1, tfw = 8, fastecap = -1, fastrs = -1, fastpu = -1, fasthead = -1, fastmvh = -1, fastpld = -1; double fastacc = -1, fastguard = -1;
    PresetReq rq;  // --preset and the flags that override it (presets.h)
    std::string tf_path, tf_out;  // --tf: teacher-force these ids after the prompt, logits of every row to --tf-out
    int gen = 128, spec = 0, nsg = 0, warmup = 1024, mtpk = 0, vbench = 0;
    bool bw = false, quiet = false, prof = false, nonax = false;
    for (int i = 1; i < argc; ++i) {
      std::string a = argv[i];
      auto nx = [&]() { if (i + 1 >= argc) die("missing value for %s", a.c_str()); return std::string(argv[++i]); };
      if (a == "--model") model = nx();
      else if (a == "--ids") ids_path = nx();
      else if (a == "--gen") gen = atoi(nx().c_str());
      else if (a == "--preset") rq.preset = nx();
      else if (a == "--spec") { rq.spec = atoi(nx().c_str()); if (rq.spec < 0) die("--spec and --mtp must be >= 0"); }
      else if (a == "--mtp") { rq.mtp = atoi(nx().c_str()); if (rq.mtp < 0) die("--spec and --mtp must be >= 0"); }
      else if (a == "--mtp-weights") mtpw = nx();
      else if (a == "--dflash") dfdir = nx();
      else if (a == "--df") {
        const std::string v = nx(); char* end; const long k = strtol(v.c_str(), &end, 10);
        if (v.empty() || *end || k < 0 || k > NTMAX - 1) die("--df must be an integer in [0, %d]", NTMAX - 1);
        dfk = (int)k;
      }
      else if (a == "--draft") { std::string v = nx(); if (v != "auto") die("--draft: only 'auto'"); dfauto = 1; }
      else if (a == "--draft-test") draft_test = nx();
      else if (a == "--fast-exact") fastx = 1;  // the default since 0.2.2
      else if (a == "--exact-plain" || a == "--no-fast-exact") fastx = 0;
      else if (a == "--fast-verify") fastvp = atoi(nx().c_str());
      else if (a == "--fast-accept") fastacc = atof(nx().c_str());
      else if (a == "--fast-guard") fastguard = atof(nx().c_str());
      else if (a == "--fast-ecap") fastecap = atoi(nx().c_str());
      else if (a == "--fast-rsplit") fastrs = atoi(nx().c_str());
      else if (a == "--fast-puniq") fastpu = atoi(nx().c_str());
      else if (a == "--fast-head") fasthead = atoi(nx().c_str());
      else if (a == "--fast-mvh") fastmvh = atoi(nx().c_str());
      else if (a == "--fast-pld") fastpld = atoi(nx().c_str());
      else if (a == "--fast-pld-k") setenv("QW_PLDK", nx().c_str(), 1);
      else if (a == "--fast-head-delta") setenv("QW_FHDELTA", nx().c_str(), 1);
      else if (a == "--tf") tf_path = nx();
      else if (a == "--tf-out") tf_out = nx();
      else if (a == "--tf-width") tfw = atoi(nx().c_str());
      else if (a == "--ref-tokens") ref_tokens = nx();
      else if (a == "--results") results_path = nx();
      else if (a == "--tag") tag = nx();
      else if (a == "--nsg") nsg = atoi(nx().c_str());
      else if (a == "--ctx") { std::string v = nx(); rq.ctx = v == "auto" ? 0 : atoi(v.c_str()); if (rq.ctx < 0 || (rq.ctx == 0 && v != "auto")) die("--ctx must be a positive integer or auto"); }
      else if (a == "--kv") rq.kv = atoi(nx().c_str());
      else if (a == "--out") out_path = nx();
      else if (a == "--dump-logits") dump_logits = nx();
      else if (a == "--dump-layers") dump_layers = nx();
      else if (a == "--probe") probe = atoi(nx().c_str());
      else if (a == "--bw") bw = true;
      else if (a == "--quiet") quiet = true;
      else if (a == "--warmup") warmup = atoi(nx().c_str());
      else if (a == "--profile") prof = true;
      else if (a == "--verify-bench") vbench = atoi(nx().c_str());
      else if (a == "--no-nax") nonax = true;
      else if (a == "--tune") tune = nx();
      else die("unknown arg %s", a.c_str());
    }
    if (model.empty()) die("usage: eryth --model DIR --ids FILE [--gen N] [--preset fastest|balanced|max-context|exact|none]\n"
                           "  flags that override the preset: [--ctx N|auto] [--kv 8|16] [--spec K] [--mtp K] [--mtp-weights FILE|off]\n"
                           "  [--dflash DIR|off [--df K] [--draft auto]] [--nsg N] [--out FILE] [--dump-logits FILE]\n"
                           "  [--dump-layers FILE] [--bw] [--no-nax] [--tune FILE|off] [--exact-plain] [--tf IDS --tf-out FILE] [--verify-bench REPS]\n"
                           "  eryth presets [--model DIR] [--json] | eryth drafters --model DIR | eryth serve ... | eryth chip\n"
                           "  eryth tune --model DIR [autotune.py args]");
    rq.mtpw = mtpw; rq.dfdir = dfdir; rq.df = dfk; rq.draft_auto = dfauto; rq.draft_test = !draft_test.empty();
    rq.plain = !fastx; rq.rsplit = fastrs; rq.puniq = fastpu; rq.nonax = nonax;
    rq.diag = prof || bw || vbench > 0 || probe >= 0 || !dump_logits.empty() || !dump_layers.empty() || !tf_path.empty();
    preset_env(rq);
    Preset ps = preset_for(model, rq);
    ps.lossy = fastacc > 0 || fastecap > 0 || fastvp > 0 || fasthead == 1;
    const int ctx = ps.ctx, kv = ps.kv;
    spec = std::max(rq.spec, 0); mtpk = std::max(rq.mtp, 0);
    mtpw = ps.mtpw; dfdir = ps.dfdir;
    if (ps.draft == "mtp") { mtpk = ps.k; if (dfk < 0) dfk = 0; }
    if (ps.draft == "dflash") { dfk = ps.k; if (dfdir.empty()) die("--df K needs --dflash DIR (eryth drafters --model DIR --with-dflash)"); }
    if (ps.on()) fastx = ps.fast_exact;  // the exact preset decodes plainly
    fastrs = ps.rsplit; fastpu = ps.puniq;
    if (mtpk > 0 && mtpw.empty() && !ps.mtp_builtin) die("--mtp K needs --mtp-weights FILE (eryth drafters --model DIR)");
    if (mtpk > 3) die("--mtp max 3 (verify passes of up to 4 tokens)");
    if (mtpk > 0 && spec > 0) die("--mtp and --spec are exclusive");
    if (gen < 1) die("--gen must be >= 1 (it counts the first token, which comes from the prefill)");
    if (spec < 0 || mtpk < 0) die("--spec and --mtp must be >= 0");
    // the logit dump has one row per emitted token, written by the plain and prompt-lookup loops only: a mode that
    // writes fewer rows is refused, never a short file (drafter weights alone are fine: the run then decodes plainly)
    if (!dump_logits.empty() && (mtpk > 0 || dfk > 0 || dfauto))
      die("--dump-logits records plain decoding only: drop --mtp K, --df K and --draft auto (drafter weights may stay)");
    if (!dump_logits.empty() && (prof || vbench > 0 || !tf_path.empty()))
      die("--dump-logits records a decode run: not with --profile, --verify-bench or --tf");
    apply_tune(tune, nsg);  // before Engine: its knobs are read from the environment when it is constructed
    Engine e;
    e.kvbits = kv;
    // lossy knobs (off; not in any preset): batched verify of DFlash drafts (--fast-verify / QW_FASTVP), relaxed
    // acceptance (--fast-accept / QW_FASTACC). `fast` stays 0: the lossy --fast preset is not in this release.
    // batched prefill-kernel verify: off in the preset (1-row 28-36 ms vs 5-8 ms exact; dispatch-bound)
    if (fastvp >= 0) e.fast_vp = fastvp;
    if (fast || fastacc >= 0) e.fast_margin = fastacc >= 0 ? fastacc : 0.0;
    if (fast || fastguard >= 0) e.fast_guard = fastguard >= 0 ? fastguard : 0.0;
    // exact speedups (same tokens and logits): row split of hc_pre/hc_post/out_inject, parallel unique-expert list
    // --fast-exact: only levers whose tokens equal plain greedy decoding by construction (docs/design.md):
    // row split, parallel unique list, MTP chain of 2 at 4 bits on M5
    if (fast || fastx || fastrs >= 0) e.rsplit = fastrs >= 0 ? fastrs : 1;
    if (fast || fastx || fastpu >= 0) e.puniq = fastpu >= 0 ? fastpu : 1;
    // lossy: drop lone low-weight experts of draft rows in verify passes (thousandths of the routing weight)
    if (fast || fastecap >= 0) e.ecap = fastecap >= 0 ? fastecap : 0;
    // the certified head (--fast-head 2) is exact but not in --fast-exact: its worst-case bound covered the whole vocab
    if (fast || fastx || fasthead >= 0) e.fhead = fasthead >= 0 ? fasthead : fastx ? 0 : 1;
    if (fast || fastmvh >= 0) e.mvh = fastmvh >= 0 ? fastmvh : 0;
    if (fast || fastpld >= 0) e.pld_n = fastpld >= 0 ? fastpld : 0;
    if (getenv("QW_FHDELTA")) e.fh_delta = atof(getenv("QW_FHDELTA"));
    // fast exact decoding (default): drafter weights not given are looked up (find_drafters, src/drafters.inc), but only
    // what the drafter rule below would use: at 4 bits the MTP head (DFlash only without one), at 8 bits DFlash (the
    // MTP head only without one); each costs GPU memory, so context. --exact-plain loads only what is given and drafts
    // only when asked (--mtp K, --df K).
    // Diagnostic runs (logit or layer dumps, profiles, verify benches, teacher forcing, probes, draft tests, --bw) look
    // nothing up: they measure or dump the plain pass, and the logit dump is written by the plain loop only.
    const bool diag = !dump_logits.empty() || !dump_layers.empty() || prof || vbench > 0 || !tf_path.empty() || probe >= 0 ||
                      !draft_test.empty() || bw;
    bool df_found = false;
    if (!ps.on() && fastx && spec == 0 && !diag && (mtpw.empty() || dfdir.empty())) {  // presets found them already
      DrafterPaths d = find_drafters(model);
      const int mb = model_bits(model, false);
      if (mtpw.empty() && dfk < 0 && !(mb == 8 && dfdir.empty() && !d.dflash.empty() && mtpk == 0)) mtpw = d.mtp;
      if (dfdir.empty() && mtpk == 0 && !(mb < 8 && !mtpw.empty())) { dfdir = d.dflash; df_found = !dfdir.empty(); }
    }
    e.mtp_path = mtpw;
    e.df_path = dfdir;
    if (nonax) e.nax_req = 0;
    e.init(model, nsg, ctx);
    // the tiled lm_head (DX 0x800000) reads 4- and 8-bit weights only, so not the 2-bit copy of a 4-bit model's head;
    // and head_cert rescores with lm_head's mv path, not the tiled one
    if (e.fhead && (e.dx & 0x800000) && (e.fhead == 2 || e.bits < 8)) {
      fprintf(stderr, "[eryth] --fast-head: this tune uses the tiled lm_head (DX 0x800000), so the exact head\n");
      e.fhead = 0;
    }
    if (e.fhead) e.fhead_build();
    if (bw) { bw_test(e); if (ids_path.empty()) return 0; }
    preset_log(ps, e.maxctx);
    std::vector<int> prompt = read_ids(ids_path, e.S.VOCAB);
    if ((long)prompt.size() + gen + 8 > e.maxctx) die("prompt %zu + gen %d exceeds the context %d", prompt.size(), gen, e.maxctx);
    if (spec > 3) die("--spec max 3 (verify passes of up to 4 tokens)");
    const std::vector<int> eos = e.S.stop_ids;
    auto is_eos = [&](int t) { return std::find(eos.begin(), eos.end(), t) != eos.end(); };
    FILE* fl = dump_logits.empty() ? nullptr : fopen(dump_logits.c_str(), "w");
    if (!dump_logits.empty() && !fl) die("--dump-logits %s: %s", dump_logits.c_str(), strerror(errno));
    auto log_top = [&](int step, int t) {
      if (!fl) return;
      const float* lg = (const float*)e.logits.contents + (size_t)t * e.S.VOCAB;
      std::vector<int> idx(e.S.VOCAB);
      for (int i = 0; i < e.S.VOCAB; ++i) idx[i] = i;
      std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(), [&](int a, int b) { return lg[a] > lg[b] || (lg[a] == lg[b] && a < b); });
      fprintf(fl, "%d", step);
      for (int i = 0; i < 5; ++i) fprintf(fl, " %d:%.5f", idx[i], lg[idx[i]]);
      fprintf(fl, "\n");
    };

    // warm-up: touch every weight page once so the first timed pass is not a page-in
    double tw = now_s();
    {
      std::vector<std::thread> th;
      for (size_t f = 0; f < e.st.maps.size(); ++f)
        th.emplace_back([&, f]() {
          volatile uint8_t acc = 0;
          size_t pg = getpagesize();
          for (size_t o = 0; o < e.st.sizes[f]; o += pg) acc ^= e.st.maps[f][o];
        });
      for (auto& t : th) t.join();
    }
    if (!quiet) fprintf(stderr, "[eryth] weights paged in %.2fs\n", now_s() - tw);

    e.dump_layers = !dump_layers.empty();
    if (probe >= 0) {
      e.probe_layer = probe; e.probe_cap = (int)prompt.size();
      e.probebuf = [e.dev newBufferWithLength:(size_t)3 * e.probe_cap * e.S.HCD * 2 options:MTLResourceStorageModeShared];
    }
    // warm-up: one short prefill (touches the weights and buffers from the GPU once, like a running server), then reset
    if (warmup > 0 && !e.dump_layers && probe < 0) {
      std::vector<int> w(prompt.begin(), prompt.begin() + std::min((size_t)warmup, prompt.size()));
      double tw0 = now_s();
      e.prefill(w, 0, false);
      e.reset();
      if (!quiet) fprintf(stderr, "[eryth] warm-up prefill %zu tokens %.2fs\n", w.size(), now_s() - tw0);
    }
    std::string prefill_path = (e.prefill_mode == 2 || (e.prefill_mode == 0 && (int)prompt.size() >= e.PMIN)) &&
                               !e.dump_layers && e.probe_layer < 0 ? "batched" : "chunk8";
    double t0 = now_s();
    if (e.has_df) e.df_k = dfk < 0 ? (fastx ? std::min(3, e.df_B - 1) : 0) : dfk;  // default 3: wider did not pay on M5 Max
    // a DFlash drafter found (not named) for a 4-bit model on a GPU without tensor ops, and no MTP head: plain decoding,
    // which was faster (M4 Max, canon 2K: 165 vs 150 tok/s with DFlash; presets record)
    if (df_found && dfk < 0 && e.bits < 8 && !e.nax && !e.has_mtp) e.df_k = 0;
    if (e.has_df && dfk < 0 && (fast || e.fast_vp)) e.df_k = std::max(0, std::min(getenv("QW_FASTK") ? atoi(getenv("QW_FASTK")) : (e.fast_vp ? 7 : 3), e.df_B - 1));
    if (fl) e.df_k = 0;  // a logit dump decodes plainly (docs/design.md): the drafter rule below does not apply
    if (fastx && !e.has_df && !e.has_mtp && spec == 0 && !diag && !quiet && (!ps.on() || !ps.found)) drafter_hint();
    if (dfauto && (!e.has_df || !e.has_mtp)) die("--draft auto needs --dflash DIR and --mtp-weights FILE");
    e.df_auto = dfauto;
    // The drafter rule (docs/design.md, fast exact decoding), when no width or mode is asked for: with both drafters,
    // DFlash (adaptive) at 8 bits and MTP at 4 bits, a chain of 2 on GPUs with tensor ops and 1 elsewhere; with one
    // drafter, that one (MTP with the same chain lengths). DFlash at 8 bits and MTP at 4 were picked on an M5 Max, where
    // they came within 3% of the better drafter in 14 of 18 cells and beat --draft auto's probe (geomean 137.7 vs
    // 134.5 tok/s at 8 bits, 192.4 vs 188.3 at 4, with 1 MTP draft); the chain of 2 came later (below).
    const char* draft_choice = dfauto ? "auto" : ps.on() && ps.draft != "none" && ps.why_draft != "set on the command line" ? "preset" : "explicit";
    if (fl) {  // a logit dump: plain decoding, whatever drafters are loaded
    } else if (fastx && e.has_df && e.has_mtp && !dfauto && mtpk == 0 && dfk < 0 && !e.fast_vp && spec == 0) {  // fast verify: DFlash
      // --fast / --fast-exact at 4 bits on M5 (tensor ops): a chain of 2 MTP drafts (cheaper verify rows made 2 pay:
      // 228 vs 221 tok/s for 1, 204 for 3, M5 Max canon 2K); on M4 Pro a chain of 2 lost (106 vs 116 tok/s, 2K)
      // (docs/design.md, fast exact mode)
      const bool m2 = (fast || fastx) && e.nax;  // the same rule as preset_resolve's, for raw flags (--preset none)
      if (e.bits < 8) { mtpk = m2 ? 2 : 1; e.df_k = 0; draft_choice = m2 ? "rule-mtp2" : "rule-mtp1"; }
      else draft_choice = "rule-dflash";
    } else if (fastx && e.has_mtp && !e.has_df && mtpk == 0 && spec == 0) {  // MTP head only: the same chain lengths
      mtpk = (e.bits < 8 && e.nax) ? 2 : 1;
      draft_choice = mtpk == 2 ? "rule-mtp2" : "rule-mtp1";
    } else if (fastx && e.has_df && !e.has_mtp && dfk < 0 && !dfauto && spec == 0) {  // DFlash only, width not asked for
      draft_choice = e.df_k > 0 ? "rule-dflash" : "rule-plain";
    }
    // raw flags and diagnostic runs choose their drafter here, not in the preset: report what really drafts
    ps.draft = dfauto ? "auto" : mtpk > 0 ? "mtp" : e.df_k > 0 ? "dflash" : spec > 0 ? "lookup" : "none";
    ps.k = mtpk > 0 ? mtpk : e.df_k > 0 ? e.df_k : spec;
    int first = e.prefill(prompt, 0, fl != nullptr || mtpk > 0 || vbench > 0 || e.df_k > 0 || !tf_path.empty());
    double t1 = now_s();
    e.dump_layers = false;
    if (!dump_layers.empty()) {
      FILE* f = fopen(dump_layers.c_str(), "wb");
      fwrite(e.dumpbuf.contents, 2, (size_t)e.S.NLAYER * e.S.HCD, f);
      fclose(f);
    }
    if (probe >= 0) {
      std::string pp = out_path.empty() ? "probe.bin" : out_path + ".probe";
      FILE* f = fopen(pp.c_str(), "wb");
      fwrite(e.probebuf.contents, 2, (size_t)3 * e.probe_cap * e.S.HCD, f);
      fclose(f);
      e.probe_layer = -1;
    }
    fprintf(stderr, "[eryth] prefill %zu tokens in %.3fs (%.1f tok/s)\n", prompt.size(), t1 - t0, prompt.size() / (t1 - t0));
    log_top(0, e.last_c - 1);
    if (prof) {  // timing only: these passes clobber pending state, so stop afterwards
      e.pending_commit = 0;
      int pn = getenv("QW_PROFN") ? atoi(getenv("QW_PROFN")) : 2;  // nt=1 profile passes (the first is a warm-up)
      for (int k = 0; k < pn; ++k) e.profile_pass(1, (int)prompt.size());
      if (!getenv("QW_PROFN")) for (int k = 2; k <= (getenv("QW_PROFK") ? atoi(getenv("QW_PROFK")) : 4); ++k) e.profile_pass(k, (int)prompt.size());
      if (getenv("QW_PROFVP"))  // fast verify passes of 1, 4 and 8 rows (the first a warm-up)
        for (int k : {1, 1, 4, 8}) {
          e.pending_commit = 0;
          e.profile_run([&](id<MTLCommandBuffer> cb) { e.encode_verify_p(cb, k, (int)prompt.size(), 1); }, "fast verify", k, (int)prompt.size());
        }
      if (e.has_df) {  // drafter: a draft pass of 1, 2, 3, 7 tokens after the prompt (first one a warm-up), entering 3 rows
        ((int*)e.tok_in.contents)[0] = prompt.back();
        for (int nd : {2, 1, 2, 3, 7})
          e.profile_run([&](id<MTLCommandBuffer> cb) { e.pcb = cb; e.encode_df_draft(nd); }, "dflash draft", nd, e.df_n);
        e.profile_run([&](id<MTLCommandBuffer> cb) { e.pcb = cb; e.encode_df_inject(3, e.df_n - 3, e.dfCapP, 0); },
                      "dflash enter", 3, e.df_n - 3);
      }
      return 0;
    }
    if (vbench > 0) {
      // Verify-pass cost by width: GPU time of one smode-0 pass of nt tokens at the end of the prompt (median of
      // vbench reps), and the distinct experts per MoE layer u(nt). The tokens are the engine's own greedy
      // continuation, i.e. the rows a fully accepted draft would carry. 16 = two chained passes of 8.
      e.n_tokens = (int)prompt.size(); e.live_toks = prompt;
      const float* lg0 = (const float*)e.logits.contents + (size_t)(e.last_c - 1) * e.S.VOCAB;
      e.nextlog.assign(lg0, lg0 + e.S.VOCAB);
      if (!e.take_snapshot("vb")) die("verify bench: no room for a state snapshot");
      bool hit = false;
      std::vector<int> cont = e.live_generate(16, Engine::SampleP(), {}, hit, 0, 0, false);
      if ((int)cont.size() < 16 || cont[0] != first) die("verify bench: greedy continuation failed");
      const int pos = (int)prompt.size();
      auto restore = [&] { e.restore_snapshot(*e.find_snap("vb")); };
      restore();
      std::string rows_ms = "{", rows_u = "{", rows_x = "{";
      double ms1 = 0;
      const int widths[] = {1, 2, 3, 4, 5, 6, 7, 8, 16};
      int agree_n = 0, agree_ok = 0;
      for (int w : widths) {
        std::vector<double> t;
        double usum = 0; int un = 0;
        for (int r = 0; r <= vbench; ++r) {  // rep 0 is a warm-up
          double g = 0;
          for (int h = 0; h < (w > 8 ? 2 : 1); ++h) {
            const int c = std::min(w - 8 * h, 8);
            memcpy(e.tok_in.contents, cont.data() + 8 * h, c * 4);
            const int cur0 = e.cur;
            id<MTLCommandBuffer> cb = [e.queue commandBuffer];
            if (e.fast_vp) e.encode_verify_p(cb, c, pos + 8 * h, 1);  // --fast: the batched verify pass
            else e.encode_pass(cb, c, pos + 8 * h, 0, false, 0, 1, true, true);
            [cb commit];
            e.wait_ok(cb, "verify bench");
            g += cb.GPUEndTime - cb.GPUStartTime;
            if (r == vbench)  // rows whose argmax is the greedy continuation's next token (all of them when exact)
              for (int t = 0; t < c && 8 * h + t + 1 < (int)cont.size(); ++t) { agree_n++; agree_ok += ((const int*)e.amax.contents)[8 + t] == cont[8 * h + t + 1]; }
            if (r == vbench && h == 0) {  // u(nt) of the first pass: route records of the 40 MoE layers
              for (int li = 0; li < e.S.NLAYER; ++li) { usum += *(const int*)((const char*)e.route.contents + (size_t)li * ROUTE_STRIDE + 64 * e.S.TOPK + 32); ++un; }
            }
            if (w > 8 && h == 0) { e.pending_commit = c; e.cur = (cur0 + c) % NSLOT; }  // the second half follows the first
            else { e.cur = cur0; e.pending_commit = 0; }
          }
          if (w > 8) restore();
          if (r > 0) t.push_back(g);
        }
        std::sort(t.begin(), t.end());
        double ms = 1e3 * t[t.size() / 2];
        if (w == 1) ms1 = ms;
        char b[128];
        snprintf(b, sizeof(b), "%s\"%d\": %.3f", w == 1 ? "" : ", ", w, ms); rows_ms += b;
        snprintf(b, sizeof(b), "%s\"%d\": %.2f", w == 1 ? "" : ", ", w, un ? usum / un : 0.0); rows_u += b;
        snprintf(b, sizeof(b), "%s\"%d\": %.3f", w == 1 ? "" : ", ", w, ms / ms1); rows_x += b;
        fprintf(stderr, "[verify] nt %2d: %.3f ms (%.2fx nt=1), u %.1f experts/layer, rows = greedy %d/%d\n", w, ms, ms / ms1,
                un ? usum / un : 0.0, agree_ok, agree_n);
      }
      rows_ms += "}"; rows_u += "}"; rows_x += "}";
      char host[256] = {0}; gethostname(host, sizeof(host) - 1);
      char ts[64]; time_t now_t = time(nullptr); strftime(ts, sizeof(ts), "%Y-%m-%dT%H:%M:%S%z", localtime(&now_t));
      std::string ids_base = ids_path.substr(ids_path.find_last_of('/') + 1);
      char row[8192];
      snprintf(row, sizeof(row),
               "{\"run_id\": \"eryth-verify-%ld-%d\", \"ts\": \"%s\", \"kind\": \"eryth-verify\", \"machine\": %s, \"gpu\": %s, "
               "\"bits\": %d, \"nsg\": %d, \"ids\": %s, \"tag\": %s, \"prompt\": %zu, \"ctx\": %d, \"kv_bits\": %d, \"nax\": %s, "
               "\"gpu_arch\": %s, \"reps\": %d, \"prefill_tps\": %.2f, \"gpu_ms_by_nt\": %s, \"x_nt1_by_nt\": %s, "
               "\"experts_per_layer_by_nt\": %s, \"fast_verify\": %d, \"rows_eq_greedy\": [%d, %d], \"note\": \"smode-0 verify pass at the prompt end, median GPU time; "
               "rows = the engine's greedy continuation; 16 = two chained passes of 8; fast_verify: experts_per_layer not "
               "recorded (the batched route records are elsewhere)\"}",
               (long)now_t, (int)getpid(), ts, jstr(host).c_str(), jstr(e.dev.name.UTF8String).c_str(), e.bits, e.nsg,
               jstr(ids_base).c_str(), jstr(tag).c_str(), prompt.size(), e.maxctx, e.kvbits, e.nax ? "true" : "false",
               jstr(e.gpu_arch).c_str(), vbench, prompt.size() / (t1 - t0), rows_ms.c_str(), rows_x.c_str(), rows_u.c_str(),
               e.fast_vp, agree_ok, agree_n);
      printf("%s\n", row);
      if (!results_path.empty() && results_path != "-") {
        FILE* rf = fopen(results_path.c_str(), "a");
        if (rf) { fprintf(rf, "%s\n", row); fclose(rf); }
      }
      return 0;
    }
    if (!tf_path.empty()) {
      // Teacher forcing (quality checks of fast mode): the ids in --tf follow the prompt. Row i of --tf-out holds the
      // logits that predict tf[i]: row 0 from the prefill, the others from passes of --tf-width rows fed tf[0..n-2],
      // every row kept. With fast verify (--fast / --fast-verify 1) the passes are fast verify passes, else decode
      // verify passes (equal to sequential decode). Format as tools race_quality.py ref.fvk: uint32 0x314B5646,
      // uint32 vocab, then float32 rows.
      std::vector<int> tf = read_ids(tf_path, e.S.VOCAB);
      if (tf.empty() || tf_out.empty()) die("--tf needs ids and --tf-out FILE");
      if (tfw < 1 || tfw > NTMAX) die("--tf-width must be 1..%d", NTMAX);
      if ((long)prompt.size() + (long)tf.size() + 8 > e.maxctx) die("--tf: prompt + %zu ids exceed the context", tf.size());
      FILE* f = fopen(tf_out.c_str(), "wb");
      if (!f) die("--tf-out %s: %s", tf_out.c_str(), strerror(errno));
      const uint32_t hdr[2] = {0x314B5646u, (uint32_t)e.S.VOCAB};
      fwrite(hdr, 4, 2, f);
      fwrite((const float*)e.logits.contents + (size_t)(e.last_c - 1) * e.S.VOCAB, 4, e.S.VOCAB, f);
      int tpos = (int)prompt.size(), rows = 1, passes = 0, top1 = (int)(Engine::argmax_first((const float*)e.logits.contents + (size_t)(e.last_c - 1) * e.S.VOCAB, e.S.VOCAB) == tf[0]);
      e.pending_commit = 0;
      double g = 0, tt0 = now_s();
      for (size_t i = 0; i + 1 < tf.size();) {
        const int c = (int)std::min((size_t)tfw, tf.size() - 1 - i);
        memcpy(e.tok_in.contents, tf.data() + i, c * 4);
        const int cur0 = e.cur;
        id<MTLCommandBuffer> cb = [e.queue commandBuffer];
        if (e.fast_vp) e.encode_verify_p(cb, c, tpos, 1);
        else e.encode_pass(cb, c, tpos, 0, false, 0, 1, true, true);
        [cb commit];
        Engine::wait_ok(cb, "teacher forcing");
        g += cb.GPUEndTime - cb.GPUStartTime;
        const float* lg = (const float*)e.logits.contents;
        fwrite(lg, 4, (size_t)c * e.S.VOCAB, f);
        for (int r = 0; r < c; ++r) top1 += ((const int*)e.amax.contents)[8 + r] == tf[i + 1 + r];
        e.pending_commit = c; e.cur = (cur0 + c) % NSLOT;
        tpos += c; rows += c; i += c; ++passes;
      }
      fclose(f);
      printf("{\"kind\": \"eryth-tf\", \"ids\": %s, \"tf\": %s, \"prompt\": %zu, \"rows\": %d, \"width\": %d, "
             "\"fast_verify\": %d, \"kv_bits\": %d, \"bits\": %d, \"top1_eq_tf\": %d, \"passes\": %d, \"gpu_ms_per_pass\": %.3f, "
             "\"s\": %.2f, \"gpu\": %s}\n",
             jstr(ids_path.substr(ids_path.find_last_of('/') + 1)).c_str(), jstr(tf_path.substr(tf_path.find_last_of('/') + 1)).c_str(),
             prompt.size(), rows, tfw, e.fast_vp, e.kvbits, e.bits, top1, passes, passes ? 1e3 * g / passes : 0.0,
             now_s() - tt0, jstr(e.dev.name.UTF8String).c_str());
      return 0;
    }
    std::vector<int> out = {first};
    std::vector<int> hist = prompt;
    hist.push_back(first);
    int pos = (int)prompt.size();
    double td0 = now_s();
    int steps = 0, accepted_total = 0, drafted_total = 0;
    double gpu_s = 0;                  // summed GPU time of decode command buffers
    std::vector<double> tok_t;         // wall time at which each decoded token became available
    long disp0 = e.ndisp; double enc0 = e.enc_s;
    if (mtpk > 0 || e.df_k > 0) {
      // MTP / DFlash drafts on the live-state path (the serve-mode loop), without feeding the final token
      e.n_tokens = (int)prompt.size(); e.live_toks = prompt;
      const float* lg = (const float*)e.logits.contents + (size_t)(e.last_c - 1) * e.S.VOCAB;
      e.nextlog.assign(lg, lg + e.S.VOCAB);
      bool hit = false;
      out = e.live_generate(gen, Engine::SampleP(), eos, hit, 0, mtpk, false);
      if (out.empty() || out[0] != first) die("draft path: first token %d != %d", out.empty() ? -1 : out[0], first);
      steps = e.gs.passes; drafted_total = e.gs.drafted; accepted_total = e.gs.accepted;
      gpu_s = e.gs.gpu_draft_s + e.gs.gpu_verify_s; tok_t = e.gs.tok_t;
    } else if (spec == 0) {
      // pipelined greedy decode: each pass takes its input token from the previous pass's argmax on the GPU
      const int RING = 500;
      std::vector<id<MTLCommandBuffer>> inflight;
      int issued = 0, done = 0;
      bool stop = is_eos(first);
      while (!stop && (int)out.size() < gen) {
        while (issued < gen - 1 && issued - done < (fl ? 1 : 2)) {  // logits dumps need the buffer intact
          @autoreleasepool {
            id<MTLCommandBuffer> cb = [e.queue commandBufferWithUnretainedReferences];
            e.encode_pass(cb, 1, pos + issued, 1, true, issued % RING, (issued + 1) % RING, true, fl != nullptr);
            [cb commit];
            inflight.push_back(cb);
          }
          ++issued;
        }
        if (done >= issued) break;
        id<MTLCommandBuffer> cb = inflight[done];
        inflight[done] = nil;  // only the (at most two) passes in flight stay referenced
        gpu_wait(cb);
        gpu_s += cb.GPUEndTime - cb.GPUStartTime;
        tok_t.push_back(now_s());
        if (cb.error) die("decode failed: %s", cb.error.localizedDescription.UTF8String);
        cb = nil;
        int tok = ((int*)e.amax.contents)[((done + 1) % RING) * 8];
        if (fl) log_top(done + 1, 0);
        ++done; ++steps;
        out.push_back(tok);
        if (is_eos(tok)) stop = true;
      }
      for (int i = done; i < issued; ++i) Engine::wait_ok(inflight[i], "decode");
    } else {
      int dr[8];
      while ((int)out.size() < gen && !is_eos(out.back())) {
        // a round emits the accepted drafts plus the verify pass's own token: at most room tokens in all
        const int room = gen - (int)out.size(), kmax = std::min(spec, room - 1);
        int nd;
        if (!draft_test.empty()) {
          static std::vector<int> truth;
          static bool wrong = false;
          if (truth.empty()) {
            std::string f = draft_test;
            if (f.size() > 6 && f.substr(f.size() - 6) == ":wrong") { wrong = true; f.resize(f.size() - 6); }
            truth = read_ids(f, e.S.VOCAB);
          }
          nd = 0;
          for (int i = 0; i < kmax && out.size() + i < truth.size(); ++i) dr[nd++] = (truth[out.size() + i] + (wrong ? 1 : 0)) % e.S.VOCAB;
        } else {
          nd = draft_lookup(hist, kmax, dr);
        }
        int T = 1 + nd;
        int* ti = (int*)e.tok_in.contents;
        ti[0] = out.back();
        for (int i = 0; i < nd; ++i) ti[1 + i] = dr[i];
        int cur0 = e.cur;
        id<MTLCommandBuffer> cb = [e.queue commandBufferWithUnretainedReferences];
        e.encode_pass(cb, T, pos, 0, false, 0, 1, true, fl != nullptr);
        [cb commit]; gpu_wait(cb);
        gpu_s += cb.GPUEndTime - cb.GPUStartTime;
        if (cb.error) die("verify failed: %s", cb.error.localizedDescription.UTF8String);
        const int* am = (const int*)e.amax.contents + 8;
        int n = 0;
        while (n < nd && am[n] == dr[n]) ++n;
        // emitted: the accepted drafts, then the model's token after them; nothing after an EOS. Logits row i of the
        // pass produced emit[i]; dumps are indexed by the token's position in out (0 = the prefill's token)
        int emit[NTMAX + 1], ne = 0;
        for (int i = 0; i < n; ++i) emit[ne++] = dr[i];
        emit[ne++] = am[n];
        for (int i = 0; i < ne; ++i) if (is_eos(emit[i])) { ne = i + 1; break; }
        const double tnow = now_s();
        for (int i = 0; i < ne; ++i) {
          if (fl) log_top((int)out.size(), i);
          out.push_back(emit[i]); hist.push_back(emit[i]); tok_t.push_back(tnow);
        }
        const int m = n + 1;  // fed in this pass and kept: the state advances by these rows
        e.pending_commit = m;
        e.cur = (cur0 + m) % NSLOT;
        pos += m; ++steps; accepted_total += std::min(n, ne); drafted_total += nd;
      }
    }
    double td1 = now_s();
    int ndec = (int)out.size() - 1;
    fprintf(stderr, "[eryth] decode %d tokens in %.3fs: %.2f tok/s (%d passes", ndec, td1 - td0, ndec / (td1 - td0), steps);
    if (spec || mtpk) fprintf(stderr, ", drafted %d accepted %d", drafted_total, accepted_total);
    fprintf(stderr, ")\n");
    if (fl) fclose(fl);
    if (!out_path.empty()) {
      FILE* f = fopen(out_path.c_str(), "w");
      if (!f) die("--out %s: %s", out_path.c_str(), strerror(errno));
      for (size_t i = 0; i < out.size(); ++i) fprintf(f, "%d\n", out[i]);
      fclose(f);
    }
    // ---- result row (stdout and --results jsonl): speed, memory and, with --ref-tokens, the match vs mlx-vlm
    const int WARM = 8;  // tok_t[i] is when token i+1 was known: the warm rate leaves out intervals 0->1 .. WARM->WARM+1
    double warm_tps = 0;
    if ((int)tok_t.size() > WARM + 1) warm_tps = (tok_t.size() - 1 - WARM) / (tok_t.back() - tok_t[WARM]);
    struct rusage ru; getrusage(RUSAGE_SELF, &ru);
    char host[256] = {0}; gethostname(host, sizeof(host) - 1);
    char ts[64]; time_t now_t = time(nullptr); strftime(ts, sizeof(ts), "%Y-%m-%dT%H:%M:%S%z", localtime(&now_t));
    char run_id[96]; snprintf(run_id, sizeof(run_id), "eryth-%ld-%d", (long)now_t, (int)getpid());
    int matched = -1;
    if (!ref_tokens.empty()) {
      std::vector<int> r = read_ids(ref_tokens, e.S.VOCAB);
      matched = 0;
      while (matched < (int)std::min(r.size(), out.size()) && r[matched] == out[matched]) ++matched;
    }
    std::string ids_base = ids_path.substr(ids_path.find_last_of('/') + 1);
    char row[16384];  // strings below are JSON-escaped (jstr); the row must fit
    int rn = snprintf(row, sizeof(row),
             "{\"run_id\": \"%s\", \"ts\": \"%s\", \"kind\": \"eryth\", \"machine\": %s, \"gpu\": %s, "
             "\"bits\": %d, \"nsg\": %d, \"ids\": %s, \"tag\": %s, \"spec\": %d, \"prompt\": %zu, \"gen\": %d, "
             "\"prefill_s\": %.4f, \"prefill_tps\": %.2f, \"decode_s\": %.4f, \"decode_tps\": %.3f, "
             "\"decode_tps_after_warmup\": %.3f, \"warm_skip_intervals\": %d, \"ms_per_token\": %.3f, \"gpu_ms_per_token\": %.3f, "
             "\"encode_ms_per_token\": %.3f, \"passes\": %d, \"dispatches_per_pass\": %.1f, \"drafted\": %d, "
             "\"accepted\": %d, \"peak_rss_gb\": %.2f, \"gpu_alloc_gb\": %.2f, \"tokens_matched_vs_ref\": %d, "
             "\"ref_tokens\": %s, \"prefill_path\": \"%s\", \"cmax\": %d, \"ctx\": %d, \"warmup\": %d, \"kv_bits\": %d, \"bk_bits\": %d, \"nax\": %s, \"gpu_arch\": %s}",
             run_id, ts, jstr(host).c_str(), jstr(e.dev.name.UTF8String).c_str(), e.bits, e.nsg, jstr(ids_base).c_str(), jstr(tag).c_str(), spec, prompt.size(), ndec,
             t1 - t0, prompt.size() / (t1 - t0), td1 - td0, ndec / (td1 - td0), warm_tps, WARM + 1,
             ndec ? 1e3 * (td1 - td0) / ndec : 0.0, ndec ? 1e3 * gpu_s / ndec : 0.0,
             ndec ? 1e3 * (e.enc_s - enc0) / ndec : 0.0, steps, steps ? double(e.ndisp - disp0) / steps : 0.0,
             drafted_total, accepted_total, ru.ru_maxrss / 1e9, e.dev.currentAllocatedSize / 1e9, matched,
             jstr(ref_tokens).c_str(), prefill_path.c_str(), e.CMAX, e.maxctx, warmup, e.kvbits, e.bk8 ? 8 : 16,
             e.nax ? "true" : "false", jstr(e.gpu_arch).c_str());
    if (rn < 0 || rn >= (int)sizeof(row)) die("result row too long (%d bytes)", rn);
    std::string srow = row;
    {  // the launch geometry this run used and the tune profile it came from (tools/autotune.py)
      auto ev = [](const char* k) { const char* v = getenv(k); return std::string(v ? v : ""); };
      char kb[512];
      snprintf(kb, sizeof(kb), ", \"tune\": %s, \"knobs\": {\"nsg\": %d, \"gusg\": %d, \"gur\": %d, \"mdsg\": %d, \"hsplit\": %d, \"dx\": %d, "
               "\"ks\": %d, \"cmax\": %d, \"pmin\": %d, \"qbk\": %d, \"nbk\": %d, \"bm32\": %s, \"nosplitk\": %s, \"bmg64\": %s, "
               "\"spin\": %s, \"maxtg\": %s}}",
               jstr(g_tune).c_str(), e.nsg, e.gusg, e.gur, e.mdsg, e.hsplit, e.dx, e.kspl, e.CMAX, e.PMIN, e.qbk, e.nbk,
               jstr(ev("QW_BM32")).c_str(), jstr(ev("QW_NOSPLITK")).c_str(), jstr(ev("QW_BMG64")).c_str(),
               jstr(ev("QW_SPIN")).c_str(), jstr(ev("QW_MAXTG")).c_str());
      srow = srow.substr(0, srow.size() - 1) + kb;
    }
    if (mtpk > 0 || e.df_k > 0) {  // MTP / DFlash: acceptance by draft position, GPU time per round (draft, verify by size)
      const Engine::GenStats& g = e.gs;
      const int kk = std::min(mtpk > 0 ? mtpk : e.df_k, NTMAX - 1);
      int rounds = 0;
      for (int k = 1; k <= NTMAX; ++k) rounds += g.verify_n[k];
      std::string da = "[", aa = "[", vn = "[", vm = "[";
      for (int k = 0; k < kk; ++k) {
        if (k) { da += ", "; aa += ", "; }
        da += std::to_string(g.drafted_at[k]); aa += std::to_string(g.accepted_at[k]);
      }
      for (int k = 1; k <= kk + 1; ++k) {
        if (k > 1) { vn += ", "; vm += ", "; }
        char b[32]; snprintf(b, sizeof(b), "%.3f", g.verify_n[k] ? 1e3 * g.gpu_verify_at[k] / g.verify_n[k] : 0.0);
        vn += std::to_string(g.verify_n[k]); vm += b;
      }
      char b2[4096];
      snprintf(b2, sizeof(b2), ", \"mtp\": %d, \"mtp_weights\": %s, \"rounds\": %d, \"tokens_per_round\": %.3f, "
               "\"drafted_at\": %s], \"accepted_at\": %s], \"verify_passes_by_nt\": %s], \"gpu_ms_verify_by_nt\": %s], "
               "\"gpu_ms_draft_per_round\": %.3f, \"gpu_ms_verify_per_round\": %.3f, \"mtp_wrong\": %d}",
               mtpk, jstr(mtpw.substr(mtpw.find_last_of('/') + 1)).c_str(), rounds, rounds ? (double)ndec / rounds : 0.0,
               da.c_str(), aa.c_str(), vn.c_str(), vm.c_str(), rounds ? 1e3 * g.gpu_draft_s / rounds : 0.0,
               rounds ? 1e3 * g.gpu_verify_s / rounds : 0.0, e.mtp_wrong);
      srow = srow.substr(0, srow.size() - 1) + b2;
      if (e.df_k == 0) {  // MTP drafts: given (explicit) or chosen by the draft rule
        srow = srow.substr(0, srow.size() - 1) + ", \"draft_choice\": \"" + draft_choice + "\"}";
      }
      if (e.df_k > 0) {
        char b3[1024];
        snprintf(b3, sizeof(b3), ", \"dflash\": %d, \"dflash_drafter\": %s, \"dflash_tapmode\": %d, \"dflash_wrong\": %d, "
                 "\"dflash_adaptive\": %d, \"dflash_split\": %d, \"dflash_vocab\": %d, \"dflash_selector\": %d, \"dflash_bits\": %d, "
                 "\"dflash_auto\": %d, \"dflash_mtp_rounds\": %d, \"dflash_auto_pick\": \"%s\", "
                 "\"dflash_auto_rate\": [%.4f, %.4f], \"dflash_auto_probe\": %d, \"draft_choice\": \"%s\"}",
                 e.df_k, jstr(dfdir.substr(dfdir.find_last_of('/') + 1)).c_str(), e.df_tapmode, e.df_wrong, e.df_adapt,
                 e.df_wrong || e.df_split, std::min(e.df_vocab, e.S.VOCAB), (int)(e.df_has_sel && e.df_sel), e.df_bits,
                 e.df_auto, e.df_mtp_rounds, e.df_auto_pick == 2 ? "mtp" : e.df_auto_pick == 1 ? "dflash" : "none",
                 e.df_auto_rate[0], e.df_auto_rate[1], e.df_autop, draft_choice);
        srow = srow.substr(0, srow.size() - 1) + b3;
      }
    } else if (!strcmp(draft_choice, "rule-plain")) {  // a drafter was found but the rule decodes plainly
      srow = srow.substr(0, srow.size() - 1) + ", \"draft_choice\": \"rule-plain\"}";
    }
    {  // fast mode knobs (docs/design.md, fast exact mode); all off/zero on the exact path
      char bf[768];
      snprintf(bf, sizeof(bf), ", \"fast\": %d, \"fast_verify\": %d, \"fast_accept\": %.4f, \"fast_relaxed\": %d, \"fast_slope\": %.3f, "
               "\"fast_guard\": %.4f, \"fast_guarded\": %d, \"rsplit\": %d, \"puniq\": %d, \"ecap\": %d, \"fast_head\": %d, "
               "\"fast_exact\": %d, \"fh_delta\": %.3f, \"fh_rows\": %u, \"fh_cand_mean\": %.2f, \"fh_cand_max\": %u, \"fh_overflow\": %u, \"fh_build_s\": %.2f, \"mvh\": %d, "
               "\"pld\": %d, \"pld_k\": %d, \"pld_rounds\": %d, \"pld_drafted\": %d, \"pld_accepted\": %d}",
               fast, e.fast_vp, e.fast_margin, e.fast_relaxed, e.fast_slope, e.fast_guard, e.fast_guarded, e.rsplit, e.puniq, e.ecap,
               e.fhead, fastx, e.fhead == 1 ? e.fh_delta : 0.0, e.fhStats ? ((uint32_t*)e.fhStats.contents)[0] : 0u,
               e.fhStats && ((uint32_t*)e.fhStats.contents)[0] ? (double)((uint32_t*)e.fhStats.contents)[1] / ((uint32_t*)e.fhStats.contents)[0] : 0.0,
               e.fhStats ? ((uint32_t*)e.fhStats.contents)[3] : 0u,
               e.fhStats ? ((uint32_t*)e.fhStats.contents)[2] : 0u, e.fh_build_s, e.mvh,
               e.pld_n, e.pld_n ? e.pld_k : 0, e.pld_rounds, e.pld_drafted, e.pld_accepted);
      srow = srow.substr(0, srow.size() - 1) + bf;
      srow = srow.substr(0, srow.size() - 1) + ", \"preset\": " + jstr(ps.name) + ", \"settings\": " + preset_json(ps, e.maxctx) + "}";
    }
    printf("%s\n", srow.c_str());
    if (!results_path.empty() && results_path != "-") {  // the row goes to a file only when one is named
      FILE* rf = fopen(results_path.c_str(), "a");
      if (rf) { fprintf(rf, "%s\n", srow.c_str()); fclose(rf); }
      else fprintf(stderr, "[eryth] cannot append to %s\n", results_path.c_str());
    }
    return 0;
  }
}
