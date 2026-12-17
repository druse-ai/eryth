// eryth: standalone Metal inference engine for Qwen4-35B-A3B (MLX affine 4/8-bit safetensors).
// Loads the mlx-community snapshot directly (mlx-lm or mlx-vlm key layout), runs the full forward
// (hyper-connections, gated delta net, QSA sparse attention, PLE n-gram embedding, MoE) with own
// command-buffer encoding: one compute encoder per pass, no CPU sync inside a pass.
#import <Foundation/Foundation.h>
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

#include "kernels_src.h"  // generated: kernels_metal[] / kernels_metal_len

// ------------------------------------------------------------------ model constants
static const int HID = 2048, NHC = 4, HCD = 8192, LR = 256, PROJW = 260, NE = 256, TOPK = 8, FFN = 512;
static const int NVH = 32, VALD = 4096, CONVD = 8192;
static const int IH_ = 4;
static const int NQH = 16, HD = 256, QPD = 8192, IHD = 128, CR = 4, BTOPK = 512;
static const int NLAYER = 40, VOCAB = 248320, PLE_LAYER = 1;
static const int NTMAX = 8, NSLOT = 5;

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
  mutable int underaligned = 0;  // quantized views whose weight offset is below the vector-load alignment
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
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) die("cannot open %s", path.c_str());
    struct stat st; fstat(fd, &st);
    uint64_t hl0 = 0;
    if (pread(fd, &hl0, 8, 0) != 8) die("short read %s", path.c_str());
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
      b = [dev newBufferWithBytesNoCopy:m length:len options:MTLResourceStorageModeShared deallocator:nil];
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
    uint64_t hl; memcpy(&hl, m, 8);
    if (hl > (uint64_t)st.st_size - 8 || (uint64_t)st.st_size < 8) die("%s: header length %llu beyond the file", path.c_str(), (unsigned long long)hl);
    JP jp{(const char*)m + 8, (const char*)m + 8 + hl};
    JV h = jp.doc();
    if (jp.bad || h.t != JV::OBJ) die("%s: malformed safetensors header", path.c_str());
    const uint64_t data = (uint64_t)st.st_size - 8 - hl;  // bytes after the header
    for (auto& kv : h.o) {
      if (kv.first == "__metadata__") continue;
      const JV* dt = kv.second.get("dtype"); const JV* sh = kv.second.get("shape"); const JV* of = kv.second.get("data_offsets");
      if (!dt || dt->t != JV::STR || !sh || sh->t != JV::ARR || !of || of->t != JV::ARR || of->a.size() != 2)
        die("%s: tensor %s: bad header entry", path.c_str(), kv.first.c_str());
      Tensor x; x.file = fi; x.dtype = dt->s;
      uint64_t elems = 1;
      for (auto& s : sh->a) {
        long long d;
        if (!s.is_int(0, 1LL << 40, &d)) die("%s: tensor %s: bad shape", path.c_str(), kv.first.c_str());
        x.shape.push_back(d); elems *= (uint64_t)d;
      }
      long long o0 = 0, o1 = 0;
      if (!of->a[0].is_int(0, (long long)data, &o0) || !of->a[1].is_int(o0, (long long)data, &o1))
        die("%s: tensor %s: data offsets outside the file", path.c_str(), kv.first.c_str());
      x.off = 8 + hl + (size_t)o0; x.nbytes = (size_t)(o1 - o0);
      int esz = x.dtype == "U32" || x.dtype == "F32" || x.dtype == "I32" ? 4 : x.dtype == "BF16" || x.dtype == "F16" ? 2
              : x.dtype == "I64" || x.dtype == "U64" || x.dtype == "F64" ? 8 : x.dtype == "U8" || x.dtype == "I8" || x.dtype == "BOOL" ? 1 : 0;
      if (esz && elems * esz != x.nbytes) die("%s: tensor %s: %llu bytes for its shape, header says %zu", path.c_str(), kv.first.c_str(),
                                                 (unsigned long long)(elems * esz), x.nbytes);
      if (t.count(kv.first)) die("tensor %s appears twice (%s)", kv.first.c_str(), path.c_str());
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
    int64_t rows = 1;
    for (size_t i = 0; i + 1 < w.shape.size(); ++i) rows *= w.shape[i];
    if (rows <= 0 || rows > INT32_MAX) die("%s: bad row count", base.c_str());
    m.rows = (int)rows;
    m.K = (int)(s.shape.back() * 64);
    if ((w.shape.back() * 32) % m.K) die("%s: weight width %lld is not a whole bit width of K %d", base.c_str(), (long long)w.shape.back(), m.K);
    m.bits = (int)(w.shape.back() * 32 / m.K);
    if (m.bits != 4 && m.bits != 8) die("%s: %d-bit weights (4 or 8 supported)", base.c_str(), m.bits);
    if (m.w % 4 || m.s % 2 || m.b % 2) die("misaligned tensor %s", base.c_str());
    // the kernels load 16 4-bit values as uint2 and 16 8-bit values as uint4, which Metal specifies for 8/16-byte
    // aligned addresses; mlx-community files place many tensors at 4 mod 8/16 (counted, reported at init)
    if (m.w % (m.bits == 8 ? 16 : 8)) ++underaligned;
    return m;
  }
  std::vector<float> f32(const std::string& n) const {
    const Tensor& x = get(n);
    std::vector<float> r;
    const uint8_t* p = ptr(x);
    if (x.dtype == "BF16") {
      size_t cnt = x.nbytes / 2; r.resize(cnt);
      for (size_t i = 0; i < cnt; ++i) { uint32_t u = (uint32_t)((const uint16_t*)p)[i] << 16; memcpy(&r[i], &u, 4); }
    } else if (x.dtype == "F32") {
      r.resize(x.nbytes / 4); memcpy(r.data(), p, x.nbytes);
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
  int dx = getenv("QW_DX") ? (int)strtol(getenv("QW_DX"), nullptr, 0) : 0x1301;  // decode kernel variants (DX in kernels.metal)
  // prefill matmuls on the GPU's neural accelerators (Metal 4 tensor ops): -1 auto (M5 and later, macOS 26.2+),
  // 0 off (--no-nax or QW_NAX=0: the simdgroup-matrix kernels), 1 forced (QW_NAX=1, for testing other GPUs)
  int nax_req = -1; bool nax = false; std::string gpu_arch;
  int nbk = getenv("QW_NBK") ? atoi(getenv("QW_NBK")) : 32;  // K step of the tensor-op tiles
  int qbk = getenv("QW_QBK") ? atoi(getenv("QW_QBK")) : 32;  // K step of the simdgroup-matrix prefill tiles
  id<MTLBuffer> small, H, proj, rinv, mixed, conv_out, zb, ba, yb, gx, dconv, dpend, dstate, logits_r, hout, route;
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
    [bl copyFromBuffer:src sourceOffset:off toBuffer:dump2 destinationOffset:(size_t)idx * HCD * 2 size:HCD * 2];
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
          destinationOffset:((size_t)which * probe_cap + sp.pos0) * HCD * 2 size:(size_t)nt * HCD * 2];
    [bl endEncoding];
    enc = [pcb computeCommandEncoder];
    [enc useResources:st.bufs.data() count:st.bufs.size() usage:MTLResourceUsageRead];
  }
  std::vector<float> smallv;

  size_t put(const std::vector<float>& v) { size_t o = smallv.size(); smallv.insert(smallv.end(), v.begin(), v.end()); while (smallv.size() % 4) smallv.push_back(0); return o; }
  // Qwen4ExpRMSNorm weights: mlx-lm layout stores the multiplier (1 + w); mlx-vlm layout and the MTP file store w.
  std::vector<float> norm_mult(const std::string& n, bool zero_centered) {
    std::vector<float> w = st.f32(n);
    if (zero_centered && (vlm || n.compare(0, 4, "mtp.") == 0)) for (auto& x : w) x = 1.f + x;
    return w;
  }
  id<MTLComputePipelineState> pso(const std::string& name) {
    auto it = P.find(name);
    if (it != P.end()) return it->second;
    NSError* err = nil;
    id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithUTF8String:name.c_str()]];
    if (!f) die("no kernel %s", name.c_str());
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:f error:&err];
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
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted || cb.error)
      die("%s: GPU command buffer failed (status %d): %s", what, (int)cb.status,
          cb.error ? cb.error.localizedDescription.UTF8String : "no error object");
  }

  // KV cache: 16 = bf16 (default, the reference numerics); 8 = q8_0 rows (HD int8 + HD/32 fp16 scales per position
  // and KV head). With kv 8 the indexer block keys are q8_0 too unless QW_BK8=0.
  int kvbits = 16;
  bool bk8 = false;
  int kspl = 64, NSPLIT = (2048 + 4 + 63) / 64;  // attention keys per split (QW_KS) and splits per head
  size_t krow = (size_t)HD * 2, bkrow = (size_t)IHD * 2;  // bytes per K/V row (one position, one KV head) and per BK block
  size_t kv_bytes_per_token() const { return (size_t)natt * (4 * krow + IHD * 2 + bkrow / CR); }
  void init(const std::string& dir, int nsg_override, int ctx) {
    if (kvbits != 8 && kvbits != 16) die("--kv must be 8 or 16");
    bk8 = kvbits == 8 && !(getenv("QW_BK8") && atoi(getenv("QW_BK8")) == 0);
    krow = kvbits == 8 ? HD + HD / 16 : HD * 2;
    if (getenv("QW_KS")) kspl = atoi(getenv("QW_KS"));
    // tuning overrides: only geometries the kernels support (others divide by zero, skip work or overflow arrays)
    auto pow2 = [](int v, int lo, int hi) { return v >= lo && v <= hi && (v & (v - 1)) == 0; };
    if (!pow2(kspl, 16, 1024)) die("QW_KS must be a power of two in [16, 1024]");
    if (hsplit != 1 && hsplit != 2 && hsplit != 4) die("QW_HSPLIT must be 1, 2 or 4");
    if (!pow2(gusg, 1, 8)) die("QW_GUSG must be 1, 2, 4 or 8");
    if (mdsg < 1 || mdsg > 32) die("QW_MDSG must be in [1, 32]");
    if (CMAX < 1 || CMAX > 4096) die("QW_CMAX must be in [1, 4096] (the batched kernels are compiled for 4096 tokens)");
    if (PMIN < 1) die("QW_PMIN must be >= 1");
    if (qbk != 32 && qbk != 64) die("QW_QBK must be 32 or 64");
    if (nsg_override < 0 || nsg_override > 8 || (nsg_override & (nsg_override - 1))) die("--nsg must be 1, 2, 4 or 8");
    NSPLIT = (2048 + CR + kspl - 1) / kspl;
    bkrow = bk8 ? IHD + IHD / 16 : IHD * 2;
    dev = MTLCreateSystemDefaultDevice();
    queue = [dev newCommandQueue];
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
    if (!mtp_path.empty()) st.add_file(mtp_path, dev);
    vlm = st.has("language_model.model.embed_tokens.weight");
    pre = vlm ? "language_model.model." : "model.";
    embed = st.q(pre + "embed_tokens");
    bits = embed.bits;
    fprintf(stderr, "[eryth] device %s, %s layout, %d-bit, nsg %d, %zu files\n", name.c_str(), vlm ? "mlx-vlm" : "mlx-lm",
            bits, nsg, st.maps.size());
    build_model();
    if (st.underaligned)
      fprintf(stderr, "[eryth] note: %d quantized weight views are 4-byte aligned only (vector loads want %d)\n", st.underaligned,
              bits == 8 ? 16 : 8);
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

  void hc_mats(const std::string& p, QMat& down, QMat& inj, QMat& up, size_t& norm) {
    QMat d = st.q(p + ".input_mix_weight_down");
    if (st.has(p + ".block_inject_weight.weight")) { down = d; inj = st.q(p + ".block_inject_weight"); }
    else if (d.rows == LR + NHC) { down = rows_view(d, 0, LR); inj = rows_view(d, LR, NHC); }
    else { down = d; inj = d; inj.rows = 0; }
    up = st.q(p + ".input_mix_weight_up");
    norm = put(norm_mult(p + ".hc_norm.weight", true));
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
    load_block(mtpL, "mtp.layers.0.");
    if (mtpL.linear) die("MTP block is not an attention block");
    mtp_fce = st.q("mtp.fc_embedding"); mtp_fch = st.q("mtp.fc_hidden");
    if (mtp_fce.bits != bits || mtp_fch.bits != bits || mtpL.q.bits != bits)
      die("MTP weights are %d-bit, the model %d-bit: extract them with --bits %d", mtp_fce.bits, bits, bits);
    mtp_me = put(norm_mult("mtp.pre_fc_norm_embedding.weight", true));
    mtp_mh = put(norm_mult("mtp.pre_fc_norm_hidden.weight", true));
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
    if (l.hcA_inj.rows != NHC || l.hcM_inj.rows != NHC) die("%s: hyper-connection injection rows missing (%d/%d, need %d)",
                                                             p.c_str(), l.hcA_inj.rows, l.hcM_inj.rows, NHC);
    for (const QMat* x : {&l.hcA_down, &l.hcA_up, &l.hcM_down, &l.hcM_up, &l.hcA_inj, &l.hcM_inj})
      if (x->bits != bits) die("%s: mixed bit widths in the hyper-connections (%d vs %d) not supported", p.c_str(), x->bits, bits);
    if (l.linear) {
      std::string a = p + "linear_attn.";
      l.qkv = st.q(a + "in_proj_qkv"); l.z = st.q(a + "in_proj_z"); l.b = st.q(a + "in_proj_b"); l.a = st.q(a + "in_proj_a");
      l.out = st.q(a + "out_proj");
      l.d_normw = put(st.f32(a + "norm.weight"));
      std::vector<float> cw = st.f32(a + "conv1d.weight");  // [8192,4,1]
      if (cw.size() != (size_t)CONVD * 4) die("conv1d shape");
      l.d_convw = put(cw);
      std::vector<float> A = st.f32(a + "A_log");
      for (auto& x : A) x = expf(x);
      l.d_A = put(A);
      l.d_dt = put(st.f32(a + "dt_bias"));
      l.lin_idx = nlin++;
    } else {
      std::string a = p + "self_attn.";
      l.q = st.q(a + "q_proj"); l.k = st.q(a + "k_proj"); l.v = st.q(a + "v_proj"); l.o = st.q(a + "o_proj");
      l.idx = st.q(a + "indexer.index_qk_proj");
      l.qn = put(norm_mult(a + "q_norm.weight", true));
      l.kn = put(norm_mult(a + "k_norm.weight", true));
      l.iqn = put(norm_mult(a + "indexer.q_layernorm.weight", true));
      l.ikn = put(norm_mult(a + "indexer.k_layernorm.weight", true));
      l.att_idx = natt++;
    }
    std::string m = p + "mlp.";
    const Tensor& gw = st.get(m + "gate.weight");
    l.router_dense = gw.dtype == "BF16";
    if (l.router_dense) { l.rd_buf = st.bufs[gw.file]; l.rd_off = gw.off + st.bdelta[gw.file]; }
    else l.router_q = st.q(m + "gate");
    l.sgate = st.q(m + "shared_expert_gate");
    l.eg = st.q(m + "switch_mlp.gate_proj"); l.eu = st.q(m + "switch_mlp.up_proj"); l.ed = st.q(m + "switch_mlp.down_proj");
    l.sg_ = st.q(m + "shared_expert.gate_proj"); l.su = st.q(m + "shared_expert.up_proj"); l.sd = st.q(m + "shared_expert.down_proj");
    for (QMat* x : {&l.sgate, &l.eg, &l.eu, &l.ed, &l.sg_, &l.su, &l.sd})
      if (x->bits != bits) die("%s: mixed bit widths (%d vs %d) not supported", p.c_str(), x->bits, bits);
  }
  void build_model() {
    L.resize(NLAYER);
    for (int i = 0; i < NLAYER; ++i) load_block(L[i], pre + "layers." + std::to_string(i) + ".");
    if (st.has("mtp.fc_embedding.weight")) build_mtp();
    else if (!mtp_path.empty()) die("%s has no mtp.* tensors", mtp_path.c_str());
    QMat jd;
    hc_mats(pre + "hyper_connection_mixer", mix_down, jd, mix_up, mix_norm);
    lmhead = st.q(vlm ? "language_model.lm_head" : "lm_head");
    // PLE
    std::string pp = pre + "layers." + std::to_string(PLE_LAYER) + ".ple.";
    ple_key = st.q(pp + "key_proj"); ple_val = st.q(pp + "value_proj");
    ple_mk = put(norm_mult(pp + "norm_key.weight", true));
    ple_mq = put(norm_mult(pp + "norm_query.weight", true));
    ple_mc = put(norm_mult(pp + "norm_conv.weight", true));
    ple_cw = put(st.f32(pp + "conv1d.weight"));
    setup_ple(pp);
    // rope inverse frequencies: rotary dim 64, theta 1e7
    std::vector<float> inv(32);
    for (int i = 0; i < 32; ++i) inv[i] = (float)(1.0 / pow(1e7, (2.0 * i) / 64.0));
    small = [dev newBufferWithLength:smallv.size() * 4 options:MTLResourceStorageModeShared];
    memcpy(small.contents, smallv.data(), smallv.size() * 4);
    invf = [dev newBufferWithBytes:inv.data() length:128 options:MTLResourceStorageModeShared];
    fprintf(stderr, "[eryth] %d delta layers, %d attention layers, router %s, hc_norm[0]=%.4f\n", nlin, natt,
            L[0].router_dense ? "bf16" : "quantized", smallv[L[0].hcA_norm]);
  }

  void setup_ple(const std::string& pp) {
    const uint64_t vocab = VOCAB, seed = 1234, base_n = 10000000;
    uint64_t maxl = (1ull << 63) - 1, mmax = maxl / vocab, half = std::max<uint64_t>(1, mmax / 2);
    for (int i = 0; i < 3; ++i) pleP.mult[i] = 2 * (splitmix64(seed + 0x9E3779B97F4A7C15ull * (uint64_t)(i + 1)) % half) + 1;
    uint64_t prime = base_n - 1, total = 0;
    for (int h = 0; h < 16; ++h) {
      prime += 1; while (!is_prime(prime)) prime += 1;
      pleP.sizes[h] = prime; pleP.offs[h] = total; total += prime;
    }
    pleP.eos = 248044;
    std::string tb = pp + "ple_embedding.ngram_embedding.";
    std::vector<PleTab> tabs;
    int bits_ple = 0;
    auto add = [&](const std::string& n) {
      QMat m = st.q(n);
      if (m.K != 128) die("%s: PLE rows are %d wide, expected 128", n.c_str(), m.K);
      if (bits_ple && m.bits != bits_ple) die("%s: PLE tables of mixed bit widths (%d vs %d)", n.c_str(), m.bits, bits_ple);
      bits_ple = m.bits;
      PleTab t{m.buf.gpuAddress + m.w, m.sbuf.gpuAddress + m.s, m.bbuf.gpuAddress + m.b, (uint64_t)m.rows};
      tabs.push_back(t);
    };
    if (st.has(tb + "0.weight")) {
      pleP.per_head = 1;
      for (int h = 0; h < 16; ++h) {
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
        const int64_t* m = (const int64_t*)st.ptr(t);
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
                                @"GUSG" : @(gusg), @"MDSG" : @(mdsg), @"HSPLIT" : @(hsplit), @"KV8" : @(kvbits == 8 ? 1 : 0), @"KS" : @(kspl), @"BK8" : @(bk8 ? 1 : 0), @"QBK" : @(qbk)}.mutableCopy;
    // decode kernel variants (bit mask, QW_DX overrides; see DX in kernels.metal)
    macros[@"DX"] = @(dx);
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
            id<MTLFunction> f = [nl[i] newFunctionWithName:[NSString stringWithUTF8String:nv[i].c_str()]];
            ps[i] = f ? [dev newComputePipelineStateWithFunction:f error:&e2] : nil;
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
    H = mk(NTMAX * HCD * bf); proj = mk(NTMAX * PROJW * 4); rinv = mk(NTMAX * 4 * 4); mixed = mk(NTMAX * HID * bf);
    conv_out = mk(NTMAX * CONVD * bf); zb = mk(NTMAX * VALD * bf); ba = mk(NTMAX * 64 * bf); yb = mk(NTMAX * VALD * bf); gx = mk(NTMAX * VALD * bf); ssq = mk(NTMAX * 4 * 512 * 4);
    rdone = mk(16, true); memset(rdone.contents, 0, 16);
    fcnt = mk(1024, true); memset(fcnt.contents, 0, 1024);  // last-threadgroup counters of the fused decode kernels
    dconv = mk((size_t)nlin * 3 * CONVD * bf, true); memset(dconv.contents, 0, dconv.length);
    dpend = mk((size_t)nlin * NTMAX * CONVD * bf);
    size_t SL = (size_t)NVH * 128 * 128 * 4;
    dstate = mk((size_t)nlin * NSLOT * SL, true); memset(dstate.contents, 0, dstate.length);
    logits_r = mk(NTMAX * (NE + 1) * 4); hout = mk(NTMAX * (TOPK + 1) * FFN * bf); route = mk(4096);
    qraw = mk(NTMAX * QPD * bf); kraw = mk(NTMAX * 512 * bf); vraw = mk(NTMAX * 512 * bf); iraw = mk(NTMAX * 640 * bf);
    Qb = mk(NTMAX * NQH * HD * bf); IQ = mk(NTMAX * 4 * IHD * bf);
    Ob = mk((size_t)NTMAX * NQH * NSPLIT * HD * 4); ML = mk((size_t)NTMAX * NQH * NSPLIT * 2 * 4);
    attn_x = mk(NTMAX * 4096 * bf); scores = mk((size_t)NTMAX * (maxctx / CR) * 4); sel = mk(NTMAX * BTOPK * 4);
    for (int i = 0; i < natt; ++i) {
      Kc.push_back(mk((size_t)2 * maxctx * krow)); Vc.push_back(mk((size_t)2 * maxctx * krow));
      IK.push_back(mk((size_t)maxctx * IHD * bf)); BK.push_back(mk((size_t)(maxctx / CR) * bkrow));
    }
    emb = mk(NTMAX * HID * bf); pk = mk(NTMAX * HCD * bf); pv = mk(NTMAX * HID * bf);
    pconv = mk(9 * HCD * bf, true); memset(pconv.contents, 0, pconv.length); ppend = mk(NTMAX * HCD * bf);
    fx = mk(NTMAX * HID * bf);
    lm_ntg = (VOCAB / 4 + nsg - 1) / nsg;
    part = mk((size_t)NTMAX * lm_ntg * 8);
    amax = mk(4096 * 4, true);  // ring of argmax outputs
    logits = mk((size_t)NTMAX * VOCAB * 4, true);
    tok_in = mk(NTMAX * 4 * 64, true);
    hist = mk((size_t)maxctx * 4, true);
    if (has_mtp) {
      mtpE = mk(NTMAX * HID * bf); mtpHn = mk(NTMAX * HCD * bf); hkeep = mk(NTMAX * HCD * bf);
      mtp_tok = mk(64 * 8 * 4, true); mtp_logits = mk((size_t)NTMAX * VOCAB * 4, true);
    }
    dumpbuf = mk((size_t)(NLAYER + 1) * HCD * bf, true);
  }

  void reset() {
    memset(dconv.contents, 0, dconv.length);
    memset(dstate.contents, 0, dstate.length);
    memset(pconv.contents, 0, pconv.length);
    cur = 0; pending_commit = 0; mtp_pend = 0;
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
    return (size_t)nlin * NVH * 128 * 128 * 4 + (size_t)nlin * 3 * CONVD * 2 + (size_t)9 * HCD * 2 + (has_mtp ? HCD * 2 : 0);
  }
  size_t kv_layer_bytes(int L, int B) const { return (size_t)4 * L * krow + (size_t)L * IHD * 2 + (size_t)B * bkrow; }
  size_t snap_bytes(const Snap& s) const { return (s.rec ? s.rec.length : 0) + (s.kv ? s.kv.length : 0) + s.nextlog.size() * 4 + s.toks.size() * 4; }
  // where the KV of position p / block b lives: the live buffers or a snapshot's private segment
  struct KVV { id<MTLBuffer> buf; int s, n; };  // buf nil = live
  void kv_loc(const KVV& v, int a, int kind, int h, int idx, __strong id<MTLBuffer>& b, size_t& off) {
    if (!v.buf) {
      if (kind == 0) { b = Kc[a]; off = ((size_t)h * maxctx + idx) * krow; }
      else if (kind == 1) { b = Vc[a]; off = ((size_t)h * maxctx + idx) * krow; }
      else if (kind == 2) { b = IK[a]; off = (size_t)idx * IHD * 2; }
      else { b = BK[a]; off = (size_t)idx * bkrow; }
      return;
    }
    int L = v.n - v.s, B = v.n / CR - v.s / CR;
    size_t base = (size_t)a * kv_layer_bytes(L, B);
    b = v.buf;
    if (kind <= 1) off = base + ((size_t)(kind * 2 + h) * L + (idx - v.s)) * krow;
    else if (kind == 2) off = base + (size_t)4 * L * krow + (size_t)(idx - v.s) * IHD * 2;
    else off = base + (size_t)4 * L * krow + (size_t)L * IHD * 2 + (size_t)(idx - v.s / CR) * bkrow;
  }
  // copy positions [p0, p1) and blocks [b0, b1) from view src to view dst
  void kv_copy(id<MTLBlitCommandEncoder> bl, const KVV& src, const KVV& dst, int p0, int p1, int b0, int b1) {
    for (int a = 0; a < natt; ++a) {
      for (int kind = 0; kind < 4; ++kind) {
        int lo = kind == 3 ? b0 : p0, hi = kind == 3 ? b1 : p1;
        if (hi <= lo) continue;
        size_t row = kind <= 1 ? krow : kind == 2 ? IHD * 2 : bkrow;
        for (int h = 0; h < (kind <= 1 ? 2 : 1); ++h) {
          id<MTLBuffer> sb, db; size_t so, dof;
          kv_loc(src, a, kind, h, lo, sb, so); kv_loc(dst, a, kind, h, lo, db, dof);
          [bl copyFromBuffer:sb sourceOffset:so toBuffer:db destinationOffset:dof size:(size_t)(hi - lo) * row];
        }
      }
    }
  }
  // the live state is about to write positions >= q (and block q/CR): give every snapshot still sharing them its copy
  void kv_release(int q, const Snap* except = nullptr) {
    // the private segments this needs (the old ones stay allocated until the copies complete): evict until they fit
    std::string keep = except ? except->name : std::string();
    while (true) {
      size_t need = 0;
      for (auto& y : snaps)
        if (y.name != keep && y.s > q) need += (size_t)natt * kv_layer_bytes(y.n - q, y.n / CR - q / CR);
      if (need == 0 || fits(need)) break;
      const Snap* kp = nullptr;
      for (auto& y : snaps) if (y.name == keep) kp = &y;
      if (!evict_lru(kp)) break;
    }
    if (except) for (auto& y : snaps) if (y.name == keep) except = &y;  // erase may have moved it
    id<MTLCommandBuffer> cb = nil; id<MTLBlitCommandEncoder> bl = nil;
    std::vector<std::pair<Snap*, id<MTLBuffer>>> upd;  // published once the copies completed
    for (auto& y : snaps) {
      if (&y == except || y.s <= q) continue;
      if (!cb) { cb = [queue commandBuffer]; bl = [cb blitCommandEncoder]; }
      int L = y.n - q, B = y.n / CR - q / CR;
      id<MTLBuffer> nb = mk((size_t)natt * kv_layer_bytes(L, B));
      KVV live{nil, 0, 0}, old{y.kv, y.s, y.n}, nw{nb, q, y.n};
      kv_copy(bl, live, nw, q, y.s, q / CR, y.s / CR);
      if (y.kv) kv_copy(bl, old, nw, y.s, y.n, y.s / CR, y.n / CR);
      upd.push_back({&y, nb});
    }
    if (!cb) return;
    [bl endEncoding]; [cb commit];
    wait_ok(cb, "snapshot copy-on-write");
    for (auto& u : upd) { u.first->kv = u.second; u.first->s = q; }
  }
  // fold the conv rows of the last pass into the conv states, so the live recurrent state is self-contained
  void flush_commit() {
    if (pending_commit <= 0) return;
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    enc = [cb computeCommandEncoder];
    sp = StepP{0, 0, cur, 1, NSLOT, 0, maxctx, 0, pending_commit, NTMAX};
    uint32_t nl = nlin;
    bind(dconv, 0, 0); bind(dpend, 0, 1); bind(pconv, 0, 2); bind(ppend, 0, 3); step_bytes(4); bytes(&nl, 4, 5);
    go_threads("commit", (nlin + 1) * CONVD, 256);
    [enc endEncoding]; [cb commit];
    wait_ok(cb, "conv commit");
    pending_commit = 0;
  }
  // copy the recurrent state between the live buffers and a snapshot's rec buffer
  void rec_copy(id<MTLBlitCommandEncoder> bl, id<MTLBuffer> rec, bool to_snap) {
    size_t SL = (size_t)NVH * 128 * 128 * 4, o = 0;
    for (int l = 0; l < nlin; ++l, o += SL) {
      size_t lo = ((size_t)l * NSLOT + cur) * SL;
      if (to_snap) [bl copyFromBuffer:dstate sourceOffset:lo toBuffer:rec destinationOffset:o size:SL];
      else [bl copyFromBuffer:rec sourceOffset:o toBuffer:dstate destinationOffset:lo size:SL];
    }
    size_t cb = (size_t)nlin * 3 * CONVD * 2, pb = (size_t)9 * HCD * 2;
    if (to_snap) {
      [bl copyFromBuffer:dconv sourceOffset:0 toBuffer:rec destinationOffset:o size:cb];
      [bl copyFromBuffer:pconv sourceOffset:0 toBuffer:rec destinationOffset:o + cb size:pb];
      if (has_mtp) [bl copyFromBuffer:hkeep sourceOffset:0 toBuffer:rec destinationOffset:o + cb + pb size:HCD * 2];
    } else {
      [bl copyFromBuffer:rec sourceOffset:o toBuffer:dconv destinationOffset:0 size:cb];
      [bl copyFromBuffer:rec sourceOffset:o + cb toBuffer:pconv destinationOffset:0 size:pb];
      if (has_mtp) [bl copyFromBuffer:rec sourceOffset:o + cb + pb toBuffer:hkeep destinationOffset:0 size:HCD * 2];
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
    if (x.kv) kv_copy(bl, KVV{x.kv, x.s, x.n}, KVV{nil, 0, 0}, x.s, x.n, x.s / CR, x.n / CR);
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
    if (profile) open_enc();
    id<MTLComputePipelineState> ps = pso(nullk ? std::string("null_k") : k);
    if (tgsz.width * tgsz.height * tgsz.depth > ps.maxTotalThreadsPerThreadgroup)
      die("%s: %zu threads per threadgroup, the pipeline allows %zu", k.c_str(), (size_t)(tgsz.width * tgsz.height * tgsz.depth),
          (size_t)ps.maxTotalThreadsPerThreadgroup);
    [enc setComputePipelineState:ps];
    apply();
    if (ind) [enc dispatchThreadgroupsWithIndirectBuffer:ind indirectBufferOffset:ind_off threadsPerThreadgroup:tgsz];
    else if (threads) [enc dispatchThreads:grid threadsPerThreadgroup:tgsz];
    else [enc dispatchThreadgroups:grid threadsPerThreadgroup:tgsz];
    if (profile) { [enc endEncoding]; pnames.push_back(pname_override.empty() ? k : pname_override); pname_override.clear(); }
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
    uint32_t nrows = LR + inj.rows;
    const size_t hoff = (size_t)h0 * HCD * 2;
    bind(H, hoff, 0); setsm(norm, 1); setq(down, 2);
    if (inj.rows) setq(inj, 5); else setq(down, 5);
    bind(proj, 0, 8); bind(rinv, 0, 9);
    bytes(&nrows, 4, 10); bind(ssq, 0, 11); uint32_t np = nossq ? 0 : ssq_np; bytes(&np, 4, 12);
    go("hc_pre" + sfx(), (nrows + 3) / 4, 128 * hsplit);
    bind(proj, 0, 0); bind(H, hoff, 1); bind(rinv, 0, 2);
    setsm(norm, 3); setq(up, 4); bind(out, 0, 7);
    go("hc_post" + sfx(), HID / 2 / 4, 128);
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
    go("mm4" + sfx(), (total / 4 + nsg - 1) / nsg, 32 * nsg);
  }
  void out_inject(int xm, id<MTLBuffer> x, size_t normw, const QMat& w) {
    bind(x, 0, 0); bind(zb, 0, 1); setsm(xm ? normw : 0, 2);
    setq(w, 3); bind(H, 0, 6); bind(proj, 0, 7); bind(ssq, 0, 8);
    go("out_inject_" + std::to_string(xm) + sfx(), HID / 4, 32 * 4);
    ssq_np = HID / 4;
  }

  void layer(int li) { block(L[li], li); }
  // one decoder block over the nt rows of H; li is the layer index (PLE, probes, dumps), -1 for the MTP block
  void block(Layer& l, int li) {
    if (li == probe_layer) snap(0);
    if (li == PLE_LAYER) {
      bind(hist, 0, 0); bind(pleTabs, 0, 1); bind(emb, 0, 2);
      step_bytes(3); bytes(&pleP, sizeof(pleP), 4);
      go("ple_embed" + sfx(), nt * 16, 32);
      mm4(emb, {{ple_key, pk}, {ple_val, pv}});
      bind(pk, 0, 0); bind(pv, 0, 1); bind(H, 0, 2);
      setsm(ple_mk, 3); setsm(ple_mq, 4); setsm(ple_mc, 5); setsm(ple_cw, 6);
      bind(pconv, 0, 7); bind(ppend, 0, 8); step_bytes(9); bind(ssq, 0, 10);
      go("ple_mix" + sfx(), 1, 1024);
      ssq_np = 1;
    }
    hc(l.hcA_down, l.hcA_inj, l.hcA_up, l.hcA_norm, mixed);
    if (l.linear) {
      size_t bf = 2;
      bind(mixed, 0, 0);
      setq(l.qkv, 1); setq(l.z, 4); setq(l.b, 7); setq(l.a, 10); setsm(l.d_convw, 13);
      bind(dconv, (size_t)l.lin_idx * 3 * CONVD * bf, 14);
      bind(conv_out, 0, 15);
      bind(dpend, (size_t)l.lin_idx * NTMAX * CONVD * bf, 16);
      bind(zb, 0, 17); bind(ba, 0, 18); step_bytes(19);
      go("delta_in" + sfx(), (CONVD + VALD + 64) / 4 / nsg + ((CONVD + VALD + 64) / 4 % nsg ? 1 : 0), 32 * nsg);
      bind(conv_out, 0, 0); bind(ba, 0, 1); setsm(l.d_A, 2); setsm(l.d_dt, 3);
      size_t SL = (size_t)NVH * 128 * 128 * 4;
      bind(dstate, (size_t)l.lin_idx * NSLOT * SL, 4);
      bind(yb, 0, 5); step_bytes(6);
      if (dx & 4096) {  // gated norm done by the last threadgroup of each head
        bind(zb, 0, 7); setsm(l.d_normw, 8); bind(gx, 0, 9); bind(fcnt, 0, 10);
        go("delta_stepg" + sfx(), NVH * 4, 256);
      } else {
        go("delta_step" + sfx(), NVH * 4, 256);
        bind(yb, 0, 0); bind(zb, 0, 1); setsm(l.d_normw, 2); bind(gx, 0, 3);
        go("gnorm" + sfx(), (nt * NVH + 7) / 8, 256);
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
      go("attn_prep" + sfx(), nt * (NQH + 2 + 4) + 1, 32);
      int nb_last = (sp.pos0 + nt) / CR;
      if (nb_last > BTOPK) {
        uint32_t tpt = (nb_last + 255) / 256;
        bind(IQ, 0, 0); bind(BK[ai], 0, 1); bind(scores, 0, 2);
        step_bytes(3); bytes(&tpt, 4, 4);
        go("idx_score" + sfx(), nt * tpt, 256);
        bind(scores, 0, 0); bind(sel, 0, 1); step_bytes(2);
        go("idx_topk" + sfx(), nt, 1024);
      }
      bind(Qb, 0, 0); bind(Kc[ai], 0, 1); bind(Vc[ai], 0, 2);
      bind(sel, 0, 3); bind(Ob, 0, 4); bind(ML, 0, 5); step_bytes(6);
      go("attn_decode" + sfx(), nt * 2 * NSPLIT, 256);
      bind(Ob, 0, 0); bind(ML, 0, 1); bind(qraw, 0, 2);
      bind(attn_x, 0, 3);
      go("attn_combine" + sfx(), nt * NQH, 256);
      out_inject(0, attn_x, 0, l.o);
    }
    if (li == probe_layer) snap(1);
    if (li >= 0) dump_h(H, (size_t)(nt - 1) * HCD * 2, 2 * li);
    hc(l.hcM_down, l.hcM_inj, l.hcM_up, l.hcM_norm, mixed);
    // router
    bind(mixed, 0, 0);
    if (l.router_dense) { bind(l.rd_buf, l.rd_off, 1); setq(l.sgate, 2); }
    else { bind(small, 0, 1); setq(l.router_q, 2); }
    setq(l.sgate, 5); bind(logits_r, 0, 8); bind(route, 0, 9); bind(rdone, 0, 10);
    // dx & 256: the shared expert's gate/up runs as FFN/4/nsg extra threadgroups of the router dispatch
    setq(l.sg_, 11); setq(l.su, 14); bind(hout, 0, 17);
    go(std::string("router_") + (l.router_dense ? "1" : "0") + sfx(),
       (NE / 4 + 1 + nsg - 1) / nsg + ((dx & 256) ? FFN / 4 / nsg : 0), 32 * nsg);
    // gate/up (routing was computed by the router's last threadgroup)
    bind(mixed, 0, 0); bind(route, 0, 1);
    setq(l.eg, 2); setq(l.eu, 5); setq(l.sg_, 8); setq(l.su, 11);
    bind(hout, 0, 14);
    int rbk = FFN / (gusg * 4);
    go("moe_gate_up" + sfx(), (TOPK * nt + ((dx & 256) ? 0 : 1)) * rbk, 32 * gusg);
    bind(hout, 0, 0); bind(route, 0, 1); setq(l.ed, 2); setq(l.sd, 5);
    bind(H, 0, 8); bind(proj, 0, 9); bind(ssq, 0, 10);
    go("moe_down" + sfx(), HID / 4, 32 * mdsg);
    ssq_np = HID / 4;
    if (li == probe_layer) snap(2);
    if (li >= 0) dump_h(H, (size_t)(nt - 1) * HCD * 2, 2 * li + 1);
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
      go_threads("commit", (nlin + 1) * CONVD, 256);
    }
    setq(embed, 0); bind(tok_in, tok_off, 3); bind(amax, chain_slot * 32, 4);
    bind(hist, 0, 5); bind(H, 0, 6); step_bytes(7); bind(ssq, 0, 8);
    go_threads("embed" + sfx(), nt * HID, 256);
    ssq_np = HID / 256;
    for (int li = 0; li < NLAYER; ++li) {
      layer(li);
      if (dump_layers && !profile) {
        [enc endEncoding];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:H sourceOffset:(size_t)(nt - 1) * HCD * 2 toBuffer:dumpbuf destinationOffset:(size_t)li * HCD * 2 size:HCD * 2];
        [bl endEncoding];
        enc = [cb computeCommandEncoder];
        [enc useResources:st.bufs.data() count:st.bufs.size() usage:MTLResourceUsageRead];
      }
    }
    if (want_head) {
      QMat jd; jd.rows = 0;
      hc(mix_down, jd, mix_up, mix_norm, fx);
      uint32_t voc = VOCAB;
      bind(fx, 0, 0); setq(lmhead, 1); bind(part, 0, 4);
      bind(logits, 0, 5); step_bytes(6); bytes(&voc, 4, 7);
      go("lm_head" + sfx(), lm_ntg, 32 * nsg);
      uint32_t ntg = lm_ntg;
      bind(part, 0, 0); bind(amax, out_slot * 32, 1); bytes(&ntg, 4, 2);
      go("argmax_final", nt, 1024);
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
      setq(embed, 0); bind(tk, tk_off + (size_t)r0 * 4, 3); bind(hs, hs_off + (size_t)r0 * HCD * 2, 4);
      setsm(mtp_me, 5); setsm(mtp_mh, 6); bind(mtpE, 0, 7); bind(mtpHn, 0, 8);
      go("mtp_in", c, 1024);
      bind(mtpE, 0, 0); bind(mtpHn, 0, 1); setq(mtp_fce, 2); setq(mtp_fch, 5); bind(H, 0, 8);
      go("mtp_fuse" + sfx(), HID / 4 / nsg, 32 * nsg);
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
    uint32_t voc = VOCAB;
    bind(fx, 0, 0); setq(lmhead, 1); bind(part, 0, 4);
    bind(mtp_logits, (size_t)lrow * VOCAB * 4, 5); step_bytes(6); bytes(&voc, 4, 7);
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
    pTok = mk((C + 1) * 4, true); pH = mk(C * HCD * bf); pSsq = mk(C * 4 * 512 * 4); pRinv = mk(C * 4 * 4);
    pProj = mk(C * PROJW * 4); pUp = mk(C * HCD * bf); pMixed = mk(C * HID * bf); pQkv = mk(C * CONVD * bf);
    pConv = mk(C * CONVD * bf); pZ = mk(C * VALD * bf); pBa = mk(C * 64 * bf); pY = mk(C * VALD * bf); pGx = mk(C * VALD * bf);
    pBr = mk(C * HID * bf); pK = mk(C * 512 * bf); pV = mk(C * 512 * bf); pIr = mk(C * 640 * bf);
    pQ = mk(C * NQH * HD * bf); pIQ = mk(C * 4 * IHD * bf); pAx = mk(C * 4096 * bf);
    pO = mk((size_t)ATT_SUB * NQH * NSPLIT * HD * 4); pML = mk((size_t)ATT_SUB * NQH * NSPLIT * 2 * 4);
    pSel = mk((size_t)ATT_SUB * BTOPK * 4); pScores = mk((size_t)ATT_SUB * (maxctx / CR) * 4);
    pEmb = mk(C * HID * bf); pPk = mk(C * HCD * bf); pPv = mk(C * HID * bf); pPend = mk(C * HCD * bf); pSg = mk(C * 4 * 4);
    pLog = mk(C * (NE + 1) * 4); pRe = mk(C * TOPK * 4); pRsc = mk(C * TOPK * 4); pRsh = mk(C * 4);
    pList = mk(C * TOPK * 4); pTiles = mk((C * TOPK / BMG + NE + 1) * 16); pArgs = mk(64);
    pHout = mk(C * (TOPK + 1) * FFN * bf); pYd = mk(C * (TOPK + 1) * HID * bf); pPart = mk(PART_BYTES);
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
      while (ntile * ks < 16 && q.K / (ks * 2) >= 256 && (q.K / (ks * 2)) % kstep == 0) ks *= 2;
      if (ks > 1 && (size_t)ks * CMAX * q.N * 4 > PART_BYTES) die("split-K partials exceed %zu bytes", PART_BYTES);
      q2.ks = ks;
    }
    bind(X, xo, 0); setq(w, 1);
    if (w2) setq(*w2, 4); else setq(w, 4);
    if (q2.ks > 1) bind(pPart, 0, 7); else bind(Y, yo, 7);
    bytes(&q2, sizeof(q2), 8); bind(pRinv, 0, 9); setsm(mult, 10); bind(pList, 0, 11); bind(pTiles, 0, 12);
    bind(pArgs, 0, 13);
    // grouped: worst-case tile count (every expert one partial tile plus full tiles); idle tiles exit at once
    int ty = args_off >= 0 ? nt * TOPK / bm + NE : (q.M + bm - 1) / bm;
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
    size_t rowb = (size_t)HCD * bits / 8;
    if (inj.rows && inj.buf == down.buf && inj.sbuf == down.sbuf && inj.bbuf == down.bbuf && inj.w == down.w + LR * rowb && inj.s == down.s + LR * (HCD / 64) * 2 &&
        inj.b == down.b + LR * (HCD / 64) * 2) {
      QMat both = down; both.rows = LR + inj.rows;
      qmm("qmm_hc", 64, pH, 0, both, nullptr, pProj, 0, qp(C, LR + inj.rows, HCD, HCD, PROJW), norm);
    } else {
      qmm("qmm_hc", 64, pH, 0, down, nullptr, pProj, 0, qp(C, LR, HCD, HCD, PROJW), norm);
      if (inj.rows) qmm("qmm_hc", 64, pH, 0, inj, nullptr, pProj, LR * 4, qp(C, inj.rows, HCD, HCD, PROJW), norm);
    }
    qmm("qmm_mix", 64, pProj, 0, up, nullptr, pUp, 0, qp(C, HCD, LR, PROJW, HCD));
    bind(pUp, 0, 0); bind(pH, 0, 1); bind(pRinv, 0, 2); setsm(norm, 3); bind(out, 0, 4);
    go_threads("hc_comb_p", C * HID, 256);
  }
  void layer_p(int li, int C, int pos0, uint32_t& npart) { block_p(L[li], li, C, pos0, npart); }
  void block_p(Layer& l, int li, int C, int pos0, uint32_t& npart) {
    const size_t bf = 2;
    if (li == PLE_LAYER) {
      bind(hist, 0, 0); bind(pleTabs, 0, 1); bind(pEmb, 0, 2); step_bytes(3); bytes(&pleP, sizeof(pleP), 4);
      go("ple_embed_4096", C * 16, 32);
      qmm("qmm_x", 64, pEmb, 0, ple_key, nullptr, pPk, 0, qp(C, ple_key.rows, HID, HID, ple_key.rows));
      qmm("qmm_x", 64, pEmb, 0, ple_val, nullptr, pPv, 0, qp(C, ple_val.rows, HID, HID, ple_val.rows));
      bind(pPk, 0, 0); bind(pPv, 0, 1); bind(pH, 0, 2); setsm(ple_mk, 3); setsm(ple_mq, 4); setsm(ple_mc, 5);
      bind(pPend, 0, 6); bind(pSg, 0, 7);
      go("ple_a_p", C, 1024);
      bind(pPv, 0, 0); bind(pH, 0, 1); setsm(ple_cw, 2); bind(pconv, 0, 3); bind(pPend, 0, 4); bind(pSg, 0, 5); bind(pSsq, 0, 6);
      go("ple_b_p", C, 1024);
      uint32_t c = C, w = 9, width = HCD;
      bind(pconv, 0, 0); bind(pPend, 0, 1); bytes(&c, 4, 2); bytes(&w, 4, 3); bytes(&width, 4, 4);
      go_threads("cstate_p", HCD, 256);
      npart = 1;
    }
    hc_p(C, npart, l.hcA_down, l.hcA_inj, l.hcA_up, l.hcA_norm, pMixed);
    if (l.linear) {
      qmm("qmm_x", 64, pMixed, 0, l.qkv, nullptr, pQkv, 0, qp(C, CONVD, HID, HID, CONVD));
      qmm("qmm_x", 64, pMixed, 0, l.z, nullptr, pZ, 0, qp(C, VALD, HID, HID, VALD));
      qmm("qmm_pair", 64, pMixed, 0, l.b, &l.a, pBa, 0, qp(C, NVH, HID, HID, 64));  // b -> cols 0..31, a -> 32..63
      size_t co = (size_t)l.lin_idx * 3 * CONVD * bf;
      bind(pQkv, 0, 0); bind(dconv, co, 1); setsm(l.d_convw, 2); bind(pConv, 0, 3);
      go_threads("dconv_p", C * CONVD, 256);
      uint32_t c = C, w = 3, width = CONVD;
      bind(dconv, co, 0); bind(pQkv, 0, 1); bytes(&c, 4, 2); bytes(&w, 4, 3); bytes(&width, 4, 4);
      go_threads("cstate_p", CONVD, 256);
      size_t SL = (size_t)NVH * 128 * 128 * 4;
      bind(pConv, 0, 0); bind(pBa, 0, 1); setsm(l.d_A, 2); setsm(l.d_dt, 3);
      bind(dstate, (size_t)l.lin_idx * NSLOT * SL, 4); bind(pY, 0, 5); step_bytes(6);
      go("delta_step_0", NVH * 4, 256);
      bind(pY, 0, 0); bind(pZ, 0, 1); setsm(l.d_normw, 2); bind(pGx, 0, 3);
      go("gnorm_4096", (C * NVH + 7) / 8, 256);
      qmm("qmm_x", 64, pGx, 0, l.out, nullptr, pBr, 0, qp(C, HID, VALD, VALD, HID));
    } else {
      int ai = l.att_idx;
      qmm("qmm_x", 64, pMixed, 0, l.q, nullptr, pQkv, 0, qp(C, QPD, HID, HID, QPD));
      qmm("qmm_x", 64, pMixed, 0, l.k, nullptr, pK, 0, qp(C, 512, HID, HID, 512));
      qmm("qmm_x", 64, pMixed, 0, l.v, nullptr, pV, 0, qp(C, 512, HID, HID, 512));
      qmm("qmm_x", 64, pMixed, 0, l.idx, nullptr, pIr, 0, qp(C, 640, HID, HID, 640));
      bind(pQkv, 0, 0); bind(pK, 0, 1); bind(pV, 0, 2); bind(pIr, 0, 3);
      setsm(l.qn, 4); setsm(l.kn, 5); setsm(l.iqn, 6); setsm(l.ikn, 7); bind(invf, 0, 8); bind(pQ, 0, 9);
      bind(Kc[ai], 0, 10); bind(Vc[ai], 0, 11); bind(pIQ, 0, 12); bind(IK[ai], 0, 13); bind(BK[ai], 0, 14); step_bytes(15);
      go("attn_prep_0", C * (NQH + 2 + 4), 32);
      bind(pIr, 0, 0); bind(IK[ai], 0, 1); step_bytes(2);
      go("idx_keys_p", C, 32);
      int nblk = (pos0 + C) / CR - pos0 / CR;
      if (nblk > 0) {
        bind(IK[ai], 0, 0); bind(BK[ai], 0, 1); setsm(l.ikn, 2); bind(invf, 0, 3); step_bytes(4);
        go("idx_bk_p", nblk, 32);
      }
      for (int s0 = 0; s0 < C; s0 += ATT_SUB) {
        int ns = std::min(ATT_SUB, C - s0);
        StepP s2 = sp; s2.pos0 = pos0 + s0; s2.nt = ns;
        int nb_last = (s2.pos0 + ns) / CR;
        if (nb_last > BTOPK) {
          uint32_t tpt = (nb_last + 255) / 256;
          bind(pIQ, (size_t)s0 * IH_ * IHD * bf, 0); bind(BK[ai], 0, 1); bind(pScores, 0, 2); bytes(&s2, sizeof(s2), 3); bytes(&tpt, 4, 4);
          go("idx_score_8", ns * tpt, 256);
          bind(pScores, 0, 0); bind(pSel, 0, 1); bytes(&s2, sizeof(s2), 2);
          go("idx_topk_8", ns, 1024);
        }
        bind(pQ, (size_t)s0 * NQH * HD * bf, 0); bind(Kc[ai], 0, 1); bind(Vc[ai], 0, 2);
        bind(pSel, 0, 3); bind(pO, 0, 4); bind(pML, 0, 5); bytes(&s2, sizeof(s2), 6);
        go("attn_decode_8", ns * 2 * NSPLIT, 256);
        bind(pO, 0, 0); bind(pML, 0, 1); bind(pQkv, (size_t)s0 * QPD * bf, 2); bind(pAx, (size_t)s0 * 4096 * bf, 3);
        go("attn_combine_8", ns * NQH, 256);
      }
      qmm("qmm_x", 64, pAx, 0, l.o, nullptr, pBr, 0, qp(C, HID, 4096, 4096, HID));
    }
    bind(pBr, 0, 0); bind(pH, 0, 1); bind(pProj, 0, 2); bind(pSsq, 0, 3);
    go_threads("inj_p", C * HID / 4, 256);
    npart = HID / 4;
    if (li >= 0) dump_h(pH, (size_t)(C - 1) * HCD * 2, 2 * li);
    hc_p(C, npart, l.hcM_down, l.hcM_inj, l.hcM_up, l.hcM_norm, pMixed);
    // router logits (+ shared-expert gate in column 256), routing, grouping by expert
    if (l.router_dense) {
      QMat rd; rd.buf = rd.sbuf = rd.bbuf = l.rd_buf; rd.w = rd.s = rd.b = l.rd_off; rd.rows = NE; rd.K = HID; rd.bits = 16;
      qmm("qmm_fd", 64, pMixed, 0, rd, nullptr, pLog, 0, qp(C, NE, HID, HID, NE + 1));
    } else {
      qmm("qmm_f", 64, pMixed, 0, l.router_q, nullptr, pLog, 0, qp(C, NE, HID, HID, NE + 1));
    }
    qmm("qmm_f", 64, pMixed, 0, l.sgate, nullptr, pLog, NE * 4, qp(C, 1, HID, HID, NE + 1));
    // expert tiles of 64 pairs once the chunk averages enough pairs per expert (fewer weight re-reads)
    int bm_e = C * TOPK / NE >= (getenv("QW_BMG64") ? atoi(getenv("QW_BMG64")) : 1 << 30) ? 64 : 32;
    uint32_t c = C, bmg = bm_e;
    bind(pLog, 0, 0); bind(pRe, 0, 1); bind(pRsc, 0, 2); bind(pRsh, 0, 3); bytes(&c, 4, 4);
    go("route_p", (C + 7) / 8, 256);
    bind(pRe, 0, 0); bind(pList, 0, 1); bind(pTiles, 0, 2); bind(pArgs, 0, 3); bytes(&c, 4, 4); bytes(&bmg, 4, 5);
    go("moe_group_p", 1, 1024);
    // gate/up + SwiGLU: shared expert into slot 8, routed experts grouped
    QPh q = qp(C, FFN, HID, HID, FFN); q.ymul = TOPK + 1; q.yadd = TOPK;
    qmm("qmm_gu", 64, pMixed, 0, l.sg_, &l.su, pHout, 0, q);
    QPh g = qp(0, FFN, HID, HID, FFN); g.xdiv = TOPK + 1;
    g.ew = (uint64_t)FFN * (HID * bits / 32); g.es = (uint64_t)FFN * (HID / 64);
    qmm(bm_e == 64 ? "qmm_gug64" : "qmm_gug", bm_e, pMixed, 0, l.eg, &l.eu, pHout, 0, g, 0, 0);
    // down
    QPh d = qp(C, HID, FFN, FFN, HID); d.xmul = d.ymul = TOPK + 1; d.xadd = d.yadd = TOPK;
    qmm("qmm_x", 64, pHout, 0, l.sd, nullptr, pYd, 0, d);
    QPh dg = qp(0, HID, FFN, FFN, HID);
    dg.ew = (uint64_t)HID * (FFN * bits / 32); dg.es = (uint64_t)HID * (FFN / 64);
    qmm(bm_e == 64 ? "qmm_dng64" : "qmm_dng", bm_e, pHout, 0, l.ed, nullptr, pYd, 0, dg, 0, 16);
    bind(pYd, 0, 0); bind(pRsc, 0, 1); bind(pRsh, 0, 2); bind(pH, 0, 3); bind(pProj, 0, 4); bind(pSsq, 0, 5);
    go_threads("moe_comb_p", C * HID / 4, 256);
    npart = HID / 4;
    if (li >= 0) dump_h(pH, (size_t)(C - 1) * HCD * 2, 2 * li + 1);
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
      go_threads("commit", (nlin + 1) * CONVD, 256);
    }
    pending_commit = 0;
    sp.commit_m = 0;
    setq(embed, 0); bind(pTok, 0, 3); bind(pTok, 0, 4); bind(hist, 0, 5); bind(pH, 0, 6); step_bytes(7); bind(pSsq, 0, 8);
    go_threads("embed_4096", C * HID, 256);
    uint32_t npart = HID / 256;
    for (int li = 0; li < NLAYER; ++li) layer_p(li, C, pos0, npart);
    if (want_head) {
      if (!profile) [enc endEncoding];
      id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
      [bl copyFromBuffer:pH sourceOffset:(size_t)(C - 1) * HCD * 2 toBuffer:H destinationOffset:0 size:HCD * 2];
      [bl copyFromBuffer:pSsq sourceOffset:(size_t)(C - 1) * 4 * 512 * 4 toBuffer:ssq destinationOffset:0 size:4 * 512 * 4];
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
      uint32_t voc = VOCAB;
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
  // MTP entries of a prefill chunk, batched like the chunk: row t pairs the target state at pos0+t (pH) with token
  // pos0+t+1. The prompt's last row waits in hkeep for the token after it.
  void encode_prefill_mtp(int C, int pos0, int next_tok) {
    const int rows = next_tok >= 0 ? C : C - 1;
    if (next_tok < 0) copy_buf(pH, (size_t)(C - 1) * HCD * 2, hkeep, 0, HCD * 2);
    if (rows <= 0) return;
    ((int*)pTok.contents)[C] = next_tok;
    nt = rows;
    sp = StepP{pos0, rows, cur, 1, NSLOT, 0, maxctx, 0, 0, NTMAX};
    setq(embed, 0); bind(pTok, 4, 3); bind(pH, 0, 4); setsm(mtp_me, 5); setsm(mtp_mh, 6);
    bind(pEmb, 0, 7); bind(pUp, 0, 8);
    go("mtp_in", rows, 1024);
    qmm("qmm_x", 64, pEmb, 0, mtp_fce, nullptr, pBr, 0, qp(rows, HID, HID, HID, HID));
    qmm("qmm_x", 64, pUp, 0, mtp_fch, nullptr, pQkv, 0, qp(rows * NHC, HID, HID, HID, HID));
    bind(pBr, 0, 0); bind(pQkv, 0, 1); bind(pH, 0, 2);
    go_threads("mtp_comb_p", rows * HCD, 256);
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
      [cb commit]; [cb waitUntilCompleted];
      if (cb.error) die("prefill failed: %s", cb.error.localizedDescription.UTF8String);
    }
    last_c = 1;
    return ((int*)amax.contents)[0];
  }

  // ------------------------------------------------------------ prefill: batched, or chunks of 8 (then 4,2,1), one CB
  int prefill(const std::vector<int>& toks, int pos0, bool write_logits) {
    bool batched = prefill_mode == 2 || (prefill_mode == 0 && (int)toks.size() >= PMIN);
    if (getenv("QW_DUMP2") && !dump2) dump2 = mk((size_t)2 * NLAYER * HCD * 2, true);
    struct DumpOut {
      Engine* e; ~DumpOut() {
        if (!e->dump2) return;
        FILE* f = fopen(getenv("QW_DUMP2"), "wb");
        if (f) { fwrite(e->dump2.contents, 2, (size_t)2 * NLAYER * HCD, f); fclose(f); }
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
        if (last) copy_buf(H, (size_t)(c - 1) * HCD * 2, hkeep, 0, HCD * 2);
        if (rows > 0) encode_mtp(rows, pos0 + i, H, 0, mtp_tok, (size_t)slot * 32);
        end();
      }
      i += c; ++passes;
      if (passes % 64 == 0 && i < n) { [cb commit]; wait_ok(cb, "prefill"); cb = [queue commandBufferWithUnretainedReferences]; }
    }
    [cb commit]; [cb waitUntilCompleted];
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
    const float* lg = (const float*)logits.contents + (size_t)(last_c - 1) * VOCAB;
    nextlog.assign(lg, lg + VOCAB);
    live_toks.insert(live_toks.end(), ids.begin(), ids.end());
    n_tokens += (int)ids.size();
  }
  struct SampleP { float temperature = 0.f, top_p = 1.f, min_p = 0.f; int top_k = 0; uint64_t seed = 0; };
  static int argmax_first(const float* lg) {
    int bi = 0;
    for (int i = 1; i < VOCAB; ++i) if (lg[i] > lg[bi]) bi = i;
    return bi;
  }
  // The sampling distribution: temperature, then top-k, softmax, top-p, min-p. idx is sorted by probability, w holds
  // the unnormalised weights of the kept tokens and tot their sum.
  struct Dist { std::vector<int> idx; std::vector<double> w; double tot = 0; };
  static Dist dist(const float* lg, const SampleP& p) {
    Dist d;
    std::vector<int>& idx = d.idx;
    int k = p.top_k > 0 && p.top_k < VOCAB ? p.top_k : VOCAB;
    idx.resize(VOCAB);
    for (int i = 0; i < VOCAB; ++i) idx[i] = i;
    auto cmp = [&](int a, int b) { return lg[a] > lg[b] || (lg[a] == lg[b] && a < b); };
    if (k < VOCAB) { std::nth_element(idx.begin(), idx.begin() + k, idx.end(), cmp); idx.resize(k); }
    std::sort(idx.begin(), idx.end(), cmp);
    std::vector<double>& pr = d.w;
    pr.resize(idx.size());
    double m = lg[idx[0]] / p.temperature, sum = 0;
    for (size_t i = 0; i < idx.size(); ++i) { pr[i] = exp(lg[idx[i]] / p.temperature - m); sum += pr[i]; }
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
  static int sample(const float* lg, const SampleP& p, std::mt19937_64& rng) {
    if (p.temperature <= 0.f) return argmax_first(lg);
    return draw(dist(lg, p), rng);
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
  static std::vector<double> dense(const Dist& d) {
    std::vector<double> v(VOCAB, 0.0);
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
    out.push_back(sample(nextlog.data(), sp_, rng));
    if (stream_out(out, -1)) maxn = 1;
    int stop_at = is_stop(out[0]) ? 0 : -1;   // index of the first stop token, -1 if none yet
    const int pos = n_tokens;
    const int RING = 500;
    const bool greedy = sp_.temperature <= 0.f;
    if (!has_mtp) mtp = 0;
    if (mtp > 0 || (spec > 0 && greedy)) {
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
            if (has_mtp) { begin(cb); copy_buf(H, 0, hkeep, 0, HCD * 2); end(); }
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
      nextlog.assign(lg, lg + VOCAB);
      if (has_mtp) mtp_pend = 1;
    } else {
      for (int i = 0;; ++i) {
        ((int*)tok_in.contents)[0] = out[i];
        @autoreleasepool {
          id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
          if (has_mtp && (i > 0 || mtp_pend)) { begin(cb); encode_mtp(1, pos + i - 1, hkeep, 0, tok_in, 0); end(); }
          encode_pass(cb, 1, pos + i, 1, false, 0, 1, true, true);
          if (has_mtp) { begin(cb); copy_buf(H, 0, hkeep, 0, HCD * 2); end(); }
          [cb commit];
          wait_ok(cb, "decode");
        }
        ++gs.passes;
        if (stop_at >= 0 || i + 1 >= maxn) break;
        out.push_back(sample((const float*)logits.contents, sp_, rng));
        gs.tok_t.push_back(now_s());
        if (is_stop(out.back())) stop_at = i + 1;
        if (stream_out(out, stop_at)) maxn = (int)out.size();
      }
      const float* lg = (const float*)logits.contents;
      nextlog.assign(lg, lg + VOCAB);
      if (has_mtp) mtp_pend = 1;
    }
    if (stop_at >= 0) { out.resize(stop_at + 1); hit_stop = true; }
    stream_out(out, stop_at);
    live_toks.insert(live_toks.end(), out.begin(), out.end());
    n_tokens += (int)out.size();
    return out;
  }
  // Speculative decoding. Each round verifies the next token plus up to K drafts in one pass and keeps the longest
  // prefix the model agrees with (greedy) or the speculative-sampling prefix (sampled), so the output is the target's
  // own: a verify pass reproduces sequential decode bit for bit (MTLMathModeSafe, see docs/design.md). The conv rows are
  // committed and the delta-state slot advanced only for kept tokens; KV is overwritten by position. Drafts come from
  // the MTP head (use_mtp) or prompt lookup. With an MTP head loaded, every round first enters the MTP entries of the
  // positions the last pass kept (drafting or not), so they stay complete for later requests.
  // Invariant at the top of the loop: every emitted token but the last is fed, none of them is a stop.
  template <typename StopF>
  void spec_loop(std::vector<int>& out, int& stop_at, int maxn, const SampleP& sp_, std::mt19937_64& rng, int K,
                 bool use_mtp, bool feed_final, StopF is_stop) {
    const bool greedy = sp_.temperature <= 0.f;
    const int pos = n_tokens;
    K = std::min(K, NSLOT - 2);  // smode 0 writes slot (cur+1+t)%NSLOT: a pass may hold at most NSLOT-1 tokens
    std::vector<int> h;          // token history for prompt lookup
    if (!use_mtp) { h = live_toks; h.push_back(out[0]); }
    int fed = 0;
    // pending MTP rows: hkeep rows [0, pend) hold the target states of positions pos+fed-pend.., each followed by
    // ptok[r]; the last of them is out.back(), the next token to feed
    int pend = has_mtp ? mtp_pend : 0;
    if (use_mtp && pend == 0) die("MTP state missing (no pending row)");
    std::vector<int> ptok;
    if (pend) ptok = {out[0]};
    int* ti = (int*)tok_in.contents;
    int* pt = has_mtp ? (int*)mtp_tok.contents : nullptr;
    const size_t SCRATCH = 4 * 504;  // mtp_tok bytes for the argmax of sampled drafts (unused)
    std::vector<std::vector<double>> qv;  // sampled drafts: their distributions
    const float* lg = (const float*)logits.contents;
    auto wait = [&](id<MTLCommandBuffer> cb, const char* what) {
      [cb waitUntilCompleted];
      if (cb.error) die("%s failed: %s", what, cb.error.localizedDescription.UTF8String);
    };
    for (int round = 0;; ++round) {
      for (int r = 0; r < pend; ++r) pt[r] = ptok[r];
      if (is_stop(out.back()) || (int)out.size() >= maxn) {
        if (is_stop(out.back())) stop_at = (int)out.size() - 1;
        if (!feed_final) break;
        // feed the last token alone (after the pending MTP entries); its logits become nextlog
        ti[0] = out.back();
        id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
        if (pend) { begin(cb); encode_mtp(pend, pos + fed - pend, hkeep, 0, mtp_tok, 0); end(); }
        encode_pass(cb, 1, pos + fed, 1, false, 0, 1, true, true);
        if (has_mtp) { begin(cb); copy_buf(H, 0, hkeep, 0, HCD * 2); end(); }
        [cb commit];
        wait(cb, "decode");
        ++gs.passes; ++fed;
        pend = has_mtp ? 1 : 0;
        nextlog.assign(lg, lg + VOCAB);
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
            encode_mtp(1, pos + fed + j - 1, H, (size_t)(j == 1 ? pend - 1 : 0) * HCD * 2, tok_in, 4 * j, true, tok_in,
                       4 * (j + 1));
          end();
          [cbd commit];
          if (mtp_wrong) {
            wait(cbd, "draft");
            for (int j = 0; j < nd; ++j)
              if (mtp_wrong == 1 || (round * 7 + j) % 3 == 0) ti[1 + j] = (ti[1 + j] + 1) % VOCAB;
          }
        } else {
          // sampled: each draft is drawn on the CPU from the MTP head's distribution (same sampling settings)
          qv.clear();
          for (int j = 0; j < nd; ++j) {
            id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
            begin(cb);
            if (j == 0) encode_mtp(pend, pos + fed - pend, hkeep, 0, mtp_tok, 0, true, mtp_tok, SCRATCH, true, 0);
            else encode_mtp(1, pos + fed + j - 1, H, (size_t)(j == 1 ? pend - 1 : 0) * HCD * 2, tok_in, 4 * j, true,
                            mtp_tok, SCRATCH, true, j);
            end();
            [cb commit];
            wait(cb, "draft");
            gs.gpu_draft_s += cb.GPUEndTime - cb.GPUStartTime;
            Dist q = dist((const float*)mtp_logits.contents + (size_t)j * VOCAB, sp_);
            ti[1 + j] = draw(q, rng);
            qv.push_back(dense(q));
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
      if (has_mtp) { begin(cb); copy_buf(H, 0, hkeep, 0, (size_t)(1 + nd) * HCD * 2); end(); }
      [cb commit];
      wait(cb, "verify");
      if (cbd) { wait(cbd, "draft"); gs.gpu_draft_s += cbd.GPUEndTime - cbd.GPUStartTime; }
      const double gv = cb.GPUEndTime - cb.GPUStartTime;
      gs.gpu_verify_s += gv; gs.gpu_verify_at[1 + nd] += gv; gs.verify_n[1 + nd]++;
      ++gs.passes;
      const int* am = (const int*)amax.contents + 8;
      int n = 0, next = -1;
      if (greedy) {
        while (n < nd && am[n] == ti[1 + n]) ++n;
        next = am[n];
      } else {
        for (; n < nd; ++n) {
          int repl;
          if (!spec_accept(dist(lg + (size_t)n * VOCAB, sp_), qv[n], ti[1 + n], rng, &repl)) { next = repl; break; }
        }
        if (next < 0) next = draw(dist(lg + (size_t)nd * VOCAB, sp_), rng);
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
        nextlog.assign(lg + (size_t)(m - 1) * VOCAB, lg + (size_t)m * VOCAB);
        if (has_mtp && feed_final && m > 1) {  // enter all but the last fed row, which waits for the next token
          for (int r = 0; r < m - 1; ++r) pt[r] = ptok[r];
          id<MTLCommandBuffer> cb2 = [queue commandBufferWithUnretainedReferences];
          begin(cb2);
          encode_mtp(m - 1, pos + fed - m, hkeep, 0, mtp_tok, 0);
          copy_buf(hkeep, (size_t)(m - 1) * HCD * 2, hkeep, 0, HCD * 2);
          end();
          [cb2 commit];
          wait(cb2, "mtp");
          pend = 1;
        }
        break;
      }
      out.push_back(next);
      if (!use_mtp) h.push_back(next);
      if (has_mtp) ptok.push_back(next);
      gs.tok_t.push_back(tnow);
      if (stream_out(out, stop_at)) maxn = (int)out.size();
    }
    if (has_mtp) mtp_pend = pend;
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
// token ids separated by whitespace and/or commas; every id must be in [0, VOCAB) and the whole file must parse
static std::vector<int> read_ids(const std::string& path) {
  FILE* f = fopen(path.c_str(), "r");
  if (!f) die("cannot open %s", path.c_str());
  std::vector<int> v; long long x; int r;
  while ((r = fscanf(f, " %lld", &x)) == 1) {
    if (x < 0 || x >= VOCAB) die("%s: token id %lld at index %zu is outside [0, %d)", path.c_str(), x, v.size(), VOCAB);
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
  static const char* keys[] = {"QW_GUSG", "QW_MDSG", "QW_HSPLIT", "QW_DX", "QW_KS", "QW_CMAX", "QW_PMIN",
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

static int serve_main(int argc, char** argv) {
  std::string model, mtpw, tune;
  int nsg = 0, ctx = 0, kv = 16;
  bool nonax = false;
  for (int i = 2; i < argc; ++i) {
    std::string a = argv[i];
    auto nx = [&]() { if (i + 1 >= argc) die("missing value for %s", a.c_str()); return std::string(argv[++i]); };
    if (a == "--model") model = nx();
    else if (a == "--ctx") { std::string v = nx(); ctx = v == "auto" ? 0 : atoi(v.c_str()); }
    else if (a == "--nsg") nsg = atoi(nx().c_str());
    else if (a == "--kv") kv = atoi(nx().c_str());
    else if (a == "--mtp-weights") mtpw = nx();
    else if (a == "--no-nax") nonax = true;
    else if (a == "--tune") tune = nx();
    else die("unknown arg %s", a.c_str());
  }
  if (model.empty()) die("usage: eryth serve --model DIR [--ctx N|auto] [--nsg N] [--kv 8|16] [--mtp-weights FILE] [--no-nax] [--tune FILE|off]");
  apply_tune(tune, nsg);  // before Engine: its knobs are read from the environment when it is constructed
  Engine e;
  e.kvbits = kv;
  e.mtp_path = mtpw;
  if (nonax) e.nax_req = 0;
  e.init(model, nsg, ctx);
  double tw = now_s();
  page_in(e);
  fprintf(stderr, "[eryth] weights paged in %.2fs; serving (ctx %d)\n", now_s() - tw, e.maxctx);
  std::string mname = model;
  while (!mname.empty() && mname.back() == '/') mname.pop_back();
  {
    // hf snapshot dirs: report the repo name
    size_t p = mname.find("models--");
    if (p != std::string::npos) { mname = mname.substr(p + 8); mname = mname.substr(0, mname.find('/')); }
    else mname = mname.substr(mname.find_last_of('/') + 1);
    for (size_t i = 0; i + 1 < mname.size(); ++i) if (mname[i] == '-' && mname[i + 1] == '-') { mname.replace(i, 2, "/"); }
  }
  std::string line;
  while (std::getline(std::cin, line)) {
    if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
    std::string reply, cmd_done;
    double t0 = now_s();
    @autoreleasepool {
      JP jp{line.data(), line.data() + line.size()};
      JV r = jp.doc();
      std::string bad = jp.bad || r.t != JV::OBJ ? "malformed JSON request" : "";  // first request error
      e.evicted.clear();
      const JV* cmdv = r.get("cmd");
      std::string cmd = bad.empty() && cmdv && cmdv->t == JV::STR ? cmdv->s : "";
      auto num = [&](const char* k, double d) { const JV* v = r.get(k); return v && v->t == JV::NUM ? v->n : d; };
      // an integer field in [lo, hi] (absent or null: d); anything else is a request error
      auto inum = [&](const char* k, long long d, long long lo, long long hi) {
        const JV* v = r.get(k);
        long long x;
        if (!v || v->t == JV::NUL) return d;
        if (v->is_int(lo, hi, &x)) return x;
        if (bad.empty()) bad = std::string(k) + " must be an integer in [" + std::to_string(lo) + ", " + std::to_string(hi) + "]";
        return d;
      };
      auto ints = [&](const char* k) {
        std::vector<int> v;
        const JV* a = r.get(k);
        if (!a || a->t == JV::NUL) return v;
        long long x;
        if (a->t == JV::ARR)
          for (auto& y : a->a) {
            if (!y.is_int(INT32_MIN, INT32_MAX, &x)) break;
            v.push_back((int)x);
          }
        if (a->t != JV::ARR || v.size() != a->a.size()) {
          if (bad.empty()) bad = std::string(k) + " must be an array of integers";
          v.clear();
        }
        return v;
      };
      auto str = [&](const char* k) { const JV* v = r.get(k); return v && v->t == JV::STR ? v->s : std::string(); };
      char buf[512];
      if (!bad.empty()) {
        reply = "{\"ok\": false, \"error\": " + jstr(bad) + "}";
      } else if (cmd == "info") {
        std::string sn = "[";
        for (size_t i = 0; i < e.snaps.size(); ++i) { if (i) sn += ","; sn += jstr(e.snaps[i].name); }
        sn += "]";
        snprintf(buf, sizeof(buf), "{\"ok\": true, \"model\": %s, \"bits\": %d, \"vocab\": %d, \"ctx\": %d, \"n_tokens\": %d, "
                 "\"kv_bits\": %d, \"bk_bits\": %d, \"kv_bytes_per_token\": %zu, \"nax\": %s, \"mtp\": %s, "
                 "\"protocol\": 1, \"stream\": true, \"gpu_alloc_bytes\": %zu, \"snapshot_budget_bytes\": %zu, \"snapshots\": ",
                 jstr(mname).c_str(), e.bits, VOCAB, e.maxctx, e.n_tokens, e.kvbits, e.bk8 ? 8 : 16, e.kv_bytes_per_token(),
                 e.nax ? "true" : "false", e.has_mtp ? "true" : "false", (size_t)e.dev.currentAllocatedSize, e.snap_budget());
        reply = buf + sn + "}";
      } else if (cmd == "reset") {
        e.flush_commit();
        e.reset();
        reply = "{\"ok\": true, \"n_tokens\": 0}";
      } else if (cmd == "prefill") {
        std::vector<int> ids = ints("ids");
        bool oor = false;
        for (int x : ids) if (x < 0 || x >= VOCAB) oor = true;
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
          snprintf(buf, sizeof(buf), "{\"ok\": true, \"n_tokens\": %d, \"prompt_n\": %zu, \"prompt_ms\": %.3f, \"prompt_tps\": %.2f}",
                   e.n_tokens, ids.size(), ms, ms > 0 ? ids.size() / (ms / 1e3) : 0.0);
          reply = buf;
        }
      } else if (cmd == "generate") {
        if (e.n_tokens == 0) reply = "{\"ok\": false, \"error\": \"empty state: prefill first\"}";
        else {
          Engine::SampleP p;
          p.temperature = (float)num("temperature", 0); p.top_p = (float)num("top_p", 1);
          p.min_p = (float)num("min_p", 0);
          // "stream": true -> one {"event": "token", "ids": [...]} line per batch of decoded tokens (docs/protocol.md). A line
          // arriving on stdin meanwhile (the server's cancel) stops generation at the next token; it is then read and
          // answered as a command of its own.
          e.streamed = 0;
          e.on_tokens = nullptr;
          if (const JV* stv = r.get("stream"); stv && stv->t == JV::BOOL && stv->n != 0)
            e.on_tokens = [](const int* ids, int n) {
              std::string ev = "{\"event\": \"token\", \"ids\": " + jints(std::vector<int>(ids, ids + n)) + "}\n";
              fputs(ev.c_str(), stdout);
              fflush(stdout);
              struct pollfd pfd = {0, POLLIN, 0};
              return poll(&pfd, 1, 0) > 0;
            };
          // seed: an exact integer (absent or null: random)
          const long long sd = inum("seed", -1, 0, INT64_MAX);
          p.seed = sd >= 0 ? (uint64_t)sd : (uint64_t)std::random_device{}();
          int maxn = (int)inum("max_tokens", 256, 0, INT32_MAX);
          bool hit = false;
          int spec = (int)inum("spec", 0, 0, 3), mtp = (int)inum("mtp", 0, 0, 3);
          p.top_k = (int)inum("top_k", 0, 0, INT32_MAX);
          std::vector<int> stop_ids = ints("stop_ids");
          if (!(p.temperature >= 0.f) || !(p.top_p > 0.f && p.top_p <= 1.f) || !(p.min_p >= 0.f && p.min_p <= 1.f)) {
            if (bad.empty()) bad = "temperature must be >= 0, top_p in (0, 1], min_p in [0, 1]";
          }
          if (!bad.empty()) {
            e.on_tokens = nullptr;
            reply = "{\"ok\": false, \"error\": " + jstr(bad) + "}";
          } else if (mtp > 0 && !e.has_mtp) {
            reply = "{\"ok\": false, \"error\": \"mtp needs an MTP head: start the engine with --mtp-weights FILE\"}";
          } else {
            std::vector<int> out = e.live_generate(maxn, p, stop_ids, hit, spec, mtp);
            double ms = (now_s() - t0) * 1e3;
            const Engine::GenStats& g = e.gs;
            snprintf(buf, sizeof(buf), ", \"finish\": \"%s\", \"predicted_n\": %zu, \"predicted_ms\": %.3f, \"predicted_tps\": %.2f, "
                     "\"n_tokens\": %d, \"spec_drafted\": %d, \"spec_accepted\": %d, \"passes\": %d, \"gpu_draft_ms\": %.3f, "
                     "\"gpu_verify_ms\": %.3f", hit ? "stop" : "length", out.size(), ms, ms > 0 ? out.size() / (ms / 1e3) : 0.0,
                     e.n_tokens, g.drafted, g.accepted, g.passes, g.gpu_draft_s * 1e3, g.gpu_verify_s * 1e3);
            std::vector<int> dat(g.drafted_at, g.drafted_at + 3), aat(g.accepted_at, g.accepted_at + 3);
            reply = "{\"ok\": true, \"ids\": " + jints(out) + buf + ", \"drafted_at\": " + jints(dat) +
                    ", \"accepted_at\": " + jints(aat) + "}";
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
        int k = (int)num("k", 5);
        if (e.nextlog.empty()) reply = "{\"ok\": false, \"error\": \"empty state\"}";
        else {
          const float* lg = e.nextlog.data();
          std::vector<int> idx(VOCAB);
          for (int i = 0; i < VOCAB; ++i) idx[i] = i;
          k = std::max(1, std::min(k, VOCAB));
          std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) { return lg[a] > lg[b] || (lg[a] == lg[b] && a < b); });
          double m = lg[idx[0]], s = 0;
          for (int i = 0; i < VOCAB; ++i) s += exp(lg[i] - m);
          double lse = m + log(s);
          std::string ids = "[", vals = "[";
          for (int i = 0; i < k; ++i) {
            if (i) { ids += ","; vals += ","; }
            ids += std::to_string(idx[i]);
            snprintf(buf, sizeof(buf), "%.6f", lg[idx[i]] - lse); vals += buf;
          }
          const std::string path = str("dump");
          bool wrote = true;
          if (!path.empty()) {
            FILE* f = fopen(path.c_str(), "wb");
            wrote = f && fwrite(lg, 4, VOCAB, f) == (size_t)VOCAB;
            if (f && fclose(f) != 0) wrote = false;
          }
          if (!wrote) reply = "{\"ok\": false, \"error\": " + jstr("cannot write logits to " + path) + "}";
          else reply = "{\"ok\": true, \"ids\": " + ids + "], \"logprobs\": " + vals + "]}";
        }
      } else {
        reply = "{\"ok\": false, \"error\": " + jstr("unknown cmd '" + cmd + "'") + "}";
      }
      cmd_done = cmd;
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
  std::mt19937_64 g(12345);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<float> lp(VOCAB), lq(VOCAB);
  for (int i = 0; i < VOCAB; ++i) { lp[i] = -20.f; lq[i] = -20.f; }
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
    Engine::Dist P = Engine::dist(lp.data(), cs.p), Q = Engine::dist(lq.data(), cs.q);
    std::vector<double> pv = Engine::dense(P), qv = Engine::dense(Q);
    double overlap = 0;
    for (int i = 0; i < VOCAB; ++i) overlap += std::min(pv[i], qv[i]);
    std::vector<int> cnt(VOCAB, 0);
    int acc = 0;
    for (int n = 0; n < N; ++n) {
      int d = Engine::draw(Q, g), r = -1;
      if (Engine::spec_accept(P, qv, d, g, &r)) { ++acc; ++cnt[d]; } else ++cnt[r];
    }
    double tv = 0, tv_base = 0;
    std::vector<int> base(VOCAB, 0);
    for (int n = 0; n < N; ++n) ++base[Engine::draw(P, g)];
    for (int i = 0; i < VOCAB; ++i) { tv += fabs(cnt[i] / (double)N - pv[i]); tv_base += fabs(base[i] / (double)N - pv[i]); }
    tv /= 2; tv_base /= 2;
    double ar = acc / (double)N;
    bool ok = tv < 2.5 * tv_base + 1e-3 && fabs(ar - overlap) < 0.003;
    fail += !ok;
    printf("%s %-36s p support %zu, q support %zu: TV(out, p) %.5f (plain draws from p: %.5f), accept %.4f "
           "(expected %.4f)\n", ok ? "PASS" : "FAIL", cs.name, P.idx.size(), Q.idx.size(), tv, tv_base, ar, overlap);
  }
  return fail ? 1 : 0;
}

// KV8 indexer block keys (no model): q8_0 rows of IHD int8 + IHD/32 halves = 136 bytes, so every odd block starts 8
// bytes off a 16-byte boundary. idx_score (decode _1 and prefill _8) over random blocks must equal a scalar CPU
// dequantization for odd and even blocks alike.
static int selftest_bk8() {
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
    const size_t BKR = IHD + IHD / 16;
    std::mt19937 g(7);
    std::uniform_int_distribution<int> qd(-127, 127);
    std::uniform_real_distribution<float> ud(-1.f, 1.f);
    std::vector<uint8_t> bk(NB * BKR);
    for (int b = 0; b < NB; ++b) {
      for (int i = 0; i < IHD; ++i) bk[b * BKR + i] = (uint8_t)(int8_t)qd(g);
      for (int s = 0; s < IHD / 32; ++s) { __fp16 h = (__fp16)(0.001f + 0.02f * (ud(g) + 1.f)); memcpy(&bk[b * BKR + IHD + 2 * s], &h, 2); }
    }
    std::vector<uint16_t> iq(IH * IHD);
    std::vector<float> qf(IH * IHD);
    for (int i = 0; i < IH * IHD; ++i) {
      float x = ud(g); uint32_t u; memcpy(&u, &x, 4); u &= 0xffff0000u; memcpy(&qf[i], &u, 4); iq[i] = (uint16_t)(u >> 16);
    }
    id<MTLBuffer> bIQ = [dev newBufferWithBytes:iq.data() length:iq.size() * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bBK = [dev newBufferWithBytes:bk.data() length:bk.size() options:MTLResourceStorageModeShared];
    id<MTLBuffer> bS = [dev newBufferWithLength:NB * 4 options:MTLResourceStorageModeShared];
    StepP p{NB * CR - 1, 1, 0, 0, NSLOT, 0, NB * CR, 0, 0, NTMAX};  // the token right after block NB-1 completed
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
          for (int gq = 0; gq < IHD / 32; ++gq) {
            __fp16 sc; memcpy(&sc, &bk[b * BKR + IHD + 2 * gq], 2);
            double ag = 0;
            for (int i = 0; i < 32; ++i) ag += (double)qf[h * IHD + gq * 32 + i] * (int8_t)bk[b * BKR + gq * 32 + i];
            a[h] += ag * (double)(float)sc;
          }
        double ref = 0;
        for (int h = 0; h < IH; ++h) ref += std::max(a[h], 0.0);
        ref /= sqrt((double)IHD);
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
  if (argc > 1 && std::string(argv[1]) == "chip") { printf("%s\n", chip_json(chip_info()).c_str()); return 0; }
  if (argc > 1 && std::string(argv[1]) == "tune") return tune_main(argc, argv);
  @autoreleasepool {
    std::string model, ids_path, out_path, dump_logits, dump_layers;
    int probe = -1;
    std::string draft_test, ref_tokens, results_path, tag;  // "FILE" (drafts are the true tokens) or "FILE:wrong" (drafts always wrong)
    std::string mtpw, tune;
    int gen = 128, spec = 0, nsg = 0, ctx = 32768, warmup = 1024, kv = 16, mtpk = 0;
    bool bw = false, quiet = false, prof = false, nonax = false;
    for (int i = 1; i < argc; ++i) {
      std::string a = argv[i];
      auto nx = [&]() { if (i + 1 >= argc) die("missing value for %s", a.c_str()); return std::string(argv[++i]); };
      if (a == "--model") model = nx();
      else if (a == "--ids") ids_path = nx();
      else if (a == "--gen") gen = atoi(nx().c_str());
      else if (a == "--spec") spec = atoi(nx().c_str());
      else if (a == "--mtp") mtpk = atoi(nx().c_str());
      else if (a == "--mtp-weights") mtpw = nx();
      else if (a == "--draft-test") draft_test = nx();
      else if (a == "--ref-tokens") ref_tokens = nx();
      else if (a == "--results") results_path = nx();
      else if (a == "--tag") tag = nx();
      else if (a == "--nsg") nsg = atoi(nx().c_str());
      else if (a == "--ctx") { std::string v = nx(); ctx = v == "auto" ? 0 : atoi(v.c_str()); if (ctx < 0 || (ctx == 0 && v != "auto")) die("--ctx must be a positive integer or auto"); }
      else if (a == "--kv") kv = atoi(nx().c_str());
      else if (a == "--out") out_path = nx();
      else if (a == "--dump-logits") dump_logits = nx();
      else if (a == "--dump-layers") dump_layers = nx();
      else if (a == "--probe") probe = atoi(nx().c_str());
      else if (a == "--bw") bw = true;
      else if (a == "--quiet") quiet = true;
      else if (a == "--warmup") warmup = atoi(nx().c_str());
      else if (a == "--profile") prof = true;
      else if (a == "--no-nax") nonax = true;
      else if (a == "--tune") tune = nx();
      else die("unknown arg %s", a.c_str());
    }
    if (model.empty()) die("usage: eryth --model DIR --ids FILE [--gen N] [--spec K] [--mtp K --mtp-weights FILE] [--ctx N]\n"
                           "  [--nsg N] [--kv 8|16] [--out FILE] [--dump-logits FILE] [--dump-layers FILE] [--bw] [--no-nax] [--tune FILE|off]\n"
                           "  eryth serve ... | eryth chip | eryth tune --model DIR [autotune.py args]");
    if (mtpk > 0 && mtpw.empty()) die("--mtp K needs --mtp-weights FILE (tools/mtp_extract.py)");
    if (mtpk > 3) die("--mtp max 3 (verify passes of up to 4 tokens)");
    if (mtpk > 0 && spec > 0) die("--mtp and --spec are exclusive");
    if (gen < 1) die("--gen must be >= 1 (it counts the first token, which comes from the prefill)");
    if (spec < 0 || mtpk < 0) die("--spec and --mtp must be >= 0");
    apply_tune(tune, nsg);  // before Engine: its knobs are read from the environment when it is constructed
    Engine e;
    e.kvbits = kv;
    e.mtp_path = mtpw;
    if (nonax) e.nax_req = 0;
    e.init(model, nsg, ctx);
    if (bw) { bw_test(e); if (ids_path.empty()) return 0; }
    std::vector<int> prompt = read_ids(ids_path);
    if ((long)prompt.size() + gen + 8 > e.maxctx) die("prompt %zu + gen %d exceeds the context %d", prompt.size(), gen, e.maxctx);
    if (spec > 3) die("--spec max 3 (verify passes of up to 4 tokens)");
    const std::vector<int> eos = {248046, 248044};
    auto is_eos = [&](int t) { return std::find(eos.begin(), eos.end(), t) != eos.end(); };
    FILE* fl = dump_logits.empty() ? nullptr : fopen(dump_logits.c_str(), "w");
    auto log_top = [&](int step, int t) {
      if (!fl) return;
      const float* lg = (const float*)e.logits.contents + (size_t)t * VOCAB;
      std::vector<int> idx(VOCAB);
      for (int i = 0; i < VOCAB; ++i) idx[i] = i;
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
      e.probebuf = [e.dev newBufferWithLength:(size_t)3 * e.probe_cap * HCD * 2 options:MTLResourceStorageModeShared];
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
    int first = e.prefill(prompt, 0, fl != nullptr || mtpk > 0);
    double t1 = now_s();
    e.dump_layers = false;
    if (!dump_layers.empty()) {
      FILE* f = fopen(dump_layers.c_str(), "wb");
      fwrite(e.dumpbuf.contents, 2, (size_t)NLAYER * HCD, f);
      fclose(f);
    }
    if (probe >= 0) {
      std::string pp = out_path.empty() ? "probe.bin" : out_path + ".probe";
      FILE* f = fopen(pp.c_str(), "wb");
      fwrite(e.probebuf.contents, 2, (size_t)3 * e.probe_cap * HCD, f);
      fclose(f);
      e.probe_layer = -1;
    }
    fprintf(stderr, "[eryth] prefill %zu tokens in %.3fs (%.1f tok/s)\n", prompt.size(), t1 - t0, prompt.size() / (t1 - t0));
    log_top(0, e.last_c - 1);
    if (prof) {  // timing only: these passes clobber pending state, so stop afterwards
      e.pending_commit = 0;
      int pn = getenv("QW_PROFN") ? atoi(getenv("QW_PROFN")) : 2;  // nt=1 profile passes (the first is a warm-up)
      for (int k = 0; k < pn; ++k) e.profile_pass(1, (int)prompt.size());
      if (!getenv("QW_PROFN")) for (int k = 2; k <= 4; ++k) e.profile_pass(k, (int)prompt.size());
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
    if (mtpk > 0) {
      // MTP drafts on the live-state path (the serve-mode loop), without feeding the final token
      e.n_tokens = (int)prompt.size(); e.live_toks = prompt;
      const float* lg = (const float*)e.logits.contents + (size_t)(e.last_c - 1) * VOCAB;
      e.nextlog.assign(lg, lg + VOCAB);
      bool hit = false;
      out = e.live_generate(gen, Engine::SampleP(), eos, hit, 0, mtpk, false);
      if (out.empty() || out[0] != first) die("MTP path: first token %d != %d", out.empty() ? -1 : out[0], first);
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
        [cb waitUntilCompleted];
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
            truth = read_ids(f);
          }
          nd = 0;
          for (int i = 0; i < kmax && out.size() + i < truth.size(); ++i) dr[nd++] = (truth[out.size() + i] + (wrong ? 1 : 0)) % VOCAB;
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
        [cb commit]; [cb waitUntilCompleted];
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
      std::vector<int> r = read_ids(ref_tokens);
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
      snprintf(kb, sizeof(kb), ", \"tune\": %s, \"knobs\": {\"nsg\": %d, \"gusg\": %d, \"mdsg\": %d, \"hsplit\": %d, \"dx\": %d, "
               "\"ks\": %d, \"cmax\": %d, \"pmin\": %d, \"qbk\": %d, \"nbk\": %d, \"bm32\": %s, \"nosplitk\": %s, \"bmg64\": %s}}",
               jstr(g_tune).c_str(), e.nsg, e.gusg, e.mdsg, e.hsplit, e.dx, e.kspl, e.CMAX, e.PMIN, e.qbk, e.nbk,
               jstr(ev("QW_BM32")).c_str(), jstr(ev("QW_NOSPLITK")).c_str(), jstr(ev("QW_BMG64")).c_str());
      srow = srow.substr(0, srow.size() - 1) + kb;
    }
    if (mtpk > 0) {  // MTP: acceptance by draft position, GPU time per round (draft passes, verify pass by size)
      const Engine::GenStats& g = e.gs;
      int rounds = 0;
      for (int k = 1; k <= NTMAX; ++k) rounds += g.verify_n[k];
      std::string da = "[", aa = "[", vn = "[", vm = "[";
      for (int k = 0; k < mtpk; ++k) {
        if (k) { da += ", "; aa += ", "; }
        da += std::to_string(g.drafted_at[k]); aa += std::to_string(g.accepted_at[k]);
      }
      for (int k = 1; k <= mtpk + 1; ++k) {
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
    }
    printf("%s\n", srow.c_str());
    if (results_path.empty()) {
      char exe[4096]; uint32_t sz = sizeof(exe);
      if (_NSGetExecutablePath(exe, &sz) == 0) {
        std::string d = exe;
        d = d.substr(0, d.find_last_of('/'));       // build/
        results_path = d.substr(0, d.find_last_of('/')) + "/results.jsonl";
      }
    }
    if (results_path != "-") {
      FILE* rf = fopen(results_path.c_str(), "a");
      if (rf) { fprintf(rf, "%s\n", srow.c_str()); fclose(rf); }
      else fprintf(stderr, "[eryth] cannot append to %s\n", results_path.c_str());
    }
    return 0;
  }
}
