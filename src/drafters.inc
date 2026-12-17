// Drafter weights: where eryth finds them without flags, and `eryth drafters`, which makes them (included by engine.mm).
//
// Fast exact decoding (the default) drafts with the model's MTP head or the DFlash 2 drafter and keeps exactly the
// tokens plain greedy decoding would produce. Neither ships with the mlx-community conversions, and we do not
// redistribute them: `eryth drafters --model DIR` builds them on the user's Mac from the upstream repos.
//   - MTP head: the mtp.* tensors of Qwen/Qwen4-35B-A3B (bf16, pinned revision), read with HTTP range requests (1.7 GB,
//     not the shards that hold them) and quantized to the model's bits as tools/mtp_extract.py does (MLX affine, group
//     64); the result is checked against the SHA-256 of that tool's output tensors before it gets its final name.
//   - DFlash 2 drafter (--with-dflash): RadixArk/Qwen4-35B-A3B-Dflash2 at the pinned revision, each file checked by
//     size and SHA-256.
// Lookup (--mtp-weights / --dflash on the command line always win): the model dir's subdirectories, then the cache
// dir ($ERYTH_CACHE, else ~/.cache/eryth) and its subdirectories. An MTP head is a .safetensors file whose header has
// mtp.fc_embedding.weight and whose metadata gives the model's bits; a DFlash drafter is a dir with model.safetensors
// and a config.json that has dflash_config. `eryth drafters` writes <cache>/mtp/qwen4-35b-a3b-mtp-<bits>bit.safetensors
// and <cache>/dflash2/ (the layout of the presets' pull-drafters).

#include <CommonCrypto/CommonDigest.h>

static const char* kMtpRepo = "Qwen/Qwen4-35B-A3B";
static const char* kMtpRev = "c93e56b88723044caa5fb44d752795e41f7a0cc8";
// SHA-256 over the tensors (name, dtype, shape, bytes; sorted by name) of tools/mtp_extract.py's output at kMtpRev
static const char* kMtpSha4 = "d7d98825c26e0b56d9c3a579b7d6d3258e1c49389baf3e900a873fdf513c0d00";
static const char* kMtpSha8 = "0674adc5eae53f61f7ccc5f7c63245629d1bc62791968c79e7d7aa8f9edc3afb";
static const char* kDfRepo = "RadixArk/Qwen4-35B-A3B-Dflash2";
static const char* kDfRev = "162f0a55c9d0649a91eaf7d4514df15f6c5c95c8";
struct DfFile { const char* name; long long bytes; const char* sha; };
static const DfFile kDfFiles[] = {
    {"LICENSE", 11539, "233865af62bb52d7674c43c1478f1744c9022aee9561085296fdfbc7d1b384ea"},
    {"config.json", 2072, "62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f"},
    {"model.safetensors", 790326352, "50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d"},
};

static bool file_exists(const std::string& p) { struct stat sb; return stat(p.c_str(), &sb) == 0 && S_ISREG(sb.st_mode); }
static bool has_suffix(const std::string& s, const char* e) { size_t n = strlen(e); return s.size() >= n && !s.compare(s.size() - n, n, e); }

static std::string drafter_cache() {
  if (const char* d = getenv("ERYTH_CACHE")) return d;
  const char* h = getenv("HOME");
  return std::string(h ? h : ".") + "/.cache/eryth";
}

static std::string read_file(const std::string& p, size_t cap = 1 << 26) {
  std::string s;
  if (FILE* f = fopen(p.c_str(), "rb")) {
    char b[65536]; size_t n;
    while (s.size() < cap && (n = fread(b, 1, sizeof b, f)) > 0) s.append(b, n);
    fclose(f);
  }
  return s;
}
static bool json_obj(const std::string& s, JV& v) {
  if (s.empty()) return false;
  JP jp{s.data(), s.data() + s.size()};
  v = jp.doc();
  return !jp.bad && v.t == JV::OBJ;
}
static JV json_of(const std::string& s, const std::string& what) {
  JV v;
  if (!json_obj(s, v)) die("%s: not a JSON object", what.c_str());
  return v;
}
// a safetensors header (bounded), or false
static bool st_head(const std::string& p, JV& h) {
  FILE* f = fopen(p.c_str(), "rb");
  if (!f) return false;
  uint64_t n = 0;
  std::string b;
  if (fread(&n, 8, 1, f) == 1 && n > 2 && n < (64u << 20)) { b.resize(n); if (fread(&b[0], 1, n, f) != n) b.clear(); }
  fclose(f);
  return json_obj(b, h);
}
static int model_bits(const std::string& model, bool must = true) {
  JV c;
  if (!json_obj(read_file(model + "/config.json"), c)) { if (must) die("%s/config.json: not found or not JSON (is --model a snapshot dir?)", model.c_str()); return 0; }
  const JV* q = c.get("quantization");
  if (!q) q = c.get("quantization_config");
  const JV* b = q ? q->get("bits") : nullptr;
  if (!b || b->t != JV::NUM || (b->n != 4 && b->n != 8)) { if (must) die("%s/config.json: no 4- or 8-bit MLX quantization", model.c_str()); return 0; }
  return (int)b->n;
}
static std::vector<std::string> list_dir(const std::string& d) {  // full paths, sorted; no dot entries
  std::vector<std::string> v;
  if (DIR* dp = opendir(d.c_str())) {
    while (dirent* e = readdir(dp)) if (e->d_name[0] != '.') v.push_back(d + "/" + e->d_name);
    closedir(dp);
  }
  std::sort(v.begin(), v.end());
  return v;
}
static bool is_dir(const std::string& p) { struct stat sb; return stat(p.c_str(), &sb) == 0 && S_ISDIR(sb.st_mode); }
static bool is_mtp_head(const std::string& f, int bits) {
  JV h;
  if (!has_suffix(f, ".safetensors") || !st_head(f, h) || !h.get("mtp.fc_embedding.weight")) return false;
  const JV* m = h.get("__metadata__");
  const JV* b = m ? m->get("bits") : nullptr;
  return b && b->t == JV::STR && atoi(b->s.c_str()) == bits;
}
static bool is_dflash_dir(const std::string& d) {
  JV c, h;
  return json_obj(read_file(d + "/config.json"), c) && c.get("dflash_config") && st_head(d + "/model.safetensors", h);
}

struct DrafterPaths { std::string mtp, dflash; };
static DrafterPaths find_drafters(const std::string& model) {
  DrafterPaths d;
  const int bits = model_bits(model, false);
  std::vector<std::string> dirs;
  for (auto& f : list_dir(model)) if (is_dir(f)) dirs.push_back(f);
  const std::string c = drafter_cache();
  dirs.push_back(c);
  for (auto& f : list_dir(c)) if (is_dir(f)) dirs.push_back(f);
  for (auto& dd : dirs) {
    if (d.dflash.empty() && is_dflash_dir(dd)) d.dflash = dd;
    if (d.mtp.empty() && bits)
      for (auto& f : list_dir(dd)) if (is_mtp_head(f, bits)) { d.mtp = f; break; }
  }
  return d;
}

// one line, once per process, when fast exact decoding has nothing to draft with
static void drafter_hint() {
  static bool said = false;
  if (said) return;
  said = true;
  fprintf(stderr, "eryth: no drafter weights found; `eryth drafters --model DIR` makes decoding ~20%% faster with "
                  "identical output\n");
}

// ------------------------------------------------------------------ eryth drafters
static std::string hf_token() {
  if (const char* t = getenv("HF_TOKEN")) return t;
  const char* h = getenv("HOME");
  std::string p = std::string(h ? h : ".") + "/.cache/huggingface/token", s;
  if (FILE* f = fopen(p.c_str(), "r")) {
    char b[512]; size_t n = fread(b, 1, sizeof b, f); fclose(f);
    s.assign(b, n);
    while (!s.empty() && isspace((unsigned char)s.back())) s.pop_back();
  }
  return s;
}

// GET url (bytes [a, b) when b > a) into memory; retries transient failures
// a token Hugging Face refuses (401) is dropped for the rest of the run: the repos are public
static std::string g_hf_tok = hf_token();
static std::string http_get(const std::string& url, long long a = 0, long long b = 0) {
  for (int attempt = 0;; ++attempt) {
    const std::string tok = g_hf_tok;
    NSMutableURLRequest* rq = [NSMutableURLRequest requestWithURL:[NSURL URLWithString:@(url.c_str())]];
    rq.timeoutInterval = 600;
    [rq setValue:@"eryth-drafters" forHTTPHeaderField:@"User-Agent"];
    if (!tok.empty()) [rq setValue:[NSString stringWithFormat:@"Bearer %s", tok.c_str()] forHTTPHeaderField:@"Authorization"];
    if (b > a) [rq setValue:[NSString stringWithFormat:@"bytes=%lld-%lld", a, b - 1] forHTTPHeaderField:@"Range"];
    __block NSData* data = nil;
    __block long code = 0;
    __block std::string err;
    dispatch_semaphore_t sem = dispatch_semaphore_create(0);
    [[[NSURLSession sharedSession] dataTaskWithRequest:rq completionHandler:^(NSData* d, NSURLResponse* r, NSError* e) {
      data = d;
      code = [r isKindOfClass:[NSHTTPURLResponse class]] ? (long)((NSHTTPURLResponse*)r).statusCode : 0;
      if (e) err = e.localizedDescription.UTF8String;
      dispatch_semaphore_signal(sem);
    }] resume];
    dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
    const long want = b > a ? 206 : 200;
    if (err.empty() && code == want && data && (b <= a || (long long)data.length == b - a))
      return std::string((const char*)data.bytes, data.length);
    if (code == 401 && !tok.empty()) {
      fprintf(stderr, "[eryth drafters] Hugging Face refused the token (HTTP 401); continuing without it\n");
      g_hf_tok.clear();
      continue;
    }
    if (code == 401 || code == 403 || code == 404 || attempt >= 5)
      die("download failed: %s: %s", url.c_str(), err.empty() ? ("HTTP " + std::to_string(code)).c_str() : err.c_str());
    fprintf(stderr, "[eryth drafters] retry %d: %s (%s)\n", attempt + 1, url.c_str(),
            err.empty() ? ("HTTP " + std::to_string(code)).c_str() : err.c_str());
    sleep(2 * (attempt + 1));
  }
}


static uint16_t f2bf(float f) {  // round to nearest even, as a bf16 cast
  uint32_t u; memcpy(&u, &f, 4);
  if ((u & 0x7fffffff) > 0x7f800000) return (uint16_t)((u >> 16) | 0x40);
  return (uint16_t)((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}
static float bf2f(uint16_t h) { uint32_t u = (uint32_t)h << 16; float f; memcpy(&f, &u, 4); return f; }

// MLX affine quantization of rows of K bf16 values (group 64), as mx.quantize: per group the edge with the larger
// magnitude maps exactly to an integer level; weights packed little-end-first into uint32, scales and biases bf16
struct QOut { std::vector<uint32_t> w; std::vector<uint16_t> s, b; };
static void quantize_rows(const uint16_t* x, size_t rows, size_t K, int bits, QOut& q) {
  const int G = 64, per = 32 / bits;
  const float nb = (float)((1 << bits) - 1), eps = 1e-7f;
  const size_t o = q.w.size(), og = q.s.size();
  q.w.resize(o + rows * K / per);
  q.s.resize(og + rows * K / G); q.b.resize(og + rows * K / G);
  for (size_t g = 0; g < rows * K / G; ++g) {
    const uint16_t* p = x + g * G;
    float mn = INFINITY, mx = -INFINITY;
    for (int i = 0; i < G; ++i) { float v = bf2f(p[i]); mn = std::min(mn, v); mx = std::max(mx, v); }
    float scale = std::max((mx - mn) / nb, eps);
    const bool side = std::fabs(mn) > std::fabs(mx);
    scale = side ? scale : -scale;
    const float edge = side ? mn : mx, q0 = std::rint(edge / scale);
    const bool zero = q0 == 0.f;
    scale = zero ? scale : edge / q0;
    const float bias = zero ? 0.f : edge;
    q.s[og + g] = f2bf(scale); q.b[og + g] = f2bf(bias);
    for (int i = 0; i < G; i += per) {
      uint32_t word = 0;
      for (int j = 0; j < per; ++j) {
        float v = std::rint((bf2f(p[i + j]) - bias) / scale);
        v = std::min(std::max(v, 0.f), nb);
        word |= (uint32_t)v << (bits * j);
      }
      q.w[o + (g * G + i) / per] = word;
    }
  }
}

struct STensor { std::string dtype; std::vector<long long> shape; std::string data; };
static void write_safetensors(const std::string& path, const std::map<std::string, STensor>& t,
                              const std::vector<std::pair<std::string, std::string>>& meta) {
  std::string h = "{\"__metadata__\": {";
  for (size_t i = 0; i < meta.size(); ++i) h += (i ? ", " : "") + jstr(meta[i].first) + ": " + jstr(meta[i].second);
  h += "}";
  size_t off = 0;
  for (auto& kv : t) {
    h += ", " + jstr(kv.first) + ": {\"dtype\": \"" + kv.second.dtype + "\", \"shape\": [";
    for (size_t i = 0; i < kv.second.shape.size(); ++i) h += (i ? ", " : "") + std::to_string(kv.second.shape[i]);
    h += "], \"data_offsets\": [" + std::to_string(off) + ", " + std::to_string(off + kv.second.data.size()) + "]}";
    off += kv.second.data.size();
  }
  h += "}";
  while (h.size() % 8) h += ' ';
  std::string tmp = path + ".tmp";
  FILE* f = fopen(tmp.c_str(), "wb");
  if (!f) die("cannot write %s", tmp.c_str());
  uint64_t hl = h.size();
  bool ok = fwrite(&hl, 8, 1, f) == 1 && fwrite(h.data(), 1, h.size(), f) == h.size();
  for (auto& kv : t) ok = ok && fwrite(kv.second.data.data(), 1, kv.second.data.size(), f) == kv.second.data.size();
  if (fclose(f) != 0 || !ok) die("write failed: %s", tmp.c_str());
  if (rename(tmp.c_str(), path.c_str()) != 0) die("cannot rename %s", tmp.c_str());
}

// SHA-256 over a safetensors file's tensors, sorted by name: for each, json.dumps([name, dtype, shape, nbytes]) as Python
// writes it, then the bytes (the presets' pull-drafters and its pinned hashes use the same digest)
static std::string tensors_sha256(const std::string& p) {
  JV h;
  if (!st_head(p, h)) die("%s: not a safetensors file", p.c_str());
  FILE* f = fopen(p.c_str(), "rb");
  uint64_t n = 0;
  if (!f || fread(&n, 8, 1, f) != 1) die("%s: unreadable", p.c_str());
  std::vector<std::pair<std::string, const JV*>> ts;
  for (auto& kv : h.o) if (kv.first != "__metadata__") ts.push_back({kv.first, &kv.second});
  std::sort(ts.begin(), ts.end(), [](auto& a, auto& b) { return a.first < b.first; });
  CC_SHA256_CTX c;
  CC_SHA256_Init(&c);
  std::vector<char> buf(1 << 22);
  for (auto& t : ts) {
    const JV* of = t.second->get("data_offsets"); const JV* sh = t.second->get("shape"); const JV* dt = t.second->get("dtype");
    const long long a = (long long)of->a[0].n, b = (long long)of->a[1].n;
    std::string j = "[" + jstr(t.first) + ", " + jstr(dt->s) + ", [";
    for (size_t i = 0; i < sh->a.size(); ++i) j += (i ? ", " : "") + std::to_string((long long)sh->a[i].n);
    j += "], " + std::to_string(b - a) + "]";
    CC_SHA256_Update(&c, j.data(), (CC_LONG)j.size());
    fseeko(f, (off_t)(8 + n + a), SEEK_SET);
    for (long long left = b - a; left > 0;) {
      size_t k = fread(buf.data(), 1, (size_t)std::min<long long>(left, buf.size()), f);
      if (!k) die("%s: cut short", p.c_str());
      CC_SHA256_Update(&c, buf.data(), (CC_LONG)k);
      left -= (long long)k;
    }
  }
  fclose(f);
  unsigned char d[CC_SHA256_DIGEST_LENGTH];
  CC_SHA256_Final(d, &c);
  char hx[2 * CC_SHA256_DIGEST_LENGTH + 1];
  for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; ++i) snprintf(hx + 2 * i, 3, "%02x", d[i]);
  return hx;
}

static void mkdirs(const std::string& d) {
  for (size_t i = 1; i <= d.size(); ++i)
    if (i == d.size() || d[i] == '/') mkdir(d.substr(0, i).c_str(), 0755);
}


// only: a substring of the tensor names to make (tests: a few MB instead of 1.7 GB); empty = all
static void make_mtp(const std::string& out_path, int bits, const std::string& rev, const std::string& only = "") {
  const std::string base = std::string("https://huggingface.co/") + kMtpRepo + "/resolve/" + rev + "/";
  JV idx = json_of(http_get(base + "model.safetensors.index.json"), "model.safetensors.index.json");
  const JV* wm = idx.get("weight_map");
  if (!wm || wm->t != JV::OBJ) die("%s: no weight_map in the index", kMtpRepo);
  std::map<std::string, std::string> file_of;
  for (auto& kv : wm->o)
    if (kv.first.rfind("mtp.", 0) == 0 && kv.second.t == JV::STR && kv.first.find(only) != std::string::npos)
      file_of[kv.first] = kv.second.s;
  if (file_of.empty()) die("%s: no mtp.* tensors in the index", kMtpRepo);
  std::map<std::string, std::pair<long long, JV>> headers;  // shard -> (data start, header)
  long long total = 0, got = 0;
  auto hdr = [&](const std::string& f) -> std::pair<long long, JV>& {
    auto it = headers.find(f);
    if (it != headers.end()) return it->second;
    std::string l = http_get(base + f, 0, 8);
    uint64_t hl; memcpy(&hl, l.data(), 8);
    return headers[f] = {8 + (long long)hl, json_of(http_get(base + f, 8, 8 + hl), f + " header")};
  };
  struct Meta { std::string file; long long a, b; std::vector<long long> shape; };
  std::map<std::string, Meta> meta;
  for (auto& kv : file_of) {
    auto& h = hdr(kv.second);
    const JV* m = h.second.get(kv.first);
    const JV* dt = m ? m->get("dtype") : nullptr; const JV* sh = m ? m->get("shape") : nullptr;
    const JV* of = m ? m->get("data_offsets") : nullptr;
    if (!dt || !sh || !of || of->a.size() != 2) die("%s: bad header entry", kv.first.c_str());
    if (dt->s != "BF16") die("%s: dtype %s, expected BF16 (use the bf16 repo)", kv.first.c_str(), dt->s.c_str());
    Meta mt{kv.second, h.first + (long long)of->a[0].n, h.first + (long long)of->a[1].n, {}};
    for (auto& d : sh->a) mt.shape.push_back((long long)d.n);
    total += mt.b - mt.a;
    meta[kv.first] = mt;
  }
  fprintf(stderr, "[eryth drafters] MTP head: %zu tensors, %.2f GB from %s@%s\n", meta.size(), total / 1e9, kMtpRepo,
          rev.substr(0, 12).c_str());
  double t0 = now_s();
  auto load = [&](const std::string& n) {
    const Meta& m = meta.at(n);
    std::string raw;
    raw.reserve(m.b - m.a);
    const long long step = 256ll << 20;
    for (long long s = m.a; s < m.b; s += step) raw += http_get(base + m.file, s, std::min(m.b, s + step));
    got += m.b - m.a;
    fprintf(stderr, "\r[eryth drafters] %5.1f%% (%.2f / %.2f GB, %.0f s)   ", 100.0 * got / total, got / 1e9,
            total / 1e9, now_s() - t0);
    return raw;
  };
  std::map<std::string, STensor> out;
  auto put_q = [&](const std::string& key, const std::string& raw, std::vector<long long> shape) {
    const size_t K = shape.back(), rows = raw.size() / 2 / K;
    QOut q;
    quantize_rows((const uint16_t*)raw.data(), rows, K, bits, q);
    std::vector<long long> ws = shape, ss = shape;
    ws.back() = K * bits / 32; ss.back() = K / 64;
    out[key + ".weight"] = {"U32", ws, std::string((const char*)q.w.data(), q.w.size() * 4)};
    out[key + ".scales"] = {"BF16", ss, std::string((const char*)q.s.data(), q.s.size() * 2)};
    out[key + ".biases"] = {"BF16", ss, std::string((const char*)q.b.data(), q.b.size() * 2)};
  };
  std::vector<std::string> done;
  for (const char* hc : {"mtp.layers.0.attn_hyper_connection", "mtp.layers.0.mlp_hyper_connection"}) {
    const std::string dn = std::string(hc) + ".input_mix_weight_down.weight", in = std::string(hc) + ".block_inject_weight.weight";
    if (!meta.count(dn) || !meta.count(in)) continue;
    std::vector<long long> sh = meta.at(dn).shape;
    sh[0] += meta.at(in).shape[0];
    put_q(std::string(hc) + ".input_mix_weight_down", load(dn) + load(in), sh);  // rows of down, then of inject
    done.push_back(dn); done.push_back(in);
  }
  const std::string gu = "mtp.layers.0.mlp.experts.gate_up_proj", dp = "mtp.layers.0.mlp.experts.down_proj";
  if (meta.count(gu) && meta.count(dp)) {
    std::vector<long long> sh = meta.at(gu).shape;  // [E, 2F, K]: gate rows 0..F-1, up rows F..2F-1 of each expert
    std::string w = load(gu), g, u;
    const size_t E = sh[0], F = sh[1] / 2, K = sh[2];
    for (size_t e = 0; e < E; ++e) {
      g.append(w, (e * 2 * F) * K * 2, F * K * 2);
      u.append(w, (e * 2 * F + F) * K * 2, F * K * 2);
    }
    w.clear(); w.shrink_to_fit();
    put_q("mtp.layers.0.mlp.switch_mlp.gate_proj", g, {(long long)E, (long long)F, (long long)K});
    put_q("mtp.layers.0.mlp.switch_mlp.up_proj", u, {(long long)E, (long long)F, (long long)K});
    put_q("mtp.layers.0.mlp.switch_mlp.down_proj", load(dp), meta.at(dp).shape);
    done.push_back(gu); done.push_back(dp);
  }
  for (auto& kv : meta) {
    const std::string& n = kv.first;
    if (std::find(done.begin(), done.end(), n) != done.end()) continue;
    const bool keep = kv.second.shape.size() == 1 || (n.size() >= 15 && n.compare(n.size() - 15, 15, "mlp.gate.weight") == 0);
    if (keep) out[n] = {"BF16", kv.second.shape, load(n)};  // norms (zero-centred) and the router: bf16 as is
    else put_q(n.substr(0, n.size() - 7), load(n), kv.second.shape);
  }
  fprintf(stderr, "\n");
  const std::string un = out_path + ".unverified";
  write_safetensors(un, out, {{"format", "eryth-mtp"}, {"source", std::string(kMtpRepo) + "@" + rev},
                              {"bits", std::to_string(bits)}, {"group_size", "64"},
                              {"norms", "zero-centred checkpoint weights (multiply by 1 + w)"}, {"made_by", "eryth drafters"}});
  struct stat sb;
  stat(un.c_str(), &sb);
  fprintf(stderr, "[eryth drafters] wrote %s: %zu tensors, %.1f MB, %d-bit (%.0f s)\n", un.c_str(), out.size(),
          sb.st_size / 1e6, bits, now_s() - t0);
  if (!only.empty()) {  // a partial head (tests): nothing to compare, and named so that the lookup never takes it
    rename(un.c_str(), (out_path + ".partial").c_str());
    fprintf(stderr, "[eryth drafters] partial head (--only %s): %s.partial\n", only.c_str(), out_path.c_str());
    return;
  }
  const std::string want = rev == kMtpRev ? (bits == 8 ? kMtpSha8 : kMtpSha4) : "", sum = tensors_sha256(un);
  if (!want.empty() && sum != want)
    die("%s: tensor SHA-256 %s, expected %s (tools/mtp_extract.py at %.12s); left as is, not used", un.c_str(),
        sum.c_str(), want.c_str(), kMtpRev);
  if (rename(un.c_str(), out_path.c_str()) != 0) die("cannot rename %s", un.c_str());
  fprintf(stderr, "[eryth drafters] MTP head %s (%s)\n", out_path.c_str(),
          want.empty() ? "revision not pinned: unchecked" : "tensor SHA-256 matches tools/mtp_extract.py's");
}

static std::string sha256_file(const std::string& p) {
  CC_SHA256_CTX c;
  CC_SHA256_Init(&c);
  if (FILE* f = fopen(p.c_str(), "rb")) {
    std::vector<char> b(1 << 22);
    size_t n;
    while ((n = fread(b.data(), 1, b.size(), f)) > 0) CC_SHA256_Update(&c, b.data(), (CC_LONG)n);
    fclose(f);
  }
  unsigned char d[CC_SHA256_DIGEST_LENGTH];
  CC_SHA256_Final(d, &c);
  char h[2 * CC_SHA256_DIGEST_LENGTH + 1];
  for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; ++i) snprintf(h + 2 * i, 3, "%02x", d[i]);
  return h;
}

// every file of the DFlash 2 drafter at the pinned revision, each checked by size and SHA-256 before its final name
static void get_dflash(const std::string& dir) {
  mkdirs(dir);
  for (const DfFile& df : kDfFiles) {
    const std::string dst = dir + "/" + df.name;
    struct stat sb;
    if (stat(dst.c_str(), &sb) == 0 && sb.st_size == df.bytes && sha256_file(dst) == df.sha) continue;
    const std::string url = std::string("https://huggingface.co/") + kDfRepo + "/resolve/" + kDfRev + "/" + df.name;
    for (int attempt = 0;; ++attempt) {
      const std::string tok = g_hf_tok;
      NSMutableURLRequest* rq = [NSMutableURLRequest requestWithURL:[NSURL URLWithString:@(url.c_str())]];
      rq.timeoutInterval = 600;
      [rq setValue:@"eryth-drafters" forHTTPHeaderField:@"User-Agent"];
      if (!tok.empty()) [rq setValue:[NSString stringWithFormat:@"Bearer %s", tok.c_str()] forHTTPHeaderField:@"Authorization"];
      __block long code = 0;
      __block std::string err;
      dispatch_semaphore_t sem = dispatch_semaphore_create(0);
      [[[NSURLSession sharedSession] downloadTaskWithRequest:rq completionHandler:^(NSURL* loc, NSURLResponse* r, NSError* e) {
        code = [r isKindOfClass:[NSHTTPURLResponse class]] ? (long)((NSHTTPURLResponse*)r).statusCode : 0;
        if (e) err = e.localizedDescription.UTF8String;
        else if (code == 200 && loc) {  // the temporary file is gone after this handler returns: move it now
          NSError* me = nil;
          NSURL* to = [NSURL fileURLWithPath:@((dst + ".part").c_str())];
          [[NSFileManager defaultManager] removeItemAtURL:to error:nil];
          if (![[NSFileManager defaultManager] moveItemAtURL:loc toURL:to error:&me]) err = me.localizedDescription.UTF8String;
        }
        dispatch_semaphore_signal(sem);
      }] resume];
      dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
      if (err.empty() && code == 200) {
        const std::string part = dst + ".part", h = sha256_file(part);
        stat(part.c_str(), &sb);
        if (sb.st_size == df.bytes && h == df.sha) {
          if (rename(part.c_str(), dst.c_str()) != 0) die("cannot rename %s", part.c_str());
          fprintf(stderr, "[eryth drafters] %s (%.1f MB, SHA-256 ok)\n", dst.c_str(), df.bytes / 1e6);
          break;
        }
        err = "size " + std::to_string((long long)sb.st_size) + ", SHA-256 " + h + " (expected " + std::to_string(df.bytes) + ", " + df.sha + ")";
        unlink(part.c_str());
      }
      if (code == 401 && !tok.empty()) { g_hf_tok.clear(); continue; }
      if (code == 401 || code == 403 || code == 404 || attempt >= 5)
        die("download failed: %s: %s", url.c_str(), err.empty() ? ("HTTP " + std::to_string(code)).c_str() : err.c_str());
      fprintf(stderr, "[eryth drafters] retry %d: %s (%s)\n", attempt + 1, df.name, err.empty() ? ("HTTP " + std::to_string(code)).c_str() : err.c_str());
      sleep(2 * (attempt + 1));
    }
  }
}

static int drafters_main(int argc, char** argv) {
  std::string model, out, rev = kMtpRev, only;
  bool with_df = false, force = false, list = false;
  const char* usage = "usage: eryth drafters --model DIR [--with-dflash] [--out DIR] [--force] | --model DIR --list";
  for (int i = 2; i < argc; ++i) {
    std::string a = argv[i];
    auto nx = [&]() { if (i + 1 >= argc) die("missing value for %s", a.c_str()); return std::string(argv[++i]); };
    if (a == "--model") model = nx();
    else if (a == "--out") out = nx();
    else if (a == "--with-dflash") with_df = true;
    else if (a == "--mtp-revision") rev = nx();  // another revision of Qwen's checkpoint: not checked by SHA-256
    else if (a == "--force") force = true;
    else if (a == "--list") list = true;
    else if (a == "--only") only = nx();  // tests: only the MTP tensors whose names contain this
    else if (a == "--sha") { printf("%s\n", tensors_sha256(nx()).c_str()); return 0; }  // tests: a file's tensor digest
    else die("unknown arg %s\n%s", a.c_str(), usage);
  }
  if (model.empty())
    die("%s\n"
        "  Builds the drafter weights that fast exact decoding (the default) uses: ~20%% faster decoding, identical output.\n"
        "  Made on this Mac from the upstream repos: the MTP head of %s@%.12s\n"
        "  (1.7 GB of range requests, quantized to the model's bits) and, with --with-dflash, the DFlash 2 drafter\n"
        "  %s@%.12s (790 MB; the CLI drafts with it at 8 bits).\n"
        "  Stored in --out, default %s (ERYTH_CACHE), where eryth finds them without flags.\n"
        "  No weights are redistributed by eryth; licenses: THIRD_PARTY.md.",
        usage, kMtpRepo, kMtpRev, kDfRepo, kDfRev, drafter_cache().c_str());
  const int bits = model_bits(model);
  if (list) {  // what eryth would load for this model, without flags
    const DrafterPaths d = find_drafters(model);
    printf("mtp: %s\ndflash: %s\n", d.mtp.empty() ? "none" : d.mtp.c_str(), d.dflash.empty() ? "none" : d.dflash.c_str());
    return 0;
  }
  const std::string root = out.empty() ? drafter_cache() : out;
  @autoreleasepool {
    DrafterPaths have = out.empty() ? find_drafters(model) : DrafterPaths{};
    const std::string mtp = root + "/mtp/qwen4-35b-a3b-mtp-" + std::to_string(bits) + "bit.safetensors";
    if (!force && only.empty() && !have.mtp.empty()) fprintf(stderr, "[eryth drafters] MTP head: %s (found)\n", have.mtp.c_str());
    else if (!force && only.empty() && is_mtp_head(mtp, bits)) fprintf(stderr, "[eryth drafters] MTP head: %s (exists)\n", mtp.c_str());
    else { mkdirs(root + "/mtp"); make_mtp(mtp, bits, rev, only); }
    if (with_df) {
      if (!force && !have.dflash.empty()) fprintf(stderr, "[eryth drafters] DFlash 2: %s (found)\n", have.dflash.c_str());
      else get_dflash(root + "/dflash2");
    }
  }
  if (!out.empty())
    fprintf(stderr, "[eryth drafters] --out is not searched: pass --mtp-weights %s/mtp/qwen4-35b-a3b-mtp-%dbit.safetensors%s\n",
            root.c_str(), bits, with_df ? (" --dflash " + root + "/dflash2").c_str() : "");
  return 0;
}
