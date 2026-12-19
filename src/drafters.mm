// Drafter weights: where eryth finds them without flags, and `eryth drafters`, which makes them.
//
// Fast exact decoding (the default) drafts with the model's MTP head or the DFlash 2 drafter and keeps exactly the
// tokens plain greedy decoding would produce. Neither ships with the mlx-community conversions, and we do not
// redistribute them: `eryth drafters --model DIR` builds them on the user's Mac from the upstream repos.
//   - MTP head: the mtp.* tensors of Qwen/Qwen4-35B-A3B (bf16, pinned revision), read with HTTP range requests (1.7 GB,
//     not the shards that hold them) and quantized to the model's bits as tools/mtp_extract.py does (MLX affine, group
//     64); the result is checked against the SHA-256 of that tool's output tensors before it gets its final name.
//   - DFlash 2 drafter (--with-dflash): RadixArk/Qwen4-35B-A3B-Dflash2 at the pinned revision, each file checked by
//     size and SHA-256.
//   - Muse Glimmer (a model whose config.json says muse_glimmer): only its DFlash 2 drafter, Meta's
//     meta-models/Muse-Glimmer-1.5-30B-INT4-assistant at the pinned revision, the same way, into <cache>/glimmer/dflash2
//     (one level below the dirs the Qwen4 lookup searches, so a Qwen4 model never finds it).
// Lookup (--mtp-weights / --dflash on the command line always win): the model dir's subdirectories, then the cache
// dir ($ERYTH_CACHE, else ~/.cache/eryth) and its subdirectories. An MTP head is a .safetensors file whose header has
// mtp.fc_embedding.weight and whose metadata gives the model's bits; a DFlash drafter is a dir with model.safetensors
// and a config.json that has dflash_config. `eryth drafters` writes <cache>/mtp/qwen4-35b-a3b-mtp-<bits>bit.safetensors
// and <cache>/dflash2/ (the layout of the presets' pull-drafters).

#include <CommonCrypto/CommonDigest.h>
#include "cli.h"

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
    {nullptr, 0, nullptr},
};
static const char* kGlDfRepo = "meta-models/Muse-Glimmer-1.5-30B-INT4-assistant";
static const char* kGlDfRev = "1966a87abdb368b106ae19d1382667ecf6d0b928";
static const DfFile kGlDfFiles[] = {
    {"LICENSE", 11358, "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"},
    {"USAGE_POLICY.md", 5238, "d04f6dc1bba1bdef906c089b0e1b773dbdcc2189165f8ee776ba8f54081056af"},
    {"config.json", 1356, "f513e471699003d152b5bebebe8c79eae13847deb014818500339fa0d6b6cf34"},
    {"model.safetensors", 1750416504, "65247c973f2469b9766c89d3792a57f58977aef0231b0509dab86810ba5d962e"},
    {nullptr, 0, nullptr},
};
std::string glimmer_drafter_cache() { return drafter_cache() + "/glimmer/dflash2"; }

static bool file_exists(const std::string& p) { struct stat sb; return stat(p.c_str(), &sb) == 0 && S_ISREG(sb.st_mode); }
static bool has_suffix(const std::string& s, const char* e) { size_t n = strlen(e); return s.size() >= n && !s.compare(s.size() - n, n, e); }

std::string drafter_cache() {
  if (const char* d = getenv("ERYTH_CACHE")) return d;
  const char* h = getenv("HOME");
  return std::string(h ? h : ".") + "/.cache/eryth";
}

std::string read_file(const std::string& p, size_t cap) {
  std::string s;
  if (FILE* f = fopen(p.c_str(), "rb")) {
    char b[65536]; size_t n;
    while (s.size() < cap && (n = fread(b, 1, sizeof b, f)) > 0) s.append(b, n);
    fclose(f);
  }
  return s;
}
bool json_obj(const std::string& s, JV& v) {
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
// ------------------------------------------------------------------ safetensors checks
// Headers come from files on disk (the lookup, --sha) and from Hugging Face over HTTP (eryth drafters): every size,
// shape, dtype and offset is checked before it is used to allocate, read or index anything.
static const uint64_t kMaxHeader = 100ull << 20;  // a safetensors header (Qwen's bf16 shards: ~0.1 MB)
static int st_dtype_size(const std::string& d) {
  static const std::pair<const char*, int> k[] = {
      {"BOOL", 1}, {"U8", 1},  {"I8", 1},   {"F8_E5M2", 1}, {"F8_E4M3", 1}, {"F8_E8M0", 1}, {"I16", 2}, {"U16", 2},
      {"F16", 2},  {"BF16", 2}, {"I32", 4}, {"U32", 4},     {"F32", 4},     {"I64", 8},     {"U64", 8}, {"F64", 8}};
  for (auto& p : k) if (d == p.first) return p.second;
  return 0;
}
struct StEntry { std::string dtype; std::vector<long long> shape; long long a = 0, b = 0; };
// one tensor entry: a known dtype, a shape of integers whose product times the dtype's size (without overflow) is the
// length of data_offsets [a, b), and b within data_len, the bytes after the header (data_len < 0: not known)
static std::string st_entry(const std::string& name, const JV& m, long long data_len, StEntry& e) {
  const JV* dt = m.get("dtype"); const JV* sh = m.get("shape"); const JV* of = m.get("data_offsets");
  if (m.t != JV::OBJ || !dt || !sh || !of) return name + ": needs dtype, shape and data_offsets";
  const int es = dt->t == JV::STR ? st_dtype_size(dt->s) : 0;
  if (!es) return name + ": unknown dtype";
  if (sh->t != JV::ARR || sh->a.size() > 8) return name + ": shape is not a list of at most 8 sizes";
  long long n = es;
  e.shape.clear();
  for (auto& d : sh->a) {
    long long x;
    if (!d.is_int(0, 1ll << 40, &x)) return name + ": a size in shape is not an integer in [0, 2^40]";
    if (__builtin_mul_overflow(n, x, &n)) return name + ": shape overflows";
    e.shape.push_back(x);
  }
  if (of->t != JV::ARR || of->a.size() != 2 || !of->a[0].is_int(0, LLONG_MAX, &e.a) ||
      !of->a[1].is_int(0, LLONG_MAX, &e.b) || e.a > e.b)
    return name + ": data_offsets is not [begin, end] with 0 <= begin <= end";
  if (e.b - e.a != n)
    return name + ": data_offsets span " + std::to_string(e.b - e.a) + " bytes, the shape needs " + std::to_string(n);
  if (data_len >= 0 && e.b > data_len) return name + ": data_offsets run past the end of the file";
  e.dtype = dt->s;
  return "";
}
// a whole header: a JSON object of tensor entries and an optional __metadata__ object, no name twice
static std::string st_header(const std::string& json, long long data_len, std::map<std::string, StEntry>& out) {
  JV h;
  out.clear();
  if (!json_obj(json, h)) return "header is not a JSON object";
  for (auto& kv : h.o) {
    if (kv.first == "__metadata__") {
      if (kv.second.t != JV::OBJ) return "__metadata__ is not an object";
      continue;
    }
    StEntry e;
    const std::string err = st_entry(kv.first, kv.second, data_len, e);
    if (!err.empty()) return err;
    if (!out.emplace(kv.first, e).second) return kv.first + ": named twice";
  }
  return "";
}
// the 8-byte header length that starts a file of `total` bytes (< 0: not known)
static std::string st_hlen(const std::string& prefix, long long total, uint64_t& hl) {
  hl = 0;
  if (prefix.size() != 8) return "shorter than 8 bytes";
  memcpy(&hl, prefix.data(), 8);
  if (hl < 2 || hl > kMaxHeader)
    return "header length " + std::to_string(hl) + " outside [2, " + std::to_string(kMaxHeader) + "]";
  if (total >= 0 && (total < 8 || hl > (uint64_t)total - 8)) return "header runs past the end of the file";
  return "";
}
// a safetensors file on disk (a regular file; FIFOs and devices are not opened for reading): its header as JSON,
// its checked entries and its header length, or false when anything in it is wrong
bool st_read(const std::string& p, JV* h, std::map<std::string, StEntry>* ent, uint64_t* hlen) {
  const int fd = open(p.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC);
  if (fd < 0) return false;
  struct stat sb;
  std::string pre(8, '\0'), b;
  uint64_t hl = 0;
  bool ok = fstat(fd, &sb) == 0 && S_ISREG(sb.st_mode) && sb.st_size >= 8 && pread(fd, &pre[0], 8, 0) == 8 &&
            st_hlen(pre, sb.st_size, hl).empty();
  if (ok) { b.resize(hl); ok = pread(fd, &b[0], hl, 8) == (ssize_t)hl; }
  close(fd);
  std::map<std::string, StEntry> tmp;
  if (!ok || !st_header(b, (long long)(sb.st_size - 8 - hl), ent ? *ent : tmp).empty()) return false;
  if (hlen) *hlen = hl;
  return !h || json_obj(b, *h);
}
static bool st_head(const std::string& p, JV& h) { return st_read(p, &h); }
int model_bits(const std::string& model, bool must) {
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

DrafterPaths find_drafters(const std::string& model) {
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
void drafter_hint() {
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

// read on first use (http_fetch), not at program start: most commands never download. A token Hugging Face refuses
// (401) is dropped for the rest of the run: the repos are public.
static std::string g_hf_tok;
static bool g_hf_tok_read = false;

// Downloads: https only, and only from Hugging Face: huggingface.co, which gets the token, and the CDN hosts its
// resolve URLs redirect to (*.hf.co, *.huggingface.co), which do not. A redirect anywhere else is refused. Every
// reply is capped before its body is read: a range request at its length, a whole file at its expected size or kMaxGet.
static const long long kMaxGet = 64ll << 20, kMaxRange = 256ll << 20;
static const long long kMaxMtpBytes = 8ll << 30;  // all MTP tensors together (1.7 GB at kMtpRev)
struct HostPolicy { std::string token_host; std::vector<std::string> hosts, suffixes; bool http; };
static HostPolicy g_hosts = {"huggingface.co", {"huggingface.co"}, {".huggingface.co", ".hf.co"}, false};
static bool host_ok(NSURL* u, bool* token = nullptr) {
  if (token) *token = false;
  if (!u || !u.host || u.user || u.password) return false;
  const std::string sch = [u.scheme lowercaseString].UTF8String ?: "", h = [u.host lowercaseString].UTF8String ?: "";
  if (sch != "https" && !(g_hosts.http && sch == "http")) return false;
  bool ok = std::find(g_hosts.hosts.begin(), g_hosts.hosts.end(), h) != g_hosts.hosts.end();
  for (auto& s : g_hosts.suffixes) ok = ok || (h.size() > s.size() && has_suffix(h, s.c_str()));
  if (token) *token = ok && h == g_hosts.token_host;
  return ok;
}
static bool host_ok(const std::string& url) { return host_ok([NSURL URLWithString:@(url.c_str())]); }

// one transfer at a time (http_fetch waits for each); state is set before a task starts and read after it ends
@interface ErythFetch : NSObject <NSURLSessionDataDelegate> {
 @public
  long long cap, got, total, ra, rb;  // rb > ra: a range request for bytes [ra, rb)
  long want, code;
  int fd;
  bool fatal;
  std::string body, err;
  dispatch_semaphore_t done;
}
@end
@implementation ErythFetch
- (void)URLSession:(NSURLSession*)s task:(NSURLSessionTask*)t willPerformHTTPRedirection:(NSHTTPURLResponse*)r
        newRequest:(NSURLRequest*)rq completionHandler:(void (^)(NSURLRequest*))ch {
  bool tok = false;
  if (!host_ok(rq.URL, &tok)) {
    err = std::string("redirect to ") + (rq.URL.host ? rq.URL.host.UTF8String : "?") + " refused (not Hugging Face over https)";
    fatal = true;
    ch(nil);
    return;
  }
  NSMutableURLRequest* m = [rq mutableCopy];
  if (!tok) [m setValue:nil forHTTPHeaderField:@"Authorization"];
  ch(m);
}
- (void)URLSession:(NSURLSession*)s dataTask:(NSURLSessionDataTask*)t didReceiveResponse:(NSURLResponse*)r
    completionHandler:(void (^)(NSURLSessionResponseDisposition))ch {
  code = [r isKindOfClass:[NSHTTPURLResponse class]] ? (long)((NSHTTPURLResponse*)r).statusCode : 0;
  if (err.empty() && want == 206 && code == 200) { err = "the server ignored the Range header"; fatal = true; }
  if (!err.empty() || code != want) { ch(NSURLSessionResponseCancel); return; }  // no body for errors
  if (rb > ra) {  // exactly the bytes asked for
    NSString* cr = [(NSHTTPURLResponse*)r valueForHTTPHeaderField:@"Content-Range"];
    long long x = -1, y = -1, z = -1;
    if (!cr || sscanf(cr.UTF8String, "bytes %lld-%lld/%lld", &x, &y, &z) < 2 || x != ra || y != rb - 1) {
      err = std::string("Content-Range ") + (cr ? cr.UTF8String : "missing") + ", asked for bytes " +
            std::to_string(ra) + "-" + std::to_string(rb - 1);
      fatal = true;
      ch(NSURLSessionResponseCancel);
      return;
    }
    total = z >= rb ? z : -1;
  }
  if (r.expectedContentLength > cap) {
    err = "a reply of " + std::to_string(r.expectedContentLength) + " bytes, more than " + std::to_string(cap);
    fatal = true;
    ch(NSURLSessionResponseCancel);
    return;
  }
  ch(NSURLSessionResponseAllow);
}
- (void)URLSession:(NSURLSession*)s dataTask:(NSURLSessionDataTask*)t didReceiveData:(NSData*)d {
  if (!err.empty()) return;
  if (got + (long long)d.length > cap) {
    err = "a reply longer than " + std::to_string(cap) + " bytes";
    fatal = true;
    [t cancel];
    return;
  }
  got += (long long)d.length;
  __block bool bad = false;
  [d enumerateByteRangesUsingBlock:^(const void* p, NSRange rg, BOOL* stop) {
    if (fd < 0) { body.append((const char*)p, rg.length); return; }
    for (size_t o = 0; o < rg.length;) {
      const ssize_t w = write(fd, (const char*)p + o, rg.length - o);
      if (w < 0 && errno == EINTR) continue;
      if (w <= 0) { bad = true; *stop = YES; return; }
      o += (size_t)w;
    }
  }];
  if (bad) { err = std::string("write failed: ") + strerror(errno); fatal = true; [t cancel]; }
}
- (void)URLSession:(NSURLSession*)s task:(NSURLSessionTask*)t didCompleteWithError:(NSError*)e {
  if (e && err.empty() && (code == 0 || code == want)) err = e.localizedDescription.UTF8String ?: "transfer failed";
  dispatch_semaphore_signal(done);
}
@end

// GET url: bytes [a, b) when b > a (at most kMaxRange), else the whole file (at most cap bytes). The body goes to fd
// when fd >= 0 (rewritten from the start on a retry), else it is returned; *total: the file's size, when a range
// reply gives it. Retries transient failures, dies on the others.
static std::string http_fetch(const std::string& url, long long a, long long b, long long cap, int fd = -1,
                              long long* total = nullptr) {
  if (b > a) {
    if (a < 0 || b - a > kMaxRange) die("%s: a range of %lld bytes, more than %lld", url.c_str(), b - a, kMaxRange);
    cap = b - a;
  }
  NSURL* u = [NSURL URLWithString:@(url.c_str())];
  bool tok_host = false;
  if (!host_ok(u, &tok_host)) die("%s: not an https URL on Hugging Face", url.c_str());
  static ErythFetch* d = nil;
  static NSURLSession* sess = nil;
  if (!sess) {
    d = [ErythFetch new];
    NSOperationQueue* q = [NSOperationQueue new];
    q.maxConcurrentOperationCount = 1;
    NSURLSessionConfiguration* c = [NSURLSessionConfiguration ephemeralSessionConfiguration];
    c.timeoutIntervalForRequest = 600;
    sess = [NSURLSession sessionWithConfiguration:c delegate:d delegateQueue:q];
  }
  if (!g_hf_tok_read) { g_hf_tok = hf_token(); g_hf_tok_read = true; }
  for (int attempt = 0;; ++attempt) {
    const std::string tok = tok_host ? g_hf_tok : "";
    NSMutableURLRequest* rq = [NSMutableURLRequest requestWithURL:u];
    rq.timeoutInterval = 600;
    [rq setValue:@"eryth-drafters" forHTTPHeaderField:@"User-Agent"];
    if (!tok.empty()) [rq setValue:[NSString stringWithFormat:@"Bearer %s", tok.c_str()] forHTTPHeaderField:@"Authorization"];
    if (b > a) [rq setValue:[NSString stringWithFormat:@"bytes=%lld-%lld", a, b - 1] forHTTPHeaderField:@"Range"];
    if (fd >= 0 && (ftruncate(fd, 0) != 0 || lseek(fd, 0, SEEK_SET) != 0)) die("%s: cannot rewrite: %s", url.c_str(), strerror(errno));
    d->cap = cap; d->got = 0; d->total = -1; d->ra = a; d->rb = b; d->want = b > a ? 206 : 200; d->code = 0;
    d->fd = fd; d->fatal = false; d->body.clear(); d->err.clear(); d->done = dispatch_semaphore_create(0);
    [[sess dataTaskWithRequest:rq] resume];
    dispatch_semaphore_wait(d->done, DISPATCH_TIME_FOREVER);
    if (d->err.empty() && d->code == d->want && (b <= a || d->got == b - a)) {
      if (total) *total = d->total;
      std::string r;
      r.swap(d->body);
      return r;
    }
    const std::string why = !d->err.empty() ? d->err
                            : d->code == d->want ? "cut short at " + std::to_string(d->got) + " bytes"
                                                 : "HTTP " + std::to_string(d->code);
    if (d->code == 401 && !tok.empty()) {
      fprintf(stderr, "[eryth drafters] Hugging Face refused the token (HTTP 401); continuing without it\n");
      g_hf_tok.clear();
      continue;
    }
    if (d->fatal || d->code == 401 || d->code == 403 || d->code == 404 || attempt >= 5)
      die("download failed: %s: %s", url.c_str(), why.c_str());
    fprintf(stderr, "[eryth drafters] retry %d: %s (%s)\n", attempt + 1, url.c_str(), why.c_str());
    sleep(2 * (attempt + 1));
  }
}
static std::string http_get(const std::string& url, long long a = 0, long long b = 0, long long* total = nullptr) {
  return http_fetch(url, a, b, kMaxGet, -1, total);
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
  // tensor data starts 16-aligned, so Store::add_file maps the file instead of copying it (8 + header length)
  while ((8 + h.size()) % 16) h += ' ';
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
  std::map<std::string, StEntry> ts;  // checked entries, sorted by name
  uint64_t n = 0;
  if (!st_read(p, nullptr, &ts, &n)) die("%s: not a safetensors file, or one whose header does not check out", p.c_str());
  FILE* f = fopen(p.c_str(), "rb");
  if (!f) die("%s: unreadable", p.c_str());
  CC_SHA256_CTX c;
  CC_SHA256_Init(&c);
  std::vector<char> buf(1 << 22);
  for (auto& t : ts) {
    const long long a = t.second.a, b = t.second.b;
    std::string j = "[" + jstr(t.first) + ", " + jstr(t.second.dtype) + ", [";
    for (size_t i = 0; i < t.second.shape.size(); ++i) j += (i ? ", " : "") + std::to_string(t.second.shape[i]);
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


// a shard name from the index, used in a URL: a plain file name
static bool shard_name_ok(const std::string& f) {
  if (f.empty() || f.size() > 200 || f[0] == '.' || !has_suffix(f, ".safetensors")) return false;
  for (unsigned char c : f) if (!isalnum(c) && c != '-' && c != '_' && c != '.') return false;
  return true;
}
// --mtp-revision, used in a URL: a commit hash, tag or branch name without slashes
static bool rev_ok(const std::string& r) {
  if (r.empty() || r.size() > 100 || r[0] == '.' || r.find("..") != std::string::npos) return false;
  for (unsigned char c : r) if (!isalnum(c) && c != '-' && c != '_' && c != '.') return false;
  return true;
}
struct MtpMeta { std::string file; long long a, b; std::vector<long long> shape; };  // bytes [a, b) of file
// tensors make_mtp keeps in bf16: norms and the router; the others are quantized
static bool mtp_keep(const std::string& n, const std::vector<long long>& shape) {
  return shape.size() == 1 || has_suffix(n, "mlp.gate.weight");
}
static const char* kMtpHc[] = {"mtp.layers.0.attn_hyper_connection", "mtp.layers.0.mlp_hyper_connection"};
static const char* kMtpGu = "mtp.layers.0.mlp.experts.gate_up_proj";
static const char* kMtpDp = "mtp.layers.0.mlp.experts.down_proj";
// what make_mtp does with the tensors, checked before any is downloaded: the total size; quantized tensors are
// .weight with rows of K values, K a positive multiple of the group size 64; the pairs it joins have the same K; the
// experts' gate_up has an even number of rows per expert
static std::string mtp_check(const std::map<std::string, MtpMeta>& meta) {
  auto q_ok = [](const std::vector<long long>& s) { return s.size() >= 2 && s.back() > 0 && s.back() % 64 == 0; };
  std::vector<std::string> done;
  for (const char* hc : kMtpHc) {
    const std::string dn = std::string(hc) + ".input_mix_weight_down.weight", in = std::string(hc) + ".block_inject_weight.weight";
    if (!meta.count(dn) || !meta.count(in)) continue;
    const auto &a = meta.at(dn).shape, &b = meta.at(in).shape;
    if (a.size() != 2 || b.size() != 2 || a[1] != b[1] || !q_ok(a)) return std::string(hc) + ": the pair to join has shapes that do not fit";
    done.push_back(dn); done.push_back(in);
  }
  if (meta.count(kMtpGu) && meta.count(kMtpDp)) {
    const auto& g = meta.at(kMtpGu).shape;
    if (g.size() != 3 || g[1] % 2 || !q_ok(g)) return std::string(kMtpGu) + ": not [experts, 2 x rows, K] with K a multiple of 64";
    if (!q_ok(meta.at(kMtpDp).shape)) return std::string(kMtpDp) + ": shape cannot be quantized in groups of 64";
    done.push_back(kMtpGu); done.push_back(kMtpDp);
  }
  long long total = 0;
  for (auto& kv : meta) {
    const long long n = kv.second.b - kv.second.a;
    if (n < 0 || n > kMaxMtpBytes || (total += n) > kMaxMtpBytes)
      return "more than " + std::to_string(kMaxMtpBytes >> 30) + " GB of MTP tensors";
    if (std::find(done.begin(), done.end(), kv.first) != done.end() || mtp_keep(kv.first, kv.second.shape)) continue;
    if (!has_suffix(kv.first, ".weight")) return kv.first + ": neither kept as is nor a .weight to quantize";
    if (!q_ok(kv.second.shape)) return kv.first + ": shape cannot be quantized in groups of 64";
  }
  return "";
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
  // each shard's header, by two range requests: its length (with the file size), then the header itself
  struct Shard { long long start; std::map<std::string, StEntry> ent; };
  std::map<std::string, Shard> shards;
  auto shard = [&](const std::string& f) -> Shard& {
    auto it = shards.find(f);
    if (it != shards.end()) return it->second;
    if (!shard_name_ok(f)) die("%s: the index names \"%s\", not a plain .safetensors file name", kMtpRepo, f.c_str());
    long long size = -1;
    uint64_t hl = 0;
    std::string e = st_hlen(http_get(base + f, 0, 8, &size), size, hl);
    if (e.empty() && size < 0) e = "the reply does not give the file size";
    Shard s{8 + (long long)hl, {}};
    if (e.empty()) e = st_header(http_get(base + f, 8, 8 + (long long)hl), size - s.start, s.ent);
    if (!e.empty()) die("%s: %s", f.c_str(), e.c_str());
    return shards[f] = std::move(s);
  };
  long long total = 0, got = 0;
  std::map<std::string, MtpMeta> meta;
  for (auto& kv : file_of) {
    Shard& s = shard(kv.second);
    auto e = s.ent.find(kv.first);
    if (e == s.ent.end()) die("%s: not in the header of %s", kv.first.c_str(), kv.second.c_str());
    if (e->second.dtype != "BF16") die("%s: dtype %s, expected BF16 (use the bf16 repo)", kv.first.c_str(), e->second.dtype.c_str());
    meta[kv.first] = {kv.second, s.start + e->second.a, s.start + e->second.b, e->second.shape};
  }
  const std::string pe = mtp_check(meta);
  if (!pe.empty()) die("%s@%.12s: %s", kMtpRepo, rev.c_str(), pe.c_str());
  for (auto& kv : meta) total += kv.second.b - kv.second.a;  // at most kMaxMtpBytes (mtp_check)
  fprintf(stderr, "[eryth drafters] MTP head: %zu tensors, %.2f GB from %s@%s\n", meta.size(), total / 1e9, kMtpRepo,
          rev.substr(0, 12).c_str());
  double t0 = now_s();
  auto load = [&](const std::string& n) {
    const MtpMeta& m = meta.at(n);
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
  for (const char* hc : kMtpHc) {
    const std::string dn = std::string(hc) + ".input_mix_weight_down.weight", in = std::string(hc) + ".block_inject_weight.weight";
    if (!meta.count(dn) || !meta.count(in)) continue;
    std::vector<long long> sh = meta.at(dn).shape;
    sh[0] += meta.at(in).shape[0];
    put_q(std::string(hc) + ".input_mix_weight_down", load(dn) + load(in), sh);  // rows of down, then of inject
    done.push_back(dn); done.push_back(in);
  }
  const std::string gu = kMtpGu, dp = kMtpDp;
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
    const bool keep = mtp_keep(n, kv.second.shape);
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

// every file of a DFlash 2 drafter at the pinned revision, each checked by size and SHA-256 before its final name
static void get_dflash(const std::string& dir, const char* repo, const char* rev, const DfFile* files) {
  mkdirs(dir);
  for (const DfFile* dp = files; dp->name; ++dp) {
    const DfFile& df = *dp;
    const std::string dst = dir + "/" + df.name;
    struct stat sb;
    if (stat(dst.c_str(), &sb) == 0 && sb.st_size == df.bytes && sha256_file(dst) == df.sha) continue;
    const std::string url = std::string("https://huggingface.co/") + repo + "/resolve/" + rev + "/" + df.name;
    // streamed into .part, never more than the pinned size; a wrong size or digest is fetched again, twice at most
    const std::string part = dst + ".part";
    for (int attempt = 0;; ++attempt) {
      unlink(part.c_str());
      const int fd = open(part.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0644);
      if (fd < 0) die("cannot write %s: %s", part.c_str(), strerror(errno));
      http_fetch(url, 0, 0, df.bytes, fd);
      if (close(fd) != 0) die("cannot write %s: %s", part.c_str(), strerror(errno));
      const std::string h = sha256_file(part);
      if (stat(part.c_str(), &sb) == 0 && sb.st_size == df.bytes && h == df.sha) {
        if (rename(part.c_str(), dst.c_str()) != 0) die("cannot rename %s", part.c_str());
        fprintf(stderr, "[eryth drafters] %s (%.1f MB, SHA-256 ok)\n", dst.c_str(), df.bytes / 1e6);
        break;
      }
      const std::string err = "size " + std::to_string((long long)sb.st_size) + ", SHA-256 " + h + " (expected " +
                              std::to_string(df.bytes) + ", " + df.sha + ")";
      unlink(part.c_str());
      if (attempt >= 2) die("download failed: %s: %s", url.c_str(), err.c_str());
      fprintf(stderr, "[eryth drafters] retry %d: %s (%s)\n", attempt + 1, df.name, err.c_str());
    }
  }
}

int drafters_main(int argc, char** argv) {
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
        "  Muse Glimmer: its DFlash 2 drafter, %s@%.12s (1.75 GB).\n"
        "  Stored in --out, default %s (ERYTH_CACHE), where eryth finds them without flags.\n"
        "  No weights are redistributed by eryth; licenses: THIRD_PARTY.md.",
        usage, kMtpRepo, kMtpRev, kDfRepo, kDfRev, kGlDfRepo, kGlDfRev, drafter_cache().c_str());
  if (!rev_ok(rev)) die("--mtp-revision %s: not a commit hash, tag or branch name", rev.c_str());
  if (is_glimmer(model)) {  // Muse Glimmer: its DFlash 2 drafter only (no MTP head)
    const std::string have = glimmer_drafter_for(model);
    if (list) { printf("dflash: %s\n", have.empty() ? "none" : have.c_str()); return 0; }
    const std::string dir = out.empty() ? glimmer_drafter_cache() : out + "/glimmer/dflash2";
    @autoreleasepool {
      if (!force && out.empty() && !have.empty()) fprintf(stderr, "[eryth drafters] DFlash 2: %s (found)\n", have.c_str());
      else get_dflash(dir, kGlDfRepo, kGlDfRev, kGlDfFiles);
    }
    if (!out.empty()) fprintf(stderr, "[eryth drafters] --out is not searched: pass --dflash %s\n", dir.c_str());
    return 0;
  }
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
      else get_dflash(root + "/dflash2", kDfRepo, kDfRev, kDfFiles);
    }
  }
  if (!out.empty())
    fprintf(stderr, "[eryth drafters] --out is not searched: pass --mtp-weights %s/mtp/qwen4-35b-a3b-mtp-%dbit.safetensors%s\n",
            root.c_str(), bits, with_df ? (" --dflash " + root + "/dflash2").c_str() : "");
  return 0;
}

// ------------------------------------------------------------------ selftest-drafters (no model, no GPU)
// `eryth selftest-drafters`: the header, name and host checks above on crafted input, and crafted files on disk.
// `eryth selftest-drafters fetch URL A B CAP [CDN_HOST]`: one http_fetch from a local test server (server/tests/
// test_drafters.py), with the URL's host as the pinned host (it gets $HF_TOKEN; no other token is read) and
// CDN_HOST as the only other host allowed; plain http allowed. Prints "ok <bytes> <sha256>" or dies.
int selftest_drafters(int argc, char** argv) {
  if (argc >= 7 && std::string(argv[2]) == "fetch") {
    NSURL* u = [NSURL URLWithString:@(argv[3])];
    if (!u || !u.host) die("bad URL %s", argv[3]);
    const std::string h = [u.host lowercaseString].UTF8String;
    g_hosts = {h, {h}, {}, true};
    if (argc >= 8) g_hosts.hosts.push_back(argv[7]);
    const char* t = getenv("HF_TOKEN");
    g_hf_tok = t ? t : "";
    g_hf_tok_read = true;
    const std::string b = http_fetch(argv[3], atoll(argv[4]), atoll(argv[5]), atoll(argv[6]));
    unsigned char d[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(b.data(), (CC_LONG)b.size(), d);
    printf("ok %zu ", b.size());
    for (unsigned char c : d) printf("%02x", c);
    printf("\n");
    return 0;
  }
  int fails = 0, n = 0;
  auto ck = [&](const std::string& what, bool ok) { ++n; if (!ok) { ++fails; printf("FAIL %s\n", what.c_str()); } };
  // a header entry, and whether st_header accepts it (data_len 1000)
  auto hdr = [&](const std::string& what, const std::string& json, bool want, long long dl = 1000) {
    std::map<std::string, StEntry> e;
    const std::string err = st_header(json, dl, e);
    ck("header " + what + (want ? " accepted: " + err : " refused"), err.empty() == want);
  };
  hdr("valid", R"({"__metadata__": {"bits": "4"}, "a": {"dtype": "BF16", "shape": [2, 3], "data_offsets": [0, 12]}})", true);
  hdr("scalar", R"({"a": {"dtype": "F32", "shape": [], "data_offsets": [4, 8]}})", true);
  hdr("not an object", R"([1, 2])", false);
  hdr("truncated JSON", R"({"a": {"dtype": "BF16", "shape": [2)", false);
  hdr("no dtype", R"({"a": {"shape": [2], "data_offsets": [0, 4]}})", false);
  hdr("unknown dtype", R"({"a": {"dtype": "Q4", "shape": [2], "data_offsets": [0, 4]}})", false);
  hdr("dtype not a string", R"({"a": {"dtype": 2, "shape": [2], "data_offsets": [0, 4]}})", false);
  hdr("fractional size", R"({"a": {"dtype": "U8", "shape": [1.5], "data_offsets": [0, 1]}})", false);
  hdr("exponent size", R"({"a": {"dtype": "U8", "shape": [1e2], "data_offsets": [0, 100]}})", false);
  hdr("negative size", R"({"a": {"dtype": "U8", "shape": [-1], "data_offsets": [0, 0]}})", false);
  hdr("size over 2^40", R"({"a": {"dtype": "U8", "shape": [1099511627777], "data_offsets": [0, 0]}})", false);
  hdr("shape product overflows", R"({"a": {"dtype": "F64", "shape": [1099511627776, 1099511627776], "data_offsets": [0, 0]}})", false);
  hdr("shape of 9 sizes", R"({"a": {"dtype": "U8", "shape": [1,1,1,1,1,1,1,1,1], "data_offsets": [0, 1]}})", false);
  hdr("shape not a list", R"({"a": {"dtype": "U8", "shape": 4, "data_offsets": [0, 4]}})", false);
  hdr("one offset", R"({"a": {"dtype": "U8", "shape": [4], "data_offsets": [4]}})", false);
  hdr("offsets reversed", R"({"a": {"dtype": "U8", "shape": [4], "data_offsets": [8, 4]}})", false);
  hdr("negative offset", R"({"a": {"dtype": "U8", "shape": [4], "data_offsets": [-4, 0]}})", false);
  hdr("huge offset", R"({"a": {"dtype": "U8", "shape": [4], "data_offsets": [9223372036854775807, 9223372036854775811]}})", false);
  hdr("span not the shape's", R"({"a": {"dtype": "BF16", "shape": [2, 3], "data_offsets": [0, 6]}})", false);
  hdr("past the end", R"({"a": {"dtype": "U8", "shape": [8], "data_offsets": [996, 1004]}})", false);
  hdr("past the end, size unknown", R"({"a": {"dtype": "U8", "shape": [8], "data_offsets": [996, 1004]}})", true, -1);
  hdr("name twice", R"({"a": {"dtype": "U8", "shape": [1], "data_offsets": [0, 1]}, "a": {"dtype": "U8", "shape": [1], "data_offsets": [1, 2]}})", false);
  hdr("metadata not an object", R"({"__metadata__": "x", "a": {"dtype": "U8", "shape": [1], "data_offsets": [0, 1]}})", false);
  // the length prefix
  auto le = [](uint64_t v) { return std::string((const char*)&v, 8); };
  uint64_t hl;
  ck("hlen valid", st_hlen(le(100), 200, hl).empty() && hl == 100);
  ck("hlen short prefix", !st_hlen("1234", 200, hl).empty());
  ck("hlen zero", !st_hlen(le(0), 200, hl).empty());
  ck("hlen over the cap", !st_hlen(le(kMaxHeader + 1), -1, hl).empty());
  ck("hlen 2^64-1", !st_hlen(le(~0ull), -1, hl).empty());
  ck("hlen past the file", !st_hlen(le(100), 107, hl).empty());
  ck("hlen file under 8 bytes", !st_hlen(le(2), 4, hl).empty());
  // names used in URLs
  ck("shard name plain", shard_name_ok("model-00001-of-00014.safetensors"));
  for (const char* bad : {"", "../model.safetensors", "a/b.safetensors", "model.bin", ".safetensors", "x%2f.safetensors",
                          "model.safetensors?x=1", "model.safetensors#"})
    ck(std::string("shard name refused: ") + bad, !shard_name_ok(bad));
  ck("revision hash", rev_ok(kMtpRev));
  ck("revision main", rev_ok("main"));
  for (const char* bad : {"", "..", "a/b", "../x", "x?y", "x#", ".hidden"}) ck(std::string("revision refused: ") + bad, !rev_ok(bad));
  // hosts
  for (const char* ok : {"https://huggingface.co/x", "https://HuggingFace.co/x", "https://us.aws.cdn.hf.co/x?y=1",
                         "https://cas-bridge.xethub.hf.co/x", "https://cdn-lfs.huggingface.co/x"})
    ck(std::string("host allowed: ") + ok, host_ok(ok));
  for (const char* bad : {"http://huggingface.co/x", "https://huggingface.co.example.com/x", "https://evilhf.co/x",
                          "https://hf.co.example.com/x", "https://user@example.com/x", "https://huggingface.co@example.com/x",
                          "ftp://huggingface.co/x", "file:///etc/passwd", "https://example.com/huggingface.co", "https://.hf.co/x"})
    ck(std::string("host refused: ") + bad, !host_ok(bad));
  {
    bool tok = true;
    host_ok([NSURL URLWithString:@"https://us.aws.cdn.hf.co/x"], &tok);
    ck("no token to the CDN", !tok);
    host_ok([NSURL URLWithString:@"https://huggingface.co/x"], &tok);
    ck("token to huggingface.co", tok);
  }
  // what make_mtp would do
  auto mm = [](std::vector<long long> s) { long long n = 2; for (auto x : s) n *= x; return MtpMeta{"f", 0, n, s}; };
  std::map<std::string, MtpMeta> good = {
      {"mtp.norm.weight", mm({2048})}, {"mtp.fc.weight", mm({2048, 4096})}, {"mtp.layers.0.mlp.gate.weight", mm({256, 2048})},
      {kMtpGu, mm({4, 1024, 2048})}, {kMtpDp, mm({4, 2048, 512})},
      {std::string(kMtpHc[0]) + ".input_mix_weight_down.weight", mm({8, 2048})},
      {std::string(kMtpHc[0]) + ".block_inject_weight.weight", mm({4, 2048})}};
  ck("mtp plan valid: " + mtp_check(good), mtp_check(good).empty());
  auto bad_plan = [&](const std::string& what, const std::string& name, MtpMeta m) {
    auto t = good;
    t[name] = m;
    ck("mtp plan refused: " + what, !mtp_check(t).empty());
  };
  bad_plan("K not a multiple of 64", "mtp.fc.weight", mm({2048, 100}));
  bad_plan("K zero", "mtp.fc.weight", mm({2048, 0}));
  bad_plan("not a .weight", "mtp.fc.bias", mm({8, 64}));
  bad_plan("gate_up odd rows", kMtpGu, mm({4, 1023, 2048}));
  bad_plan("gate_up rank 2", kMtpGu, mm({1024, 2048}));
  bad_plan("down_proj K 10", kMtpDp, mm({4, 2048, 10}));
  bad_plan("pair of different K", std::string(kMtpHc[0]) + ".block_inject_weight.weight", mm({4, 1024}));
  bad_plan("pair rank 3", std::string(kMtpHc[0]) + ".block_inject_weight.weight", mm({1, 4, 2048}));
  bad_plan("over 8 GB", "mtp.big.weight", MtpMeta{"f", 0, kMaxMtpBytes + 1, {kMaxMtpBytes / 128, 64}});
  bad_plan("negative span", "mtp.neg.weight", MtpMeta{"f", 10, 0, {1, 64}});
  // crafted files on disk: st_read (the lookup and tensors_sha256 read headers through it)
  char tmpl[PATH_MAX];
  snprintf(tmpl, sizeof tmpl, "%s/eryth-selftest-XXXXXX", getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp");
  if (!mkdtemp(tmpl)) die("mkdtemp: %s", strerror(errno));
  const std::string dir = tmpl;
  auto file = [&](const std::string& what, const std::string& bytes, bool want) {
    const std::string p = dir + "/t.safetensors";
    FILE* f = fopen(p.c_str(), "wb");
    if (!f || fwrite(bytes.data(), 1, bytes.size(), f) != bytes.size() || fclose(f) != 0) die("cannot write %s", p.c_str());
    JV h;
    ck("file " + what + (want ? " accepted" : " refused"), st_read(p, &h) == want);
    unlink(p.c_str());
  };
  const std::string hj = R"({"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}})";
  file("valid", le(hj.size()) + hj + "abcd", true);
  file("data cut short", le(hj.size()) + hj + "abc", false);
  file("header length past the end", le(hj.size() + 10) + hj + "abcd", false);
  file("header length 2^63", le(1ull << 63) + hj, false);
  file("4 bytes", "abcd", false);
  file("empty", "", false);
  file("header not JSON", le(8) + "notjson!" + "abcd", false);
  // write_safetensors: the tensor data starts 16-aligned (the loader's no-copy condition) at every header length, and
  // the tensor digest (what the pinned hashes cover) does not depend on the padding
  std::string sum0;
  for (int k = 0; k < 16; ++k) {
    const std::string p = dir + "/w.safetensors";
    write_safetensors(p, {{"a", STensor{"U8", {4}, "abcd"}}}, {{"pad", std::string(k, 'x')}});
    uint64_t wl = 0;
    FILE* f = fopen(p.c_str(), "rb");
    const bool rd = f && fread(&wl, 8, 1, f) == 1;
    if (f) fclose(f);
    JV h;
    ck("written header length " + std::to_string(wl) + ": data 16-aligned and readable",
       rd && (8 + wl) % 16 == 0 && st_read(p, &h));
    const std::string sum = tensors_sha256(p);
    if (k == 0) sum0 = sum;
    ck("written tensor digest independent of the padding", sum == sum0);
    unlink(p.c_str());
  }
  {
    const std::string p = dir + "/fifo.safetensors";
    mkfifo(p.c_str(), 0600);
    JV h;
    ck("FIFO refused without blocking", !st_read(p, &h));
    unlink(p.c_str());
  }
  rmdir(dir.c_str());
  printf("%s: %d checks, %d failed\n", fails ? "FAIL" : "ok", n, fails);
  return fails ? 1 : 0;
}
