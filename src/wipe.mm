// Overwriting memory that held chats (wipe.h), and the self-test that searches for what is left.
#define __STDC_WANT_LIB_EXT1__ 1  // memset_s: an overwrite the compiler may not drop
#include "wipe.h"
#include "cli.h"
#include "glimmer.h"
#include <atomic>
#include <csignal>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <malloc/malloc.h>
#include <map>
#include <new>
#include <set>

#ifndef ERYTH_NO_SERVER
extern "C" void eryth_make_private(void);  // server-rs/src/constraint.rs: the same for Rust's allocations
#endif

static std::atomic<bool> g_private{false};
std::vector<id<MTLBuffer>>* g_watched = nullptr;

bool is_private() { return g_private.load(std::memory_order_relaxed); }

void make_private() {
  const struct rlimit none = {0, 0};
  if (setrlimit(RLIMIT_CORE, &none) != 0) die("--private: cannot turn core files off: %s", strerror(errno));
  g_private = true;
  // a server that is killed closes the pipe: go on to the purge at the end of stdin, do not die in a write
  signal(SIGPIPE, SIG_IGN);
#ifndef ERYTH_NO_SERVER
  eryth_make_private();
#endif
}

std::string private_refused() {
  for (const char* k : {"QW_DUMP2", "QW_DFTRACE"})
    if (getenv(k)) return std::string("--private: ") + k + " writes what the engine computes";
  return "";
}

// ------------------------------------------------------------------ operator new and delete
// The other forms (arrays, sized, nothrow) call these.
static void wiped_free(void* p) noexcept {
  if (p && is_private()) {
    const size_t n = malloc_size(p);
    memset_s(p, n, 0, n);
  }
  free(p);
}
static void* take(size_t n, size_t align) {
  while (true) {
    void* p = nullptr;
    if (!align) p = malloc(n ? n : 1);
    else if (posix_memalign(&p, std::max(align, sizeof(void*)), n ? n : 1) != 0) p = nullptr;
    if (p) return p;
    const std::new_handler h = std::get_new_handler();
    if (!h) throw std::bad_alloc();
    h();
  }
}
void* operator new(size_t n) { return take(n, 0); }
void* operator new(size_t n, std::align_val_t a) { return take(n, (size_t)a); }
void operator delete(void* p) noexcept { wiped_free(p); }
void operator delete(void* p, std::align_val_t) noexcept { wiped_free(p); }

// ------------------------------------------------------------------ GPU buffers
void Wiper::shred(id<MTLCommandQueue> q, const std::vector<id<MTLBuffer>>& bufs) {
  if (!is_private() || std::none_of(bufs.begin(), bufs.end(), [](id<MTLBuffer> b) { return b != nil; })) return;
  @autoreleasepool {
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    if (!bl) die("purge: no command encoder");
    for (id<MTLBuffer> b : bufs)
      if (b) [bl fillBuffer:b range:NSMakeRange(0, b.length) value:0];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) die("purge: the GPU did not overwrite the buffers");
  }
}

// ------------------------------------------------------------------ stdin and stdout
WipedStdio::WipedStdio() {
  if (!is_private()) return;
  in.resize(1 << 16);
  out.resize(1 << 16);
  if (setvbuf(stdin, in.data(), _IOFBF, in.size()) != 0 || setvbuf(stdout, out.data(), _IOFBF, out.size()) != 0)
    die("--private: cannot set the stdio buffers");
}
WipedStdio::~WipedStdio() {
  if (in.empty()) return;
  wipe();
  setvbuf(stdin, nullptr, _IONBF, 0);  // the buffers go
  setvbuf(stdout, nullptr, _IONBF, 0);
}
void WipedStdio::wipe() {
  if (in.empty()) return;
  if (fflush(stdout) != 0) fpurge(stdout);  // nobody reads any more
  memset_s(out.data(), out.size(), 0, out.size());
  // Darwin's FILE: _p is the next unread byte, _r how many there are
  const size_t at = stdin->_r > 0 ? (size_t)((char*)stdin->_p - in.data()) : 0, n = stdin->_r > 0 ? (size_t)stdin->_r : 0;
  if (at + n > in.size()) die("purge: stdin is not in its buffer");
  memset_s(in.data(), at, 0, at);
  memset_s(in.data() + at + n, in.size() - at - n, 0, in.size() - at - n);
}

// ------------------------------------------------------------------ self-test (needs a GPU and a model)
// Token ids the test must not find in its own notes: kept with some bits flipped.
struct Masked {
  static constexpr int M = 0x2a55aa55;
  std::vector<int> v;
  void add(const std::vector<int>& ids) { for (int x : ids) v.push_back(x ^ M); }
  std::vector<int> plain() const { std::vector<int> r; for (int x : v) r.push_back(x ^ M); return r; }
};

// Three ids of a chat in a row, as the engine holds them (int32) or as its messages write them ("12345,23456,"). Two
// would not do: tables in the system's libraries hold any two small numbers side by side now and then.
struct Traces {
  static constexpr size_t LEN = 12;
  static constexpr uint64_t M = 0x5aa5c33c69960ff0ull;
  std::vector<std::pair<uint64_t, uint32_t>> known;  // sorted, masked
  std::vector<bool> maybe = std::vector<bool>(1 << 20);
  static size_t slot(uint64_t x) { return (x * 0x9E3779B97F4A7C15ull) >> 44; }
  static std::pair<uint64_t, uint32_t> masked(const void* p) {
    uint64_t x;
    uint32_t y;
    memcpy(&x, p, 8);
    memcpy(&y, (const char*)p + 8, 4);
    return {x ^ M, y ^ (uint32_t)M};
  }
  void add(const std::vector<int>& ids) {
    for (size_t i = 0; i + 2 < ids.size(); ++i) {
      if (ids[i] < 10000 || ids[i + 1] < 10000 || ids[i + 2] < 10000 || ids[i] == ids[i + 1]) continue;
      put(&ids[i]);
      std::string text;
      text.reserve(32);  // on the heap, where it is overwritten: a short string is on the stack
      put((text += std::to_string(ids[i]) + ",", text += std::to_string(ids[i + 1]) + ",").data());
    }
    sort();
  }
  void sort() { std::sort(known.begin(), known.end()); }
  void put(const void* p) { known.push_back(masked(p)); maybe[slot(known.back().first)] = true; }
  bool has(const void* p) const {
    const auto k = masked(p);
    return maybe[slot(k.first)] && std::binary_search(known.begin(), known.end(), k);
  }
};

// How many traces the memory this process can write holds.
static long search_memory(const Traces& t) {
  const size_t CHUNK = 1 << 20;
  uint8_t* const buf = (uint8_t*)mmap(nullptr, CHUNK + Traces::LEN, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
  if (buf == MAP_FAILED) die("selftest-purge: mmap failed");
  long found = 0;
  size_t seen = 0;
  mach_vm_address_t a = 0;
  natural_t depth = 0;
  while (true) {
    mach_vm_size_t n = 0;
    vm_region_submap_info_data_64_t r;
    mach_msg_type_number_t c = VM_REGION_SUBMAP_INFO_COUNT_64;
    if (mach_vm_region_recurse(mach_task_self(), &a, &n, &depth, (vm_region_recurse_info_t)&r, &c) != KERN_SUCCESS) break;
    if (r.is_submap) { ++depth; continue; }
    const bool ours = (uint8_t*)a <= buf && buf < (uint8_t*)a + n;
    if ((r.protection & VM_PROT_WRITE) && (r.pages_resident || r.pages_swapped_out) && !ours) {
      for (mach_vm_size_t o = 0; o < n; o += CHUNK) {
        const size_t want = (size_t)std::min<mach_vm_size_t>(CHUNK + Traces::LEN, n - o);
        mach_vm_size_t got = 0;
        if (mach_vm_read_overwrite(mach_task_self(), a + o, want, (mach_vm_address_t)buf, &got) != KERN_SUCCESS) continue;
        seen += got;
        for (size_t i = 0; i + Traces::LEN <= got && i < CHUNK; ++i) found += t.has(buf + i);
      }
    }
    a += n;
  }
  munmap(buf, CHUNK + Traces::LEN);
  if (seen < CHUNK) die("selftest-purge: could not read this process's memory");
  return found;
}

// Bytes that are not zero, over all buffers. Those that hold weights, made as the engine loads, do not count while they
// hold just what they did then: `start` gets the hash of every buffer that is not empty, if it is given to be filled.
static size_t nonzero(const std::vector<id<MTLBuffer>>& bufs, std::map<void*, uint64_t>& start, bool fill = false) {
  id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
  id<MTLCommandQueue> q = [dev newCommandQueue];
  const size_t CHUNK = 64 << 20;
  id<MTLBuffer> to = [dev newBufferWithLength:CHUNK options:MTLResourceStorageModeShared];
  size_t bad = 0;
  for (id<MTLBuffer> b : bufs) {
    size_t set = 0;
    uint64_t hash = 0;
    for (size_t o = 0; o < b.length; o += CHUNK)
      @autoreleasepool {
        const size_t n = std::min(CHUNK, (size_t)b.length - o);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:b sourceOffset:o toBuffer:to destinationOffset:0 size:n];
        [bl endEncoding];
        [cb commit];
        Engine::wait_ok(cb, "selftest-purge");
        const uint8_t* p = (const uint8_t*)to.contents;
        for (size_t i = 0; i < n; ++i) { set += p[i] != 0; hash = (hash ^ p[i]) * 0x100000001b3ull; }
      }
    void* const key = (__bridge void*)b;
    if (fill && set) start[key] = hash;
    if (const auto s = start.find(key); s == start.end() || s->second != hash) bad += set;
  }
  return bad;
}

static std::string base64(const uint8_t* p, int n) {  // n: a multiple of 3
  static const char* const A = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string s;
  s.reserve(32);  // see Traces::add
  for (int i = 0; i < n; i += 3) {
    const unsigned x = (unsigned)p[i] << 16 | (unsigned)p[i + 1] << 8 | p[i + 2];
    for (int k = 18; k >= 0; k -= 6) s += A[x >> k & 63];
  }
  return s;
}

// The id of the model's image token (config.json).
static int image_token(const std::string& dir) {
  const std::string s = read_file(dir + "/config.json");
  JP p{s.data(), s.data() + s.size()};
  const JV c = p.doc();
  const JV* v = p.bad ? nullptr : c.get("image_token_id");
  long long x = 0;
  if (!v || !v->is_int(0, INT32_MAX, &x)) die("selftest-purge: no image_token_id");
  return (int)x;
}

int selftest_purge(int argc, char** argv) {
  std::vector<id<MTLBuffer>> bufs;
  g_watched = &bufs;
  make_private();  // this test's own strings
  int in[2], out[2];
  const int report = dup(1);
  if (report < 0 || pipe(in) || pipe(out) || dup2(in[0], 0) < 0 || dup2(out[1], 1) < 0) die("selftest-purge: %s", strerror(errno));
  const bool glimmer = is_glimmer(argv[2]);
  std::vector<std::string> args = {"eryth", "serve", "--model", argv[2], "--ctx", "8192", "--preset", "none", "--private"};
  for (int i = 3; i < argc; ++i) args.push_back(argv[i]);
  // only the drafters given: not one found on this Mac (Muse Glimmer's --exact-plain would drop that one too)
  if (!glimmer || std::find(args.begin(), args.end(), "--dflash") == args.end()) args.push_back("--exact-plain");
  std::thread serve([&] {
    std::vector<char*> av;
    for (auto& a : args) av.push_back(a.data());
    if ((glimmer ? glimmer_serve_main : serve_main)((int)av.size(), av.data()) != 0) die("selftest-purge: serve failed");
  });
  int bad = 0;
  auto check = [&](const char* what, bool ok) { dprintf(report, "%s %s\n", ok ? "ok  " : "FAIL", what); bad += !ok; };
  auto call = [&](const std::string& cmd) {
    const std::string line = cmd + "\n";
    for (size_t o = 0; o < line.size();) {
      const ssize_t n = write(in[1], line.data() + o, line.size() - o);
      if (n <= 0) die("selftest-purge: write: %s", strerror(errno));
      o += (size_t)n;
    }
    std::string got;
    while (got.empty() || got.back() != '\n') {
      std::vector<char> b(1 << 16);
      const ssize_t n = read(out[0], b.data(), b.size());
      if (n <= 0) die("selftest-purge: read: %s", strerror(errno));
      got.append(b.data(), (size_t)n);
    }
    ServeReq r(got);
    if (!r.bad.empty() || !r.flag("ok")) die("selftest-purge: %s: %s", cmd.substr(0, 40).c_str(), got.substr(0, 200).c_str());
    return r;
  };
  ServeReq info = call("{\"cmd\": \"info\"}");
  check("info says the process is private and can purge", info.flag("purge"));
  const int vocab = (int)info.inum("vocab", 0, 20000, INT32_MAX);
  if (!vocab) die("selftest-purge: needs a vocabulary of at least 20000");
  std::map<void*, uint64_t> weights;
  if (const size_t n = nonzero(bufs, weights, true); n) dprintf(report, "     %zu of its GPU buffers hold weights\n", weights.size());
  Traces t;
  std::mt19937_64 rng(std::random_device{}());
  auto prompt = [&](int n) {
    std::vector<int> v;
    for (int i = 0; i < n; ++i) v.push_back(10000 + (int)(rng() % (uint64_t)(vocab - 10000)));
    t.add(v);
    Masked m;
    m.add(v);
    return m;
  };
  auto prefill = [&](const Masked& m) { call("{\"cmd\": \"prefill\", \"ids\": " + jints(m.plain()) + "}"); };
  // sampled hot, from a fixed seed: a small change of the logits gives other tokens
  const std::string hot = "\"temperature\": 1.5, \"seed\": 1", plain = "\"draft\": \"none\", " + hot;
  long drafted = 0;
  auto generate = [&](const std::string& how) {
    ServeReq r = call("{\"cmd\": \"generate\", \"max_tokens\": 24, \"stop_ids\": [], " + how + "}");
    drafted = (long)r.inum("spec_drafted", 0, 0, INT32_MAX);
    const std::vector<int> v = r.ints("ids");
    t.add(v);
    Masked m;
    m.add(v);
    return m.v;
  };
  auto named = [&](const char* cmd, const char* name) { call(std::string("{\"cmd\": \"") + cmd + "\", \"name\": \"" + name + "\"}"); };
  const Masked p = prompt(700), q = prompt(90);
  prefill(p);
  const std::vector<int> a = generate(plain);
  named("snapshot", "a");
  prefill(q);
  named("snapshot", "b");
  const std::vector<int> b = generate(plain);
  check("the model answers", a.size() == 24 && b.size() == 24);
  // Muse Glimmer: a restored snapshot cut short, whose KV buffers keep the rows past its new end
  const bool rewinds = info.inum("rewind", 0, 0, INT32_MAX) > 0;
  auto cut = [&] {
    named("restore", "a");
    call("{\"cmd\": \"truncate\", \"n\": 400}");
    prefill(q);
    return generate(plain);
  };
  const std::vector<int> c = rewinds ? cut() : a;
  // every drafter that is loaded, greedy and sampled
  std::vector<std::string> drafters;
  if (info.flag("mtp")) drafters.insert(drafters.end(), {"\"mtp\": 2", "\"mtp\": 2, " + hot});
  if (info.flag("dflash")) drafters.push_back("\"dflash\": 4");
  if (info.flag("dflash") && glimmer) drafters.push_back("\"dflash\": 4, " + hot);
  auto reply = [&](const Masked& m, const std::string& how) {
    named("restore", "a");
    prefill(m);
    return generate(how);
  };
  // With a margin, a kept snapshot that lost the DFlash drafter's context gives other tokens, but only where the margin
  // keeps a draft that is not the top token: there the reply is not the plain greedy one. Even then a reply can stay as
  // it was, so the drafters answer several such prompts.
  std::vector<Masked> asked = {q};
  const JV* settings = info.field("settings");
  const JV* margin = settings ? settings->get("fast_accept") : nullptr;
  if (!glimmer && (!margin || margin->t != JV::NUM)) die("selftest-purge: info does not say whether a margin is set");
  if (margin && margin->n > 0 && info.flag("dflash")) {
    const size_t want = 4;
    const int most = 16;
    int n = 0;
    asked.clear();
    while (asked.size() < want && n < most) {
      const Masked m = n++ ? prompt(90) : q;
      if (reply(m, "\"dflash\": 4") != reply(m, "\"draft\": \"none\"")) asked.push_back(m);
    }
    dprintf(report, "     the margin decides a token of the DFlash reply to %zu of %d prompts\n", asked.size(), n);
    check("the margin decides tokens", asked.size() == want);
  }
  auto drafts = [&](bool say) {
    std::vector<int> all;
    for (const std::string& how : drafters) {
      bool ok = !asked.empty();
      for (const Masked& m : asked) {
        const std::vector<int> v = reply(m, how);
        all.insert(all.end(), v.begin(), v.end());
        ok = ok && drafted > 0;
      }
      if (say) check(("drafts with " + how.substr(0, how.find(':') + 3)).c_str(), ok);
    }
    return all;
  };
  const std::vector<int> d = drafts(true);
  // a picture: 12 bytes over and over, as the engine gets them (base64) and as it decodes them
  Masked unit;
  for (int i = 0; i < 3; ++i) unit.add({(int)rng()});
  std::string digest;
  for (int i = 0; i < 8; ++i) { char h[9]; snprintf(h, sizeof h, "%08x", (unsigned)rng()); digest += h; }
  if (info.flag("vision")) {
    const std::vector<int> u = unit.plain();
    t.put(u.data());
    t.put(base64((const uint8_t*)u.data(), 12).data());
    t.sort();
  }
  auto look = [&] {
    const int side = glimmer ? 28 : 32, wh = 224, n = (wh / side) * (wh / side);
    std::vector<int> ids = q.plain();
    ids.insert(ids.end(), (size_t)n, image_token(argv[2]));
    const std::vector<int> u = unit.plain();
    std::string rgb;
    for (int i = 0; i < wh * wh * 3 / 12; ++i) rgb += base64((const uint8_t*)u.data(), 12);
    named("restore", "a");
    call("{\"cmd\": \"prefill\", \"ids\": " + jints(ids) + ", \"images\": [{\"at\": " + std::to_string(ids.size() - (size_t)n) +
         ", \"width\": 224, \"height\": 224, \"hash\": \"" + digest + "\", \"rgb\": \"" + rgb + "\"}]}");
    return generate(plain);
  };
  const std::vector<int> e = info.flag("vision") ? look() : a;
  dprintf(report, "     %s\n", info.flag("vision") ? "it takes images" : "it takes no images");
  dprintf(report, "     distinct ids in its answers: %zu and %zu\n", std::set<int>(a.begin(), a.end()).size(), std::set<int>(b.begin(), b.end()).size());
  ServeReq r = call("{\"cmd\": \"purge\"}");
  check("a purge empties the live state and keeps the snapshots",
        r.inum("n_tokens", -1, 0, INT32_MAX) == 0 && r.field("snapshot_bytes") && r.field("snapshot_bytes")->o.size() == 2);
  named("restore", "b");
  check("a snapshot taken before a purge continues as before", generate(plain) == b);
  named("restore", "a");
  prefill(q);
  check("so does one that shared the live KV", generate(plain) == b);
  if (rewinds) check("so does one that is cut short", cut() == c);
  if (!drafters.empty()) check("so do the drafters", drafts(false) == d);
  if (info.flag("vision")) {
    check("the image is seen as before", look() == e);
    named("snapshot", "c");  // an image in a snapshot, and in the live state
  }
  const long traces = search_memory(t);
  const size_t bytes = nonzero(bufs, weights);
  dprintf(report, "     before the last purge: %ld traces in memory, %zu bytes in %zu GPU buffers\n", traces, bytes, bufs.size());
  check("the search finds a chat that is there", traces > 0 && bytes > 0);
  named("drop", "a");
  named("drop", "b");
  if (info.flag("vision")) named("drop", "c");
  call("{\"cmd\": \"purge\"}");
  const long left = search_memory(t);
  const size_t left_bytes = nonzero(bufs, weights);
  dprintf(report, "     after it: %ld traces in memory, %zu bytes in GPU buffers\n", left, left_bytes);
  check("nothing of the chats is left in memory", left == 0);
  check("nothing of them is left in GPU buffers", left_bytes == 0);
  prefill(p);
  check("the engine answers as before the purge", generate(plain) == a);
  close(in[1]);  // the server is gone
  serve.join();
  check("nothing is left when the server is gone", search_memory(t) == 0 && nonzero(bufs, weights) == 0);
  return bad ? 1 : 0;
}
