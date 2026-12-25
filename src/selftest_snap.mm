// `eryth selftest-snap` (no GPU, no model): the live state's snapshots, and that a request's output does not depend on
// what the engine ran before it. The engine's own code runs (take_snapshot, restore_snapshot, live_prefill,
// live_generate) on stand-ins for the Metal objects it calls: buffers in memory, command buffers that run their work
// on the CPU when they are committed, and a toy model in place of the kernels.
#include "cli.h"
#include <array>
#include <memory>
#include <string_view>

// ------------------------------------------------------------------ Metal on the CPU: what those functions call, no more
@interface CpuBuffer : NSObject
@property(readonly) void* contents;
@property(readonly) NSUInteger length;
@end
@implementation CpuBuffer
- (instancetype)initWithLength:(NSUInteger)n {
  if ((self = [super init])) { _contents = calloc(n, 1); _length = n; if (!_contents) die("cpu buffer: %zu bytes", (size_t)n); }
  return self;
}
- (void)dealloc { free(_contents); }
@end

// One dispatch: the kernel, its grid and what was bound. Every dispatch copies one, so it is flat: with allocations in it
// the sanitized build spends most of its time here. Buffers and names are not retained (nor does the engine's Metal).
struct CpuBind { __unsafe_unretained CpuBuffer* buf; size_t off, size; std::array<uint8_t, 96> bytes; };  // a buffer or bytes
struct CpuCall {
  std::string_view k;  // a CpuNamed's name
  MTLSize grid;
  std::array<CpuBind, 31> b;  // Metal's argument table
  uint8_t* at(int i, size_t off, size_t n) const {  // n bytes at off in binding i
    const CpuBind& x = b.at(i);
    if (!x.buf || x.off + off + n > x.buf.length) die("%s: binding %d read or written out of bounds", k.data(), i);
    return (uint8_t*)x.buf.contents + x.off + off;
  }
  template <typename T> T arg(int i) const {
    T v;
    const CpuBind& x = b.at(i);
    if (x.buf || x.size != sizeof(T)) die("%s: binding %d has %zu bytes", k.data(), i, x.size);
    memcpy(&v, x.bytes.data(), sizeof(T));
    return v;
  }
};
static std::function<void(const CpuCall&)> g_kernel;  // runs a dispatch

@interface CpuNamed : NSObject {  // library, function and pipeline: a name is all they have
 @public
  std::string name;
}
@property(readonly) NSUInteger maxTotalThreadsPerThreadgroup;
@end
@implementation CpuNamed
- (NSUInteger)maxTotalThreadsPerThreadgroup { return NSUIntegerMax; }
- (id)newFunctionWithName:(NSString*)n { CpuNamed* f = [CpuNamed new]; f->name = n.UTF8String; return f; }
@end

@interface CpuCommands : NSObject  // a command buffer and its encoders
@property(readonly) MTLCommandBufferStatus status;
@property(readonly) NSError* error;
@property(readonly) double GPUStartTime, GPUEndTime;
@end
@implementation CpuCommands {
  std::vector<std::function<void()>> _work;
  CpuCall _call;
}
- (id)blitCommandEncoder { return self; }
- (id)computeCommandEncoder { _call = CpuCall(); return self; }
- (id)computeCommandEncoderWithDispatchType:(MTLDispatchType)t { return [self computeCommandEncoder]; }
- (void)memoryBarrierWithScope:(MTLBarrierScope)s {}
- (void)endEncoding {}
- (void)useResources:(const __unsafe_unretained id*)r count:(NSUInteger)n usage:(NSUInteger)u {}
- (void)copyFromBuffer:(CpuBuffer*)s sourceOffset:(NSUInteger)so toBuffer:(CpuBuffer*)d destinationOffset:(NSUInteger)o size:(NSUInteger)n {
  if (!s || !d || so + n > s.length || o + n > d.length) die("blit out of bounds");
  _work.push_back([=] { memmove((uint8_t*)d.contents + o, (uint8_t*)s.contents + so, n); });
}
- (void)setComputePipelineState:(CpuNamed*)p { _call.k = p->name; }
- (void)setBuffer:(CpuBuffer*)b offset:(NSUInteger)o atIndex:(NSUInteger)i {
  CpuBind& x = _call.b.at(i);
  x.buf = b; x.off = o; x.size = 0;
}
- (void)setBytes:(const void*)p length:(NSUInteger)n atIndex:(NSUInteger)i {
  CpuBind& x = _call.b.at(i);
  if (n > x.bytes.size()) die("%s: %zu bytes at binding %zu", _call.k.data(), (size_t)n, (size_t)i);
  x.buf = nil; x.size = n;
  memcpy(x.bytes.data(), p, n);
}
- (void)dispatchThreadgroups:(MTLSize)g threadsPerThreadgroup:(MTLSize)t {
  _call.grid = g;
  const CpuCall c = _call;
  _work.push_back([c] { g_kernel(c); });
}
- (void)dispatchThreads:(MTLSize)g threadsPerThreadgroup:(MTLSize)t { [self dispatchThreadgroups:g threadsPerThreadgroup:t]; }
- (void)commit {
  if (_status != MTLCommandBufferStatusNotEnqueued) die("command buffer committed twice");
  for (auto& w : _work) w();
  _work.clear();
  _status = MTLCommandBufferStatusCompleted;
}
- (void)waitUntilCompleted {}
@end

@interface CpuDevice : NSObject  // the device and its queue
@property(readonly) NSUInteger currentAllocatedSize;
@property(readonly) uint64_t recommendedMaxWorkingSetSize;
@end
@implementation CpuDevice
- (uint64_t)recommendedMaxWorkingSetSize { return 100000000000ull; }
- (id)newBufferWithLength:(NSUInteger)n options:(MTLResourceOptions)o { return [[CpuBuffer alloc] initWithLength:n]; }
- (id)newComputePipelineStateWithFunction:(id)f error:(NSError**)e { return f; }
- (id)commandBuffer { return [CpuCommands new]; }
- (id)commandBufferWithUnretainedReferences { return [CpuCommands new]; }
@end

// ------------------------------------------------------------------ the toy model
// A row of any activation buffer starts with a Mark: its position, its token and a hash of all it was computed from.
// The attention kernels hash every KV entry up to the row, the drafter's every KV ring slot in its window, so a stale
// entry anywhere changes the tokens that follow. The batched prefill's kernels add BATCHED to a row's hash: like the
// real ones, they do not give the decode kernels' bits. Kernels without a case here do nothing.
struct Mark { int32_t pos, tok; uint64_t h; };
static uint64_t mix(uint64_t a, uint64_t b) { return splitmix64(a * 31 + b); }

struct Toy {
  const Engine& e;
  uint64_t ring = 0;               // hash of what the drafter's attention read in this drafting pass
  int captured = 0, entered = 0;   // rows captured for the drafter and entered into its ring
  int mtp_decode = 0, mtp_batched = 0;  // rows the MTP block ran in the decode kernels and in the batched ones
  static const uint64_t BATCHED = 4096;
  int chunk0 = 0;                  // batched attention: the chunk's first position, and what each of its rows read
  std::vector<uint64_t> read = {};

  static Mark get(const CpuCall& c, int i, size_t off) { Mark m; memcpy(&m, c.at(i, off, sizeof m), sizeof m); return m; }
  static void put(const CpuCall& c, int i, size_t off, const Mark& m) { memcpy(c.at(i, off, sizeof m), &m, sizeof m); }

  void run(const CpuCall& c) {
    const Shape& S = e.S;
    const size_t hid = (size_t)S.HID * 2, hcd = (size_t)S.HCD * 2;
    auto is = [&](const char* p) { return c.k.compare(0, strlen(p), p) == 0; };
    const size_t us = c.k.find_last_of('_');
    const int nt = us == c.k.npos ? 0 : atoi(c.k.data() + us + 1) * (int)c.grid.height;  // _NT, split in rows
    if (is("embed_4096")) {
      const StepP p = c.arg<StepP>(7);
      for (int r = 0; r < p.nt; ++r) {
        int t; memcpy(&t, c.at(3, (size_t)r * 4, 4), 4);
        put(c, 6, r * hcd, Mark{p.pos0 + r, t, mix(p.pos0 + r, t)});
      }
    } else if (is("hc_comb_p")) {
      for (size_t r = 0; r < c.grid.width / S.HID; ++r) {
        Mark m = get(c, 1, r * hcd);
        m.h = mix(m.h, BATCHED);
        put(c, 4, r * hid, m);
      }
    } else if (is("attn_prep_0")) {  // the k and v matmuls before it are not run: k is the row they read
      const StepP p = c.arg<StepP>(15);
      chunk0 = p.pos0;
      read.assign(p.nt, 0);
      for (int r = 0; r < p.nt; ++r) {
        Mark m; memcpy(&m, (const uint8_t*)e.pMixed.contents + r * hid, sizeof m);
        put(c, 10, (size_t)(p.pos0 + r) * e.krow, m);
      }
    } else if (is("attn_mma_p")) {
      const StepP p = c.arg<StepP>(6);
      for (int r = 0; r < p.nt; ++r) {
        uint64_t h = BATCHED;
        for (int q = 0; q <= p.pos0 + r; ++q) h = mix(h, get(c, 1, (size_t)q * e.krow).h);
        read.at(p.pos0 + r - chunk0) = h;
      }
    } else if (is("inj_p")) {
      for (size_t r = 0; r < read.size(); ++r) {
        Mark m = get(c, 1, r * hcd);
        m.h = mix(m.h, read[r]);
        put(c, 1, r * hcd, m);
      }
      read.clear();
    } else if (is("mtp_comb_p")) {
      mtp_batched += (int)(c.grid.width / S.HCD);
      for (size_t r = 0; r < c.grid.width / S.HCD; ++r) {
        Mark m; memcpy(&m, (const uint8_t*)e.pEmb.contents + r * hid, sizeof m);
        put(c, 2, r * hcd, m);
      }
    } else if (is("embed_")) {
      const StepP p = c.arg<StepP>(7);
      for (int r = 0; r < nt; ++r) {
        int t; memcpy(&t, c.at(p.chain ? 4 : 3, (size_t)r * 4, 4), 4);
        put(c, 6, r * hcd, Mark{p.pos0 + r, t, mix(p.pos0 + r, t)});
      }
    } else if (is("hc_post")) {
      for (int r = 0; r < nt; ++r) put(c, 7, r * hid, get(c, 1, r * hcd));
    } else if (is("mm4")) {
      const MM4P p = c.arg<MM4P>(1);
      for (int i = 0; i < 4; ++i)
        for (int r = 0; p.rows[i] && r < nt; ++r) {
          Mark m = get(c, 0, (size_t)r * p.K * 2);
          for (uint32_t t = S.HID; t < p.K; t += S.HID) m.h = mix(m.h, get(c, 0, ((size_t)r * p.K + t) * 2).h);  // the taps
          put(c, 5 + 4 * i, (size_t)r * p.rows[i] * 2, m);
        }
    } else if (is("attn_prep_")) {
      const StepP p = c.arg<StepP>(15);
      for (int r = 0; r < nt; ++r) put(c, 10, (size_t)(p.pos0 + r) * e.krow, get(c, 1, (size_t)r * S.NKV * S.HD * 2));
    } else if (is("attn_decode_")) {
      const StepP p = c.arg<StepP>(6);
      for (int r = 0; r < nt; ++r) {
        uint64_t h = 0;
        for (int q = 0; q <= p.pos0 + r; ++q) h = mix(h, get(c, 1, (size_t)q * e.krow).h);
        put(c, 4, (size_t)r * sizeof(Mark), Mark{p.pos0 + r, 0, h});
      }
    } else if (is("attn_combine_")) {
      for (int r = 0; r < nt; ++r) put(c, 3, (size_t)r * S.NQH * S.HD * 2, get(c, 0, (size_t)r * sizeof(Mark)));
    } else if (is("out_inject_0") && c.b.at(0).buf == (id)e.attn_x) {
      for (int r = 0; r < nt; ++r) {
        Mark m = get(c, 6, r * hcd);
        m.h = mix(m.h, get(c, 0, (size_t)r * S.NQH * S.HD * 2).h);
        put(c, 6, r * hcd, m);
      }
    } else if (is("lm_head_")) {
      const StepP p = c.arg<StepP>(6);
      const bool drafter = c.b.at(0).buf == (id)e.dfXn;
      for (int r = 0; r < nt; ++r) {
        const int top = (int)((drafter ? mix(ring, r) : get(c, 0, r * hid).h) % S.VOCAB);  // the others 1 logit below
        memcpy(c.at(4, (size_t)r * 4, 4), &top, 4);
        for (int v = 0; p.write_logits && v < S.VOCAB; ++v) {
          const float x = v == top ? 10.f : 9.f;
          memcpy(c.at(5, ((size_t)r * S.VOCAB + v) * 4, 4), &x, 4);
        }
      }
    } else if (is("argmax_final")) {
      memcpy(c.at(1, 0, c.grid.width * 4), c.at(0, 0, c.grid.width * 4), c.grid.width * 4);
    } else if (is("copy_u4")) {
      memcpy(c.at(1, 0, c.grid.width * 16), c.at(0, 0, c.grid.width * 16), c.grid.width * 16);
    } else if (is("mtp_in")) {
      for (int r = 0; r < (int)c.grid.width; ++r) {
        const Mark m = get(c, 4, r * hcd);
        int t; memcpy(&t, c.at(3, (size_t)r * 4, 4), 4);
        put(c, 7, r * hid, Mark{m.pos + 1, t, mix(m.h, t)});
      }
    } else if (is("mtp_fuse_")) {
      mtp_decode += nt;
      for (int r = 0; r < nt; ++r) put(c, 8, r * hcd, get(c, 0, r * hid));
    } else if (is("df_copy2d")) {
      const Engine::DFP p = c.arg<Engine::DFP>(2);
      captured += p.rows;
      for (uint32_t r = 0; r < p.rows; ++r) put(c, 1, (size_t)r * p.dst_ld * 2, get(c, 0, (size_t)r * p.src_ld * 2));
    } else if (is("df_norm_b")) {
      const Engine::DFP p = c.arg<Engine::DFP>(3);
      for (uint32_t r = 0; r < p.rows; ++r) put(c, 2, (size_t)r * p.dst_ld * 2, get(c, 0, (size_t)r * p.src_ld * 2));
    } else if (is("df_qkv")) {
      const Engine::DFP p = c.arg<Engine::DFP>(9);
      if (p.side != 1) return;
      entered += p.rows;
      for (uint32_t r = 0; r < p.rows; ++r) {
        const size_t slot = (size_t)((p.pos0 + r) % p.W) * Engine::DF_SLOT_BYTES;
        const Mark k = get(c, 1, (size_t)r * 512), v = get(c, 2, (size_t)r * 512);
        put(c, 7, slot, Mark{(int)(p.pos0 + r), k.tok, mix(k.h, 1)});
        put(c, 8, slot, Mark{(int)(p.pos0 + r), v.tok, mix(v.h, 2)});
      }
    } else if (is("df_embed")) {
      ring = get(c, 3, 0).pos;  // the anchor token
    } else if (is("df_attn") && !is("df_attn_combine")) {
      const Engine::DFP p = c.arg<Engine::DFP>(7);
      for (uint32_t q = p.nctx >= p.W ? p.nctx + 1 - p.W : 0; q < p.nctx; ++q)
        for (int i : {1, 2}) {
          const Mark m = get(c, i, (size_t)(q % p.W) * Engine::DF_SLOT_BYTES);
          ring = mix(ring, mix(m.pos, m.h));
        }
    }
  }
};

// An engine around the toy model: one gated-delta layer, five attention layers (the drafter's taps), the MTP block, the
// DFlash drafter with a KV ring of W slots
static std::unique_ptr<Engine> cpu_engine(int W) {
  auto p = std::make_unique<Engine>();
  Engine& e = *p;
  Shape& S = e.S;
  S = builtin_shape();
  S.NLAYER = 6; S.VOCAB = 16; S.HID = 64; S.HCD = S.NHC * S.HID; S.PROJW = 8; S.PLE_LAYER = 1000;
  S.NVH = 2; S.DV = S.DK = 4; S.CONVK = 4; S.CONVD = 12; S.VALD = 8; S.PLE_CONVK = 3; S.NGRAM = 2; S.FFN = 64; S.NE = 8;
  e.dev = (id)[CpuDevice new]; e.queue = (id)e.dev; e.lib = (id)[CpuNamed new];
  e.maxctx = 512; e.nax = false; e.prefill_mode = 1;  // prompts in the decode kernels' 8-token passes
  e.krow = S.HD * 2; e.bkrow = S.IHD * 2; e.NSPLIT = (S.BUDGET + S.CR + e.kspl - 1) / e.kspl;
  auto mat = [&](int rows, int K) { QMat m; m.rows = rows; m.K = K; m.bits = e.bits; return m; };
  auto att = [&](Layer& l) { l.linear = false; l.k = mat(S.NKV * S.HD, S.HID); l.q = l.v = l.idx = mat(0, S.HID); l.att_idx = e.natt++; };
  e.L.resize(S.NLAYER);
  for (int i = 0; i < S.NLAYER; ++i) {
    if (i == 0) { e.L[i].linear = true; e.L[i].lin_idx = e.nlin++; }
    else att(e.L[i]);
  }
  att(e.mtpL);
  e.has_mtp = e.has_df = true;
  e.df_W = W; e.df_adapt = 0; e.df_k = 3;
  e.df_slot_of.assign(S.NLAYER + 1, -1);
  for (int s = 0; s < 5; ++s) e.df_slot_of[s + 1] = s;
  e.df_fc = mat(S.HID, 5 * S.HID);
  e.DL.resize(Engine::DF_LAYERS);
  for (auto& l : e.DL) {
    l.k = l.v = mat(256, S.HID); l.q = l.o = l.down = mat(0, S.HID);
    l.gate = l.up = l.akp = l.mkp = mat(0, S.HID);
  }
  e.alloc();
  return p;
}

// ------------------------------------------------------------------ the checks
int selftest_snap() {
  for (const char* k : {"QW_SNAP_BUDGET", "QW_SNAP_HEADROOM", "QW_DFSPLIT", "QW_DFTRACE", "QW_NULLK", "QW_SKIP"}) unsetenv(k);
  using RB = Engine::RecBuf;
  std::mt19937_64 g(7);
  int fail = 0;
  auto ok = [&](const std::string& what, bool c) { fail += !c; printf("%s %s\n", c ? "PASS" : "FAIL", what.c_str()); };

  // take_snapshot and restore_snapshot. Another request after the snapshot overwrites the DFlash KV ring (slot =
  // position % df_W) and the recurrent state, and moves df_n; a restore must give back every slot the drafter can read
  // before it rewrites it, the state, and the positions. Control: a restore that leaves the ring out must not pass.
  struct Case { const char* name; int W, n, dfn; };
  const Case cases[] = {{"ring wrapped (prompt 400, window 64)", 64, 400, 400},
                        {"ring not full (prompt 5, window 64)", 64, 5, 5},
                        {"drafter context behind the live state (df_n 77, n 80)", 64, 80, 77},
                        {"ring not full, drafter context behind (df_n 20, n 30)", 64, 30, 20},
                        {"ring not full, drafter context ahead (df_n 30, n 20)", 64, 20, 30}};
  for (const Case& c : cases) {
    const std::unique_ptr<Engine> p = cpu_engine(c.W);
    Engine& e = *p;
    const std::vector<id<MTLBuffer>> live = {e.dstate, e.dconv, e.pconv, e.hkeep, e.dfRK, e.dfRV};  // by RecBuf
    auto fill = [&](id<MTLBuffer> b) { for (size_t i = 0; i < b.length; ++i) ((uint8_t*)b.contents)[i] = (uint8_t)g(); };
    // what the next request can read before writing it: the recurrent state at slot cur, and the ring slots of
    // positions [M - W, M), M = max(df_n, n_tokens) (df_attn reads positions up to df_n, a prefill enters from n_tokens)
    auto view = [&] {
      std::vector<uint8_t> v;
      auto add = [&](RB b, size_t off, size_t n) { const uint8_t* s = (const uint8_t*)live[b].contents + off; v.insert(v.end(), s, s + n); };
      for (int l = 0; l < e.nlin; ++l) add(Engine::REC_DSTATE, ((size_t)l * NSLOT + e.cur) * e.state_bytes(), e.state_bytes());
      add(Engine::REC_DCONV, 0, live[Engine::REC_DCONV].length);
      add(Engine::REC_PCONV, 0, e.pconv_bytes());
      add(Engine::REC_HKEEP, 0, (size_t)e.S.HCD * 2);
      const int M = std::max(c.dfn, c.n);
      for (int q = std::max(0, M - c.W); q < M; ++q)
        for (int li = 0; li < Engine::DF_LAYERS; ++li)
          for (RB b : {Engine::REC_DFRK, Engine::REC_DFRV}) add(b, ((size_t)li * c.W + q % c.W) * Engine::DF_SLOT_BYTES, Engine::DF_SLOT_BYTES);
      return v;
    };
    for (bool control : {false, true}) {
      for (auto& b : live) fill(b);
      e.cur = 2; e.n_tokens = c.n; e.df_n = c.dfn; e.live_toks.assign(c.n, 9); e.nextlog.assign(4, 0.5f); e.mtp_gap = false;
      const std::vector<uint8_t> want = view();
      bool good = e.take_snapshot("a") > 0;
      if (control) e.find_snap("a")->df_slots = 0;
      for (int run = 0; run < 2; ++run) {
        for (RB b : {Engine::REC_DFRK, Engine::REC_DFRV}) fill(live[b]);
        for (RB b : {Engine::REC_DSTATE, Engine::REC_DCONV, Engine::REC_PCONV, Engine::REC_HKEEP}) fill(live[b]);
        e.n_tokens = e.df_n = c.n + 6; e.live_toks.assign(e.n_tokens, 3); e.nextlog.assign(4, 1.f); e.mtp_gap = true;
        e.restore_snapshot(*e.find_snap("a"));
        good = good && e.n_tokens == c.n && e.df_n == c.dfn && e.live_toks == std::vector<int>(c.n, 9) &&
               e.nextlog == std::vector<float>(4, 0.5f) && !e.mtp_gap && view() == want;
      }
      ok(std::string(c.name) + (control ? ": control without the ring fails" : ": restore twice gives back what the drafter reads"),
         control ? !good : good);
      e.drop_snap("a");
    }
  }
  {  // the layout: contiguous in rec, its sum is rec_bytes, the ring only with a drafter; without the ring it is delta
     // states, conv states, PLE conv state, MTP row
    const std::unique_ptr<Engine> p = cpu_engine(64);
    Engine& e = *p;
    const std::vector<Engine::RecPart> L = e.rec_layout(64);
    size_t o = 0;
    bool contig = true;
    for (auto& x : L) { contig = contig && x.rec == o; o += x.size; }
    ok("layout contiguous, sums to rec_bytes, 10 ring parts", contig && o == e.rec_bytes(64) &&
       std::count_if(L.begin(), L.end(), [](const Engine::RecPart& x) { return x.buf >= Engine::REC_DFRK; }) == 2 * Engine::DF_LAYERS);
    const size_t old = (size_t)e.nlin * e.state_bytes() + (size_t)e.nlin * (e.S.CONVK - 1) * e.S.CONVD * 2 + e.pconv_bytes() + e.S.HCD * 2;
    e.has_df = false;
    ok("no drafter: no ring in a snapshot", e.rec_bytes(64) == old && e.df_snap_slots() == 0);
    e.has_df = true;
    struct Slots { int n, dfn, want; };
    bool count = true;
    for (const Slots& x : {Slots{0, 0, 0}, {5, 5, 5}, {30, 20, 30}, {20, 30, 30}, {63, 63, 63}, {64, 64, 64}, {65, 65, 64}, {400, 397, 64}}) {
      e.n_tokens = x.n; e.df_n = x.dfn;
      count = count && e.df_snap_slots() == x.want;
    }
    ok("a snapshot keeps the ring slots of every position held, and no others", count);
    e.df_W = 2048; e.n_tokens = 16384; e.df_n = 16384;
    ok("16K context: the whole ring, 10,485,760 bytes", e.df_snap_slots() == 2048 && e.rec_bytes(2048) - e.rec_bytes(0) == 10485760);
  }

  // Cache history: a conversation whose first reply stays in the live state (eryth server --cache-generated), then a
  // greedy reply with a margin. An older request ran before it, or none did: the same tokens, whatever drafted the
  // first reply. The toy's drafts always pass the margin, so a drafter that reads one stale entry changes the output.
  struct Draft { const char* name; float temp; int spec, mtp, df; };
  const Draft dflash{"DFlash", 0, 0, 0, 3}, mtp2{"MTP", 0, 0, 2, 0}, mtp1{"MTP, 1 draft", 0, 0, 1, 0};
  const Draft firsts[] = {{"sampled", 0.8f, 0, 0, 0}, {"sampled, MTP drafts", 0.8f, 0, 1, 0}, {"prompt lookup", 0, 3, 0, 0},
                          mtp2, mtp1, {"undrafted", 0, 0, 0, 0}, dflash};
  const std::unique_ptr<Engine> pe = cpu_engine(64);
  Engine& e = *pe;
  Toy toy{e};
  g_kernel = [&](const CpuCall& c) { toy.run(c); };
  auto margin = [&](double m) { e.fast_margin = m; e.margin_mtp = e.margin_df = m > 0; };
  auto prompt = [](int n, uint64_t seed) { std::vector<int> v(n); for (int i = 0; i < n; ++i) v[i] = (int)(mix(seed, i) % 16); return v; };
  auto gen = [&](const Draft& d, int n) {
    Engine::SampleP sp; sp.temperature = d.temp; sp.seed = 5;
    bool hit = false;
    e.df_k = d.df;
    return e.live_generate(n, sp, {}, hit, d.spec, d.mtp);
  };
  auto older = [&](int k) {  // k 0: nothing ran before
    e.reset();
    for (id<MTLBuffer> b : {e.dfRK, e.dfRV}) memset(b.contents, 0, b.length);
    for (int a = 0; a < e.natt; ++a) memset(e.Kc[a].contents, 0, e.Kc[a].length);
    if (k) { e.live_prefill(prompt(150, 100 + k)); gen(dflash, 20); gen(mtp2, 20); e.reset(); }
  };
  for (const Draft& second : {dflash, mtp2})
    for (const Draft& first : firsts)
      // within the window; 65: the last token is fed alone next to 64 waiting rows; more rows than wait at once
      for (int n1 : {9, 30, 65, 100}) {
        std::vector<int> want1, want2, plain, fresh;
        bool same = true;
        for (int k = 0; k < 3; ++k) {
          margin(2);
          older(k);
          e.live_prefill(prompt(20, 1));
          const std::vector<int> r1 = gen(first, n1);
          e.live_prefill(prompt(5, 2));
          const std::vector<int> toks = e.live_toks;
          if (k == 1) {  // through a snapshot: another request runs, then the conversation goes on
            e.take_snapshot("c"); e.reset(); e.live_prefill(prompt(90, 9)); gen(dflash, 20);
            e.restore_snapshot(*e.find_snap("c")); e.drop_snap("c");
          }
          const std::vector<int> r2 = gen(second, 40);
          if (!k) {
            want1 = r1; want2 = r2;
            older(2); e.live_prefill(toks); fresh = gen(second, 40);
            margin(0); older(0); e.live_prefill(toks); plain = gen({"plain", 0, 0, 0, 0}, 40);
          }
          same = same && r1 == want1 && r2 == want2;
        }
        const std::string what = std::string(first.name) + " reply of " + std::to_string(n1) + ", then " + second.name;
        ok(what + ": the output does not depend on older requests", same && want2.size() == 40);
        // the reply in the state drafts as if it had been part of the prompt; an MTP head that misses it takes no margin
        const bool gap = second.mtp && first.df;
        ok(what + (gap ? ": plain greedy tokens (no MTP entries for the reply)" : ": as after a prefill of the same tokens, lossy"),
           gap ? want2 == plain : want2 == fresh && want2 != plain);
      }
  // a reply that ends at a stop token, continued with no prefill between: the context ends with the reply
  margin(2);
  for (const Draft& first : firsts) {
    bool same = true;
    int stops = 0;
    for (int stop : {1, 5, 9, 13}) {
      Engine::SampleP sp; sp.temperature = first.temp; sp.seed = 5;
      bool hit = false;
      older(1); e.live_prefill(prompt(20, 1)); e.df_k = first.df;
      e.live_generate(90, sp, {stop}, hit, first.spec, first.mtp);
      stops += hit;
      const std::vector<int> toks = e.live_toks, r = gen(dflash, 40);
      older(2); e.live_prefill(toks);
      same = same && r == gen(dflash, 40);
    }
    ok(std::string(first.name) + " reply ended by a stop token, then DFlash: as after a prefill of the same tokens", same && stops);
  }
  // without a margin (every default) those loops capture and enter nothing for the drafter
  // (nor with one that DFlash requests do not get: the fast-lossy preset's, for MTP drafts)
  for (bool mtp_only : {false, true})
    for (const Draft& first : firsts) {
      if (first.df) continue;
      margin(mtp_only ? 2 : 0); e.margin_df = false;
      older(0); e.live_prefill(prompt(20, 1));
      toy.captured = toy.entered = 0;
      gen(first, 30);
      ok(std::string(first.name) + (mtp_only ? " reply with a margin for MTP drafts only" : " reply without a margin") +
         ": nothing captured or entered for the drafter", !toy.captured && !toy.entered);
    }

  // The prompt cache (eryth server): a prompt continued from a snapshot of its first part, both parts through the batched
  // path, gives what the prompt in one call gives. The MTP entry of the first part's last token waits for the token
  // after it, so it is written when the second part arrives: with a margin by the batched kernels, as in one call.
  // Without a margin it cannot change the output, and the decode kernels write it.
  e.prefill_mode = 2;
  for (const Draft& d : {mtp2, mtp1, dflash}) {
    bool same = true;
    margin(2);
    for (int cut : {1, 5, 40}) {
      const std::vector<int> all = prompt(90, 11), a(all.begin(), all.end() - cut), b(all.end() - cut, all.end());
      older(1); e.live_prefill(all);
      const std::vector<int> whole = gen(d, 40);
      older(2); e.live_prefill(a); e.take_snapshot("c"); gen(d, 20); e.restore_snapshot(*e.find_snap("c")); e.drop_snap("c");
      e.live_prefill(b);
      same = same && gen(d, 40) == whole && whole.size() == 40;
    }
    ok(std::string("a prompt continued from a snapshot, then ") + d.name + ": as after one prefill", same);
  }
  for (bool m : {false, true}) {
    margin(m ? 2 : 0);
    older(0); e.live_prefill(prompt(20, 1));
    toy.mtp_decode = toy.mtp_batched = 0;
    e.live_prefill(prompt(6, 2));  // enters positions 19 to 24
    ok(m ? "with a margin the batched kernels write the waiting MTP entry" : "without a margin the decode kernels write the waiting MTP entry",
       m ? toy.mtp_decode == 0 && toy.mtp_batched == 6 : toy.mtp_decode == 1 && toy.mtp_batched == 5);
  }
  g_kernel = nullptr;
  printf("selftest-snap: %s\n", fail ? "FAILED" : "ok");
  return fail ? 1 : 0;
}
