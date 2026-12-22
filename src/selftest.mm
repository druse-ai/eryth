// Self-tests that need no model (`eryth selftest-*`).
#include "cli.h"
#include "json_constraint.h"
#include "glimmer.h"

// Distribution check for speculative sampling (no GPU): drafts drawn from q, accepted or replaced by spec_accept
// against p, must come out distributed as p, and the accept rate must be sum_i min(p_i, q_i). Synthetic logits; q is
// p plus noise, with extra mass on tokens p does not have, so both the accept and the replacement path run.
int selftest_spec() {
  const Shape sh = builtin_shape();  // no model: Qwen4-35B-A3B's shapes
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
  // spec_accept_sparse: q over 16 candidates (one token twice, two outside p's top_k) and a one-hot q (prompt lookup)
  {
    Engine::SampleP sp = a;
    Engine::Dist P = Engine::dist(lp.data(), sh.VOCAB, sp);
    std::vector<double> pv = Engine::dense(P, sh.VOCAB);
    int qi[16];
    float qp[16], qt = 0;
    for (int k = 0; k < 16; ++k) { qi[k] = k < 14 ? 1000 + 3 * k : 1064 + k; qp[k] = 1.f + (float)(k % 5); qt += qp[k]; }
    qi[15] = qi[0];
    for (float& x : qp) x /= qt;
    const int one_tok = P.idx[1];
    const float one = 1.f;
    for (int pass = 0; pass < 2; ++pass) {
      const int* q_i = pass ? &one_tok : qi;
      const float* q_p = pass ? &one : qp;
      const int nq = pass ? 1 : 16;
      std::vector<int> cnt(sh.VOCAB, 0), base(sh.VOCAB, 0);
      int acc = 0;
      for (int n = 0; n < N; ++n) {
        std::uniform_real_distribution<double> ud(0.0, 1.0);
        double u = ud(g);
        int k = 0;
        for (; k < nq - 1; ++k) { u -= q_p[k]; if (u < 0) break; }
        const int d = q_i[k];
        int r = -1;
        if (Engine::spec_accept_sparse(P, q_i, q_p, nq, d, g, &r)) { ++acc; ++cnt[d]; } else ++cnt[r];
        ++base[Engine::draw(P, g)];
      }
      double tv = 0, tv_base = 0, overlap = 0;
      std::vector<double> qv(sh.VOCAB, 0.0);
      for (int k = 0; k < nq; ++k) qv[q_i[k]] += q_p[k];
      for (int i = 0; i < sh.VOCAB; ++i) {
        tv += fabs(cnt[i] / (double)N - pv[i]); tv_base += fabs(base[i] / (double)N - pv[i]); overlap += std::min(pv[i], qv[i]);
      }
      tv /= 2; tv_base /= 2;
      const double ar = acc / (double)N;
      const bool ok = tv < 2.5 * tv_base + 1e-3 && fabs(ar - overlap) < 0.003;
      fail += !ok;
      printf("%s %-36s TV(out, p) %.5f (plain draws from p: %.5f), accept %.4f (expected %.4f)\n", ok ? "PASS" : "FAIL",
             pass ? "sparse q, one token (lookup)" : "sparse q, 16 candidates", tv, tv_base, ar, overlap);
    }
  }
  return fail ? 1 : 0;
}

// Sampling edge cases (no GPU): temperatures at the ends of the float range and logits that are not finite give a valid
// token and finite weights, and ordinary settings the distribution they always gave.
int selftest_dist() {
  const Shape sh = builtin_shape();  // no model: Qwen4-35B-A3B's shapes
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
int selftest_store(const std::string& path) {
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
int selftest_nan(const char* file) {
  const Shape sh = builtin_shape();  // no model: Qwen4-35B-A3B's shapes
  @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) die("no Metal device");
    NSString* src = file ? [NSString stringWithContentsOfFile:@(file) encoding:NSUTF8StringEncoding error:nil]
                         : [[NSString alloc] initWithBytes:kernels_metal length:kernels_metal_len encoding:NSUTF8StringEncoding];
    if (!src) die("cannot read %s", file);
    const int nsg = 2, dxv = 0x721301;
    MTLCompileOptions* opt = [MTLCompileOptions new];
    NSMutableDictionary* mac = @{@"MODEL_BITS" : @4, @"NSG" : @(nsg), @"EXP" : @0, @"GUSG" : @4, @"GUR" : @2, @"MDSG" : @8, @"HSPLIT" : @4,
                                    @"KV8" : @0, @"KS" : @64, @"BK8" : @0, @"QBK" : @32, @"DX" : @(dxv), @"PUNIQ" : @1}.mutableCopy;
    shape_macros(sh, mac);
    opt.preprocessorMacros = mac;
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
int selftest_bk8() {
  const Shape sh = builtin_shape();  // no model: Qwen4-35B-A3B's shapes
  @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    NSString* src = [[NSString alloc] initWithBytes:kernels_metal length:kernels_metal_len encoding:NSUTF8StringEncoding];
    MTLCompileOptions* opt = [MTLCompileOptions new];
    NSMutableDictionary* mac = @{@"MODEL_BITS" : @4, @"NSG" : @2, @"EXP" : @0, @"GUSG" : @4, @"MDSG" : @8, @"HSPLIT" : @4,
                                    @"KV8" : @1, @"KS" : @64, @"BK8" : @1, @"QBK" : @32, @"DX" : @0x1301}.mutableCopy;
    shape_macros(sh, mac);
    opt.preprocessorMacros = mac;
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

// CPU-only mock verify rows. Each choice ranks a forbidden proposal first and a scripted
// token second. The shared JSON sampler must reject the proposal even at top_k = 1.
int selftest_json(const std::string& model) {
  std::string line;
  if (!std::getline(std::cin, line)) return 1;
  ServeReq q(line);
  auto gr = gen_req(q, Glimmer::NTMAX - 1);
  auto choices = q.ints("choices");
  const int n = (int)q.inum("vocab", 0, 1, 1 << 24);
  const int draft = (int)q.inum("proposal", -1, 0, n - 1);
  const int prompt_end = (int)q.inum("prompt_end", -1, 0, n - 1);
  JsonConstraint grammar;
  if (!q.bad.empty() || draft < 0 || !grammar.init(model, n, line, prompt_end)) return 1;
  std::vector<float> row(n);
  std::vector<int> ids;
  std::mt19937_64 rng(1);
  size_t index = 0;
  int batch = 0;
  while ((int)ids.size() < gr.maxn) {
    int run[Glimmer::NTMAX];
    int count = grammar.forced(run, std::min(Glimmer::NTMAX, gr.maxn - (int)ids.size()));
    batch = std::max(batch, count);
    if (count == 0) {
      if (index >= choices.size()) break;
      int want = choices[index++];
      if (want < 0 || want >= n) return 1;
      std::fill(row.begin(), row.end(), -100.f);
      row[want] = 0;
      row[draft] = 100;
    }
    for (int i = 0; i < std::max(count, 1); ++i) {
      int id = grammar.choose(row.data(), n, gr.p, rng);
      if (id != (count ? run[i] : choices[index - 1])) return 1;
      ids.push_back(id);
      if (std::find(gr.stop_ids.begin(), gr.stop_ids.end(), id) != gr.stop_ids.end()) {
        printf("{\"ids\":%s,\"longest_run\":%d}\n", jints(ids).c_str(), batch);
        return 0;
      }
    }
  }
  return 1;
}
