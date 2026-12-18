// attn_check: the batched prefill attention kernels against each other and against a float64 reference.
//   attn_check SRC POS0 NT [--sparse] [--share F] [--reps R] [-DNAME=V ...]   (SRC: build/kernels.metal)
// The kernels need the model's shape macros among the -D arguments: $(build/eryth shape-macros).
// Random bf16 q, K, V (and a random top-k block selection with --sparse, POS0 + NT > 2048) for NT tokens at
// positions POS0.., then attn_decode_8 + attn_combine_8 (reference kernels) and attn_mma_p + attn_combine_p; prints
// each one's max |error| against float64 and the time of each attention kernel.
// build: clang++ -std=c++17 -O2 -fobjc-arc -framework Metal -framework Foundation tools/attn_check.mm -o attn_check
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

struct StepP { int pos0, nt, cur, smode, nslot, chain, maxctx, write_logits, commit_m, ntmax; };
static uint16_t f2b(float f) { uint32_t u; memcpy(&u, &f, 4); u += 0x7fff + ((u >> 16) & 1); return u >> 16; }
static float b2f(uint16_t b) { uint32_t u = (uint32_t)b << 16; float f; memcpy(&f, &u, 4); return f; }
static void die(const char* m) { fprintf(stderr, "attn_check: %s\n", m); exit(1); }

int main(int argc, char** argv) {
  @autoreleasepool {
    if (argc < 4) die("usage: attn_check SRC POS0 NT [--sparse] [--share F] [--reps R] [-DNAME=V ...]");
    const int POS0 = atoi(argv[2]), NT = atoi(argv[3]);
    bool sparse = false; int reps = 5; double share = 0;
    NSMutableDictionary* macros = @{@"MODEL_BITS" : @4, @"NSG" : @4, @"DX" : @0x721301}.mutableCopy;
    for (int i = 4; i < argc; ++i) {
      std::string a = argv[i];
      if (a == "--sparse") sparse = true;
      else if (a == "--reps" && i + 1 < argc) reps = atoi(argv[++i]);
      else if (a == "--share" && i + 1 < argc) share = atof(argv[++i]);
      else if (a.rfind("-D", 0) == 0) {
        std::string d = a.substr(2); size_t e = d.find('=');
        macros[[NSString stringWithUTF8String:d.substr(0, e).c_str()]] = e == std::string::npos ? @1 : (id)@(atoll(d.substr(e + 1).c_str()));
      }
    }
    const int NQH = 16, NKV = 2, HD = 256, QPD = 8192, CR = 4, BTOPK = 512, BUDGET = 2048, KS = 64;
    int KSP = 256;
    if (macros[@"KSP"]) KSP = [macros[@"KSP"] intValue];
    const int NSPLIT = (BUDGET + CR + KS - 1) / KS, NSP = (BUDGET + CR + KSP - 1) / KSP;
    const int maxctx = ((POS0 + NT + 255) / 256) * 256;
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    NSError* err = nil;
    NSString* src = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:argv[1]] encoding:NSUTF8StringEncoding error:&err];
    if (!src) die("cannot read SRC");
    MTLCompileOptions* opt = [MTLCompileOptions new];
    opt.preprocessorMacros = macros; opt.languageVersion = MTLLanguageVersion3_2; opt.mathMode = MTLMathModeSafe;
    opt.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsFast;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opt error:&err];
    if (!lib) { fprintf(stderr, "%s\n", err.localizedDescription.UTF8String); die("compile failed"); }
    auto pso = [&](const char* n) {
      id<MTLFunction> f = [lib newFunctionWithName:@(n)];
      if (!f) die(n);
      id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:f error:&err];
      if (!p) die("pipeline");
      return p;
    };
    id<MTLComputePipelineState> pdec = pso("attn_decode_8"), pcomb = pso("attn_combine_8"), pmma = pso("attn_mma_p"),
                                pcombp = pso("attn_combine_p");
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    auto mk = [&](size_t bytes) { return [dev newBufferWithLength:std::max<size_t>(bytes, 16) options:MTLResourceStorageModeShared]; };
    id<MTLBuffer> bQ = mk((size_t)NT * NQH * HD * 2), bK = mk((size_t)NKV * maxctx * HD * 2), bV = mk((size_t)NKV * maxctx * HD * 2);
    id<MTLBuffer> bSel = mk((size_t)NT * BTOPK * 4), bO = mk((size_t)NT * NQH * NSPLIT * HD * 4), bML = mk((size_t)NT * NQH * NSPLIT * 2 * 4);
    id<MTLBuffer> bQr = mk((size_t)NT * QPD * 2), bX1 = mk((size_t)NT * 4096 * 2), bX2 = mk((size_t)NT * 4096 * 2);
    uint16_t* q = (uint16_t*)bQ.contents; uint16_t* k = (uint16_t*)bK.contents; uint16_t* v = (uint16_t*)bV.contents;
    // q of attention scale (the engine's q is RMS-normed: entries ~1), keys ~1, so scores ~ N(0, 1) * 16 * 0.0625
    for (size_t i = 0; i < (size_t)NT * NQH * HD; ++i) q[i] = f2b(nd(rng) * 0.5f);
    for (size_t i = 0; i < (size_t)NKV * maxctx * HD; ++i) { k[i] = f2b(nd(rng)); v[i] = f2b(nd(rng)); }
    uint16_t* qr = (uint16_t*)bQr.contents;
    for (size_t i = 0; i < (size_t)NT * QPD; ++i) qr[i] = f2b(nd(rng));
    int* sel = (int*)bSel.contents;
    for (int t = 0; t < NT; ++t) {
      int p = POS0 + t, nb = (p + 1) / CR;
      if (nb > BTOPK) {
        // the engine's idx_topk lists are ascending; --same: every token the same blocks (best case for caches),
        // else each token keeps a fraction SHARE of the previous token's blocks and draws the rest anew
        std::vector<int> all(nb); for (int b = 0; b < nb; ++b) all[b] = b;
        std::shuffle(all.begin(), all.end(), rng);
        std::vector<int> cur(all.begin(), all.begin() + BTOPK);
        if (t > 0 && share > 0) {
          std::vector<int> prev(sel + (t - 1) * BTOPK, sel + t * BTOPK);
          std::shuffle(prev.begin(), prev.end(), rng);
          int keep = (int)(share * BTOPK);
          std::vector<char> used(nb, 0);
          cur.clear();
          for (int i = 0; i < keep; ++i) { cur.push_back(prev[i]); used[prev[i]] = 1; }
          for (int b : all) { if ((int)cur.size() == BTOPK) break; if (!used[b]) { cur.push_back(b); used[b] = 1; } }
        }
        std::sort(cur.begin(), cur.end());
        for (int i = 0; i < BTOPK; ++i) sel[t * BTOPK + i] = cur[i];
      }
    }
    if (sparse && (POS0 + 1) / CR <= BTOPK) fprintf(stderr, "note: POS0 below the sparse range, tokens there run dense\n");
    StepP sp{POS0, NT, 0, 0, 0, 0, maxctx, 0, 0, NT};
    id<MTLCommandQueue> cq = [dev newCommandQueue];
    auto run = [&](bool mma, id<MTLBuffer> X, double* ms) {
      double best = 1e30;
      for (int r = 0; r < reps; ++r) {
        id<MTLCommandBuffer> cb = [cq commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:mma ? pmma : pdec];
        [e setBuffer:bQ offset:0 atIndex:0]; [e setBuffer:bK offset:0 atIndex:1]; [e setBuffer:bV offset:0 atIndex:2];
        [e setBuffer:bSel offset:0 atIndex:3]; [e setBuffer:bO offset:0 atIndex:4]; [e setBuffer:bML offset:0 atIndex:5];
        [e setBytes:&sp length:sizeof(sp) atIndex:6];
        [e dispatchThreadgroups:MTLSizeMake((size_t)NT * NKV * (mma ? NSP : NSPLIT), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
        best = std::min(best, (cb.GPUEndTime - cb.GPUStartTime) * 1e3);
      }
      *ms = best;
      id<MTLCommandBuffer> cb = [cq commandBuffer];
      id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
      [e setComputePipelineState:mma ? pcombp : pcomb];
      [e setBuffer:bO offset:0 atIndex:0]; [e setBuffer:bML offset:0 atIndex:1]; [e setBuffer:bQr offset:0 atIndex:2]; [e setBuffer:X offset:0 atIndex:3];
      [e dispatchThreadgroups:MTLSizeMake((size_t)NT * NQH, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
    };
    double ms1, ms2;
    run(false, bX1, &ms1); run(true, bX2, &ms2);
    // float64 reference: softmax(q.k * 0.0625) . v * sigmoid(gate), over the same key list
    const uint16_t* x1 = (const uint16_t*)bX1.contents; const uint16_t* x2 = (const uint16_t*)bX2.contents;
    double e1 = 0, e2 = 0, d12 = 0, ref_max = 0; size_t nbits = 0, n = 0;
    std::vector<int> keys;
    for (int t = 0; t < NT; t += std::max(1, NT / 64)) {
      int p = POS0 + t, nb = (p + 1) / CR; bool sp_ = nb > BTOPK;
      keys.clear();
      if (sp_) { for (int i = 0; i < BTOPK; ++i) for (int c = 0; c < CR; ++c) keys.push_back(sel[t * BTOPK + i] * CR + c);
                 for (int j = nb * CR; j <= p; ++j) keys.push_back(j); }
      else for (int j = 0; j <= p; ++j) keys.push_back(j);
      for (int h = 0; h < NQH; ++h) {
        int kvh = h / 8;
        std::vector<double> s(keys.size()); double mx = -1e300;
        for (size_t i = 0; i < keys.size(); ++i) {
          double a = 0; const uint16_t* kr = k + ((size_t)kvh * maxctx + keys[i]) * HD;
          for (int d = 0; d < HD; ++d) a += (double)b2f(q[((size_t)t * NQH + h) * HD + d]) * b2f(kr[d]);
          s[i] = a * 0.0625; mx = std::max(mx, s[i]);
        }
        double L = 0; for (auto& x : s) { x = std::exp(x - mx); L += x; }
        for (int d = 0; d < HD; ++d) {
          double o = 0;
          for (size_t i = 0; i < keys.size(); ++i) o += s[i] * b2f(v[((size_t)kvh * maxctx + keys[i]) * HD + d]);
          double g = b2f(qr[(size_t)t * QPD + h * 512 + HD + d]);
          double ref = o / L * (1.0 / (1.0 + std::exp(-g)));
          size_t idx = (size_t)t * 4096 + h * HD + d;
          double a1 = b2f(x1[idx]), a2 = b2f(x2[idx]);
          e1 = std::max(e1, std::fabs(a1 - ref)); e2 = std::max(e2, std::fabs(a2 - ref)); d12 = std::max(d12, std::fabs(a1 - a2));
          ref_max = std::max(ref_max, std::fabs(ref)); nbits += x1[idx] != x2[idx]; ++n;
        }
      }
    }
    printf("pos0 %d nt %d: attn_decode %.3f ms, attn_mma_p %.3f ms | max err vs f64: decode %.3g, mma %.3g; max |decode-mma| %.3g; "
           "bf16 outputs differing %zu/%zu (max |ref| %.3g)\n", POS0, NT, ms1, ms2, e1, e2, d12, nbits, n, ref_max);
  }
  return 0;
}
