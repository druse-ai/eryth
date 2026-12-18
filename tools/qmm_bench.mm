// Standalone benchmark and bit-identity check for the batched-prefill matmul kernels (kernels.metal qmm*): runs a
// reference kernel and candidate kernels on the same random 4-bit (MLX affine, group 64) weights and bf16
// activations, prints GPU us per call and TFLOPS, and whether each candidate's output is byte-identical to the
// reference's. Grouped (MoE) kernels get a random top-8 routing of M tokens over 256 experts, grouped by expert in
// tiles as moe_group_p builds them (tile rows = the kernel's BM).
//
// build: clang++ -std=c++17 -O2 -fobjc-arc -framework Metal -framework Foundation tools/qmm_bench.mm -o qmm_bench
// usage: qmm_bench SRC MODE M N K REF CAND... [-DNAME=VALUE ...] [--reps R]
//        qmm_bench peak [half|float|bfloat]   simdgroup MMA throughput with the operands in registers
//   SRC   build/kernels.metal (build.sh: kernels.metal + kernels_sg.metal); compiled as the engine compiles it
//         (Metal 3.2, safe math, MODEL_BITS 4, NSG 4 unless given with -D); the kernels need the model's shape
//         macros among the -D arguments: $(build/eryth shape-macros)
//   MODE  x: Y[M][N] = X[M][K] W[N][K]^T, bf16 out (qmm_x, EM 0)
//         gu: shared-expert gate/up + SwiGLU (qmm_gu, EM 2); N = FFN, W2 = up
//         gug: routed experts gate/up + SwiGLU, grouped (qmm_gug); N = FFN, K = hidden; M tokens x 8 experts
//         dng: routed experts down, grouped (qmm_dng); N = hidden, K = FFN
//         hc: hyper-connection norm + projection (qmm_hc, XM 1, EM 1): X = H rows of K = 4 x 2048, fp32 out
//         mix: hyper-connection mix (qmm_mix, XM 2): X = fp32 rows of 260 (K = 256 used), bf16 out
//   --ks S  split K in S slices (fp32 partials; the partials are compared)
//   REF, CAND  kernel host names, each NAME[:BM[:COLS[:THREADS]]]: BM rows per threadgroup (grid y; grouped: the
//         tile size), COLS output columns per threadgroup (grid x), THREADS per threadgroup. Defaults 64:64:128
//         (gu/gug: COLS 32).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

struct QP {
  uint64_t ew, es;
  uint32_t M, N, K, ldx, ldy;
  uint32_t xmul, xadd, ymul, yadd, xdiv;
  uint32_t ks;
};
struct Kern { std::string name; int bm, cols, threads; id<MTLComputePipelineState> ps; };

static uint16_t f2bf(float f) { uint32_t u; memcpy(&u, &f, 4); u += 0x7fff + ((u >> 16) & 1); return (uint16_t)(u >> 16); }
static void die(const char* m) { fprintf(stderr, "qmm_bench: %s\n", m); exit(1); }

int main(int argc, char** argv) {
  @autoreleasepool {
    if (argc >= 2 && std::string(argv[1]) == "peak") {  // MMA throughput with operands in registers (no loads)
      id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
      const char* pt = argc >= 3 ? argv[2] : "half";  // operand type: half, float or bfloat
      std::string pts = pt;
      std::string psrc = "#include <metal_stdlib>\nusing namespace metal;\n#define PEAKT simdgroup_matrix<" + pts +
        ", 8, 8>\n#define PEAKF(x) make_filled_simdgroup_matrix<" + pts + ", 8, 8>((" + pts + ")(x))\n" +
        std::string(
        "kernel void peak(device float* out [[buffer(0)]], uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]]) {\n"
        "  PEAKT a[4], b[4]; simdgroup_float8x8 c[4][4];\n"
        "  for (int i = 0; i < 4; ++i) { a[i] = PEAKF(0.001f * (tg + i)); b[i] = PEAKF(0.002f * (sg + i)); }\n"
        "  for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) c[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);\n"
        "  for (int it = 0; it < 1024; ++it) for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) simdgroup_multiply_accumulate(c[i][j], a[i], b[j], c[i][j]);\n"
        "  float s = 0.f; for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) s += c[i][j].thread_elements()[0];\n"
        "  if (s == 12345.f) out[0] = s;\n}\n");
      NSString* ps = [NSString stringWithUTF8String:psrc.c_str()];
      NSError* err = nil;
      id<MTLLibrary> l = [dev newLibraryWithSource:ps options:nil error:&err];
      if (!l) { fprintf(stderr, "%s\n", err.localizedDescription.UTF8String); return 1; }
      id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:[l newFunctionWithName:@"peak"] error:&err];
      id<MTLBuffer> o = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
      id<MTLCommandQueue> q = [dev newCommandQueue];
      const int ntg = 40 * 64;
      for (int r = 0; r < 4; ++r) {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:p]; [e setBuffer:o offset:0 atIndex:0];
        [e dispatchThreadgroups:MTLSizeMake(ntg, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
        double t = cb.GPUEndTime - cb.GPUStartTime, fl = 2.0 * 512 * 16 * 1024 * 4.0 * ntg;
        printf("peak: %.3f ms, %.2f TFLOPS (%s x %s -> float simdgroup MMA)\n", t * 1e3, fl / t / 1e12, pt, pt);
      }
      return 0;
    }
    if (argc < 7) die("usage: qmm_bench SRC MODE M N K REF CAND... [-DNAME=VALUE ...] [--reps R]");
    std::string srcp = argv[1], mode = argv[2];
    const int M = atoi(argv[3]), N = atoi(argv[4]), K = atoi(argv[5]);
    int reps = 20, ksl = 1;
    NSMutableDictionary* macros = @{@"MODEL_BITS" : @4, @"NSG" : @4}.mutableCopy;
    std::vector<Kern> ks;
    const bool grouped = mode == "gug" || mode == "dng", em2 = mode == "gu" || mode == "gug";
    for (int i = 6; i < argc; ++i) {
      std::string a = argv[i];
      if (a == "--reps" && i + 1 < argc) { reps = atoi(argv[++i]); continue; }
      if (a == "--ks" && i + 1 < argc) { ksl = atoi(argv[++i]); continue; }
      if (a.rfind("-D", 0) == 0) {
        std::string d = a.substr(2); size_t e = d.find('=');
        NSString* k = [NSString stringWithUTF8String:d.substr(0, e).c_str()];
        macros[k] = e == std::string::npos ? @1 : (id)@(atoll(d.substr(e + 1).c_str()));
        continue;
      }
      Kern k{a, grouped ? 32 : 64, em2 ? 32 : 64, 128, nil};
      size_t c1 = a.find(':');
      if (c1 != std::string::npos) {
        k.name = a.substr(0, c1);
        int v[3] = {k.bm, k.cols, k.threads}, n = 0;
        std::string rest = a.substr(c1 + 1);
        size_t p = 0;
        while (n < 3 && p <= rest.size()) {
          size_t q = rest.find(':', p); if (q == std::string::npos) q = rest.size();
          if (q > p) v[n] = atoi(rest.substr(p, q - p).c_str());
          ++n; p = q + 1;
        }
        k.bm = v[0]; k.cols = v[1]; k.threads = v[2];
      }
      ks.push_back(k);
    }
    if (ks.size() < 1) die("no kernels");
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    NSError* err = nil;
    NSString* src = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:srcp.c_str()] encoding:NSUTF8StringEncoding error:&err];
    if (!src) die("cannot read SRC");
    MTLCompileOptions* opt = [MTLCompileOptions new];
    opt.preprocessorMacros = macros;
    opt.languageVersion = MTLLanguageVersion3_2;
    opt.mathMode = MTLMathModeSafe;
    opt.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsFast;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opt error:&err];
    if (!lib) { fprintf(stderr, "%s\n", err.localizedDescription.UTF8String); die("compile failed"); }
    for (auto& k : ks) {
      id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithUTF8String:k.name.c_str()]];
      if (!f) { fprintf(stderr, "no kernel %s\n", k.name.c_str()); exit(1); }
      k.ps = [dev newComputePipelineStateWithFunction:f error:&err];
      if (!k.ps) die("pipeline failed");
    }
    // problem
    const int NE = 256, TOPK = 8, nmat = grouped ? NE : 1;
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.f, 1.f);
    const size_t wpr = (size_t)K * 4 / 32, G = K / 64;
    auto mkw = [&](size_t rows) {
      id<MTLBuffer> w = [dev newBufferWithLength:rows * wpr * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> s = [dev newBufferWithLength:rows * G * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> b = [dev newBufferWithLength:rows * G * 2 options:MTLResourceStorageModeShared];
      uint32_t* wp = (uint32_t*)w.contents; uint16_t* sp = (uint16_t*)s.contents; uint16_t* bp = (uint16_t*)b.contents;
      for (size_t i = 0; i < rows * wpr; ++i) wp[i] = rng();
      for (size_t i = 0; i < rows * G; ++i) { float sc = 0.002f + 0.01f * std::fabs(nd(rng)); sp[i] = f2bf(sc); bp[i] = f2bf(-7.5f * sc + 0.003f * nd(rng)); }
      return std::vector<id<MTLBuffer>>{w, s, b};
    };
    const size_t wrows = (size_t)nmat * N;
    auto W1 = mkw(wrows);
    auto W2 = em2 ? mkw(wrows) : W1;
    // activations and routing
    size_t xrows, yrows, ldx = K, ldy = N;
    std::vector<int> list, cnt(NE, 0);
    QP q{0, 0, (uint32_t)M, (uint32_t)N, (uint32_t)K, (uint32_t)K, (uint32_t)N, 1, 0, 1, 0, 1, 1};
    if (grouped) {
      // M tokens, 8 distinct experts each, skewed popularity (some experts hot, as in real routing)
      std::vector<std::vector<int>> per(NE);
      std::vector<float> pop(NE);
      for (int e = 0; e < NE; ++e) pop[e] = std::exp(0.8f * nd(rng));
      std::discrete_distribution<int> pick(pop.begin(), pop.end());
      for (int t = 0; t < M; ++t) {
        int got[TOPK], n = 0;
        while (n < TOPK) { int e = pick(rng); bool dup = false; for (int j = 0; j < n; ++j) dup |= got[j] == e; if (!dup) got[n++] = e; }
        for (int j = 0; j < TOPK; ++j) per[got[j]].push_back(t * (TOPK + 1) + j);
      }
      q.ew = (uint64_t)N * wpr; q.es = (uint64_t)N * G;
      if (mode == "gug") { q.xdiv = TOPK + 1; xrows = M; yrows = (size_t)M * (TOPK + 1); }
      else { xrows = (size_t)M * (TOPK + 1); yrows = xrows; }
      for (int e = 0; e < NE; ++e) { cnt[e] = (int)per[e].size(); for (int p : per[e]) list.push_back(p); }
      q.M = 0;
    } else {
      xrows = M; yrows = M;
    }
    const bool hc = mode == "hc", mix = mode == "mix";
    if (mix) { ldx = 260; q.ldx = 260; }
    if (hc) { ldy = 260; q.ldy = 260; }
    q.ks = ksl;
    id<MTLBuffer> X = [dev newBufferWithLength:xrows * ldx * (mix ? 4 : 2) options:MTLResourceStorageModeShared];
    if (mix) for (size_t i = 0; i < xrows * ldx; ++i) ((float*)X.contents)[i] = nd(rng) * 3.f;
    else for (size_t i = 0; i < xrows * ldx; ++i) ((uint16_t*)X.contents)[i] = f2bf(nd(rng) * (i % 97 == 0 ? 20.f : 1.f));
    size_t ybytes = yrows * ldy * (hc ? 4 : 2);
    if (ksl > 1) ybytes = (size_t)ksl * M * N * 4;
    id<MTLBuffer> rinv = [dev newBufferWithLength:std::max<size_t>(16, xrows * 16) options:MTLResourceStorageModeShared];
    id<MTLBuffer> mult = [dev newBufferWithLength:std::max<size_t>(16, (size_t)K * 4) options:MTLResourceStorageModeShared];
    for (size_t i = 0; i < xrows * 4; ++i) ((float*)rinv.contents)[i] = 0.5f + 0.1f * std::fabs(nd(rng));
    for (int i = 0; i < K; ++i) ((float*)mult.contents)[i] = 0.6f + 0.2f * nd(rng);
    id<MTLBuffer> listb = [dev newBufferWithLength:std::max<size_t>(4, list.size() * 4) options:MTLResourceStorageModeShared];
    if (!list.empty()) memcpy(listb.contents, list.data(), list.size() * 4);
    std::vector<std::vector<uint8_t>> outs;
    std::vector<double> us;
    for (auto& k : ks) {
      id<MTLBuffer> Y = [dev newBufferWithLength:ybytes options:MTLResourceStorageModeShared];
      memset(Y.contents, 0xA5, ybytes);
      id<MTLBuffer> tb = nil, ab = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
      int ty;
      if (grouped) {
        std::vector<uint32_t> t;
        uint32_t o = 0, ntl = 0;
        for (size_t r = 0; r < cnt.size(); ++r) {
          for (int s = 0; s < cnt[r]; s += k.bm) { t.push_back((uint32_t)r); t.push_back(o + s); t.push_back(std::min(k.bm, cnt[r] - s)); t.push_back(0); ++ntl; }
          o += cnt[r];
        }
        tb = [dev newBufferWithBytes:t.data() length:t.size() * 4 options:MTLResourceStorageModeShared];
        ((uint32_t*)ab.contents)[1] = ntl;
        ty = M * TOPK / k.bm + NE;
      } else {
        tb = ab;
        ty = (M + k.bm - 1) / k.bm;
      }
      MTLSize grid = MTLSizeMake((N + k.cols - 1) / k.cols, ty, ksl);
      auto enc1 = [&](id<MTLComputeCommandEncoder> e) {
        [e setComputePipelineState:k.ps];
        [e setBuffer:X offset:0 atIndex:0];
        [e setBuffer:W1[0] offset:0 atIndex:1]; [e setBuffer:W1[1] offset:0 atIndex:2]; [e setBuffer:W1[2] offset:0 atIndex:3];
        [e setBuffer:W2[0] offset:0 atIndex:4]; [e setBuffer:W2[1] offset:0 atIndex:5]; [e setBuffer:W2[2] offset:0 atIndex:6];
        [e setBuffer:Y offset:0 atIndex:7];
        [e setBytes:&q length:sizeof(q) atIndex:8];
        [e setBuffer:rinv offset:0 atIndex:9]; [e setBuffer:mult offset:0 atIndex:10];
        [e setBuffer:listb offset:0 atIndex:11]; [e setBuffer:tb offset:0 atIndex:12]; [e setBuffer:ab offset:0 atIndex:13];
        [e dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(k.threads, 1, 1)];
      };
      // correctness run
      {
        id<MTLCommandBuffer> cb = [[dev newCommandQueue] commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder]; enc1(e); [e endEncoding];
        [cb commit]; [cb waitUntilCompleted];
        if (cb.error) die(cb.error.localizedDescription.UTF8String);
        outs.emplace_back((uint8_t*)Y.contents, (uint8_t*)Y.contents + ybytes);
      }
      // timing: reps dispatches in one encoder (serial), median of 5 command buffers
      id<MTLCommandQueue> qu = [dev newCommandQueue];
      std::vector<double> t;
      for (int r = 0; r < 6; ++r) {
        id<MTLCommandBuffer> cb = [qu commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        for (int i = 0; i < reps; ++i) enc1(e);
        [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if (r) t.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1e6 / reps);
      }
      std::sort(t.begin(), t.end());
      us.push_back(t[t.size() / 2]);
    }
    const double rowsm = grouped ? (double)M * TOPK : (double)M;
    const double flops = 2.0 * rowsm * N * K * (em2 ? 2 : 1);
    for (size_t i = 0; i < ks.size(); ++i) {
      size_t diff = 0, first = (size_t)-1;
      const size_t es = (hc || ksl > 1) ? 4 : 2;
      for (size_t j = 0; j < outs[i].size(); j += es)
        if (memcmp(&outs[i][j], &outs[0][j], es)) { ++diff; if (first == (size_t)-1) first = j / es; }
      printf("%-28s bm %3d cols %3d thr %4d  %9.1f us  %6.2f TFLOPS  %s", ks[i].name.c_str(), ks[i].bm, ks[i].cols,
             ks[i].threads, us[i], flops / us[i] / 1e6, i == 0 ? "(reference)" : diff ? "DIFFERS" : "identical");
      if (i && diff) printf(" (%zu of %zu values, first at %zu)", diff, outs[i].size() / es, first);
      printf("\n");
    }
  }
  return 0;
}
