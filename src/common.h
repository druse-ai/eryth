// eryth: standalone Metal inference engine for Qwen4-35B-A3B (MLX affine 4/8-bit safetensors).
// Loads the mlx-community snapshot directly (mlx-lm or mlx-vlm key layout), runs the full forward
// (hyper-connections, gated delta net, QSA sparse attention, PLE n-gram embedding, MoE) with own
// command-buffer encoding: one compute encoder per pass, no CPU sync inside a pass.
// What every part of the engine uses: system headers, the engine's constants, the structs it shares with the
// kernels, and small helpers.
#pragma once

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

// ------------------------------------------------------------------ engine constants (not the model's)
static const int ROUTE_STRIDE = 1024;  // bytes per layer of the route buffer (struct Route is 808); MTP block last
static const int NTMAX = 8, NSLOT = NTMAX + 1;  // a smode-0 pass of NTMAX tokens writes NTMAX slots after cur
static const int SSQS = 512;  // floats per (token, stream) of the sum-of-squares partials of H (the kernels' SSQS)

struct StepP { int pos0, nt, cur, smode, nslot, chain, maxctx, write_logits, commit_m, ntmax; };
struct MM4P { uint32_t rows[4]; uint32_t K; };
struct PleP {
  uint64_t mult[3]; uint64_t sizes[16]; uint64_t offs[16]; uint64_t total;
  uint32_t per_head, nshard, bits; int32_t eos;
};
struct PleTab { uint64_t w, s, b, rows; };

inline double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
inline void die(const char* fmt, ...) {
  va_list ap; va_start(ap, fmt); vfprintf(stderr, fmt, ap); va_end(ap); fputc('\n', stderr); exit(1);
}
// Waiting for the GPU (QW_SPIN, default 1): poll the command buffer's status, yielding, instead of sleeping in
// waitUntilCompleted. With a CPU core kept busy the GPU runs the same kernels faster (presumably the SoC keeps its
// fabric and memory clocks up; the decode kernels are mostly latency bound): on an M4 Max (2026-12-17) the 2K
// decode pass takes 6.70 ms of GPU time with the CPU asleep and 6.01 ms polling (docs/design.md).
// mometal (github.com/tinjakr/mometal) waits the same way. Costs one core while the GPU works. QW_SPIN=0: sleep
// (the old behavior); QW_SPIN=2: spin without the 50 ms cap.
inline void gpu_wait(id<MTLCommandBuffer> cb) {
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

// ------------------------------------------------------------------ PLE constants (n-gram hashing)
inline uint64_t splitmix64(uint64_t v) {
  v += 0x9E3779B97F4A7C15ull;
  v = (v ^ (v >> 30)) * 0xBF58476D1CE4E5B9ull;
  v = (v ^ (v >> 27)) * 0x94D049BB133111EBull;
  return v ^ (v >> 31);
}
inline bool is_prime(uint64_t v) {
  if (v < 2) return false;
  if (v % 2 == 0) return v == 2;
  for (uint64_t d = 3; d * d <= v; d += 2) if (v % d == 0) return false;
  return true;
}

inline int draft_lookup(const std::vector<int>& h, int k, int* out) {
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

// the kernel source, embedded by build.sh (build/kernels_src.h, compiled into engine_load.mm)
extern unsigned char kernels_metal[];
extern unsigned int kernels_metal_len;
