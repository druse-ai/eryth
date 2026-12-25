// Muse Glimmer: speculative decoding rounds. Each round verifies the next token plus nd drafts in one pass of nd + 1
// rows (verify_pass). With --fast-verify 0 the pass uses the decode arithmetic row by row, so every emitted greedy
// token is the token plain greedy decode emits at that position, whatever the drafts are (--verify-check tests it);
// with --fast-verify 1 (the default on M5) passes of fv_min rows or more run as tensor-op tiles, which round
// differently (docs/muse-glimmer-dflash.md). Drafts come from the DFlash 2 drafter (glimmer_draft.mm), prompt lookup,
// or, for tests, a token file (--draft-test).
#include "glimmer.h"
#include "engine.h"
#include <dispatch/dispatch.h>
#include <unordered_map>

namespace {
double median(std::vector<double> v) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}
}  // namespace

static void print_pstat(Glimmer& e, const char* what) {
  std::vector<std::pair<std::string, Glimmer::PStat>> v(e.pstat.begin(), e.pstat.end());
  std::sort(v.begin(), v.end(), [](auto& a, auto& b) { return a.second.s > b.second.s; });
  double tot = 0;
  for (auto& x : v) tot += x.second.s;
  fprintf(stderr, "[eryth] %s, dispatches timed alone: %.3f ms\n", what, 1e3 * tot);
  for (auto& x : v)
    fprintf(stderr, "  %-34s %5d calls %9.1f us/call %8.3f ms %5.1f%% %6.0f GB/s\n", x.first.c_str(), x.second.n,
            1e6 * x.second.s / x.second.n, 1e3 * x.second.s, 100 * x.second.s / tot, x.second.bytes / x.second.s / 1e9);
  e.pstat.clear();
}

void glimmer_verify_bench(Glimmer& e, int pos, int reps, int first) {
  // GPU time of verify passes of 1..NTMAX rows at one position, widths interleaved in rotated order
  std::vector<std::vector<double>> ms(Glimmer::NTMAX + 1);
  int* vt = (int*)e.vtok.contents;
  for (int i = 0; i < Glimmer::NTMAX; ++i) vt[i] = first;
  std::vector<int> widths;
  for (int nt = 1; nt <= Glimmer::NTMAX; ++nt)
    if (!getenv("GL_VBW") || strstr(getenv("GL_VBW"), ("," + std::to_string(nt) + ",").c_str())) widths.push_back(nt);
  for (int r = 0; r < reps + 1; ++r)
    for (size_t j = 0; j < widths.size(); ++j) {
      const int nt = widths[(j + r) % widths.size()];
      id<MTLCommandBuffer> c = e.verify_pass(pos, nt, true);
      Glimmer::wait_ok(c, "verify bench");
      if (r > 0) ms[nt].push_back(1e3 * (c.GPUEndTime - c.GPUStartTime));  // round 0 warms every width
    }
  if (getenv("GL_VPROF")) {  // GL_VPROF=W: one verify pass of W rows, every dispatch timed alone
    const int w = atoi(getenv("GL_VPROF"));
    e.prof = true;
    Glimmer::wait_ok(e.verify_pass(pos, w, true), "verify profile");
    e.prof = false;
    print_pstat(e, ("verify pass of " + std::to_string(w) + " rows").c_str());
  }
  const double m1 = median(ms[1]);
  fprintf(stderr, "[eryth] verify pass GPU ms at position %d (median of %d, rotated widths):\n", pos, reps);
  for (int nt : widths) {
    std::vector<double> v = ms[nt];
    std::sort(v.begin(), v.end());
    fprintf(stderr, "  rows %2d: %8.3f ms (min %.3f, max %.3f)  x%.3f of 1 row, %.3f ms per row\n", nt, median(v), v.front(),
            v.back(), median(v) / m1, median(v) / nt);
  }
}

// --verify-check N: N + 1 plain decode passes from position pos (the first reading `first`), each pass's fp32 logits
// kept; then verify passes of 1..N rows at pos over the same tokens, each row's logits compared with its decode pass's
// byte for byte; then the last decode pass again, over the KV the N-row verify pass wrote, compared the same way (so the
// verify pass's KV rows are checked through every attention read). Returns the number of rows that differ.
int glimmer_verify_check(Glimmer& e, int pos, int n, int first) {
  if (n < 1 || n > Glimmer::NTMAX) die("--verify-check must be in [1, %d]", Glimmer::NTMAX);
  const size_t V = e.S.VOCAB;
  std::vector<int> in(n + 1);
  std::vector<float> ref((size_t)(n + 1) * V);
  ((int*)e.tok.contents)[0] = first;
  for (int i = 0; i <= n; ++i) {
    in[i] = ((const int*)e.tok.contents)[0];
    Glimmer::wait_ok(e.decode_pass(pos + i, i), "verify check decode");
    memcpy(ref.data() + i * V, e.logits.contents, V * 4);
  }
  auto cmp = [&](const float* got, int row, const char* what) {
    const float* want = ref.data() + (size_t)row * V;
    if (!memcmp(got, want, V * 4)) return 0;
    size_t at = 0;
    double dmax = 0;
    for (size_t j = 0; j < V; ++j) {
      const double d = fabs((double)got[j] - want[j]);
      if (memcmp(got + j, want + j, 4) && !at) at = j + 1;
      dmax = std::max(dmax, d);
    }
    fprintf(stderr, "[eryth] verify check: %s row %d differs from its decode pass (first at logit %zu, max |d| %.3g)\n",
            what, row, at - 1, dmax);
    return 1;
  };
  int bad = 0;
  int* vt = (int*)e.vtok.contents;
  for (int w = 1; w <= n; ++w) {
    for (int i = 0; i < w; ++i) vt[i] = in[i];
    Glimmer::wait_ok(e.verify_pass(pos, w, true), "verify check");
    const std::string what = "verify pass of " + std::to_string(w) + " rows,";
    for (int i = 0; i < w; ++i) bad += cmp((const float*)e.logits.contents + i * V, i, what.c_str());
  }
  ((int*)e.tok.contents)[0] = in[n];
  Glimmer::wait_ok(e.decode_pass(pos + n, n), "verify check decode");
  bad += cmp((const float*)e.logits.contents, n, "decode pass after the verify pass's KV,");
  fprintf(stderr, "[eryth] verify check at position %d, %d rows%s: %s\n", pos, n, e.fast_verify ? " (--fast-verify 1)" : "",
          bad ? "DIFFERS" : "every row identical to its decode pass");
  return bad;
}

// Adaptive width: each round drafts the nd in [0, K] that maximizes expected tokens per ms,
// (1 + P1 + ... + Pnd) / cost(nd), with Pk = q1 * ... * qk and qk the rate at which draft k is accepted given draft
// k-1 was (the mean of its first 1/alpha measurements, then a running rate alpha). cost(nd) is the running mean of
// measured rounds with nd drafts (GPU time of inject + draft + verify, plus the idle gap); before 2 of them it is
// c1 * vshape(nd + 1) + draft(nd), with c1 the measured 1-row round, vshape the verify cost per width relative to 1 row
// (M5 Max, 2K) and draft(nd) the measured drafting time for nd drafts (else the mean scaled by rows, 0.2 c1 before
// any). Every 8th round tries one more draft than the best, so widths priced too high get measured. Only the draft
// count changes: every kept token is still the verify pass's argmax.
struct Adapt {
  static constexpr double vshape[17] = {0, 1, 1.03, 1.10, 1.30, 1.58, 1.87, 2.2, 2.57, 3.0, 3.6, 4.3, 5.2, 6.0, 6.8, 7.5, 7.9};
  // --fast-verify, passes of fv_min rows or more (g_nx): per width relative to one row, measured at 1, 2, 4-8, 12 and
  // 16 rows (M5 Max, 2K; one g_nx row costs about 1.59 one-row g_mv passes), the rest interpolated
  static constexpr double vtile[17] = {0, 1, 1.005, 1.014, 1.023, 1.035, 1.054, 1.062, 1.083, 1.097, 1.111, 1.125,
                                       1.14, 1.153, 1.167, 1.18, 1.194};
  int fv_min = 0;  // 0: no fast verify
  double alpha = getenv("GL_DFALPHA") ? atof(getenv("GL_DFALPHA")) : 0.1;
  double q[16], c[17] = {0}, dsum = 0, ct = 0;  // ct: a tile round's cost less drafting, per vtile (fast verify)
  double ds[17] = {0};  // drafting time summed per draft count
  int nct = 0, dnn[17] = {0}, ndsum = 0, m[16] = {0};  // m: rounds that measured draft position k
  int n[17] = {0}, dn = 0, rnd = 0, explore = getenv("GL_DFEXPLORE") ? std::max(1, atoi(getenv("GL_DFEXPLORE"))) : 8;
  Adapt() { for (int k = 0; k < 16; ++k) q[k] = std::max(0.3, 0.8 - 0.05 * k); }
  bool tiled(int nd) const { return fv_min && nd + 1 >= fv_min; }
  // drafting time for nd drafts (nd + 1 drafter rows): measured, else the mean scaled by rows
  double draft_ms(int nd, double c1) const {
    if (!nd || nodraft) return 0;
    if (dnn[nd]) return ds[nd] / dnn[nd];
    return dn ? dsum / dn * (nd + 1) / (1.0 + (double)ndsum / dn) : 0.2 * c1;
  }
  double cost(int nd) const {
    const double c1 = n[0] ? c[0] : base && base->n[0] ? base->c[0] : 30.0, dr = draft_ms(nd, c1);
    // tile passes cost about the same at every width, so every tile round prices all of them
    if (tiled(nd)) return (nct >= 2 ? ct : 1.59 * c1) * vtile[nd + 1] + dr;
    if (n[nd] >= 2) return c[nd];
    return c1 * vshape[nd + 1] + dr;
  }
  bool nodraft = false;  // prompt lookup: no drafter pass
  const Adapt* base = nullptr;  // prompt lookup: the DFlash rounds' measured 1-row pass
  double bv = 0;         // the last pick's expected tokens per ms
  int pick(int K) {
    int best = 0;
    double P = 1, e = 1;
    bv = 0;
    for (int nd = 0; nd <= K; ++nd) {
      if (nd) { P *= q[nd - 1]; e += P; }
      const double v = e / cost(nd);
      if (v > bv) { bv = v; best = nd; }
    }
    // every explore-th round one more draft than the best; into tile widths at the most drafts (a tile pass costs
    // the same at every width, so it measures every draft position at once), every fourth time once two tile rounds
    // have priced them. With tile widths, rounds 1 and 3 explore them already (the prior sees few accepted drafts)
    ++rnd;
    if (fv_min && nct < 2 && rnd <= 3 && rnd % 2 == 1 && best < K) return K;
    if (rnd % explore == 0 && best < K) {
      if (!tiled(best + 1)) best = best + 1;
      else if (nct < 2 || rnd % (4 * explore) == 0) best = K;
    }
    return best;
  }
  void update(int nd, int acc, double ms, double draft) {
    // a position's first measurements replace the prior (the mean of what was seen), later ones move it at rate alpha
    for (int k = 1; k <= std::min(acc + 1, nd); ++k) {
      q[k - 1] += std::max(alpha, 1.0 / (m[k - 1] + 1)) * ((k <= acc ? 1.0 : 0.0) - q[k - 1]);
      ++m[k - 1];
    }
    c[nd] = n[nd] ? c[nd] + std::max(alpha, 1.0 / (n[nd] + 1)) * (ms - c[nd]) : ms;
    if (tiled(nd)) {
      const double v = (ms - draft) / vtile[nd + 1];
      ct = nct ? ct + std::max(alpha, 1.0 / (nct + 1)) * (v - ct) : v;
      ++nct;
    }
    ++n[nd];
    if (nd) { dsum += draft; ++dn; ds[nd] += draft; ++dnn[nd]; ndsum += nd; }
  }
};

void glimmer_spec_decode(Glimmer& e, SpecRun& sr, int first, int P0, int gen, std::vector<int>& out,
                         std::vector<double>& tok_t, const std::function<bool(int)>& stop) {
  int P = P0, anchor = first;
  int* vt = (int*)e.vtok.contents;
  const int* vo = (const int*)e.vout.contents;
  const int K = std::min(sr.K, Glimmer::NTMAX - 1);
  const bool df = sr.truth.empty() && (!sr.choose || K > 0);
  if (df && !e.has_df) die("drafting needs the drafter (--dflash DIR) or --draft-test");
  sr.acc_at.assign(K + 1, 0); sr.tried_at.assign(K + 1, 0);
  Adapt ad;
  ad.fv_min = e.nax && e.fast_verify ? e.fv_min : 0;
  // verified rows whose features wait for the drafter's ring: capV rows 0..pend-1, positions pend_pos..; a round
  // without drafts leaves them pending, the next drafting round enters them all at once
  int pend = 0, pend_pos = P0;
  bool stopped = stop(first);
  // prompt lookup: hist + out, and the position after the latest earlier occurrence of each N-gram
  Adapt apl;
  apl.fv_min = ad.fv_min; apl.nodraft = true; apl.base = &ad;
  const int pn = df && sr.adapt && sr.pld >= 2 ? sr.pld : 0;
  std::vector<int> ph;
  std::unordered_map<uint64_t, int> pmap;
  auto gram = [&](size_t end) {  // hash of ph[end - pn + 1 .. end]
    uint64_t k = 1469598103934665603ull;
    for (int i = pn - 1; i >= 0; --i) k = (k ^ (uint32_t)ph[end - i]) * 1099511628211ull;
    return k;
  };
  size_t pdone = 0;  // grams ending before ph[pdone] are in pmap
  if (pn) { if (sr.hist) ph = *sr.hist; ph.insert(ph.end(), out.begin(), out.end()); }
  while (!stopped && (int)out.size() < gen) {
    // drafts never run past the tokens still wanted (a round emits at most nd + 1)
    const int kmax = std::min(K, gen - (int)out.size() - 1);
    int nd = sr.adapt && df ? ad.pick(kmax) : kmax;
    const int j = P - P0;  // index in out of the anchor
    vt[0] = anchor;
    id<MTLCommandBuffer> cd = nil;
    // Deterministic runs occupy verify rows directly, even with drafting disabled.
    const int fixed = sr.forced ? sr.forced(vt + 1, std::min(Glimmer::NTMAX - 1, gen - (int)out.size() - 1)) : 0;
    bool lookup = false;
    if (fixed) nd = fixed;
    else if (pn) {
      while (ph.size() < sr.hist_size() + out.size()) ph.push_back(out[ph.size() - sr.hist_size()]);
      for (; pdone + 1 < ph.size(); ++pdone)  // the gram ending at pdone has a next token
        if (pdone + 1 >= (size_t)pn) pmap[gram(pdone)] = (int)pdone + 1;
      int avail = 0, from = 0;
      if (ph.size() >= (size_t)pn) {
        auto it = pmap.find(gram(ph.size() - 1));
        if (it != pmap.end()) { from = it->second; avail = std::min(kmax, (int)ph.size() - from); }
      }
      if (avail > 0) {
        const int npl = apl.pick(avail);
        if (npl > 0 && apl.bv > ad.bv) {
          lookup = true;
          nd = npl;
          for (int i = 1; i <= nd; ++i) vt[i] = ph[from + i - 1];
        }
      }
    }
    if (lookup || fixed) {
      if (df && pend + nd + 1 > Glimmer::NTMAX) {  // capV holds NTMAX rows: the pending ones go to the drafter first
        e.open_cb();
        e.df_inject(e.capV, 0, pend, pend_pos);
        cd = e.commit_cb();
        pend = 0; pend_pos = P;
      }
    } else if (!df) {
      nd = std::max(0, std::min(nd, (int)sr.truth.size() - j - 1));
      for (int i = 1; i <= nd; ++i) {
        int t = sr.truth[j + i];
        // :wrong: every third round has one wrong draft, at a position that moves round to round
        if (sr.wrong && sr.rounds % 3 == 1 && i == 1 + (sr.rounds / 3) % nd) t = (t + 1) % e.S.VOCAB;
        vt[i] = t;
      }
    } else if (nd > 0 || pend + 1 > Glimmer::NTMAX) {
      const bool dprof = getenv("GL_DPROF") && sr.rounds == 2;  // GL_DPROF=1: round 2's inject + draft, dispatches timed alone
      e.prof = dprof;
      e.open_cb();
      if (pend) e.df_inject(e.capV, 0, pend, pend_pos);
      if (nd > 0) e.df_draft(nd, std::max(nd + 1, std::min(sr.rows, e.D.B)));
      cd = e.commit_cb();
      if (dprof) {
        Glimmer::wait_ok(cd, "draft profile");
        e.prof = false;
        print_pstat(e, "inject + draft");
      }
      pend = 0; pend_pos = P;
    }
    if (df) { e.cap_buf = e.capV; e.cap_from = P; e.cap_base = pend_pos; }
    id<MTLCommandBuffer> c = e.verify_pass(P, nd + 1, true);
    Glimmer::wait_ok(c, "verify");
    double round_ms = 1e3 * (c.GPUEndTime - c.GPUStartTime), dms = 0;
    if (cd) {
      Glimmer::wait_ok(cd, "draft");
      dms = 1e3 * (cd.GPUEndTime - cd.GPUStartTime);
      if (!lookup && !fixed) sr.draft_ms[nd].push_back(dms);
      sr.gap_ms.push_back(1e3 * (c.GPUStartTime - cd.GPUEndTime));
      round_ms += dms + std::max(0.0, 1e3 * (c.GPUStartTime - cd.GPUEndTime));
    }
    sr.gpu_ms[nd + 1].push_back(1e3 * (c.GPUEndTime - c.GPUStartTime));
    // With a grammar, both draft sources are deterministic proposals. Draw from the masked
    // target itself and keep a proposal iff that draw matches it. The first mismatch is already
    // the replacement. No rejected suffix can advance either the parser or the random stream.
    int acc = 0;
    const double tnow = now_s();
    for (;;) {
      const int t = sr.choose ? sr.choose((float*)e.logits.contents + (size_t)acc * e.S.VOCAB) : vo[acc];
      out.push_back(t);
      tok_t.push_back(tnow);
      stopped = stop(t);
      anchor = t;
      if (stopped || acc == nd || t != vt[acc + 1]) break;
      ++acc;
    }
    if (!fixed) {
      for (int i = 1; i <= nd; ++i) { ++sr.tried_at[i]; if (i <= acc) ++sr.acc_at[i]; }
      if (lookup) { apl.update(nd, acc, round_ms, 0); ++sr.pld_rounds; sr.pld_drafted += nd; sr.pld_accepted += acc; }
      else if (df) ad.update(nd, acc, round_ms, dms);
    }
    ++sr.rounds;
    pend += acc + 1;
    P += acc + 1;
  }
  e.cap_buf = nil;
  sr.end_pos = P; sr.pend = df ? pend : 0; sr.pend_pos = pend_pos;
}

// Sampled requests (temperature > 0): speculative sampling. A round drafts nd tokens, each slot drawn from the
// drafter's q (softmax of the selector scores times df_scale over its 16 candidates; d_walk_s), or takes them from
// prompt lookup (q puts all its mass on the looked-up token), and verifies them in one pass. Draft i is kept with
// probability min(1, p(x) / q(x)), p being the request's sampling distribution (temperature, top_k, top_p, min_p) of
// verify row i - 1; the first refused draft is replaced by a draw from max(0, p - q), renormalized, and when every
// draft is kept the round adds a draw from the last row's p. Each emitted token is then distributed as plain sampling
// would draw it. Widths are picked as for greedy rounds, but against a fixed cost model in place of measured times, so
// a seed gives the same tokens on every run.
void glimmer_spec_sample(Glimmer& e, SpecRun& sr, int first, int P0, int gen, std::vector<int>& out,
                         const Glimmer::SampleP& sp, std::mt19937_64& rng, const std::function<bool(int)>& stop) {
  Engine::SampleP ep;
  ep.temperature = sp.temperature; ep.top_p = sp.top_p; ep.min_p = sp.min_p; ep.top_k = sp.top_k; ep.seed = sp.seed;
  int P = P0, anchor = first;
  int* vt = (int*)e.vtok.contents;
  const float* lg = (const float*)e.logits.contents;
  float* U = (float*)e.dU.contents;
  const int* QC = (const int*)e.dQc.contents;
  const float* QP = (const float*)e.dQp.contents;
  const int K = std::min(sr.K, Glimmer::NTMAX - 1), V = e.S.VOCAB;
  sr.acc_at.assign(K + 1, 0); sr.tried_at.assign(K + 1, 0);
  Adapt ad, apl;
  ad.fv_min = apl.fv_min = e.nax && e.fast_verify ? e.fv_min : 0;
  apl.nodraft = true; apl.base = &ad;
  // the fixed cost model: a 1-row round of 30 ms, verify widths by vshape / vtile, drafting 5 ms + 0.6 ms a draft
  auto model_ms = [&](const Adapt& a, int nd) {
    const double v = a.tiled(nd) ? 1.59 * 30.0 * Adapt::vtile[nd + 1] : 30.0 * Adapt::vshape[nd + 1];
    return v + (a.nodraft || !nd ? 0.0 : 5.0 + 0.6 * nd);
  };
  e.df_sample = true;
  e.df_scale = (float)(sr.qscale / std::max(1e-3f, ep.temperature));
  int pend = 0, pend_pos = P0;
  bool stopped = stop(first);
  const int pn = sr.adapt && sr.pld >= 2 ? sr.pld : 0;
  std::vector<int> ph;
  std::unordered_map<uint64_t, int> pmap;
  auto gram = [&](size_t end) {
    uint64_t k = 1469598103934665603ull;
    for (int i = pn - 1; i >= 0; --i) k = (k ^ (uint32_t)ph[end - i]) * 1099511628211ull;
    return k;
  };
  size_t pdone = 0;
  if (pn) { if (sr.hist) ph = *sr.hist; ph.insert(ph.end(), out.begin(), out.end()); }
  std::vector<Engine::Dist> pd(Glimmer::NTMAX);
  while (!stopped && (int)out.size() < gen) {
    const int kmax = std::min(K, gen - (int)out.size() - 1);
    int nd = sr.adapt ? ad.pick(kmax) : kmax;
    vt[0] = anchor;
    bool lookup = false;
    if (pn) {
      while (ph.size() < sr.hist_size() + out.size()) ph.push_back(out[ph.size() - sr.hist_size()]);
      for (; pdone + 1 < ph.size(); ++pdone)
        if (pdone + 1 >= (size_t)pn) pmap[gram(pdone)] = (int)pdone + 1;
      if (ph.size() >= (size_t)pn) {
        auto it = pmap.find(gram(ph.size() - 1));
        const int avail = it == pmap.end() ? 0 : std::min(kmax, (int)ph.size() - it->second);
        if (avail > 0) {
          const int npl = apl.pick(avail);
          if (npl > 0 && apl.bv > ad.bv) {
            lookup = true;
            nd = npl;
            for (int i = 1; i <= nd; ++i) vt[i] = ph[it->second + i - 1];
          }
        }
      }
    }
    id<MTLCommandBuffer> cd = nil;
    if ((lookup && pend + nd + 1 > Glimmer::NTMAX) || (!lookup && (nd > 0 || pend + 1 > Glimmer::NTMAX))) {
      for (int i = 0; i < nd && !lookup; ++i) U[i] = (float)std::uniform_real_distribution<double>(0.0, 1.0)(rng);
      e.open_cb();
      if (pend) e.df_inject(e.capV, 0, pend, pend_pos);
      if (!lookup && nd > 0) e.df_draft(nd, std::max(nd + 1, std::min(sr.rows, e.D.B)));
      cd = e.commit_cb();
      pend = 0; pend_pos = P;
    }
    e.cap_buf = e.capV; e.cap_from = P; e.cap_base = pend_pos;
    id<MTLCommandBuffer> c = e.verify_pass(P, nd + 1, true);
    if (cd) Glimmer::wait_ok(cd, "draft");
    Glimmer::wait_ok(c, "verify");
    sr.gpu_ms[nd + 1].push_back(1e3 * (c.GPUEndTime - c.GPUStartTime));
    // every row's sampling distribution at once (the rows are independent), then the accept / replace draws in order
    Engine::Dist* pdp = pd.data();
    const Engine::SampleP epc = ep;
    dispatch_apply((size_t)nd + 1, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                   ^(size_t i) { pdp[i] = Engine::dist(lg + i * (size_t)V, V, epc); });
    int acc = 0, next = -1;
    for (; acc < nd; ++acc) {
      const int x = vt[acc + 1];
      const float one = 1.f;
      const bool ok = lookup ? Engine::spec_accept_sparse(pd[acc], &x, &one, 1, x, rng, &next)
                             : Engine::spec_accept_sparse(pd[acc], QC + acc * 16, QP + acc * 16, 16, x, rng, &next);
      if (!ok) break;
    }
    if (next < 0) next = Engine::draw(pd[nd], rng);
    for (int i = 1; i <= nd; ++i) { ++sr.tried_at[i]; if (i <= acc) ++sr.acc_at[i]; }
    if (lookup) { apl.update(nd, acc, model_ms(apl, nd), 0); ++sr.pld_rounds; sr.pld_drafted += nd; sr.pld_accepted += acc; }
    else ad.update(nd, acc, model_ms(ad, nd), nd ? 5.0 + 0.6 * nd : 0);
    ++sr.rounds;
    for (int i = 0; i <= acc && !stopped && (int)out.size() < gen; ++i) {
      const int t = i < acc ? vt[i + 1] : next;
      out.push_back(t);
      if (stop(t)) stopped = true;
    }
    pend += acc + 1;
    P += acc + 1;
    anchor = next;
  }
  e.df_sample = false;
  e.cap_buf = nil;
  sr.end_pos = P; sr.pend = pend; sr.pend_pos = pend_pos;
}
