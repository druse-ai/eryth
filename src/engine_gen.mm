// Generation: sampling, speculative drafting (prompt lookup, MTP, DFlash) and exact verify.
#include "engine.h"
#include "json_constraint.h"

float Engine::top2_gap(const float* L, int vocab) {
  simd_float16 a = -INFINITY, b = -INFINITY;
  int i = 0;
  for (; i + 16 <= vocab; i += 16) {
    simd_float16 v;
    memcpy(&v, L + i, sizeof(v));
    b = simd_max(b, simd_min(a, v)); a = simd_max(a, v);
  }
  float A = simd_reduce_max(a), S = simd_reduce_max(b);
  int na = 0;
  for (int j = 0; j < 16; ++j) { if (a[j] == A) ++na; else S = std::max(S, a[j]); }
  for (; i < vocab; ++i) { const float v = L[i]; if (v > A) { S = A; A = v; na = 1; } else if (v == A) ++na; else S = std::max(S, v); }
  return na > 1 ? 0.f : A - S;
}

bool Engine::draft_ok(const int* va, const int* ti, const float* lg, int r, double margin) const {
  if (va[r] == ti[1 + r]) return true;
  if (margin <= 0) return false;
  const float* L = lg + (size_t)r * S.VOCAB;
  return L[ti[1 + r]] >= L[va[r]] - (float)margin;
}

int Engine::argmax_first(const float* lg, int vocab) {
  int bi = 0;
  for (int i = 1; i < vocab; ++i) if (lg[i] > lg[bi]) bi = i;
  return bi;
}

Engine::Dist Engine::dist(const float* lg, int vocab, const SampleP& p) {
  Dist d;
  std::vector<int>& idx = d.idx;
  int k = p.top_k > 0 && p.top_k < vocab ? p.top_k : vocab;
  idx.resize(vocab);
  for (int i = 0; i < vocab; ++i) idx[i] = i;
  auto cmp = [&](int a, int b) { const float x = lkey(lg[a]), y = lkey(lg[b]); return x > y || (x == y && a < b); };
  if (k < vocab) { std::nth_element(idx.begin(), idx.begin() + k, idx.end(), cmp); idx.resize(k); }
  std::sort(idx.begin(), idx.end(), cmp);
  std::vector<double>& pr = d.w;
  pr.resize(idx.size());
  double m = lkey(lg[idx[0]]) / p.temperature, sum = 0;
  if (!std::isfinite(m) || p.temperature < MIN_TEMP) {  // no softmax to take: the top token
    idx.resize(1); pr.assign(1, 1.0); d.tot = 1;
    return d;
  }
  for (size_t i = 0; i < idx.size(); ++i) { pr[i] = exp(lkey(lg[idx[i]]) / p.temperature - m); sum += pr[i]; }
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

int Engine::draw(const Dist& d, std::mt19937_64& rng) {
  double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng) * d.tot;
  for (size_t i = 0; i < d.idx.size(); ++i) { u -= d.w[i]; if (u < 0) return d.idx[i]; }
  return d.idx.back();
}

int Engine::sample(const float* lg, int vocab, const SampleP& p, std::mt19937_64& rng) {
  if (p.temperature <= 0.f) return argmax_first(lg, vocab);
  return draw(dist(lg, vocab, p), rng);
}

bool Engine::spec_accept(const Dist& p, const std::vector<double>& qv, int d, std::mt19937_64& rng, int* repl) {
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

bool Engine::spec_accept_sparse(const Dist& p, const int* qidx, const float* qp, int nq, int d, std::mt19937_64& rng,
                                int* repl) {
  auto q = [&](int t) {  // q's mass on token t (a token may appear more than once among the candidates)
    double s = 0;
    for (int k = 0; k < nq; ++k) if (qidx[k] == t) s += qp[k];
    return s;
  };
  double pd = 0;
  for (size_t i = 0; i < p.idx.size(); ++i) if (p.idx[i] == d) { pd = p.w[i] / p.tot; break; }
  const double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
  if (u * q(d) < pd) return true;
  std::vector<double> r(p.idx.size());
  double tot = 0;
  for (size_t i = 0; i < p.idx.size(); ++i) { r[i] = std::max(0.0, p.w[i] / p.tot - q(p.idx[i])); tot += r[i]; }
  if (tot <= 0) { *repl = draw(p, rng); return false; }
  double v = std::uniform_real_distribution<double>(0.0, 1.0)(rng) * tot;
  *repl = p.idx.back();
  for (size_t i = 0; i < p.idx.size(); ++i) { v -= r[i]; if (v < 0) { *repl = p.idx[i]; break; } }
  return false;
}

std::vector<double> Engine::dense(const Dist& d, int vocab) {
  std::vector<double> v(vocab, 0.0);
  for (size_t i = 0; i < d.idx.size(); ++i) v[d.idx[i]] = d.w[i] / d.tot;
  return v;
}

bool Engine::stream_out(const std::vector<int>& out, int stop_at) {
  size_t end = stop_at >= 0 ? std::min(out.size(), (size_t)stop_at + 1) : out.size();
  if (!on_tokens || end <= streamed) return false;
  bool stop = on_tokens(out.data() + streamed, (int)(end - streamed));
  streamed = end;
  return stop;
}

std::vector<int> Engine::live_generate(int maxn, const SampleP& sp_, const std::vector<int>& stop_ids, bool& hit_stop,
                                       int spec, int mtp, bool feed_final, JsonConstraint* grammar) {
  hit_stop = false;
  gs = GenStats();
  std::vector<int> out;
  if (n_tokens == 0 || nextlog.empty() || maxn <= 0) return out;
  maxn = std::min(maxn, maxctx - n_tokens);
  if (maxn <= 0) return out;
  kv_release(n_tokens);
  std::mt19937_64 rng(sp_.seed);
  auto is_stop = [&](int t) { return std::find(stop_ids.begin(), stop_ids.end(), t) != stop_ids.end(); };
  JsonSampler sampler{grammar, S.VOCAB, sp_, rng};
  JsonSampler* json = grammar ? &sampler : nullptr;
  out.push_back(json ? json->choose(nextlog.data()) : sample(nextlog.data(), S.VOCAB, sp_, rng));
  if (stream_out(out, -1)) maxn = 1;
  int stop_at = is_stop(out[0]) ? 0 : -1;   // index of the first stop token, -1 if none yet
  const int pos = n_tokens;
  const int RING = 500;
  const bool greedy = sp_.temperature <= 0.f;
  if (!has_mtp) mtp = 0;
  const bool dfl = has_df && df_k > 0 && (greedy || json) && mtp == 0;
  if (has_df && fast_margin > 0 && !dfl) { df_from = pos; df_dst = dfCapP; }
  if (dfl) {
    dflash_loop(out, stop_at, maxn, feed_final, is_stop, json);
  } else if (mtp > 0 || (spec > 0 && (greedy || json))) {
    spec_loop(out, stop_at, maxn, sp_, rng, mtp > 0 ? mtp : spec, mtp > 0, feed_final, is_stop, json);
  } else if (greedy && !json) {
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
          df_gen_pass(cb, pos + issued, 1);
          if (issued == 0) encode_pass(cb, 1, pos, 1, false, 0, 1 % RING, true, true);
          else encode_pass(cb, 1, pos + issued, 1, true, issued % RING, (issued + 1) % RING, true, true);
          if (has_mtp) { begin(cb); copy_buf(H, 0, hkeep, 0, S.HCD * 2); end(); }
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
    nextlog.assign(lg, lg + S.VOCAB);
    if (has_mtp) mtp_pend = 1;
  } else {
    for (int i = 0;; ++i) {
      ((int*)tok_in.contents)[0] = out[i];
      @autoreleasepool {
        id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
        if (has_mtp && (i > 0 || mtp_pend)) { begin(cb); encode_mtp(1, pos + i - 1, hkeep, 0, tok_in, 0); end(); }
        df_gen_pass(cb, pos + i, 1);
        encode_pass(cb, 1, pos + i, 1, false, 0, 1, true, true);
        if (has_mtp) { begin(cb); copy_buf(H, 0, hkeep, 0, S.HCD * 2); end(); }
        [cb commit];
        wait_ok(cb, "decode");
      }
      ++gs.passes;
      if (stop_at >= 0 || i + 1 >= maxn) break;
      out.push_back(json ? json->choose((float*)logits.contents) : sample((const float*)logits.contents, S.VOCAB, sp_, rng));
      gs.tok_t.push_back(now_s());
      if (is_stop(out.back())) stop_at = i + 1;
      if (stream_out(out, stop_at)) maxn = (int)out.size();
    }
    const float* lg = (const float*)logits.contents;
    nextlog.assign(lg, lg + S.VOCAB);
    if (has_mtp) mtp_pend = 1;
  }
  if (stop_at >= 0) { out.resize(stop_at + 1); hit_stop = true; }
  if (df_from != INT_MAX) df_gen_end(pos + (int)out.size() - (feed_final ? 0 : 1));
  stream_out(out, stop_at);
  live_toks.insert(live_toks.end(), out.begin(), out.end());
  n_tokens += (int)out.size();
  return out;
}

template <typename StopF>
void Engine::dflash_loop(std::vector<int>& out, int& stop_at, int maxn, bool feed_final, StopF is_stop, JsonSampler* json) {
  const int pos = n_tokens;
  if (df_n != pos) fprintf(stderr, "[eryth] dflash: drafter context ends at %d, generation starts at %d\n", df_n, pos);
  int fed = 0, inj_n = 0, inj_pos = 0;
  int* ti = (int*)tok_in.contents;
  const float* lg = (const float*)logits.contents;
  const int K = std::min(df_k, df_B - 1);
  auto wait = [&](id<MTLCommandBuffer> cb, const char* what) {
    gpu_wait(cb);
    if (cb.error) die("%s failed: %s", what, cb.error.localizedDescription.UTF8String);
  };
  // prompt lookup (pld_n): history = live_toks + out; pl_map maps each N-gram that has a next token to the position
  // after its latest occurrence, indexed as tokens arrive
  const bool pld = pld_n >= 2 && pld_n <= 3 && pld_k > 0 && !df_wrong && !df_split && !(df_auto && has_mtp);
  std::vector<int> pl_h;
  std::unordered_map<uint64_t, int> pl_map;
  size_t pl_done = 0;  // N-grams ending before pl_done - 1 are indexed
  auto pl_key = [&](size_t end) {  // the N-gram ending at pl_h[end]
    uint64_t k = 0;
    for (int i = pld_n - 1; i >= 0; --i) k = (k << 21) | (uint64_t)(uint32_t)pl_h[end - i];
    return k;
  };
  auto pl_find = [&](int maxd) -> int {  // drafts into ti[1..], returns their count
    while (pl_h.size() < live_toks.size() + out.size()) {
      const size_t j = pl_h.size();
      pl_h.push_back(j < live_toks.size() ? live_toks[j] : out[j - live_toks.size()]);
    }
    for (; pl_done + 1 < pl_h.size(); ++pl_done)
      if (pl_done + 1 >= (size_t)pld_n) pl_map[pl_key(pl_done)] = (int)pl_done + 1;
    if (pl_h.size() < (size_t)pld_n + 1 || maxd <= 0) return 0;
    auto it = pl_map.find(pl_key(pl_h.size() - 1));
    if (it == pl_map.end()) return 0;
    int d = 0;
    for (size_t p = it->second; d < maxd && p < pl_h.size(); ++p) ti[1 + d++] = pl_h[p];
    return d;
  };
  // Auto mode (df_auto, --draft auto, with an MTP head loaded): DFlash or MTP (spec_loop with mtp=1) per run. The
  // first df_autop rounds probe both, keeping both drafters' contexts complete (the verify pass captures the
  // drafter's tapped rows; the MTP entries of every kept position are entered as spec_loop does: pending rows in
  // hkeep, the tokens after them in ptok). Every fourth probe round drafts one token with the MTP head, which
  // measures an MTP round's wall time cm; the others run adaptive DFlash, with the MTP entries in a command buffer of
  // their own that also drafts the MTP head's token (not used): its GPU time is taken out of the DFlash rounds' time,
  // and whether it equals the verify pass's token gives the MTP acceptance qm on every round. Then the run goes on
  // with MTP if (1 + qm) / cm beats DFlash's tokens per ms over its probe rounds, else with DFlash, and stops updating
  // the other's context (keeping both cost 5-8% per round, more than per-round switching gained on M5 Max). The
  // dropped context is stale for a later request: MTP state is marked missing (a later auto run drafts with DFlash
  // only), the drafter's KV ring has a gap (DFlash drafts after it are worse, still lossless).
  bool aut = df_auto && has_mtp, mk = aut;  // mk: MTP entries kept up to date
  if (aut && mtp_pend == 0) {
    fprintf(stderr, "[eryth] dflash auto: MTP state is stale (an earlier run chose DFlash); DFlash only\n");
    aut = mk = false;
  }
  int pend = mk ? mtp_pend : 0;  // <= 1 here (mtp_settle)
  std::vector<int> ptok;
  if (pend) ptok = {out[0]};
  int* pt = mk ? (int*)mtp_tok.contents : nullptr;
  double pm_ms = 0, pd_ms = 0, pd_x = 0;  // probe: wall ms of MTP rounds, of DFlash rounds (from the 4th), and
  int pm_n = 0, pd_tok = 0, sh_n = 0, sh_ok = 0;  // the MTP upkeep GPU ms in the latter; MTP drafts tried, accepted
  const size_t SHADOW = 4 * 504;  // mtp_tok bytes: the MTP draft of a DFlash probe round
  bool use_m = false, probing = aut;
  // Adaptive width (df_adapt): each round drafts the nd in [0, K] that maximizes expected tokens per GPU ms of the
  // round, (1 + P1 + ... + Pnd) / cost(nd), where Pk = q1 * ... * qk and qk is the running rate at which draft k is
  // accepted given draft k-1 was. cost(nd) is the mean measured wall time of rounds with nd drafts (drafter context
  // update + drafts + verify + the CPU sync gap; per step for nd = 0, which runs pipelined) once there are 3 of them; before that c0 * (1 + slope * nd) + dr, with c0 the measured
  // no-draft round, slope the extra verify row cost measured by --verify-bench on M5 Max (8-bit 0.37, 4-bit 0.5) and
  // dr the drafting cost implied by the rounds that drafted. The first rounds draft K, 0 and 1 to measure them; after
  // `gap` rounds in a row without drafts one round drafts 2 (gap starts at 16 and doubles, up to 256, each time that
  // probe does not bring drafting back), and rates of drafts not offered drift back to the prior, so a stretch
  // where drafting did not pay is retried. Only the draft count changes: every kept token is still the
  // verify pass's argmax.
  static const double qprior[7] = {0.75, 0.65, 0.6, 0.55, 0.5, 0.45, 0.4};
  double q[7], csum[NTMAX + 2] = {0};
  int ccnt[NTMAX + 2] = {0}, rnd = 0, idle = 0, gap = 16;
  bool probed = false;
  int force_plain = 0;  // fast mode: the near-tie guard asks for one exact decode step
  for (int i = 0; i < 7; ++i) q[i] = qprior[i];
  // extra verify-row cost per draft before 3 rounds of a width are measured; fast verify (batched kernels) is
  // much flatter (QW_FASTSLOPE)
  const double slope = fast_vp ? fast_slope : bits >= 8 ? 0.37 : 0.5;
  auto pick = [&]() -> int {
    if (!df_adapt) return K;
    if (force_plain) { use_m = false; return 0; }
    use_m = probing && rnd >= 4 && rnd % 4 == 0;  // an MTP probe round
    if (use_m) return 1;
    if (rnd < 3) return rnd == 0 ? K : rnd == 1 ? 0 : std::min(1, K);
    if (idle >= gap) { probed = true; return std::min(2, K); }
    const double c0 = csum[0] / std::max(ccnt[0], 1);
    double dn = 0; int dd = 0;
    for (int nd = 1; nd <= K; ++nd)
      if (ccnt[nd]) { dn += csum[nd] - ccnt[nd] * c0 * (1 + slope * nd); dd += ccnt[nd]; }
    const double dr = dd ? std::max(dn / dd, 0.0) : 0.3 * c0;
    int best = 0, best1 = std::min(1, K); double bv = 0, bv1 = 0, P = 1, e = 1, v0 = 0;
    for (int nd = 0; nd <= K; ++nd) {
      if (nd) { P *= q[nd - 1]; e += P; }
      const double c = ccnt[nd] >= 3 ? csum[nd] / ccnt[nd] : c0 * (1 + slope * nd) + (nd ? dr : 0);
      if (!nd) v0 = e / c;
      if (e / c > bv) { bv = e / c; best = nd; }
      if (nd && e / c > bv1) { bv1 = e / c; best1 = nd; }
    }
    if (probing) return best1;  // auto mode's probe measures DFlash drafting, not plain decode
    // hysteresis: keep drafting while the best width is within df_hyst (0.9) of plain decode (the estimates are noisy and a
    // switch to plain costs a whole stretch of steps before the next probe)
    if (idle == 0 && !best) {
      double P2 = 1, e2 = 1;
      for (int nd = 1; nd <= K; ++nd) {
        P2 *= q[nd - 1]; e2 += P2;
        const double c = ccnt[nd] >= 3 ? csum[nd] / ccnt[nd] : c0 * (1 + slope * nd) + dr;
        if (e2 / c > df_hyst * v0 && (!best || e2 / c > bv)) { bv = e2 / c; best = nd; }
      }
    }
    if (probed) { gap = best ? 16 : std::min(2 * gap, 256); probed = false; }
    return best;
  };
  for (;;) {
    for (int r = 0; r < pend; ++r) pt[r] = ptok[r];
    if (is_stop(out.back()) || (int)out.size() >= maxn) {
      if (is_stop(out.back())) stop_at = (int)out.size() - 1;
      if (!feed_final) break;
      ti[0] = out.back();
      id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
      if (inj_n) { begin(cb); encode_df_inject(inj_n, inj_pos, dfCapP, 0); end(); inj_n = 0; }
      if (pend) { begin(cb); encode_mtp(pend, pos + fed - pend, hkeep, 0, mtp_tok, 0); end(); }
      df_from = pos + fed; df_dst = dfCapP;
      encode_pass(cb, 1, pos + fed, 1, false, 0, 1, true, true);
      df_from = INT_MAX;
      if (mk) { begin(cb); copy_buf(H, 0, hkeep, 0, S.HCD * 2); end(); pend = 1; }
      [cb commit];
      wait(cb, "decode");
      ++gs.passes;
      inj_n = 1; inj_pos = pos + fed; ++fed;
      nextlog.assign(lg, lg + S.VOCAB);
      break;
    }
    if (probing && rnd >= df_autop && pm_n > 0 && sh_n > 0 && pd_ms > pd_x) {
      probing = false;
      df_auto_rate[0] = pd_tok / (pd_ms - pd_x); df_auto_rate[1] = (1.0 + (double)sh_ok / sh_n) / (pm_ms / pm_n);
      df_auto_pick = df_auto_rate[1] > df_auto_rate[0] ? 2 : 1;
      if (df_auto_pick == 2) {  // go on as spec_loop with mtp=1 from here (the drafter's context stays as it is)
        mtp_pend = pend;
        SampleP g;
        std::mt19937_64 rng0(0);
        spec_loop(out, stop_at, maxn, g, rng0, 1, true, feed_final, is_stop, json, fed, &ptok);
        return;
      }
      mk = false; pend = 0; mtp_pend = 0;  // DFlash: MTP state is now stale
    }
    const double tr0 = now_s();
    ti[0] = out.back();
    // prompt lookup first (not on a guard step): a match replaces this round's DFlash drafts
    const int pl_nd = pld && !force_plain ? pl_find(std::min({pld_k, NTMAX - 1, maxn - (int)out.size()})) : 0;
    const bool pl = pl_nd > 0;
    if (pl) use_m = false;
    const int nd = pl ? pl_nd : std::min(pick(), maxn - (int)out.size());
    if (!json && nd == 0 && df_adapt && !df_wrong && !df_split) {
      // No drafts: run plain decode steps (smode 1, two in flight, each chained on the previous step's GPU argmax,
      // as live_generate's greedy loop) until the next probe is due, capturing their tapped rows as pending drafter
      // context. Step i feeds out[base + i]; as in the plain loop, a step may feed a stop token (the final feed).
      const int base = (int)out.size() - 1;
      const int B = force_plain ? 1 : rnd < 3 ? 4 : std::max(1, std::min({gap - idle, 32, 64 - 1}));
      const bool forced = force_plain;
      force_plain = 0;
      id<MTLCommandBuffer> fl[32];
      double gsum = 0;
      int issued = 0, done = 0, pushed = 0;
      while (true) {
        while (issued - done < 2 && issued < B && base + issued < maxn && stop_at < 0) {
          @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
            if (issued == 0 && inj_n + B > 64) {
              begin(cb); encode_df_inject(inj_n, inj_pos, dfCapP, 0); end(); inj_n = 0;
            }
            if (issued == 0 && !inj_n) inj_pos = pos + fed;
            if (mk && (issued > 0 || pend)) {  // the previous position's MTP entry (token: the one fed now)
              begin(cb);
              if (issued == 0) encode_mtp(pend, pos + fed - pend, hkeep, 0, mtp_tok, 0);
              else encode_mtp(1, pos + fed + issued - 1, hkeep, 0, amax, (size_t)issued * 32);
              end();
            }
            df_from = inj_pos; df_dst = dfCapP;
            if (issued == 0) encode_pass(cb, 1, pos + fed, 1, false, 0, 1, true, true);
            else encode_pass(cb, 1, pos + fed + issued, 1, true, issued, issued + 1, true, true);
            df_from = INT_MAX;
            if (mk) { begin(cb); copy_buf(H, 0, hkeep, 0, S.HCD * 2); end(); }
            [cb commit];
            fl[issued] = cb;
          }
          ++issued;
        }
        if (done >= issued) break;
        wait(fl[done], "decode");
        gsum += fl[done].GPUEndTime - fl[done].GPUStartTime;
        fl[done] = nil;
        ++done;
        if (stop_at < 0 && (int)out.size() < maxn) {
          const int t = ((int*)amax.contents)[done * 8];  // step done-1 wrote slot done
          out.push_back(t);
          gs.tok_t.push_back(now_s());
          ++pushed;
          if (is_stop(t)) stop_at = (int)out.size() - 1;
          if (stream_out(out, stop_at)) maxn = (int)out.size();
        }
      }
      fed += issued; inj_n += issued;
      if (mk) { pend = 1; ptok = {out.back()}; }
      gs.passes += issued; gs.gpu_verify_s += gsum; gs.gpu_verify_at[1] += gsum; gs.verify_n[1] += issued;
      csum[0] += (now_s() - tr0) * 1e3; ccnt[0] += issued;  // wall ms per step
      if (df_trace) fprintf(stderr, "[eryth] df round %d: %d plain steps, %.2f ms each\n", rnd, issued, (now_s() - tr0) * 1e3 / issued);
      rnd += issued;
      if (!forced) {  // a guard step is not a stretch without drafts: the width estimates stay as they are
        idle += issued;
        for (int k = 0; k < 7; ++k) q[k] += (1.0 - std::pow(0.98, issued)) * (qprior[k] - q[k]);
      }
      if (issued > pushed) {  // the last step fed the final token (a stop or token maxn): its logits are nextlog
        nextlog.assign(lg, lg + S.VOCAB);
        break;
      }
      continue;
    }
    // One command buffer per round (context update, drafts, verify: the drafts reach the verify pass's embedding
    // through tok_in on the GPU), unless the drafts are corrupted on the CPU (df_wrong) or QW_DFSPLIT=1 asks for
    // separate draft and verify GPU times.
    const bool split = df_wrong || df_split;
    id<MTLCommandBuffer> cbd = [queue commandBufferWithUnretainedReferences];
    // The drafter's context is updated lazily: rounds without drafts leave their captured rows pending in dfCapP
    // (contiguous from inj_pos) and the next drafting round enters them all, 8 rows per matmul instead of 1.
    const bool dfd = nd > 0 && !use_m && !pl;  // a DFlash draft this round
    id<MTLCommandBuffer> cbm = nil;     // DFlash probe round: MTP entries and shadow draft
    if (probing && !use_m && pend) {
      cbm = [queue commandBufferWithUnretainedReferences];
      begin(cbm); encode_mtp(pend, pos + fed - pend, hkeep, 0, mtp_tok, 0, true, mtp_tok, SHADOW); end();
      [cbm commit];
    }
    begin(cbd);
    if (inj_n && (dfd || inj_n + 1 + K > 64)) { encode_df_inject(inj_n, inj_pos, dfCapP, 0); inj_n = 0; }
    if (pend && !cbm) encode_mtp(pend, pos + fed - pend, hkeep, 0, mtp_tok, 0, use_m, tok_in, 4);  // + the MTP draft
    if (dfd) encode_df_draft(nd);
    end();
    if (split) [cbd commit];
    if (df_wrong) {  // test: corrupt some drafts (the output must not change)
      wait(cbd, "draft");
      for (int j = 0; j < nd; ++j) if (df_wrong == 1 || (gs.passes * 7 + j) % 3 == 0) ti[1 + j] = (ti[1 + j] + 1) % S.VOCAB;
    }
    const int cur0 = cur;
    id<MTLCommandBuffer> cb = split ? [queue commandBufferWithUnretainedReferences] : cbd;
    if (!inj_n) inj_pos = pos + fed;
    df_from = inj_pos; df_dst = dfCapP;  // verify rows land after the pending ones
    // fast mode: drafting rounds verify through the batched kernels (lossy); MTP probe rounds (auto) stay exact
    if (!json && fast_vp && nd > 0 && !mk) encode_verify_p(cb, 1 + nd, pos + fed, 1);
    else encode_pass(cb, 1 + nd, pos + fed, 0, false, 0, 1, true, true);
    df_from = INT_MAX;
    if (mk) { begin(cb); copy_buf(H, 0, hkeep, 0, (size_t)(1 + nd) * S.HCD * 2); end(); }
    [cb commit];
    wait(cb, "verify");
    if (split) wait(cbd, "draft");
    const double gd = split ? cbd.GPUEndTime - cbd.GPUStartTime : 0.0;
    gs.gpu_draft_s += gd;
    const double gv = cb.GPUEndTime - cb.GPUStartTime;
    gs.gpu_verify_s += gv; gs.gpu_verify_at[1 + nd] += gv; gs.verify_n[1 + nd]++;
    ++gs.passes;
    const int* va = (const int*)amax.contents + 8;  // the verify pass's argmax per row
    int n = 0, next = -1;
    if (json) {
      n = json->verify((float*)logits.contents, ti + 1, nd, maxn - (int)out.size(), is_stop, next);
    } else {
      while (n < nd && draft_ok(va, ti, lg, n, fast_margin)) { fast_relaxed += va[n] != ti[1 + n]; ++n; }
      next = va[n];
    }
    ++rnd;
    if (cbm) {
      wait(cbm, "mtp");
      if (rnd > 3) pd_x += (cbm.GPUEndTime - cbm.GPUStartTime) * 1e3;
      ++sh_n; sh_ok += ((const int*)mtp_tok.contents)[SHADOW / 4] == va[0];
    }
    if (use_m) {
      pm_ms += (now_s() - tr0) * 1e3; ++pm_n; ++sh_n; sh_ok += n; df_mtp_rounds++;
    } else if (pl) {  // prompt-lookup rounds stay out of the width estimates
      ++pld_rounds; pld_drafted += nd; pld_accepted += n;
    } else {
      idle = nd ? 0 : idle + 1;
      // wall ms of the round: GPU time plus the CPU sync gap. Not the first round (rnd 1 here): it carries the
      // drafter's first-use cost (up to 2x a steady round on M5 Max), and as the only sample of width K it set dr
      // and kept 8-bit DFlash on plain decode for most of a run (1.09 vs 2.65 tokens per round, code 2K)
      if (rnd > 1) { csum[nd] += (now_s() - tr0) * 1e3; ccnt[nd]++; }
      if (df_trace) fprintf(stderr, "[eryth] df round %d: %d drafts, %d kept, wall %.2f ms, gpu %.2f ms\n", rnd - 1, nd, n, (now_s() - tr0) * 1e3, (gv + gd) * 1e3);
      if (probing && rnd > 3) { pd_ms += (now_s() - tr0) * 1e3; pd_tok += 1 + n; }  // not the first rounds
    }
    for (int k = 0; k < 7; ++k) {
      if (use_m || pl) break;
      if (k < nd && k <= n) q[k] += df_alpha * ((k < n ? 1.0 : 0.0) - q[k]);  // offered after k accepted drafts
      else q[k] += 0.02 * (qprior[k] - q[k]);
    }
    gs.drafted += nd;
    for (int i = 0; i < nd; ++i) gs.drafted_at[i]++;
    for (int i = 0; i < n; ++i) gs.accepted_at[i]++;
    // fast mode near-tie guard: the first used row (0..n) whose top-2 gap is under tau ends the round before its token
    int g = -1;
    if (!json && fast_guard > 0 && (fast_vp || ecap > 0) && nd > 0 && !mk && df_adapt)
      for (int r = 0; r <= n; ++r) if (top2_gap(lg + (size_t)r * S.VOCAB, S.VOCAB) < (float)fast_guard) { g = r; break; }
    int keep = g >= 0 ? g : n;
    bool stopped = false;
    for (int i = 0; i < keep; ++i) if (is_stop(ti[1 + i])) { keep = i + 1; stopped = true; break; }
    gs.accepted += keep;
    const double tnow = now_s();
    for (int i = 0; i < keep; ++i) { out.push_back(ti[1 + i]); gs.tok_t.push_back(tnow); }
    // cut by the guard: the last kept draft stays unfed (rows 0..keep-1 are kept) and the next round is one exact
    // decode step that feeds it and decides the token the fast pass was unsure of
    const bool cut = g >= 0 && !stopped && (int)out.size() < maxn;
    const int m = cut ? keep : 1 + keep;
    pending_commit = m;
    cur = (cur0 + m) % NSLOT;
    inj_n += m;
    fed += m;
    if (mk) { pend = m; ptok.assign(ti + 1, ti + 1 + keep); }
    if (cut) {
      ++fast_guarded; force_plain = 1;
      if (stream_out(out, stop_at)) maxn = (int)out.size();
      continue;
    }
    if (stopped || (int)out.size() >= maxn) {
      if (stopped) stop_at = (int)out.size() - 1;
      nextlog.assign(lg + (size_t)(m - 1) * S.VOCAB, lg + (size_t)m * S.VOCAB);
      break;
    }
    out.push_back(next);
    gs.tok_t.push_back(tnow);
    if (mk) ptok.push_back(next);
    if (stream_out(out, stop_at)) maxn = (int)out.size();
  }
  if (mk) mtp_pend = feed_final ? mtp_settle(pend, ptok, pos + fed) : 0;  // not fed to the end: no state to continue
  else if (has_mtp) mtp_gap = true;
  if (inj_n) {  // keep the drafter's context complete for a later request
    id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
    begin(cb); encode_df_inject(inj_n, inj_pos, dfCapP, 0); end();
    [cb commit];
    wait(cb, "dflash context");
  }
}

template <typename StopF>
void Engine::spec_loop(std::vector<int>& out, int& stop_at, int maxn, const SampleP& sp_, std::mt19937_64& rng, int K,
                       bool use_mtp, bool feed_final, StopF is_stop, JsonSampler* json, int fed0, const std::vector<int>* ptok0) {
  const bool greedy = sp_.temperature <= 0.f;
  const int pos = n_tokens;  // fed0 > 0: a continued dflash_loop (auto mode) has fed out[0..fed0) already
  const double margin = use_mtp && mtp_gap ? 0 : fast_margin;
  K = std::min(K, NSLOT - 2);  // smode 0 writes slot (cur+1+t)%NSLOT: a pass may hold at most NSLOT-1 tokens
  std::vector<int> h;          // token history for prompt lookup
  if (!use_mtp) { h = live_toks; h.insert(h.end(), out.begin(), out.end()); }
  int fed = fed0;
  // pending MTP rows: hkeep rows [0, pend) hold the target states of positions pos+fed-pend.., each followed by
  // ptok[r]; the last of them is out.back(), the next token to feed. A fresh call has at most one such row; a continued
  // dflash_loop hands over the tokens of all of its rows (ptok0): up to NTMAX after a round that kept its drafts
  int pend = has_mtp ? mtp_pend : 0;
  if (use_mtp && pend == 0) die("MTP state missing (no pending row)");
  std::vector<int> ptok;
  if (ptok0) ptok = *ptok0;
  else if (pend) ptok = {out.back()};
  if ((int)ptok.size() < pend) die("mtp: %d pending rows, %zu tokens", pend, ptok.size());
  int* ti = (int*)tok_in.contents;
  int* pt = has_mtp ? (int*)mtp_tok.contents : nullptr;
  const size_t SCRATCH = 4 * 504;  // mtp_tok bytes for the argmax of sampled drafts (unused)
  std::vector<std::vector<double>> qv;  // sampled drafts: their distributions
  const float* lg = (const float*)logits.contents;
  auto wait = [&](id<MTLCommandBuffer> cb, const char* what) {
    gpu_wait(cb);
    if (cb.error) die("%s failed: %s", what, cb.error.localizedDescription.UTF8String);
  };
  for (int round = 0;; ++round) @autoreleasepool {  // per round: the 1-3 command buffers of a round go with it
    for (int r = 0; r < pend; ++r) pt[r] = ptok[r];
    if (is_stop(out.back()) || (int)out.size() >= maxn) {
      if (is_stop(out.back())) stop_at = (int)out.size() - 1;
      if (!feed_final) break;
      // feed the last token alone (after the pending MTP entries); its logits become nextlog
      ti[0] = out.back();
      id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
      if (pend) { begin(cb); encode_mtp(pend, pos + fed - pend, hkeep, 0, mtp_tok, 0); end(); }
      df_gen_pass(cb, pos + fed, 1);
      encode_pass(cb, 1, pos + fed, 1, false, 0, 1, true, true);
      if (has_mtp) { begin(cb); copy_buf(H, 0, hkeep, 0, S.HCD * 2); end(); }
      [cb commit];
      wait(cb, "decode");
      ++gs.passes; ++fed;
      pend = has_mtp ? 1 : 0;
      nextlog.assign(lg, lg + S.VOCAB);
      break;
    }
    const int kmax = std::min(K, maxn - (int)out.size());
    ti[0] = out.back();
    int nd = 0;
    id<MTLCommandBuffer> cbd = nil;
    if (use_mtp) {
      nd = kmax;
      if (greedy || json) {
        // draft 1 from the last pending row, the others chained on the MTP block's own state: all on the GPU,
        // the drafts land in tok_in[1..nd] for the verify pass
        cbd = [queue commandBufferWithUnretainedReferences];
        begin(cbd);
        encode_mtp(pend, pos + fed - pend, hkeep, 0, mtp_tok, 0, true, tok_in, 4);
        for (int j = 1; j < nd; ++j)
          encode_mtp(1, pos + fed + j - 1, H, (size_t)(j == 1 ? pend - 1 : 0) * S.HCD * 2, tok_in, 4 * j, true, tok_in,
                     4 * (j + 1));
        end();
        [cbd commit];
        if (mtp_wrong) {
          wait(cbd, "draft");
          for (int j = 0; j < nd; ++j)
            if (mtp_wrong == 1 || (round * 7 + j) % 3 == 0) ti[1 + j] = (ti[1 + j] + 1) % S.VOCAB;
        }
      } else {
        // sampled: each draft is drawn on the CPU from the MTP head's distribution (same sampling settings)
        qv.clear();
        for (int j = 0; j < nd; ++j) {
          id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
          begin(cb);
          if (j == 0) encode_mtp(pend, pos + fed - pend, hkeep, 0, mtp_tok, 0, true, mtp_tok, SCRATCH, true, 0);
          else encode_mtp(1, pos + fed + j - 1, H, (size_t)(j == 1 ? pend - 1 : 0) * S.HCD * 2, tok_in, 4 * j, true,
                          mtp_tok, SCRATCH, true, j);
          end();
          [cb commit];
          wait(cb, "draft");
          gs.gpu_draft_s += cb.GPUEndTime - cb.GPUStartTime;
          Dist q = dist((const float*)mtp_logits.contents + (size_t)j * S.VOCAB, S.VOCAB, sp_);
          ti[1 + j] = draw(q, rng);
          qv.push_back(dense(q, S.VOCAB));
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
    df_gen_pass(cb, pos + fed, 1 + nd);
    encode_pass(cb, 1 + nd, pos + fed, 0, false, 0, 1, true, true);
    if (has_mtp) { begin(cb); copy_buf(H, 0, hkeep, 0, (size_t)(1 + nd) * S.HCD * 2); end(); }
    [cb commit];
    wait(cb, "verify");
    if (cbd) { wait(cbd, "draft"); gs.gpu_draft_s += cbd.GPUEndTime - cbd.GPUStartTime; }
    const double gv = cb.GPUEndTime - cb.GPUStartTime;
    gs.gpu_verify_s += gv; gs.gpu_verify_at[1 + nd] += gv; gs.verify_n[1 + nd]++;
    ++gs.passes;
    const int* am = (const int*)amax.contents + 8;
    int n = 0, next = -1;
    if (json) {
      n = json->verify((float*)logits.contents, ti + 1, nd, maxn - (int)out.size(), is_stop, next);
    } else if (greedy) {  // margin > 0 (--fast-accept): also keep a draft within the margin of the row's top logit
      while (n < nd && draft_ok(am, ti, lg, n, margin)) { fast_relaxed += am[n] != ti[1 + n]; ++n; }
      next = am[n];
    } else {
      for (; n < nd; ++n) {
        int repl;
        if (!spec_accept(dist(lg + (size_t)n * S.VOCAB, S.VOCAB, sp_), qv[n], ti[1 + n], rng, &repl)) { next = repl; break; }
      }
      if (next < 0) next = draw(dist(lg + (size_t)nd * S.VOCAB, S.VOCAB, sp_), rng);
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
      nextlog.assign(lg + (size_t)(m - 1) * S.VOCAB, lg + (size_t)m * S.VOCAB);
      break;
    }
    out.push_back(next);
    if (!use_mtp) h.push_back(next);
    if (has_mtp) ptok.push_back(next);
    gs.tok_t.push_back(tnow);
    if (stream_out(out, stop_at)) maxn = (int)out.size();
  }
  if (has_mtp) mtp_pend = feed_final ? mtp_settle(pend, ptok, pos + fed) : 0;
}
