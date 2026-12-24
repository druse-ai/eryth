// Muse Glimmer's live state for `eryth serve`: prefill and generate after what is already in the KV, and snapshots of
// that KV (the server's prompt cache).
#include "glimmer.h"
#include "engine.h"
#include "cli.h"
#include "json_constraint.h"

void Glimmer::live_prefill(const std::vector<int>& toks) {
  if (toks.empty()) return;
  // the drafter's ring gets the features of these tokens' last W positions (older ones are outside its window)
  const int end = n_tokens + (int)toks.size();
  if (has_df) { cap_buf = capP; cap_from = std::max(n_tokens, end - D.W); cap_base = cap_from; }
  prefill(toks, n_tokens);  // chunks start at absolute positions: a prefix plus the rest gives the same KV as one call
  if (has_df) {
    cap_buf = nil;
    open_cb();
    df_inject(capP, 0, end - cap_from, cap_from);
    wait_ok(commit_cb(), "drafter inject");
  }
  live_toks.insert(live_toks.end(), toks.begin(), toks.end());
  n_tokens += (int)toks.size();
  kv_hi = std::max(kv_hi, n_tokens);
  const float* lg = (const float*)logits.contents;
  nextlog.assign(lg, lg + S.VOCAB);
}

std::vector<int> Glimmer::live_generate(int maxn, const SampleP& sp, const std::vector<int>& stop_ids, bool& hit_stop,
                                        JsonConstraint* grammar) {
  hit_stop = false;
  passes = 0;
  std::vector<int> out;
  if (n_tokens == 0 || nextlog.empty() || maxn <= 0) return out;
  maxn = std::min(maxn, maxctx - n_tokens);
  if (maxn <= 0) return out;
  Engine::SampleP ep;
  ep.temperature = sp.temperature; ep.top_p = sp.top_p; ep.min_p = sp.min_p; ep.top_k = sp.top_k; ep.seed = sp.seed;
  std::mt19937_64 rng(sp.seed);
  auto is_stop = [&](int t) { return std::find(stop_ids.begin(), stop_ids.end(), t) != stop_ids.end(); };
  size_t streamed = 0;
  auto stream = [&](int stop_at) {  // true: the listener asked to stop
    const size_t end = stop_at >= 0 ? std::min(out.size(), (size_t)stop_at + 1) : out.size();
    if (!on_tokens || end <= streamed) return false;
    const bool s = on_tokens(out.data() + streamed, (int)(end - streamed));
    streamed = end;
    return s;
  };
  auto choose = [&](float* row) { return grammar->choose(row, S.VOCAB, ep, rng); };
  out.push_back(grammar ? choose(nextlog.data()) : Engine::sample(nextlog.data(), S.VOCAB, ep, rng));
  if (stream(-1)) maxn = 1;
  int stop_at = is_stop(out[0]) ? 0 : -1;
  const int pos = n_tokens;
  for (int i = 0; i < 3; ++i) spec_drafted[i] = spec_accepted[i] = 0;
  spec_dn = spec_an = 0;
  spec_rounds = 0; spec_draft_ms = spec_verify_ms = 0;
  const bool draft = (sp.temperature <= 0.f || df_sampled) && has_df && df_max > 0;
  if ((grammar || draft) && stop_at < 0 && maxn > 1) {
    // DFlash: rounds of drafts verified in one pass each (glimmer_spec.mm); greedy: the output is plain greedy
    // decoding's; sampled: speculative sampling, each token distributed as plain sampling draws it.
    // stop() sees every new token in order: it streams it and ends the run at a stop id or a cancel.
    // a sampled generate before this one fed positions the ring lacks: drafts start at this position all the same
    // (a stale ring costs acceptance, never output)
    if (draft) df_n = pos;
    SpecRun sr;
    sr.K = draft ? std::min(df_max, NTMAX - 1) : 0;
    if (grammar) {
      sr.choose = choose;
      sr.forced = [&](int* ids, int cap) { return grammar->forced(ids, cap); };
    }
    sr.pld = pld;
    sr.hist = &live_toks;
    std::vector<double> tt;
    bool cancel = false;
    auto stop = [&](int t) {
      if ((int)out.size() > 1 && !cancel && stream(-1)) cancel = true;  // out[0] was streamed above
      if (is_stop(t) && stop_at < 0) stop_at = (int)out.size() - 1;
      return cancel || stop_at >= 0;
    };
    if (grammar || sp.temperature <= 0.f) glimmer_spec_decode(*this, sr, out[0], pos, maxn, out, tt, stop);
    else {
      sr.qscale = S.OMUL * df_qmul;
      glimmer_spec_sample(*this, sr, out[0], pos, maxn, out, sp, rng, stop);
    }
    if (stop_at >= 0) out.resize(stop_at + 1);
    // the state ends after out.back(): one decode pass feeds it at its position (it is the round's last argmax, not
    // yet fed, or a token a verify pass already fed: the same token at the same position), for the next logits and
    // its features; the rows still pending go to the drafter's ring with it
    const int last = pos + (int)out.size() - 1;
    int pend = sr.pend;
    if (pend && last - sr.pend_pos + 1 > NTMAX) {  // capV holds NTMAX rows: the pending ones (all before last) first
      open_cb();
      df_inject(capV, 0, pend, sr.pend_pos);
      wait_ok(commit_cb(), "drafter inject");
      pend = 0;
    }
    if (draft) { cap_buf = capV; cap_from = last; cap_base = pend ? sr.pend_pos : last; }
    ((int*)tok.contents)[0] = out.back();
    @autoreleasepool { wait_ok(decode_pass(last, 0), "decode"); }
    if (draft) {
      cap_buf = nil;
      open_cb();
      df_inject(capV, 0, last + 1 - cap_base, cap_base);
      wait_ok(commit_cb(), "drafter inject");
    }
    passes = sr.rounds + 1;
    spec_rounds = draft ? sr.rounds : 0;
    for (int i = 1; i < (int)sr.tried_at.size(); ++i) {
      if (i <= 3) { spec_drafted[i - 1] = sr.tried_at[i]; spec_accepted[i - 1] = sr.acc_at[i]; }
      spec_dn += sr.tried_at[i]; spec_an += sr.acc_at[i];
    }
    for (auto& kv : sr.draft_ms) for (double m : kv.second) spec_draft_ms += m;
    for (auto& kv : sr.gpu_ms) for (double m : kv.second) spec_verify_ms += m;
    const float* lg = (const float*)logits.contents;
    nextlog.assign(lg, lg + S.VOCAB);
    if (stop_at >= 0) hit_stop = true;
    stream(stop_at);
    live_toks.insert(live_toks.end(), out.begin(), out.end());
    n_tokens += (int)out.size();
    kv_hi = std::max(kv_hi, n_tokens + NTMAX);
    return out;
  }
  if (sp.temperature <= 0.f) {
    // pass i feeds out[i] at position pos + i; its argmax (out[i + 1]) goes to tok[0] for pass i + 1 and to the
    // history slot i. Pass i may run once out[0..i-1] hold no stop and i < maxn; two passes in flight.
    std::vector<id<MTLCommandBuffer>> inflight;
    int issued = 0, done = 0;
    while (true) {
      while (issued - done < 2 && issued < maxn && issued <= (int)out.size() && (stop_at < 0 || issued <= stop_at)) {
        @autoreleasepool {
          if (issued == 0) ((int*)tok.contents)[0] = out[0];
          inflight.push_back(decode_pass(pos + issued, issued));
        }
        ++issued;
      }
      if (done >= issued) break;
      id<MTLCommandBuffer> c = inflight[done];
      inflight[done] = nil;
      wait_ok(c, "decode");
      ++done;
      if ((int)out.size() == done && done < maxn && stop_at < 0) {
        const int t = hist_tok(done - 1);
        out.push_back(t);
        if (is_stop(t)) stop_at = (int)out.size() - 1;
        if (stream(stop_at)) maxn = (int)out.size();
      }
    }
    passes = issued;
  } else {
    for (int i = 0;; ++i) {
      ((int*)tok.contents)[0] = out[i];
      @autoreleasepool { wait_ok(decode_pass(pos + i, i), "decode"); }
      ++passes;
      if (stop_at >= 0 || i + 1 >= maxn) break;
      out.push_back(Engine::sample((const float*)logits.contents, S.VOCAB, ep, rng));
      if (is_stop(out.back())) stop_at = i + 1;
      if (stream(stop_at)) maxn = (int)out.size();
    }
  }
  const float* lg = (const float*)logits.contents;
  nextlog.assign(lg, lg + S.VOCAB);
  if (stop_at >= 0) { out.resize(stop_at + 1); hit_stop = true; }
  stream(stop_at);
  // every pass that ran fed one token: out.size() of them (a pass is issued only for a token in out)
  live_toks.insert(live_toks.end(), out.begin(), out.end());
  n_tokens += (int)out.size();
  kv_hi = std::max(kv_hi, n_tokens + NTMAX);
  return out;
}

// ---------------------------------------------------------------- snapshots
size_t Glimmer::snap_budget() const {
  if (const char* b = getenv("GL_SNAP_BUDGET")) return (size_t)strtoull(b, nullptr, 10);
  const double ws = dev.recommendedMaxWorkingSetSize, reserve = 1.0e9;
  return ws > reserve ? (size_t)(ws - reserve) : 0;
}

// per layer, K then V, each [NKV][m][HD] with m = n (global) or min(n, ring) (local, ring slots 0..m-1)
static size_t snap_layer_bytes(const Glimmer& g, int li, int n) {
  const size_t m = g.L[li].global ? (size_t)n : (size_t)std::min(n, g.ring);
  return 2 * m * g.S.NKV * g.S.HD * 2;
}

void Glimmer::snap_copy(const Snap& s, bool save) {
  id<MTLCommandBuffer> c = [queue commandBuffer];
  id<MTLBlitCommandEncoder> bl = [c blitCommandEncoder];
  size_t off = 0;
  const size_t row = (size_t)S.HD * 2;
  for (int li = 0; li < S.NLAYER; ++li) {
    const size_t cap = L[li].global ? maxctx : ring, m = L[li].global ? s.n : std::min(s.n, ring);
    for (int kv = 0; kv < 2; ++kv)
      for (int h = 0; h < S.NKV; ++h) {
        id<MTLBuffer> live = kv ? Vc[li] : Kc[li];
        const size_t lo = (size_t)h * cap * row, n = m * row;
        if (save) [bl copyFromBuffer:live sourceOffset:lo toBuffer:s.kv destinationOffset:off size:n];
        else [bl copyFromBuffer:s.kv sourceOffset:off toBuffer:live destinationOffset:lo size:n];
        off += n;
      }
  }
  if (has_df) {  // the drafter's ring, whole: positions sit at slot position % W
    const size_t rb = dRK.length;
    if (save) { [bl copyFromBuffer:dRK sourceOffset:0 toBuffer:s.kv destinationOffset:off size:rb];
                [bl copyFromBuffer:dRV sourceOffset:0 toBuffer:s.kv destinationOffset:off + rb size:rb]; }
    else { [bl copyFromBuffer:s.kv sourceOffset:off toBuffer:dRK destinationOffset:0 size:rb];
           [bl copyFromBuffer:s.kv sourceOffset:off + rb toBuffer:dRV destinationOffset:0 size:rb]; }
  }
  [bl endEncoding];
  [c commit];
  wait_ok(c, "snapshot copy");
}

bool Glimmer::evict_snap() {
  if (snaps.empty()) return false;
  int vi = 0;
  for (int i = 1; i < (int)snaps.size(); ++i) if (snaps[i].used < snaps[vi].used) vi = i;
  fprintf(stderr, "[eryth] evicting snapshot %s (%zu bytes): GPU memory budget\n", snaps[vi].name.c_str(), snap_bytes(snaps[vi]));
  evicted.push_back(snaps[vi].name);
  erase_snap(vi);
  return true;
}

bool Glimmer::snap_is_prefix(const Snap& s) const {
  return s.n <= n_tokens && std::equal(s.toks.begin(), s.toks.end(), live_toks.begin()) && s.imgs.size() <= live_imgs.size() &&
         std::equal(s.imgs.begin(), s.imgs.end(), live_imgs.begin()) &&
         (s.imgs.size() == live_imgs.size() || live_imgs[s.imgs.size()].pos >= s.n);
}

size_t Glimmer::take_snapshot(const std::string& name) {
  drop_snap(name);
  if (n_tokens == 0) return 0;
  size_t need = 0;
  for (int li = 0; li < S.NLAYER; ++li) need += snap_layer_bytes(*this, li, n_tokens);
  if (has_df) need += dRK.length + dRV.length;
  while ((size_t)dev.currentAllocatedSize + need > snap_budget() && evict_snap()) {}
  if ((size_t)dev.currentAllocatedSize + need > snap_budget()) return 0;
  Snap s;
  s.name = name; s.n = n_tokens; s.df_n = df_n; s.kv_hi = kv_hi; s.toks = live_toks; s.imgs = live_imgs; s.nextlog = nextlog; s.used = ++use_clock;
  s.kv = watched([dev newBufferWithLength:need options:MTLResourceStorageModePrivate]);  // not raw(): nil is an answer
  if (!s.kv) return 0;
  snap_copy(s, true);
  snaps.push_back(std::move(s));
  return snap_bytes(snaps.back());
}

Glimmer::Snap* Glimmer::find_snap(const std::string& name) {
  for (auto& s : snaps) if (s.name == name) return &s;
  return nullptr;
}

void Glimmer::restore_snapshot(Snap& s) {
  snap_copy(s, false);
  n_tokens = s.n; live_toks = s.toks; live_imgs = s.imgs; nextlog = s.nextlog; df_n = s.df_n;
  kv_hi = s.kv_hi;  // the ring is the snapshot's, with what was written past n before it was taken
  s.used = ++use_clock;
}

std::string Glimmer::rewind(int n) {
  if (n <= 0 || n > n_tokens) return "rewind needs 0 < n <= n_tokens";
  if (n == n_tokens) return "";
  if (kv_hi > ring && kv_hi - n > rewind_max())  // up to ring positions, no row was overwritten
    return strf("rewind of %d positions (from %d written) is past the local layers' ring (%d)", kv_hi - n, kv_hi, rewind_max());
  for (const auto& im : live_imgs)
    if (im.pos < n && im.end() > n) return "rewind would cut an image";
  live_imgs.erase(std::remove_if(live_imgs.begin(), live_imgs.end(), [&](const ImgSpan& im) { return im.pos >= n; }),
                  live_imgs.end());
  n_tokens = n;
  live_toks.resize(n);
  nextlog.clear();  // the logits after position n-1 are not kept: the caller prefills from n
  df_n = std::min(df_n, n);  // the drafter's ring past n is stale until refilled (costs acceptance, never output)
  return "";
}

void Glimmer::drop_snap(const std::string& name) {
  for (size_t i = snaps.size(); i-- > 0;) if (snaps[i].name == name) erase_snap(i);
}

void Glimmer::erase_snap(size_t i) {
  Wiper::shred(queue, {snaps[i].kv});
  snaps.erase(snaps.begin() + i);
}

void Glimmer::purge() {
  wiper.wipe(queue);
  reset();
  std::vector<int>().swap(live_toks);  // freed, not only empty: overwritten (wipe.h)
  std::vector<float>().swap(nextlog);
  std::vector<ImgSpan>().swap(live_imgs);
}
