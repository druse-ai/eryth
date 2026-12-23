// The live state and snapshots: recurrent state, KV copy-on-write.
#include "engine.h"

size_t Engine::snap_budget() const {
  if (const char* b = getenv("QW_SNAP_BUDGET")) return (size_t)strtoull(b, nullptr, 10);
  if (const char* h = getenv("QW_SNAP_HEADROOM")) {
    if (!snap_base) snap_base = dev.currentAllocatedSize;
    return snap_base + (size_t)strtoull(h, nullptr, 10);
  }
  double ws = dev.recommendedMaxWorkingSetSize, reserve = 1.0e9 + (pb_ready ? 0.0 : 0.8e9 + 128.0 * maxctx);
  return ws > reserve ? (size_t)(ws - reserve) : 0;
}

bool Engine::evict_lru(const Snap* keep) {
  int vi = -1;
  for (int i = 0; i < (int)snaps.size(); ++i)
    if (&snaps[i] != keep && (vi < 0 || snaps[i].used < snaps[vi].used)) vi = i;
  if (vi < 0) return false;
  fprintf(stderr, "[eryth] evicting snapshot %s (%zu bytes): GPU memory budget\n", snaps[vi].name.c_str(), snap_bytes(snaps[vi]));
  evicted.push_back(snaps[vi].name);
  erase_snap(vi);
  return true;
}

size_t Engine::rec_bytes() const {
  return (size_t)nlin * state_bytes() + (size_t)nlin * (S.CONVK - 1) * S.CONVD * 2 + pconv_bytes() + (has_mtp ? S.HCD * 2 : 0);
}

void Engine::kv_loc(const KVV& v, int a, int kind, int h, int idx, __strong id<MTLBuffer>& b, size_t& off) {
  if (!v.buf) {
    if (kind == 0) { b = Kc[a]; off = ((size_t)h * maxctx + idx) * krow; }
    else if (kind == 1) { b = Vc[a]; off = ((size_t)h * maxctx + idx) * krow; }
    else if (kind == 2) { b = IK[a]; off = (size_t)idx * S.IHD * 2; }
    else { b = BK[a]; off = (size_t)idx * bkrow; }
    return;
  }
  int L = v.n - v.s, B = v.n / S.CR - v.s / S.CR;
  size_t base = (size_t)a * kv_layer_bytes(L, B);
  b = v.buf;
  if (kind <= 1) off = base + ((size_t)(kind * S.NKV + h) * L + (idx - v.s)) * krow;
  else if (kind == 2) off = base + (size_t)2 * S.NKV * L * krow + (size_t)(idx - v.s) * S.IHD * 2;
  else off = base + (size_t)2 * S.NKV * L * krow + (size_t)L * S.IHD * 2 + (size_t)(idx - v.s / S.CR) * bkrow;
}

void Engine::kv_copy(id<MTLBlitCommandEncoder> bl, const KVV& src, const KVV& dst, int p0, int p1, int b0, int b1) {
  for (int a = 0; a < natt; ++a) {
    for (int kind = 0; kind < 4; ++kind) {
      int lo = kind == 3 ? b0 : p0, hi = kind == 3 ? b1 : p1;
      if (hi <= lo) continue;
      size_t row = kind <= 1 ? krow : kind == 2 ? S.IHD * 2 : bkrow;
      for (int h = 0; h < (kind <= 1 ? S.NKV : 1); ++h) {
        id<MTLBuffer> sb, db; size_t so, dof;
        kv_loc(src, a, kind, h, lo, sb, so); kv_loc(dst, a, kind, h, lo, db, dof);
        [bl copyFromBuffer:sb sourceOffset:so toBuffer:db destinationOffset:dof size:(size_t)(hi - lo) * row];
      }
    }
  }
}

void Engine::kv_release(int q, const Snap* except) {
  // the private segments this needs (the old ones stay allocated until the copies complete): evict until they fit
  std::string keep = except ? except->name : std::string();
  while (true) {
    size_t need = 0;
    for (auto& y : snaps) {
      const int f = kv_from(y, q);
      if (y.name != keep && y.s > f) need += (size_t)natt * kv_layer_bytes(y.n - f, y.n / S.CR - f / S.CR);
    }
    if (need == 0 || fits(need)) break;
    const Snap* kp = nullptr;
    for (auto& y : snaps) if (y.name == keep) kp = &y;
    if (!evict_lru(kp)) break;
  }
  if (except) for (auto& y : snaps) if (y.name == keep) except = &y;  // erase may have moved it
  id<MTLCommandBuffer> cb = nil; id<MTLBlitCommandEncoder> bl = nil;
  struct Upd { Snap* y; id<MTLBuffer> kv; int s; };
  std::vector<Upd> upd;  // published once the copies completed
  for (auto& y : snaps) {
    const int f = kv_from(y, q);
    if (&y == except || y.s <= f) continue;
    if (!cb) { cb = [queue commandBuffer]; bl = [cb blitCommandEncoder]; }
    int L = y.n - f, B = y.n / S.CR - f / S.CR;
    id<MTLBuffer> nb = raw((size_t)natt * kv_layer_bytes(L, B));
    KVV live{nil, 0, 0}, old{y.kv, y.s, y.n}, nw{nb, f, y.n};
    kv_copy(bl, live, nw, f, y.s, f / S.CR, y.s / S.CR);
    if (y.kv) kv_copy(bl, old, nw, y.s, y.n, y.s / S.CR, y.n / S.CR);
    upd.push_back({&y, nb, f});
  }
  if (!cb) return;
  [bl endEncoding]; [cb commit];
  wait_ok(cb, "snapshot copy-on-write");
  std::vector<id<MTLBuffer>> old;
  for (auto& u : upd) { old.push_back(u.y->kv); u.y->kv = u.kv; u.y->s = u.s; }
  Wiper::shred(queue, old);
}

void Engine::purge() {
  kv_release(0);  // snapshots that share the live KV get their own copy of it first
  wiper.wipe(queue);
  reset();
  std::vector<int>().swap(live_toks);  // freed, not only empty: overwritten (wipe.h)
  std::vector<float>().swap(nextlog);
  std::vector<ImgSpan>().swap(live_imgs);
  std::vector<uint8_t>().swap(arena);
}

void Engine::flush_commit() {
  if (pending_commit <= 0) return;
  id<MTLCommandBuffer> cb = [queue commandBuffer];
  enc = [cb computeCommandEncoder];
  sp = StepP{0, 0, cur, 1, NSLOT, 0, maxctx, 0, pending_commit, NTMAX};
  uint32_t nl = nlin;
  bind(dconv, 0, 0); bind(dpend, 0, 1); bind(pconv, 0, 2); bind(ppend, 0, 3); step_bytes(4); bytes(&nl, 4, 5);
  go_threads("commit", (nlin + 1) * S.CONVD, 256);
  [enc endEncoding]; [cb commit];
  wait_ok(cb, "conv commit");
  pending_commit = 0;
}

void Engine::rec_copy(id<MTLBlitCommandEncoder> bl, id<MTLBuffer> rec, bool to_snap) {
  size_t SL = state_bytes(), o = 0;
  for (int l = 0; l < nlin; ++l, o += SL) {
    size_t lo = ((size_t)l * NSLOT + cur) * SL;
    if (to_snap) [bl copyFromBuffer:dstate sourceOffset:lo toBuffer:rec destinationOffset:o size:SL];
    else [bl copyFromBuffer:rec sourceOffset:o toBuffer:dstate destinationOffset:lo size:SL];
  }
  size_t cb = (size_t)nlin * (S.CONVK - 1) * S.CONVD * 2, pb = pconv_bytes();
  if (to_snap) {
    [bl copyFromBuffer:dconv sourceOffset:0 toBuffer:rec destinationOffset:o size:cb];
    [bl copyFromBuffer:pconv sourceOffset:0 toBuffer:rec destinationOffset:o + cb size:pb];
    if (has_mtp) [bl copyFromBuffer:hkeep sourceOffset:0 toBuffer:rec destinationOffset:o + cb + pb size:S.HCD * 2];
  } else {
    [bl copyFromBuffer:rec sourceOffset:o toBuffer:dconv destinationOffset:0 size:cb];
    [bl copyFromBuffer:rec sourceOffset:o + cb toBuffer:pconv destinationOffset:0 size:pb];
    if (has_mtp) [bl copyFromBuffer:rec sourceOffset:o + cb + pb toBuffer:hkeep destinationOffset:0 size:S.HCD * 2];
  }
}

Engine::Snap* Engine::find_snap(const std::string& name) {
  for (auto& s : snaps) if (s.name == name) return &s;
  return nullptr;
}

size_t Engine::take_snapshot(const std::string& name) {
  drop_snap(name);
  flush_commit();
  const size_t need = rec_bytes() + nextlog.size() * 4 + live_toks.size() * 4;
  while (!fits(need)) if (!evict_lru(nullptr)) return 0;
  Snap s;
  s.name = name; s.n = s.s = n_tokens; s.toks = live_toks; s.imgs = live_imgs; s.nextlog = nextlog; s.used = ++snap_tick;
  s.rec = raw(rec_bytes());
  id<MTLCommandBuffer> cb = [queue commandBuffer];
  id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
  rec_copy(bl, s.rec, true);
  [bl endEncoding]; [cb commit];
  wait_ok(cb, "snapshot");
  snaps.push_back(s);
  return snap_bytes(snaps.back());
}

void Engine::restore_snapshot(Snap& x0) {
  const std::string nm = x0.name;
  kv_release(x0.s, &x0);
  Snap& x = *find_snap(nm);  // kv_release may have evicted others (moving x in the vector), never x
  x.used = ++snap_tick;
  id<MTLCommandBuffer> cb = [queue commandBuffer];
  id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
  rec_copy(bl, x.rec, false);
  if (x.kv) kv_copy(bl, KVV{x.kv, x.s, x.n}, KVV{nil, 0, 0}, x.s, x.n, x.s / S.CR, x.n / S.CR);
  [bl endEncoding]; [cb commit];
  wait_ok(cb, "restore");
  Wiper::shred(queue, {x.kv});
  x.kv = nil; x.s = x.n;  // live now holds all of it
  pending_commit = 0;
  mtp_pend = has_mtp && x.n > 0 ? 1 : 0;
  n_tokens = x.n; live_toks = x.toks; nextlog = x.nextlog;
  live_imgs = x.imgs; set_positions();
  if (!live_toks.empty()) memcpy(hist.contents, live_toks.data(), live_toks.size() * 4);
}

void Engine::live_prefill(const std::vector<int>& ids) {
  if (ids.empty()) return;
  kv_release(n_tokens);
  prefill(ids, n_tokens, true);
  const float* lg = (const float*)logits.contents + (size_t)(last_c - 1) * S.VOCAB;
  nextlog.assign(lg, lg + S.VOCAB);
  live_toks.insert(live_toks.end(), ids.begin(), ids.end());
  n_tokens += (int)ids.size();
}
