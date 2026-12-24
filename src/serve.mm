// `eryth serve`: the engine behind JSON lines on stdin/stdout (docs/protocol.md).
#include "cli.h"
#include "presets.h"
#include "json_constraint.h"

// serve's `logits` command writes its raw row only into the directory given with --dump-dir, under a plain file name:
// no path separators, no symbolic links, regular files with one name only. Returns an error text, empty if written.
std::string write_dump(int dirfd, const std::string& name, const void* data, size_t n) {
  if (dirfd < 0) return "dump is off: start the engine with --dump-dir DIR";
  if (name.empty() || name.size() > 255 || name == "." || name == ".." || name.find('/') != std::string::npos ||
      name.find('\0') != std::string::npos)
    return "dump must be a plain file name (it is written inside --dump-dir)";
  // O_NONBLOCK: a FIFO of that name fails instead of blocking the engine; truncated only once known to be a plain file
  const int fd = openat(dirfd, name.c_str(), O_WRONLY | O_CREAT | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC, 0600);
  if (fd < 0) return "cannot write " + name + ": " + strerror(errno);
  struct stat st;
  std::string err;
  if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_nlink != 1) err = "cannot write " + name + ": not a plain file";
  else if (ftruncate(fd, 0) != 0) err = "cannot write " + name + ": " + strerror(errno);
  const uint8_t* p = (const uint8_t*)data;
  for (size_t o = 0; err.empty() && o < n;) {
    const ssize_t r = write(fd, p + o, n - o);
    if (r < 0 && errno == EINTR) continue;
    if (r <= 0) err = "cannot write " + name + ": " + strerror(errno);
    else o += (size_t)r;
  }
  if (close(fd) != 0 && err.empty()) err = "cannot write " + name + ": " + strerror(errno);
  return err;
}
int open_dump_dir(const std::string& dir) {
  const int fd = open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
  if (fd < 0) die("--dump-dir %s: %s", dir.c_str(), strerror(errno));
  return fd;
}


GenReq gen_req(ServeReq& q, int df_max) {
  GenReq g;
  g.p.temperature = (float)q.fnum("temperature", 0);
  g.p.top_p = (float)q.fnum("top_p", 1);
  g.p.min_p = (float)q.fnum("min_p", 0);
  g.stream = q.flag("stream");
  g.seed = q.inum("seed", -1, 0, INT64_MAX);
  g.maxn = (int)q.inum("max_tokens", 256, 0, INT32_MAX);
  g.spec = (int)q.inum("spec", 0, 0, 3);
  g.mtp = (int)q.inum("mtp", -1, 0, 3);
  g.df = (int)q.inum("dflash", -1, 0, df_max);
  if (const JV* v = q.field("draft"); v && (v->t != JV::STR || (v->s != "preset" && v->s != "none")))
    q.fail("draft must be \"preset\" or \"none\"");
  else g.draft = q.str("draft");
  g.p.top_k = (int)q.inum("top_k", 0, 0, INT32_MAX);
  g.stop_ids = q.ints("stop_ids");
  if (!(g.p.temperature >= 0.f && g.p.temperature <= FLT_MAX) || !(g.p.top_p > 0.f && g.p.top_p <= 1.f) ||
      !(g.p.min_p >= 0.f && g.p.min_p <= 1.f))
    q.fail("temperature must be >= 0 and finite, top_p in (0, 1], min_p in [0, 1]");
  return g;
}

std::string info_json(const ServeInfo& i) {
  auto n = [](auto x) { return std::to_string(x); };
  std::string sn = "[";
  for (size_t k = 0; k < i.snaps.size(); ++k) sn += (k ? "," : "") + jstr(i.snaps[k]);
  return "{\"ok\": true, \"model\": " + jstr(i.model) + ", \"bits\": " + n(i.bits) + ", \"vocab\": " + n(i.vocab) +
         ", \"ctx\": " + n(i.ctx) + ", \"n_tokens\": " + n(i.n_tokens) + ", \"kv_bits\": " + n(i.kv_bits) +
         ", \"bk_bits\": " + n(i.bk_bits) + ", \"kv_bytes_per_token\": " + n(i.kv_bytes_per_token) +
         ", \"nax\": " + (i.nax ? "true" : "false") + ", \"mtp\": " + (i.mtp ? "true" : "false") +
         ", \"mtp_default\": " + n(i.mtp_default) + ", \"protocol\": 1, \"stream\": true, \"gpu_alloc_bytes\": " +
         n(i.gpu_alloc) + ", \"snapshot_budget_bytes\": " + n(i.snap_budget) + ", \"snapshots\": " + sn + "]" +
         ", \"dflash\": " + (i.dflash ? "true" : "false") + ", \"dflash_default\": " + n(i.dflash_default) +
         ", \"mtp_default_sampled\": " + n(i.mtp_default_sampled) + ", \"preset\": " + jstr(i.preset) +
         ", \"settings\": " + i.settings + ", \"vision\": " + (i.vision ? "true" : "false") + ", \"rewind\": " + n(i.rewind) + (i.purge ? ", \"purge\": true}" : "}");
}

void serve_private(int dump_dir) {
  const std::string why = dump_dir >= 0 ? "--private: --dump-dir writes what the engine computes" : private_refused();
  if (!why.empty()) die("%s", why.c_str());
  make_private();
}

int serve_main(int argc, char** argv) {
  std::string model, tune;
  PresetReq rq;  // --preset and the flags that override it (presets.h)
  rq.serve = true;
  int dump_dir = -1;
  int nsg = 0, logreq = -1;
  bool nonax = false, plain = false, quiet = false, priv = false;
  const double t_load = now_s();
  for (int i = 2; i < argc; ++i) {
    std::string a = argv[i];
    auto nx = [&]() { if (i + 1 >= argc) die("missing value for %s", a.c_str()); return std::string(argv[++i]); };
    if (a == "--model") model = nx();
    else if (a == "--preset") rq.preset = nx();
    else if (a == "--ctx") { std::string v = nx(); rq.ctx = v == "auto" ? 0 : atoi(v.c_str()); }
    else if (a == "--nsg") nsg = atoi(nx().c_str());
    else if (a == "--kv") rq.kv = atoi(nx().c_str());
    else if (a == "--fast-accept") rq.accept = preset_accept(nx().c_str(), "--fast-accept");
    else if (a == "--mtp") {
      rq.mtp = atoi(nx().c_str());
      if (rq.mtp < 0 || rq.mtp > 3) die("--mtp K: 0 (no drafts) to 3");
    }
    else if (a == "--mtp-weights") rq.mtpw = nx();
    else if (a == "--dflash") rq.dfdir = nx();
    else if (a == "--no-nax") nonax = true;
    else if (a == "--tune") tune = nx();
    else if (a == "--exact-plain" || a == "--no-fast-exact") plain = true;
    else if (a == "--fast-exact") plain = false;
    else if (a == "--quiet") quiet = true;
    else if (a == "--log-requests") logreq = 1;
    else if (a == "--no-log-requests") logreq = 0;
    else if (a == "--dump-dir") dump_dir = open_dump_dir(nx());
    else if (a == "--private") priv = true;
    else die("unknown arg %s", a.c_str());
  }
  if (priv) serve_private(dump_dir);
  if (model.empty()) die("usage: eryth serve --model DIR [--preset fastest|balanced|fast-lossy|max-context|exact|none] [--ctx N|auto] [--nsg N]\n"
                         "  [--kv 8|16] [--fast-accept M] (fast-lossy: relaxed acceptance of greedy drafts, M = 2, LOSSY, at 4 bits with\n"
                         "  the MTP head; elsewhere it is balanced. M above 0 is LOSSY wherever a request drafts)\n"
                           "  [--mtp K] [--mtp-weights FILE|off] [--dflash DIR|off] [--exact-plain] [--quiet] [--log-requests|--no-log-requests]\n"
                           "  [--no-nax] [--tune FILE|off] [--dump-dir DIR | --private]");
  g_status = status_wanted(logreq >= 0 ? logreq : quiet ? 0 : -1, getenv("ERYTH_LOG"), isatty(2));
  rq.nonax = nonax; rq.plain = plain;
  preset_env(rq);
  const Preset ps = preset_for(model, rq);
  char marg[32];  // the margin, finite (preset_accept)
  if (const int n = snprintf(marg, sizeof marg, "%g", ps.accept); n < 0 || n >= (int)sizeof marg) die("margin %g", ps.accept);
  const std::string lossy = ps.lossy ? std::string(", LOSSY: relaxed acceptance ") + marg : "";
  if (ps.on()) status("loading %s (preset %s, ctx %s, kv %d%s)", model.c_str(), ps.name.c_str(), ps.ctx ? std::to_string(ps.ctx).c_str() : "auto", ps.kv, lossy.c_str());
  else status("loading %s (ctx %s, kv %d%s)", model.c_str(), ps.ctx ? std::to_string(ps.ctx).c_str() : "auto", ps.kv, lossy.c_str());
  // without presets (--preset none), fast exact decoding as the engine does it: the MTP head find_drafters
  // (src/drafters.mm) finds, unless given, off or --exact-plain
  std::string mtpw = ps.mtpw;
  if (!ps.on() && mtpw.empty() && !plain && rq.mtpw != "off") mtpw = find_drafters(model).mtp;
  apply_tune(tune, nsg);  // before Engine: its knobs are read from the environment when it is constructed
  Engine e;
  e.kvbits = ps.kv;
  e.mtp_path = mtpw;
  e.df_path = ps.dfdir;
  e.rsplit = ps.rsplit; e.puniq = ps.puniq;
  preset_apply(e, ps);  // greedy requests: the relaxed acceptance margin (per request below) and the DFlash width
  if (nonax) e.nax_req = 0;
  e.init(model, nsg, ps.ctx);
  // the drafts of a generate that names no drafter (no spec > 0, mtp or dflash): the preset's (greedy: its drafter;
  // sampled: MTP unless JSON uses DFlash). Without presets, MTP for both, 2 per pass at 4 bits on M5, else 1.
  int mtp_g = 0, df_g = 0, mtp_s = 0;
  if (ps.on()) { mtp_g = ps.draft == "mtp" ? ps.k : 0; df_g = ps.draft == "dflash" ? ps.k : 0; mtp_s = ps.mtp_sampled; }
  else mtp_g = mtp_s = rq.mtp >= 0 ? rq.mtp : plain ? 0 : e.bits < 8 && e.nax ? 2 : 1;
  if (!e.has_mtp) mtp_g = mtp_s = 0;
  if (!e.has_df) df_g = 0;
  preset_log(ps, e.maxctx);
  if (!quiet && !e.has_mtp && !e.has_df && (ps.on() ? ps.name != "exact" && !ps.found && !plain : !plain)) drafter_hint();
  if (e.has_mtp && !quiet) fprintf(stderr, "[eryth] MTP head %s; default drafts per pass %d (sampled %d)\n", mtpw.empty() ? "in the model" : mtpw.c_str(), mtp_g, mtp_s);
  double tw = now_s();
  page_in(e);
  fprintf(stderr, "[eryth] weights paged in %.2fs; serving (ctx %d)\n", now_s() - tw, e.maxctx);
  {
    // the drafter a greedy generate that names none gets: the preset's, or (--preset none) the MTP default
    char dr[32];
    if (df_g) snprintf(dr, sizeof dr, "dflash%d", df_g);
    else if (mtp_g) snprintf(dr, sizeof dr, "mtp%d", mtp_g);
    else snprintf(dr, sizeof dr, "no drafter");
    status("ready in %.1f s: %s%s%d-bit · ctx %d · kv %d · %s%s", now_s() - t_load, ps.on() ? ps.name.c_str() : "",
           ps.on() ? " · " : "", e.bits, e.maxctx, e.kvbits, dr, ps.lossy ? " · LOSSY" : "");
  }
  std::string mname = model;
  while (!mname.empty() && mname.back() == '/') mname.pop_back();
  {
    // hf snapshot dirs: report the repo name
    size_t p = mname.find("models--");
    if (p != std::string::npos) { mname = mname.substr(p + 8); mname = mname.substr(0, mname.find('/')); }
    else mname = mname.substr(mname.find_last_of('/') + 1);
    for (size_t i = 0; i + 1 < mname.size(); ++i) if (mname[i] == '-' && mname[i + 1] == '-') { mname.replace(i, 2, "/"); }
  }
  // for the status lines: tokens prefilled (and their time) since the live state was last restored, reset or generated
  // from; the rest of a generate's prompt came from the cache
  long pf_n = 0;
  double pf_ms = 0;
  int n_gen = 0;
  bool stopped = false;  // a streaming generate was stopped by a line on stdin (the server's cancel)
  WipedStdio io;
  std::string line;
  while (std::getline(std::cin, line)) {
    if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
    std::string reply, cmd_done;
    double t0 = now_s();
    @autoreleasepool {
      ServeReq q(line);
      e.evicted.clear();
      const std::string cmd = q.str("cmd");
      auto inum = [&](const char* k, long long d, long long lo, long long hi) { return q.inum(k, d, lo, hi); };
      auto ints = [&](const char* k) { return q.ints(k); };
      auto str = [&](const char* k) { return q.str(k); };
      std::string& bad = q.bad;
      const JV& r = q.r;
      char buf[512];
      if (!bad.empty()) {
        reply = "{\"ok\": false, \"error\": " + jstr(bad) + "}";
      } else if (cmd == "info") {
        ServeInfo in;
        in.model = mname; in.bits = e.bits; in.vocab = e.S.VOCAB; in.ctx = e.maxctx; in.n_tokens = e.n_tokens; in.kv_bits = e.kvbits;
        in.bk_bits = e.bk8 ? 8 : 16; in.kv_bytes_per_token = e.kv_bytes_per_token(); in.nax = e.nax; in.mtp = e.has_mtp;
        in.mtp_default = mtp_g; in.gpu_alloc = (size_t)e.dev.currentAllocatedSize; in.snap_budget = e.snap_budget();
        for (auto& sn : e.snaps) in.snaps.push_back(sn.name);
        in.dflash = e.has_df; in.dflash_default = df_g; in.mtp_default_sampled = mtp_s;
        in.vision = e.vision_error().empty(); in.purge = is_private();
        in.preset = ps.name; in.settings = preset_json(ps, e.maxctx);
        reply = info_json(in);
#ifndef ERYTH_NO_SERVER
        reply.insert(1, "\"qwen_json\": true, ");
#endif
      } else if (cmd == "reset") {
        e.flush_commit();
        e.reset();
        pf_n = 0, pf_ms = 0;
        reply = "{\"ok\": true, \"n_tokens\": 0}";
      } else if (cmd == "purge") {
        if (!is_private()) reply = "{\"ok\": false, \"error\": \"purge needs eryth serve --private\"}";
        else {
          e.purge();
          std::string().swap(line);  // it has held longer lines
          io.wipe();
          pf_n = 0, pf_ms = 0;
          reply = "{\"ok\": true, \"n_tokens\": 0}";
        }
      } else if (cmd == "prefill") {
        std::vector<int> ids = ints("ids");
        std::vector<ImageIn> imgs;
        if (bad.empty()) bad = parse_images(q.field("images"), imgs);
        double img_ms = 0;
        bool oor = false;
        for (int x : ids) if (x < 0 || x >= e.S.VOCAB) oor = true;
        if (!bad.empty()) reply = "{\"ok\": false, \"error\": " + jstr(bad) + "}";
        else if (oor) reply = "{\"ok\": false, \"error\": \"token id out of range\"}";
        else if (e.n_tokens + (int)ids.size() > e.maxctx)
          reply = "{\"ok\": false, \"error\": \"context full: n_tokens + ids > ctx\"}";
        else if (const std::string ie = e.add_images(ids, imgs, &img_ms); !ie.empty())
          reply = "{\"ok\": false, \"error\": " + jstr(ie) + "}";
        else {
          // optional "path": "chunk8" (8-token passes, bit-identical to decode) or "batched"; default: by length
          std::string path = str("path");
          int saved = e.prefill_mode;
          if (path == "chunk8") e.prefill_mode = 1; else if (path == "batched") e.prefill_mode = 2;
          if (!imgs.empty()) e.prefill_mode = 2;  // the features are merged in the batched path only
          e.live_prefill(ids);
          e.drop_features();
          e.prefill_mode = saved;
          double ms = (now_s() - t0) * 1e3;
          pf_n += (long)ids.size(), pf_ms += ms;
          snprintf(buf, sizeof(buf), "{\"ok\": true, \"n_tokens\": %d, \"prompt_n\": %zu, \"prompt_ms\": %.3f, \"prompt_tps\": %.2f}",
                   e.n_tokens, ids.size(), ms, ms > 0 ? ids.size() / (ms / 1e3) : 0.0);
          reply = buf;
          if (!imgs.empty()) {
            snprintf(buf, sizeof(buf), ", \"image_n\": %zu, \"image_ms\": %.3f}", imgs.size(), img_ms);
            reply.replace(reply.size() - 1, 1, buf);
          }
        }
      } else if (cmd == "generate") {
        if (e.n_tokens == 0) reply = "{\"ok\": false, \"error\": \"empty state: prefill first\"}";
        else {
          GenReq gr = gen_req(q, NTMAX - 1);
          JsonConstraint grammar;
          const bool constrained = q.field("response_format") != nullptr;
          if (bad.empty() && constrained && !grammar.init(model, e.S.VOCAB, line, e.live_toks.back()))
            q.fail("Qwen JSON requires response_format support, valid format, tokenizer, stop_ids and a prompt ending in <think> or </think>");
          Engine::SampleP p = gr.p;
          // "stream": true -> one {"event": "token", "ids": [...]} line per batch of decoded tokens (docs/protocol.md). A line
          // arriving on stdin meanwhile (the server's cancel) stops generation at the next token; it is then read and
          // answered as a command of its own.
          e.streamed = 0;
          e.on_tokens = nullptr;
          stopped = false;
          if (gr.stream)
            e.on_tokens = [&stopped](const int* ids, int n) {
              std::string ev = "{\"event\": \"token\", \"ids\": " + jints(std::vector<int>(ids, ids + n)) + "}\n";
              fputs(ev.c_str(), stdout);
              fflush(stdout);
              struct pollfd pfd = {0, POLLIN, 0};
              return stopped = poll(&pfd, 1, 0) > 0;
            };
          p.seed = gr.seed >= 0 ? (uint64_t)gr.seed : (uint64_t)std::random_device{}();  // absent or null: random
          const int maxn = gr.maxn, spec = gr.spec;
          int mtp = gr.mtp;
          const std::vector<int>& stop_ids = gr.stop_ids;
          bool hit = false;
          int df = gr.df;
          // a request that names no drafter (spec > 0, mtp or dflash) gets the default drafts above; "draft": "none"
          // decodes plainly, "draft": "preset" is the default
          if (!(spec > 0 || mtp >= 0 || df >= 0) && gr.draft != "none") {
            if (p.temperature > 0.f && !(constrained && df_g)) mtp = mtp_s;
            else { mtp = mtp_g; df = df_g; }
          }
          mtp = std::max(mtp, 0); df = std::max(df, 0);
          e.df_k = e.has_df ? std::min(df, e.df_B - 1) : 0;
          e.fast_margin = ps.margin(mtp);
          if (!bad.empty()) {
            e.on_tokens = nullptr;
            reply = "{\"ok\": false, \"error\": " + jstr(bad) + "}";
          } else if (mtp > 0 && !e.has_mtp) {
            reply = "{\"ok\": false, \"error\": \"mtp needs an MTP head: start the engine with --mtp-weights FILE\"}";
          } else if (df > 0 && !e.has_df) {
            reply = "{\"ok\": false, \"error\": \"dflash needs the DFlash drafter: start the engine with --dflash DIR\"}";
          } else {
            const int n0 = e.n_tokens;
            std::vector<int> out = e.live_generate(maxn, p, stop_ids, hit, spec, mtp, true, constrained ? &grammar : nullptr);
            double ms = (now_s() - t0) * 1e3;
            const Engine::GenStats& g = e.gs;
            if (g_status) {
              char pf[64] = "", dr[64] = "";
              if (pf_n > 0) snprintf(pf, sizeof(pf), " prefill %.0f t/s", pf_ms > 0 ? pf_n / (pf_ms / 1e3) : 0.0);
              if (g.drafted > 0)
                snprintf(dr, sizeof(dr), " · %s%d acc %.2f", mtp > 0 ? "mtp" : "spec", mtp > 0 ? mtp : spec, (double)g.accepted / g.drafted);
              status("#%d prompt %d (cache %ld)%s · decode %zu @ %.1f t/s%s · %s", ++n_gen, n0, std::max(0L, n0 - pf_n), pf,
                     out.size(), ms > 0 ? out.size() / (ms / 1e3) : 0.0, dr, hit ? "stop" : stopped ? "cancelled" : "length");
            }
            pf_n = 0, pf_ms = 0;
            snprintf(buf, sizeof(buf), ", \"finish\": \"%s\", \"predicted_n\": %zu, \"predicted_ms\": %.3f, \"predicted_tps\": %.2f, "
                     "\"n_tokens\": %d, \"spec_drafted\": %d, \"spec_accepted\": %d, \"passes\": %d, \"gpu_draft_ms\": %.3f, "
                     "\"gpu_verify_ms\": %.3f", hit ? "stop" : "length", out.size(), ms, ms > 0 ? out.size() / (ms / 1e3) : 0.0,
                     e.n_tokens, g.drafted, g.accepted, g.passes, g.gpu_draft_s * 1e3, g.gpu_verify_s * 1e3);
            std::vector<int> dat(g.drafted_at, g.drafted_at + 3), aat(g.accepted_at, g.accepted_at + 3);
            reply = "{\"ok\": true, \"ids\": " + jints(out) + buf + ", \"drafted_at\": " + jints(dat) +
                    ", \"accepted_at\": " + jints(aat) +
                    ", \"draft\": \"" + (mtp > 0 ? "mtp" : df > 0 && (constrained || p.temperature <= 0.f) ? "dflash" : spec > 0 ? "lookup" : "none") + "\"}";
          }
        }
      } else if (cmd == "snapshot") {
        std::string name = str("name");
        if (name.empty()) reply = "{\"ok\": false, \"error\": \"name required\"}";
        else {
          size_t b = e.take_snapshot(name);
          snprintf(buf, sizeof(buf), "{\"ok\": true, \"n_tokens\": %d, \"bytes\": %zu, \"ms\": %.3f}", e.n_tokens, b, (now_s() - t0) * 1e3);
          reply = b ? std::string(buf) : "{\"ok\": false, \"error\": \"snapshot does not fit in the GPU memory budget\"}";
        }
      } else if (cmd == "restore") {
        Engine::Snap* s = e.find_snap(str("name"));
        if (!s) reply = "{\"ok\": false, \"error\": \"no such snapshot\"}";
        else {
          e.restore_snapshot(*s);
          pf_n = 0, pf_ms = 0;
          snprintf(buf, sizeof(buf), "{\"ok\": true, \"n_tokens\": %d, \"ms\": %.3f}", e.n_tokens, (now_s() - t0) * 1e3);
          reply = buf;
        }
      } else if (cmd == "truncate") {
        int n = (int)inum("n", -1, 0, INT32_MAX);
        Engine::Snap* hitp = nullptr;
        if (n != e.n_tokens)
          for (auto& s : e.snaps)
            if (s.n == n && n <= e.n_tokens && std::equal(s.toks.begin(), s.toks.end(), e.live_toks.begin()) &&
                s.imgs.size() <= e.live_imgs.size() && std::equal(s.imgs.begin(), s.imgs.end(), e.live_imgs.begin()) &&
                (s.imgs.size() == e.live_imgs.size() || e.live_imgs[s.imgs.size()].pos >= n)) hitp = &s;
        if (n == e.n_tokens) {
          snprintf(buf, sizeof(buf), "{\"ok\": true, \"n_tokens\": %d}", e.n_tokens);
          reply = buf;
        } else if (!hitp) {
          reply = "{\"ok\": false, \"error\": \"truncate needs n == n_tokens or the position of a snapshot of this prefix\"}";
        } else {
          e.restore_snapshot(*hitp);
          pf_n = 0, pf_ms = 0;
          snprintf(buf, sizeof(buf), "{\"ok\": true, \"n_tokens\": %d, \"ms\": %.3f}", e.n_tokens, (now_s() - t0) * 1e3);
          reply = buf;
        }
      } else if (cmd == "cancel") {
        reply = "{\"ok\": true}";  // stops a streaming generate (see above); on its own a no-op
      } else if (cmd == "drop") {
        std::string name = str("name");
        bool had = e.find_snap(name) != nullptr;
        e.drop_snap(name);
        reply = had ? "{\"ok\": true}" : "{\"ok\": false, \"error\": \"no such snapshot\"}";
      } else if (cmd == "logits") {
        // debugging/testing: top-k of the next-token logits, plus the full row's log-softmax normaliser
        int k = (int)inum("k", 5, 0, INT32_MAX);
        if (!bad.empty()) reply = "{\"ok\": false, \"error\": " + jstr(bad) + "}";
        else if (e.nextlog.empty()) reply = "{\"ok\": false, \"error\": \"empty state\"}";
        else {
          const float* lg = e.nextlog.data();
          std::vector<int> idx(e.S.VOCAB);
          for (int i = 0; i < e.S.VOCAB; ++i) idx[i] = i;
          k = std::max(1, std::min(k, e.S.VOCAB));
          std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) {
            const float x = Engine::lkey(lg[a]), y = Engine::lkey(lg[b]);
            return x > y || (x == y && a < b);
          });
          double m = lg[idx[0]], s = 0;
          for (int i = 0; i < e.S.VOCAB; ++i) s += exp(lg[i] - m);
          double lse = m + log(s);
          std::string ids = "[", vals = "[";
          for (int i = 0; i < k; ++i) {
            if (i) { ids += ","; vals += ","; }
            ids += std::to_string(idx[i]);
            snprintf(buf, sizeof(buf), "%.6f", lg[idx[i]] - lse); vals += buf;
          }
          const JV* dv = r.get("dump");
          std::string derr;
          if (!std::isfinite(lse)) derr = "the logits are not finite";  // and "nan" is not JSON
          else if (dv && dv->t != JV::NUL) derr = write_dump(dump_dir, str("dump"), lg, (size_t)e.S.VOCAB * 4);
          if (!derr.empty()) reply = "{\"ok\": false, \"error\": " + jstr(derr) + "}";
          else reply = "{\"ok\": true, \"ids\": " + ids + "], \"logprobs\": " + vals + "]}";
        }
      } else {
        reply = "{\"ok\": false, \"error\": " + jstr("unknown cmd '" + cmd + "'") + "}";
      }
      cmd_done = cmd;
    }
    if (g_status && reply.compare(0, 13, "{\"ok\": false") == 0) {
      size_t at = reply.find("\"error\": ");
      std::string why = at == std::string::npos ? reply : reply.substr(at + 9, reply.size() - at - 10);
      status("error %s: %s", cmd_done.empty() ? "(no cmd)" : cmd_done.c_str(), why.c_str());
    }
    // every command that can create, grow or evict snapshots reports their current sizes (a name missing here was
    // evicted to stay inside the GPU memory budget)
    static const char* SNAPCMDS[] = {"info", "reset", "prefill", "generate", "snapshot", "restore", "truncate", "drop", "purge"};
    bool snapcmd = false;
    for (const char* c : SNAPCMDS) if (cmd_done == c) snapcmd = true;
    if (snapcmd && !reply.empty() && reply.back() == '}') {
      std::string sb = "{";
      for (size_t i = 0; i < e.snaps.size(); ++i) {
        if (i) sb += ", ";
        sb += jstr(e.snaps[i].name) + ": " + std::to_string(e.snap_bytes(e.snaps[i]));
      }
      sb += "}";
      std::string ev;
      for (size_t i = 0; i < e.evicted.size(); ++i) ev += (i ? ", " : "") + jstr(e.evicted[i]);
      reply.insert(reply.size() - 1, ", \"snapshot_bytes\": " + sb + (ev.empty() ? "" : ", \"evicted\": [" + ev + "]"));
    }
    fprintf(stdout, "%s\n", reply.c_str());
    fflush(stdout);
  }
  if (is_private()) {  // the server is gone
    while (!e.snaps.empty()) e.erase_snap(0);
    e.purge();
  }
  return 0;
}
