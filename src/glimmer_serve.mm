// `eryth serve` for a Muse Glimmer model: the engine protocol (docs/protocol.md) over the Glimmer engine's live state
// (glimmer_state.mm). Greedy and sampled generates draft with the DFlash 2 drafter and prompt lookup when a drafter is
// found or given (docs/muse-glimmer-dflash.md says what each verify mode guarantees). No presets yet (info says so).
#include "cli.h"
#include "glimmer.h"
#include "json_constraint.h"
#include <poll.h>
#include <sys/stat.h>

// A DFlash 2 drafter for this target: config.json naming DFlash2DraftModel with the target's hidden size and vocab.
static bool glimmer_drafter_ok(const std::string& d, const GShape& S) {
  JV c;
  if (!json_obj(read_file(d + "/config.json"), c)) return false;
  const JV* a = c.get("architectures");
  const JV* h = c.get("hidden_size");
  const JV* v = c.get("vocab_size");
  long long hv = 0, vv = 0;
  struct stat sb;
  return a && a->t == JV::ARR && !a->a.empty() && a->a[0].t == JV::STR && a->a[0].s == "DFlash2DraftModel" && h &&
         h->is_int(1, 1 << 20, &hv) && hv == S.HID && v && v->is_int(1, 1 << 24, &vv) && vv == S.VOCAB &&
         stat((d + "/model.safetensors").c_str(), &sb) == 0;
}

// Where the drafter usually is: beside the model as <model>-assistant (the published name), the same repo in the
// Hugging Face cache (models--<org>--<name>-assistant/snapshots/*), where `eryth drafters` puts it
// (glimmer_drafter_cache), or a drafter dir the Qwen4 lookup finds (find_drafters).
static std::string glimmer_find_drafter(std::string model, const GShape& S) {
  while (!model.empty() && model.back() == '/') model.pop_back();
  std::vector<std::string> cand = {model + "-assistant"};
  const size_t p = model.find("/snapshots/");
  if (p != std::string::npos) {
    const std::string repo = model.substr(0, p) + "-assistant/snapshots";
    if (NSArray* a = [[NSFileManager defaultManager] contentsOfDirectoryAtPath:@(repo.c_str()) error:nil])
      for (NSString* f in a) cand.push_back(repo + "/" + f.UTF8String);
  }
  cand.push_back(glimmer_drafter_cache());
  const std::string fd = find_drafters(model).dflash;
  if (!fd.empty()) cand.push_back(fd);
  for (auto& c : cand) if (glimmer_drafter_ok(c, S)) return c;
  return "";
}

std::string glimmer_drafter_for(const std::string& model) {
  GShape S;
  const std::string err = glimmer_shape(model, S);
  if (!err.empty()) die("%s", err.c_str());
  return glimmer_find_drafter(model, S);
}

int glimmer_serve_main(int argc, char** argv) {
  std::string model;
  int ctx = 0, dump_dir = -1, logreq = -1;
  bool quiet = false, plain = false, fastv = true, priv = false;
  int pld = -1;
  std::string dfdir;  // --dflash DIR, or "off"; empty: look for it (glimmer_find_drafter)
  const double t_load = now_s();
  for (int i = 2; i < argc; ++i) {
    std::string a = argv[i];
    auto nx = [&]() { if (i + 1 >= argc) die("missing value for %s", a.c_str()); return std::string(argv[++i]); };
    if (a == "--model") model = nx();
    else if (a == "--ctx") { std::string v = nx(); ctx = v == "auto" ? 0 : atoi(v.c_str()); if (v != "auto" && ctx <= 0) die("--ctx: N > 0 or auto"); }
    else if (a == "--preset") { std::string v = nx(); if (v != "none") die("Muse Glimmer has no presets yet: --preset none"); }
    else if (a == "--kv") { if (nx() != "16") die("Muse Glimmer keeps its KV in bf16: --kv 16"); }
    else if (a == "--exact-plain" || a == "--no-fast-exact") plain = true;  // no drafter
    else if (a == "--dflash") dfdir = nx();
    else if (a == "--mtp") die("Muse Glimmer has no MTP head: drop --mtp");
    else if (a == "--fast-verify") fastv = atoi(nx().c_str()) > 0;  // 0: verify bit-identical to plain decode (M5)
    else if (a == "--pld") pld = atoi(nx().c_str());                  // prompt lookup N-gram length in DFlash rounds (default 3; 0: off)
    else if (a == "--quiet") quiet = true;
    else if (a == "--log-requests") logreq = 1;
    else if (a == "--no-log-requests") logreq = 0;
    else if (a == "--dump-dir") dump_dir = open_dump_dir(nx());
    else if (a == "--private") priv = true;
    else die("unknown arg %s (Muse Glimmer serve: --model DIR [--ctx N|auto] [--quiet] [--log-requests|--no-log-requests] "
             "[--dump-dir DIR | --private] [--dflash DIR|off] [--exact-plain] [--fast-verify 0|1] [--pld N])", a.c_str());
  }
  if (priv) serve_private(dump_dir);
  if (model.empty()) die("usage: eryth serve --model DIR [--ctx N|auto] ...");
  if (getenv("GL_SKIP")) die("GL_SKIP is for timing (eryth --decode-at), not for serving");
  g_status = status_wanted(logreq >= 0 ? logreq : quiet ? 0 : -1, getenv("ERYTH_LOG"), isatty(2));
  Glimmer e;
  {
    std::string err = glimmer_shape(model, e.S);
    if (!err.empty()) die("%s", err.c_str());
  }
  int nglob = 0;
  for (bool g : e.S.global) nglob += g;
  const size_t kv_tok = (size_t)nglob * 2 * e.S.NKV * e.S.HD * 2;  // the global layers' K and V, bf16
  const bool ctx_auto = ctx <= 0;
  if (ctx <= 0) {
    // auto: 128K positions, or fewer if their KV would not leave 8 GB of the GPU working set beside the weights
    id<MTLDevice> d = MTLCreateSystemDefaultDevice();
    double wbytes = 0;  // the weight files' sizes, through symlinks (a Hugging Face cache snapshot links to its blobs)
    for (NSString* f in [[NSFileManager defaultManager] contentsOfDirectoryAtPath:@(model.c_str()) error:nil]) {
      struct stat sb;
      if ([f hasSuffix:@".safetensors"] && stat((model + "/" + f.UTF8String).c_str(), &sb) == 0) wbytes += (double)sb.st_size;
    }
    const double free_b = (double)d.recommendedMaxWorkingSetSize - wbytes - 8.0e9;
    ctx = (int)std::min(131072.0, std::max(4096.0, free_b / kv_tok)) / 1024 * 1024;
  }
  if (!plain && dfdir != "off") {
    if (dfdir.empty()) dfdir = glimmer_find_drafter(model, e.S);
    else if (!glimmer_drafter_ok(dfdir, e.S)) die("--dflash %s: not a DFlash 2 drafter for this model", dfdir.c_str());
    e.df_dir = dfdir;  // init loads it
  }
  status("loading %s (ctx %d)", model.c_str(), ctx);
  e.fast_verify = fastv;
  if (pld >= 0) e.pld = pld;
  e.init(model, ctx);
  page_in(e.st);
  if (e.has_df) page_in(e.dst);
  fprintf(stderr, "[eryth] serving (ctx %d)%s%s\n", e.maxctx, e.has_df ? ", DFlash drafter " : "",
          e.has_df ? e.df_dir.c_str() : "");
  status("ready in %.1f s: 4-bit · ctx %d · kv 16 · %s", now_s() - t_load, e.maxctx,
         e.has_df ? "DFlash drafter (greedy and sampled)" : "no drafter");
  std::string mname = model;
  while (!mname.empty() && mname.back() == '/') mname.pop_back();
  {
    size_t p = mname.find("models--");
    if (p != std::string::npos) { mname = mname.substr(p + 8); mname = mname.substr(0, mname.find('/')); }
    else mname = mname.substr(mname.find_last_of('/') + 1);
    for (size_t i = 0; i + 1 < mname.size(); ++i) if (mname[i] == '-' && mname[i + 1] == '-') mname.replace(i, 2, "/");
  }
  long pf_n = 0;
  double pf_ms = 0;
  int n_gen = 0;
  bool stopped = false;
  WipedStdio io;
  std::string line;
  while (std::getline(std::cin, line)) {
    if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
    std::string reply, cmd_done;
    const double t0 = now_s();
    @autoreleasepool {
      ServeReq q(line);
      e.evicted.clear();
      const std::string cmd = q.str("cmd");
      std::string& bad = q.bad;
      std::string buf;  // a reply's formatted part
      auto fail = [](const std::string& m) { return "{\"ok\": false, \"error\": " + jstr(m) + "}"; };
      if (!bad.empty()) {
        reply = fail(bad);
      } else if (cmd == "info") {
        ServeInfo in;
        in.model = mname; in.bits = 4; in.vocab = e.S.VOCAB; in.ctx = e.maxctx; in.n_tokens = e.n_tokens; in.kv_bits = 16;
        in.bk_bits = 16; in.kv_bytes_per_token = kv_tok; in.nax = e.nax; in.gpu_alloc = (size_t)e.dev.currentAllocatedSize;
        in.snap_budget = e.snap_budget(); in.preset = "none"; in.rewind = e.rewind_max();
        in.dflash = e.has_df; in.dflash_default = e.has_df ? 15 : 0; in.vision = e.vision_error().empty(); in.purge = is_private();
        const bool fv = e.has_df && e.nax && e.fast_verify;
        const std::string src = e.pld >= 2 ? "DFlash 2 and prompt lookup" : "DFlash 2";
        std::string ovr = "[";  // options that turn off a default speedup
        if (e.has_df && e.nax && !e.fast_verify) ovr += "\"--fast-verify 0\"";
        if (e.has_df && e.pld < 2) ovr += std::string(ovr.size() > 1 ? ", " : "") + "\"--pld 0\"";
        ovr += "]";
        // the settings the Qwen4 engine reports for --preset none (presets.mm preset_json), as they are here
        in.settings = "{\"kv_bits\": 16, \"ctx\": " + std::to_string(e.maxctx) + ", \"ctx_auto\": " + (ctx_auto ? "true" : "false") +
                      ", \"draft\": " + jstr(e.has_df ? "dflash" : "none") + ", \"draft_max\": " + std::to_string(e.has_df ? 15 : 0) +
                      ", \"draft_sampled_mtp\": 0, \"mtp_weights\": null, \"dflash\": " +
                      (e.has_df ? jstr(e.df_dir) : std::string("null")) +
                      ", \"rsplit\": 0, \"puniq\": 0, \"fast_exact\": false, \"exact\": " + (fv ? "false" : "true") +
                      ", \"fits\": true, \"overrides\": " + ovr + ", "
                      "\"why\": {\"draft\": " +
                      jstr(fv ? src + " draft for greedy and sampled requests, verified as tensor-op tiles: greedy tokens match the reference "
                                "(128 of 128 at 2K-32K tokens of context), not bit-identical to plain greedy by construction "
                                "(--fast-verify 0: identical)"
                           : e.has_df ? src + " draft for greedy and sampled requests (adaptive width), greedy output identical to plain greedy"
                                    : plain || dfdir == "off" ? "drafting off (--exact-plain or --dflash off)"
                                                              : "no DFlash 2 drafter found beside the model (<model>-assistant)") +
                      ", \"kv\": \"bf16 KV\", \"ctx\": " +
                      jstr(ctx_auto ? "auto: 128K, or what fits 8 GB below the GPU working set" : "--ctx") +
                      ", \"kernels\": " + jstr(e.nax ? "prefill matmuls as tensor ops" : "simdgroup matrix prefill") + "}}";
        for (auto& sn : e.snaps) in.snaps.push_back(sn.name);
        reply = info_json(in);
#ifndef ERYTH_NO_SERVER
        reply.insert(1, "\"glimmer_json\": true, ");
#endif
      } else if (cmd == "reset") {
        e.reset();
        pf_n = 0, pf_ms = 0;
        reply = "{\"ok\": true, \"n_tokens\": 0}";
      } else if (cmd == "purge") {
        if (!is_private()) reply = fail("purge needs eryth serve --private");
        else {
          e.purge();
          std::string().swap(line);  // it has held longer lines
          io.wipe();
          pf_n = 0, pf_ms = 0;
          reply = "{\"ok\": true, \"n_tokens\": 0}";
        }
      } else if (cmd == "prefill") {
        std::vector<int> ids = q.ints("ids");
        const std::string path = q.str("path");
        std::vector<ImageIn> imgs;
        if (bad.empty()) bad = parse_images(q.field("images"), imgs);
        double img_ms = 0;
        bool oor = false;
        for (int x : ids) if (x < 0 || x >= e.S.VOCAB) oor = true;
        if (!bad.empty()) reply = fail(bad);
        else if (!path.empty() && path != "batched" && path != "chunk8") reply = fail("path must be \"batched\" or \"chunk8\"");
        else if (oor) reply = fail("token id out of range");
        else if (e.n_tokens + (int)ids.size() > e.maxctx) reply = fail("context full: n_tokens + ids > ctx");
        else if (const std::string ie = e.add_images(ids, imgs, &img_ms); !ie.empty()) reply = fail(ie);
        else {
          e.live_prefill(ids);  // one path: the batched prefill at any length (chunk8 is accepted and means the same)
          e.drop_features();
          const double ms = (now_s() - t0) * 1e3;
          pf_n += (long)ids.size(), pf_ms += ms;
          buf = strf("{\"ok\": true, \"n_tokens\": %d, \"prompt_n\": %zu, \"prompt_ms\": %.3f, \"prompt_tps\": %.2f}",
                   e.n_tokens, ids.size(), ms, ms > 0 ? ids.size() / (ms / 1e3) : 0.0);
          if (!imgs.empty()) buf.replace(buf.size() - 1, 1, strf(", \"image_n\": %zu, \"image_ms\": %.3f}", imgs.size(), img_ms));
          reply = buf;
        }
      } else if (cmd == "generate") {
        GenReq gr = gen_req(q, Glimmer::NTMAX - 1);
        JsonConstraint grammar;
        const bool constrained = q.field("response_format") != nullptr;
        if (bad.empty() && constrained && !grammar.init(model, e.S.VOCAB, line))
          q.fail("invalid response_format, stop_ids or tokenizer for Glimmer JSON decoding");
        if (e.n_tokens == 0) reply = fail("empty state: prefill first");
        else if (!bad.empty()) reply = fail(bad);
        else if (gr.spec > 0 || gr.mtp > 0) reply = fail("Muse Glimmer drafts with DFlash only: spec and mtp must be 0");
        else if (gr.df > 0 && !e.has_df) reply = fail("dflash > 0 needs the drafter (eryth serve --dflash DIR)");
        else {
          Glimmer::SampleP p;
          p.temperature = gr.p.temperature; p.top_p = gr.p.top_p; p.min_p = gr.p.min_p; p.top_k = gr.p.top_k;
          p.seed = gr.seed >= 0 ? (uint64_t)gr.seed : (uint64_t)std::random_device{}();
          stopped = false;
          e.on_tokens = nullptr;
          if (gr.stream)
            e.on_tokens = [&stopped](const int* ids, int n) {
              std::string ev = "{\"event\": \"token\", \"ids\": " + jints(std::vector<int>(ids, ids + n)) + "}\n";
              fputs(ev.c_str(), stdout);
              fflush(stdout);
              struct pollfd pfd = {0, POLLIN, 0};
              return stopped = poll(&pfd, 1, 0) > 0;  // a line on stdin (the server's cancel) stops at the next token
            };
          bool hit = false;
          const int n0 = e.n_tokens;
          // as the Qwen4 engine: a request that names no drafter (spec > 0, mtp or dflash) gets the default (DFlash, up
          // to 15 drafts a round, adaptive width, greedy and sampled); "draft": "none" decodes plainly
          const bool named = gr.spec > 0 || gr.mtp >= 0 || gr.df >= 0;
          e.df_max = named ? std::max(gr.df, 0) : gr.draft == "none" ? 0 : 15;
          std::vector<int> out = e.live_generate(gr.maxn, p, gr.stop_ids, hit, constrained ? &grammar : nullptr);
          const bool drafted = e.spec_rounds > 0;
          const long dn = e.spec_dn, an = e.spec_an;
          e.on_tokens = nullptr;
          const double ms = (now_s() - t0) * 1e3;
          if (g_status) {
            const std::string pf = pf_n > 0 ? strf(" prefill %.0f t/s", pf_ms > 0 ? pf_n / (pf_ms / 1e3) : 0.0) : "";
            status("#%d prompt %d (cache %ld)%s · decode %zu @ %.1f t/s · %s", ++n_gen, n0, std::max(0L, n0 - pf_n), pf.c_str(),
                   out.size(), ms > 0 ? out.size() / (ms / 1e3) : 0.0, hit ? "stop" : stopped ? "cancelled" : "length");
          }
          pf_n = 0, pf_ms = 0;
          buf = strf(", \"finish\": \"%s\", \"predicted_n\": %zu, \"predicted_ms\": %.3f, \"predicted_tps\": %.2f, "
                   "\"n_tokens\": %d, \"spec_drafted\": %ld, \"spec_accepted\": %ld, \"passes\": %d, \"gpu_draft_ms\": %.3f, "
                   "\"gpu_verify_ms\": %.3f", hit ? "stop" : "length", out.size(), ms, ms > 0 ? out.size() / (ms / 1e3) : 0.0,
                   e.n_tokens, dn, an, e.passes, e.spec_draft_ms, e.spec_verify_ms);
          reply = "{\"ok\": true, \"ids\": " + jints(out) + buf + ", \"drafted_at\": " +
                  jints({(int)e.spec_drafted[0], (int)e.spec_drafted[1], (int)e.spec_drafted[2]}) + ", \"accepted_at\": " +
                  jints({(int)e.spec_accepted[0], (int)e.spec_accepted[1], (int)e.spec_accepted[2]}) + ", \"draft\": " +
                  jstr(drafted ? "dflash" : "none") + "}";
        }
      } else if (cmd == "snapshot") {
        const std::string name = q.str("name");
        if (name.empty()) reply = fail("name required");
        else {
          const size_t b = e.take_snapshot(name);
          buf = strf("{\"ok\": true, \"n_tokens\": %d, \"bytes\": %zu, \"ms\": %.3f}", e.n_tokens, b, (now_s() - t0) * 1e3);
          reply = b ? buf : e.n_tokens ? fail("snapshot does not fit in the GPU memory budget") : fail("empty state");
        }
      } else if (cmd == "restore") {
        Glimmer::Snap* s = e.find_snap(q.str("name"));
        if (!s) reply = fail("no such snapshot");
        else {
          e.restore_snapshot(*s);
          pf_n = 0, pf_ms = 0;
          buf = strf("{\"ok\": true, \"n_tokens\": %d, \"ms\": %.3f}", e.n_tokens, (now_s() - t0) * 1e3);
          reply = buf;
        }
      } else if (cmd == "truncate") {
        const int n = (int)q.inum("n", -1, 0, INT32_MAX);
        Glimmer::Snap* hitp = nullptr;
        if (n != e.n_tokens)
          for (auto& s : e.snaps)
            if (s.n == n && e.snap_is_prefix(s)) hitp = &s;
        if (!bad.empty()) reply = fail(bad);
        else if (n == e.n_tokens) { buf = strf("{\"ok\": true, \"n_tokens\": %d}", e.n_tokens); reply = buf; }
        else if (!hitp) {  // back to any position the local layers' ring still covers (info "rewind")
          const std::string why = e.rewind(n);
          if (!why.empty()) reply = fail("truncate: " + why);
          else {
            pf_n = 0, pf_ms = 0;
            buf = strf("{\"ok\": true, \"n_tokens\": %d, \"rewound\": true, \"ms\": %.3f}", e.n_tokens, (now_s() - t0) * 1e3);
            reply = buf;
          }
        } else {
          e.restore_snapshot(*hitp);
          pf_n = 0, pf_ms = 0;
          buf = strf("{\"ok\": true, \"n_tokens\": %d, \"ms\": %.3f}", e.n_tokens, (now_s() - t0) * 1e3);
          reply = buf;
        }
      } else if (cmd == "cancel") {
        reply = "{\"ok\": true}";
      } else if (cmd == "drop") {
        const std::string name = q.str("name");
        const bool had = e.find_snap(name) != nullptr;
        e.drop_snap(name);
        reply = had ? "{\"ok\": true}" : fail("no such snapshot");
      } else if (cmd == "logits") {
        int k = (int)q.inum("k", 5, 0, INT32_MAX);
        if (!bad.empty()) reply = fail(bad);
        else if (e.nextlog.empty()) reply = fail("empty state");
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
          const double lse = m + log(s);
          std::string ids = "[", vals = "[";
          for (int i = 0; i < k; ++i) {
            if (i) { ids += ","; vals += ","; }
            ids += std::to_string(idx[i]);
            buf = strf("%.6f", lg[idx[i]] - lse);
            vals += buf;
          }
          const JV* dv = q.r.get("dump");
          std::string derr;
          if (!std::isfinite(lse)) derr = "the logits are not finite";
          else if (dv && dv->t != JV::NUL) derr = write_dump(dump_dir, q.str("dump"), lg, (size_t)e.S.VOCAB * 4);
          reply = derr.empty() ? "{\"ok\": true, \"ids\": " + ids + "], \"logprobs\": " + vals + "]}" : fail(derr);
        }
      } else {
        reply = fail("unknown cmd '" + cmd + "'");
      }
      cmd_done = cmd;
    }
    if (g_status && reply.compare(0, 13, "{\"ok\": false") == 0) {
      const size_t at = reply.find("\"error\": ");
      const std::string why = at == std::string::npos ? reply : reply.substr(at + 9, reply.size() - at - 10);
      status("error %s: %s", cmd_done.empty() ? "(no cmd)" : cmd_done.c_str(), why.c_str());
    }
    static const char* SNAPCMDS[] = {"info", "reset", "prefill", "generate", "snapshot", "restore", "truncate", "drop", "purge"};
    bool snapcmd = false;
    for (const char* c : SNAPCMDS) if (cmd_done == c) snapcmd = true;
    if (snapcmd && !reply.empty() && reply.back() == '}') {
      std::string sb = "{";
      for (size_t i = 0; i < e.snaps.size(); ++i) sb += (i ? ", " : "") + jstr(e.snaps[i].name) + ": " + std::to_string(e.snap_bytes(e.snaps[i]));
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
