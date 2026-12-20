// Muse Glimmer: the command line (eryth --model DIR --ids FILE ...). Greedy prefill + decode, timing, and the result
// row in the shape of the Qwen4 CLI's (docs/benchmarks.md); --dump-layers and --dump-logits for the exactness checks
// (tools/glimmer_ref.py).
#include "glimmer.h"
#include "cli.h"

namespace {
std::vector<int> read_ids_file(const std::string& p, int vocab) {
  // token ids separated by whitespace or commas; anything else stops with the byte it is at
  std::string s = read_file(p, 64u << 20);
  if (s.empty()) die("--ids %s: missing or empty", p.c_str());
  std::vector<int> v;
  const char* c = s.c_str();
  while (*c) {
    if (isspace((unsigned char)*c) || *c == ',') { ++c; continue; }
    char* end;
    errno = 0;
    const long x = strtol(c, &end, 10);
    if (end == c || errno) die("--ids %s: malformed token ids at byte %ld", p.c_str(), (long)(c - s.c_str()));
    if (x < 0 || x >= vocab) die("--ids %s: token %ld outside the vocabulary", p.c_str(), x);
    v.push_back((int)x);
    c = end;
  }
  return v;
}
}  // namespace

// fault the mapped weight files in, so the first timed pass does not pay page faults
void page_in(Store& st) {
  const double t0 = now_s();
  std::vector<std::thread> th;
  for (size_t f = 0; f < st.maps.size(); ++f) {
    if (st.copied[f]) continue;
    const uint8_t* m = st.maps[f];
    const size_t n = st.sizes[f];
    for (int k = 0; k < 4; ++k)
      th.emplace_back([m, n, k]() {
        volatile uint8_t sink = 0;
        for (size_t o = (size_t)k * 16384; o < n; o += 4 * 16384) sink ^= m[o];
        (void)sink;
      });
  }
  for (auto& t : th) t.join();
  fprintf(stderr, "[eryth] weights paged in in %.2fs\n", now_s() - t0);
}

namespace {
struct Row {  // a JSON object built field by field (no fixed buffers)
  std::string s = "{";
  void raw(const char* k, const std::string& v) { if (s.size() > 1) s += ", "; s += "\""; s += k; s += "\": "; s += v; }
  void str(const char* k, const std::string& v) { raw(k, jstr(v)); }
  void num(const char* k, double v, const char* fmt = "%.4f") {
    char b[64];
    const int n = snprintf(b, sizeof b, fmt, v);
    if (n < 0 || n >= (int)sizeof b) die("number format");
    raw(k, b);
  }
  void i(const char* k, long long v) { raw(k, std::to_string(v)); }
  std::string done() const { return s + "}"; }
};
}  // namespace

// the decode matvec shapes in effect, "which=nsg,r,w;..." (GL_MVS's form)
static std::string mvs_str(const Glimmer& e) {
  std::string o;
  for (auto& [w, v] : e.mvs)
    o += (o.empty() ? "" : ";") + w + "=" + std::to_string(v[0]) + "," + std::to_string(v[1]) + "," + std::to_string(v[2]);
  return o;
}

int glimmer_main(int argc, char** argv) {
  if (argc > 1 && std::string(argv[1]) == "serve") return glimmer_serve_main(argc, argv);
  @autoreleasepool {
    std::string model, ids_path, out_path, results, tag, dump_path, dump_logits;
    std::vector<int> dump_layers;
    std::vector<std::string> image_files;
    std::string dump_vision;
    uint64_t image_max = 0;  // 0: the server's default
    int gen = 128, ctx = 0, warmup = 1024, profile = 0, decode_at = -1, prefill_at = -1, verify_bench = 0, verify_check = 0;
    std::string draft_test, dflash;
    int fastv = 1;  // tensor-op verify passes where the GPU has tensor ops (M5 and later); 0: bit-identical verify
    SpecRun sr;
    bool spec = false;
    bool profile_prefill = false;
    for (int i = 1; i < argc; ++i) {
      std::string a = argv[i];
      auto nx = [&]() { if (i + 1 >= argc) die("missing value for %s", a.c_str()); return std::string(argv[++i]); };
      if (a == "--model") model = nx();
      else if (a == "--ids") ids_path = nx();
      else if (a == "--image") image_files.push_back(nx());  // one per image token in the ids
      else if (a == "--image-max-pixels") {
        long long x; JV v; v.t = JV::NUM; v.s = nx();
        if (!v.is_int(65536, 16777216, &x)) die("--image-max-pixels must be an integer in [65536, 16777216]");
        image_max = (uint64_t)x;
      }
      else if (a == "--dump-vision") dump_vision = nx();  // DIR: each image's features, DIR/NAME.bin, bf16 [tokens, hidden]
      else if (a == "--gen") gen = atoi(nx().c_str());
      else if (a == "--ctx") ctx = atoi(nx().c_str());
      else if (a == "--warmup") warmup = atoi(nx().c_str());
      else if (a == "--out") out_path = nx();
      else if (a == "--results") results = nx();
      else if (a == "--tag") tag = nx();
      else if (a == "--dump-layers") dump_path = nx();
      else if (a == "--dump-logits") dump_logits = nx();
      else if (a == "--dump-at") {
        std::string v = nx();
        for (const char* c = v.c_str(); *c;) {
          char* end; long x = strtol(c, &end, 10);
          if (end == c) die("--dump-at: comma-separated layer indices");
          dump_layers.push_back((int)x);
          c = *end == ',' ? end + 1 : end;
        }
      }
      else if (a == "--profile") profile = atoi(nx().c_str());  // N decode passes, each dispatch timed alone
      else if (a == "--decode-at") decode_at = atoi(nx().c_str());  // timing only: no prefill, decode from position N
      else if (a == "--prefill-at") prefill_at = atoi(nx().c_str());  // timing only: the prompt as a chunk at position N
      else if (a == "--profile-prefill") profile_prefill = true;  // time every prefill dispatch alone (slow)
      else if (a == "--draft-test") { draft_test = nx(); spec = true; }  // FILE[:wrong]: drafts from a token file
      else if (a == "--df") sr.K = atoi(nx().c_str());                    // drafts per round, at most
      else if (a == "--dflash") { dflash = nx(); spec = true; }           // the DFlash 2 drafter's dir
      else if (a == "--df-fixed") sr.adapt = false;                       // K drafts every round (no adaptive width)
      else if (a == "--pld") sr.pld = atoi(nx().c_str());                  // prompt lookup N-gram length (default 3; 0: off)
      else if (a == "--fast-verify") fastv = atoi(nx().c_str());          // 0: verify bit-identical to plain decode
      else if (a == "--df-rows") sr.rows = atoi(nx().c_str());            // drafter block rows (default: drafts + 1)
      else if (a == "--verify-bench") verify_bench = atoi(nx().c_str());  // N: GPU time of verify passes per width
      else if (a == "--verify-check") verify_check = atoi(nx().c_str());  // N: verify rows == decode passes, bit for bit
      else if (a == "--quiet") {}
      else die("unknown arg %s (Muse Glimmer CLI: --model DIR --ids FILE [--gen N] [--ctx N] [--warmup N] [--out FILE] "
               "[--image FILE]... [--image-max-pixels N] [--dump-vision DIR] [--results FILE] [--tag S] [--dump-layers FILE --dump-at L,L,..] [--dump-logits FILE])", a.c_str());
    }
    if (model.empty() || (ids_path.empty() && dump_vision.empty())) die("usage: eryth --model DIR --ids FILE [--gen N] ...");
    if (gen < 1) die("--gen must be >= 1");
    Glimmer e;
    {
      std::string err = glimmer_shape(model, e.S);
      if (!err.empty()) die("%s", err.c_str());
    }
    const std::vector<ImageIn> loaded = load_images(model, image_files, 0, image_max);
    std::vector<ImageIn> imgs = loaded;
    e.model_dir = model;
    if (!imgs.empty() && !e.vision_error().empty()) die("--image: %s", e.vision_error().c_str());
    if (!dump_vision.empty() && imgs.empty()) die("--dump-vision needs --image FILE");
    std::vector<int> prompt = ids_path.empty() ? std::vector<int>{e.S.bos} : read_ids_file(ids_path, e.S.VOCAB);
    if (!imgs.empty() && !ids_path.empty()) {  // each image token of the ids stands for one image: repeat it per feature row
      std::vector<int> x;
      size_t k = 0;
      for (int t : prompt) {
        if (t != e.image_token()) { x.push_back(t); continue; }
        if (k < imgs.size()) { imgs[k].at = (int)x.size(); x.insert(x.end(), e.image_tokens(imgs[k]), t); }
        ++k;
      }
      if (k != imgs.size()) die("--image: %zu images, but the ids hold %zu image tokens (%d)", imgs.size(), k, e.image_token());
      prompt = x;
    }
    if (prompt.empty()) die("--ids: no tokens");
    if (sr.K < 1 || sr.K > Glimmer::NTMAX - 1) die("--df must be in [1, %d]", Glimmer::NTMAX - 1);
    if (!draft_test.empty()) {
      std::string f = draft_test;
      if (f.size() > 6 && f.substr(f.size() - 6) == ":wrong") { sr.wrong = true; f.resize(f.size() - 6); }
      sr.truth = read_ids_file(f, e.S.VOCAB);
    }
    if (spec && (decode_at >= 0 || prefill_at >= 0 || !dump_logits.empty() || profile > 0 || !dump_path.empty()))
      die("drafting refuses --decode-at, --prefill-at, --dump-logits, --dump-layers and --profile");
    // --decode-at N: no prefill; decode reads an all-zero KV cache from position N on. The attention reads the same
    // number of keys as after a real N-token prompt, so the time is that of decoding at depth N; the tokens are not.
    // --prefill-at N: the prompt is prefilled at positions N.. over an all-zero cache (timing of a chunk at depth N)
    if (prefill_at >= 0 && decode_at < 0) decode_at = prefill_at + (int)prompt.size();
    const int base = decode_at >= 0 ? decode_at : (int)prompt.size();
    if (getenv("GL_SKIP") && decode_at < 0) die("GL_SKIP is for timing: only with --decode-at");
    if (decode_at >= 0 && (!dump_path.empty() || !dump_logits.empty() || !out_path.empty() || !results.empty()))
      die("--decode-at is for timing (--profile, stderr): it refuses --out, --results and the dumps");
    if (ctx <= 0) ctx = (std::max(base, (int)prompt.size()) + gen + std::max(profile, 0) + 256 + 1023) / 1024 * 1024;
    if ((int)prompt.size() + gen > ctx) die("--ctx %d is smaller than the prompt plus --gen", ctx);
    const double tl = now_s();
    if (!dflash.empty() && draft_test.empty()) e.df_dir = dflash;
    e.fast_verify = fastv > 0;
    e.init(model, ctx);
    page_in(e.st);
    fprintf(stderr, "[eryth] glimmer loaded in %.2fs: %d layers, %.2f GB on the GPU\n", now_s() - tl, e.S.NLAYER,
            e.dev.currentAllocatedSize / 1e9);
    if (!dump_vision.empty()) {
      if (const std::string err = e.vision_load(); !err.empty()) die("--image: %s", err.c_str());
      for (size_t i = 0; i < imgs.size(); ++i) {
        const int n = e.image_tokens(imgs[i]);
        id<MTLBuffer> b = e.mk((size_t)n * e.S.HID * 2, true);
        const double t = now_s();
        @autoreleasepool { e.vision_run(imgs[i], b, 0); }
        fprintf(stderr, "[eryth] %s: %dx%d, %d tokens, %.0f ms\n", image_files[i].c_str(), imgs[i].w, imgs[i].h, n, (now_s() - t) * 1e3);
        const std::string p = dump_vision + "/" + image_files[i].substr(image_files[i].find_last_of('/') + 1) + ".bin";
        FILE* f = fopen(p.c_str(), "wb");
        if (!f || fwrite(b.contents, 1, b.length, f) != b.length || fclose(f)) die("--dump-vision %s: %s", p.c_str(), strerror(errno));
      }
      if (ids_path.empty()) return 0;
    }
    if (!dump_path.empty()) {
      if (dump_layers.empty()) die("--dump-layers needs --dump-at");
      std::vector<int> want;
      for (int l : dump_layers) {
        if (l < 0 || l >= e.S.NLAYER) die("--dump-at: layer %d out of range", l);
        want.push_back(l);
        if (l > 0) want.push_back(l - 1);  // its input
      }
      std::sort(want.begin(), want.end());
      want.erase(std::unique(want.begin(), want.end()), want.end());
      e.dump_at = want;
      for (size_t i = 0; i < 2 * want.size() + 1; ++i) e.dumpb.push_back(e.mk(prompt.size() * e.S.HID * 2, true));
      warmup = 0;
    }
    if (warmup > 0 && decode_at < 0) {
      std::vector<int> w(prompt.begin(), prompt.begin() + std::min((size_t)warmup, prompt.size()));
      e.prefill(w, 0);
    }
    if (!imgs.empty()) {
      double ms = 0;
      if (decode_at >= 0) die("--decode-at and --prefill-at are for timing text: not with --image");
      if (const std::string err = e.add_images(prompt, imgs, &ms); !err.empty()) die("--image: %s", err.c_str());
      fprintf(stderr, "[eryth] %zu images through the vision tower in %.3fs\n", imgs.size(), ms / 1e3);
    }
    const int disp0 = e.ndisp;
    const double enc0 = e.enc_s, t0 = now_s();
    e.prof = profile_prefill;
    if (e.has_df) {  // the prompt's last W positions' features go to the drafter's ring
      e.cap_buf = e.capP; e.cap_from = std::max(0, (int)prompt.size() - e.D.W); e.cap_base = e.cap_from;
    }
    const int first = prefill_at >= 0 ? e.prefill(prompt, prefill_at) : decode_at >= 0 ? 0 : e.prefill(prompt, 0);
    e.drop_features();
    double inject_s = 0;
    if (e.has_df) {
      const double ti = now_s();
      e.open_cb();
      e.df_inject(e.capP, 0, (int)prompt.size() - e.cap_from, e.cap_from);
      Glimmer::wait_ok(e.commit_cb(), "inject");
      e.cap_buf = nil;
      inject_s = now_s() - ti;
    }
    e.prof = false;
    auto report = [&](const char* what, int div) {
      std::vector<std::pair<std::string, Glimmer::PStat>> v(e.pstat.begin(), e.pstat.end());
      std::sort(v.begin(), v.end(), [](auto& a, auto& b) { return a.second.s > b.second.s; });
      double tot = 0;
      for (auto& x : v) tot += x.second.s;
      fprintf(stderr, "[eryth] profile, %s: %.3f ms per %s (dispatches timed alone)\n", what, 1e3 * tot / div,
              div > 1 ? "pass" : "run");
      for (auto& x : v) {
        std::string rate;
        if (x.second.bytes > 0) rate = " " + std::to_string((int)(x.second.bytes / x.second.s / 1e9)) + " GB/s";
        if (x.second.flops > 0) rate += " " + std::to_string(x.second.flops / x.second.s / 1e12).substr(0, 5) + " TFLOP/s";
        fprintf(stderr, "  %-28s %6d calls %9.1f us/call %8.3f ms %6.1f%%%s\n", x.first.c_str(), x.second.n / div,
                1e6 * x.second.s / x.second.n, 1e3 * x.second.s / div, 100 * x.second.s / tot, rate.c_str());
      }
      e.pstat.clear();
    };
    if (profile_prefill) report(("prefill of " + std::to_string(prompt.size()) + " tokens").c_str(), 1);
    const double t1 = now_s();
    const int pdisp = e.ndisp - disp0;
    std::vector<int> out{first};
    std::vector<double> tok_t{t1};
    auto stop = [&](int t) { return std::find(e.S.stop_ids.begin(), e.S.stop_ids.end(), t) != e.S.stop_ids.end(); };
    FILE* lf = nullptr;
    if (!dump_logits.empty() && !(lf = fopen(dump_logits.c_str(), "w"))) die("--dump-logits %s: %s", dump_logits.c_str(), strerror(errno));
    auto log_top = [&](int step) {  // the 20 largest logits of a step (host copy of the shared logits buffer)
      const float* L = (const float*)e.logits.contents;
      std::vector<int> ix(e.S.VOCAB);
      for (int i = 0; i < e.S.VOCAB; ++i) ix[i] = i;
      std::partial_sort(ix.begin(), ix.begin() + 20, ix.end(), [&](int a, int b) { return L[a] > L[b] || (L[a] == L[b] && a < b); });
      double mx = L[ix[0]], z = 0;
      for (int i = 0; i < e.S.VOCAB; ++i) z += exp((double)L[i] - mx);
      std::string s = "{\"step\": " + std::to_string(step) + ", \"logz\": " + std::to_string(mx + log(z)) + ", \"top\": [";
      for (int i = 0; i < 20; ++i) {
        s += strf("%s[%d, %.6f]", i ? ", " : "", ix[i], L[ix[i]]);
      }
      fprintf(lf, "%s]}\n", s.c_str());
    };
    if (lf) log_top(0);
    // decode: pass i (position prompt + i) reads token i from the previous argmax, writes token i + 1 to slot i
    const int ndec_want = gen - 1;
    const double td0 = now_s();
    double gpu_s = 0;
    std::vector<double> gpu_each;  // GPU ms of every decode pass
    int issued = 0, done = 0;
    std::vector<id<MTLCommandBuffer>> fl;
    const int depth = lf ? 1 : 2;  // logit dumps read the shared logits buffer: one pass at a time
    bool stopped = decode_at < 0 && stop(first);
    if (verify_bench > 0) {
      glimmer_verify_bench(e, base, verify_bench, first);
      return 0;
    }
    if (verify_check > 0) return glimmer_verify_check(e, base, verify_check, first) ? 1 : 0;
    if (spec) {
      if (decode_at < 0) sr.hist = &prompt;
      glimmer_spec_decode(e, sr, first, base, gen, out, tok_t, stop);
      for (auto& kv : sr.gpu_ms) for (double m : kv.second) gpu_s += m / 1e3;
      for (auto& kv : sr.draft_ms) for (double m : kv.second) gpu_s += m / 1e3;
      stopped = true;
    }
    while (!stopped && done < ndec_want) {
      while (issued < ndec_want && issued - done < depth) { fl.push_back(e.decode_pass(base + issued, issued)); ++issued; }
      Glimmer::wait_ok(fl[done], "decode");
      gpu_s += fl[done].GPUEndTime - fl[done].GPUStartTime;
      gpu_each.push_back(1e3 * (fl[done].GPUEndTime - fl[done].GPUStartTime));
      fl[done] = nil;
      const int t = e.hist_tok(done);
      ++done;
      out.push_back(t);
      tok_t.push_back(now_s());
      if (lf) log_top(done);
      if (decode_at < 0 && stop(t)) stopped = true;
    }
    for (int i = done; i < issued; ++i) Glimmer::wait_ok(fl[i], "decode");
    const double td1 = now_s();
    if (lf) fclose(lf);
    const int ndec = (int)out.size() - 1;
    fprintf(stderr, "[eryth] glimmer prefill %zu tokens in %.3fs (%.1f tok/s); decode %d tokens in %.3fs: %.2f tok/s\n",
            prompt.size(), t1 - t0, prompt.size() / (t1 - t0), ndec, td1 - td0, ndec / (td1 - td0));
    if (gpu_each.size() > 8) {  // median GPU time of a pass, the first 4 passes left out
      std::vector<double> g(gpu_each.begin() + 4, gpu_each.end());
      std::sort(g.begin(), g.end());
      fprintf(stderr, "[eryth] decode GPU ms per pass: median %.3f, min %.3f, max %.3f (%zu passes after 4)\n",
              g[g.size() / 2], g.front(), g.back(), g.size());
    }
    if (!out_path.empty()) {
      FILE* f = fopen(out_path.c_str(), "w");
      if (!f) die("--out %s: %s", out_path.c_str(), strerror(errno));
      for (int t : out) fprintf(f, "%d\n", t);
      fclose(f);
    }
    if (!dump_path.empty()) {
      FILE* f = fopen(dump_path.c_str(), "wb");
      if (!f) die("--dump-layers %s: %s", dump_path.c_str(), strerror(errno));
      const size_t n = prompt.size() * e.S.HID * 2;
      for (auto& b : e.dumpb) if (fwrite(b.contents, 1, n, f) != n) die("--dump-layers: short write");
      fclose(f);
      std::string meta = "{\"layers\": " + jints(e.dump_at) + ", \"tokens\": " + std::to_string(prompt.size()) +
                         ", \"hid\": " + std::to_string(e.S.HID) +
                         ", \"order\": \"bf16 [tokens, hid] blocks: for each layer, H after its attention half (mid), "
                         "then after the layer (out); last, the embedding output (layer 0's input)\"}";
      FILE* m = fopen((dump_path + ".json").c_str(), "w");
      if (!m) die("--dump-layers: cannot write %s.json", dump_path.c_str());
      fprintf(m, "%s\n", meta.c_str());
      fclose(m);
    }
    if (profile > 0) {  // after the run: N decode passes at the next positions, every dispatch in its own command buffer
      e.prof = true;
      for (int i = 0; i < profile; ++i) {
        id<MTLCommandBuffer> c = e.decode_pass(base + ndec + i, 0);
        Glimmer::wait_ok(c, "profile");
      }
      e.prof = false;
      report(("decode at depth " + std::to_string(base + ndec) + ", " + std::to_string(profile) + " passes").c_str(), profile);
    }
    const int WARM = 8;
    double warm_tps = 0;
    if ((int)tok_t.size() > WARM + 1) warm_tps = (tok_t.size() - 1 - WARM) / (tok_t.back() - tok_t[WARM]);
    struct rusage ru; getrusage(RUSAGE_SELF, &ru);
    char host[256] = {0}; gethostname(host, sizeof(host) - 1);
    char ts[64]; time_t now_t = time(nullptr); strftime(ts, sizeof(ts), "%Y-%m-%dT%H:%M:%S%z", localtime(&now_t));
    Row r;
    r.str("run_id", "eryth-" + std::to_string((long)now_t) + "-" + std::to_string((int)getpid()));
    r.str("ts", ts); r.str("kind", "eryth"); r.str("model_type", "muse_glimmer");
    r.str("model", model.substr(model.find_last_of('/') + 1));
    r.str("machine", host); r.str("gpu", e.dev.name.UTF8String);
    r.str("macos", NSProcessInfo.processInfo.operatingSystemVersionString.UTF8String);
    r.str("weights", "int4-g256 (W4A16)"); r.i("gexact", e.gexact);
    r.str("ids", ids_path.substr(ids_path.find_last_of('/') + 1)); r.str("tag", tag);
    r.i("prompt", (long long)prompt.size()); r.i("gen", ndec);
    r.num("prefill_s", t1 - t0); r.num("prefill_tps", prompt.size() / (t1 - t0), "%.2f");
    r.num("decode_s", td1 - td0); r.num("decode_tps", ndec ? ndec / (td1 - td0) : 0.0, "%.3f");
    {  // the decode window in Unix seconds, for energy from a power log (tools/power_log.py, glimmer_dflash_rows.py)
      const double ep = std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count() - now_s();
      r.num("decode_t0", td0 + ep, "%.3f"); r.num("decode_t1", td1 + ep, "%.3f");
    }
    r.num("decode_tps_after_warmup", warm_tps, "%.3f"); r.i("warm_skip_intervals", WARM + 1);
    r.num("ms_per_token", ndec ? 1e3 * (td1 - td0) / ndec : 0.0, "%.3f");
    r.num("gpu_ms_per_token", ndec ? 1e3 * gpu_s / ndec : 0.0, "%.3f");
    r.num("encode_ms_per_token", ndec ? 1e3 * (e.enc_s - enc0) / ndec : 0.0, "%.3f");
    r.i("prefill_dispatches", pdisp);
    r.num("dispatches_per_pass", ndec ? double(e.ndisp - disp0 - pdisp) / ndec : 0.0, "%.1f");
    r.num("peak_rss_gb", ru.ru_maxrss / 1e9, "%.2f"); r.num("gpu_alloc_gb", e.dev.currentAllocatedSize / 1e9, "%.2f");
    if (spec) {
      r.str("draft", draft_test.empty() ? "dflash" : "draft-test" + std::string(sr.wrong ? ":wrong" : ""));
      r.i("df_max", sr.K); r.i("df_adapt", sr.adapt); r.i("rounds", sr.rounds);
      r.num("tokens_per_round", sr.rounds ? double(ndec) / sr.rounds : 0.0, "%.3f");
      if (sr.pld >= 2) {
        r.i("pld", sr.pld); r.i("pld_rounds", sr.pld_rounds);
        r.i("pld_drafted", sr.pld_drafted); r.i("pld_accepted", sr.pld_accepted);
      }
      std::string a = "[", w = "{";
      for (size_t i = 1; i < sr.acc_at.size(); ++i) {
        char b[64];
        const int n = snprintf(b, sizeof b, "%s%.4f", i > 1 ? ", " : "", sr.tried_at[i] ? double(sr.acc_at[i]) / sr.tried_at[i] : 0.0);
        if (n < 0 || n >= (int)sizeof b) die("number format");
        a += b;
      }
      for (auto& kv : sr.gpu_ms) {
        std::vector<double> v = kv.second;
        std::sort(v.begin(), v.end());
        char b[96];
        const int n = snprintf(b, sizeof b, "%s\"%d\": [%zu, %.3f]", w.size() > 1 ? ", " : "", kv.first, v.size(), v[v.size() / 2]);
        if (n < 0 || n >= (int)sizeof b) die("number format");
        w += b;
      }
      r.raw("accept_at", a + "]");               // per draft position: accepted / tried
      std::string d = "{";
      for (auto& kv : sr.draft_ms) {
        std::vector<double> v = kv.second;
        std::sort(v.begin(), v.end());
        char b[96];
        const int n = snprintf(b, sizeof b, "%s\"%d\": %.3f", d.size() > 1 ? ", " : "", kv.first, v[v.size() / 2]);
        if (n < 0 || n >= (int)sizeof b) die("number format");
        d += b;
      }
      r.raw("draft_ms_by_drafts", d + "}");     // drafts: median GPU ms of inject + draft
      double gs = 0;
      for (double g : sr.gap_ms) gs += g;
      r.num("gap_ms_mean", sr.gap_ms.empty() ? 0.0 : gs / sr.gap_ms.size(), "%.3f");
      r.num("prompt_inject_s", inject_s, "%.4f");
      r.raw("rounds_by_rows", w + "}");          // verify rows: [rounds, median GPU ms of the round]
    } else r.str("draft", "none");
    r.i("cmax", e.CMAX); r.i("ctx", e.maxctx); r.i("warmup", warmup); r.i("kv_bits", 16);
    r.raw("knobs", "{\"mvnsg\": " + std::to_string(e.mvnsg) + ", \"mvr\": " + std::to_string(e.mvr) +
                   ", \"mvs\": " + jstr(mvs_str(e)) + ", \"dnb\": " + std::to_string(e.dnb) + ", \"fast_verify\": " + std::to_string(e.fast_verify && e.nax ? e.fv_min : 0) +
                   ", \"spin\": " + jstr(getenv("QW_SPIN") ? getenv("QW_SPIN") : "") + "}");
    const std::string row = r.done();
    printf("%s\n", row.c_str());
    if (!results.empty()) {
      FILE* rf = fopen(results.c_str(), "a");
      if (rf) { fprintf(rf, "%s\n", row.c_str()); fclose(rf); }
      else fprintf(stderr, "[eryth] cannot append to %s\n", results.c_str());
    }
    return 0;
  }
}
