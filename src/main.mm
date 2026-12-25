// The command line: generation runs, benchmarks and diagnostics (`eryth --model DIR ...`), and the entry
// point of every subcommand.
#include "cli.h"
#include "presets.h"
#include "models.h"
#include "glimmer.h"
#include "breeze.h"

// ------------------------------------------------------------------ main / CLI
// token ids separated by whitespace and/or commas; every id must be in [0, vocab) and the whole file must parse
static std::vector<int> read_ids(const std::string& path, int vocab) {
  FILE* f = fopen(path.c_str(), "r");
  if (!f) die("cannot open %s", path.c_str());
  std::vector<int> v; long long x; int r;
  while ((r = fscanf(f, " %lld", &x)) == 1) {
    if (x < 0 || x >= vocab) die("%s: token id %lld at index %zu is outside [0, %d)", path.c_str(), x, v.size(), vocab);
    v.push_back((int)x);
    if (fscanf(f, " ,") == EOF) break;
  }
  bool clean = r == EOF || feof(f);
  long at = ftell(f);
  fclose(f);
  if (!clean) die("%s: malformed token ids at byte %ld (after %zu ids)", path.c_str(), at, v.size());
  if (v.empty()) die("%s: no token ids", path.c_str());
  return v;
}


static void bw_test(Engine& e) {
  size_t n = (size_t)2 << 30;
  id<MTLBuffer> a = e.mk(n, true), o = e.mk(64);
  {  // incompressible contents (pseudo-random), so the probe measures real reads of written memory
    std::vector<std::thread> th;
    uint64_t* w = (uint64_t*)a.contents;
    const size_t nw = n / 8, NTH = 8;
    for (size_t k = 0; k < NTH; ++k)
      th.emplace_back([=]() { for (size_t i = k * nw / NTH; i < (k + 1) * nw / NTH; ++i) w[i] = splitmix64(i); });
    for (auto& t : th) t.join();
  }
  uint32_t cnt = (uint32_t)(n / 16);
  id<MTLComputePipelineState> p = e.pso("bw_probe");
  for (int it = 0; it < 6; ++it) {
    id<MTLCommandBuffer> cb = [e.queue commandBuffer];
    id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
    [en setComputePipelineState:p]; [en setBuffer:a offset:0 atIndex:0]; [en setBuffer:o offset:0 atIndex:1];
    [en setBytes:&cnt length:4 atIndex:2];
    [en dispatchThreads:MTLSizeMake(1 << 20, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [en endEncoding]; [cb commit];
    Engine::wait_ok(cb, "bandwidth probe");
    double t = cb.GPUEndTime - cb.GPUStartTime;
    fprintf(stderr, "[bw] read %.1f GB in %.2f ms: %.1f GB/s\n", n / 1e9, t * 1e3, n / 1e9 / t);
  }
}

void page_in(Engine& e) {
  std::vector<std::thread> th;
  for (size_t f = 0; f < e.st.maps.size(); ++f)
    th.emplace_back([&, f]() {
      volatile uint8_t acc = 0;
      size_t pg = getpagesize();
      for (size_t o = 0; o < e.st.sizes[f]; o += pg) acc ^= e.st.maps[f][o];
    });
  for (auto& t : th) t.join();
}

#ifndef ERYTH_NO_SERVER
// server-rs (Rust, linked in by build.sh): `eryth server` (the OpenAI-compatible server, which runs this binary's
// `serve` as its engine), `eryth report`, --version and --help
extern "C" int eryth_server_main(int argc, char** argv);
extern "C" int eryth_image_load(const char* model, const char* path, uint64_t min_pixels, uint64_t max_pixels, uint32_t* w,
                                uint32_t* h, uint8_t** rgb, char* err, size_t errn);
extern "C" void eryth_image_free(uint8_t* rgb, uint32_t w, uint32_t h);
#endif

std::vector<ImageIn> load_images(const std::string& model, const std::vector<std::string>& files, uint64_t min_pixels, uint64_t max_pixels) {
  std::vector<ImageIn> v;
#ifdef ERYTH_NO_SERVER
  (void)model; (void)min_pixels; (void)max_pixels;
  if (!files.empty()) die("--image needs a build with the server part (it decodes the image files)");
#else
  for (const std::string& f : files) {
    uint32_t w = 0, h = 0; uint8_t* p = nullptr; char err[512] = "";
    if (eryth_image_load(model.c_str(), f.c_str(), min_pixels, max_pixels, &w, &h, &p, err, sizeof(err))) die("--image %s: %s", f.c_str(), err);
    ImageIn im;
    im.w = (int)w; im.h = (int)h; im.rgb.assign(p, p + (size_t)w * h * 3); im.hash = f;
    eryth_image_free(p, w, h);
    v.push_back(std::move(im));
  }
#endif
  return v;
}
// Each image token of the ids stands for one image: repeat it once per feature row and note where the image starts.
static std::vector<int> expand_images(Engine& e, const std::vector<int>& ids, std::vector<ImageIn>& imgs) {
  std::vector<int> out;
  size_t k = 0;
  for (int t : ids) {
    if (t != e.image_token()) { out.push_back(t); continue; }
    if (k < imgs.size()) { imgs[k].at = (int)out.size(); out.insert(out.end(), e.image_tokens(imgs[k]), t); }
    ++k;
  }
  if (k != imgs.size()) die("--image: %zu images, but the ids hold %zu image tokens (%d)", imgs.size(), k, e.image_token());
  return out;
}

int main(int argc, char** argv) {
  if (argc > 1 && std::string(argv[1]) == "serve") {
    if (const ModelUnit* u = model_unit_for(argc, argv)) return u->cli(argc, argv);  // another model's engine
    return serve_main(argc, argv);
  }
#ifndef ERYTH_NO_SERVER
  {
    std::string a = argc > 1 ? argv[1] : "help";
    if (a == "server" || a == "report" || a == "pair" || a == "clients" || a == "help" || a == "-h" || a == "--help" || a == "-V" || a == "--version")
      return eryth_server_main(argc, argv);
  }
#endif
  if (argc == 3 && std::string(argv[1]) == "selftest-json") return selftest_json(argv[2]);
  if (argc > 1 && std::string(argv[1]) == "selftest-spec") return selftest_spec();
  if (argc > 1 && std::string(argv[1]) == "selftest-breeze") return selftest_breeze();
  if (argc > 2 && std::string(argv[1]) == "selftest-purge") return selftest_purge(argc, argv);
  if (argc > 1 && std::string(argv[1]) == "selftest-vision") return selftest_vision(argc, argv);
  if (argc > 1 && std::string(argv[1]) == "selftest-bk8") return selftest_bk8();
  if (argc > 1 && std::string(argv[1]) == "selftest-dist") return selftest_dist();
  if (argc > 1 && std::string(argv[1]) == "selftest-snap") return selftest_snap();
  if (argc > 1 && std::string(argv[1]) == "selftest-nan") return selftest_nan(argc > 2 ? argv[2] : nullptr);
  if (argc == 3 && std::string(argv[1]) == "selftest-store") return selftest_store(argv[2]);
  if (argc == 3 && std::string(argv[1]) == "selftest-dflash") {  // DIR: the checks on a drafter's config.json
    Engine e; e.S = builtin_shape(); e.df_path = argv[2]; e.df_config();
    printf("ok\n");
    return 0;
  }
  if (argc == 4 && std::string(argv[1]) == "selftest-serve") {  // serve's request reader and info reply, no model
    const std::string what = argv[2];
    if (what == "info") {  // NAME: the info reply for a model of that name
      ServeInfo in;
      in.model = argv[3];
      in.snaps = {"a", argv[3]};
      printf("%s\n", info_json(in).c_str());
      return 0;
    }
    if (what != "generate" && what != "generate-glimmer") die("selftest-serve info NAME | generate[-glimmer] LINE");
    ServeReq q(argv[3]);  // LINE: the fields a generate request carries, or the request's error
    GenReq g = gen_req(q, what == "generate" ? NTMAX - 1 : Glimmer::NTMAX - 1);  // each engine's dflash range
    if (!q.bad.empty()) { printf("{\"ok\": false, \"error\": %s}\n", jstr(q.bad).c_str()); return 1; }
    printf("{\"ok\": true, \"temperature\": %.9g, \"top_p\": %.9g, \"min_p\": %.9g, \"top_k\": %d, \"seed\": %lld, "
           "\"max_tokens\": %d, \"spec\": %d, \"mtp\": %d, \"dflash\": %d, \"draft\": %s, \"stream\": %s, \"stop_ids\": %s}\n",
           g.p.temperature, g.p.top_p, g.p.min_p, g.p.top_k, g.seed, g.maxn, g.spec, g.mtp, g.df, jstr(g.draft).c_str(),
           g.stream ? "true" : "false", jints(g.stop_ids).c_str());
    return 0;
  }
  if (argc == 4 && std::string(argv[1]) == "selftest-dump") {  // DIR NAME: the serve `logits` dump, no model
    const std::string err = write_dump(open_dump_dir(argv[2]), argv[3], "eryth", 5);
    printf("%s\n", err.empty() ? "ok" : err.c_str());
    return err.empty() ? 0 : 1;
  }
  if (argc > 1 && std::string(argv[1]) == "shape-macros") {  // [DIR]: the kernels' shape macros, as -DNAME=VALUE
    Shape s = builtin_shape();  // without DIR: Qwen4-35B-A3B's. For compiling kernels.metal without the engine.
    if (argc > 2) {
      std::string err = load_shape(argv[2], s);
      if (err.empty()) err = shape_unsupported(s);
      if (!err.empty()) die("%s/config.json: %s", argv[2], err.c_str());
    }
    NSMutableDictionary* m = [NSMutableDictionary dictionary];
    shape_macros(s, m);
    for (NSString* k in [m.allKeys sortedArrayUsingSelector:@selector(compare:)]) printf("-D%s=%d ", k.UTF8String, [m[k] intValue]);
    printf("\n");
    return 0;
  }
  if (argc > 1 && std::string(argv[1]) == "chip") { printf("%s\n", chip_json(chip_info()).c_str()); return 0; }
  if (argc > 1 && std::string(argv[1]) == "tune") return tune_main(argc, argv);
  if (argc > 1 && std::string(argv[1]) == "drafters") return drafters_main(argc, argv);
  if (argc > 1 && std::string(argv[1]) == "selftest-drafters") return selftest_drafters(argc, argv);
  if (argc > 1 && std::string(argv[1]) == "presets") return presets_main(argc, argv);
  if (argc > 1 && std::string(argv[1]) == "selftest-presets") return selftest_presets();
  if (const ModelUnit* u = model_unit_for(argc, argv)) return u->cli(argc, argv);  // another model's engine
  @autoreleasepool {
    std::string model, ids_path, out_path, dump_logits, dump_layers;
    int probe = -1;
    std::string draft_test, ref_tokens, results_path, tag;  // "FILE" (drafts are the true tokens) or "FILE:wrong" (drafts always wrong)
    std::string mtpw, tune, dfdir;
    int dfk = -1, dfauto = 0;
    int fast = 0, fastx = 1, fastvp = -1, tfw = 8, fastecap = -1, fastrs = -1, fastpu = -1, fasthead = -1, fastmvh = -1, fastpld = -1; double fastguard = -1;
    PresetReq rq;  // --preset and the flags that override it (presets.h)
    std::string tf_path, tf_out;  // --tf: teacher-force these ids after the prompt, logits of every row to --tf-out
    int gen = 128, spec = 0, nsg = 0, warmup = 1024, mtpk = 0, vbench = 0;
    bool bw = false, quiet = false, prof = false, nonax = false;
    std::vector<std::string> image_files;
    std::string dump_vision;
    uint64_t image_min = 0, image_max = 0;  // 0: the server's default
    for (int i = 1; i < argc; ++i) {
      std::string a = argv[i];
      auto nx = [&]() { if (i + 1 >= argc) die("missing value for %s", a.c_str()); return std::string(argv[++i]); };
      if (a == "--model") model = nx();
      else if (a == "--ids") ids_path = nx();
      else if (a == "--image") image_files.push_back(nx());
      else if (a == "--image-max-pixels" || a == "--image-min-pixels") {
        long long x; JV v; v.t = JV::NUM; v.s = nx();
        if (!v.is_int(65536, 16777216, &x)) die("%s must be an integer in [65536, 16777216]", a.c_str());
        (a == "--image-max-pixels" ? image_max : image_min) = (uint64_t)x;
      }
      else if (a == "--dump-vision") dump_vision = nx();
      else if (a == "--gen") gen = atoi(nx().c_str());
      else if (a == "--preset") rq.preset = nx();
      else if (a == "--spec") { rq.spec = atoi(nx().c_str()); if (rq.spec < 0) die("--spec and --mtp must be >= 0"); }
      else if (a == "--mtp") { rq.mtp = atoi(nx().c_str()); if (rq.mtp < 0) die("--spec and --mtp must be >= 0"); }
      else if (a == "--mtp-weights") mtpw = nx();
      else if (a == "--dflash") dfdir = nx();
      else if (a == "--df") {
        const std::string v = nx(); char* end; const long k = strtol(v.c_str(), &end, 10);
        if (v.empty() || *end || k < 0 || k > NTMAX - 1) die("--df must be an integer in [0, %d]", NTMAX - 1);
        dfk = (int)k;
      }
      else if (a == "--draft") { std::string v = nx(); if (v != "auto") die("--draft: only 'auto'"); dfauto = 1; }
      else if (a == "--draft-test") draft_test = nx();
      else if (a == "--fast-exact") fastx = 1;  // the default since 0.2.2
      else if (a == "--exact-plain" || a == "--no-fast-exact") fastx = 0;
      else if (a == "--fast-verify") fastvp = atoi(nx().c_str());
      else if (a == "--fast-accept") rq.accept = preset_accept(nx().c_str(), "--fast-accept");
      else if (a == "--fast-guard") fastguard = atof(nx().c_str());
      else if (a == "--fast-ecap") fastecap = atoi(nx().c_str());
      else if (a == "--fast-rsplit") fastrs = atoi(nx().c_str());
      else if (a == "--fast-puniq") fastpu = atoi(nx().c_str());
      else if (a == "--fast-head") fasthead = atoi(nx().c_str());
      else if (a == "--fast-mvh") fastmvh = atoi(nx().c_str());
      else if (a == "--fast-pld") fastpld = atoi(nx().c_str());
      else if (a == "--fast-pld-k") setenv("QW_PLDK", nx().c_str(), 1);
      else if (a == "--fast-head-delta") setenv("QW_FHDELTA", nx().c_str(), 1);
      else if (a == "--tf") tf_path = nx();
      else if (a == "--tf-out") tf_out = nx();
      else if (a == "--tf-width") tfw = atoi(nx().c_str());
      else if (a == "--ref-tokens") ref_tokens = nx();
      else if (a == "--results") results_path = nx();
      else if (a == "--tag") tag = nx();
      else if (a == "--nsg") nsg = atoi(nx().c_str());
      else if (a == "--ctx") { std::string v = nx(); rq.ctx = v == "auto" ? 0 : atoi(v.c_str()); if (rq.ctx < 0 || (rq.ctx == 0 && v != "auto")) die("--ctx must be a positive integer or auto"); }
      else if (a == "--kv") rq.kv = atoi(nx().c_str());
      else if (a == "--out") out_path = nx();
      else if (a == "--dump-logits") dump_logits = nx();
      else if (a == "--dump-layers") dump_layers = nx();
      else if (a == "--probe") probe = atoi(nx().c_str());
      else if (a == "--bw") bw = true;
      else if (a == "--quiet") quiet = true;
      else if (a == "--warmup") warmup = atoi(nx().c_str());
      else if (a == "--profile") prof = true;
      else if (a == "--verify-bench") vbench = atoi(nx().c_str());
      else if (a == "--no-nax") nonax = true;
      else if (a == "--tune") tune = nx();
      else die("unknown arg %s", a.c_str());
    }
    if (model.empty()) die("usage: eryth --model DIR --ids FILE [--gen N] [--preset fastest|balanced|fast-lossy|max-context|exact|none]\n"
                           "  [--image FILE]... (one per image token in the ids) [--image-min-pixels N] [--image-max-pixels N] [--dump-vision DIR]\n"
                           "  (fast-lossy: relaxed acceptance, LOSSY, at 4 bits with the MTP head; elsewhere it is balanced)\n"
                           "  flags that override the preset: [--ctx N|auto] [--kv 8|16] [--spec K]\n"
                           "  [--mtp K] [--mtp-weights FILE|off] [--fast-accept M] (M above 0 is LOSSY where something drafts)\n"
                           "  [--dflash DIR|off [--df K] [--draft auto]] [--nsg N] [--out FILE] [--dump-logits FILE]\n"
                           "  [--dump-layers FILE] [--bw] [--no-nax] [--tune FILE|off] [--exact-plain] [--tf IDS --tf-out FILE] [--verify-bench REPS]\n"
                           "  eryth presets [--model DIR] [--json] | eryth drafters --model DIR | eryth serve ... | eryth chip | eryth report\n"
                           "  eryth tune --model DIR [autotune.py args]");
    rq.mtpw = mtpw; rq.dfdir = dfdir; rq.df = dfk; rq.draft_auto = dfauto; rq.draft_test = !draft_test.empty();
    rq.plain = !fastx; rq.rsplit = fastrs; rq.puniq = fastpu; rq.nonax = nonax;
    rq.diag = prof || bw || vbench > 0 || probe >= 0 || !dump_logits.empty() || !dump_layers.empty() || !tf_path.empty();
    preset_env(rq);
    Preset ps = preset_for(model, rq);
    ps.lossy = ps.lossy || fastecap > 0 || fastvp > 0 || fasthead == 1;  // ps.lossy: relaxed acceptance (preset_resolve)
    const int ctx = ps.ctx, kv = ps.kv;
    spec = std::max(rq.spec, 0); mtpk = std::max(rq.mtp, 0);
    mtpw = ps.mtpw; dfdir = ps.dfdir;
    if (ps.draft == "mtp") { mtpk = ps.k; if (dfk < 0) dfk = 0; }
    if (ps.draft == "dflash") { dfk = ps.k; if (dfdir.empty()) die("--df K needs --dflash DIR (eryth drafters --model DIR --with-dflash)"); }
    if (ps.on()) fastx = ps.fast_exact;  // the exact preset decodes plainly
    fastrs = ps.rsplit; fastpu = ps.puniq;
    if (mtpk > 0 && mtpw.empty() && !ps.mtp_builtin) die("--mtp K needs --mtp-weights FILE (eryth drafters --model DIR)");
    if (mtpk > 3) die("--mtp max 3 (verify passes of up to 4 tokens)");
    if (mtpk > 0 && spec > 0) die("--mtp and --spec are exclusive");
    if (gen < 1) die("--gen must be >= 1 (it counts the first token, which comes from the prefill)");
    if (spec < 0 || mtpk < 0) die("--spec and --mtp must be >= 0");
    // the logit dump has one row per emitted token, written by the plain and prompt-lookup loops only: a mode that
    // writes fewer rows is refused, never a short file (drafter weights alone are fine: the run then decodes plainly)
    if (!dump_logits.empty() && (mtpk > 0 || dfk > 0 || dfauto))
      die("--dump-logits records plain decoding only: drop --mtp K, --df K and --draft auto (drafter weights may stay)");
    if (!dump_logits.empty() && (prof || vbench > 0 || !tf_path.empty()))
      die("--dump-logits records a decode run: not with --profile, --verify-bench or --tf");
    std::vector<ImageIn> imgs = load_images(model, image_files, image_min, image_max);
    apply_tune(tune, nsg);  // before Engine: its knobs are read from the environment when it is constructed
    Engine e;
    e.kvbits = kv;
    // relaxed acceptance (lossy): the preset's (fast-lossy: 2, others 0), or --fast-accept / QW_FASTACC (preset_env),
    // and with a margin a fixed DFlash width (preset_resolve)
    preset_apply(e, ps);
    // lossy knobs in no preset: batched verify of DFlash drafts (--fast-verify / QW_FASTVP; 1-row 28-36 ms vs 5-8 ms
    // exact, dispatch-bound). `fast` (every lossy knob at once) stays 0: fast-lossy measured faster with only one.
    if (fastvp >= 0) e.fast_vp = fastvp;
    if (fast || fastguard >= 0) e.fast_guard = fastguard >= 0 ? fastguard : 0.0;
    // exact speedups (same tokens and logits): row split of hc_pre/hc_post/out_inject, parallel unique-expert list
    // --fast-exact: only levers whose tokens equal plain greedy decoding by construction (docs/design.md):
    // row split, parallel unique list, MTP chain of 2 at 4 bits on M5
    if (fast || fastx || fastrs >= 0) e.rsplit = fastrs >= 0 ? fastrs : 1;
    if (fast || fastx || fastpu >= 0) e.puniq = fastpu >= 0 ? fastpu : 1;
    // lossy: drop lone low-weight experts of draft rows in verify passes (thousandths of the routing weight)
    if (fast || fastecap >= 0) e.ecap = fastecap >= 0 ? fastecap : 0;
    // the certified head (--fast-head 2) is exact but not in --fast-exact: its worst-case bound covered the whole vocab
    if (fast || fastx || fasthead >= 0) e.fhead = fasthead >= 0 ? fasthead : fastx ? 0 : 1;
    if (fast || fastmvh >= 0) e.mvh = fastmvh >= 0 ? fastmvh : 0;
    if (fast || fastpld >= 0) e.pld_n = fastpld >= 0 ? fastpld : 0;
    if (getenv("QW_FHDELTA")) e.fh_delta = atof(getenv("QW_FHDELTA"));
    // fast exact decoding (default): drafter weights not given are looked up (find_drafters, src/drafters.mm), but only
    // what the drafter rule below would use: at 4 bits the MTP head (DFlash only without one), at 8 bits DFlash (the
    // MTP head only without one); each costs GPU memory, so context. --exact-plain loads only what is given and drafts
    // only when asked (--mtp K, --df K).
    // Diagnostic runs (logit or layer dumps, profiles, verify benches, teacher forcing, probes, draft tests, --bw) look
    // nothing up: they measure or dump the plain pass, and the logit dump is written by the plain loop only.
    const bool diag = !dump_logits.empty() || !dump_layers.empty() || prof || vbench > 0 || !tf_path.empty() || probe >= 0 ||
                      !draft_test.empty() || bw;
    bool df_found = false;
    if (!ps.on() && fastx && spec == 0 && !diag && (mtpw.empty() || dfdir.empty())) {  // presets found them already
      DrafterPaths d = find_drafters(model);
      const int mb = model_bits(model, false);
      if (mtpw.empty() && dfk < 0 && !(mb == 8 && dfdir.empty() && !d.dflash.empty() && mtpk == 0)) mtpw = d.mtp;
      if (dfdir.empty() && mtpk == 0 && !(mb < 8 && !mtpw.empty())) { dfdir = d.dflash; df_found = !dfdir.empty(); }
    }
    e.mtp_path = mtpw;
    e.df_path = dfdir;
    if (nonax) e.nax_req = 0;
    e.init(model, nsg, ctx);
    // the tiled lm_head (DX 0x800000) reads 4- and 8-bit weights only, so not the 2-bit copy of a 4-bit model's head;
    // and head_cert rescores with lm_head's mv path, not the tiled one
    if (e.fhead && (e.dx & 0x800000) && (e.fhead == 2 || e.bits < 8)) {
      fprintf(stderr, "[eryth] --fast-head: this tune uses the tiled lm_head (DX 0x800000), so the exact head\n");
      e.fhead = 0;
    }
    if (e.fhead) e.fhead_build();
    if (bw) { bw_test(e); if (ids_path.empty()) return 0; }
    preset_log(ps, e.maxctx);
    if (!imgs.empty() && !e.vision_error().empty()) die("--image: %s", e.vision_error().c_str());
    if (!dump_vision.empty()) {  // the features of each --image, as merged into the prompt: DIR/NAME.bin, bf16 [tokens, hidden]
      if (imgs.empty()) die("--dump-vision needs --image FILE");
      e.vision_compile();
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
    const bool said_lossy = ps.on() && ps.lossy;  // preset_log says LOSSY for presets; --preset none is reported below
    std::vector<int> prompt = read_ids(ids_path, e.S.VOCAB);
    if (!imgs.empty()) prompt = expand_images(e, prompt, imgs);
    if ((long)prompt.size() + gen + 8 > e.maxctx) die("prompt %zu + gen %d exceeds the context %d", prompt.size(), gen, e.maxctx);
    if (spec > 3) die("--spec max 3 (verify passes of up to 4 tokens)");
    const std::vector<int> eos = e.S.stop_ids;
    auto is_eos = [&](int t) { return std::find(eos.begin(), eos.end(), t) != eos.end(); };
    FILE* fl = dump_logits.empty() ? nullptr : fopen(dump_logits.c_str(), "w");
    if (!dump_logits.empty() && !fl) die("--dump-logits %s: %s", dump_logits.c_str(), strerror(errno));
    auto log_top = [&](int step, int t) {
      if (!fl) return;
      const float* lg = (const float*)e.logits.contents + (size_t)t * e.S.VOCAB;
      std::vector<int> idx(e.S.VOCAB);
      for (int i = 0; i < e.S.VOCAB; ++i) idx[i] = i;
      std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(), [&](int a, int b) { return lg[a] > lg[b] || (lg[a] == lg[b] && a < b); });
      fprintf(fl, "%d", step);
      for (int i = 0; i < 5; ++i) fprintf(fl, " %d:%.5f", idx[i], lg[idx[i]]);
      fprintf(fl, "\n");
    };

    // warm-up: touch every weight page once so the first timed pass is not a page-in
    double tw = now_s();
    {
      std::vector<std::thread> th;
      for (size_t f = 0; f < e.st.maps.size(); ++f)
        th.emplace_back([&, f]() {
          volatile uint8_t acc = 0;
          size_t pg = getpagesize();
          for (size_t o = 0; o < e.st.sizes[f]; o += pg) acc ^= e.st.maps[f][o];
        });
      for (auto& t : th) t.join();
    }
    if (!quiet) fprintf(stderr, "[eryth] weights paged in %.2fs\n", now_s() - tw);

    e.dump_layers = !dump_layers.empty();
    if (probe >= 0) {
      e.probe_layer = probe; e.probe_cap = (int)prompt.size();
      e.probebuf = [e.dev newBufferWithLength:(size_t)3 * e.probe_cap * e.S.HCD * 2 options:MTLResourceStorageModeShared];
    }
    // warm-up: one short prefill (touches the weights and buffers from the GPU once, like a running server), then reset
    if (warmup > 0 && !e.dump_layers && probe < 0) {
      std::vector<int> w(prompt.begin(), prompt.begin() + std::min((size_t)warmup, prompt.size()));
      double tw0 = now_s();
      e.prefill(w, 0, false);
      e.reset();
      if (!quiet) fprintf(stderr, "[eryth] warm-up prefill %zu tokens %.2fs\n", w.size(), now_s() - tw0);
    }
    if (!imgs.empty()) {
      double ms = 0;
      if (const std::string err = e.add_images(prompt, imgs, &ms); !err.empty()) die("--image: %s", err.c_str());
      e.prefill_mode = 2;  // the features are merged in the batched path only
      fprintf(stderr, "[eryth] %zu images through the vision tower in %.3fs\n", imgs.size(), ms / 1e3);
    }
    std::string prefill_path = (e.prefill_mode == 2 || (e.prefill_mode == 0 && (int)prompt.size() >= e.PMIN)) &&
                               !e.dump_layers && e.probe_layer < 0 ? "batched" : "chunk8";
    double t0 = now_s();
    if (e.has_df) e.df_k = dfk < 0 ? (fastx ? std::min(3, e.df_B - 1) : 0) : dfk;  // default 3: wider did not pay on M5 Max
    // a DFlash drafter found (not named) for a 4-bit model on a GPU without tensor ops, and no MTP head: plain decoding,
    // which was faster (M4 Max, canon 2K: 165 vs 150 tok/s with DFlash; presets record)
    if (df_found && dfk < 0 && e.bits < 8 && !e.nax && !e.has_mtp) e.df_k = 0;
    if (e.has_df && dfk < 0 && (fast || e.fast_vp)) e.df_k = std::max(0, std::min(getenv("QW_FASTK") ? atoi(getenv("QW_FASTK")) : (e.fast_vp ? 7 : 3), e.df_B - 1));
    if (fl) e.df_k = 0;  // a logit dump decodes plainly (docs/design.md): the drafter rule below does not apply
    if (fastx && !e.has_df && !e.has_mtp && spec == 0 && !diag && !quiet && (!ps.on() || !ps.found)) drafter_hint();
    if (dfauto && (!e.has_df || !e.has_mtp)) die("--draft auto needs --dflash DIR and --mtp-weights FILE");
    e.df_auto = dfauto;
    // The drafter rule (docs/design.md, fast exact decoding), when no width or mode is asked for: with both drafters,
    // DFlash (adaptive) at 8 bits and MTP at 4 bits, a chain of 2 on GPUs with tensor ops and 1 elsewhere; with one
    // drafter, that one (MTP with the same chain lengths). DFlash at 8 bits and MTP at 4 were picked on an M5 Max, where
    // they came within 3% of the better drafter in 14 of 18 cells and beat --draft auto's probe (geomean 137.7 vs
    // 134.5 tok/s at 8 bits, 192.4 vs 188.3 at 4, with 1 MTP draft); the chain of 2 came later (below).
    const char* draft_choice = dfauto ? "auto" : ps.on() && ps.draft != "none" && ps.why_draft != "set on the command line" ? "preset" : "explicit";
    if (fl) {  // a logit dump: plain decoding, whatever drafters are loaded
    } else if (fastx && e.has_df && e.has_mtp && !dfauto && mtpk == 0 && dfk < 0 && !e.fast_vp && spec == 0) {  // fast verify: DFlash
      // --fast / --fast-exact at 4 bits on M5 (tensor ops): a chain of 2 MTP drafts (cheaper verify rows made 2 pay:
      // 228 vs 221 tok/s for 1, 204 for 3, M5 Max canon 2K); on M4 Pro a chain of 2 lost (106 vs 116 tok/s, 2K)
      // (docs/design.md, fast exact mode)
      const bool m2 = (fast || fastx) && e.nax;  // the same rule as preset_resolve's, for raw flags (--preset none)
      if (e.bits < 8) { mtpk = m2 ? 2 : 1; e.df_k = 0; draft_choice = m2 ? "rule-mtp2" : "rule-mtp1"; }
      else draft_choice = "rule-dflash";
    } else if (fastx && e.has_mtp && !e.has_df && mtpk == 0 && spec == 0) {  // MTP head only: the same chain lengths
      mtpk = (e.bits < 8 && e.nax) ? 2 : 1;
      draft_choice = mtpk == 2 ? "rule-mtp2" : "rule-mtp1";
    } else if (fastx && e.has_df && !e.has_mtp && dfk < 0 && !dfauto && spec == 0) {  // DFlash only, width not asked for
      draft_choice = e.df_k > 0 ? "rule-dflash" : "rule-plain";
    }
    // raw flags and diagnostic runs choose their drafter here, not in the preset: report what really drafts
    ps.draft = dfauto ? "auto" : mtpk > 0 ? "mtp" : e.df_k > 0 ? "dflash" : spec > 0 ? "lookup" : "none";
    ps.k = mtpk > 0 ? mtpk : e.df_k > 0 ? e.df_k : spec;
    ps.lossy = (ps.accept > 0 && ps.draft != "none") || fastecap > 0 || fastvp > 0 || fasthead == 1;
    if (ps.lossy && !said_lossy) fprintf(stderr, "[eryth] %s\n", preset_output_text(ps).c_str());
    int first = e.prefill(prompt, 0, fl != nullptr || mtpk > 0 || vbench > 0 || e.df_k > 0 || !tf_path.empty());
    e.drop_features();
    double t1 = now_s();
    e.dump_layers = false;
    if (!dump_layers.empty()) {
      FILE* f = fopen(dump_layers.c_str(), "wb");
      fwrite(e.dumpbuf.contents, 2, (size_t)e.S.NLAYER * e.S.HCD, f);
      fclose(f);
    }
    if (probe >= 0) {
      std::string pp = out_path.empty() ? "probe.bin" : out_path + ".probe";
      FILE* f = fopen(pp.c_str(), "wb");
      fwrite(e.probebuf.contents, 2, (size_t)3 * e.probe_cap * e.S.HCD, f);
      fclose(f);
      e.probe_layer = -1;
    }
    fprintf(stderr, "[eryth] prefill %zu tokens in %.3fs (%.1f tok/s)\n", prompt.size(), t1 - t0, prompt.size() / (t1 - t0));
    log_top(0, e.last_c - 1);
    if (prof) {  // timing only: these passes clobber pending state, so stop afterwards
      e.pending_commit = 0;
      int pn = getenv("QW_PROFN") ? atoi(getenv("QW_PROFN")) : 2;  // nt=1 profile passes (the first is a warm-up)
      for (int k = 0; k < pn; ++k) e.profile_pass(1, (int)prompt.size());
      if (!getenv("QW_PROFN")) for (int k = 2; k <= (getenv("QW_PROFK") ? atoi(getenv("QW_PROFK")) : 4); ++k) e.profile_pass(k, (int)prompt.size());
      if (getenv("QW_PROFVP"))  // fast verify passes of 1, 4 and 8 rows (the first a warm-up)
        for (int k : {1, 1, 4, 8}) {
          e.pending_commit = 0;
          e.profile_run([&](id<MTLCommandBuffer> cb) { e.encode_verify_p(cb, k, (int)prompt.size(), 1); }, "fast verify", k, (int)prompt.size());
        }
      if (e.has_df) {  // drafter: a draft pass of 1, 2, 3, 7 tokens after the prompt (first one a warm-up), entering 3 rows
        ((int*)e.tok_in.contents)[0] = prompt.back();
        for (int nd : {2, 1, 2, 3, 7})
          e.profile_run([&](id<MTLCommandBuffer> cb) { e.pcb = cb; e.encode_df_draft(nd); }, "dflash draft", nd, e.df_n);
        e.profile_run([&](id<MTLCommandBuffer> cb) { e.pcb = cb; e.encode_df_inject(3, e.df_n - 3, e.dfCapP, 0); },
                      "dflash enter", 3, e.df_n - 3);
      }
      return 0;
    }
    if (vbench > 0) {
      // Verify-pass cost by width: GPU time of one smode-0 pass of nt tokens at the end of the prompt (median of
      // vbench reps), and the distinct experts per MoE layer u(nt). The tokens are the engine's own greedy
      // continuation, i.e. the rows a fully accepted draft would carry. 16 = two chained passes of 8.
      e.n_tokens = (int)prompt.size(); e.live_toks = prompt;
      const float* lg0 = (const float*)e.logits.contents + (size_t)(e.last_c - 1) * e.S.VOCAB;
      e.nextlog.assign(lg0, lg0 + e.S.VOCAB);
      if (!e.take_snapshot("vb")) die("verify bench: no room for a state snapshot");
      bool hit = false;
      std::vector<int> cont = e.live_generate(16, Engine::SampleP(), {}, hit, 0, 0, false);
      if ((int)cont.size() < 16 || cont[0] != first) die("verify bench: greedy continuation failed");
      const int pos = (int)prompt.size();
      auto restore = [&] { e.restore_snapshot(*e.find_snap("vb")); };
      restore();
      std::string rows_ms = "{", rows_u = "{", rows_x = "{";
      double ms1 = 0;
      const int widths[] = {1, 2, 3, 4, 5, 6, 7, 8, 16};
      int agree_n = 0, agree_ok = 0;
      for (int w : widths) {
        std::vector<double> t;
        double usum = 0; int un = 0;
        for (int r = 0; r <= vbench; ++r) {  // rep 0 is a warm-up
          double g = 0;
          for (int h = 0; h < (w > 8 ? 2 : 1); ++h) {
            const int c = std::min(w - 8 * h, 8);
            memcpy(e.tok_in.contents, cont.data() + 8 * h, c * 4);
            const int cur0 = e.cur;
            id<MTLCommandBuffer> cb = [e.queue commandBuffer];
            if (e.fast_vp) e.encode_verify_p(cb, c, pos + 8 * h, 1);  // --fast: the batched verify pass
            else e.encode_pass(cb, c, pos + 8 * h, 0, false, 0, 1, true, true);
            [cb commit];
            e.wait_ok(cb, "verify bench");
            g += cb.GPUEndTime - cb.GPUStartTime;
            if (r == vbench)  // rows whose argmax is the greedy continuation's next token (all of them when exact)
              for (int t = 0; t < c && 8 * h + t + 1 < (int)cont.size(); ++t) { agree_n++; agree_ok += ((const int*)e.amax.contents)[8 + t] == cont[8 * h + t + 1]; }
            if (r == vbench && h == 0) {  // u(nt) of the first pass: route records of the 40 MoE layers
              for (int li = 0; li < e.S.NLAYER; ++li) { usum += *(const int*)((const char*)e.route.contents + (size_t)li * ROUTE_STRIDE + 64 * e.S.TOPK + 32); ++un; }
            }
            if (w > 8 && h == 0) { e.pending_commit = c; e.cur = (cur0 + c) % NSLOT; }  // the second half follows the first
            else { e.cur = cur0; e.pending_commit = 0; }
          }
          if (w > 8) restore();
          if (r > 0) t.push_back(g);
        }
        std::sort(t.begin(), t.end());
        double ms = 1e3 * t[t.size() / 2];
        if (w == 1) ms1 = ms;
        char b[128];
        snprintf(b, sizeof(b), "%s\"%d\": %.3f", w == 1 ? "" : ", ", w, ms); rows_ms += b;
        snprintf(b, sizeof(b), "%s\"%d\": %.2f", w == 1 ? "" : ", ", w, un ? usum / un : 0.0); rows_u += b;
        snprintf(b, sizeof(b), "%s\"%d\": %.3f", w == 1 ? "" : ", ", w, ms / ms1); rows_x += b;
        fprintf(stderr, "[verify] nt %2d: %.3f ms (%.2fx nt=1), u %.1f experts/layer, rows = greedy %d/%d\n", w, ms, ms / ms1,
                un ? usum / un : 0.0, agree_ok, agree_n);
      }
      rows_ms += "}"; rows_u += "}"; rows_x += "}";
      char host[256] = {0}; gethostname(host, sizeof(host) - 1);
      char ts[64]; time_t now_t = time(nullptr); strftime(ts, sizeof(ts), "%Y-%m-%dT%H:%M:%S%z", localtime(&now_t));
      std::string ids_base = ids_path.substr(ids_path.find_last_of('/') + 1);
      char row[8192];
      snprintf(row, sizeof(row),
               "{\"run_id\": \"eryth-verify-%ld-%d\", \"ts\": \"%s\", \"kind\": \"eryth-verify\", \"machine\": %s, \"gpu\": %s, "
               "\"bits\": %d, \"nsg\": %d, \"ids\": %s, \"tag\": %s, \"prompt\": %zu, \"ctx\": %d, \"kv_bits\": %d, \"nax\": %s, "
               "\"gpu_arch\": %s, \"reps\": %d, \"prefill_tps\": %.2f, \"gpu_ms_by_nt\": %s, \"x_nt1_by_nt\": %s, "
               "\"experts_per_layer_by_nt\": %s, \"fast_verify\": %d, \"rows_eq_greedy\": [%d, %d], \"note\": \"smode-0 verify pass at the prompt end, median GPU time; "
               "rows = the engine's greedy continuation; 16 = two chained passes of 8; fast_verify: experts_per_layer not "
               "recorded (the batched route records are elsewhere)\"}",
               (long)now_t, (int)getpid(), ts, jstr(host).c_str(), jstr(e.dev.name.UTF8String).c_str(), e.bits, e.nsg,
               jstr(ids_base).c_str(), jstr(tag).c_str(), prompt.size(), e.maxctx, e.kvbits, e.nax ? "true" : "false",
               jstr(e.gpu_arch).c_str(), vbench, prompt.size() / (t1 - t0), rows_ms.c_str(), rows_x.c_str(), rows_u.c_str(),
               e.fast_vp, agree_ok, agree_n);
      printf("%s\n", row);
      if (!results_path.empty() && results_path != "-") {
        FILE* rf = fopen(results_path.c_str(), "a");
        if (rf) { fprintf(rf, "%s\n", row); fclose(rf); }
      }
      return 0;
    }
    if (!tf_path.empty()) {
      // Teacher forcing (quality checks of fast mode): the ids in --tf follow the prompt. Row i of --tf-out holds the
      // logits that predict tf[i]: row 0 from the prefill, the others from passes of --tf-width rows fed tf[0..n-2],
      // every row kept. With fast verify (--fast / --fast-verify 1) the passes are fast verify passes, else decode
      // verify passes (equal to sequential decode). Format as tools race_quality.py ref.fvk: uint32 0x314B5646,
      // uint32 vocab, then float32 rows.
      std::vector<int> tf = read_ids(tf_path, e.S.VOCAB);
      if (tf.empty() || tf_out.empty()) die("--tf needs ids and --tf-out FILE");
      if (tfw < 1 || tfw > NTMAX) die("--tf-width must be 1..%d", NTMAX);
      if ((long)prompt.size() + (long)tf.size() + 8 > e.maxctx) die("--tf: prompt + %zu ids exceed the context", tf.size());
      FILE* f = fopen(tf_out.c_str(), "wb");
      if (!f) die("--tf-out %s: %s", tf_out.c_str(), strerror(errno));
      const uint32_t hdr[2] = {0x314B5646u, (uint32_t)e.S.VOCAB};
      fwrite(hdr, 4, 2, f);
      fwrite((const float*)e.logits.contents + (size_t)(e.last_c - 1) * e.S.VOCAB, 4, e.S.VOCAB, f);
      int tpos = (int)prompt.size(), rows = 1, passes = 0, top1 = (int)(Engine::argmax_first((const float*)e.logits.contents + (size_t)(e.last_c - 1) * e.S.VOCAB, e.S.VOCAB) == tf[0]);
      double g = 0, tt0 = now_s();
      for (size_t i = 0; i + 1 < tf.size();) {
        const int c = (int)std::min((size_t)tfw, tf.size() - 1 - i);
        memcpy(e.tok_in.contents, tf.data() + i, c * 4);
        const int cur0 = e.cur;
        id<MTLCommandBuffer> cb = [e.queue commandBuffer];
        if (e.fast_vp) e.encode_verify_p(cb, c, tpos, 1);
        else e.encode_pass(cb, c, tpos, 0, false, 0, 1, true, true);
        [cb commit];
        Engine::wait_ok(cb, "teacher forcing");
        g += cb.GPUEndTime - cb.GPUStartTime;
        const float* lg = (const float*)e.logits.contents;
        fwrite(lg, 4, (size_t)c * e.S.VOCAB, f);
        for (int r = 0; r < c; ++r) top1 += ((const int*)e.amax.contents)[8 + r] == tf[i + 1 + r];
        e.pending_commit = c; e.cur = (cur0 + c) % NSLOT;
        tpos += c; rows += c; i += c; ++passes;
      }
      fclose(f);
      printf("{\"kind\": \"eryth-tf\", \"ids\": %s, \"tf\": %s, \"prompt\": %zu, \"rows\": %d, \"width\": %d, "
             "\"fast_verify\": %d, \"kv_bits\": %d, \"bits\": %d, \"top1_eq_tf\": %d, \"passes\": %d, \"gpu_ms_per_pass\": %.3f, "
             "\"s\": %.2f, \"gpu\": %s}\n",
             jstr(ids_path.substr(ids_path.find_last_of('/') + 1)).c_str(), jstr(tf_path.substr(tf_path.find_last_of('/') + 1)).c_str(),
             prompt.size(), rows, tfw, e.fast_vp, e.kvbits, e.bits, top1, passes, passes ? 1e3 * g / passes : 0.0,
             now_s() - tt0, jstr(e.dev.name.UTF8String).c_str());
      return 0;
    }
    std::vector<int> out = {first};
    std::vector<int> hist = prompt;
    hist.push_back(first);
    int pos = (int)prompt.size();
    double td0 = now_s();
    int steps = 0, accepted_total = 0, drafted_total = 0;
    double gpu_s = 0;                  // summed GPU time of decode command buffers
    std::vector<double> tok_t;         // wall time at which each decoded token became available
    long disp0 = e.ndisp; double enc0 = e.enc_s;
    if (mtpk > 0 || e.df_k > 0) {
      // MTP / DFlash drafts on the live-state path (the serve-mode loop), without feeding the final token
      e.n_tokens = (int)prompt.size(); e.live_toks = prompt;
      const float* lg = (const float*)e.logits.contents + (size_t)(e.last_c - 1) * e.S.VOCAB;
      e.nextlog.assign(lg, lg + e.S.VOCAB);
      bool hit = false;
      out = e.live_generate(gen, Engine::SampleP(), eos, hit, 0, mtpk, false);
      if (out.empty() || out[0] != first) die("draft path: first token %d != %d", out.empty() ? -1 : out[0], first);
      steps = e.gs.passes; drafted_total = e.gs.drafted; accepted_total = e.gs.accepted;
      gpu_s = e.gs.gpu_draft_s + e.gs.gpu_verify_s; tok_t = e.gs.tok_t;
    } else if (spec == 0) {
      // pipelined greedy decode: each pass takes its input token from the previous pass's argmax on the GPU
      const int RING = 500;
      std::vector<id<MTLCommandBuffer>> inflight;
      int issued = 0, done = 0;
      bool stop = is_eos(first);
      while (!stop && (int)out.size() < gen) {
        while (issued < gen - 1 && issued - done < (fl ? 1 : 2)) {  // logits dumps need the buffer intact
          @autoreleasepool {
            id<MTLCommandBuffer> cb = [e.queue commandBufferWithUnretainedReferences];
            e.encode_pass(cb, 1, pos + issued, 1, true, issued % RING, (issued + 1) % RING, true, fl != nullptr);
            [cb commit];
            inflight.push_back(cb);
          }
          ++issued;
        }
        if (done >= issued) break;
        id<MTLCommandBuffer> cb = inflight[done];
        inflight[done] = nil;  // only the (at most two) passes in flight stay referenced
        gpu_wait(cb);
        gpu_s += cb.GPUEndTime - cb.GPUStartTime;
        tok_t.push_back(now_s());
        if (cb.error) die("decode failed: %s", cb.error.localizedDescription.UTF8String);
        cb = nil;
        int tok = ((int*)e.amax.contents)[((done + 1) % RING) * 8];
        if (fl) log_top(done + 1, 0);
        ++done; ++steps;
        out.push_back(tok);
        if (is_eos(tok)) stop = true;
      }
      for (int i = done; i < issued; ++i) Engine::wait_ok(inflight[i], "decode");
    } else {
      int dr[8];
      while ((int)out.size() < gen && !is_eos(out.back())) {
        // a round emits the accepted drafts plus the verify pass's own token: at most room tokens in all
        const int room = gen - (int)out.size(), kmax = std::min(spec, room - 1);
        int nd;
        if (!draft_test.empty()) {
          static std::vector<int> truth;
          static bool wrong = false;
          if (truth.empty()) {
            std::string f = draft_test;
            if (f.size() > 6 && f.substr(f.size() - 6) == ":wrong") { wrong = true; f.resize(f.size() - 6); }
            truth = read_ids(f, e.S.VOCAB);
          }
          nd = 0;
          for (int i = 0; i < kmax && out.size() + i < truth.size(); ++i) dr[nd++] = (truth[out.size() + i] + (wrong ? 1 : 0)) % e.S.VOCAB;
        } else {
          nd = draft_lookup(hist, kmax, dr);
        }
        int T = 1 + nd;
        int* ti = (int*)e.tok_in.contents;
        ti[0] = out.back();
        for (int i = 0; i < nd; ++i) ti[1 + i] = dr[i];
        int cur0 = e.cur;
        id<MTLCommandBuffer> cb = [e.queue commandBufferWithUnretainedReferences];
        e.encode_pass(cb, T, pos, 0, false, 0, 1, true, fl != nullptr);
        [cb commit]; gpu_wait(cb);
        gpu_s += cb.GPUEndTime - cb.GPUStartTime;
        if (cb.error) die("verify failed: %s", cb.error.localizedDescription.UTF8String);
        const int* am = (const int*)e.amax.contents + 8;
        int n = 0;
        while (n < nd && am[n] == dr[n]) ++n;
        // emitted: the accepted drafts, then the model's token after them; nothing after an EOS. Logits row i of the
        // pass produced emit[i]; dumps are indexed by the token's position in out (0 = the prefill's token)
        int emit[NTMAX + 1], ne = 0;
        for (int i = 0; i < n; ++i) emit[ne++] = dr[i];
        emit[ne++] = am[n];
        for (int i = 0; i < ne; ++i) if (is_eos(emit[i])) { ne = i + 1; break; }
        const double tnow = now_s();
        for (int i = 0; i < ne; ++i) {
          if (fl) log_top((int)out.size(), i);
          out.push_back(emit[i]); hist.push_back(emit[i]); tok_t.push_back(tnow);
        }
        const int m = n + 1;  // fed in this pass and kept: the state advances by these rows
        e.pending_commit = m;
        e.cur = (cur0 + m) % NSLOT;
        pos += m; ++steps; accepted_total += std::min(n, ne); drafted_total += nd;
      }
    }
    double td1 = now_s();
    int ndec = (int)out.size() - 1;
    fprintf(stderr, "[eryth] decode %d tokens in %.3fs: %.2f tok/s (%d passes", ndec, td1 - td0, ndec / (td1 - td0), steps);
    if (spec || mtpk) fprintf(stderr, ", drafted %d accepted %d", drafted_total, accepted_total);
    fprintf(stderr, ")\n");
    if (fl) fclose(fl);
    if (!out_path.empty()) {
      FILE* f = fopen(out_path.c_str(), "w");
      if (!f) die("--out %s: %s", out_path.c_str(), strerror(errno));
      for (size_t i = 0; i < out.size(); ++i) fprintf(f, "%d\n", out[i]);
      fclose(f);
    }
    // ---- result row (stdout and --results jsonl): speed, memory and, with --ref-tokens, the match vs mlx-vlm
    const int WARM = 8;  // tok_t[i] is when token i+1 was known: the warm rate leaves out intervals 0->1 .. WARM->WARM+1
    double warm_tps = 0;
    if ((int)tok_t.size() > WARM + 1) warm_tps = (tok_t.size() - 1 - WARM) / (tok_t.back() - tok_t[WARM]);
    struct rusage ru; getrusage(RUSAGE_SELF, &ru);
    char host[256] = {0}; gethostname(host, sizeof(host) - 1);
    char ts[64]; time_t now_t = time(nullptr); strftime(ts, sizeof(ts), "%Y-%m-%dT%H:%M:%S%z", localtime(&now_t));
    char run_id[96]; snprintf(run_id, sizeof(run_id), "eryth-%ld-%d", (long)now_t, (int)getpid());
    int matched = -1;
    if (!ref_tokens.empty()) {
      std::vector<int> r = read_ids(ref_tokens, e.S.VOCAB);
      matched = 0;
      while (matched < (int)std::min(r.size(), out.size()) && r[matched] == out[matched]) ++matched;
    }
    std::string ids_base = ids_path.substr(ids_path.find_last_of('/') + 1);
    char row[16384];  // strings below are JSON-escaped (jstr); the row must fit
    int rn = snprintf(row, sizeof(row),
             "{\"run_id\": \"%s\", \"ts\": \"%s\", \"kind\": \"eryth\", \"machine\": %s, \"gpu\": %s, "
             "\"bits\": %d, \"nsg\": %d, \"ids\": %s, \"tag\": %s, \"spec\": %d, \"prompt\": %zu, \"gen\": %d, "
             "\"prefill_s\": %.4f, \"prefill_tps\": %.2f, \"decode_s\": %.4f, \"decode_tps\": %.3f, "
             "\"decode_tps_after_warmup\": %.3f, \"warm_skip_intervals\": %d, \"ms_per_token\": %.3f, \"gpu_ms_per_token\": %.3f, "
             "\"encode_ms_per_token\": %.3f, \"passes\": %d, \"dispatches_per_pass\": %.1f, \"drafted\": %d, "
             "\"accepted\": %d, \"peak_rss_gb\": %.2f, \"gpu_alloc_gb\": %.2f, \"tokens_matched_vs_ref\": %d, "
             "\"ref_tokens\": %s, \"prefill_path\": \"%s\", \"cmax\": %d, \"ctx\": %d, \"warmup\": %d, \"kv_bits\": %d, \"bk_bits\": %d, \"nax\": %s, \"gpu_arch\": %s}",
             run_id, ts, jstr(host).c_str(), jstr(e.dev.name.UTF8String).c_str(), e.bits, e.nsg, jstr(ids_base).c_str(), jstr(tag).c_str(), spec, prompt.size(), ndec,
             t1 - t0, prompt.size() / (t1 - t0), td1 - td0, ndec / (td1 - td0), warm_tps, WARM + 1,
             ndec ? 1e3 * (td1 - td0) / ndec : 0.0, ndec ? 1e3 * gpu_s / ndec : 0.0,
             ndec ? 1e3 * (e.enc_s - enc0) / ndec : 0.0, steps, steps ? double(e.ndisp - disp0) / steps : 0.0,
             drafted_total, accepted_total, ru.ru_maxrss / 1e9, e.dev.currentAllocatedSize / 1e9, matched,
             jstr(ref_tokens).c_str(), prefill_path.c_str(), e.CMAX, e.maxctx, warmup, e.kvbits, e.bk8 ? 8 : 16,
             e.nax ? "true" : "false", jstr(e.gpu_arch).c_str());
    if (rn < 0 || rn >= (int)sizeof(row)) die("result row too long (%d bytes)", rn);
    std::string srow = row;
    {  // the launch geometry this run used and the tune profile it came from (tools/autotune.py)
      auto ev = [](const char* k) { const char* v = getenv(k); return std::string(v ? v : ""); };
      char kb[512];
      snprintf(kb, sizeof(kb), ", \"tune\": %s, \"knobs\": {\"nsg\": %d, \"gusg\": %d, \"gur\": %d, \"mdsg\": %d, \"hsplit\": %d, \"dx\": %d, "
               "\"ks\": %d, \"cmax\": %d, \"pmin\": %d, \"qbk\": %d, \"nbk\": %d, \"bm32\": %s, \"nosplitk\": %s, \"bmg64\": %s, "
               "\"spin\": %s, \"maxtg\": %s}}",
               jstr(g_tune).c_str(), e.nsg, e.gusg, e.gur, e.mdsg, e.hsplit, e.dx, e.kspl, e.CMAX, e.PMIN, e.qbk, e.nbk,
               jstr(ev("QW_BM32")).c_str(), jstr(ev("QW_NOSPLITK")).c_str(), jstr(ev("QW_BMG64")).c_str(),
               jstr(ev("QW_SPIN")).c_str(), jstr(ev("QW_MAXTG")).c_str());
      srow = srow.substr(0, srow.size() - 1) + kb;
      srow.insert(srow.size() - 2, ", \"sg_prefill\": " + jstr(e.sg_knobs()));  // prefill_sg.inc
    }
    if (mtpk > 0 || e.df_k > 0) {  // MTP / DFlash: acceptance by draft position, GPU time per round (draft, verify by size)
      const Engine::GenStats& g = e.gs;
      const int kk = std::min(mtpk > 0 ? mtpk : e.df_k, NTMAX - 1);
      int rounds = 0;
      for (int k = 1; k <= NTMAX; ++k) rounds += g.verify_n[k];
      std::string da = "[", aa = "[", vn = "[", vm = "[";
      for (int k = 0; k < kk; ++k) {
        if (k) { da += ", "; aa += ", "; }
        da += std::to_string(g.drafted_at[k]); aa += std::to_string(g.accepted_at[k]);
      }
      for (int k = 1; k <= kk + 1; ++k) {
        if (k > 1) { vn += ", "; vm += ", "; }
        char b[32]; snprintf(b, sizeof(b), "%.3f", g.verify_n[k] ? 1e3 * g.gpu_verify_at[k] / g.verify_n[k] : 0.0);
        vn += std::to_string(g.verify_n[k]); vm += b;
      }
      char b2[4096];
      snprintf(b2, sizeof(b2), ", \"mtp\": %d, \"mtp_weights\": %s, \"rounds\": %d, \"tokens_per_round\": %.3f, "
               "\"drafted_at\": %s], \"accepted_at\": %s], \"verify_passes_by_nt\": %s], \"gpu_ms_verify_by_nt\": %s], "
               "\"gpu_ms_draft_per_round\": %.3f, \"gpu_ms_verify_per_round\": %.3f, \"mtp_wrong\": %d}",
               mtpk, jstr(mtpw.substr(mtpw.find_last_of('/') + 1)).c_str(), rounds, rounds ? (double)ndec / rounds : 0.0,
               da.c_str(), aa.c_str(), vn.c_str(), vm.c_str(), rounds ? 1e3 * g.gpu_draft_s / rounds : 0.0,
               rounds ? 1e3 * g.gpu_verify_s / rounds : 0.0, e.mtp_wrong);
      srow = srow.substr(0, srow.size() - 1) + b2;
      if (e.df_k == 0) {  // MTP drafts: given (explicit) or chosen by the draft rule
        srow = srow.substr(0, srow.size() - 1) + ", \"draft_choice\": \"" + draft_choice + "\"}";
      }
      if (e.df_k > 0) {
        char b3[1024];
        snprintf(b3, sizeof(b3), ", \"dflash\": %d, \"dflash_drafter\": %s, \"dflash_tapmode\": %d, \"dflash_wrong\": %d, "
                 "\"dflash_adaptive\": %d, \"dflash_split\": %d, \"dflash_vocab\": %d, \"dflash_selector\": %d, \"dflash_bits\": %d, "
                 "\"dflash_auto\": %d, \"dflash_mtp_rounds\": %d, \"dflash_auto_pick\": \"%s\", "
                 "\"dflash_auto_rate\": [%.4f, %.4f], \"dflash_auto_probe\": %d, \"draft_choice\": \"%s\"}",
                 e.df_k, jstr(dfdir.substr(dfdir.find_last_of('/') + 1)).c_str(), e.df_tapmode, e.df_wrong, e.df_adapt,
                 e.df_wrong || e.df_split, std::min(e.df_vocab, e.S.VOCAB), (int)(e.df_has_sel && e.df_sel), e.df_bits,
                 e.df_auto, e.df_mtp_rounds, e.df_auto_pick == 2 ? "mtp" : e.df_auto_pick == 1 ? "dflash" : "none",
                 e.df_auto_rate[0], e.df_auto_rate[1], e.df_autop, draft_choice);
        srow = srow.substr(0, srow.size() - 1) + b3;
      }
    } else if (!strcmp(draft_choice, "rule-plain")) {  // a drafter was found but the rule decodes plainly
      srow = srow.substr(0, srow.size() - 1) + ", \"draft_choice\": \"rule-plain\"}";
    }
    {  // fast mode knobs (docs/design.md, fast exact mode); all off/zero on the exact path
      char bf[768];
      snprintf(bf, sizeof(bf), ", \"fast\": %d, \"fast_verify\": %d, \"fast_accept\": %.9g, \"fast_relaxed\": %d, \"fast_slope\": %.3f, "
               "\"fast_guard\": %.4f, \"fast_guarded\": %d, \"rsplit\": %d, \"puniq\": %d, \"ecap\": %d, \"fast_head\": %d, "
               "\"fast_exact\": %d, \"fh_delta\": %.3f, \"fh_rows\": %u, \"fh_cand_mean\": %.2f, \"fh_cand_max\": %u, \"fh_overflow\": %u, \"fh_build_s\": %.2f, \"mvh\": %d, "
               "\"pld\": %d, \"pld_k\": %d, \"pld_rounds\": %d, \"pld_drafted\": %d, \"pld_accepted\": %d}",
               fast, e.fast_vp, e.fast_margin, e.fast_relaxed, e.fast_slope, e.fast_guard, e.fast_guarded, e.rsplit, e.puniq, e.ecap,
               e.fhead, fastx, e.fhead == 1 ? e.fh_delta : 0.0, e.fhStats ? ((uint32_t*)e.fhStats.contents)[0] : 0u,
               e.fhStats && ((uint32_t*)e.fhStats.contents)[0] ? (double)((uint32_t*)e.fhStats.contents)[1] / ((uint32_t*)e.fhStats.contents)[0] : 0.0,
               e.fhStats ? ((uint32_t*)e.fhStats.contents)[3] : 0u,
               e.fhStats ? ((uint32_t*)e.fhStats.contents)[2] : 0u, e.fh_build_s, e.mvh,
               e.pld_n, e.pld_n ? e.pld_k : 0, e.pld_rounds, e.pld_drafted, e.pld_accepted);
      srow = srow.substr(0, srow.size() - 1) + bf;
      srow = srow.substr(0, srow.size() - 1) + ", \"preset\": " + jstr(ps.name) + ", \"settings\": " + preset_json(ps, e.maxctx) + "}";
    }
    printf("%s\n", srow.c_str());
    if (!results_path.empty() && results_path != "-") {  // the row goes to a file only when one is named
      FILE* rf = fopen(results_path.c_str(), "a");
      if (rf) { fprintf(rf, "%s\n", srow.c_str()); fclose(rf); }
      else fprintf(stderr, "[eryth] cannot append to %s\n", results_path.c_str());
    }
    return 0;
  }
}
