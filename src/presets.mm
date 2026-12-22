// Presets: the rules, the files they look at, and `eryth presets` (presets.h has the types and what main and serve call).
#include "cli.h"
#include "engine.h"
#include "presets.h"
#include <cmath>

static const char* const PRESETS[] = {"fastest", "balanced", "fast-lossy", "max-context", "exact"};
static const double FAST_LOSSY_ACCEPT = 2.0;  // fast-lossy's --fast-accept (docs/presets.md "fast-lossy")
static const int NATIVE_CTX = 1048576;
static const double CTX_RESERVE = 4.0e9;  // as Engine::init's ctx auto: activations, snapshots, logits

static std::string fmt_int(long v) {
  std::string s = std::to_string(v);
  for (int i = (int)s.size() - 3; i > 0; i -= 3) s.insert(i, ",");
  return s;
}
static std::string jnum(double v) {
  char t[32];
  const int n = snprintf(t, sizeof(t), "%.9g", v);
  if (n < 0 || n >= (int)sizeof(t)) die("jnum: %g does not fit", v);
  return t;
}
static std::string fmt_gb(double b) { char t[32]; snprintf(t, sizeof(t), "%.1f GB", b / 1e9); return t; }

// the context Engine::init's ctx auto picks: KV bytes per token as Engine::kv_bytes_per_token (w's attention layers,
// plus the MTP block's when that head is loaded)
static long preset_ctx_fit(const PresetWeights& w, double ws, double weights, int kv, bool mtp) {
  const double krow = kv == 8 ? w.hd + w.hd / 16 : w.hd * 2, bk = kv == 8 ? w.ihd + w.ihd / 16 : w.ihd * 2;
  const double per = (w.natt + (mtp ? 1 : 0)) * (4 * krow + w.ihd * 2 + bk / w.cr) + NTMAX * 4 + 8;
  return (long)((ws - weights - CTX_RESERVE) / per);
}

// fast-lossy's measured decode speed over balanced on this kind of Mac (docs/presets.md "fast-lossy, measured")
static std::string fast_lossy_gain(const Preset& p, bool timed, bool m5) {
  if (p.accept != FAST_LOSSY_ACCEPT) return "not measured at this margin";
  if (p.draft == "dflash" && p.df_adapt == 0) return "not measured with DFlash at a fixed width";
  if (!timed) return "gain not measured with these weights, drafts, KV width and GPU kernels";
  return m5 ? "over balanced on M5 Max: +7.6% at 2K, +14.7% at 16K; not measured beyond 16K"
            : "over balanced on M4 Max and M4 Pro: +7.4-7.7% at 2K, +13.3-13.4% at 16K; not measured beyond 16K";
}
static Preset preset_resolve(const PresetHost& h, const PresetWeights& w, const PresetReq& r0) {
  Preset p;
  p.name = r0.preset;
  if (p.name.empty()) { const char* e = getenv("QW_PRESET"); p.name = e && *e ? e : "balanced"; }
  const bool none = p.name == "none";
  if (!none && std::find(std::begin(PRESETS), std::end(PRESETS), p.name) == std::end(PRESETS))
    die("--preset %s: use fastest, balanced, fast-lossy, max-context, exact, or none (the engine without presets)", p.name.c_str());
  auto over = [&](const char* f) { if (!none) p.overrides.push_back(f); };
  PresetReq r = r0;
  // --exact-plain: the exact preset when none is named, else no drafter (none loaded, as without presets)
  if (r.plain && r0.preset.empty() && !getenv("QW_PRESET")) p.name = "exact";
  else if (r.plain && !none) { if (r.mtpw.empty()) r.mtpw = "off"; if (r.dfdir.empty()) r.dfdir = "off"; over("--exact-plain"); }
  const bool maxctx = p.name == "max-context", exact = p.name == "exact";
  p.found = !w.mtp.empty() || w.mtp_builtin || !w.df.empty();
  p.mtp_builtin = w.mtp_builtin;

  // ---- KV width
  p.kv = maxctx ? 8 : 16;
  p.why_kv = maxctx ? "8-bit KV: 13,780 instead of 23,680 bytes per token (about the spread of two 16-bit runs, KL 0.02-0.04)"
                    : "16-bit KV: the reference arithmetic; 8-bit did not decode faster with drafts (M5 Max, 2K)";
  if (r.kv >= 0) { p.kv = r.kv; p.why_kv = "--kv"; over("--kv"); }

  // ---- drafter
  const std::string mtpw = r.mtpw == "off" ? "" : !r.mtpw.empty() ? r.mtpw : w.mtp;
  const std::string dfdir = r.dfdir == "off" ? "" : !r.dfdir.empty() ? r.dfdir : w.df;
  const bool have_mtp = r.mtpw != "off" && (!mtpw.empty() || w.mtp_builtin), have_df = !dfdir.empty();
  const bool m5 = h.nax && !r.nonax;
  const bool flags = r.spec >= 0 || r.mtp >= 0 || r.df >= 0 || r.draft_auto || r.draft_test ||
                     (!r.mtpw.empty() && r.mtpw != "off") || (!r.dfdir.empty() && r.dfdir != "off");
  if (r0.mtpw == "off") over("--mtp-weights off");
  if (r0.dfdir == "off") over("--dflash off");
  // the measured rule (README "Presets"): which of the available drafters pays at this width on this chip
  auto rule = [&](bool mtp, bool df) {
    if (w.bits >= 8 && df) {
      p.draft = "dflash"; p.k = 3;
      p.why_draft = "8-bit: DFlash, up to 3 drafts, width adapts (M5 Max 2K: 128-199 vs 123 tok/s plain)";
    } else if (mtp) {
      p.draft = "mtp"; p.k = w.bits < 8 && m5 ? 2 : 1;
      p.why_draft = w.bits >= 8 ? "8-bit without a DFlash drafter: MTP head, 1 draft (M5 Max: 135 vs 120 tok/s plain)"
                    : m5 ? "4-bit on M5: MTP head, chain of 2 (M5 Max 2K: 207-229 vs 188 tok/s plain)"
                         : "4-bit: MTP head, 1 draft (M4 Pro 2K: 115-118 vs 98 tok/s plain; a chain of 2: 106-112)";
    } else if (df && m5) {
      p.draft = "dflash"; p.k = 3;
      p.why_draft = "4-bit on M5 without an MTP head: DFlash (M5 Max 2K: 196-205 vs 188 tok/s plain)";
    } else if (df) {
      p.why_draft = "plain decode: at 4 bits DFlash is slower than plain before M5 (M4 Max 2K: 150 vs 165 tok/s), and there is no MTP head";
    } else {
      p.why_draft = "plain decode: no drafter weights found (`eryth drafters --model DIR` makes them)";
    }
  };
  if (none) {                       // raw flags; main() and serve_main() do the rest
    p.mtpw = r.mtpw == "off" ? "" : r.mtpw; p.dfdir = r.dfdir == "off" ? "" : r.dfdir;
    p.why_draft = "the engine's own rule (no preset)";
  } else if (r.diag) {
    p.why_draft = "plain decode: diagnostic run";
    if (flags) { p.mtpw = r.mtpw == "off" ? "" : r.mtpw; p.dfdir = r.dfdir == "off" ? "" : r.dfdir; }
  } else if (flags) {               // the command line chose the drafter: find its weights, nothing more
    over("drafter flags");
    p.why_draft = "set on the command line";
    if (r.spec > 0) { p.draft = "lookup"; p.k = r.spec; }
    else if (r.draft_test || r.spec == 0) ;
    else if (r.draft_auto) { p.draft = "auto"; p.k = r.df >= 0 ? r.df : 3; p.mtpw = mtpw; p.dfdir = dfdir; }
    else if (r.mtp > 0) { p.draft = "mtp"; p.k = r.mtp; p.mtpw = mtpw; p.dfdir = r.dfdir == "off" ? "" : r.dfdir; }
    else if (r.df > 0) { p.draft = "dflash"; p.k = r.df; p.dfdir = dfdir; p.mtpw = r.mtpw == "off" ? "" : r.mtpw; }
    else if (r.mtp == 0 && r.df < 0 && r.dfdir.empty()) { p.mtpw = r.mtpw == "off" ? "" : r.mtpw; }  // --mtp 0: plain
    else if (r.df == 0 && r.mtpw.empty()) ;                                                        // --df 0: plain
    else {                          // weights given, no width: the rule among those given
      const bool gm = r.mtp != 0 && !r.mtpw.empty() && r.mtpw != "off", gd = r.df != 0 && !r.dfdir.empty() && r.dfdir != "off";
      p.mtpw = gm ? r.mtpw : ""; p.dfdir = gd ? r.dfdir : "";
      rule(gm, gd);
      if (p.draft == "none" && gd) { p.draft = "dflash"; p.k = 3; }
      p.why_draft = "weights set on the command line" + (p.draft == "none" ? std::string() : "; " + p.why_draft);
    }
  } else if (exact) {
    p.why_draft = "no speculation: one decode pass per token";
  } else {
    rule(have_mtp, have_df);
    if (maxctx && p.draft != "none") {  // drafters only where they do not cost context
      const double wb = w.bytes + (p.draft == "mtp" && !w.mtp_builtin ? w.mtp_bytes : 0) + (p.draft == "dflash" ? w.df_bytes : 0);
      if (preset_ctx_fit(w, h.ws, wb, p.kv, p.draft == "mtp" || w.mtp_builtin) < NATIVE_CTX) {
        p.draft = "none"; p.k = 0;
        p.why_draft = "plain decode: a drafter would take memory from the context";
      } else p.why_draft += "; the native context fits next to it";
    }
    if (p.draft == "mtp") p.mtpw = mtpw;
    if (p.draft == "dflash") p.dfdir = dfdir;
    if (p.draft == "dflash" && r.serve && have_mtp) {  // DFlash drafts greedy requests only; sampled ones use MTP
      const bool room = preset_ctx_fit(w, h.ws, w.bytes + w.df_bytes + (w.mtp_builtin ? 0 : w.mtp_bytes), p.kv, true) >= NATIVE_CTX;
      if (!maxctx || room) p.mtpw = mtpw;
    }
  }
  if (!none && r.serve && (p.draft == "mtp" || p.draft == "dflash") && (!p.mtpw.empty() || w.mtp_builtin))
    p.mtp_sampled = r.mtp > 0 ? r.mtp : 1;

  // ---- kernels: row split and the parallel expert list (engine defaults) change no arithmetic. Every preset but
  // exact runs fast exact decoding (eryth's default since 0.2.2, --fast-exact); fastest is where a new exact lever
  // goes first, so today it equals balanced. fast-lossy is balanced plus relaxed acceptance, the one lossy lever that
  // measured faster with drafts (docs/presets.md); fast math and the approximate head were not (with drafts).
  p.fast_exact = p.name == "exact" ? false : !r.plain;
  p.why_kernels = exact ? "--exact-plain: one decode pass per token, engine defaults"
                : p.name == "fastest" ? "fast exact decoding: every lever that keeps plain greedy output (today: balanced's)"
                : "fast exact decoding: row split and parallel expert list, same arithmetic per token, cheaper verify passes";
  // fast-lossy sets its margin only where it was timed: 4-bit weights, 16-bit KV and the MTP head at the chain length
  // balanced uses on this chip, with tensor ops where the GPU has them. Elsewhere (8 bits, DFlash, prompt lookup, an M5
  // without tensor ops, nothing that drafts) it decodes as balanced does; --fast-accept still sets a margin there.
  const bool head = !p.mtpw.empty() || w.mtp_builtin, nax_off = h.nax_off || (h.nax && r.nonax);  // M5 without tensor ops
  const bool timed = w.bits == 4 && p.kv == 16 && p.draft == "mtp" && head && !nax_off && p.k == (m5 ? 2 : 1);
  p.accept = p.name == "fast-lossy" && timed ? FAST_LOSSY_ACCEPT : 0;
  if (r.accept >= 0) { p.accept = r.accept; p.accept_any = true; over("--fast-accept"); }
  // lossy only where a greedy pass drafts: the CLI's drafter (main() reports again once raw flags have picked one),
  // and in serve every greedy request (a request may ask for prompt lookup, MTP or DFlash drafts itself)
  p.lossy = p.accept > 0 && (r.serve || p.draft != "none");
  // A margin keeps a near-miss only if it was drafted, so the drafts offered decide the output. DFlash's adaptive
  // width picks how many from GPU timing and --draft auto picks the drafter from it (engine_gen.mm): with a margin, a
  // temperature-0 request would give different text from run to run (M5 Max 8-bit 16K, adaptive width: 2 of 3 streams
  // the same, repeats_same_stream in docs/bench/fast-lossy-2026-12-18.jsonl). So with a margin DFlash drafts its full
  // width every round (QW_DFADAPT wins), and auto is refused. Snapshots keep the drafter's context (rec_layout), so
  // a restored state drafts as the state it was taken from.
  if (r.df_adapt >= 0) { p.df_adapt = r.df_adapt; over("QW_DFADAPT"); }
  else if (p.accept > 0) p.df_adapt = 0;
  if (p.accept > 0 && r.draft_auto)
    die("--draft auto with relaxed acceptance (--fast-accept, fast-lossy): it picks the drafter by timing, so greedy "
        "output would change from run to run; name one (--df K or --mtp K)");
  if (p.lossy) {
    p.why_kernels += "; LOSSY: relaxed acceptance keeps a greedy draft within " + jnum(p.accept) +
                     " logits of the verify row's top token, so output leaves plain greedy decoding after a few tokens";
    if (p.draft == "dflash" && p.df_adapt == 0) {
      p.why_kernels += "; DFlash drafts its full width every round, so GPU timing does not pick the drafts";
      p.why_draft += "; with a margin the width is fixed";
    }
    p.why_kernels += "; " + fast_lossy_gain(p, timed, m5);
  }
  if (p.name == "fast-lossy" && !timed && r.accept < 0)
    p.why_kernels += p.draft == "none" ? "; no margin here: nothing drafts"
                                       : "; no margin here: fast-lossy is timed only at 4 bits with 16-bit KV and the MTP "
                                         "head at its default chain length, on M5 and later with tensor ops" +
                                             std::string(nax_off ? ", which are off here" : "") + " (--fast-accept 2 sets one anyway)";
  if (r.rsplit >= 0) { p.rsplit = r.rsplit; over("--fast-rsplit"); }
  if (r.puniq >= 0) { p.puniq = r.puniq; over("--fast-puniq"); }

  // ---- context
  const bool lmtp = !p.mtpw.empty() || w.mtp_builtin;
  p.weights = w.bytes + (!p.mtpw.empty() ? w.mtp_bytes : 0) + (!p.dfdir.empty() ? w.df_bytes : 0);
  const long fit = preset_ctx_fit(w, h.ws, p.weights, p.kv, lmtp);
  p.ctx = none && !r.serve ? 32768 : 0;
  if (r.ctx > 0) { p.ctx = r.ctx; over("--ctx"); }
  else if (r.ctx == 0) p.ctx = 0;
  p.ctx_est = p.ctx > 0 ? p.ctx : (int)(std::max(4096L, std::min((long)NATIVE_CTX, fit)) / 1024 * 1024);
  if (p.ctx > 0) p.why_ctx = r.ctx > 0 ? "--ctx" : "raw default";
  else if (w.bytes > 0 && h.ws < p.weights + CTX_RESERVE)
    p.fits = false, p.why_ctx = "the weights (" + fmt_gb(p.weights) + ") do not fit the GPU working set (" + fmt_gb(h.ws) + ") with room to run";
  else if (fit >= NATIVE_CTX) p.why_ctx = "the model's native 1M context fits";
  else
    p.why_ctx = "capped by memory: working set " + fmt_gb(h.ws) + " - weights " + fmt_gb(p.weights) + " - reserve " +
                fmt_gb(CTX_RESERVE) + ", " + (p.kv == 8 ? "8" : "16") + "-bit KV";
  return p;
}

// ------------------------------------------------------------------ this Mac and its files
// tensor ops: the test Engine::init makes, from the GPU's generation, the macOS version (os: 26.2 or later) and QW_NAX
static void host_nax(PresetHost& h, bool os, const char* env) {
  const std::string& a = h.arch;
  const size_t n = a.size();
  const bool gpu = n >= 3 && isdigit(a[n - 3]) && isdigit(a[n - 2]) &&
                   (a[n - 3] - '0') * 10 + (a[n - 2] - '0') >= (a[n - 1] == 'p' ? 18 : 17);
  h.nax = env ? atoi(env) == 1 : gpu && os;
  h.nax_off = gpu && !h.nax;
}
static PresetHost preset_host() {
  PresetHost h;
  const Chip c = chip_info();
  h.name = c.name; h.arch = c.arch; h.os = c.os; h.cores = c.cores;
  bool os = false;
  if (@available(macOS 26.2, *)) os = true;
  host_nax(h, os, getenv("QW_NAX"));
  h.ram = (double)[NSProcessInfo processInfo].physicalMemory;
  h.ws = (double)MTLCreateSystemDefaultDevice().recommendedMaxWorkingSetSize;
  return h;
}
// model and drafter files are read only when they are regular files (a FIFO would block, a device could be anything),
// with drafters.mm's checked readers
static bool regular_file(const std::string& path, double* bytes = nullptr) {
  struct stat sb;
  if (stat(path.c_str(), &sb) != 0 || !S_ISREG(sb.st_mode)) return false;
  if (bytes) *bytes = (double)sb.st_size;
  return true;
}
static bool read_json(const std::string& path, JV& out) { return regular_file(path) && json_obj(read_file(path), out); }
// the header of a safetensors file and the file's size; false if it is malformed or the file is cut short (an
// unfinished download)
static bool st_header_size(const std::string& path, JV& h, double& bytes) { return regular_file(path, &bytes) && st_read(path, &h); }
static std::vector<std::string> ls(const std::string& dir) {
  std::vector<std::string> v;
  if (DIR* d = opendir(dir.c_str())) {
    while (dirent* e = readdir(d)) if (e->d_name[0] != '.') v.push_back(dir + "/" + e->d_name);
    closedir(d);
  }
  std::sort(v.begin(), v.end());
  return v;
}
static bool ends_with(const std::string& s, const char* e) { const size_t n = strlen(e); return s.size() >= n && !s.compare(s.size() - n, n, e); }
// an MTP head file of this bit width (tools/mtp_extract.py notes it in the header)
static bool is_mtp_file(const std::string& f, int bits, double& bytes) {
  JV h;
  if (!ends_with(f, ".safetensors") || !st_header_size(f, h, bytes)) return false;
  const JV* m = h.get("__metadata__");
  const JV* b = m ? m->get("bits") : nullptr;
  return h.get("mtp.fc_embedding.weight") && b && b->t == JV::STR && atoi(b->s.c_str()) == bits;
}
static bool is_df_dir(const std::string& d, double& bytes) {
  JV c, h;
  return read_json(d + "/config.json", c) && c.get("dflash_config") && st_header_size(d + "/model.safetensors", h, bytes);
}
// the model dir, then ~/.cache/eryth: each directory itself and its direct subdirectories
static PresetWeights preset_weights(const std::string& model, int bits = 0) {
  PresetWeights w;
  w.model = model; w.bits = bits;
  std::vector<std::string> dirs;
  if (!model.empty()) {
    JV c;
    if (read_json(model + "/config.json", c))
      if (const JV* q = c.get("quantization"); q && q->get("bits") && q->get("bits")->t == JV::NUM) w.bits = (int)q->get("bits")->n;
    // the KV shape; a config.json that does not load keeps the defaults (Engine::init stops on it with the reason)
    if (Shape s; load_shape(model, s).empty()) {
      w.hd = s.HD; w.ihd = s.IHD; w.cr = s.CR;
      if (!s.linear.empty()) w.natt = (int)std::count(s.linear.begin(), s.linear.end(), false);
    }
    for (auto& f : ls(model)) {
      if (ends_with(f, ".safetensors")) {  // the engine loads every one of these
        JV h; double b = 0;
        if (!st_header_size(f, h, b)) continue;
        w.bytes += b;
        if (h.get("mtp.fc_embedding.weight")) w.mtp_builtin = true;
      } else dirs.push_back(f);
    }
  }
  const std::string cache = drafter_cache();  // where `eryth drafters` puts them (drafters.mm)
  dirs.push_back(cache);
  for (auto& f : ls(cache)) dirs.push_back(f);
  for (auto& d : dirs) {
    double b = 0;
    if (w.df.empty() && is_df_dir(d, b)) { w.df = d; w.df_bytes = b; }
    if (w.mtp.empty() && !w.mtp_builtin && w.bits)
      for (auto& f : ls(d)) if (is_mtp_file(f, w.bits, b)) { w.mtp = f; w.mtp_bytes = b; break; }
  }
  return w;
}
// --fast-accept M and QW_FASTACC: a finite number of logits >= 0, else a clear error (inf would make invalid JSON
// in rows, info and /props; a negative or nan margin would silently mean "not given")
double preset_accept(const char* v, const char* what) {
  char* end = nullptr;
  const double m = strtod(v, &end);
  if (end == v || *end || !std::isfinite(m) || m < 0)
    die("%s %s: the relaxed acceptance margin is a finite number of logits >= 0 (0: keep only the top token)", what, v);
  return m;
}
// QW_RSPLIT / QW_PUNIQ / QW_FASTACC / QW_DFADAPT in the environment count as explicit flags
void preset_env(PresetReq& r) {
  if (r.rsplit < 0 && getenv("QW_RSPLIT")) r.rsplit = atoi(getenv("QW_RSPLIT"));
  if (r.puniq < 0 && getenv("QW_PUNIQ")) r.puniq = atoi(getenv("QW_PUNIQ"));
  if (const char* v = getenv("QW_FASTACC"); r.accept < 0 && v && *v) r.accept = preset_accept(v, "QW_FASTACC");
  if (const char* v = getenv("QW_DFADAPT"); r.df_adapt < 0 && v && *v) r.df_adapt = atoi(v) != 0;
}
// the settings main() and serve_main() both give the engine from the preset
void preset_apply(Engine& e, const Preset& p) {
  e.fast_margin = p.accept;                      // greedy passes only; fast-lossy: 2 (LOSSY), every other preset 0
  e.margin_mtp = p.accept > 0;                   // which drafters a request can use with it (Preset::margin)
  e.margin_df = p.margin(0) > 0;
  if (p.df_adapt >= 0) e.df_adapt = p.df_adapt;  // fixed DFlash width with a margin (preset_resolve)
}
Preset preset_for(const std::string& model, const PresetReq& r) {
  PresetWeights w = preset_weights(model);
  // weights named on the command line count with their own size
  double b = 0; JV h;
  if (!r.mtpw.empty() && r.mtpw != "off" && st_header_size(r.mtpw, h, b)) w.mtp_bytes = b;
  if (!r.dfdir.empty() && r.dfdir != "off" && st_header_size(r.dfdir + "/model.safetensors", h, b)) w.df_bytes = b;
  return preset_resolve(preset_host(), w, r);
}

// ------------------------------------------------------------------ reporting
static std::string base_name(std::string p) {
  while (p.size() > 1 && p.back() == '/') p.pop_back();
  return p.substr(p.find_last_of('/') + 1);
}
static std::string preset_draft_text(const Preset& p) {
  if (p.draft == "none") return "none";
  const std::string n = std::to_string(p.k) + (p.k == 1 ? " token" : " tokens");
  return p.draft == "mtp" ? "MTP head, " + n + " per pass" : p.draft == "dflash" ? (p.df_adapt == 0 ? "DFlash, " + n + " per pass (fixed)" : "DFlash, up to " + n + " per pass, adaptive")
       : p.draft == "auto" ? "DFlash or MTP, chosen by probing" : "prompt lookup, up to " + n;
}
// what greedy output is, against plain greedy decoding: `eryth presets`, the startup log
std::string preset_output_text(const Preset& p) {
  if (p.lossy)
    return "greedy output LOSSY: may differ from plain greedy decoding (" +
           (p.accept > 0 ? "relaxed acceptance " + jnum(p.accept) : std::string("a lossy --fast-* flag")) + ")";
  return p.exact() ? "greedy output = plain greedy decoding" : "greedy output = plain greedy decoding with 8-bit KV";
}
// the resolved settings as one JSON object: result rows, serve `info`, the server's /props. ctx: the engine's real one
std::string preset_json(const Preset& p, int ctx) {
  auto q = [](const std::string& s) { return s.empty() ? std::string("null") : jstr(s); };
  std::string o = "[";
  for (size_t i = 0; i < p.overrides.size(); ++i) o += (i ? ", " : "") + jstr(p.overrides[i]);
  return "{\"kv_bits\": " + std::to_string(p.kv) + ", \"ctx\": " + std::to_string(ctx) + ", \"ctx_auto\": " + (p.ctx == 0 ? "true" : "false") +
         ", \"draft\": " + jstr(p.draft) + ", \"draft_max\": " + std::to_string(p.k) + ", \"draft_sampled_mtp\": " + std::to_string(p.mtp_sampled) +
         ", \"mtp_weights\": " + q(p.mtpw.empty() ? "" : base_name(p.mtpw)) + ", \"dflash\": " + q(p.dfdir.empty() ? "" : base_name(p.dfdir)) +
         ", \"rsplit\": " + std::to_string(p.rsplit) + ", \"puniq\": " + std::to_string(p.puniq) + ", \"fast_exact\": " + (p.fast_exact ? "true" : "false") +
         ", \"fast_accept\": " + jnum(p.accept) + ", \"dflash_adaptive\": " + (p.df_adapt != 0 ? "true" : "false") +
         ", \"lossy\": " + (p.lossy ? "true" : "false") +
         ", \"exact\": " + (p.exact() ? "true" : "false") + ", \"fits\": " + (p.fits ? "true" : "false") +
         ", \"overrides\": " + o + "], \"why\": {\"draft\": " + jstr(p.why_draft) + ", \"kv\": " + jstr(p.why_kv) + ", \"ctx\": " + jstr(p.why_ctx) +
         ", \"kernels\": " + jstr(p.why_kernels) + "}}";
}
void preset_log(const Preset& p, int ctx) {
  if (!p.on()) { fprintf(stderr, "[eryth] preset none: the engine's own defaults, ctx %d, kv %d-bit\n", ctx, p.kv); return; }
  std::string o;
  for (auto& x : p.overrides) o += (o.empty() ? "; overridden by " : ", ") + x;
  fprintf(stderr, "[eryth] preset %s: drafts %s; kv %d-bit; ctx %s%s; %s%s\n", p.name.c_str(),
          preset_draft_text(p).c_str(), p.kv, fmt_int(ctx).c_str(), p.fast_exact ? "; fast exact" : "", preset_output_text(p).c_str(), o.c_str());
  fprintf(stderr, "[eryth]   drafts: %s\n[eryth]   ctx: %s\n", p.why_draft.c_str(), p.why_ctx.c_str());
}

// `eryth presets [--model DIR] [--json]`: what each preset resolves to on this Mac, and why. Loads no weights.
int presets_main(int argc, char** argv) {
  std::string model; bool json = false;
  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--model" && i + 1 < argc) model = argv[++i];
    else if (a == "--json") json = true;
    else die("usage: eryth presets [--model DIR] [--json]");
  }
  const PresetHost h = preset_host();
  std::vector<PresetWeights> ws;
  if (!model.empty()) {
    ws.push_back(preset_weights(model));
    if (ws[0].bytes == 0) die("no safetensors in %s", model.c_str());
  } else {  // no model named: both published widths, at the size of their mlx-community snapshots
    ws.push_back(preset_weights("", 4)); ws[0].model = "Qwen4-35B-A3B, MLX 4-bit"; ws[0].bytes = 32.155e9;
    ws.push_back(preset_weights("", 8)); ws[1].model = "Qwen4-35B-A3B, MLX 8-bit"; ws[1].bytes = 59.893e9;
  }
  std::string js;
  if (!json)
    printf("%s, %d GPU cores, %.0f GB RAM, GPU working set %s, macOS %s\n", h.name.c_str(), h.cores, h.ram / (1u << 30),
           fmt_gb(h.ws).c_str(), h.os.c_str());
  for (auto& w : ws) {
    if (!json) {
      printf("\n%s (%d-bit, %s)\n", model.empty() ? w.model.c_str() : base_name(w.model).c_str(), w.bits, fmt_gb(w.bytes).c_str());
      printf("  MTP head:       %s\n", w.mtp_builtin ? "in the model files" : w.mtp.empty() ? "not found (eryth drafters --model DIR)" : w.mtp.c_str());
      printf("  DFlash drafter: %s\n", w.df.empty() ? "not found (eryth drafters --model DIR --with-dflash)" : w.df.c_str());
      PresetReq r0; r0.preset = "exact";
      if (const Preset p0 = preset_resolve(h, w, r0); !p0.fits) printf("  does not fit this Mac: %s\n", p0.why_ctx.c_str());
    }
    js += std::string(js.empty() ? "" : ", ") + "{\"model\": " + jstr(base_name(w.model)) + ", \"bits\": " + std::to_string(w.bits) +
          ", \"mtp_found\": " + (w.mtp_builtin || !w.mtp.empty() ? "true" : "false") + ", \"dflash_found\": " + (w.df.empty() ? "false" : "true") +
          ", \"presets\": {";
    for (size_t i = 0; i < std::size(PRESETS); ++i) {
      PresetReq r; r.preset = PRESETS[i];
      const Preset p = preset_resolve(h, w, r);
      js += std::string(i ? ", " : "") + jstr(p.name) + ": " + preset_json(p, p.ctx_est);
      if (json || !p.fits) continue;
      printf("\n  %s%s\n", p.name.c_str(), p.name == "balanced" ? " (default)"
                                         : p.name == "fastest" ? " (balanced plus any new exact lever; the same today)"
                                         : p.name == "fast-lossy" ? (p.lossy ? " (LOSSY, opt-in: balanced plus relaxed acceptance)"
                                                                     : " (opt-in; balanced here: no relaxed acceptance, see kernels)") : "");
      printf("    drafts   %s\n             %s\n", preset_draft_text(p).c_str(), p.why_draft.c_str());
      printf("    kv       %s\n", p.why_kv.c_str());
      printf("    context  %s tokens\n             %s\n", fmt_int(p.ctx_est).c_str(), p.why_ctx.c_str());
      printf("    kernels  %s\n", p.why_kernels.c_str());
      printf("    output   %s\n", preset_output_text(p).c_str());
    }
    js += "}}";
  }
  if (json)
    printf("{\"chip\": %s, \"gpu_cores\": %d, \"gpu_arch\": %s, \"ram_bytes\": %.0f, \"gpu_working_set_bytes\": %.0f, \"default\": \"balanced\", \"models\": [%s]}\n",
           jstr(h.name).c_str(), h.cores, jstr(h.arch).c_str(), h.ram, h.ws, js.c_str());
  else {
    const double want = std::min(h.ram - 8.0 * (1u << 30), h.ram * 0.95);
    if (h.ws < want - 1e9)
      printf("\nMore context: sudo sysctl iogpu.wired_limit_mb=%.0f (RAM minus 8 GB; until the next restart)\n", want / (1 << 20));
  }
  return 0;
}

// `eryth selftest-presets` (no GPU work, no model): the rules on the Macs they were measured on, and the overrides
int selftest_presets() {
  unsetenv("QW_PRESET"); unsetenv("QW_FASTACC"); unsetenv("QW_DFADAPT");
  int bad = 0, n = 0;
  auto ok = [&](const char* what, bool c) { ++n; if (!c) { ++bad; printf("FAIL %s\n", what); } };
  auto host = [](bool nax, double ram, double wired_mb) { PresetHost h; h.nax = nax; h.ram = ram * (1u << 30); h.ws = wired_mb * (1 << 20); return h; };
  const PresetHost m4 = host(false, 48, 40960), m5 = host(true, 128, 122880);
  PresetWeights w4; w4.bits = 4; w4.bytes = 32.155e9; w4.mtp = "/c/mtp4"; w4.mtp_bytes = 0.484e9; w4.df = "/c/df"; w4.df_bytes = 0.79e9;
  PresetWeights w8 = w4; w8.bits = 8; w8.bytes = 59.893e9; w8.mtp = "/c/mtp8"; w8.mtp_bytes = 0.913e9;
  PresetWeights b4 = w4; b4.mtp = b4.df = "";
  PresetWeights d4 = w4; d4.mtp = "";
  PresetWeights m8 = w8; m8.df = "";
  PresetWeights i4 = b4; i4.mtp_builtin = true;
  auto req = [](const char* p) { PresetReq r; r.preset = p; return r; };
  Preset p = preset_resolve(m4, w4, PresetReq());
  ok("default is balanced", p.name == "balanced");
  ok("M4 4-bit: MTP, 1 draft, only that head loaded", p.draft == "mtp" && p.k == 1 && p.mtpw == "/c/mtp4" && p.dfdir.empty());
  ok("balanced: kv16, auto ctx, levers, exact", p.kv == 16 && p.ctx == 0 && p.rsplit == 1 && p.puniq == 1 && p.exact());
  p = preset_resolve(m5, w4, req("balanced")); ok("M5 4-bit: MTP chain of 2", p.draft == "mtp" && p.k == 2);
  ok("M5 4-bit: 1M fits", p.ctx_est == NATIVE_CTX);
  p = preset_resolve(m5, w8, req("balanced")); ok("8-bit: DFlash", p.draft == "dflash" && p.k == 3 && p.dfdir == "/c/df" && p.mtpw.empty());
  p = preset_resolve(m5, m8, req("balanced")); ok("8-bit without DFlash: MTP, 1 draft", p.draft == "mtp" && p.k == 1);
  p = preset_resolve(m4, d4, req("balanced")); ok("M4 4-bit with only DFlash: plain", p.draft == "none" && p.dfdir.empty());
  p = preset_resolve(m5, d4, req("balanced")); ok("M5 4-bit with only DFlash: DFlash", p.draft == "dflash");
  p = preset_resolve(m4, b4, req("balanced")); ok("no drafters: plain", p.draft == "none" && p.exact());
  p = preset_resolve(m4, i4, req("balanced")); ok("MTP inside the model files: no extra file", p.draft == "mtp" && p.mtpw.empty() && p.mtp_builtin);
  p = preset_resolve(m4, w4, req("exact"));
  ok("exact: no drafts, no drafter loaded, kv16", p.draft == "none" && p.mtpw.empty() && p.dfdir.empty() && p.kv == 16 && !p.fast_exact && p.exact());
  ok("exact on a 48 GB M4: 285,696 tokens (as measured)", std::abs(p.ctx_est - 285696) <= 1024);
  p = preset_resolve(m4, w4, req("max-context"));
  ok("max-context on a 48 GB M4: kv8, no drafter, 490,496 tokens (as measured)", p.kv == 8 && p.draft == "none" && std::abs(p.ctx_est - 490496) <= 2048);
  ok("max-context is not marked exact", !p.exact());
  p = preset_resolve(m5, w8, req("max-context")); ok("max-context with room for 1M keeps the drafter", p.ctx_est == NATIVE_CTX && p.draft == "dflash" && p.kv == 8);
  { Preset a = preset_resolve(m5, w4, req("fastest")), b = preset_resolve(m5, w4, req("balanced"));
    ok("fastest: fast exact, exact, balanced's drafter", a.fast_exact && b.fast_exact && a.draft == b.draft && a.k == b.k && a.kv == b.kv && a.exact()); }
  { PresetReq q = req("balanced"); q.plain = true; const Preset a = preset_resolve(m5, w8, q);
    ok("--exact-plain with balanced: no drafter loaded", !a.fast_exact && a.draft == "none" && a.mtpw.empty() && a.dfdir.empty() && a.exact()); }
  { PresetReq q; q.plain = true; ok("--exact-plain alone: exact", preset_resolve(m5, w4, q).name == "exact"); }
  { PresetReq q = req("fastest"); q.nonax = true; ok("--no-nax: one MTP draft at 4 bits, as --fast-exact's rule", preset_resolve(m5, w4, q).k == 1); }
  PresetReq r = req("balanced"); r.kv = 8; r.ctx = 4096;
  p = preset_resolve(m4, w4, r); ok("--kv and --ctx win", p.kv == 8 && p.ctx == 4096 && p.overrides.size() == 2 && !p.exact());
  r = req("balanced"); r.mtp = 0; p = preset_resolve(m4, w4, r); ok("--mtp 0: plain", p.draft == "none" && p.mtpw.empty());
  r = req("balanced"); r.spec = 0; p = preset_resolve(m4, w4, r); ok("--spec 0: plain", p.draft == "none" && p.mtpw.empty());
  r = req("balanced"); r.mtp = 3; p = preset_resolve(m5, w8, r); ok("--mtp 3: MTP with the head found", p.draft == "mtp" && p.k == 3 && p.mtpw == "/c/mtp8" && p.dfdir.empty());
  r = req("exact"); r.mtp = 1; p = preset_resolve(m4, w4, r); ok("--preset exact --mtp 1: MTP", p.draft == "mtp" && p.k == 1);
  r = req("balanced"); r.spec = 2; p = preset_resolve(m4, w4, r); ok("--spec 2: prompt lookup", p.draft == "lookup" && p.k == 2 && p.mtpw.empty());
  r = req("balanced"); r.dfdir = "/x"; p = preset_resolve(m4, w4, r); ok("--dflash DIR alone: DFlash", p.draft == "dflash" && p.dfdir == "/x" && p.mtpw.empty());
  r = req("balanced"); r.mtpw = "/y"; p = preset_resolve(m5, w8, r); ok("--mtp-weights FILE alone: MTP", p.draft == "mtp" && p.mtpw == "/y" && p.dfdir.empty());
  r = req("balanced"); r.dfdir = "/x"; r.mtpw = "/y"; p = preset_resolve(m5, w8, r); ok("both given, 8-bit: DFlash", p.draft == "dflash" && p.mtpw == "/y" && p.dfdir == "/x");
  r = req("balanced"); r.dfdir = "off"; p = preset_resolve(m5, w8, r); ok("--dflash off, 8-bit: MTP", p.draft == "mtp" && p.dfdir.empty());
  r = req("balanced"); r.mtpw = "off"; p = preset_resolve(m4, w4, r); ok("--mtp-weights off: plain on M4", p.draft == "none");
  r = req("balanced"); r.draft_auto = true; p = preset_resolve(m5, w8, r); ok("--draft auto: both loaded", p.draft == "auto" && !p.mtpw.empty() && !p.dfdir.empty());
  r = req("balanced"); r.diag = true; p = preset_resolve(m4, w4, r); ok("diagnostic run: plain", p.draft == "none" && p.mtpw.empty());
  r = req("balanced"); r.rsplit = 0; p = preset_resolve(m4, w4, r); ok("--fast-rsplit 0 wins", p.rsplit == 0 && p.puniq == 1);
  r = req("balanced"); r.serve = true; p = preset_resolve(m5, w8, r);
  ok("serve, 8-bit: DFlash for greedy, MTP for sampled requests", p.draft == "dflash" && p.mtpw == "/c/mtp8" && p.mtp_sampled == 1);
  r = req("exact"); r.serve = true; p = preset_resolve(m4, i4, r); ok("serve, exact: no drafts for sampled requests", p.mtp_sampled == 0);
  // the lossy preset: opt-in only, balanced's drafter plus relaxed acceptance 2, reported lossy; every other preset exact
  auto has = [](const std::string& s, const char* t) { return s.find(t) != std::string::npos; };
  for (const char* n : {"balanced", "fastest", "exact", "max-context"}) {
    p = preset_resolve(m5, w4, req(n));
    ok((std::string(n) + ": no relaxed acceptance, not lossy").c_str(),
       !p.lossy && has(preset_json(p, 4096), "\"fast_accept\": 0,") && has(preset_json(p, 4096), "\"lossy\": false"));
  }
  ok("the default (balanced) is exact", preset_resolve(m5, w4, PresetReq()).exact());
  for (const PresetHost& hh : {m4, m5}) for (const PresetWeights& ww : {w4, i4}) {
    const Preset a = preset_resolve(hh, ww, req("fast-lossy")), b = preset_resolve(hh, ww, req("balanced"));
    const std::string j = preset_json(a, 4096);
    ok("fast-lossy: balanced's drafter, kv16, relaxed acceptance 2, lossy, not exact",
       a.name == "fast-lossy" && a.draft == b.draft && a.k == b.k && a.kv == 16 && a.ctx_est == b.ctx_est && a.fast_exact &&
       a.lossy && !a.exact() && has(j, "\"fast_accept\": 2,") && has(j, "\"lossy\": true") && has(j, "\"exact\": false"));
    ok("fast-lossy: `eryth presets` and the startup log say lossy", has(preset_output_text(a), "LOSSY") && !has(preset_output_text(b), "LOSSY"));
  }
  // where balanced drafts with DFlash (8 bits; 4 bits on M5 without the MTP head), at 8 bits and where nothing drafts,
  // fast-lossy is not timed: no margin, exact, no gain quoted, said in why; --fast-accept still sets one
  const std::pair<PresetHost, PresetWeights> untimed[] = {{m4, w8}, {m5, w8}, {m4, m8}, {m5, m8}, {m5, d4}, {m4, d4}, {m4, b4}, {m5, b4}};
  for (const auto& [hh, ww] : untimed) {
    for (bool sv : {false, true}) {
      PresetReq q = req("fast-lossy"); q.serve = sv;
      PresetReq qb = req("balanced"); qb.serve = sv;
      const Preset a = preset_resolve(hh, ww, q), b = preset_resolve(hh, ww, qb);
      ok("fast-lossy with DFlash, at 8 bits or without a drafter: balanced, no margin, exact, said in why",
         a.draft == b.draft && a.k == b.k && a.accept == 0 && !a.lossy && a.exact() && a.df_adapt == -1 &&
         has(preset_json(a, 4096), "\"fast_accept\": 0,") && has(a.why_kernels, "no margin here") && !has(a.why_kernels, "%") && !has(preset_output_text(a), "LOSSY"));
      ok("fast-lossy without a margin: why names the missing drafter only where nothing drafts",
         has(a.why_kernels, "nothing drafts") == (a.draft == "none"));
    }
  }
  // drafts, chain lengths and KV widths nobody timed, chosen by flags: no margin and no gain; with --fast-accept 2 a
  // margin and still no gain
  { struct Flags { const char* name; void (*set)(PresetReq&); };
    const Flags flags[] = {{"--spec 3", [](PresetReq& q) { q.spec = 3; }}, {"--mtp 3", [](PresetReq& q) { q.mtp = 3; }},
                           {"--kv 8", [](PresetReq& q) { q.kv = 8; }}, {"--draft auto", [](PresetReq& q) { q.draft_auto = true; }},
                           {"--mtp 0", [](PresetReq& q) { q.mtp = 0; }}, {"--df 3", [](PresetReq& q) { q.df = 3; }}};
    for (const PresetHost& hh : {m4, m5}) for (const Flags& f : flags) for (bool sv : {false, true}) {
      PresetReq q = req("fast-lossy"); q.serve = sv; f.set(q);
      p = preset_resolve(hh, w4, q);
      ok((std::string("fast-lossy ") + f.name + ": no margin, no gain quoted").c_str(),
         p.accept == 0 && !p.lossy && has(p.why_kernels, "no margin here") && !has(p.why_kernels, "%"));
      if (q.draft_auto) continue;  // refused with a margin
      q.accept = 2; p = preset_resolve(hh, w4, q);
      ok((std::string("fast-lossy --fast-accept 2 ") + f.name + ": a margin, no gain quoted").c_str(),
         p.accept == 2 && !has(p.why_kernels, "%") && !has(p.why_kernels, "no margin here"));
    } }
  // serve sets the margin per request: the preset's only for the drafts it was timed with, --fast-accept's for every one
  { PresetReq q = req("fast-lossy"); q.serve = true;
    const Preset a = preset_resolve(m5, w4, q), b = preset_resolve(m4, w4, q);
    q.accept = 1.5; const Preset c = preset_resolve(m4, w4, q);
    ok("the preset's margin: only its own MTP chain length", a.margin(2) == 2 && a.margin(1) == 0 && a.margin(3) == 0 &&
       a.margin(0) == 0 && b.margin(1) == 2 && b.margin(2) == 0);
    ok("--fast-accept: every request", c.margin(0) == 1.5 && c.margin(1) == 1.5 && c.margin(3) == 1.5); }
  { PresetReq q = req("fast-lossy"); q.accept = 2; p = preset_resolve(m5, w8, q);
    ok("--fast-accept 2 with fast-lossy at 8 bits: lossy, an override, no timed gain claimed", p.lossy && p.accept == 2 &&
       p.overrides.size() == 1 && has(p.why_kernels, "not measured with DFlash") && !has(p.why_kernels, "no margin here")); }
  { PresetReq q = req("fast-lossy"); q.accept = 0; p = preset_resolve(m4, w4, q);
    ok("--fast-accept 0 wins: fast-lossy becomes exact", !p.lossy && p.exact() && p.overrides.size() == 1 && p.overrides[0] == "--fast-accept"); }
  { PresetReq q = req("balanced"); q.accept = 1; p = preset_resolve(m4, w4, q); ok("--fast-accept 1 with balanced: lossy", p.lossy && !p.exact()); }
  { PresetReq q = req("fast-lossy"); q.serve = true; p = preset_resolve(m5, w4, q);
    ok("fast-lossy in serve: same drafters as balanced", p.draft == "mtp" && p.mtp_sampled == 1 && p.lossy); }
  // repeatable greedy output: with a margin DFlash drafts its full width every round (QW_DFADAPT wins); without one the
  // engine keeps its adaptive width. Lossy only where something drafts. The engine takes the margin and the width.
  { PresetReq qa = req("balanced"); qa.accept = 2;
    const Preset a = preset_resolve(m5, w8, qa), b = preset_resolve(m5, w8, req("balanced"));
    ok("a margin with 8-bit DFlash: fixed width, said in settings and why", a.draft == "dflash" && a.df_adapt == 0 &&
       has(preset_json(a, 4096), "\"dflash_adaptive\": false") && has(a.why_kernels, "full width") &&
       has(a.why_kernels, "GPU timing does not pick the drafts"));
    ok("balanced: the engine's adaptive width", b.df_adapt == -1 && has(preset_json(b, 4096), "\"dflash_adaptive\": true"));
    Engine ea, eb; eb.df_adapt = 1; preset_apply(ea, a); preset_apply(eb, b);
    ok("preset_apply: margin 2, fixed width; balanced margin 0, width untouched",
       ea.fast_margin == 2 && ea.df_adapt == 0 && eb.fast_margin == 0 && eb.df_adapt == 1); }
  // the gain the why text states is per chip and context length, measured rows only: none claimed past 16K
  { const Preset a4 = preset_resolve(m5, w4, req("fast-lossy")), m44 = preset_resolve(m4, w4, req("fast-lossy"));
    ok("fast-lossy why: the gain per chip and length", has(a4.why_kernels, "+14.7% at 16K") &&
       has(a4.why_kernels, "not measured beyond 16K") && has(m44.why_kernels, "+13.3-13.4% at 16K") &&
       !has(m44.why_kernels, "near zero")); }
  // which Macs have tensor ops, and which M5s run without them
  { struct { const char* arch; bool os; const char* env; bool nax, off; } hosts[] = {
      {"applegpu_g17s", true, nullptr, true, false}, {"applegpu_g17s", true, "0", false, true}, {"applegpu_g17s", true, "1", true, false},
      {"applegpu_g17s", false, nullptr, false, true}, {"applegpu_g17s", false, "0", false, true}, {"applegpu_g17p", true, nullptr, false, false},
      {"applegpu_g16s", true, nullptr, false, false}, {"applegpu_g16s", false, nullptr, false, false}, {"applegpu_g16s", true, "0", false, false}};
    for (const auto& x : hosts) {
      PresetHost hh; hh.arch = x.arch; host_nax(hh, x.os, x.env);
      ok("tensor ops from the GPU, macOS and QW_NAX", hh.nax == x.nax && hh.nax_off == x.off); } }
  // an M5 without tensor ops (--no-nax, QW_NAX=0, macOS before 26.2): nobody timed that, with either chain length
  for (int k : {-1, 1, 2}) for (int how : {0, 1, 2}) {
    PresetHost hh = m5; PresetReq q = req("fast-lossy"); q.mtp = k;
    if (how == 0) q.nonax = true;
    else { hh = PresetHost(); hh.arch = "applegpu_g17s"; hh.ram = m5.ram; hh.ws = m5.ws; host_nax(hh, how == 1, how == 1 ? "0" : nullptr); }
    p = preset_resolve(hh, w4, q);
    ok("M5 without tensor ops: no margin, no gain quoted, said in why", p.draft == "mtp" && p.accept == 0 && !p.lossy &&
       has(p.why_kernels, "no margin here") && has(p.why_kernels, "tensor ops, which are off here") && !has(p.why_kernels, "%"));
    q.accept = 2; p = preset_resolve(hh, w4, q);
    ok("M5 without tensor ops, --fast-accept 2: a margin, no gain quoted", p.lossy && has(p.why_kernels, "GPU kernels") && !has(p.why_kernels, "%")); }
  p = preset_resolve(m4, w8, req("fast-lossy"));
  ok("no margin on an M4: nothing about tensor ops being off", has(p.why_kernels, "no margin here") && !has(p.why_kernels, "off here"));
  // serve --mtp K (eryth server --mtp K): the settings are those of the requests, which all draft K tokens
  for (const PresetHost& hh : {m4, m5}) for (int k : {1, 2, 3}) for (bool acc : {false, true}) {
    PresetReq q = req("fast-lossy"); q.serve = true; q.mtp = k; q.dfdir = "off"; if (acc) q.accept = 2;
    p = preset_resolve(hh, w4, q);
    ok("serve --mtp K: lossy exactly when its requests get a margin", p.draft == "mtp" && p.k == k && p.mtp_sampled == k &&
       p.lossy == (p.margin(k) > 0) && p.lossy == (acc || k == (hh.nax ? 2 : 1))); }
  { PresetReq q = req("fast-lossy"); q.mtp = 2; p = preset_resolve(m5, d4, q);
    ok("--mtp 2 without an MTP head: no margin", p.accept == 0 && !p.lossy); }
  // the engine keeps a drafter's context independent of older requests only for the drafters that can get a margin
  { PresetReq q = req("fast-lossy"); q.serve = true; q.mtpw = "/y"; q.dfdir = "/x";
    Engine a, b, c;
    preset_apply(a, preset_resolve(m5, w4, q));
    q.accept = 2; preset_apply(b, preset_resolve(m5, w4, q));
    preset_apply(c, preset_resolve(m5, w4, req("balanced")));
    ok("preset_apply: fast-lossy's margin is for MTP drafts, --fast-accept's for both, balanced has none",
       a.margin_mtp && !a.margin_df && b.margin_mtp && b.margin_df && !c.margin_mtp && !c.margin_df); }
  { PresetReq q = req("fast-lossy"); q.plain = true; p = preset_resolve(m5, w4, q);
    ok("fast-lossy --exact-plain: nothing drafts, not lossy", p.draft == "none" && !p.lossy && p.exact() && !has(preset_output_text(p), "LOSSY"));
    q = req("fast-lossy"); q.diag = true; p = preset_resolve(m5, w4, q); ok("fast-lossy diagnostic run: not lossy", !p.lossy);
    q = req("fast-lossy"); q.plain = true; q.serve = true; p = preset_resolve(m5, w4, q);
    ok("fast-lossy --exact-plain in serve: no margin for the drafts a request may ask for", p.accept == 0 && !p.lossy && p.exact());
    q.accept = 2; p = preset_resolve(m5, w4, q);
    ok("--exact-plain --fast-accept 2 in serve: lossy (a request may draft)", p.accept == 2 && p.lossy); }
  { PresetReq q = req("fast-lossy"); q.df_adapt = 1; q.accept = 2; p = preset_resolve(m5, w8, q);
    ok("QW_DFADAPT=1 wins over the fixed width", p.df_adapt == 1 && p.overrides.size() == 2 && p.overrides[1] == "QW_DFADAPT"); }
  // QW_FASTACC counts as --fast-accept (it made CLI and serve lossy without saying so before preset_env read it)
  setenv("QW_FASTACC", "1.5", 1); setenv("QW_DFADAPT", "1", 1);
  { PresetReq q = req("balanced"); preset_env(q); p = preset_resolve(m5, w8, q);
    ok("QW_FASTACC=1.5 with balanced: margin 1.5, lossy, an override", q.accept == 1.5 && p.accept == 1.5 && p.lossy && !p.exact() &&
       has(preset_output_text(p), "LOSSY") && std::count(p.overrides.begin(), p.overrides.end(), std::string("--fast-accept")) == 1);
    ok("QW_DFADAPT=1 read as a flag", q.df_adapt == 1 && p.df_adapt == 1);
    q = req("fast-lossy"); q.accept = 0; preset_env(q); p = preset_resolve(m5, w8, q);
    ok("--fast-accept 0 beats QW_FASTACC", q.accept == 0 && !p.lossy && p.exact()); }
  unsetenv("QW_FASTACC"); unsetenv("QW_DFADAPT");
  { PresetReq q = req("fast-lossy"); preset_env(q); ok("no QW_FASTACC: not given", q.accept == -1 && q.df_adapt == -1); }
  ok("preset_accept reads a margin", preset_accept("2", "--fast-accept") == 2 && preset_accept("0.25", "x") == 0.25);
  r = req("none"); p = preset_resolve(m4, w4, r); ok("none: raw defaults", p.kv == 16 && p.ctx == 32768 && p.mtpw.empty() && p.dfdir.empty() && p.rsplit == 1 && p.fast_exact && !p.on());
  r.serve = true; p = preset_resolve(m4, w4, r); ok("none in serve: ctx auto", p.ctx == 0);
  setenv("QW_PRESET", "none", 1);
  ok("QW_PRESET sets the default", !preset_resolve(m4, w4, PresetReq()).on());
  ok("--preset beats QW_PRESET", preset_resolve(m4, w4, req("exact")).name == "exact");
  printf("selftest-presets: %d checks, %d failed\n", n, bad);
  return bad ? 1 : 0;
}
