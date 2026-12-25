// Presets (--preset fastest|balanced|fast-lossy|max-context|exact, default balanced; docs/presets.md).
// fast-lossy is the one lossy preset: balanced plus relaxed acceptance (--fast-accept 2), at 4 bits with the MTP head;
// elsewhere it sets no margin and is balanced. It is never the default.
// A preset fills in the settings the command line left open: KV width, context, the drafter and its weights, the
// exact kernel levers. An explicit flag always wins. `--preset none` (or QW_PRESET=none) is the engine without
// presets: fast exact decoding with the drafter rule in main() / serve_main() (CLI context 32768). preset_resolve() is
// pure (no GPU, no files), so `eryth selftest-presets` checks the rules for other Macs on any Mac.
// The rules and the `presets` command are in presets.mm.
#pragma once
#include <string>
#include <vector>

struct PresetHost {            // what the rules look at on this Mac
  std::string name, arch, os;  // "Apple M4 Pro", "applegpu_g16s", "26.7.3"
  int cores = 0;               // GPU cores
  bool nax = false;            // tensor ops (M5 and later), the test Engine::init makes
  bool nax_off = false;        // the GPU could run tensor ops, but QW_NAX=0 or macOS before 26.2 turns them off
  double ram = 0, ws = 0;      // bytes: RAM, GPU working set (iogpu.wired_limit_mb, else about 75% of RAM)
};
struct PresetWeights {         // the model and the optional weights found
  std::string model;
  int bits = 0;                // from config.json "quantization"; 0: unknown
  double bytes = 0;            // safetensors bytes in the model dir
  std::string mtp, df;         // MTP head file, DFlash drafter dir ("" = not found)
  double mtp_bytes = 0, df_bytes = 0;
  bool mtp_builtin = false;    // the model's own files hold the mtp.* tensors (they load with it)
  // the KV cache's shape from config.json (Engine::kv_bytes_per_token): attention layers, head_dim, indexer_head_dim,
  // indexer_compress_ratio. Default: Qwen4-35B-A3B's (builtin_shape(), 10 attention layers of 40)
  int natt = 10, hd = 256, ihd = 128, cr = 4;
};
struct PresetReq {             // the command line; -1 / "" = not given
  std::string preset;          // "" = $QW_PRESET, else balanced
  bool serve = false;
  bool diag = false;           // a diagnostic run (--profile, --dump-logits, ...) needs the plain decode path
  int kv = -1, ctx = -1, spec = -1, mtp = -1, df = -1, rsplit = -1, puniq = -1;
  int df_adapt = -1;           // QW_DFADAPT: 0 drafts DFlash's full width every round, 1 adapts it to GPU timing
  double accept = -1;          // --fast-accept (or QW_FASTACC), checked by preset_accept: keep a draft within this
                               // many logits of the top
  bool draft_auto = false, draft_test = false, plain = false, nonax = false;  // --exact-plain, --no-nax
  std::string mtpw, dfdir;     // "off": do not use one
};
struct Preset {
  std::string name;            // the preset, or "none"
  int kv = 16, ctx = 0;        // ctx 0: auto
  std::string draft = "none";  // greedy decoding: none | mtp | dflash | auto | lookup
  int k = 0;                   // tokens drafted per pass (dflash: the most)
  int mtp_sampled = 0;         // serve: MTP drafts per pass for sampled requests
  std::string mtpw, dfdir;     // weights to load
  bool mtp_builtin = false;
  int rsplit = 1, puniq = 1;   // the engine's defaults
  bool fast_exact = false;     // fast exact decoding (eryth's default) on; false: --exact-plain
  double accept = 0;           // relaxed acceptance margin in logits (0: a draft is kept only if it is the argmax)
  bool accept_any = false;     // --fast-accept set it: it applies to every draft, not only to those the preset was timed with
  int df_adapt = -1;           // DFlash width: 0 fixed (relaxed acceptance: see preset_resolve), 1 adaptive, -1 engine's
  bool lossy = false;          // a lossy knob is on and something drafts (--fast-accept, --fast-head 1, ...)
  int ctx_est = 0;             // expected context (auto)
  bool fits = true;            // false: the weights do not fit the GPU working set with room to run
  double weights = 0;          // bytes of the model and the chosen drafters
  std::string why_draft, why_kv, why_ctx, why_kernels;
  std::vector<std::string> overrides;  // explicit flags that replaced a preset value
  bool found = false;          // drafter weights were found (on disk, not given)
  bool on() const { return name != "none"; }
  // the margin of a serve request that drafts mtp tokens per pass with the MTP head (0: another drafter, or none)
  double margin(int mtp) const { return accept_any || (draft == "mtp" && mtp == k) ? accept : 0; }
  bool exact() const { return kv == 16 && !lossy; }  // greedy output = plain greedy decoding with 16-bit KV
};

// presets.mm
double preset_accept(const char* v, const char* what);  // a relaxed acceptance margin, or a clear error
void preset_env(PresetReq& r);
Preset preset_for(const std::string& model, const PresetReq& r);
std::string preset_json(const Preset& p, int ctx);
std::string preset_output_text(const Preset& p);
void preset_log(const Preset& p, int ctx);
struct Engine;
void preset_apply(Engine& e, const Preset& p);  // the engine settings main() and serve_main() both take from it
int presets_main(int argc, char** argv);
int selftest_presets();
