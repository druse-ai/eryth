// What the command-line side shares: main.mm, serve.mm, tune.mm, selftest.mm and drafters.mm.
#pragma once
#include "engine.h"

// ------------------------------------------------------------------ text helpers and status lines
inline std::string jstr(const std::string& s) {
  std::string r = "\"";
  for (char c : s) {
    if (c == '"' || c == '\\') { r += '\\'; r += c; }
    else if (c == '\n') r += "\\n";
    else if ((unsigned char)c < 0x20) { char b[8]; snprintf(b, sizeof(b), "\\u%04x", c); r += b; }
    else r += c;
  }
  return r + "\"";
}
inline std::string jints(const std::vector<int>& v) {
  std::string r = "[";
  for (size_t i = 0; i < v.size(); ++i) { if (i) r += ","; r += std::to_string(v[i]); }
  return r + "]";
}
// Status lines (docs/protocol.md): one line on stderr per generate, model load and refused command, for a person
// watching. --log-requests / --no-log-requests (flag 1/0), else ERYTH_LOG (0/off/false/no: off, anything else: on,
// empty: unset), else on when stderr is a terminal. `eryth server` turns them off in its engine: it writes its own.
inline bool g_status = false;
inline bool status_wanted(int flag, const char* env, bool tty) {
  if (flag >= 0) return flag != 0;
  if (env && *env) { std::string v = env; return !(v == "0" || v == "off" || v == "false" || v == "no"); }
  return tty;
}
inline void status(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
inline void status(const char* fmt, ...) {
  if (!g_status) return;
  char ts[16], msg[1024];
  time_t t = time(nullptr);
  struct tm tm;
  localtime_r(&t, &tm);
  strftime(ts, sizeof(ts), "%H:%M:%S", &tm);
  va_list ap; va_start(ap, fmt); vsnprintf(msg, sizeof(msg), fmt, ap); va_end(ap);
  fprintf(stderr, "[%s] %s\n", ts, msg);
}

// printf into a std::string sized to fit (no fixed buffer); an encoding error stops the process
inline std::string strf(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
inline std::string strf(const char* fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  const int n = vsnprintf(nullptr, 0, fmt, ap);
  va_end(ap);
  if (n < 0) die("strf: cannot format \"%s\"", fmt);
  std::string s((size_t)n, '\0');
  va_start(ap, fmt);
  const int m = vsnprintf(s.data(), (size_t)n + 1, fmt, ap);
  va_end(ap);
  if (m != n) die("strf: \"%s\" formatted to %d then %d bytes", fmt, n, m);
  return s;
}

// ------------------------------------------------------------------ serve mode (serve.mm)
// One request line of `eryth serve` (docs/protocol.md). Fields are read by type: absent or null gives the default,
// a field of another type is the request's error (the first one found), never a silent default.
struct ServeReq {
  JV r;
  std::string bad;
  explicit ServeReq(const std::string& line) {
    JP jp{line.data(), line.data() + line.size()};
    r = jp.doc();
    if (jp.bad || r.t != JV::OBJ) bad = "malformed JSON request";
  }
  void fail(const std::string& m) { if (bad.empty()) bad = m; }
  const JV* field(const char* k) const { const JV* v = r.get(k); return v && v->t != JV::NUL ? v : nullptr; }
  double fnum(const char* k, double d) {
    const JV* v = field(k);
    if (!v) return d;
    if (v->t == JV::NUM) return v->n;
    fail(std::string(k) + " must be a number");
    return d;
  }
  // an integer field in [lo, hi]
  long long inum(const char* k, long long d, long long lo, long long hi) {
    const JV* v = field(k);
    long long x;
    if (!v) return d;
    if (v->is_int(lo, hi, &x)) return x;
    fail(std::string(k) + " must be an integer in [" + std::to_string(lo) + ", " + std::to_string(hi) + "]");
    return d;
  }
  bool flag(const char* k) {
    const JV* v = field(k);
    if (!v) return false;
    if (v->t == JV::BOOL) return v->n != 0;
    fail(std::string(k) + " must be true or false");
    return false;
  }
  std::vector<int> ints(const char* k) {
    std::vector<int> v;
    const JV* a = field(k);
    if (!a) return v;
    long long x;
    if (a->t == JV::ARR)
      for (auto& y : a->a) {
        if (!y.is_int(INT32_MIN, INT32_MAX, &x)) break;
        v.push_back((int)x);
      }
    if (a->t != JV::ARR || v.size() != a->a.size()) {
      fail(std::string(k) + " must be an array of integers");
      v.clear();
    }
    return v;
  }
  std::string str(const char* k) const { const JV* v = field(k); return v && v->t == JV::STR ? v->s : std::string(); }
};

// the fields of a `generate` request; errors go to q.bad
struct GenReq {
  Engine::SampleP p;
  long long seed = -1;  // -1: random
  int maxn = 256, spec = 0, mtp = -1, df = -1;  // mtp, dflash -1: not asked (the defaults)
  std::string draft;  // "", "preset" or "none"
  bool stream = false;
  std::vector<int> stop_ids;
};

// the `info` reply
struct ServeInfo {
  std::string model;
  int bits = 0, vocab = 0, ctx = 0, n_tokens = 0, kv_bits = 0, bk_bits = 0, mtp_default = 0, dflash_default = 0,
      mtp_default_sampled = 0, rewind = 0;  // rewind: truncate goes back this far from any state (0: snapshots only)
  size_t kv_bytes_per_token = 0, gpu_alloc = 0, snap_budget = 0;
  bool nax = false, mtp = false, dflash = false, vision = false, purge = false;  // purge: the process is private
  std::string preset, settings = "null";  // settings: preset_json()
  std::vector<std::string> snaps;
};

std::string write_dump(int dirfd, const std::string& name, const void* data, size_t n);
int open_dump_dir(const std::string& dir);
GenReq gen_req(ServeReq& q, int df_max);  // df_max: the engine's largest dflash value
std::string info_json(const ServeInfo& i);
void serve_private(int dump_dir);  // serve --private: refuse what writes chats, then make_private()
int serve_main(int argc, char** argv);

// ------------------------------------------------------------------ per-chip tuning profile (tune.mm)
inline std::string g_tune = "none";  // the applied profile (result rows)
struct Chip { std::string name, arch, os; int cores = 0; };
Chip chip_info();
std::string chip_json(const Chip& c);
std::string kernels_fnv();
void apply_tune(const std::string& arg, int& nsg);
int tune_main(int argc, char** argv);

// ------------------------------------------------------------------ drafter weights (drafters.mm)
struct DrafterPaths { std::string mtp, dflash; };
DrafterPaths find_drafters(const std::string& model);
void drafter_hint();
int model_bits(const std::string& model, bool must = true);
int drafters_main(int argc, char** argv);
// the checked readers presets.mm uses too
struct StEntry;
std::string drafter_cache();
std::string glimmer_drafter_cache();                       // <cache>/glimmer/dflash2: where `eryth drafters` puts it
bool is_glimmer(const std::string& dir);                   // config.json model_type is muse_glimmer
std::string glimmer_drafter_for(const std::string& model);  // the Glimmer model's DFlash 2 drafter found, or ""
std::string read_file(const std::string& p, size_t cap = 1 << 26);
bool json_obj(const std::string& s, JV& v);
bool st_read(const std::string& p, JV* h, std::map<std::string, StEntry>* ent = nullptr, uint64_t* hlen = nullptr);
int selftest_drafters(int argc, char** argv);

// ------------------------------------------------------------------ main.mm
void page_in(Engine& e);

// ------------------------------------------------------------------ self-tests (selftest.mm)
int selftest_json(const std::string& model);
int selftest_spec();
int selftest_dist();
int selftest_store(const std::string& path);
int selftest_nan(const char* file);
int selftest_bk8();
int selftest_snap();
