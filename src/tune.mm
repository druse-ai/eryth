#include "cli.h"

// ------------------------------------------------------------------ per-chip tuning profile (tools/autotune.py)
// A profile holds launch-geometry knobs (QW_* variables and --nsg) that tools/autotune.py found fastest on one chip
// and validated as exact there. Lookup: --tune FILE, else $QW_TUNE (a file; "off" disables), else every *.json in
// <binary dir>/tune and <binary dir>/../tune (the engine's tune/ for build/eryth). The first profile whose chip
// (GPU name, architecture, core count) matches this GPU is applied, otherwise the built-in defaults. Variables
// already set in the environment and --nsg on the command line win over the profile.
Chip chip_info() {
  Chip c;
  id<MTLDevice> d = MTLCreateSystemDefaultDevice();
  c.name = d.name.UTF8String;
  c.arch = d.architecture.name.UTF8String;
  NSOperatingSystemVersion v = [NSProcessInfo processInfo].operatingSystemVersion;
  c.os = std::to_string(v.majorVersion) + "." + std::to_string(v.minorVersion) + "." + std::to_string(v.patchVersion);
  io_iterator_t it = 0;
  if (IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceMatching("AGXAccelerator"), &it) == KERN_SUCCESS) {
    for (io_object_t o; !c.cores && (o = IOIteratorNext(it)); IOObjectRelease(o)) {
      CFTypeRef p = IORegistryEntryCreateCFProperty(o, CFSTR("gpu-core-count"), kCFAllocatorDefault, 0);
      if (p && CFGetTypeID(p) == CFNumberGetTypeID()) CFNumberGetValue((CFNumberRef)p, kCFNumberIntType, &c.cores);
      if (p) CFRelease(p);
    }
    IOObjectRelease(it);
  }
  return c;
}
std::string kernels_fnv() {  // FNV-1a of the embedded kernel source: a profile notes the kernels it was tuned on
  uint64_t h = 1469598103934665603ull;
  for (unsigned i = 0; i < kernels_metal_len; ++i) { h ^= kernels_metal[i]; h *= 1099511628211ull; }
  char b[24]; snprintf(b, sizeof(b), "%016llx", (unsigned long long)h);
  return b;
}
std::string chip_json(const Chip& c) {
  return "{\"name\": " + jstr(c.name) + ", \"arch\": " + jstr(c.arch) + ", \"gpu_cores\": " + std::to_string(c.cores) +
         ", \"macos\": " + jstr(c.os) + ", \"kernels_fnv\": \"" + kernels_fnv() + "\"}";
}
void apply_tune(const std::string& arg, int& nsg) {
  static const char* keys[] = {"QW_GUSG", "QW_GUR", "QW_MDSG", "QW_HSPLIT", "QW_DX", "QW_KS", "QW_CMAX", "QW_PMIN",
                               "QW_QBK", "QW_NBK", "QW_BM32", "QW_NOSPLITK", "QW_BMG64"};
  std::string spec = !arg.empty() ? arg : getenv("QW_TUNE") ? getenv("QW_TUNE") : "";
  if (spec == "off" || spec == "0") { g_tune = "off"; return; }
  const bool expl = !spec.empty();
  std::vector<std::string> files;
  if (expl) files.push_back(spec);
  else {
    char exe[4096], rp[PATH_MAX]; uint32_t sz = sizeof(exe);
    if (_NSGetExecutablePath(exe, &sz) == 0 && realpath(exe, rp)) {
      std::string d = rp; d = d.substr(0, d.find_last_of('/'));
      for (const std::string& td : {d + "/tune", d + "/../tune"}) {
        DIR* dd = opendir(td.c_str());
        if (!dd) continue;
        std::vector<std::string> fs;
        while (dirent* en = readdir(dd)) {
          std::string n = en->d_name;
          if (n.size() > 5 && n.compare(n.size() - 5, 5, ".json") == 0) fs.push_back(td + "/" + n);
        }
        closedir(dd);
        std::sort(fs.begin(), fs.end());
        files.insert(files.end(), fs.begin(), fs.end());
      }
    }
  }
  if (files.empty()) { fprintf(stderr, "[eryth] tune: no profile found, built-in defaults\n"); return; }
  Chip c = chip_info();
  for (const std::string& f : files) {
    FILE* fp = fopen(f.c_str(), "rb");
    if (!fp) { if (expl) die("--tune %s: cannot open", f.c_str()); continue; }
    std::string txt; char buf[65536]; size_t n;
    while ((n = fread(buf, 1, sizeof(buf), fp)) > 0) txt.append(buf, n);
    fclose(fp);
    JP jp{txt.data(), txt.data() + txt.size()};
    JV doc = jp.doc();
    const JV* ch = doc.get("chip"); const JV* env = doc.get("env");
    if (jp.bad || !ch || !env || env->t != JV::OBJ) {
      if (expl) die("--tune %s: not a tune profile (needs \"chip\" and \"env\" objects)", f.c_str());
      fprintf(stderr, "[eryth] tune: skipping %s (not a tune profile)\n", f.c_str());
      continue;
    }
    auto cs = [&](const char* k) { const JV* v = ch->get(k); return v && v->t == JV::STR ? v->s : std::string(); };
    long long cores = 0; const JV* cv = ch->get("gpu_cores");
    if (cs("name") != c.name || cs("arch") != c.arch || !cv || !cv->is_int(1, 1 << 20, &cores) || cores != c.cores) {
      if (expl) fprintf(stderr, "[eryth] tune: %s is for %s (%s, %lld GPU cores), this is %s (%s, %d): built-in defaults\n",
                        f.c_str(), cs("name").c_str(), cs("arch").c_str(), cores, c.name.c_str(), c.arch.c_str(), c.cores);
      continue;
    }
    std::string applied;
    for (auto& kv : env->o) {
      if (std::find_if(std::begin(keys), std::end(keys), [&](const char* k) { return kv.first == k; }) == std::end(keys))
        die("tune profile %s: unknown knob %s", f.c_str(), kv.first.c_str());
      if (kv.second.t != JV::STR && kv.second.t != JV::NUM) die("tune profile %s: %s must be a string or number", f.c_str(), kv.first.c_str());
      if (const char* cur = getenv(kv.first.c_str())) { applied += " " + kv.first + "=" + cur + "(env)"; continue; }
      setenv(kv.first.c_str(), kv.second.s.c_str(), 1);
      applied += " " + kv.first + "=" + kv.second.s;
    }
    long long pn = 0;
    if (const JV* nv = doc.get("nsg")) {
      if (!nv->is_int(1, 8, &pn)) die("tune profile %s: nsg must be 1, 2, 4 or 8", f.c_str());
      if (nsg == 0) nsg = (int)pn;
      applied += " nsg=" + std::to_string(nsg) + (nsg != pn ? "(cmdline)" : "");
    }
    const JV* idv = doc.get("id");
    g_tune = idv && idv->t == JV::STR ? idv->s : f.substr(f.find_last_of('/') + 1);
    fprintf(stderr, "[eryth] tune: applied %s (%s):%s\n", g_tune.c_str(), f.c_str(), applied.empty() ? " defaults kept" : applied.c_str());
    if (cs("macos") != c.os)
      fprintf(stderr, "[eryth] tune: profile measured on macOS %s, this is %s; re-run `eryth tune` to re-measure\n", cs("macos").c_str(), c.os.c_str());
    if (cs("kernels_fnv") != kernels_fnv())
      fprintf(stderr, "[eryth] tune: kernels changed since this profile was measured; re-run `eryth tune` to re-measure\n");
    return;
  }
  if (!expl)  // an explicit --tune that does not match has said so above
    fprintf(stderr, "[eryth] tune: no profile for %s (%s, %d GPU cores), built-in defaults\n", c.name.c_str(), c.arch.c_str(), c.cores);
}
// `eryth tune ARGS`: runs tools/autotune.py (next to the binary's directory) with this binary
int tune_main(int argc, char** argv) {
  char exe[4096], rp[PATH_MAX]; uint32_t sz = sizeof(exe);
  if (_NSGetExecutablePath(exe, &sz) != 0 || !realpath(exe, rp)) die("tune: cannot locate the binary");
  std::string d = rp; d = d.substr(0, d.find_last_of('/'));
  std::string py;
  for (const std::string& p : {d + "/tools/autotune.py", d + "/../tools/autotune.py"})
    if (access(p.c_str(), R_OK) == 0) { py = p; break; }
  if (py.empty())  // the tool drives the reference and exactness tools of the source tree, so it needs a checkout
    die("tune: tools/autotune.py not found next to %s; `eryth tune` runs from a source checkout (build/eryth tune)", rp);
  std::vector<std::string> a = {"python3", py, "--exe", rp};
  for (int i = 2; i < argc; ++i) a.push_back(argv[i]);
  std::vector<char*> av;
  for (auto& s : a) av.push_back((char*)s.c_str());
  av.push_back(nullptr);
  execvp("python3", av.data());
  die("tune: cannot run python3: %s", strerror(errno));
  return 1;
}
