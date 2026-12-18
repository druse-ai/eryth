//! `eryth report [--model DIR] [--quick]` and the server's GET /report: what a bug or speed report needs, as one JSON
//! object (docs/report.md; its fields: docs/report-schema.json). Machine, build and model come from this module; the
//! presets, the drafter lookup and the sweep's runs come from the engine binary, run as a child process
//! (`presets --json`, `drafters --list`, one generation per run), and every reply is checked for type before use.
//! The output names no path under the home directory, no model path, no host name and no prompt of the user's:
//! the model is named by its Hugging Face repo and revision, drafters by file name, and every string is scrubbed.

use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use crate::report_sweep as sweep;
use std::sync::Mutex;
use std::time::{Duration, Instant};

pub const REPORT: &str = "eryth-report-v1";
/// eryth-prompts-v1, length 2048 (tools/prompt_set/manifest.json): 1792 token ids, one line
pub(crate) const PROMPT_IDS: &str = include_str!("../data/eryth-prompts-v1-ids_2048.txt");
pub(crate) const PROMPT_SHA256: &str = "153ca78e76ac3d296beb2769dd70abc80a4f81051a8e67d6e2d786fa48171e87";
const PROBE_TIMEOUT: Duration = Duration::from_secs(30);
/// another process counts as GPU-heavy when it used this share of the GPU over the sample
const GPU_BUSY_SHARE: f64 = 0.05;
const GPU_SAMPLE: Duration = Duration::from_secs(1);
const MODEL_REPOS: [&str; 2] = ["models--mlx-community--Qwen4-35B-A3B-4bit", "models--mlx-community--Qwen4-35B-A3B-8bit"];

const USAGE: &str = "usage: eryth report [--model DIR] [--quick] [--out FILE]
  Prints one JSON report for a bug or speed issue (machine, build, model, presets, and a sweep of the drafting
  modes on a fixed public prompt) and writes it to FILE (default eryth-report-<time>.json). Paste it into the
  issue: it holds no path under your home directory, no host name and no prompt of yours.
  --model DIR   the model snapshot (default: the newest Qwen4-35B-A3B MLX snapshot in the Hugging Face cache)
  --quick       one run per mode instead of 3 interleaved rounds";

// ------------------------------------------------------------------ small system probes
#[repr(C)]
struct Sha256Ctx {
    count: [u32; 2],
    hash: [u32; 8],
    wbuf: [u32; 16],
}
extern "C" {
    // CommonCrypto (libSystem)
    fn CC_SHA256_Init(c: *mut Sha256Ctx) -> c_int;
    fn CC_SHA256_Update(c: *mut Sha256Ctx, data: *const c_void, len: u32) -> c_int;
    fn CC_SHA256_Final(md: *mut u8, c: *mut Sha256Ctx) -> c_int;
    // notify(3) (libSystem)
    fn notify_register_check(name: *const c_char, token: *mut c_int) -> u32;
    fn notify_get_state(token: c_int, state: *mut u64) -> u32;
    fn notify_cancel(token: c_int) -> u32;
}

/// SHA-256 of everything `r` yields, as hex
pub fn sha256_hex(mut r: impl Read) -> std::io::Result<String> {
    let mut c = Sha256Ctx { count: [0; 2], hash: [0; 8], wbuf: [0; 16] };
    let mut buf = vec![0u8; 1 << 20];
    unsafe { CC_SHA256_Init(&mut c) };
    loop {
        let n = r.read(&mut buf)?;
        if n == 0 {
            break;
        }
        unsafe { CC_SHA256_Update(&mut c, buf.as_ptr() as *const c_void, n as u32) };
    }
    let mut d = [0u8; 32];
    unsafe { CC_SHA256_Final(d.as_mut_ptr(), &mut c) };
    Ok(d.iter().map(|b| format!("{b:02x}")).collect())
}

fn sha256_file(p: &Path) -> Result<String, String> {
    std::fs::File::open(p).and_then(sha256_hex).map_err(|e| e.to_string())
}

fn sysctl_raw(name: &str) -> Option<Vec<u8>> {
    let n = CString::new(name).ok()?;
    let mut len: libc::size_t = 0;
    if unsafe { libc::sysctlbyname(n.as_ptr(), std::ptr::null_mut(), &mut len, std::ptr::null_mut(), 0) } != 0 {
        return None;
    }
    let mut v = vec![0u8; len];
    if unsafe { libc::sysctlbyname(n.as_ptr(), v.as_mut_ptr() as *mut c_void, &mut len, std::ptr::null_mut(), 0) } != 0 {
        return None;
    }
    v.truncate(len);
    Some(v)
}

fn sysctl_str(name: &str) -> Option<String> {
    let v = sysctl_raw(name)?;
    let s = CStr::from_bytes_until_nul(&v).ok()?.to_str().ok()?.trim().to_string();
    (!s.is_empty()).then_some(s)
}

/// an integer sysctl of 4 or 8 bytes
fn sysctl_int(name: &str) -> Option<i64> {
    let v = sysctl_raw(name)?;
    match v.len() {
        4 => Some(i32::from_ne_bytes(v[..4].try_into().ok()?) as i64),
        8 => Some(i64::from_ne_bytes(v[..8].try_into().ok()?)),
        _ => None,
    }
}

/// what macOS throttles on: the notify(3) key behind ProcessInfo.thermalState (OSThermalNotification.h levels)
fn thermal_pressure() -> Result<String, String> {
    const LEVELS: [&str; 5] = ["nominal", "moderate", "heavy", "trapping", "sleeping"];
    let key = CString::new("com.apple.system.thermalpressurelevel").unwrap();
    let (mut tok, mut v) = (0 as c_int, 0u64);
    if unsafe { notify_register_check(key.as_ptr(), &mut tok) } != 0 {
        return Err("notify_register_check failed".into());
    }
    let r = unsafe { notify_get_state(tok, &mut v) };
    unsafe { notify_cancel(tok) };
    if r != 0 {
        return Err("notify_get_state failed".into());
    }
    Ok(LEVELS.get(v as usize).map(|s| s.to_string()).unwrap_or_else(|| format!("level {v}")))
}

/// Runs argv to its end or `limit` (then kills it), with `input` on stdin: (exit code, stdout, stderr).
pub(crate) fn run(argv: &[String], input: Option<&[u8]>, limit: Duration) -> Result<(i32, String, String), String> {
    let (exe, rest) = argv.split_first().ok_or("empty command")?;
    let mut c = Command::new(exe)
        .args(rest)
        .stdin(if input.is_some() { Stdio::piped() } else { Stdio::null() })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("{exe}: {e}"))?;
    let feed = input.map(|b| {
        let (mut w, b) = (c.stdin.take().unwrap(), b.to_vec());
        std::thread::spawn(move || w.write_all(&b))
    });
    let drain = |r: Option<Box<dyn Read + Send>>| {
        std::thread::spawn(move || {
            let mut s = Vec::new();
            if let Some(mut r) = r {
                let _ = r.read_to_end(&mut s);
            }
            String::from_utf8_lossy(&s).into_owned()
        })
    };
    let out = drain(c.stdout.take().map(|r| Box::new(r) as Box<dyn Read + Send>));
    let err = drain(c.stderr.take().map(|r| Box::new(r) as Box<dyn Read + Send>));
    let t0 = Instant::now();
    let status = loop {
        match c.try_wait().map_err(|e| e.to_string())? {
            Some(s) => break s,
            None if t0.elapsed() > limit => {
                let _ = c.kill();
                let _ = c.wait();
                return Err(format!("timed out after {} s", limit.as_secs()));
            }
            None => std::thread::sleep(Duration::from_millis(20)),
        }
    };
    if let Some(f) = feed {
        let _ = f.join();
    }
    Ok((status.code().unwrap_or(-1), out.join().unwrap_or_default(), err.join().unwrap_or_default()))
}

fn sh(argv: &[&str], input: Option<&[u8]>) -> Result<String, String> {
    let v: Vec<String> = argv.iter().map(|s| s.to_string()).collect();
    match run(&v, input, PROBE_TIMEOUT)? {
        (0, out, _) => Ok(out),
        (code, _, err) => Err(format!("exit {code}: {}", err.lines().last().unwrap_or(""))),
    }
}

/// `pmset -g ps`: "Now drawing from 'AC Power'" -> ac (battery, ups)
fn parse_power(s: &str) -> Option<String> {
    let rest = &s[s.find("drawing from '")? + 14..];
    let src = &rest[..rest.find('\'')?];
    Some(match src {
        "AC Power" => "ac".into(),
        "Battery Power" => "battery".into(),
        "UPS Power" => "ups".into(),
        o => o.to_lowercase(),
    })
}

/// GPU time per process from `ioreg -a -r -c AGXDeviceUserClient -d 1` as JSON (plutil): pid -> (name, ns).
/// One user client per object; a client without AppUsage has used no GPU time.
fn parse_gpu_clients(v: &Value) -> Result<std::collections::HashMap<i64, (String, u64)>, String> {
    let mut m = std::collections::HashMap::new();
    for c in v.as_array().ok_or("not a list of user clients")? {
        let Some(who) = c.get("IOUserClientCreator").and_then(Value::as_str) else { continue };
        let Some((pid, name)) = who.strip_prefix("pid ").and_then(|w| w.split_once(", ")) else { continue };
        let Ok(pid) = pid.parse::<i64>() else { continue };
        let mut ns = 0u64;
        if let Some(u) = c.get("AppUsage") {
            for a in u.as_array().ok_or("AppUsage is not a list")? {
                ns += a.get("accumulatedGPUTime").and_then(Value::as_u64).ok_or("accumulatedGPUTime is not a count")?;
            }
        }
        let e = m.entry(pid).or_insert((name.to_string(), 0));
        e.1 += ns;
    }
    Ok(m)
}

fn gpu_clients() -> Result<std::collections::HashMap<i64, (String, u64)>, String> {
    let plist = sh(&["ioreg", "-a", "-r", "-c", "AGXDeviceUserClient", "-d", "1"], None)?;
    let js = sh(&["plutil", "-convert", "json", "-o", "-", "-"], Some(plist.as_bytes()))?;
    parse_gpu_clients(&serde_json::from_str(&js).map_err(|e| e.to_string())?)
}

/// names of the other processes that used >= GPU_BUSY_SHARE of the GPU over GPU_SAMPLE
fn gpu_busy() -> Result<Vec<String>, String> {
    let a = gpu_clients()?;
    std::thread::sleep(GPU_SAMPLE);
    let b = gpu_clients()?;
    let me = std::process::id() as i64;
    let mut names: Vec<String> = b
        .iter()
        .filter(|(pid, (_, ns))| {
            **pid != me && (*ns - a.get(pid).map(|x| x.1).unwrap_or(0).min(*ns)) as f64 >= GPU_BUSY_SHARE * 1e9 * GPU_SAMPLE.as_secs_f64()
        })
        .map(|(_, (n, _))| n.clone())
        .collect();
    names.sort();
    names.dedup();
    Ok(names)
}

fn gpu_cores() -> Result<i64, String> {
    let v: Value = serde_json::from_str(&sh(&["system_profiler", "SPDisplaysDataType", "-json"], None)?)
        .map_err(|e| e.to_string())?;
    let gpus = v.get("SPDisplaysDataType").and_then(Value::as_array).ok_or("no SPDisplaysDataType list")?;
    let g = gpus.iter().find(|g| g.get("sppci_device_type").and_then(Value::as_str) == Some("spdisplays_gpu"));
    let c = g.and_then(|g| g.get("sppci_cores")).and_then(Value::as_str).ok_or("no GPU core count")?;
    c.parse().map_err(|_| format!("GPU core count {c:?} is not a number"))
}

// ------------------------------------------------------------------ privacy
/// Replaces what must not leave the machine in every string of the report: the model dir, home dirs, user and
/// host names.
pub struct Scrub {
    pairs: Vec<(String, String)>,
    hosts: Vec<String>,
}

impl Scrub {
    pub fn new(model: Option<&Path>) -> Scrub {
        let mut pairs = Vec::new();
        let mut add = |p: &Path, to: &str| {
            for s in [p.to_path_buf(), std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf())] {
                let s = s.to_string_lossy().trim_end_matches('/').to_string();
                if s.len() > 1 {
                    pairs.push((s, to.to_string()));
                }
            }
        };
        if let Some(m) = model {
            add(m, "<model>");
        }
        if let Some(h) = std::env::var_os("HOME") {
            add(Path::new(&h), "~");
        }
        if let Some(h) = unsafe { home_of_uid() } {
            add(Path::new(&h), "~");
        }
        pairs.sort_by_key(|p| std::cmp::Reverse(p.0.len()));  // longest first: the model dir inside home
        let mut buf = [0 as c_char; 256];
        let ok = unsafe { libc::gethostname(buf.as_mut_ptr(), buf.len() - 1) } == 0;
        let host = if ok { unsafe { CStr::from_ptr(buf.as_ptr()) }.to_string_lossy().into_owned() } else { String::new() };
        Scrub { pairs, hosts: host_names(&host) }
    }

    pub fn text(&self, s: &str) -> String {
        let mut s = s.to_string();
        for (from, to) in &self.pairs {
            s = s.replace(from.as_str(), to);
        }
        // any other user's home
        let mut out = String::with_capacity(s.len());
        let mut rest = s.as_str();
        while let Some(i) = rest.find("/Users/") {
            out.push_str(&rest[..i + 7]);
            rest = &rest[i + 7..];
            let end = rest.find(|c: char| c == '/' || c.is_whitespace() || c == '"' || c == '\'').unwrap_or(rest.len());
            if end > 0 && &rest[..end] != "Shared" {
                out.push_str("<user>");
                rest = &rest[end..];
            }
        }
        out.push_str(rest);
        for h in &self.hosts {
            out = replace_word(&out, h, "<host>");
        }
        out
    }

    pub fn value(&self, v: &mut Value) {
        match v {
            Value::String(s) => *s = self.text(s),
            Value::Array(a) => a.iter_mut().for_each(|x| self.value(x)),
            Value::Object(o) => o.values_mut().for_each(|x| self.value(x)),
            _ => {}
        }
    }
}

/// the host name and its first label, longest first. A name of 1-3 letters (say "m4") is also a word of the
/// report ("Apple M4"); the report never reads the host name, so only names long enough to tell apart are replaced.
fn host_names(h: &str) -> Vec<String> {
    let mut v = vec![h.to_string(), h.split('.').next().unwrap_or("").to_string()];
    v.retain(|h| h.len() >= 4);
    v.dedup();
    v
}

unsafe fn home_of_uid() -> Option<String> {
    let pw = libc::getpwuid(libc::getuid());
    (!pw.is_null() && !(*pw).pw_dir.is_null()).then(|| CStr::from_ptr((*pw).pw_dir).to_string_lossy().into_owned())
}

/// `word` replaced where it is not part of a longer name (letters, digits, '-', '_' around it), case ignored
fn replace_word(s: &str, word: &str, to: &str) -> String {
    let (ls, lw) = (s.to_lowercase(), word.to_lowercase());
    if ls.len() != s.len() || lw.is_empty() {
        return s.replace(word, to);
    }
    let part = |c: Option<char>| c.is_some_and(|c| c.is_alphanumeric() || c == '-' || c == '_');
    let (mut out, mut i) = (String::new(), 0);
    while let Some(j) = ls[i..].find(&lw).map(|j| j + i) {
        let k = j + lw.len();
        if !part(s[..j].chars().last()) && !part(s[k..].chars().next()) {
            out.push_str(&s[i..j]);
            out.push_str(to);
        } else {
            out.push_str(&s[i..k]);
        }
        i = k;
    }
    out.push_str(&s[i..]);
    out
}

// ------------------------------------------------------------------ sections
fn install_method(exe: &Path) -> &'static str {
    let p = std::fs::canonicalize(exe).unwrap_or_else(|_| exe.to_path_buf());
    let s = p.to_string_lossy();
    if s.contains("/Cellar/eryth/") {
        return "brew";
    }
    let dir = p.parent().unwrap_or(Path::new("/"));
    // a wheel puts the binary in the environment's scripts dir, the eryth package in its site-packages
    let lib = dir.join("../lib");
    let pkg = |d: PathBuf| d.join("site-packages/eryth/__init__.py").is_file();
    if pkg(lib.join("python")) || std::fs::read_dir(&lib).into_iter().flatten().flatten().any(|e| pkg(e.path())) {
        return "pip";
    }
    if dir.join("../src/main.mm").is_file() || dir.join("../../../src/main.mm").is_file() {
        return "source";
    }
    "unknown"
}

fn eryth_section() -> Value {
    let commit = env!("ERYTH_COMMIT");
    let exe = std::env::current_exe().unwrap_or_default();
    json!({"version": crate::VERSION, "commit": (!commit.is_empty()).then_some(commit), "install": install_method(&exe)})
}

fn machine_section(errs: &mut Vec<String>) -> Map<String, Value> {
    let mut m = Map::new();
    let mut probe = |k: &str, v: Result<Value, String>, errs: &mut Vec<String>| {
        m.insert(k.into(), v.unwrap_or_else(|e| {
            errs.push(format!("{k}: {e}"));
            Value::Null
        }));
    };
    let s = |n: &str| sysctl_str(n).map(Value::from).ok_or(format!("sysctl {n}"));
    let i = |n: &str| sysctl_int(n).map(Value::from).ok_or(format!("sysctl {n}"));
    probe("model_id", s("hw.model"), errs);
    probe("chip", s("machdep.cpu.brand_string"), errs);
    probe("cpu_performance_cores", i("hw.perflevel0.physicalcpu"), errs);
    probe("cpu_efficiency_cores", i("hw.perflevel1.physicalcpu"), errs);
    probe("gpu_cores", gpu_cores().map(Value::from), errs);
    let ram = sysctl_int("hw.memsize").map(|b| json!((b as f64 / (1u64 << 30) as f64).round()));
    probe("ram_gb", ram.ok_or("sysctl hw.memsize".into()), errs);
    probe("macos", s("kern.osproductversion"), errs);
    probe("wired_limit_mb", i("iogpu.wired_limit_mb"), errs);
    let power = sh(&["pmset", "-g", "ps"], None).and_then(|o| parse_power(&o).ok_or("no power source line".into()));
    probe("power", power.map(Value::from), errs);
    // struct xsw_usage: total, avail, used (u64 each), pagesize, encrypted
    let swap = sysctl_raw("vm.swapusage").filter(|v| v.len() >= 24).map(|v| {
        json!((u64::from_ne_bytes(v[16..24].try_into().unwrap()) as f64 / (1u64 << 20) as f64 * 10.0).round() / 10.0)
    });
    probe("swap_used_mb", swap.ok_or("sysctl vm.swapusage".into()), errs);
    probe("thermal_start", thermal_pressure().map(Value::from), errs);
    m
}

/// `drafters --model DIR --list`: exactly the lines "mtp: X" and "dflash: Y" (a path, or none)
fn parse_drafters(out: &str) -> Result<(Option<PathBuf>, Option<PathBuf>), String> {
    let l: Vec<&str> = out.lines().collect();
    let get = |i: usize, k: &str| {
        let v = l.get(i).and_then(|s| s.strip_prefix(k)).ok_or(format!("line {} is not \"{k}...\"", i + 1))?;
        Ok::<_, String>((v != "none").then(|| PathBuf::from(v)))
    };
    if l.len() != 2 {
        return Err(format!("{} lines, not 2", l.len()));
    }
    Ok((get(0, "mtp: ")?, get(1, "dflash: ")?))
}

/// what the engine loads for this model without flags: (MTP head file, DFlash dir)
fn drafter_paths(engine: &[String], model: &Path) -> Result<(Option<PathBuf>, Option<PathBuf>), String> {
    let mut argv = engine.to_vec();
    argv.extend(["drafters".into(), "--model".into(), model.to_string_lossy().into_owned(), "--list".into()]);
    match run(&argv, None, PROBE_TIMEOUT)? {
        (0, out, _) => parse_drafters(&out),
        (c, _, e) => Err(format!("exit {c}: {}", e.lines().last().unwrap_or(""))),
    }
}

#[derive(Deserialize)]
struct PresetsOut {
    default: String,
    models: Vec<PresetsModel>,
}
#[derive(Deserialize)]
struct PresetsModel {
    mtp_found: bool,
    presets: Map<String, Value>,
}
#[derive(Deserialize)]
#[allow(dead_code)] // the fields are the check: a preset the report shows must have them, with these types
struct PresetCheck {
    draft: String,
    exact: bool,
    kv_bits: i64,
    why: std::collections::BTreeMap<String, String>,
}

/// `presets --json --model DIR`, checked: (the presets section, whether the model's own files hold an MTP head)
fn presets_section(engine: &[String], model: &Path) -> Result<(Value, bool), String> {
    let mut argv = engine.to_vec();
    argv.extend(["presets".into(), "--json".into(), "--model".into(), model.to_string_lossy().into_owned()]);
    let (code, out, err) = run(&argv, None, PROBE_TIMEOUT)?;
    if code != 0 {
        return Err(format!("exit {code}: {}", err.lines().last().unwrap_or("")));
    }
    let p: PresetsOut = serde_json::from_str(out.trim()).map_err(|e| format!("presets --json: {e}"))?;
    let [m] = &p.models[..] else { return Err(format!("presets --json: {} models, not 1", p.models.len())) };
    for (k, v) in &m.presets {
        PresetCheck::deserialize(v).map_err(|e| format!("presets --json: preset {k}: {e}"))?;
    }
    let settings = m.presets.get(&p.default).cloned().ok_or(format!("no preset {:?}", p.default))?;
    Ok((json!({"default": p.default, "settings": settings, "all": m.presets}), m.mtp_found))
}

/// models--ORG--NAME/snapshots/REV -> (ORG/NAME, REV)
fn hf_name(model: &Path) -> (Option<String>, Option<String>) {
    let c: Vec<String> = model.components().map(|c| c.as_os_str().to_string_lossy().into_owned()).collect();
    match &c[..] {
        [.., repo, snaps, rev] if snaps == "snapshots" && repo.starts_with("models--") => {
            (Some(repo["models--".len()..].replacen("--", "/", 1)), Some(rev.clone()))
        }
        _ => (None, None),
    }
}

/// The model section (hashes the drafter weights: cached per model dir for the server)
fn model_section(engine: &[String], model: &Path, mtp_builtin: bool, errs: &mut Vec<String>) -> Value {
    static CACHE: Mutex<Option<(PathBuf, Value)>> = Mutex::new(None);
    if let Some((p, v)) = CACHE.lock().unwrap().as_ref() {
        if p == model {
            return v.clone();
        }
    }
    let (hf_repo, revision) = hf_name(model);
    let cfg = std::fs::read(model.join("config.json"));
    let cfg_v: Value = cfg.as_ref().ok().and_then(|b| serde_json::from_slice(b).ok()).unwrap_or(Value::Null);
    if cfg_v.is_null() {
        errs.push("model: config.json is missing or not JSON".into());
    }
    let q = |k: &str| cfg_v.get("quantization").and_then(|q| q.get(k)).and_then(Value::as_i64);
    let mut bytes = 0u64;
    for e in std::fs::read_dir(model).into_iter().flatten().flatten() {
        if e.file_name().to_string_lossy().ends_with(".safetensors") {
            bytes += std::fs::metadata(e.path()).map(|m| m.len()).unwrap_or(0);
        }
    }
    let (mtp, df) = match drafter_paths(engine, model) {
        Ok(x) => x,
        Err(e) => {
            errs.push(format!("drafters --list: {e}"));
            (None, None)
        }
    };
    let hash = |p: &Path, errs: &mut Vec<String>| match sha256_file(p) {
        Ok(h) => Some(h),
        Err(e) => {
            errs.push(format!("sha256 of a drafter file: {e}"));
            None
        }
    };
    let name = |p: &Path| p.file_name().map(|s| s.to_string_lossy().into_owned());
    let mtp_v = json!({"found": mtp.is_some() || mtp_builtin, "builtin": mtp.is_none() && mtp_builtin,
        "file": mtp.as_deref().and_then(name), "sha256": mtp.as_deref().and_then(|p| hash(p, errs))});
    let df_v = json!({"found": df.is_some(), "dir": df.as_deref().and_then(name),
        "config_sha256": df.as_deref().and_then(|d| hash(&d.join("config.json"), errs)),
        "sha256": df.as_deref().and_then(|d| hash(&d.join("model.safetensors"), errs))});
    let v = json!({"hf_repo": hf_repo, "revision": revision,
        "model_type": cfg_v.get("model_type").and_then(Value::as_str),
        "config_sha256": cfg.ok().map(|b| sha256_hex(&b[..]).unwrap_or_default()),
        "bits": q("bits"), "group_size": q("group_size"),
        "weights_gb": (bytes as f64 / 1e8).round() / 10.0, "mtp": mtp_v, "dflash": df_v});
    *CACHE.lock().unwrap() = Some((model.to_path_buf(), v.clone()));
    v
}

/// The newest Qwen4-35B-A3B MLX snapshot in the Hugging Face cache (4-bit first)
fn default_model() -> Option<PathBuf> {
    let env = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from);
    let hub = env("HF_HUB_CACHE")
        .or_else(|| env("HF_HOME").map(|h| h.join("hub")))
        .or_else(|| env("HOME").map(|h| h.join(".cache/huggingface/hub")))?;
    for repo in MODEL_REPOS {
        let mut snaps: Vec<(std::time::SystemTime, PathBuf)> = std::fs::read_dir(hub.join(repo).join("snapshots"))
            .into_iter()
            .flatten()
            .flatten()
            .filter(|e| e.path().join("config.json").is_file())
            .map(|e| (e.metadata().and_then(|m| m.modified()).unwrap_or(std::time::UNIX_EPOCH), e.path()))
            .collect();
        snaps.sort();
        if let Some((_, p)) = snaps.pop() {
            return Some(p);
        }
    }
    None
}

/// Everything but the sweep: (the report so far, its probe errors). machine.thermal_end and
/// machine.gpu_busy_processes are filled in by finish().
pub fn collect(engine: &[String], model: Option<&Path>) -> (Map<String, Value>, Vec<String>) {
    let mut errs = Vec::new();
    let mut r = Map::new();
    r.insert("report".into(), json!(REPORT));
    r.insert("eryth".into(), eryth_section());
    r.insert("machine".into(), Value::Object(machine_section(&mut errs)));
    let (presets, builtin) = match model.map(|m| presets_section(engine, m)) {
        Some(Ok((v, b))) => (v, b),
        Some(Err(e)) => {
            errs.push(format!("presets: {e}"));
            (Value::Null, false)
        }
        None => (Value::Null, false),
    };
    let mv = model.map(|m| model_section(engine, m, builtin, &mut errs)).unwrap_or(Value::Null);
    r.insert("model".into(), mv);
    r.insert("presets".into(), presets);
    (r, errs)
}

/// Adds the end-of-report probes and the probe errors, then scrubs every string.
pub fn finish(mut r: Map<String, Value>, mut errs: Vec<String>, mut busy: Vec<String>, scrub: &Scrub) -> Value {
    match gpu_busy() {
        Ok(b) => busy.extend(b),
        Err(e) => errs.push(format!("gpu_busy_processes: {e}")),
    }
    busy.sort();
    busy.dedup();
    let thermal = thermal_pressure().map(Value::from).unwrap_or_else(|e| {
        errs.push(format!("thermal_end: {e}"));
        Value::Null
    });
    if let Some(Value::Object(m)) = r.get_mut("machine") {
        m.insert("thermal_end".into(), thermal);
        m.insert("gpu_busy_processes".into(), json!(busy));
        m.insert("probe_errors".into(), json!(errs));
    }
    let mut v = Value::Object(r);
    scrub.value(&mut v);
    v
}

/// The server's GET /report: collect() plus what the running engine reported (protocol.md `info`).
pub fn server_report(engine: &[String], model: &Path, status: Value) -> Value {
    let (mut r, errs) = collect(engine, Some(model));
    r.insert("server".into(), status);
    finish(r, errs, Vec::new(), &Scrub::new(Some(model)))
}

/// `eryth report ...`: returns the exit code
pub fn main(argv: &[String], self_is_engine: bool) -> i32 {
    let (mut model, mut quick, mut out, mut engine) = (None, false, None, None);
    let mut it = argv.iter();
    while let Some(a) = it.next() {
        let mut val = || it.next().cloned().ok_or(format!("missing value for {a}"));
        let r = match a.as_str() {
            "--model" => val().map(|v| model = Some(PathBuf::from(v))),
            "--quick" => Ok(quick = true),
            "--out" => val().map(|v| out = Some(v)),
            // tests: another engine command (shell words), as `eryth server --engine`
            "--engine" => val().and_then(|v| shlex::split(&v).filter(|w| !w.is_empty()).ok_or(format!("--engine {v:?}")))
                .map(|w| engine = Some(w)),
            "-h" | "--help" => {
                println!("{USAGE}");
                return 0;
            }
            _ => Err(format!("unknown argument {a}")),
        };
        if let Err(e) = r {
            eprintln!("{USAGE}\neryth report: {e}");
            return 2;
        }
    }
    let engine = engine.unwrap_or_else(|| crate::server::default_engine(self_is_engine));
    let model = model.or_else(default_model);
    if let Some(m) = &model {
        if !m.join("config.json").is_file() {
            eprintln!("eryth report: {}: no config.json", m.display());
            return 2;
        }
    }
    eprintln!("[eryth report] machine, build and model ...");
    let (mut r, errs) = collect(&engine, model.as_deref());
    let busy = gpu_busy().unwrap_or_default();
    let mtp = r.get("model").and_then(|m| m["mtp"]["found"].as_bool()).unwrap_or(false);
    let sw = match &model {
        Some(m) => {
            let df = drafter_paths(&engine, m).ok().and_then(|p| p.1);
            sweep::run_sweep(&engine, m, mtp, df.as_deref(), if quick { 1 } else { 3 })
        }
        None => sweep::skipped("no model: pass --model DIR (no Qwen4-35B-A3B MLX snapshot in the Hugging Face cache)"),
    };
    r.insert("sweep".into(), sw);
    let rep = finish(r, errs, busy, &Scrub::new(model.as_deref()));
    let text = serde_json::to_string_pretty(&rep).unwrap();
    let path = out.unwrap_or_else(|| {
        let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
        format!("eryth-report-{t}.json")
    });
    println!("{text}");
    if let Err(e) = std::fs::write(&path, format!("{text}\n")) {
        eprintln!("eryth report: cannot write {path}: {e}");
        return 1;
    }
    eprintln!("[eryth report] wrote {path}: paste it into the issue");
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_known_vectors() {
        assert_eq!(sha256_hex(&b""[..]).unwrap(), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
        assert_eq!(sha256_hex(&b"abc"[..]).unwrap(), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    }

    #[test]
    fn the_prompt_is_the_pinned_one() {
        assert_eq!(sha256_hex(PROMPT_IDS.as_bytes()).unwrap(), PROMPT_SHA256);
        let manifest = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../tools/prompt_set/manifest.json"));
        let m: Value = serde_json::from_str(&manifest.unwrap()).unwrap();
        let l = m["lengths"].as_array().unwrap().iter().find(|l| l["length"] == 2048).unwrap();
        assert_eq!(l["ids"]["sha256"], PROMPT_SHA256);
        assert_eq!(PROMPT_IDS.split_whitespace().count() as i64, l["tokens"].as_i64().unwrap());
    }

    #[test]
    fn power_source() {
        assert_eq!(parse_power("Now drawing from 'AC Power'\n -InternalBattery-0").as_deref(), Some("ac"));
        assert_eq!(parse_power("Now drawing from 'Battery Power'").as_deref(), Some("battery"));
        assert_eq!(parse_power("nothing"), None);
    }

    #[test]
    fn gpu_clients_by_pid() {
        let v = json!([{"IOUserClientCreator": "pid 7, WindowServer", "AppUsage": [{"accumulatedGPUTime": 5}, {"accumulatedGPUTime": 6}]},
                       {"IOUserClientCreator": "pid 7, WindowServer", "AppUsage": []},
                       {"IOUserClientCreator": "pid 9, mlx", "AppUsage": [{"accumulatedGPUTime": 1}]},
                       {"IORegistryEntryName": "no creator"}]);
        let m = parse_gpu_clients(&v).unwrap();
        assert_eq!(m[&7], ("WindowServer".to_string(), 11));
        assert_eq!(m[&9].1, 1);
        assert!(parse_gpu_clients(&json!([{"IOUserClientCreator": "pid 1, x", "AppUsage": [{"accumulatedGPUTime": "1"}]}])).is_err());
    }

    #[test]
    fn drafters_list() {
        let (m, d) = parse_drafters("mtp: /a/b.safetensors\ndflash: none\n").unwrap();
        assert_eq!(m.unwrap(), PathBuf::from("/a/b.safetensors"));
        assert!(d.is_none());
        assert!(parse_drafters("mtp: none\n").is_err());
        assert!(parse_drafters("dflash: none\nmtp: none\n").is_err());
    }

    #[test]
    fn hf_snapshot_names() {
        let (r, v) = hf_name(Path::new("/x/hub/models--mlx-community--Qwen4-35B-A3B-4bit/snapshots/abc"));
        assert_eq!((r.as_deref(), v.as_deref()), (Some("mlx-community/Qwen4-35B-A3B-4bit"), Some("abc")));
        assert_eq!(hf_name(Path::new("/x/my-model")), (None, None));
    }

    #[test]
    fn scrub_paths_users_and_hosts() {
        let s = Scrub {
            pairs: vec![("/Users/a/m".into(), "<model>".into()), ("/Users/a".into(), "~".into())],
            hosts: vec!["box.local".into(), "box1".into()],
        };
        assert_eq!(s.text("/Users/a/m/x and /Users/a/y"), "<model>/x and ~/y");
        assert_eq!(s.text("/Users/b/z /Users/Shared/q"), "/Users/<user>/z /Users/Shared/q");
        assert_eq!(s.text("on box.local, box1 and BOX1, not box12 or my-box1"), "on <host>, <host> and <host>, not box12 or my-box1");
        assert_eq!(host_names("k9"), Vec::<String>::new());
        assert_eq!(host_names("abc.local"), ["abc.local"]);
        assert_eq!(host_names("Desk-2.local"), ["Desk-2.local", "Desk-2"]);
    }
}
