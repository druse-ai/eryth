//! `eryth report [--model DIR] [--quick]` and the server's GET /report: what a bug or speed report needs, as one JSON
//! object (docs/report.md; its fields: docs/report-schema.json). Machine, build and model come from this module; the
//! presets, the drafter lookup and the sweep's runs come from the engine binary, run as a child process
//! (`presets --json`, `drafters --list`, one generation per run), and every reply is checked for type before use.
//! The model's engine (Kind), shape and drafters come from its config.json and the engine's own lookup.
//! The output names no path, no host or user name and no prompt of the user's (report_scrub.rs): the model is named
//! by its Hugging Face repo and revision, drafters by file name, and every string is scrubbed.

use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use crate::report_scrub::Scrub;
use crate::report_sweep as sweep;
use std::sync::{mpsc, Arc, Mutex, TryLockError};
use std::time::{Duration, Instant};

pub const REPORT: &str = "eryth-report-v1";
pub(crate) const PROBE_TIMEOUT: Duration = Duration::from_secs(30);
/// how long run() still reads a child's output after it exits (a process it left behind may hold the pipe open)
const EXIT_GRACE: Duration = Duration::from_secs(2);
/// GET /report's limit: a probe or a hash that hangs (a stuck volume) gives an error, not a report that never ends
const REPORT_TIMEOUT: Duration = Duration::from_secs(120);
/// another process counts as GPU-heavy when it used this share of the GPU over the sample
const GPU_BUSY_SHARE: f64 = 0.05;
const GPU_SAMPLE: Duration = Duration::from_secs(1);
/// the default --model, in this order: the newest snapshot of the first repo found in the Hugging Face cache
const MODEL_REPOS: [&str; 3] = [
    "models--mlx-community--Qwen4-35B-A3B-4bit",
    "models--mlx-community--Qwen4-35B-A3B-8bit",
    "models--meta-models--Muse-Glimmer-1.5-30B-INT4",
];

/// The engine the binary runs a model dir with, as src/models.mm picks it: config.json's model_type `muse_glimmer`
/// is Muse Glimmer; anything else (or no readable config.json) goes to the Qwen4 engine.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Qwen4,
    Glimmer,
}

impl Kind {
    pub fn of(model: &Path) -> Kind {
        let cfg: Option<Value> = std::fs::read(model.join("config.json")).ok().and_then(|b| serde_json::from_slice(&b).ok());
        match cfg.as_ref().and_then(|c| c.get("model_type")).and_then(Value::as_str) {
            Some("muse_glimmer") => Kind::Glimmer,
            _ => Kind::Qwen4,
        }
    }
}

const USAGE: &str = "usage: eryth report [--model DIR] [--quick] [--out FILE]
  Prints one JSON report for a bug or speed issue (machine, build, model, presets, and a sweep of the drafting
  modes on a fixed public prompt) and writes it to FILE (default eryth-report-<time>.json). Paste it into the
  issue: it holds no file path, no host name and no prompt of yours (docs/report.md#privacy).
  --model DIR   the model snapshot (default: the newest Qwen4-35B-A3B MLX snapshot in the Hugging Face cache,
                else Muse Glimmer 1.5 INT4's)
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

/// Runs argv to its end or `limit` (then kills it), with `input` on stdin: (exit code, stdout, stderr). Output is
/// read until the child exits plus EXIT_GRACE: a process it left running that holds the pipes open is not waited for.
pub(crate) fn run(argv: &[String], input: Option<&[u8]>, limit: Duration) -> Result<(i32, String, String), String> {
    let (exe, rest) = argv.split_first().ok_or("empty command")?;
    let mut c = Command::new(exe)
        .args(rest)
        .stdin(if input.is_some() { Stdio::piped() } else { Stdio::null() })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("{exe}: {e}"))?;
    if let Some(b) = input {
        let (mut w, b) = (c.stdin.take().unwrap(), b.to_vec());
        std::thread::spawn(move || w.write_all(&b));
    }
    // each pipe is read into a shared buffer by its own thread, which says when it reached the end
    let drain = |r: Option<Box<dyn Read + Send>>| {
        let (buf, (tx, rx)) = (Arc::new(Mutex::new(Vec::new())), mpsc::channel::<()>());
        let b = buf.clone();
        std::thread::spawn(move || {
            let (mut r, mut chunk) = (r, [0u8; 1 << 16]);
            while let Some(r) = r.as_deref_mut() {
                match r.read(&mut chunk) {
                    Ok(0) => break,
                    Ok(n) => b.lock().unwrap_or_else(|e| e.into_inner()).extend_from_slice(&chunk[..n]),
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                    Err(_) => break,
                }
            }
            let _ = tx.send(());
        });
        (buf, rx)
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
    let until = Instant::now() + EXIT_GRACE;
    let text = |(buf, rx): (Arc<Mutex<Vec<u8>>>, mpsc::Receiver<()>)| {
        let _ = rx.recv_timeout(until.saturating_duration_since(Instant::now()));
        let b = buf.lock().unwrap_or_else(|e| e.into_inner());
        String::from_utf8_lossy(&b).into_owned()
    };
    Ok((status.code().unwrap_or(-1), text(out), text(err)))
}

pub(crate) fn sh(argv: &[&str], input: Option<&[u8]>) -> Result<String, String> {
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

/// `ps -A -o pid=,ppid=`: (pid, parent pid) per line
fn parse_ps(out: &str) -> Result<Vec<(i64, i64)>, String> {
    out.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| match l.split_whitespace().map(str::parse::<i64>).collect::<Vec<_>>()[..] {
            [Ok(p), Ok(pp)] => Ok((p, pp)),
            _ => Err(format!("ps: {l:?} is not \"pid ppid\"")),
        })
        .collect()
}

/// `me` and every process below it (the server's engine, the sweep's runs)
fn self_and_children(me: i64, procs: &[(i64, i64)]) -> std::collections::HashSet<i64> {
    let mut mine = std::collections::HashSet::from([me]);
    loop {
        let n = mine.len();
        mine.extend(procs.iter().filter(|(_, pp)| mine.contains(pp)).map(|(p, _)| *p).collect::<Vec<_>>());
        if mine.len() == n {
            return mine;
        }
    }
}

/// names of the other processes (not this one or its children) that used >= GPU_BUSY_SHARE of the GPU over
/// GPU_SAMPLE
fn gpu_busy() -> Result<Vec<String>, String> {
    let a = gpu_clients()?;
    std::thread::sleep(GPU_SAMPLE);
    let b = gpu_clients()?;
    let mine = self_and_children(std::process::id() as i64, &parse_ps(&sh(&["ps", "-A", "-o", "pid=,ppid="], None)?)?);
    let mut names: Vec<String> = b
        .iter()
        .filter(|(pid, (_, ns))| {
            !mine.contains(*pid)
                && (*ns - a.get(pid).map(|x| x.1).unwrap_or(0).min(*ns)) as f64
                    >= GPU_BUSY_SHARE * 1e9 * GPU_SAMPLE.as_secs_f64()
        })
        .map(|(_, (n, _))| n.clone())
        .collect();
    names.sort();
    names.dedup();
    Ok(names)
}

/// efficiency cores from hw.nperflevels and hw.perflevel1.physicalcpu: a CPU with one perf level (some virtual
/// machines) has none, and no perflevel1; any other missing value is a probe error
fn efficiency_cores(nperflevels: Option<i64>, perflevel1: Option<i64>) -> Result<i64, String> {
    match (nperflevels, perflevel1) {
        (_, Some(n)) => Ok(n),
        (Some(1), None) => Ok(0),
        _ => Err("sysctl hw.perflevel1.physicalcpu".into()),
    }
}

fn gpu_cores() -> Result<i64, String> {
    let v: Value = serde_json::from_str(&sh(&["system_profiler", "SPDisplaysDataType", "-json"], None)?)
        .map_err(|e| e.to_string())?;
    let gpus = v.get("SPDisplaysDataType").and_then(Value::as_array).ok_or("no SPDisplaysDataType list")?;
    let g = gpus.iter().find(|g| g.get("sppci_device_type").and_then(Value::as_str) == Some("spdisplays_gpu"));
    let c = g.and_then(|g| g.get("sppci_cores")).and_then(Value::as_str).ok_or("no GPU core count")?;
    c.parse().map_err(|_| format!("GPU core count {c:?} is not a number"))
}

// ------------------------------------------------------------------ privacy: report_scrub.rs
/// the drafters the engine finds for the model: (MTP head file, DFlash dir)
pub type Drafters = (Option<PathBuf>, Option<PathBuf>);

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
    let eff = efficiency_cores(sysctl_int("hw.nperflevels"), sysctl_int("hw.perflevel1.physicalcpu"));
    probe("cpu_efficiency_cores", eff.map(Value::from), errs);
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

/// `drafters --model DIR --list`: exactly the lines "mtp: X" and "dflash: Y" (a path, or none); for Muse Glimmer,
/// which has no MTP head, exactly the line "dflash: Y"
fn parse_drafters(out: &str, kind: Kind) -> Result<Drafters, String> {
    let l: Vec<&str> = out.lines().collect();
    let get = |i: usize, k: &str| {
        let v = l.get(i).and_then(|s| s.strip_prefix(k)).ok_or(format!("line {} is not \"{k}...\"", i + 1))?;
        Ok::<_, String>((v != "none").then(|| PathBuf::from(v)))
    };
    let want = if kind == Kind::Glimmer { 1 } else { 2 };
    if l.len() != want {
        return Err(format!("{} lines, not {want}", l.len()));
    }
    match kind {
        Kind::Glimmer => Ok((None, get(0, "dflash: ")?)),
        Kind::Qwen4 => Ok((get(0, "mtp: ")?, get(1, "dflash: ")?)),
    }
}

/// what the engine loads for this model without flags: (MTP head file, DFlash dir)
fn drafter_paths(engine: &[String], model: &Path, kind: Kind) -> Result<Drafters, String> {
    let mut argv = engine.to_vec();
    argv.extend(["drafters".into(), "--model".into(), model.to_string_lossy().into_owned(), "--list".into()]);
    match run(&argv, None, PROBE_TIMEOUT)? {
        (0, out, _) => parse_drafters(&out, kind),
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

/// `f`'s result for `key`, kept in `cache` only when `f` added no error to `errs` (a failure is computed again
/// next time). The lock is not held while `f` runs: a hash that hangs (a stuck volume) holds up no other caller.
/// Callers that race for the first result each compute it (server_report makes one report at a time), and the first
/// result kept stays: a late one, from a report given up on, does not replace it.
fn cached<K: PartialEq, T: Clone>(
    cache: &Mutex<Option<(K, T)>>,
    key: K,
    errs: &mut Vec<String>,
    f: impl FnOnce(&mut Vec<String>) -> T,
) -> T {
    let lock = || cache.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, v)) = lock().as_ref().filter(|(k, _)| *k == key) {
        return v.clone();
    }
    let n = errs.len();
    let v = f(errs);
    if errs.len() == n {
        let mut c = lock();
        if !c.as_ref().is_some_and(|(k, _)| *k == key) {
            *c = Some((key, v.clone()));
        }
    }
    v
}

/// The model section and the drafters found (it hashes the drafter weights: kept for the server, see cached())
fn model_section(engine: &[String], model: &Path, mtp_builtin: bool, errs: &mut Vec<String>) -> (Value, Drafters) {
    static CACHE: Mutex<Option<((PathBuf, bool), (Value, Drafters))>> = Mutex::new(None);
    cached(&CACHE, (model.to_path_buf(), mtp_builtin), errs, |errs| model_uncached(engine, model, mtp_builtin, errs))
}

/// the size of the model's *.safetensors files; an error names the file (by name only)
fn weights_bytes(model: &Path) -> Result<u64, String> {
    let mut bytes = 0u64;
    for e in std::fs::read_dir(model).map_err(|e| format!("model: list the weights: {e}"))? {
        let e = e.map_err(|e| format!("model: list the weights: {e}"))?;
        let name = e.file_name().to_string_lossy().into_owned();
        if name.ends_with(".safetensors") {
            bytes += std::fs::metadata(e.path()).map_err(|err| format!("model: size of {name}: {err}"))?.len();
        }
    }
    Ok(bytes)
}

/// config.json's shape fields: those of `text_config` when it has one (a multimodal checkpoint), else the top level's
fn shape(cfg: &Value) -> Value {
    let tc = cfg.get("text_config").filter(|t| t.is_object()).unwrap_or(cfg);
    let int = |k: &str| tc.get(k).and_then(Value::as_i64);
    json!({"layers": int("num_hidden_layers"), "hidden_size": int("hidden_size"), "vocab_size": int("vocab_size"),
           "experts": int("num_experts")})
}

fn model_uncached(engine: &[String], model: &Path, mtp_builtin: bool, errs: &mut Vec<String>) -> (Value, Drafters) {
    let (hf_repo, revision) = hf_name(model);
    let cfg = std::fs::read(model.join("config.json"));
    let cfg_v: Value = cfg.as_ref().ok().and_then(|b| serde_json::from_slice(b).ok()).unwrap_or(Value::Null);
    if cfg_v.is_null() {
        errs.push("model: config.json is missing or not JSON".into());
    }
    // MLX checkpoints say `quantization`, others (Muse Glimmer's INT4) `quantization_config`
    let quant = cfg_v.get("quantization").or_else(|| cfg_v.get("quantization_config"));
    let q = |k: &str| quant.and_then(|q| q.get(k)).and_then(Value::as_i64);
    let weights_gb = weights_bytes(model).map(|b| (b as f64 / 1e8).round() / 10.0).map_err(|e| errs.push(e)).ok();
    let config_sha256 = match &cfg {
        Ok(b) => sha256_hex(&b[..]).map_err(|e| errs.push(format!("model: sha256 of config.json: {e}"))).ok(),
        Err(_) => None,
    };
    let (mtp, df) = match drafter_paths(engine, model, Kind::of(model)) {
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
        "shape": shape(&cfg_v), "config_sha256": config_sha256, "bits": q("bits"), "group_size": q("group_size"),
        "weights_gb": weights_gb, "mtp": mtp_v, "dflash": df_v});
    (v, (mtp, df))
}

/// The newest snapshot of the first of MODEL_REPOS in the Hugging Face cache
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

/// Everything but the sweep: (the report so far, its probe errors, the drafters found). machine.thermal_end and
/// machine.gpu_busy_processes are filled in by finish().
pub fn collect(engine: &[String], model: Option<&Path>) -> (Map<String, Value>, Vec<String>, Drafters) {
    let mut errs = Vec::new();
    let mut r = Map::new();
    r.insert("report".into(), json!(REPORT));
    r.insert("eryth".into(), eryth_section());
    r.insert("machine".into(), Value::Object(machine_section(&mut errs)));
    // Muse Glimmer has no presets: its engine reports preset none (docs/muse-glimmer.md), so `presets` isn't asked
    let (presets, builtin) = match model.map(|m| (m, Kind::of(m))) {
        Some((_, Kind::Glimmer)) => (json!({"default": "none", "settings": null, "all": {}}), false),
        Some((m, Kind::Qwen4)) => match presets_section(engine, m) {
            Ok((v, b)) => (v, b),
            Err(e) => {
                errs.push(format!("presets: {e}"));
                (Value::Null, false)
            }
        },
        None => (Value::Null, false),
    };
    let (mv, drafters) =
        model.map(|m| model_section(engine, m, builtin, &mut errs)).unwrap_or((Value::Null, (None, None)));
    r.insert("model".into(), mv);
    r.insert("presets".into(), presets);
    (r, errs, drafters)
}

/// machine.gpu_busy_processes from the samples taken: null when one failed (its error goes to probe_errors), since
/// a missing reading is not an idle GPU
fn busy_value(samples: Vec<(&str, Result<Vec<String>, String>)>, errs: &mut Vec<String>) -> Value {
    let mut names = Vec::new();
    let mut failed = false;
    for (when, s) in samples {
        match s {
            Ok(b) => names.extend(b),
            Err(e) => {
                errs.push(format!("gpu_busy_processes ({when}): {e}"));
                failed = true;
            }
        }
    }
    names.sort();
    names.dedup();
    if failed {
        Value::Null
    } else {
        json!(names)
    }
}

/// Adds the end-of-report probes and the probe errors, then scrubs every string. `start`: the GPU sample taken
/// before the sweep, if one was.
pub fn finish(
    mut r: Map<String, Value>,
    mut errs: Vec<String>,
    start: Option<Result<Vec<String>, String>>,
    scrub: &Scrub,
) -> Value {
    let mut samples: Vec<(&str, Result<Vec<String>, String>)> = start.map(|s| ("start", s)).into_iter().collect();
    samples.push(("end", gpu_busy()));
    let busy = busy_value(samples, &mut errs);
    let thermal = thermal_pressure().map(Value::from).unwrap_or_else(|e| {
        errs.push(format!("thermal_end: {e}"));
        Value::Null
    });
    if let Some(Value::Object(m)) = r.get_mut("machine") {
        m.insert("thermal_end".into(), thermal);
        m.insert("gpu_busy_processes".into(), busy);
        m.insert("probe_errors".into(), json!(errs));
    }
    let mut v = Value::Object(r);
    scrub.value(&mut v);
    v
}

/// One report at a time under `lock`, made by `make` on its own thread: (503, busy) while another is being made;
/// (504, the error) when `make` takes longer than `limit` (a probe or a hash that hangs), the lock then released, so
/// a stuck report never blocks the next. A report that panicked gives 500.
fn one_at_a_time(lock: &Mutex<()>, limit: Duration, make: impl FnOnce() -> Value + Send + 'static) -> (u16, Value) {
    let err = |code: u16, message: String, kind: &str| {
        (code, json!({"error": {"code": code, "message": message, "type": kind}}))
    };
    let _one = match lock.try_lock() {
        Ok(g) => g,
        Err(TryLockError::Poisoned(p)) => p.into_inner(),
        Err(TryLockError::WouldBlock) => {
            return err(503, "a report is being made: try again in a few seconds".into(), "unavailable_error");
        }
    };
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(make());
    });
    match rx.recv_timeout(limit) {
        Ok(v) => (200, v),
        Err(mpsc::RecvTimeoutError::Timeout) => {
            let m = format!("report: not done after {} s (a probe or a file hash hangs); try again", limit.as_secs());
            err(504, m, "timeout_error")
        }
        Err(mpsc::RecvTimeoutError::Disconnected) => {
            err(500, "report: failed (see the server log)".into(), "server_error")
        }
    }
}

/// The server's GET /report: (HTTP status, body). collect() plus what the running engine reported (protocol.md
/// `info`), one at a time and within REPORT_TIMEOUT (one_at_a_time()). `model`: canonical (server.rs).
pub fn server_report(engine: &[String], model: &Path, status: Value) -> (u16, Value) {
    static ONE: Mutex<()> = Mutex::new(());
    one_at_a_time(&ONE, REPORT_TIMEOUT, server_job(engine, model, status))
}

fn server_job(engine: &[String], model: &Path, status: Value) -> impl FnOnce() -> Value + Send + 'static {
    let (engine, model) = (engine.to_vec(), model.to_path_buf());
    move || {
        let (mut r, errs, drafters) = collect(&engine, Some(&model));
        r.insert("server".into(), status);
        finish(r, errs, None, &Scrub::new(Some(&model), &drafters))
    }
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
    // canonical before the engine or the scrubber sees it: a relative --model would be in their text as given
    let model = model.or_else(default_model).map(|m| std::fs::canonicalize(&m).unwrap_or(m));
    if let Some(m) = &model {
        if !m.join("config.json").is_file() {
            eprintln!("eryth report: {}: no config.json", m.display());
            return 2;
        }
    }
    eprintln!("[eryth report] machine, build and model ...");
    let (mut r, errs, drafters) = collect(&engine, model.as_deref());
    let busy = gpu_busy();
    let mtp = r.get("model").and_then(|m| m["mtp"]["found"].as_bool()).unwrap_or(false);
    let sw = match &model {
        Some(m) => sweep::run_sweep(&engine, m, Kind::of(m), mtp, drafters.1.as_deref(), if quick { 1 } else { 3 }),
        None => sweep::skipped(
            Kind::Qwen4,
            "no model: pass --model DIR (no Qwen4-35B-A3B or Muse Glimmer snapshot in the Hugging Face cache)",
        ),
    };
    r.insert("sweep".into(), sw);
    let rep = finish(r, errs, Some(busy), &Scrub::new(model.as_deref(), &drafters));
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
    #[test]
    fn one_perf_level_has_no_efficiency_cores() {
        assert_eq!(super::efficiency_cores(Some(1), None), Ok(0));
        assert_eq!(super::efficiency_cores(Some(2), Some(4)), Ok(4));
        assert!(super::efficiency_cores(Some(2), None).is_err());
        assert!(super::efficiency_cores(None, None).is_err());
    }

    use super::*;

    #[test]
    fn sha256_known_vectors() {
        assert_eq!(sha256_hex(&b""[..]).unwrap(), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
        assert_eq!(sha256_hex(&b"abc"[..]).unwrap(), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    }

    #[test]
    fn the_prompts_are_the_pinned_ones() {
        // each model's 2K prompt is the one its manifest pins (built with that model's tokenizer)
        for (kind, manifest) in [(Kind::Qwen4, "manifest.json"), (Kind::Glimmer, "glimmer_manifest.json")] {
            let p = sweep::prompt(kind);
            assert_eq!(sha256_hex(p.ids.as_bytes()).unwrap(), p.sha256, "{kind:?}");
            let path = format!("{}/../tools/prompt_set/{manifest}", env!("CARGO_MANIFEST_DIR"));
            let m: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
            let l = m["lengths"].as_array().unwrap().iter().find(|l| l["length"] == 2048).unwrap();
            assert_eq!(l["ids"]["sha256"], p.sha256, "{kind:?}");
            assert_eq!(p.ids.split_whitespace().count() as i64, l["tokens"].as_i64().unwrap(), "{kind:?}");
        }
    }

    #[test]
    fn the_engine_follows_config_json() {
        let d = std::env::temp_dir().join(format!("eryth-kind-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let kind = |cfg: &str| {
            std::fs::write(d.join("config.json"), cfg).unwrap();
            Kind::of(&d)
        };
        let got = [kind(r#"{"model_type": "muse_glimmer"}"#), kind(r#"{"model_type": "qwen4_moe"}"#), kind("{"), kind("[]")];
        std::fs::remove_dir_all(&d).unwrap();
        assert_eq!(got, [Kind::Glimmer, Kind::Qwen4, Kind::Qwen4, Kind::Qwen4]);
        assert_eq!(Kind::of(&d), Kind::Qwen4, "no config.json: the Qwen4 engine, as src/models.mm");
    }

    #[test]
    fn shapes_come_from_config_json() {
        let glimmer = json!({"model_type": "muse_glimmer", "quantization_config": {"bits": 4, "group_size": 256},
            "text_config": {"num_hidden_layers": 52, "hidden_size": 6656, "vocab_size": 202048}});
        assert_eq!(shape(&glimmer), json!({"layers": 52, "hidden_size": 6656, "vocab_size": 202048, "experts": null}));
        let flat = json!({"num_hidden_layers": 40, "hidden_size": 2048, "vocab_size": 248320, "num_experts": 256});
        assert_eq!(shape(&flat), json!({"layers": 40, "hidden_size": 2048, "vocab_size": 248320, "experts": 256}));
        assert_eq!(shape(&Value::Null)["layers"], Value::Null);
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
        let (m, d) = parse_drafters("mtp: /a/b.safetensors\ndflash: none\n", Kind::Qwen4).unwrap();
        assert_eq!(m.unwrap(), PathBuf::from("/a/b.safetensors"));
        assert!(d.is_none());
        assert!(parse_drafters("mtp: none\n", Kind::Qwen4).is_err());
        assert!(parse_drafters("dflash: none\nmtp: none\n", Kind::Qwen4).is_err());
        // Muse Glimmer: its DFlash 2 drafter only
        let (m, d) = parse_drafters("dflash: /a/G-assistant\n", Kind::Glimmer).unwrap();
        assert_eq!((m, d), (None, Some(PathBuf::from("/a/G-assistant"))));
        assert_eq!(parse_drafters("dflash: none\n", Kind::Glimmer).unwrap(), (None, None));
        assert!(parse_drafters("mtp: none\ndflash: none\n", Kind::Glimmer).is_err());
        assert!(parse_drafters("mtp: none\n", Kind::Glimmer).is_err());
    }

    #[test]
    fn hf_snapshot_names() {
        let (r, v) = hf_name(Path::new("/x/hub/models--mlx-community--Qwen4-35B-A3B-4bit/snapshots/abc"));
        assert_eq!((r.as_deref(), v.as_deref()), (Some("mlx-community/Qwen4-35B-A3B-4bit"), Some("abc")));
        assert_eq!(hf_name(Path::new("/x/my-model")), (None, None));
    }

    #[test]
    fn a_child_that_leaves_a_process_holding_its_output_is_not_waited_for() {
        // the child exits at once; the sleep it started keeps stdout and stderr open for 20 s
        let argv: Vec<String> =
            ["sh", "-c", "echo done; sleep 20 & echo $! >&2"].iter().map(|s| s.to_string()).collect();
        let t0 = Instant::now();
        let (code, out, err) = run(&argv, None, Duration::from_secs(60)).unwrap();
        let took = t0.elapsed();
        if let Ok(pid) = err.trim().parse::<i32>() {
            unsafe { libc::kill(pid, libc::SIGKILL) };
        }
        assert_eq!((code, out.as_str()), (0, "done\n"));
        assert!(took < EXIT_GRACE + Duration::from_secs(2), "waited {took:?} for the process left behind");
    }

    #[test]
    fn a_report_that_hangs_gives_an_error_and_frees_the_lock() {
        // the engine names an MTP head that is a FIFO with no writer: hashing it blocks, as on a stuck volume
        let d = std::env::temp_dir().join(format!("eryth-hang-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let fifo = d.join("mtp.safetensors");
        let c = CString::new(fifo.to_string_lossy().as_bytes()).unwrap();
        assert_eq!(unsafe { libc::mkfifo(c.as_ptr(), 0o600) }, 0);
        let script =
            format!("case $1 in drafters) printf 'mtp: %s\\ndflash: none\\n' '{}';; *) exit 1;; esac", fifo.display());
        let engine: Vec<String> = ["sh".into(), "-c".into(), script, "sh".into()].to_vec();
        let lock = Mutex::new(());
        let t0 = Instant::now();
        let (code, v) = one_at_a_time(&lock, Duration::from_secs(3), server_job(&engine, &d, Value::Null));
        let took = t0.elapsed();
        // the hash is still stuck. The FIFO moves aside, a readable file takes its place, and a second report of the
        // same model dir (as the server's is) is made
        let stuck = d.join("stuck");
        std::fs::rename(&fifo, &stuck).unwrap();
        std::fs::write(&fifo, "mtp head").unwrap();
        let (code2, v2) = one_at_a_time(&lock, Duration::from_secs(30), server_job(&engine, &d, Value::Null));
        // lets the stuck hash end (O_NONBLOCK: an error, not a wait, when nothing reads the FIFO)
        let mut w = std::fs::OpenOptions::new();
        drop(std::os::unix::fs::OpenOptionsExt::custom_flags(w.write(true), libc::O_NONBLOCK).open(&stuck));
        std::fs::remove_dir_all(&d).unwrap();
        assert_eq!(code, 504, "{v}");
        assert!(v["error"]["message"].as_str().unwrap().contains("not done after 3 s"), "{v}");
        assert!(took < Duration::from_secs(5), "{took:?}");
        assert_eq!(code2, 200, "the stuck report blocks the next: {v2}");
        assert_eq!(v2["model"]["mtp"]["sha256"], sha256_hex(&b"mtp head"[..]).unwrap());
        // the next report goes ahead; one that panics gives 500 and frees the lock too
        assert_eq!(one_at_a_time(&lock, Duration::from_secs(5), || json!({"ok": 1})), (200, json!({"ok": 1})));
        assert_eq!(one_at_a_time(&lock, Duration::from_secs(5), || panic!("a report that fails")).0, 500);
        assert_eq!(one_at_a_time(&lock, Duration::from_secs(5), || json!(2)).0, 200);
    }

    #[test]
    fn the_server_makes_one_report_at_a_time() {
        // through server_report itself, with an engine whose every probe takes a second
        let engine: Vec<String> = ["sh", "-c", "sleep 1; exit 1"].iter().map(|s| s.to_string()).collect();
        let model = std::env::temp_dir().join(format!("eryth-one-{}", std::process::id()));
        let (first, second) = std::thread::scope(|sc| {
            let a = sc.spawn(|| server_report(&engine, &model, Value::Null));
            std::thread::sleep(Duration::from_millis(300));
            let b = server_report(&engine, &model, Value::Null);
            (a.join().unwrap(), b)
        });
        assert_eq!(first.0, 200, "{}", first.1);
        assert_eq!((second.0, &second.1["error"]["type"]), (503, &json!("unavailable_error")));
        assert_eq!(server_report(&engine, &model, Value::Null).0, 200, "free again once the first is done");
    }

    #[test]
    fn a_failed_size_is_an_error() {
        let d = std::env::temp_dir().join(format!("eryth-size-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("a.safetensors"), [0u8; 10]).unwrap();
        std::fs::write(d.join("b.json"), [0u8; 99]).unwrap();
        assert_eq!(weights_bytes(&d), Ok(10));
        std::os::unix::fs::symlink(d.join("gone"), d.join("c.safetensors")).unwrap();
        let e = weights_bytes(&d).unwrap_err();
        std::fs::remove_dir_all(&d).unwrap();
        assert!(e.starts_with("model: size of c.safetensors: "), "{e}");
        assert!(weights_bytes(&d).unwrap_err().starts_with("model: list the weights: "));
    }

    #[test]
    fn a_computation_that_hangs_does_not_hold_the_cache() {
        static CACHE: Mutex<Option<(u8, u32)>> = Mutex::new(None);
        let ((entered, entry), (release, stuck)) = (mpsc::channel(), mpsc::channel::<()>());
        let first = std::thread::spawn(move || {
            cached(&CACHE, 1, &mut Vec::new(), |_| {
                entered.send(()).unwrap();
                let _ = stuck.recv();
                1
            })
        });
        entry.recv().unwrap();
        let (done, result) = mpsc::channel();
        std::thread::spawn(move || done.send(cached(&CACHE, 1, &mut Vec::new(), |_| 2)));
        let second = result.recv_timeout(Duration::from_secs(5));
        release.send(()).unwrap();
        assert_eq!(second, Ok(2), "the second caller waited for the stuck one");
        assert_eq!(first.join().unwrap(), 1);
        assert_eq!(cached(&CACHE, 1, &mut Vec::new(), |_| 3), 2, "the late result does not replace the kept one");
    }

    #[test]
    fn the_cache_keeps_only_a_success() {
        let cache: Mutex<Option<(u8, u32)>> = Mutex::new(None);
        let calls = std::sync::atomic::AtomicU32::new(0);
        let fail = |e: &mut Vec<String>| {
            calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            e.push("drafters --list: exit 1".into());
            0
        };
        let (mut e1, mut e2) = (Vec::new(), Vec::new());
        cached(&cache, 1, &mut e1, fail);
        cached(&cache, 1, &mut e2, fail);
        let n = || calls.load(std::sync::atomic::Ordering::SeqCst);
        assert_eq!((e1.len(), e2.len(), n()), (1, 1, 2), "a failure is not kept");
        assert_eq!(cached(&cache, 1, &mut Vec::new(), |_| 9), 9);
        assert_eq!((cached(&cache, 1, &mut e1, fail), n()), (9, 2), "kept: not computed again");
        assert_eq!(cached(&cache, 2, &mut Vec::new(), |_| 5), 5, "another model dir is computed");
    }

    #[test]
    fn a_failed_gpu_sample_gives_null() {
        let mut errs = Vec::new();
        let ok = |v: &[&str]| Ok(v.iter().map(|s| s.to_string()).collect());
        assert_eq!(busy_value(vec![("start", ok(&["b", "a"])), ("end", ok(&["a"]))], &mut errs), json!(["a", "b"]));
        assert_eq!(busy_value(vec![("start", Err("ioreg: exit 1".into())), ("end", ok(&["a"]))], &mut errs), Value::Null);
        assert_eq!(busy_value(vec![("end", Err("plutil: exit 1".into()))], &mut errs), Value::Null);
        assert_eq!(errs, ["gpu_busy_processes (start): ioreg: exit 1", "gpu_busy_processes (end): plutil: exit 1"]);
    }

    #[test]
    fn own_children_are_not_other_gpu_processes() {
        let ps = parse_ps("  1     0\n 50     1\n 51    50\n 52    51\n 60     1\n").unwrap();
        let mine = self_and_children(50, &ps);
        assert_eq!(mine, [50, 51, 52].into_iter().collect());
        assert!(parse_ps("1 0\nx 1\n").is_err());
        assert!(parse_ps("1\n").is_err());
    }
}
