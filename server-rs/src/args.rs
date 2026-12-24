//! The options of `eryth server`.

use crate::vision;

pub const USAGE: &str = "\
usage: eryth server --model DIR [--preset fastest|balanced|fast-lossy|max-context|exact|none] [--host HOST] [--port PORT]
                    [--ctx N|auto] [--kv {8,16}] [--spec N | --mtp K] [--mtp-weights FILE|off] [--dflash DIR|off]
                    [--exact-plain] [--fast-accept M] [--engine CMD] [--engine-args ARGS] [--engine-log FILE]
                    [--model-id ID] [--snapshots K] [--snapshot-gb GB] [--stats-log FILE] [--cache-generated]
                    [--max-queue N] [--max-connections N] [--http-timeout S] [--keep-alive S] [--image-max-pixels N]
                    [--image-min-pixels N] [--voices-dir DIR] [--gains FILE]
                    [--first-chunk N] [--stream-chunk N]
                    [--log-requests | --no-log-requests]
                    [--unix PATH] [--tls] [--secure-dir DIR] [--purge-idle S]

OpenAI-compatible chat server for the eryth Metal engine (docs/server.md).
POST /v1/chat/completions, GET /v1/models, GET /props (the preset and its settings), GET /health (503 until the
engine has loaded).

options:
  --model DIR         model snapshot dir (chat_template.jinja, tokenizer.json, weights)
  --preset NAME       engine settings in one word (`eryth presets` shows each on this Mac; fast-lossy is LOSSY at 4
                      bits with the MTP head, and balanced elsewhere);
                      default: the engine's, balanced. --ctx, --kv and the draft flags below override it
  --engine CMD        engine command (shell words); 'serve --model M --ctx N' is appended.
                      Default: this eryth binary
  --engine-args ARGS  extra engine args after --ctx (shell words)
  --engine-log FILE   append engine stderr here (default: our stderr)
  --ctx N|auto        engine KV context in tokens, or auto (native 1M capped by the GPU working set; default)
  --kv {8,16}         engine KV cache bits: 16 = bf16 (engine default), 8 = q8_0 (~42% fewer bytes/token)
  --host HOST         default 127.0.0.1
  --port PORT         default 8104
  --model-id ID       id reported by /v1/models (default: the model dir name)
  --snapshots K       prompt snapshots kept (newest K, default 4)
  --snapshot-gb GB    also evict snapshots beyond this many GB (0 = off, default)
  --spec N            prompt-lookup draft length passed to generate, up to 3 (0 = no drafts); replaces the preset's
                      drafts
  --mtp K             MTP speculative decoding: up to K (1-3) drafts per pass from the model's MTP head (0 = no
                      drafts); replaces the preset's drafts. Greedy output is the plain greedy output, sampled
                      output follows the model's distribution
  --mtp-weights FILE  the MTP head for the engine, or off (default: found by the preset; `eryth drafters --model DIR`)
  --dflash DIR        the DFlash drafter for the engine, or off (default: found by the preset)
  --exact-plain       no drafting unless --mtp K (the exact preset, or no drafter loaded with another preset)
  --fast-accept M     LOSSY above 0 where a drafter runs: greedy requests also keep a draft within M logits of the
                      top token (a finite number >= 0; default: the preset's, 2 in fast-lossy at 4 bits with the MTP
                      head, else 0)
  --stats-log FILE    append one JSON line per request (timings, cache) here
  --cache-generated   also reuse the engine state holding a reply's generated tokens for the next turn
                      (faster agent turns, but NOT exact: decode and prefill arithmetic differ, so the next
                      answer can differ from a fresh engine's); default: exact caching, prompts only
  --max-queue N       requests waiting beyond this get HTTP 503 (default 64)
  --max-connections N connections beyond this get HTTP 503 (default 256)
  --http-timeout S    close a connection that stalls this long while its request is read (or between requests), or
                      while it should read our reply (default 60; waiting for the model does not count)
  --keep-alive S      close a connection that has sent no new request for this long, or has not finished sending
                      a request's headers in this long (default 300)
  --image-max-pixels N  shrink larger images in requests to N pixels (default 4194304; a token is 1024 of them with
                      Qwen4, 784 with Muse Glimmer, and Qwen4's own limit is 16777216, Glimmer's 4096 tokens; the
                      time an image takes grows faster than its pixels)
  --image-min-pixels N  enlarge smaller images to N pixels (Qwen4 only; default: the model's own 65536). Qwen4 misreads
                      text in small images: 524288 helps, at the price of more tokens per image (docs/vision.md)
  --log-requests      one status line per request on stderr (time, prompt, cache, prefill and decode speed,
                      drafter acceptance, finish, clients that leave). Default: on when stderr is a terminal;
  --no-log-requests   env ERYTH_LOG=0|1 decides when neither flag is given
  --voices-dir DIR    voice library directory for Breeze TTS 2 (repeatable; reads voices.json)
  --gains FILE        per-voice loudness table JSON for Breeze TTS 2 (default: first --voices-dir/gains.json)
  --first-chunk N     frames in first streaming audio chunk (1-8, default 1 = 80 ms)
  --stream-chunk N    frames in steady streaming audio chunks (1-8, default 4 = 320 ms)

secure mode (docs/secure-channel.md): with --unix, --tls or both, plain HTTP is off
  --unix PATH         listen on this Unix socket, which only your user account can open; no TCP port without --tls
  --tls               TLS 1.3 on --host/--port for clients paired with `eryth pair`; `eryth clients` lists them
  --secure-dir DIR    keys and paired clients (default ~/.eryth/secure)
  --purge-idle S      purge a client's prompt cache after S seconds without a request (default 900, 0 = never)";

#[derive(Clone, Debug)]
pub struct Args {
    pub model: String,
    pub engine: Option<String>,
    pub engine_args: String,
    pub engine_log: Option<String>,
    pub ctx: String,
    pub kv: Option<u32>,
    pub host: String,
    pub port: u16,
    pub model_id: Option<String>,
    pub snapshots: usize,
    pub snapshot_gb: f64,
    /// None: the engine's default (balanced)
    pub preset: Option<String>,
    /// drafts for every request; with neither set, the engine's preset picks the drafter
    pub spec: Option<i64>,
    pub mtp: Option<i64>,
    pub mtp_weights: Option<String>,
    pub dflash: Option<String>,
    pub stats_log: Option<String>,
    pub cache_generated: bool,
    /// --exact-plain: the engine drafts only when asked (--mtp K)
    pub exact_plain: bool,
    pub max_queue: usize,
    pub max_connections: usize,
    pub http_timeout: f64,
    /// --keep-alive: idle time between requests (and time for a request's headers) before a connection is closed
    pub keep_alive: f64,
    /// --fast-accept M: the engine's relaxed acceptance margin (lossy above 0); None: the preset's
    pub fast_accept: Option<f64>,
    /// --image-min-pixels, 0: the model's own
    pub image_min_pixels: u64,
    /// --image-max-pixels
    pub image_max_pixels: u64,
    /// --log-requests / --no-log-requests (None: ERYTH_LOG, else whether stderr is a terminal)
    pub log_requests: Option<bool>,
    /// /test/* endpoints for server/tests (the Python tests read the server's internals through them)
    pub test_hooks: bool,
    /// JSON-lines access to the chat formatting for server/tests, no HTTP, no engine
    pub harness: bool,
    /// Breeze TTS 2 speech server options (--voices-dir repeatable, --gains, streaming chunk sizes)
    pub voices_dirs: Vec<String>,
    pub gains: Option<String>,
    pub first_chunk: usize,
    pub stream_chunk: usize,
    /// secure mode: --unix PATH, --tls, --secure-dir, --purge-idle (seconds, 0: never)
    pub unix: Option<String>,
    pub tls: bool,
    pub secure_dir: Option<String>,
    pub purge_idle: f64,
}

impl Args {
    /// No plain HTTP: chats come over a Unix socket or TLS (docs/secure-channel.md)
    pub fn secure(&self) -> bool {
        self.unix.is_some() || self.tls
    }

    /// --spec or --mtp was given (0 included): the preset's drafter is not used
    pub fn draft_flags(&self) -> bool {
        self.spec.is_some() || self.mtp.is_some()
    }

    /// what the engine gets after --ctx
    pub fn engine_flags(&self) -> Vec<String> {
        let mut v = Vec::new();
        let mut add = |f: &str, x: String| v.extend([f.to_string(), x]);
        if let Some(p) = &self.preset {
            add("--preset", p.clone());
        }
        // the engine reports the settings (/props) of the drafts every request asks for
        if let Some(k) = self.mtp.filter(|k| *k > 0) {
            add("--mtp", k.to_string());
        }
        // with draft flags, weights no request would use are not loaded
        let off = |unused: bool| (self.draft_flags() && unused).then(|| "off".to_string());
        if let Some(d) = self.dflash.clone().or_else(|| off(true)) {
            add("--dflash", d);
        }
        if let Some(w) = self.mtp_weights.clone().or_else(|| off(self.mtp.unwrap_or(0) == 0)) {
            add("--mtp-weights", w);
        }
        if let Some(k) = self.kv {
            add("--kv", k.to_string());
        }
        if let Some(m) = self.fast_accept {
            add("--fast-accept", m.to_string());
        }
        if self.exact_plain {
            v.push("--exact-plain".into());
        }
        if self.secure() {
            v.push("--private".into());
        }
        v.extend(shlex::split(&self.engine_args).unwrap_or_default());
        v
    }
}

pub const PRESETS: [&str; 6] = ["fastest", "balanced", "fast-lossy", "max-context", "exact", "none"];

/// Engine options that change speed only, and how many values each takes: the ones --engine-args may hold in secure
/// mode. Any other could write or show what a chat says.
const PRIVATE_ENGINE_ARGS: [(&str, usize); 9] = [
    ("--exact-plain", 0),
    ("--fast-exact", 0),
    ("--fast-verify", 1),
    ("--no-fast-exact", 0),
    ("--no-nax", 0),
    ("--nsg", 1),
    ("--pld", 1),
    ("--quiet", 0),
    ("--tune", 1),
];

/// What goes together in secure mode (docs/secure-channel.md, Server options).
fn check_secure(a: &Args, tcp_flag: Option<&str>, secure_flag: Option<&str>) -> Result<(), String> {
    if !a.secure() {
        return match secure_flag {
            Some(f) => Err(format!("argument {f}: only with --unix or --tls")),
            None => Ok(()),
        };
    }
    if let (false, Some(f)) = (a.tls, tcp_flag) {
        return Err(format!("argument {f}: --unix opens no TCP port, and a secure server serves no plain HTTP; add --tls"));
    }
    for (f, given) in [
        ("--engine-log", a.engine_log.is_some()),
        ("--stats-log", a.stats_log.is_some()),
        ("--test-hooks", a.test_hooks),
    ] {
        if given {
            return Err(format!("argument {f}: not with --unix or --tls: it writes down or shows what chats say, or when"));
        }
    }
    let words = shlex::split(&a.engine_args).ok_or("argument --engine-args: cannot be split into words")?;
    let mut it = words.iter();
    while let Some(w) = it.next() {
        let Some((_, values)) = PRIVATE_ENGINE_ARGS.iter().find(|(f, _)| f == w) else {
            return Err(format!("argument --engine-args: {w} is not one of the speed settings allowed with --unix or --tls"));
        };
        it.by_ref().take(*values).for_each(drop);
    }
    Ok(())
}

pub enum Parsed {
    Run(Box<Args>),
    Help,
}

pub fn parse_args(argv: &[String]) -> Result<Parsed, String> {
    let mut a = Args {
        model: String::new(),
        engine: None,
        engine_args: String::new(),
        engine_log: None,
        ctx: "auto".into(),
        kv: None,
        host: "127.0.0.1".into(),
        port: 8104,
        model_id: None,
        snapshots: 4,
        snapshot_gb: 0.0,
        preset: None,
        spec: None,
        mtp: None,
        mtp_weights: None,
        dflash: None,
        stats_log: None,
        cache_generated: false,
        exact_plain: false,
        max_queue: 64,
        max_connections: 256,
        http_timeout: 60.0,
        keep_alive: 300.0,
        fast_accept: None,
        image_min_pixels: 0,
        image_max_pixels: vision::DEFAULT_MAX_PIXELS,
        log_requests: None,
        test_hooks: false,
        harness: false,
        voices_dirs: Vec::new(),
        gains: None,
        first_chunk: 1,
        stream_chunk: 4,
        unix: None,
        tls: false,
        secure_dir: None,
        purge_idle: 900.0,
    };
    let mut have_model = false;
    // options that only mean something for a TCP port, or only in secure mode, by name when given
    let (mut tcp_flag, mut secure_flag) = (None, None);
    let mut i = 0;
    while i < argv.len() {
        let (flag, inline) = match argv[i].split_once('=') {
            Some((f, v)) if argv[i].starts_with("--") => (f.to_string(), Some(v.to_string())),
            _ => (argv[i].clone(), None),
        };
        let mut val = || -> Result<String, String> {
            if let Some(v) = inline.clone() {
                return Ok(v);
            }
            i += 1;
            argv.get(i).cloned().ok_or_else(|| format!("argument {flag}: expected one argument"))
        };
        let bad = |f: &str, v: &str| format!("argument {f}: invalid value: {v:?}");
        match flag.as_str() {
            "-h" | "--help" => return Ok(Parsed::Help),
            "--model" => {
                a.model = val()?;
                have_model = true;
            }
            "--engine" => a.engine = Some(val()?),
            "--engine-args" => a.engine_args = val()?,
            "--engine-log" => a.engine_log = Some(val()?),
            "--ctx" => a.ctx = val()?,
            "--kv" => {
                let v = val()?;
                a.kv = Some(match v.as_str() {
                    "8" => 8,
                    "16" => 16,
                    _ => return Err(bad("--kv", &v)),
                });
            }
            "--host" => {
                a.host = val()?;
                tcp_flag = Some("--host");
            }
            "--port" => {
                let v = val()?;
                tcp_flag = Some("--port");
                a.port = v.parse().map_err(|_| bad("--port", &v))?;
            }
            "--model-id" => a.model_id = Some(val()?),
            "--snapshots" => {
                let v = val()?;
                a.snapshots = v.parse().map_err(|_| bad("--snapshots", &v))?;
            }
            "--snapshot-gb" => {
                let v = val()?;
                a.snapshot_gb = v.parse().map_err(|_| bad("--snapshot-gb", &v))?;
            }
            "--preset" => {
                let v = val()?;
                if !PRESETS.contains(&v.as_str()) {
                    return Err(format!("argument --preset: {v:?} is not one of {}", PRESETS.join(", ")));
                }
                a.preset = Some(v);
            }
            "--spec" => {
                let v = val()?;
                // the engine takes up to 3 and refuses every request with more
                a.spec = Some(v.parse().ok().filter(|k| (0..=3).contains(k)).ok_or_else(|| bad("--spec", &v))?);
            }
            "--mtp" => {
                let v = val()?;
                a.mtp = Some(v.parse().ok().filter(|k| (0..=3).contains(k)).ok_or_else(|| bad("--mtp", &v))?);
            }
            "--dflash" => a.dflash = Some(val()?),
            "--mtp-weights" => a.mtp_weights = Some(val()?),
            "--stats-log" => a.stats_log = Some(val()?),
            "--cache-generated" => a.cache_generated = true,
            "--exact-plain" | "--no-fast-exact" => a.exact_plain = true,
            "--max-queue" => {
                let v = val()?;
                a.max_queue = v.parse().map_err(|_| bad("--max-queue", &v))?;
            }
            "--max-connections" => {
                let v = val()?;
                a.max_connections =
                    v.parse().ok().filter(|n| (1..=65536).contains(n)).ok_or_else(|| bad("--max-connections", &v))?;
            }
            "--http-timeout" => {
                let v = val()?;
                a.http_timeout =
                    v.parse().ok().filter(|s| (0.1..=86400.0).contains(s)).ok_or_else(|| bad("--http-timeout", &v))?;
            }
            "--keep-alive" => {
                let v = val()?;
                a.keep_alive =
                    v.parse().ok().filter(|s| (0.1..=86400.0).contains(s)).ok_or_else(|| bad("--keep-alive", &v))?;
            }
            "--fast-accept" => {
                let v = val()?;
                // inf would make invalid JSON in the engine's settings, a negative margin means nothing
                a.fast_accept = Some(v.parse().ok().filter(|m: &f64| m.is_finite() && *m >= 0.0).ok_or_else(|| bad("--fast-accept", &v))?);
            }
            "--image-max-pixels" => {
                let v = val()?;
                a.image_max_pixels = v
                    .parse()
                    .ok()
                    .filter(|n| vision::PIXELS.contains(n))
                    .ok_or_else(|| bad("--image-max-pixels", &v))?;
            }
            "--image-min-pixels" => {
                let v = val()?;
                a.image_min_pixels = v
                    .parse()
                    .ok()
                    .filter(|n| vision::PIXELS.contains(n))
                    .ok_or_else(|| bad("--image-min-pixels", &v))?;
            }
            "--log-requests" => a.log_requests = Some(true),
            "--no-log-requests" => a.log_requests = Some(false),
            "--test-hooks" => a.test_hooks = true,
            "--harness" => a.harness = true,
            "--voices-dir" => a.voices_dirs.push(val()?),
            "--gains" => a.gains = Some(val()?),
            "--first-chunk" => {
                let v = val()?;
                a.first_chunk = v.parse().ok().filter(|n| (1..=8).contains(n)).ok_or_else(|| bad("--first-chunk", &v))?;
            }
            "--stream-chunk" => {
                let v = val()?;
                a.stream_chunk = v.parse().ok().filter(|n| (1..=8).contains(n)).ok_or_else(|| bad("--stream-chunk", &v))?;
            }
            "--unix" => a.unix = Some(val()?),
            "--tls" => a.tls = true,
            "--secure-dir" => {
                a.secure_dir = Some(val()?);
                secure_flag = Some("--secure-dir");
            }
            "--purge-idle" => {
                let v = val()?;
                a.purge_idle =
                    v.parse().ok().filter(|s| (0.0..=31536000.0).contains(s)).ok_or_else(|| bad("--purge-idle", &v))?;
                secure_flag = Some("--purge-idle");
            }
            f => return Err(format!("unrecognized arguments: {f}")),
        }
        i += 1;
    }
    check_secure(&a, tcp_flag, secure_flag)?;
    if !have_model && !a.harness {
        return Err("the following arguments are required: --model".into());
    }
    vision::check_limits(a.image_min_pixels, a.image_max_pixels)?;
    let (spec, mtp) = (a.spec.unwrap_or(0), a.mtp.unwrap_or(0));
    if mtp > 0 && a.mtp_weights.is_none() && a.exact_plain {
        return Err("argument --mtp: with --exact-plain, needs --mtp-weights FILE (eryth drafters --model DIR)".into());
    }
    if mtp > 0 && a.mtp_weights.as_deref() == Some("off") {
        return Err("argument --mtp: needs the MTP head, and --mtp-weights is off".into());
    }
    if mtp > 0 && spec != 0 {
        return Err("arguments --mtp and --spec are exclusive".into());
    }
    Ok(Parsed::Run(Box::new(a)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(extra: &[&str]) -> Result<Args, String> {
        let mut v: Vec<String> = ["--model", "m"].map(String::from).to_vec();
        v.extend(extra.iter().map(|s| s.to_string()));
        match parse_args(&v)? {
            Parsed::Run(a) => Ok(*a),
            Parsed::Help => Err("help".into()),
        }
    }

    #[test]
    fn mtp_reaches_the_engine() {
        // the engine's settings (/props) are resolved for the chain length every request asks for
        let f = run(&["--preset", "fast-lossy", "--mtp", "1"]).unwrap().engine_flags();
        assert_eq!(f[f.iter().position(|x| x == "--mtp").expect("--mtp is passed to the engine") + 1], "1");
        for a in [&["--mtp", "0"][..], &["--spec", "2"], &[]] {
            assert!(!run(a).unwrap().engine_flags().iter().any(|x| x == "--mtp"), "{a:?}");
        }
    }

    #[test]
    fn fast_accept_reaches_the_engine() {
        let f = run(&["--preset", "balanced", "--fast-accept", "1.5"]).unwrap().engine_flags();
        let i = f.iter().position(|x| x == "--fast-accept").expect("--fast-accept is passed to the engine");
        assert_eq!(f[i + 1], "1.5");
        let f = run(&["--fast-accept=0"]).unwrap().engine_flags();
        assert_eq!(f[f.iter().position(|x| x == "--fast-accept").unwrap() + 1], "0");
        // not given: the preset's margin, so nothing is passed
        assert!(!run(&["--preset", "fast-lossy"]).unwrap().engine_flags().iter().any(|x| x == "--fast-accept"));
        for bad in ["inf", "-inf", "NaN", "-1", "x", ""] {
            assert!(matches!(run(&["--fast-accept", bad]), Err(e) if e.contains("--fast-accept")), "{bad:?} accepted");
        }
        assert!(USAGE.contains("[--fast-accept M]") && USAGE.contains("--fast-accept M     LOSSY"));
    }
}
