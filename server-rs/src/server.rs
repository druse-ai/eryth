//! OpenAI-compatible chat server for the eryth Metal engine (it replaced the Python server of eryth 0.1).
//!
//! Endpoints: POST /v1/chat/completions (stream=true: server-sent events), GET /v1/models, GET /props, GET /report
//! (docs/report.md), GET /health (503 until the engine has loaded, like llama-server). Token-by-token streaming needs an engine that sends token events
//! (protocol v1; its `info` says "stream": true or "protocol" >= 1); with a protocol v0 engine the whole answer is
//! sent as deltas at the end and the stream metrics (`ttft_ms`, `stream_per_second`) are null, `engine_streamed`
//! false. The 200 and SSE headers go out with the first generated token (or the final reply), so an error before
//! that is a plain JSON error with its status.
//!
//! The server owns the chat template, tokenization, reasoning/tool-call parsing and the prompt cache; the engine
//! (docs/protocol.md) only sees token ids. Generation requests run one at a time, in arrival order, on one worker
//! thread that owns the engine; HTTP runs on a single-threaded tokio runtime and hands each request to the worker over
//! a channel, with a per-request reply channel (the seam for token streaming).
//! Replies carry llama-server-style `timings` (prompt_n = tokens prefilled for this request, prompt_ms,
//! predicted_n, predicted_ms, cache_n) measured by the engine around GPU work, plus server-side extras
//! (render_ms, tokenize_ms, cache_ms, wall_ms, cache source).

use crate::chat::{self, ChatFormat, Dialect};
use crate::engine::{obj, Engine, EngineErr, PromptCache, Reply, Totals};
use crate::{py, vision};
use bytes::Bytes;
use http_body_util::{combinators::BoxBody, BodyExt, Full};
use hyper::{body::Incoming, Method, Request, Response, StatusCode};
use serde_json::{json, Map, Value};
use std::convert::Infallible;
use std::io::Write;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::task::{Context, Poll};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::sync::{oneshot, OwnedSemaphorePermit, Semaphore};

pub const USAGE: &str = "\
usage: eryth server --model DIR [--preset fastest|balanced|max-context|exact|none] [--host HOST] [--port PORT]
                    [--ctx N|auto] [--kv {8,16}] [--spec N | --mtp K] [--mtp-weights FILE|off] [--dflash DIR|off]
                    [--exact-plain] [--engine CMD] [--engine-args ARGS] [--engine-log FILE] [--model-id ID]
                    [--snapshots K] [--snapshot-gb GB] [--stats-log FILE] [--cache-generated] [--max-queue N]
                    [--max-connections N] [--http-timeout S] [--keep-alive S] [--image-max-pixels N]
                    [--log-requests | --no-log-requests]

OpenAI-compatible chat server for the eryth Metal engine (docs/server.md).
POST /v1/chat/completions, GET /v1/models, GET /props (the preset and its settings), GET /health (503 until the
engine has loaded).

options:
  --model DIR         model snapshot dir (chat_template.jinja, tokenizer.json, weights)
  --preset NAME       engine settings in one word (README, Presets; `eryth presets` shows what each means on this
                      Mac); default: the engine's, balanced. --ctx, --kv and the draft flags below override it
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
  --log-requests      one status line per request on stderr (time, prompt, cache, prefill and decode speed,
                      drafter acceptance, finish, clients that leave). Default: on when stderr is a terminal;
  --no-log-requests   env ERYTH_LOG=0|1 decides when neither flag is given";

/// request body bytes (a 1M-token prompt is ~4-8 MB of JSON)
const MAX_BODY: usize = 64 << 20;
/// bytes of all request bodies being read, queued or worked on together: beyond this, HTTP 503
const BODY_BUDGET: usize = 256 << 20;
/// the budget is taken in steps of this many bytes
const BODY_STEP: usize = 64 << 10;
/// a body must be complete within this many times --http-timeout, however steadily it trickles
const BODY_DEADLINE: u32 = 10;
/// pauses between attempts to start an engine that does not come up: doubled from the first to the last
const RESTART_PAUSE: (Duration, Duration) = (Duration::from_secs(1), Duration::from_secs(60));
/// SSE deltas waiting for a client that does not read: beyond this, generation stops
const MAX_BACKLOG: usize = 1 << 16;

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
    /// --image-max-pixels
    pub image_max_pixels: u64,
    /// --log-requests / --no-log-requests (None: ERYTH_LOG, else whether stderr is a terminal)
    pub log_requests: Option<bool>,
    /// /test/* endpoints for server/tests (the Python tests read the server's internals through them)
    pub test_hooks: bool,
    /// JSON-lines access to the chat formatting for server/tests, no HTTP, no engine
    pub harness: bool,
}

impl Args {
    /// --spec or --mtp was given (0 included): the preset's drafter is not used
    fn draft_flags(&self) -> bool {
        self.spec.is_some() || self.mtp.is_some()
    }

    /// what the engine gets after --ctx
    fn engine_flags(&self) -> Vec<String> {
        let mut v = Vec::new();
        let mut add = |f: &str, x: String| v.extend([f.to_string(), x]);
        if let Some(p) = &self.preset {
            add("--preset", p.clone());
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
        if self.exact_plain {
            v.push("--exact-plain".into());
        }
        v.extend(shlex::split(&self.engine_args).unwrap_or_default());
        v
    }
}

pub const PRESETS: [&str; 5] = ["fastest", "balanced", "max-context", "exact", "none"];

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
        image_max_pixels: vision::DEFAULT_MAX_PIXELS,
        log_requests: None,
        test_hooks: false,
        harness: false,
    };
    let mut have_model = false;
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
            "--host" => a.host = val()?,
            "--port" => {
                let v = val()?;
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
            "--image-max-pixels" => {
                let v = val()?;
                a.image_max_pixels = v
                    .parse()
                    .ok()
                    .filter(|n| (65536..=16777216).contains(n))
                    .ok_or_else(|| bad("--image-max-pixels", &v))?;
            }
            "--log-requests" => a.log_requests = Some(true),
            "--no-log-requests" => a.log_requests = Some(false),
            "--test-hooks" => a.test_hooks = true,
            "--harness" => a.harness = true,
            f => return Err(format!("unrecognized arguments: {f}")),
        }
        i += 1;
    }
    if !have_model && !a.harness {
        return Err("the following arguments are required: --model".into());
    }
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

pub fn log(s: &str) {
    let mut buf = [0u8; 16];
    let ts = unsafe {
        let t = libc::time(std::ptr::null_mut());
        let mut tm: libc::tm = std::mem::zeroed();
        libc::localtime_r(&t, &mut tm);
        let n = libc::strftime(buf.as_mut_ptr() as *mut libc::c_char, buf.len(), c"%H:%M:%S".as_ptr(), &tm);
        String::from_utf8_lossy(&buf[..n]).into_owned()
    };
    eprintln!("[{ts}] {s}");
}

/// Status lines (docs/server.md): one per request, client that leaves and engine start, for a person watching.
static STATUS: AtomicBool = AtomicBool::new(false);

/// Whether status lines are on: the flag, else ERYTH_LOG (0/off/false/no: off, anything else: on; empty: unset),
/// else whether stderr is a terminal.
fn status_wanted(flag: Option<bool>, env: Option<&str>, tty: bool) -> bool {
    let env = env.map(str::trim).filter(|v| !v.is_empty());
    flag.unwrap_or_else(|| env.map(|v| !matches!(v, "0" | "off" | "false" | "no")).unwrap_or(tty))
}

fn status(s: &str) {
    if STATUS.load(Ordering::Relaxed) {
        log(s);
    }
}

/// A finished request's status line (after the time stamp), read from its reply: prompt tokens (cached ones),
/// prefill and decode speed, the drafter's acceptance when it drafted, the finish reason (or why it was stopped),
/// wall time.
fn request_line(n: u64, resp: &Value, drafter: &str) -> String {
    let t = &resp["timings"];
    let f = |k: &str| t[k].as_f64().unwrap_or(0.0);
    let mut s = format!("#{n} prompt {} (cache {})", resp["usage"]["prompt_tokens"], t["cache_n"]);
    if f("prompt_n") > 0.0 {
        s += &format!(" prefill {:.0} t/s", f("prompt_per_second"));
    }
    s += &format!(" · decode {} @ {:.1} t/s", t["predicted_n"], f("predicted_per_second"));
    if f("draft_n") > 0.0 {
        s += &format!(" · {drafter} acc {:.2}", f("draft_n_accepted") / f("draft_n"));
    }
    let finish = match t["cancelled"].as_str() {
        Some("client") => "client gone",
        Some("backlog") => "client not reading",
        _ => resp["choices"][0]["finish_reason"].as_str().unwrap_or("?"),
    };
    s + &format!(" · {finish} · {:.1} s", f("wall_ms") / 1000.0)
}

fn now_s() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0)
}

fn round1(x: f64) -> f64 {
    (x * 10.0).round() / 10.0
}

/// An HTTP error reply: {"error": {"code", "message", "type"}}
#[derive(Debug)]
pub struct ReqErr {
    pub code: u16,
    pub message: String,
    pub etype: &'static str,
}

impl ReqErr {
    fn bad(message: impl Into<String>) -> ReqErr {
        ReqErr { code: 400, message: message.into(), etype: "invalid_request_error" }
    }
    fn internal(message: impl Into<String>) -> ReqErr {
        ReqErr { code: 500, message: message.into(), etype: "server_error" }
    }
}

impl From<EngineErr> for ReqErr {
    fn from(e: EngineErr) -> ReqErr {
        ReqErr::internal(e.to_string())
    }
}

/// What the HTTP side may read without asking the worker.
#[derive(Default)]
pub struct Status {
    pub ready: bool,
    pub info: Value,
    pub ctx: Option<i64>,
    pub restarts: u64,
    pub totals: Totals,
    pub snapshots: usize,
    pub snapshot_bytes: u64,
    /// the engine and the model's files take images
    pub vision: bool,
}

pub struct Shared {
    pub status: Mutex<Status>,
    pub queue: AtomicUsize,
    pub engine_pid: AtomicI32,
    pub model_id: String,
}

/// What the worker sends a streaming request's HTTP handler.
pub enum Item {
    /// generation is about to start (the prompt is in): the SSE response begins
    Start {
        id: String,
        created: i64,
    },
    Delta(Value),
    /// the whole non-streaming response (finish reason, usage, timings)
    End(Value),
    Error(ReqErr),
}

/// A request body as received, with its share of BODY_BUDGET. It is queued like this and parsed when its turn comes:
/// parsed JSON can take many times the memory.
pub struct Held {
    data: Bytes,
    _budget: Option<OwnedSemaphorePermit>,
}

/// A queued request. Whoever takes the body out gives its place in the queue back: the worker when its turn comes, or
/// the HTTP side when the client goes away before that.
pub struct Ticket {
    held: Mutex<Option<Held>>,
    /// the client is gone: stop at the next prefill piece or token
    cancel: Arc<AtomicBool>,
    shared: Arc<Shared>,
}

impl Ticket {
    fn claim(&self) -> Option<Held> {
        let h = self.held.lock().unwrap().take();
        if h.is_some() {
            self.shared.queue.fetch_sub(1, Ordering::SeqCst);
        }
        h
    }
}

/// A streaming request: the worker puts items on `tx`.
pub struct StreamCtx {
    pub tx: tokio::sync::mpsc::UnboundedSender<Item>,
    /// deltas sent and not yet taken by the HTTP side (bounded by MAX_BACKLOG)
    pub pending: Arc<AtomicUsize>,
}

pub enum Out {
    Plain(oneshot::Sender<Result<Value, ReqErr>>),
    Stream(StreamCtx),
}

pub enum Job {
    Complete {
        ticket: Arc<Ticket>,
        out: Out,
    },
    /// /test/* endpoints: "last", "state", or an engine command
    Hook {
        what: String,
        fields: Map<String, Value>,
        reply: oneshot::Sender<Value>,
    },
}

pub struct Worker {
    a: Args,
    fmt: ChatFormat,
    engine: Engine,
    cache: PromptCache,
    ready: bool,
    info: Reply,
    ctx: i64,
    restarts: u64,
    stats_log: Option<std::fs::File>,
    last: Value,
    /// how the model wants its images; None: no vision tower
    vision: Option<vision::Config>,
    images: vision::Cache,
    shared: Arc<Shared>,
    /// protocol v1 token events: from info ("stream", or "protocol" >= 1), None = not known yet
    engine_streams: Option<bool>,
    /// chat completions taken from the queue so far (status lines number them)
    n_req: u64,
}

/// The engine as next_job_with sees it.
trait EngineUp {
    fn up(&self) -> bool;
    fn restart(&mut self) -> Result<(), String>;
}

impl EngineUp for Worker {
    fn up(&self) -> bool {
        self.ready
    }
    fn restart(&mut self) -> Result<(), String> {
        self.restart_engine().map_err(|e| e.to_string())
    }
}

/// Worker::next_job. A restart that is due comes before the next job, so a queue that never empties cannot put it
/// off; between tries the jobs that arrive are taken (and answered 503).
fn next_job_with<T>(
    e: &mut impl EngineUp,
    jobs: &mpsc::Receiver<T>,
    retry: &mut Option<(Instant, Duration)>,
    pauses: (Duration, Duration),
) -> Option<T> {
    loop {
        if e.up() {
            *retry = None;
            return jobs.recv().ok();
        }
        let (due, pause) = *retry.get_or_insert_with(|| (Instant::now() + pauses.0, pauses.0));
        if Instant::now() >= due {
            let r = e.restart();
            if r.is_err() || !e.up() {
                let pause = (pause * 2).min(pauses.1);
                let why = r.err().unwrap_or_else(|| "not ready".into());
                log(&format!("engine failed to start: {why}; next try in {} s", pause.as_secs()));
                *retry = Some((Instant::now() + pause, pause));
            }
            continue;
        }
        match jobs.recv_timeout(due.saturating_duration_since(Instant::now())) {
            Ok(job) => return Some(job),
            Err(mpsc::RecvTimeoutError::Disconnected) => return None,
            Err(mpsc::RecvTimeoutError::Timeout) => {}
        }
    }
}

impl Worker {
    fn publish(&self) {
        let mut s = self.shared.status.lock().unwrap();
        s.ready = self.ready;
        s.info = Value::Object(self.info.clone());
        s.ctx = if self.info.is_empty() { None } else { Some(self.ctx) };
        s.restarts = self.restarts;
        s.vision = self.takes_images();
        s.totals = self.cache.totals.clone();
        s.snapshots = self.cache.snaps.len();
        s.snapshot_bytes = self.cache.snapshot_bytes();
        self.shared.engine_pid.store(self.engine.pid().map(|p| p as i32).unwrap_or(0), Ordering::SeqCst);
    }

    /// The engine says it has the model's vision tower, and we know how to prepare images for it.
    fn takes_images(&self) -> bool {
        self.vision.is_some() && self.info.get("vision") == Some(&Value::Bool(true))
    }

    // ---- engine lifecycle ----
    fn start_engine(&mut self) -> Result<(), EngineErr> {
        let t0 = Instant::now();
        self.ready = false;
        self.publish();
        self.engine.start()?;
        self.shared.engine_pid.store(self.engine.pid().map(|p| p as i32).unwrap_or(0), Ordering::SeqCst);
        self.cache.clear(None);
        self.info = self.engine.call("info", Map::new())?; // answers once the model is loaded
        if self.a.mtp.unwrap_or(0) > 0 && self.info.get("mtp") == Some(&Value::Bool(false)) {
            return Err(EngineErr::Error(
                "--mtp: the engine found no MTP head; make it with `eryth drafters --model DIR` or pass --mtp-weights FILE"
                    .into(),
            ));
        }
        self.ctx = self
            .info
            .get("ctx")
            .and_then(|v| v.as_i64())
            .ok_or_else(|| EngineErr::Error("info: no ctx in the reply".into()))?;
        // capabilities: "stream" (or "protocol" >= 1) says whether generate sends token events; an engine that says
        // neither is found out at its first streamed generate
        self.engine_streams = match (self.info.get("stream"), self.info.get("protocol").and_then(|v| v.as_i64())) {
            (Some(v), _) if !v.is_null() => Some(py::truthy(v)),
            (_, Some(p)) => Some(p >= 1),
            _ => None,
        };
        let leftovers: Vec<Value> = self.info.get("snapshots").and_then(|v| v.as_array()).cloned().unwrap_or_default();
        for name in leftovers {
            // a fresh engine has none; don't trust leftovers
            self.engine.call("drop", obj(json!({"name": name})))?;
        }
        self.engine.call("reset", Map::new())?;
        self.engine.sizes = None;
        self.ready = true;
        self.publish();
        if STATUS.load(Ordering::Relaxed) {
            let i = |k: &str| self.info.get(k).map(|v| v.to_string()).unwrap_or_else(|| "?".into());
            let d = self.drafter();
            log(&format!(
                "engine ready in {:.1} s: {}{} {}-bit · ctx {} · kv {} · {}",
                t0.elapsed().as_secs_f64(),
                self.info.get("model").and_then(|v| v.as_str()).unwrap_or("?"),
                match self.info.get("preset").and_then(|v| v.as_str()) {
                    Some(p) if p != "none" => format!(" ({p})"),
                    _ => String::new(),
                },
                i("bits"),
                self.ctx,
                i("kv_bits"),
                if d.is_empty() { "no drafter" } else { &d }
            ));
        } else {
            log(&format!("engine ready: {}", Value::Object(self.info.clone())));
        }
        Ok(())
    }

    /// The drafting every request gets ("spec3", "mtp2", "dflash3"; empty: none): --spec, else --mtp, else the
    /// engine's default (the preset's drafter, or with --preset none its MTP default).
    fn drafter(&self) -> String {
        let dflt = |k: &str| self.info.get(k).and_then(|v| v.as_i64()).unwrap_or(0);
        match (self.a.spec.unwrap_or(0), self.a.mtp.unwrap_or(0)) {
            (s, _) if s > 0 => format!("spec{s}"),
            (_, m) if m > 0 => format!("mtp{m}"),
            _ if self.a.spec.is_some() || self.a.mtp.is_some() => String::new(),
            _ if dflt("dflash_default") > 0 => format!("dflash{}", dflt("dflash_default")),
            _ if dflt("mtp_default") > 0 => format!("mtp{}", dflt("mtp_default")),
            _ => String::new(),
        }
    }

    /// The status line of a finished request, and the log line of a failed one (500s always, the rest as status).
    fn report(&self, n: u64, r: &Result<Value, ReqErr>) {
        match r {
            Ok(resp) => status(&request_line(n, resp, &self.drafter())),
            Err(e) if e.message.starts_with("ClientGone") => status(&format!("#{n} client gone during prefill")),
            Err(e) if e.code == 500 => log(&format!("#{n} request failed: {}", e.message)),
            Err(e) => status(&format!("#{n} error {}: {}", e.code, e.message)),
        }
    }

    fn restart_engine(&mut self) -> Result<(), EngineErr> {
        self.restarts += 1;
        log(&format!("engine died, restarting (restart {})", self.restarts));
        self.engine.stop();
        self.start_engine()
    }

    /// The next job. While the engine is down (it died and did not come back), keep trying to start it, with growing
    /// pauses; requests that arrive meanwhile are answered 503.
    fn next_job(&mut self, jobs: &mpsc::Receiver<Job>, retry: &mut Option<(Instant, Duration)>) -> Option<Job> {
        next_job_with(self, jobs, retry, RESTART_PAUSE)
    }

    fn run(mut self, jobs: mpsc::Receiver<Job>) {
        let mut retry = None;
        while let Some(job) = self.next_job(&jobs, &mut retry) {
            match job {
                Job::Complete { ticket, out } => {
                    self.n_req += 1;
                    let n = self.n_req;
                    let Some(held) = ticket.claim() else {
                        status(&format!("#{n} client gone while queued"));
                        continue;
                    };
                    // checked before it was queued: this parse does not fail
                    let body = obj(serde_json::from_slice(&held.data).unwrap_or(Value::Null));
                    match out {
                        Out::Plain(reply) => {
                            let r = self.complete(&body, &ticket.cancel, None);
                            self.publish();
                            self.report(n, &r);
                            let _ = reply.send(r);
                        }
                        Out::Stream(ctx) => {
                            let tx = ctx.tx.clone();
                            let r = self.complete(&body, &ticket.cancel, Some(ctx));
                            self.publish();
                            self.report(n, &r);
                            let _ = tx.send(match r {
                                Ok(resp) => Item::End(resp),
                                Err(e) => Item::Error(e),
                            });
                        }
                    }
                }
                Job::Hook { what, fields, reply } => {
                    let _ = reply.send(self.hook(&what, fields));
                }
            }
        }
    }

    fn hook(&mut self, what: &str, fields: Map<String, Value>) -> Value {
        match what {
            "last" => self.last.clone(),
            "state" => json!({
                "snapshots": Value::Object(self.cache.snaps.iter()
                    .map(|(n, s)| (n.clone(), json!({"ids": s.ids, "bytes": s.bytes}))).collect()),
                "live": self.cache.live,
                "totals": self.cache.totals, "restarts": self.restarts, "info": self.info,
                "engine_cmd": self.engine.cmd, "ready": self.ready,
            }),
            _ => {
                let cmd = fields.get("cmd").and_then(|v| v.as_str()).unwrap_or("").to_string();
                let mut f = fields;
                f.remove("cmd");
                match self.engine.call(&cmd, f) {
                    Ok(r) => Value::Object(r),
                    Err(e) => json!({"ok": false, "error": e.to_string()}),
                }
            }
        }
    }

    // ---- one request ----

    /// One chat completion; `stream`: send deltas to a streaming handler as they are generated. `cancel` is set when
    /// the client goes away: the work stops at the next prefill piece or token.
    fn complete(
        &mut self,
        body: &Map<String, Value>,
        cancel: &AtomicBool,
        stream: Option<StreamCtx>,
    ) -> Result<Value, ReqErr> {
        let gone = || cancel.load(Ordering::SeqCst);
        if !self.ready {
            return Err(ReqErr { code: 503, message: "Loading model".into(), etype: "unavailable_error" });
        }
        let t_start = Instant::now();
        let msgs = match body.get("messages") {
            Some(Value::Array(m)) if !m.is_empty() => m,
            _ => return Err(ReqErr::bad("messages must be a non-empty list")),
        };
        let Checked { samp, req_max, stops } =
            check(body, &self.fmt.gen_config, self.a.spec.unwrap_or(0), self.a.mtp.unwrap_or(0))?;
        let mut tools = body.get("tools").filter(|t| py::truthy(t));
        if body.get("tool_choice") == Some(&json!("none")) {
            tools = None; // the model sees no tools and no output becomes a tool call
        }
        let kw = chat::template_kwargs(body, self.fmt.dialect).map_err(ReqErr::bad)?;
        let mut urls = vec![];
        let norm = chat::normalize_messages(msgs, self.fmt.dialect, self.takes_images().then_some(&mut urls))
            .map_err(|e| ReqErr::bad(e.0))?;
        let text = self.fmt.render(&Value::Array(norm), tools, true, &kw).map_err(|e| ReqErr::bad(e.0))?;
        let text = match &self.vision {
            Some(c) if !urls.is_empty() => c.mark(text),
            _ => text,
        };
        let t_render = Instant::now();
        let ids = self.fmt.encode(&text).map_err(ReqErr::internal)?;
        let t_tok = Instant::now();
        let images = match &self.vision {
            Some(c) if !urls.is_empty() => self.images.load(&urls, c, &gone).map_err(ReqErr::bad)?,
            _ => vec![],
        };
        drop(urls);
        let t_img = Instant::now();
        let n_images = images.len();
        let input = vision::Prompt::new(ids, images, self.vision.as_ref()).map_err(ReqErr::bad)?;
        let prompt = &input.ids;
        if prompt.len() as i64 >= self.ctx {
            // llama-server's wording, so clients that detect context overflow there detect it here
            return Err(ReqErr {
                code: 400,
                message: format!(
                    "the request exceeds the available context size ({} tokens, n_ctx {}), try increasing it",
                    prompt.len(),
                    self.ctx
                ),
                etype: "exceed_context_size_error",
            });
        }
        let room = self.ctx - prompt.len() as i64;
        let max_tokens = req_max.map(|m| m.min(room)).unwrap_or(room);
        let mut gen_fields = obj(json!({"max_tokens": max_tokens, "stop_ids": self.fmt.stop_ids}));
        gen_fields.extend(samp);
        // the preset's drafter; an engine without presets (no settings in its info) decodes plainly
        if !self.a.draft_flags()
            && self.info.get("settings").is_some_and(|v| v.is_object())
            && self.info.get("preset") != Some(&json!("none"))
        {
            gen_fields.insert("draft".into(), json!("preset"));
        }

        let (dl, thinking) = (self.fmt.dialect, chat::thinking_on(&kw, self.fmt.dialect));
        let is_stream = stream.is_some();
        let mut st = match stream {
            Some(ctx) => Some(Stream::new(Some(ctx), dl, thinking, tools, body.get("stop"))),
            // non-streaming with stop strings: stream from the engine anyway, to stop it at the stop string
            None if !stops.is_empty() && self.engine_streams != Some(false) => {
                Some(Stream::new(None, dl, thinking, tools, body.get("stop")))
            }
            None => None,
        };
        let mut result = None;
        for attempt in 0..2 {
            // an error, and whether the engine's state may be the cause: then start over from an empty one
            let r = match self.cache.load(&mut self.engine, &input, &gone) {
                Err(e) => Err((e, true)),
                // gone during prefill: the live state is the part of the prompt that is in, as cached
                Ok(None) => return Err(ReqErr::internal("ClientGone: gone during prefill")),
                Ok(Some(_)) if gone() => return Err(ReqErr::internal("ClientGone: gone during prefill")),
                Ok(Some(load)) => {
                    let mut f = gen_fields.clone();
                    let g = if st.is_none() && self.engine_streams == Some(false) {
                        self.engine.call("generate", f)
                    } else {
                        // token events also for a plain request: it can be stopped when its client goes away
                        f.insert("stream".into(), Value::Bool(true));
                        let fmt = &self.fmt;
                        self.engine.call_stream("generate", f, &mut |ev| {
                            st.as_mut().is_some_and(|st| st.on_event(fmt, ev)) || gone()
                        })
                    };
                    // the engine refuses a request it does not like before it touches its state
                    g.map(|g| (load, g)).map_err(|e| {
                        let state = matches!(&e, EngineErr::Error(m) if m.contains("empty state"));
                        (e, state)
                    })
                }
            };
            let streamed = st.as_ref().map(|s| s.started).unwrap_or(false); // tokens went out: cannot start over
            match r {
                Ok(x) => {
                    result = Some(x);
                    break;
                }
                Err((EngineErr::Died(msg), _)) => {
                    self.restart_engine()?;
                    if attempt == 1 || streamed {
                        return Err(EngineErr::Died(msg).into());
                    }
                }
                Err((EngineErr::Error(msg), false)) => return Err(EngineErr::Error(msg).into()), // the cache is fine
                Err((EngineErr::Error(msg), true)) => {
                    // e.g. a snapshot the engine no longer has: start clean once
                    log(&format!("engine error, retrying from an empty state: {msg}"));
                    self.cache.clear(Some(&mut self.engine));
                    if attempt == 1 || streamed {
                        return Err(EngineErr::Error(msg).into());
                    }
                }
            }
            if let Some(s) = st.as_mut() {
                s.reset(); // nothing went out: the retry starts a fresh stream
            }
        }
        let (load, gen) = result.expect("loop returns or breaks");
        let ids: Vec<u32> = gen
            .get("ids")
            .and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_u64().map(|x| x as u32)).collect())
            .ok_or_else(|| ReqErr::internal("KeyError: 'ids'"))?;
        self.cache.generated(
            &mut self.engine,
            &ids,
            gen.get("n_tokens").and_then(|v| v.as_u64()).map(|n| n as usize),
        )?;
        if let Some(e) = st.as_mut().and_then(|s| s.err.take()) {
            return Err(ReqErr::internal(e));
        }
        if let Some(s) = &st {
            if !ids.is_empty() && s.n_events == 0 && self.engine_streams != Some(false) {
                log("engine sent no token events: it does not stream (protocol v0); answers are sent whole");
                self.engine_streams = Some(false);
            }
        }
        let hit_stop = ids.last().map(|t| self.fmt.stop_ids.contains(t)).unwrap_or(false);
        let out_ids = if hit_stop { &ids[..ids.len() - 1] } else { &ids[..] };
        let engine_stop = gen.get("finish") == Some(&json!("stop")) || hit_stop;
        let mut n_emitted = ids.len();
        let (out_text, p, stopped_on_str) = if !is_stream {
            let mut out_text = self.fmt.decode(out_ids).map_err(ReqErr::internal)?;
            let cut = chat::find_stop(&out_text, &stops, 0);
            if let Some(j) = cut {
                out_text.truncate(j);
                // find the token that completed the stop string
                let s = st.get_or_insert_with(|| Stream::new(None, dl, thinking, tools, body.get("stop")));
                let rest = ids[s.n_ids.min(ids.len())..].to_vec();
                s.add(&self.fmt, &rest, false);
                if let Some(e) = s.err.take() {
                    return Err(ReqErr::internal(e));
                }
                n_emitted = s.n_emitted;
            }
            let finished = engine_stop || cut.is_some();
            let p = chat::parse_output(dl, &out_text, thinking, tools, finished);
            (out_text, p, cut.is_some())
        } else {
            let s = st.as_mut().unwrap();
            let (p, stopped) = s.finish(&self.fmt, &ids, out_ids, engine_stop).map_err(ReqErr::internal)?;
            n_emitted = s.n_emitted;
            (s.parser.raw.clone(), p, stopped)
        };
        let finished = engine_stop || stopped_on_str;
        let finish = if !p.calls.is_empty() {
            "tool_calls"
        } else if finished {
            "stop"
        } else {
            "length"
        };
        let mut msg = obj(json!({"role": "assistant", "content": p.content}));
        if let Some(r) = &p.reasoning {
            msg.insert("reasoning_content".into(), json!(r));
        }
        if !p.calls.is_empty() {
            msg.insert("tool_calls".into(), Value::Array(p.calls.clone()));
        }
        let wall_ms = t_start.elapsed().as_secs_f64() * 1000.0;
        let (pn, pms) = (load.prompt_n, load.prompt_ms);
        let dn = gen.get("predicted_n").and_then(|v| v.as_i64()).unwrap_or(ids.len() as i64);
        let dms = gen.get("predicted_ms").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let per = |n: i64, ms: f64| if n != 0 { ms / n as f64 } else { 0.0 };
        let rate = |n: i64, ms: f64| if ms != 0.0 { n as f64 / ms * 1000.0 } else { 0.0 };
        let timings = json!({
            "cache_n": load.cache_n, "prompt_n": pn, "prompt_ms": pms,
            "prompt_per_token_ms": per(pn, pms), "prompt_per_second": rate(pn, pms),
            "predicted_n": dn, "predicted_ms": dms,
            "predicted_per_token_ms": per(dn, dms), "predicted_per_second": rate(dn, dms),
            // server-side extras
            "cache_source": load.source, "cache_ms": round1(load.cache_ms),
            "render_ms": round1((t_render - t_start).as_secs_f64() * 1000.0),
            "tokenize_ms": round1((t_tok - t_render).as_secs_f64() * 1000.0),
            "snapshot_bytes": self.cache.snapshot_bytes(), "wall_ms": round1(wall_ms),
        });
        let mut timings = timings;
        let t = timings.as_object_mut().unwrap();
        if n_images > 0 {
            // images in the prompt and their tokens; those not cached: how many went through the tower, and its time
            t.insert("image_n".into(), json!(n_images));
            t.insert("image_tokens".into(), json!(input.images.iter().map(|(s, e, _)| e - s).sum::<usize>()));
            t.insert("image_decode_ms".into(), json!(round1((t_img - t_tok).as_secs_f64() * 1000.0)));
            t.insert("image_encoded_n".into(), json!(load.image_n));
            t.insert("image_encode_ms".into(), json!(round1(load.image_ms)));
        }
        let draft = gen.get("draft").and_then(|v| v.as_str()); // what drafted: mtp, dflash, lookup or none
        if let Some(d) = draft {
            t.insert("draft".into(), json!(d));
        }
        if self.a.spec.unwrap_or(0) != 0
            || self.a.mtp.unwrap_or(0) != 0
            || draft.is_some_and(|d| d != "none")
            || gen.get("spec_drafted").and_then(|v| v.as_i64()).unwrap_or(0) > 0
        {
            // speculative decoding (llama-server's names): drafted tokens and how many of them were kept
            t.insert("draft_n".into(), json!(gen.get("spec_drafted").and_then(|v| v.as_i64()).unwrap_or(0)));
            t.insert("draft_n_accepted".into(), json!(gen.get("spec_accepted").and_then(|v| v.as_i64()).unwrap_or(0)));
        }
        if let (true, Some(st)) = (is_stream, &st) {
            // time to the first generated token (request arrival -> its event), and decode speed as the client saw
            // it: tokens after the first over the time since the first. Only from real token events: an engine that
            // does not stream sends everything at the end, which says nothing about either (null).
            t.insert("engine_streamed".into(), json!(st.n_events > 0 || ids.is_empty()));
            t.insert("ttft_ms".into(), json!(st.t_first.map(|f| round1((f - t_start).as_secs_f64() * 1000.0))));
            let rate = st.t_first.and_then(|f| {
                let dt = f.elapsed().as_secs_f64();
                (st.n_event_ids > 1 && dt > 0.0).then(|| ((st.n_event_ids - 1) as f64 / dt * 100.0).round() / 100.0)
            });
            t.insert("stream_per_second".into(), json!(rate));
            t.insert("stream_deltas".into(), json!(st.n_deltas));
        }
        if gen.get("cancelled") == Some(&Value::Bool(true)) {
            let backlog = st.as_ref().map(|s| s.backlog).unwrap_or(false);
            let why = if stopped_on_str {
                "stop_string"
            } else if backlog {
                "backlog"
            } else {
                "client"
            };
            t.insert("cancelled".into(), json!(why));
        }
        if n_emitted != ids.len() {
            // computed after the stop string, not part of the answer
            t.insert("discarded_n".into(), json!(ids.len() - n_emitted));
        }
        if let Some(s) = st.as_mut() {
            s.start(); // nothing streamed (no token): the 200 goes out with the reply
        }
        let n_calls = p.calls.len();
        let resp = json!({
            "id": st.as_ref().map(|s| s.id.clone()).unwrap_or_else(|| format!("chatcmpl-{}", chat::random_hex(12))),
            "object": "chat.completion",
            "created": st.as_ref().map(|s| s.created).unwrap_or(now_s() as i64), "model": self.shared.model_id, "system_fingerprint": "eryth",
            "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
            "usage": {"prompt_tokens": prompt.len(), "completion_tokens": n_emitted,
                      "total_tokens": prompt.len() + n_emitted,
                      "prompt_tokens_details": {"cached_tokens": load.cache_n}},
            "timings": timings,
        });
        if self.a.test_hooks {
            self.last =
                json!({"prompt_ids": prompt, "prompt_text": text, "gen": gen, "load": load, "out_text": out_text});
        }
        if let Some(f) = self.stats_log.as_mut() {
            let mut row = obj(json!({"t": (now_s() * 100.0).round() / 100.0, "prompt_tokens": prompt.len(),
                                     "completion_tokens": n_emitted, "finish": finish, "tool_calls": n_calls,
                                     "preset": self.info.get("preset")}));
            row.extend(obj(timings.clone()));
            let _ = writeln!(f, "{}", Value::Object(row));
            let _ = f.flush();
        }
        Ok(resp)
    }
}

/// A request's fields that can be checked without the engine.
struct Checked {
    samp: Map<String, Value>,
    /// max_tokens / max_completion_tokens; None: no limit (absent, null or -1)
    req_max: Option<i64>,
    stops: Vec<String>,
}

/// body[k] checked: None when absent or null, else a finite number in [lo, hi] (HTTP 400 otherwise). `integer`:
/// it must be integral (an integral float is fine).
fn number(
    body: &Map<String, Value>,
    k: &str,
    lo: Option<f64>,
    hi: Option<f64>,
    integer: bool,
) -> Result<Option<f64>, ReqErr> {
    let v = match body.get(k) {
        None | Some(Value::Null) => return Ok(None),
        Some(v) => v,
    };
    let what = if integer { "an integer" } else { "a number" };
    let Some(x) = v.as_f64().filter(|x| x.is_finite()) else {
        let shown: String = v.to_string().chars().take(60).collect();
        return Err(ReqErr::bad(format!("{k} must be {what}, got {shown}")));
    };
    if integer && x.fract() != 0.0 {
        return Err(ReqErr::bad(format!("{k} must be an integer, got {x}")));
    }
    if lo.is_some_and(|lo| x < lo) || hi.is_some_and(|hi| x > hi) {
        let shown = if integer { format!("{}", x as i64) } else { py::float_repr(x) };
        let rng = match (lo, hi) {
            (Some(lo), Some(hi)) => format!("between {} and {}", py::float_repr(lo), py::float_repr(hi)),
            (Some(lo), None) => format!("at least {}", lo as i64),
            _ => String::new(),
        };
        return Err(ReqErr::bad(format!("{k} must be {rng}, got {shown}")));
    }
    Ok(Some(x))
}

/// Everything about a request that can be checked without the engine (HTTP 400): run before queueing and again in
/// complete(). Sampling: null = not set (the model's generation_config default, a random seed).
fn check(body: &Map<String, Value>, g: &Map<String, Value>, spec: i64, mtp: i64) -> Result<Checked, ReqErr> {
    let dflt = |k: &str, d: f64| g.get(k).and_then(|v| v.as_f64()).unwrap_or(d);
    let mut s = Map::new();
    // the engine computes with 32-bit floats and ints and refuses values outside their range
    let mut temp = number(body, "temperature", Some(0.0), None, false)?
        .unwrap_or_else(|| Some(dflt("temperature", 1.0)).filter(|t| *t >= 0.0).unwrap_or(1.0))
        .min(f32::MAX as f64);
    let mut top_p = number(body, "top_p", Some(0.0), Some(1.0), false)?
        .unwrap_or_else(|| Some(dflt("top_p", 1.0)).filter(|p| (0.0..=1.0).contains(p)).unwrap_or(1.0));
    if top_p as f32 <= 0.0 {
        (temp, top_p) = (0.0, 1.0); // a nucleus of nothing but the top token: greedy
    }
    s.insert("temperature".into(), json!(temp));
    s.insert("top_p".into(), json!(top_p));
    let top_k = number(body, "top_k", Some(-1.0), None, true)?.unwrap_or(dflt("top_k", 0.0)) as i64;
    s.insert("top_k".into(), json!(top_k.clamp(0, i32::MAX as i64))); // 0 and -1: off
    s.insert("min_p".into(), json!(number(body, "min_p", Some(0.0), Some(1.0), false)?.unwrap_or(0.0)));
    number(body, "seed", None, None, true)?;
    let seed = match body.get("seed").and_then(|v| v.as_number()) {
        // the engine reads a JSON double: keep the seed below 2^53
        Some(n) => match (n.as_i64(), n.as_u64()) {
            (Some(i), _) => i.rem_euclid(1 << 53),
            (None, Some(u)) => (u % (1 << 53)) as i64,
            _ => (n.as_f64().unwrap_or(0.0) as i128).rem_euclid(1 << 53) as i64,
        },
        None => {
            let mut b = [0u8; 4];
            unsafe { libc::arc4random_buf(b.as_mut_ptr() as *mut libc::c_void, 4) };
            (u32::from_le_bytes(b) & 0x7fff_ffff) as i64
        }
    };
    s.insert("seed".into(), json!(seed));
    if spec != 0 {
        s.insert("spec".into(), json!(spec));
    }
    if mtp != 0 {
        s.insert("mtp".into(), json!(mtp));
    }
    let key = if body.get("max_completion_tokens").is_some_and(|v| !v.is_null()) {
        "max_completion_tokens"
    } else {
        "max_tokens"
    };
    let req_max = number(body, key, Some(-1.0), None, true)?.map(|m| m as i64);
    if req_max == Some(0) {
        return Err(ReqErr::bad(format!("{key} must be at least 1 (or -1 for no limit), got 0")));
    }
    match body.get("stop") {
        None | Some(Value::Null) | Some(Value::String(_)) => {}
        Some(Value::Array(a)) if a.iter().all(|x| x.is_string()) => {}
        Some(_) => return Err(ReqErr::bad("stop must be a string or a list of strings")),
    }
    if !matches!(body.get("chat_template_kwargs"), None | Some(Value::Null) | Some(Value::Object(_))) {
        return Err(ReqErr::bad("chat_template_kwargs must be an object"));
    }
    Ok(Checked { samp: s, req_max: req_max.filter(|&m| m != -1), stops: chat::stop_list(body.get("stop")) })
}

/// One streaming request on the worker side: engine token events -> text pieces -> OpenAI deltas, sent to the
/// HTTP handler as Item::Start / Item::Delta (the worker then sends Item::End or Item::Error). Item::Start goes
/// out with the first generated token (or before the final reply), so the handler commits the 200 only then. With
/// no ctx it only watches for stop strings (a non-streaming request with `stop`): nothing is sent.
struct Stream {
    ctx: Option<StreamCtx>,
    stop_ids: Vec<u32>,
    dec: chat::IncrementalDecoder,
    parser: chat::StreamParser,
    id: String,
    created: i64,
    text: String,       // everything decoded (before any stop-string cut)
    n_ids: usize,       // generated ids seen (events and catch-up), the stop token included
    n_emitted: usize,   // ids up to the stop token or the one that completed a stop string
    n_events: usize,    // token events from the engine (0: it does not stream)
    n_event_ids: usize, // ids that came in token events
    ended: bool,        // a stop token arrived: nothing after it is text
    started: bool,
    backlog: bool, // the client stopped reading: generation was stopped
    t_first: Option<Instant>,
    n_deltas: usize,
    err: Option<String>,
    // for reset()
    thinking: bool,
    tools: Option<Value>,
    stop: Option<Value>,
}

impl Stream {
    fn new(ctx: Option<StreamCtx>, d: Dialect, thinking: bool, tools: Option<&Value>, stop: Option<&Value>) -> Stream {
        Stream {
            ctx,
            stop_ids: vec![],
            dec: Default::default(),
            parser: chat::StreamParser::new(d, thinking, tools, stop),
            id: format!("chatcmpl-{}", chat::random_hex(12)),
            created: now_s() as i64,
            text: String::new(),
            n_ids: 0,
            n_emitted: 0,
            n_events: 0,
            n_event_ids: 0,
            ended: false,
            started: false,
            backlog: false,
            t_first: None,
            n_deltas: 0,
            err: None,
            thinking,
            tools: tools.cloned(),
            stop: stop.cloned(),
        }
    }

    /// Before a retry (nothing was sent): forget what the failed attempt saw.
    fn reset(&mut self) {
        let ctx = self.ctx.take();
        let (d, thinking, tools, stop) = (self.parser.dialect, self.thinking, self.tools.take(), self.stop.take());
        let (id, created) = (std::mem::take(&mut self.id), self.created);
        *self = Stream::new(ctx, d, thinking, tools.as_ref(), stop.as_ref());
        self.id = id;
        self.created = created;
    }

    fn start(&mut self) {
        if let (false, Some(ctx)) = (self.started, &self.ctx) {
            self.started = true;
            let _ = ctx.tx.send(Item::Start { id: self.id.clone(), created: self.created });
        }
    }

    fn put(&mut self, deltas: Result<chat::Deltas, String>) {
        match deltas {
            Ok(ds) => {
                if self.ctx.is_none() || ds.is_empty() {
                    return;
                }
                self.start();
                let ctx = self.ctx.as_ref().unwrap();
                for d in ds {
                    self.n_deltas += 1;
                    ctx.pending.fetch_add(1, Ordering::SeqCst);
                    let _ = ctx.tx.send(Item::Delta(d));
                }
                let waiting = ctx.pending.load(Ordering::SeqCst);
                if waiting > MAX_BACKLOG && !self.backlog {
                    log(&format!("stream: client not reading ({waiting} deltas waiting), stopping generation"));
                    self.backlog = true;
                }
            }
            Err(e) => {
                if self.err.is_none() {
                    self.err = Some(e);
                }
            }
        }
    }

    fn add(&mut self, fmt: &ChatFormat, ids: &[u32], event: bool) {
        self.n_ids += ids.len();
        if event && !ids.is_empty() {
            self.n_events += 1;
            self.n_event_ids += ids.len();
            if self.t_first.is_none() {
                self.t_first = Some(Instant::now());
                self.start();
            }
        }
        if self.stop_ids.is_empty() {
            self.stop_ids = fmt.stop_ids.clone();
        }
        // one id at a time: n_emitted knows which token completed a stop string
        for &t in ids {
            if self.ended || self.parser.stopped || self.err.is_some() {
                return;
            }
            self.n_emitted += 1;
            if self.stop_ids.contains(&t) {
                self.ended = true;
                return;
            }
            match self.dec.add(fmt, &[t]) {
                Ok(piece) if !piece.is_empty() => {
                    self.text += &piece;
                    let d = self.parser.feed(&piece);
                    self.put(d);
                }
                Ok(_) => {}
                Err(e) => self.put(Err(e)),
            }
        }
    }

    /// Engine event -> true to stop generation (client not reading, a stop string was hit, or an error).
    fn on_event(&mut self, fmt: &ChatFormat, ev: &Reply) -> bool {
        if ev.get("event").and_then(|e| e.as_str()) == Some("token") {
            let ids: Vec<u32> = ev
                .get("ids")
                .and_then(|v| v.as_array())
                .map(|a| a.iter().filter_map(|x| x.as_u64().map(|x| x as u32)).collect())
                .unwrap_or_default();
            self.add(fmt, &ids, true);
        }
        self.backlog || self.parser.stopped || self.err.is_some()
    }

    /// The engine's reply is in: catch up on ids no event carried (an engine without streaming), flush the held
    /// text and check it against a full decode. -> (parsed message, stopped on a stop string)
    fn finish(
        &mut self,
        fmt: &ChatFormat,
        gen_ids: &[u32],
        out_ids: &[u32],
        finished: bool,
    ) -> Result<(chat::Parsed, bool), String> {
        if self.n_ids < gen_ids.len() {
            let rest = gen_ids[self.n_ids..].to_vec();
            self.add(fmt, &rest, false);
        }
        if !self.parser.stopped {
            let piece = self.dec.flush(fmt)?;
            self.text += &piece;
            let d = self.parser.feed(&piece);
            self.put(d);
            let full = fmt.decode(out_ids)?;
            if full != self.text {
                // the pieces must add up to the full decode; if not, the full decode wins
                log(&format!(
                    "stream: incremental text differs from the full decode ({} vs {} chars)",
                    self.text.chars().count(),
                    full.chars().count()
                ));
                if let Some(rest) = full.strip_prefix(self.text.as_str()) {
                    let d = self.parser.feed(rest);
                    self.put(d);
                }
                self.text = full;
            }
        }
        let d = self.parser.finish(finished);
        self.put(d);
        if let Some(e) = self.err.take() {
            return Err(e);
        }
        let p = &self.parser;
        Ok((
            chat::Parsed {
                reasoning: p.thinking.then(|| p.reasoning.clone()),
                content: p.content.clone(),
                calls: p.calls.clone(),
            },
            p.stopped,
        ))
    }
}

// ---- HTTP ----

type Body = BoxBody<Bytes, Infallible>;

fn respond(code: u16, ctype: &str, data: Vec<u8>) -> Response<Body> {
    Response::builder()
        .status(StatusCode::from_u16(code).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR))
        .header("Content-Type", ctype)
        .body(Full::new(Bytes::from(data)).boxed())
        .unwrap()
}

fn send_json(code: u16, v: &Value) -> Response<Body> {
    respond(code, "application/json", serde_json::to_vec(v).unwrap())
}

/// A chat completion refused before it was queued (a status line says so).
fn refuse(e: &ReqErr) -> Response<Body> {
    status(&format!("refused {}: {}", e.code, e.message));
    send_error(e)
}

fn send_error(e: &ReqErr) -> Response<Body> {
    send_json(e.code, &json!({"error": {"code": e.code, "message": e.message, "type": e.etype}}))
}

/// Cancels the request when dropped armed: hyper drops the handler future (before the reply started) or the response
/// body (while streaming) when the client goes away. A request still in the queue gives its place and memory back.
struct CancelGuard {
    ticket: Arc<Ticket>,
    armed: bool,
}

impl Drop for CancelGuard {
    fn drop(&mut self) {
        if self.armed {
            self.ticket.cancel.store(true, Ordering::SeqCst);
            drop(self.ticket.claim());
        }
    }
}

/// A connection that fails a write which made no progress for `limit`: a client that stopped reading.
struct StallGuard<S> {
    io: S,
    limit: Duration,
    timer: Option<Pin<Box<tokio::time::Sleep>>>,
}

impl<S> StallGuard<S> {
    fn watch(&mut self, cx: &mut Context<'_>, r: Poll<std::io::Result<usize>>) -> Poll<std::io::Result<usize>> {
        if r.is_ready() {
            self.timer = None;
            return r;
        }
        let limit = self.limit;
        let timer = self.timer.get_or_insert_with(|| Box::pin(tokio::time::sleep(limit)));
        match timer.as_mut().poll(cx) {
            Poll::Ready(()) => Poll::Ready(Err(std::io::ErrorKind::TimedOut.into())),
            Poll::Pending => Poll::Pending,
        }
    }
}

impl<S: AsyncRead + Unpin> AsyncRead for StallGuard<S> {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut tokio::io::ReadBuf<'_>,
    ) -> Poll<std::io::Result<()>> {
        Pin::new(&mut self.io).poll_read(cx, buf)
    }
}

impl<S: AsyncWrite + Unpin> AsyncWrite for StallGuard<S> {
    fn poll_write(mut self: Pin<&mut Self>, cx: &mut Context<'_>, buf: &[u8]) -> Poll<std::io::Result<usize>> {
        let r = Pin::new(&mut self.io).poll_write(cx, buf);
        self.watch(cx, r)
    }
    fn poll_write_vectored(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        bufs: &[std::io::IoSlice<'_>],
    ) -> Poll<std::io::Result<usize>> {
        let r = Pin::new(&mut self.io).poll_write_vectored(cx, bufs);
        self.watch(cx, r)
    }
    fn is_write_vectored(&self) -> bool {
        self.io.is_write_vectored()
    }
    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        Pin::new(&mut self.io).poll_flush(cx)
    }
    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        Pin::new(&mut self.io).poll_shutdown(cx)
    }
}

/// The SSE response body: the worker's items as OpenAI chunks, written as they arrive.
struct SseBody {
    rx: tokio::sync::mpsc::UnboundedReceiver<Item>,
    base: Map<String, Value>,
    include_usage: bool,
    pending: std::collections::VecDeque<Bytes>,
    done: bool,
    guard: CancelGuard,
    /// the worker's count of deltas not yet taken (StreamCtx::pending)
    backlog: Arc<AtomicUsize>,
}

impl SseBody {
    fn event(&mut self, v: &Value) {
        let mut b = b"data: ".to_vec();
        b.extend(serde_json::to_vec(v).unwrap());
        b.extend_from_slice(b"\n\n");
        self.pending.push_back(Bytes::from(b));
    }

    fn chunk(&self, delta: Value, finish: Value) -> Value {
        let mut c = self.base.clone();
        c.insert("choices".into(), json!([{"index": 0, "delta": delta, "finish_reason": finish}]));
        Value::Object(c)
    }

    fn item(&mut self, it: Item) {
        match it {
            Item::Start { .. } => {}
            Item::Delta(d) => {
                self.backlog.fetch_sub(1, Ordering::SeqCst);
                let c = self.chunk(d, Value::Null);
                self.event(&c);
            }
            Item::End(resp) => {
                let mut last = vec![self.chunk(json!({}), resp["choices"][0]["finish_reason"].clone())];
                if self.include_usage {
                    let mut u = self.base.clone();
                    u.insert("choices".into(), json!([]));
                    u.insert("usage".into(), resp["usage"].clone());
                    last.push(Value::Object(u));
                }
                last.last_mut().unwrap()["timings"] = resp["timings"].clone();
                for c in &last {
                    self.event(c);
                }
                self.finish();
            }
            Item::Error(e) => {
                self.event(&json!({"error": {"code": e.code, "message": e.message, "type": e.etype}}));
                self.finish();
            }
        }
    }

    fn finish(&mut self) {
        self.pending.push_back(Bytes::from_static(b"data: [DONE]\n\n"));
        self.done = true;
    }
}

impl hyper::body::Body for SseBody {
    type Data = Bytes;
    type Error = Infallible;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<hyper::body::Frame<Bytes>, Infallible>>> {
        let this = &mut *self;
        loop {
            if let Some(b) = this.pending.pop_front() {
                return Poll::Ready(Some(Ok(hyper::body::Frame::data(b))));
            }
            if this.done {
                this.guard.armed = false;
                return Poll::Ready(None);
            }
            match this.rx.poll_recv(cx) {
                Poll::Pending => return Poll::Pending,
                Poll::Ready(None) => this.finish(),
                Poll::Ready(Some(it)) => this.item(it),
            }
        }
    }
}

struct Http {
    shared: Arc<Shared>,
    jobs: mpsc::Sender<Job>,
    test_hooks: bool,
    /// for checking requests before queueing
    gen_config: Map<String, Value>,
    spec: i64,
    mtp: i64,
    draft_flags: bool,
    max_queue: usize,
    timeout: Duration,
    keep_alive: Duration,
    /// BODY_BUDGET in steps of BODY_STEP
    budget: Arc<Semaphore>,
    /// GET /report: the engine command (without `serve`) and the model dir
    report: (Vec<String>, PathBuf),
}

impl Http {
    /// Read a request body: at most MAX_BODY bytes, within the shared budget, from a client that keeps sending.
    async fn read_body(&self, mut body: Incoming) -> Result<Held, ReqErr> {
        let err = |code, message, etype| ReqErr { code, message, etype };
        let too_large = || {
            err(413, format!("request body too large (at most {MAX_BODY} bytes)"), "invalid_request_error")
        };
        if hyper::body::Body::size_hint(&body).lower() > MAX_BODY as u64 {
            return Err(too_large());
        }
        let deadline = tokio::time::Instant::now() + self.timeout * BODY_DEADLINE;
        let mut data: Vec<u8> = vec![];
        let mut budget: Option<OwnedSemaphorePermit> = None;
        loop {
            let until = deadline.min(tokio::time::Instant::now() + self.timeout);
            let frame = match tokio::time::timeout_at(until, body.frame()).await {
                Err(_) => return Err(err(408, "timed out reading the request body".into(), "invalid_request_error")),
                Ok(None) => break,
                Ok(Some(Err(e))) => return Err(ReqErr::bad(format!("reading the body: {e}"))),
                Ok(Some(Ok(f))) => f,
            };
            let Ok(chunk) = frame.into_data() else { continue };
            if data.len() + chunk.len() > MAX_BODY {
                return Err(too_large());
            }
            let have = budget.as_ref().map_or(0, |b| b.num_permits());
            let need = (data.len() + chunk.len()).div_ceil(BODY_STEP);
            if need > have {
                let Ok(more) = self.budget.clone().try_acquire_many_owned((need - have) as u32) else {
                    return Err(err(503, "server busy: too many large requests waiting".into(), "unavailable_error"));
                };
                match budget.as_mut() {
                    Some(b) => b.merge(more),
                    None => budget = Some(more),
                }
            }
            data.extend_from_slice(&chunk);
        }
        data.shrink_to_fit();
        Ok(Held { data: Bytes::from(data), _budget: budget })
    }

    /// Queue a request for the worker. Dropping the guard armed cancels it.
    fn enqueue(&self, held: Held, out: Out) -> Result<CancelGuard, ReqErr> {
        let queued = self.shared.queue.load(Ordering::SeqCst);
        if queued >= self.max_queue {
            return Err(ReqErr {
                code: 503,
                message: format!("server busy: {queued} requests queued"),
                etype: "unavailable_error",
            });
        }
        self.shared.queue.fetch_add(1, Ordering::SeqCst);
        let ticket = Arc::new(Ticket {
            held: Mutex::new(Some(held)),
            cancel: Arc::new(AtomicBool::new(false)),
            shared: self.shared.clone(),
        });
        let guard = CancelGuard { ticket: ticket.clone(), armed: true };
        if self.jobs.send(Job::Complete { ticket, out }).is_err() {
            return Err(ReqErr::internal("the worker is gone"));
        }
        Ok(guard)
    }

    async fn hook(&self, what: &str, fields: Map<String, Value>) -> Value {
        let (tx, rx) = oneshot::channel();
        let _ = self.jobs.send(Job::Hook { what: what.into(), fields, reply: tx });
        rx.await.unwrap_or(Value::Null)
    }

    /// Server-sent events while the worker generates (see Stream). Errors before the first token are plain JSON
    /// errors with their status; later ones an `error` event before [DONE].
    async fn send_stream(&self, held: Held, include_usage: bool) -> Response<Body> {
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let pending = Arc::new(AtomicUsize::new(0));
        let mut guard = match self.enqueue(held, Out::Stream(StreamCtx { tx, pending: pending.clone() })) {
            Ok(g) => g,
            Err(e) => return refuse(&e),
        };
        // queued, prefilling and until the first token: wait for start (or an error); a client that leaves drops
        // this future
        let (id, created) = match rx.recv().await {
            Some(Item::Start { id, created }) => (id, created),
            Some(Item::Error(e)) => {
                guard.armed = false;
                return send_error(&e);
            }
            _ => {
                guard.armed = false;
                return send_error(&ReqErr::internal("the worker ended the stream before it started"));
            }
        };
        let base = obj(json!({"id": id, "object": "chat.completion.chunk", "created": created,
                              "model": self.shared.model_id, "system_fingerprint": "eryth"}));
        let mut sse =
            SseBody { rx, base, include_usage, pending: Default::default(), done: false, guard, backlog: pending };
        let role = sse.chunk(json!({"role": "assistant", "content": ""}), Value::Null);
        sse.event(&role);
        Response::builder()
            .status(StatusCode::OK)
            .header("Content-Type", "text/event-stream")
            .header("Cache-Control", "no-cache")
            .body(BodyExt::boxed(sse))
            .unwrap()
    }

    async fn handle(&self, req: Request<Incoming>) -> Response<Body> {
        let path = req.uri().path_and_query().map(|p| p.as_str().to_string()).unwrap_or_default();
        let method = req.method().clone();
        if method == Method::GET {
            return match path.as_str() {
                "/health" => {
                    let s = self.shared.status.lock().unwrap();
                    if s.ready {
                        let mut cache = obj(serde_json::to_value(&s.totals).unwrap());
                        cache.insert("snapshots".into(), json!(s.snapshots));
                        cache.insert("snapshot_bytes".into(), json!(s.snapshot_bytes));
                        send_json(
                            200,
                            &json!({"status": "ok", "engine": s.info, "restarts": s.restarts,
                                               "queue": self.shared.queue.load(Ordering::SeqCst), "cache": cache}),
                        )
                    } else {
                        send_error(&ReqErr { code: 503, message: "Loading model".into(), etype: "unavailable_error" })
                    }
                }
                "/v1/models" | "/models" => {
                    let s = self.shared.status.lock().unwrap();
                    let info = |k: &str| s.info.get(k).cloned().unwrap_or(Value::Null);
                    send_json(
                        200,
                        &json!({"object": "list", "data": [{
                        "id": self.shared.model_id, "object": "model", "created": now_s() as i64, "owned_by": "eryth",
                        "meta": {"n_ctx": s.ctx, "bits": info("bits"), "kv_bits": info("kv_bits"), "vocab": info("vocab"),
                                 "preset": info("preset"), "settings": info("settings")}}]}),
                    )
                }
                "/props" => {
                    // what this server runs with, for apps: preset and settings as in the engine's info (protocol.md)
                    let s = self.shared.status.lock().unwrap();
                    if !s.ready {
                        let e = ReqErr { code: 503, message: "Loading model".into(), etype: "unavailable_error" };
                        return send_error(&e);
                    }
                    let info = |k: &str| s.info.get(k).cloned().unwrap_or(Value::Null);
                    let draft =
                        if self.draft_flags { json!({"spec": self.spec, "mtp": self.mtp}) } else { json!("preset") };
                    send_json(
                        200,
                        &json!({"model_alias": self.shared.model_id, "total_slots": 1,
                                "default_generation_settings": {"n_ctx": s.ctx},
                                "preset": info("preset"), "settings": info("settings"), "bits": info("bits"),
                                "kv_bits": info("kv_bits"), "mtp": info("mtp"), "dflash": info("dflash"),
                                "draft_default": draft, "modalities": {"vision": s.vision, "audio": false}}),
                    )
                }
                "/report" => {
                    // docs/report.md: the report without the sweep, plus the preset and settings this server runs
                    let st = {
                        let s = self.shared.status.lock().unwrap();
                        let info = |k: &str| s.info.get(k).cloned().unwrap_or(Value::Null);
                        json!({"preset": info("preset").as_str(), "settings": info("settings").as_object(),
                               "ctx": s.ctx, "ready": s.ready})
                    };
                    let (engine, model) = self.report.clone();
                    match tokio::task::spawn_blocking(move || crate::report::server_report(&engine, &model, st)).await {
                        Ok((code, v)) => send_json(code, &v),
                        Err(e) => send_error(&ReqErr::internal(format!("report: {e}"))),
                    }
                }
                "/test/last" | "/test/state" if self.test_hooks => {
                    send_json(200, &self.hook(&path[6..], Map::new()).await)
                }
                _ => send_error(&ReqErr { code: 404, message: "not found".into(), etype: "not_found_error" }),
            };
        }
        if method != Method::POST {
            return send_error(&ReqErr {
                code: 501,
                message: format!("Unsupported method ({method})"),
                etype: "not_implemented",
            });
        }
        let is_test = self.test_hooks && path == "/test/engine";
        if path != "/v1/chat/completions" && path != "/chat/completions" && !is_test {
            return send_error(&ReqErr { code: 404, message: "not found".into(), etype: "not_found_error" });
        }
        let held = match self.read_body(req.into_body()).await {
            Ok(h) => h,
            Err(e) => return refuse(&e),
        };
        let body: Value = if held.data.is_empty() {
            json!({})
        } else {
            match serde_json::from_slice(&held.data) {
                Ok(v) => v,
                Err(e) => return refuse(&ReqErr::bad(format!("invalid JSON: {e}"))),
            }
        };
        let Value::Object(body) = body else {
            return refuse(&ReqErr::bad("request body must be a JSON object"));
        };
        if is_test {
            if body.contains_key("dump") {
                // the one engine command that writes a file: never over HTTP, whatever --engine-args gave the engine
                return send_error(&ReqErr::bad("dump is not available over HTTP"));
            }
            return send_json(200, &self.hook("engine", body).await);
        }
        // malformed fields: 400 now, not after waiting in the queue
        if let Err(e) = check(&body, &self.gen_config, self.spec, self.mtp) {
            return refuse(&e);
        }
        if self.shared.status.lock().unwrap().vision {
            if let Err(e) = vision::check(body.get("messages")) {
                return refuse(&ReqErr::bad(e));
            }
        }
        let stream = body.get("stream").map(py::truthy).unwrap_or(false);
        let include_usage =
            body.get("stream_options").and_then(|o| o.get("include_usage")).map(py::truthy).unwrap_or(false);
        drop(body);
        if stream {
            return self.send_stream(held, include_usage).await;
        }
        let (tx, rx) = oneshot::channel();
        let mut guard = match self.enqueue(held, Out::Plain(tx)) {
            Ok(g) => g,
            Err(e) => return refuse(&e),
        };
        let r = rx.await; // a client that leaves drops this future, and the guard
        guard.armed = false;
        match r {
            Ok(Ok(resp)) => send_json(200, &resp),
            Ok(Err(e)) => send_error(&e),
            Err(_) => send_error(&ReqErr::internal("the worker dropped the request")),
        }
    }
}

pub(crate) fn default_engine(self_is_engine: bool) -> Vec<String> {
    let exe = std::env::current_exe().unwrap_or_else(|_| PathBuf::from("eryth"));
    if self_is_engine {
        return vec![exe.to_string_lossy().into_owned()];
    }
    // the standalone eryth-server (development): the engine next to it, else the repo's build/eryth
    let dir = exe.parent().map(Path::to_path_buf).unwrap_or_default();
    for p in [dir.join("eryth"), dir.join("../../../build/eryth")] {
        if p.is_file() {
            return vec![p.to_string_lossy().into_owned()];
        }
    }
    vec!["eryth".into()]
}

fn kill_engine_group(shared: &Shared) {
    let pid = shared.engine_pid.load(Ordering::SeqCst);
    if pid > 0 {
        unsafe { libc::killpg(pid, libc::SIGTERM) };
    }
}

/// `eryth server ...`: returns the process exit code.
pub fn main(argv: &[String], self_is_engine: bool) -> i32 {
    if argv.first().is_some_and(|a| a == "--image-helper") {
        return vision::helper_main(&argv[1..]);
    }
    let a = match parse_args(argv) {
        Ok(Parsed::Help) => {
            println!("{USAGE}");
            return 0;
        }
        Ok(Parsed::Run(a)) => *a,
        Err(e) => {
            eprintln!("{}\neryth server: error: {e}", USAGE.lines().take(3).collect::<Vec<_>>().join("\n"));
            return 2;
        }
    };
    if a.harness {
        return crate::harness::run(&a.model);
    }
    let tty = unsafe { libc::isatty(2) } == 1;
    STATUS.store(status_wanted(a.log_requests, std::env::var("ERYTH_LOG").ok().as_deref(), tty), Ordering::Relaxed);
    let fmt = match ChatFormat::load(Path::new(&a.model)) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("eryth server: {e}");
            return 1;
        }
    };
    let model_id = a.model_id.clone().unwrap_or_else(|| {
        let p = std::fs::canonicalize(&a.model).unwrap_or_else(|_| PathBuf::from(&a.model));
        p.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default()
    });
    let cmd = match &a.engine {
        Some(s) => match shlex::split(s) {
            Some(w) if !w.is_empty() => w,
            _ => {
                eprintln!("eryth server: --engine: cannot split {s:?} into words");
                return 2;
            }
        },
        None => default_engine(self_is_engine),
    };
    let report = (cmd.clone(), std::fs::canonicalize(&a.model).unwrap_or_else(|_| PathBuf::from(&a.model)));
    let engine = Engine::new(cmd, &a.model, &a.ctx, a.engine_log.as_ref().map(PathBuf::from), a.engine_flags());
    let stats_log = match &a.stats_log {
        Some(p) => match std::fs::OpenOptions::new().create(true).append(true).open(p) {
            Ok(f) => Some(f),
            Err(e) => {
                eprintln!("eryth server: --stats-log {p}: {e}");
                return 1;
            }
        },
        None => None,
    };
    let listener = match std::net::TcpListener::bind((a.host.as_str(), a.port)) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("eryth server: cannot listen on {}:{}: {e}", a.host, a.port);
            return 1;
        }
    };
    let shared = Arc::new(Shared {
        status: Mutex::new(Status::default()),
        queue: AtomicUsize::new(0),
        engine_pid: AtomicI32::new(0),
        model_id,
    });
    log(&format!("listening on http://{}:{} (loading engine: {})", a.host, a.port, engine.cmd.join(" ")));
    let (jobs_tx, jobs_rx) = mpsc::channel::<Job>();
    let snapshot_bytes = (a.snapshot_gb * 1e9) as u64;
    let gen_config = fmt.gen_config.clone();
    if let Some(p) = a.test_hooks.then(|| std::env::var_os("ERYTH_TEST_IMAGE_HELPER")).flatten().filter(|p| !p.is_empty()) {
        let _ = vision::TEST_HELPER.set(p.into());
    }
    let vision = vision::Config::load(Path::new(&a.model), a.image_max_pixels);
    let worker = Worker {
        cache: PromptCache::new(a.snapshots, snapshot_bytes, a.cache_generated),
        a: a.clone(),
        fmt,
        engine,
        ready: false,
        info: Map::new(),
        ctx: 0,
        restarts: 0,
        stats_log,
        last: Value::Null,
        vision,
        images: Default::default(),
        shared: shared.clone(),
        engine_streams: None,
        n_req: 0,
    };
    std::thread::Builder::new()
        .name("engine".into())
        .spawn(move || {
            let mut w = worker;
            if let Err(e) = w.start_engine() {
                log(&format!("engine failed to start: {e}"));
                w.engine.stop();
                std::process::exit(1);
            }
            w.run(jobs_rx);
        })
        .expect("spawn the worker thread");

    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().expect("tokio runtime");
    let shared2 = shared.clone();
    rt.block_on(async move {
        let shared = shared2;
        listener.set_nonblocking(true).expect("nonblocking listener");
        let listener = tokio::net::TcpListener::from_std(listener).expect("tokio listener");
        let http = Arc::new(Http {
            shared: shared.clone(),
            jobs: jobs_tx,
            test_hooks: a.test_hooks,
            gen_config,
            spec: a.spec.unwrap_or(0),
            mtp: a.mtp.unwrap_or(0),
            draft_flags: a.draft_flags(),
            max_queue: a.max_queue,
            timeout: Duration::from_secs_f64(a.http_timeout),
            keep_alive: Duration::from_secs_f64(a.keep_alive),
            budget: Arc::new(Semaphore::new(BODY_BUDGET / BODY_STEP)),
            report,
        });
        let slots = Arc::new(Semaphore::new(a.max_connections));
        let mut sigint = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::interrupt()).unwrap();
        let mut sigterm = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).unwrap();
        loop {
            tokio::select! {
                r = listener.accept() => {
                    let Ok((stream, _)) = r else {
                        // e.g. out of file descriptors: the connection stays pending, so don't spin
                        tokio::time::sleep(Duration::from_millis(50)).await;
                        continue;
                    };
                    let Ok(slot) = slots.clone().try_acquire_owned() else {
                        let _ = stream.try_write(
                            b"HTTP/1.1 503 Service Unavailable\r\nConnection: close\r\nContent-Length: 0\r\n\r\n",
                        );
                        continue;
                    };
                    let http = http.clone();
                    tokio::spawn(async move {
                        let _slot = slot;
                        let (limit, idle) = (http.timeout, http.keep_alive);
                        let stream = StallGuard { io: stream, limit, timer: None };
                        let svc = hyper::service::service_fn(move |req| {
                            let http = http.clone();
                            async move { Ok::<_, Infallible>(http.handle(req).await) }
                        });
                        let _ = hyper::server::conn::http1::Builder::new()
                            .timer(hyper_util::rt::TokioTimer::new())
                            // hyper's header timer also runs while a kept-alive connection waits for its next request
                            .header_read_timeout(idle)
                            .serve_connection(hyper_util::rt::TokioIo::new(stream), svc)
                            .await;
                    });
                }
                _ = sigint.recv() => break,
                _ = sigterm.recv() => break,
            }
        }
    });
    kill_engine_group(&shared);
    0
}

#[cfg(test)]
#[path = "server_tests.rs"]
mod tests;
