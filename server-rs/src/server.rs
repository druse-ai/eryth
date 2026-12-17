//! OpenAI-compatible chat server for the eryth Metal engine. A port of server/server.py.
//!
//! Endpoints: POST /v1/chat/completions (non-streaming; stream=true gets the whole answer as one SSE chunk),
//! GET /v1/models, GET /health (503 until the engine has loaded, like llama-server).
//!
//! The server owns the chat template, tokenization, reasoning/tool-call parsing and the prompt cache; the engine
//! (docs/protocol.md) only sees token ids. Requests run one at a time, in arrival order, on one worker thread
//! that owns the engine; HTTP runs on a single-threaded tokio runtime and hands each request to the worker over
//! a channel, with a per-request reply channel (the seam for token streaming).
//! Replies carry llama-server-style `timings` (prompt_n = tokens prefilled for this request, prompt_ms,
//! predicted_n, predicted_ms, cache_n) measured by the engine around GPU work, plus server-side extras
//! (render_ms, tokenize_ms, cache_ms, wall_ms, cache source).

use crate::chat::{self, ChatFormat};
use crate::engine::{obj, Engine, EngineErr, Load, PromptCache, Reply, Totals};
use crate::py;
use bytes::Bytes;
use http_body_util::{combinators::BoxBody, BodyExt, Full};
use hyper::{body::Incoming, Method, Request, Response, StatusCode};
use serde_json::{json, Map, Value};
use std::convert::Infallible;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::oneshot;

pub const USAGE: &str = "\
usage: eryth server --model DIR [--engine CMD] [--engine-args ARGS] [--engine-log FILE] [--ctx N|auto]
                    [--kv {8,16}] [--host HOST] [--port PORT] [--model-id ID] [--snapshots K]
                    [--snapshot-gb GB] [--spec N] [--stats-log FILE]

OpenAI-compatible chat server for the eryth Metal engine (docs/server.md).
POST /v1/chat/completions, GET /v1/models, GET /health (503 until the engine has loaded).

options:
  --model DIR         model snapshot dir (chat_template.jinja, tokenizer.json, weights)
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
  --spec N            prompt-lookup draft length passed to generate (0 = off, default)
  --stats-log FILE    append one JSON line per request (timings, cache) here";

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
    pub spec: i64,
    pub stats_log: Option<String>,
    /// /test/* endpoints for server/tests (the Python tests read the server's internals through them)
    pub test_hooks: bool,
    /// JSON-lines access to the chat formatting for server/tests, no HTTP, no engine
    pub harness: bool,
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
        spec: 0,
        stats_log: None,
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
            "--spec" => {
                let v = val()?;
                a.spec = v.parse().map_err(|_| bad("--spec", &v))?;
            }
            "--stats-log" => a.stats_log = Some(val()?),
            "--test-hooks" => a.test_hooks = true,
            "--harness" => a.harness = true,
            f => return Err(format!("unrecognized arguments: {f}")),
        }
        i += 1;
    }
    if !have_model && !a.harness {
        return Err("the following arguments are required: --model".into());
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

/// A streaming request: the worker puts items on `tx`; the handler sets `cancel` when the client goes away.
pub struct StreamCtx {
    pub tx: tokio::sync::mpsc::UnboundedSender<Item>,
    pub cancel: Arc<AtomicBool>,
}

pub enum Out {
    Plain(oneshot::Sender<Result<Value, ReqErr>>),
    Stream(StreamCtx),
}

pub enum Job {
    Complete {
        body: Map<String, Value>,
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
    shared: Arc<Shared>,
}

impl Worker {
    fn publish(&self) {
        let mut s = self.shared.status.lock().unwrap();
        s.ready = self.ready;
        s.info = Value::Object(self.info.clone());
        s.ctx = if self.info.is_empty() { None } else { Some(self.ctx) };
        s.restarts = self.restarts;
        s.totals = self.cache.totals.clone();
        s.snapshots = self.cache.snaps.len();
        s.snapshot_bytes = self.cache.snapshot_bytes();
        self.shared.engine_pid.store(self.engine.pid().map(|p| p as i32).unwrap_or(0), Ordering::SeqCst);
    }

    // ---- engine lifecycle ----
    fn start_engine(&mut self) -> Result<(), EngineErr> {
        self.ready = false;
        self.publish();
        self.engine.start()?;
        self.shared.engine_pid.store(self.engine.pid().map(|p| p as i32).unwrap_or(0), Ordering::SeqCst);
        self.info = self.engine.call("info", Map::new())?; // answers once the model is loaded
        self.ctx = self
            .info
            .get("ctx")
            .and_then(|v| v.as_i64())
            .ok_or_else(|| EngineErr::Error("info: no ctx in the reply".into()))?;
        self.cache.clear(None);
        let leftovers: Vec<Value> = self.info.get("snapshots").and_then(|v| v.as_array()).cloned().unwrap_or_default();
        for name in leftovers {
            // a fresh engine has none; don't trust leftovers
            self.engine.call("drop", obj(json!({"name": name})))?;
        }
        self.engine.call("reset", Map::new())?;
        self.ready = true;
        self.publish();
        log(&format!("engine ready: {}", Value::Object(self.info.clone())));
        Ok(())
    }

    fn restart_engine(&mut self) -> Result<(), EngineErr> {
        self.restarts += 1;
        log(&format!("engine died, restarting (restart {})", self.restarts));
        self.engine.stop();
        self.start_engine()
    }

    fn run(mut self, jobs: mpsc::Receiver<Job>) {
        for job in jobs {
            match job {
                Job::Complete { body, out } => {
                    self.shared.queue.fetch_sub(1, Ordering::SeqCst);
                    match out {
                        Out::Plain(reply) => {
                            let r = self.complete(&body, None);
                            self.publish();
                            let _ = reply.send(r);
                        }
                        Out::Stream(ctx) => {
                            let tx = ctx.tx.clone();
                            let r = if ctx.cancel.load(Ordering::SeqCst) {
                                Err(ReqErr::internal("ClientGone: gone while queued"))
                            } else {
                                self.complete(&body, Some(ctx))
                            };
                            self.publish();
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
    fn sampling(&self, body: &Map<String, Value>) -> Result<Map<String, Value>, ReqErr> {
        let g = &self.fmt.gen_config;
        // body.get(k, default): a key that is present wins even when it is null (null -> 0)
        let pick = |k: &str, dflt: Value| -> Value {
            body.get(k).cloned().unwrap_or_else(|| g.get(k).cloned().unwrap_or(dflt))
        };
        let f = |v: Value| -> Result<f64, ReqErr> {
            if v.is_null() {
                Ok(0.0)
            } else {
                py::to_float(&v).map_err(ReqErr::internal)
            }
        };
        let mut s = Map::new();
        s.insert("temperature".into(), json!(f(pick("temperature", json!(1.0)))?));
        s.insert("top_p".into(), json!(f(pick("top_p", json!(1.0)))?));
        let top_k = pick("top_k", json!(0));
        let top_k = if py::truthy(&top_k) { py::to_int(&top_k).map_err(ReqErr::internal)? } else { 0 };
        s.insert("top_k".into(), json!(top_k));
        s.insert("min_p".into(), json!(f(body.get("min_p").cloned().unwrap_or(json!(0.0)))?));
        // Python: body.get("seed", random) and int(); a null seed (a TypeError there) also gets a random one here
        let seed = match body.get("seed") {
            Some(v) if !v.is_null() => py::to_int(v).map_err(ReqErr::internal)?,
            _ => {
                let mut b = [0u8; 4];
                unsafe { libc::arc4random_buf(b.as_mut_ptr() as *mut libc::c_void, 4) };
                (u32::from_le_bytes(b) & 0x7fff_ffff) as i64
            }
        };
        s.insert("seed".into(), json!(seed));
        if self.a.spec != 0 {
            s.insert("spec".into(), json!(self.a.spec));
        }
        Ok(s)
    }

    /// One chat completion; `stream`: send deltas to a streaming handler as they are generated.
    fn complete(&mut self, body: &Map<String, Value>, stream: Option<StreamCtx>) -> Result<Value, ReqErr> {
        if !self.ready {
            return Err(ReqErr { code: 503, message: "Loading model".into(), etype: "unavailable_error" });
        }
        let t_start = Instant::now();
        let msgs = match body.get("messages") {
            Some(Value::Array(m)) if !m.is_empty() => m,
            _ => return Err(ReqErr::bad("messages must be a non-empty list")),
        };
        let mut tools = body.get("tools").filter(|t| py::truthy(t));
        if body.get("tool_choice") == Some(&json!("none")) {
            tools = None;
        }
        let kw = chat::template_kwargs(body).map_err(ReqErr::internal)?;
        let norm = chat::normalize_messages(msgs).map_err(|e| ReqErr::bad(e.0))?;
        let text = self.fmt.render(&Value::Array(norm), tools, true, &kw).map_err(|e| ReqErr::bad(e.0))?;
        let t_render = Instant::now();
        let prompt = self.fmt.encode(&text);
        let t_tok = Instant::now();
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
        let req_max = match body.get("max_completion_tokens") {
            Some(v) => v.clone(),
            None => body.get("max_tokens").cloned().unwrap_or(Value::Null),
        };
        let max_tokens = if req_max.is_null() {
            room
        } else {
            let m = py::to_int(&req_max).map_err(ReqErr::internal)?;
            if m < 0 {
                room
            } else {
                m.min(room)
            }
        };
        let samp = self.sampling(body)?;
        let mut gen_fields = obj(json!({"max_tokens": max_tokens, "stop_ids": self.fmt.stop_ids}));
        gen_fields.extend(samp);

        let mut st = stream.map(|ctx| Stream::new(ctx, chat::thinking_on(&kw), tools, body.get("stop")));
        let mut result = None;
        for attempt in 0..2 {
            let r = match st.as_mut() {
                None => self
                    .cache
                    .load(&mut self.engine, &prompt)
                    .and_then(|load| self.engine.call("generate", gen_fields.clone()).map(|g| (load, g))),
                Some(st) => match self.cache.load(&mut self.engine, &prompt) {
                    Err(e) => Err(e),
                    Ok(load) => {
                        if st.ctx.cancel.load(Ordering::SeqCst) {
                            // gone during prefill: the live state is the prompt, as cached
                            return Err(ReqErr::internal("ClientGone: gone during prefill"));
                        }
                        st.start();
                        let mut f = gen_fields.clone();
                        f.insert("stream".into(), Value::Bool(true));
                        let fmt = &self.fmt;
                        self.engine.call_stream("generate", f, &mut |ev| st.on_event(fmt, ev)).map(|g| (load, g))
                    }
                },
            };
            let streamed = st.as_ref().map(|s| s.n_ids > 0).unwrap_or(false); // tokens went out: cannot start over
            match r {
                Ok(x) => {
                    result = Some(x);
                    break;
                }
                Err(EngineErr::Died(msg)) => {
                    self.restart_engine()?;
                    if attempt == 1 || streamed {
                        return Err(EngineErr::Died(msg).into());
                    }
                }
                Err(EngineErr::Error(msg)) => {
                    // e.g. a snapshot the engine no longer has: start clean once
                    log(&format!("engine error, retrying from an empty state: {msg}"));
                    self.cache.clear(Some(&mut self.engine));
                    if attempt == 1 || streamed {
                        return Err(EngineErr::Error(msg).into());
                    }
                }
            }
        }
        let (load, gen) = result.expect("loop returns or breaks");
        let ids: Vec<u32> = gen
            .get("ids")
            .and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_u64().map(|x| x as u32)).collect())
            .ok_or_else(|| ReqErr::internal("KeyError: 'ids'"))?;
        self.cache.generated(&ids, gen.get("n_tokens").and_then(|v| v.as_u64()).map(|n| n as usize));
        if let Some(e) = st.as_mut().and_then(|s| s.err.take()) {
            return Err(ReqErr::internal(e));
        }
        let hit_stop = ids.last().map(|t| self.fmt.stop_ids.contains(t)).unwrap_or(false);
        let out_ids = if hit_stop { &ids[..ids.len() - 1] } else { &ids[..] };
        let engine_stop = gen.get("finish") == Some(&json!("stop")) || hit_stop;
        let (out_text, p, stopped_on_str) = match st.as_mut() {
            None => {
                let mut out_text = self.fmt.decode(out_ids);
                let stops: Vec<String> = match body.get("stop") {
                    Some(Value::String(s)) => vec![s.clone()],
                    Some(Value::Array(a)) => a.iter().filter_map(|x| x.as_str().map(String::from)).collect(),
                    _ => vec![],
                };
                let mut stopped_on_str = false;
                for s in stops {
                    if let Some(j) = out_text.find(&s) {
                        if !s.is_empty() {
                            out_text.truncate(j);
                            stopped_on_str = true;
                        }
                    }
                }
                let finished = engine_stop || stopped_on_str;
                let p = chat::parse_output(&out_text, chat::thinking_on(&kw), tools, finished);
                (out_text, p, stopped_on_str)
            }
            Some(st) => {
                let (p, stopped) = st.finish(&self.fmt, &ids, out_ids, engine_stop).map_err(ReqErr::internal)?;
                (st.parser.raw.clone(), p, stopped)
            }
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
        if let Some(st) = &st {
            // time to the first generated token (request arrival -> its event), and decode speed as the client saw
            // it: tokens after the first over the time since the first
            let t = timings.as_object_mut().unwrap();
            t.insert("ttft_ms".into(), json!(st.t_first.map(|f| round1((f - t_start).as_secs_f64() * 1000.0))));
            let rate = st.t_first.and_then(|f| {
                let dt = f.elapsed().as_secs_f64();
                (ids.len() > 1 && dt > 0.0).then(|| ((ids.len() - 1) as f64 / dt * 100.0).round() / 100.0)
            });
            t.insert("stream_per_second".into(), json!(rate));
            t.insert("stream_deltas".into(), json!(st.n_deltas));
            if gen.get("cancelled") == Some(&Value::Bool(true)) {
                t.insert("cancelled".into(), json!(if stopped_on_str { "stop_string" } else { "client" }));
            }
        }
        let n_calls = p.calls.len();
        let resp = json!({
            "id": st.as_ref().map(|s| s.id.clone()).unwrap_or_else(|| format!("chatcmpl-{}", chat::random_hex(12))),
            "object": "chat.completion",
            "created": st.as_ref().map(|s| s.created).unwrap_or(now_s() as i64), "model": self.shared.model_id, "system_fingerprint": "eryth",
            "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
            "usage": {"prompt_tokens": prompt.len(), "completion_tokens": ids.len(),
                      "total_tokens": prompt.len() + ids.len(),
                      "prompt_tokens_details": {"cached_tokens": load.cache_n}},
            "timings": timings,
        });
        if self.a.test_hooks {
            self.last =
                json!({"prompt_ids": prompt, "prompt_text": text, "gen": gen, "load": load, "out_text": out_text});
        }
        if let Some(f) = self.stats_log.as_mut() {
            let mut row = obj(json!({"t": (now_s() * 100.0).round() / 100.0, "prompt_tokens": prompt.len(),
                                     "completion_tokens": ids.len(), "finish": finish, "tool_calls": n_calls}));
            row.extend(obj(timings.clone()));
            let _ = writeln!(f, "{}", Value::Object(row));
            let _ = f.flush();
        }
        log_request(prompt.len(), &load, pn, &timings, dn, finish, wall_ms, st.is_some());
        Ok(resp)
    }
}

#[allow(clippy::too_many_arguments)]
fn log_request(prompt: usize, load: &Load, pn: i64, t: &Value, dn: i64, finish: &str, wall_ms: f64, stream: bool) {
    let mut s = format!(
        "req prompt={prompt} cache={}({}) prefill={pn} {:.0}t/s gen={dn} {:.1}t/s finish={finish} wall={:.1}s",
        load.cache_n,
        load.source,
        t["prompt_per_second"].as_f64().unwrap_or(0.0),
        t["predicted_per_second"].as_f64().unwrap_or(0.0),
        wall_ms / 1000.0
    );
    if stream {
        s += &format!(" stream ttft={}ms", t["ttft_ms"]);
        if let Some(c) = t.get("cancelled").and_then(|c| c.as_str()) {
            s += &format!(" cancelled={c}");
        }
    }
    log(&s);
}

/// One streaming request on the worker side: engine token events -> text pieces -> OpenAI deltas, sent to the
/// HTTP handler as Item::Start / Item::Delta (the worker then sends Item::End or Item::Error).
struct Stream {
    ctx: StreamCtx,
    stop_ids: Vec<u32>,
    dec: chat::IncrementalDecoder,
    parser: chat::StreamParser,
    id: String,
    created: i64,
    text: String, // everything decoded (before any stop-string cut)
    n_ids: usize, // generated ids seen in events, the stop token included
    ended: bool,  // a stop token arrived: nothing after it is text
    started: bool,
    t_first: Option<Instant>,
    n_deltas: usize,
    err: Option<String>,
}

impl Stream {
    fn new(ctx: StreamCtx, thinking: bool, tools: Option<&Value>, stop: Option<&Value>) -> Stream {
        Stream {
            ctx,
            stop_ids: vec![],
            dec: Default::default(),
            parser: chat::StreamParser::new(thinking, tools, stop),
            id: format!("chatcmpl-{}", chat::random_hex(12)),
            created: now_s() as i64,
            text: String::new(),
            n_ids: 0,
            ended: false,
            started: false,
            t_first: None,
            n_deltas: 0,
            err: None,
        }
    }

    fn start(&mut self) {
        if !self.started {
            self.started = true;
            let _ = self.ctx.tx.send(Item::Start { id: self.id.clone(), created: self.created });
        }
    }

    fn put(&mut self, deltas: Result<chat::Deltas, String>) {
        match deltas {
            Ok(ds) => {
                for d in ds {
                    self.n_deltas += 1;
                    let _ = self.ctx.tx.send(Item::Delta(d));
                }
            }
            Err(e) => {
                if self.err.is_none() {
                    self.err = Some(e);
                }
            }
        }
    }

    fn add(&mut self, fmt: &ChatFormat, ids: &[u32]) {
        self.n_ids += ids.len();
        if self.t_first.is_none() && !ids.is_empty() {
            self.t_first = Some(Instant::now());
        }
        if self.ended || self.parser.stopped {
            return;
        }
        if self.stop_ids.is_empty() {
            self.stop_ids = fmt.stop_ids.clone();
        }
        let mut ids = ids;
        if let Some(k) = ids.iter().position(|t| self.stop_ids.contains(t)) {
            ids = &ids[..k];
            self.ended = true;
        }
        let piece = self.dec.add(fmt, ids);
        self.text += &piece;
        let d = self.parser.feed(&piece);
        self.put(d);
    }

    /// Engine event -> true to stop generation (client gone, a stop string was hit, or a parser error).
    fn on_event(&mut self, fmt: &ChatFormat, ev: &Reply) -> bool {
        if ev.get("event").and_then(|e| e.as_str()) == Some("token") {
            let ids: Vec<u32> = ev
                .get("ids")
                .and_then(|v| v.as_array())
                .map(|a| a.iter().filter_map(|x| x.as_u64().map(|x| x as u32)).collect())
                .unwrap_or_default();
            self.add(fmt, &ids);
        }
        self.ctx.cancel.load(Ordering::SeqCst) || self.parser.stopped || self.err.is_some()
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
            self.add(fmt, &rest);
        }
        if !self.parser.stopped {
            let piece = self.dec.flush(fmt);
            self.text += &piece;
            let d = self.parser.feed(&piece);
            self.put(d);
            let full = fmt.decode(out_ids);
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

fn send_error(e: &ReqErr) -> Response<Body> {
    send_json(e.code, &json!({"error": {"code": e.code, "message": e.message, "type": e.etype}}))
}

/// Sets the request's cancel flag when dropped armed: hyper drops the handler future (before the stream
/// started) or the response body (while streaming) when the client goes away.
struct CancelGuard {
    cancel: Arc<AtomicBool>,
    armed: bool,
}

impl Drop for CancelGuard {
    fn drop(&mut self) {
        if self.armed {
            self.cancel.store(true, Ordering::SeqCst);
        }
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
                if e.code == 500 {
                    log(&format!("request failed: {}", e.message));
                }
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
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Result<hyper::body::Frame<Bytes>, Infallible>>> {
        use std::task::Poll;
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
}

impl Http {
    async fn hook(&self, what: &str, fields: Map<String, Value>) -> Value {
        let (tx, rx) = oneshot::channel();
        let _ = self.jobs.send(Job::Hook { what: what.into(), fields, reply: tx });
        rx.await.unwrap_or(Value::Null)
    }

    /// Server-sent events while the worker generates (see Stream). Errors before the first token are plain JSON
    /// errors with their status; later ones an `error` event before [DONE].
    async fn send_stream(&self, body: Map<String, Value>) -> Response<Body> {
        let include_usage =
            body.get("stream_options").and_then(|o| o.get("include_usage")).map(py::truthy).unwrap_or(false);
        let cancel = Arc::new(AtomicBool::new(false));
        let mut guard = CancelGuard { cancel: cancel.clone(), armed: true };
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        self.shared.queue.fetch_add(1, Ordering::SeqCst);
        if self.jobs.send(Job::Complete { body, out: Out::Stream(StreamCtx { tx, cancel }) }).is_err() {
            return send_error(&ReqErr::internal("the worker is gone"));
        }
        // queued and prefilling: wait for start (or an error); a client that leaves drops this future
        let (id, created) = match rx.recv().await {
            Some(Item::Start { id, created }) => (id, created),
            Some(Item::Error(e)) => {
                guard.armed = false;
                if e.code == 500 {
                    log(&format!("request failed: {}", e.message));
                }
                return send_error(&e);
            }
            _ => {
                guard.armed = false;
                return send_error(&ReqErr::internal("the worker ended the stream before it started"));
            }
        };
        let base = obj(json!({"id": id, "object": "chat.completion.chunk", "created": created,
                              "model": self.shared.model_id, "system_fingerprint": "eryth"}));
        let mut sse = SseBody { rx, base, include_usage, pending: Default::default(), done: false, guard };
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
                        "meta": {"n_ctx": s.ctx, "bits": info("bits"), "kv_bits": info("kv_bits"), "vocab": info("vocab")}}]}),
                    )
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
        let data = match req.into_body().collect().await {
            Ok(b) => b.to_bytes(),
            Err(e) => return send_error(&ReqErr::bad(format!("reading the body: {e}"))),
        };
        let body: Value = if data.is_empty() {
            json!({})
        } else {
            match serde_json::from_slice(&data) {
                Ok(v) => v,
                Err(e) => return send_error(&ReqErr::bad(format!("invalid JSON: {e}"))),
            }
        };
        let Value::Object(body) = body else {
            return send_error(&ReqErr::bad("request body must be a JSON object"));
        };
        if is_test {
            return send_json(200, &self.hook("engine", body).await);
        }
        if body.get("stream").map(py::truthy).unwrap_or(false) {
            return self.send_stream(body).await;
        }
        let (tx, rx) = oneshot::channel();
        self.shared.queue.fetch_add(1, Ordering::SeqCst);
        if self.jobs.send(Job::Complete { body, out: Out::Plain(tx) }).is_err() {
            return send_error(&ReqErr::internal("the worker is gone"));
        }
        match rx.await {
            Ok(Ok(resp)) => send_json(200, &resp),
            Ok(Err(e)) => {
                if e.code == 500 {
                    log(&format!("request failed: {}", e.message));
                }
                send_error(&e)
            }
            Err(_) => send_error(&ReqErr::internal("the worker dropped the request")),
        }
    }
}

fn default_engine(self_is_engine: bool) -> Vec<String> {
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
    let mut extra: Vec<String> = a.kv.map(|k| vec!["--kv".into(), k.to_string()]).unwrap_or_default();
    extra.extend(shlex::split(&a.engine_args).unwrap_or_default());
    let engine = Engine::new(cmd, &a.model, &a.ctx, a.engine_log.as_ref().map(PathBuf::from), extra);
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
    let worker = Worker {
        cache: PromptCache::new(a.snapshots, snapshot_bytes),
        a: a.clone(),
        fmt,
        engine,
        ready: false,
        info: Map::new(),
        ctx: 0,
        restarts: 0,
        stats_log,
        last: Value::Null,
        shared: shared.clone(),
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
        let http = Arc::new(Http { shared: shared.clone(), jobs: jobs_tx, test_hooks: a.test_hooks });
        let mut sigint = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::interrupt()).unwrap();
        let mut sigterm = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).unwrap();
        loop {
            tokio::select! {
                r = listener.accept() => {
                    let Ok((stream, _)) = r else { continue };
                    let http = http.clone();
                    tokio::spawn(async move {
                        let svc = hyper::service::service_fn(move |req| {
                            let http = http.clone();
                            async move { Ok::<_, Infallible>(http.handle(req).await) }
                        });
                        let _ = hyper::server::conn::http1::Builder::new()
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
