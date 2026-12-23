//! OpenAI-compatible streaming speech server for Breeze TTS 2 (`eryth server --model <breeze_dir>`).
//!
//! Endpoints (matching the fleet speech servers):
//!   GET  /health               503 until loaded, else {"ok", "machine", "busy", "loaded"}
//!   GET  /v1/models            {"object":"list", "data":[{"id":"breeze","kind":"tts",...}], "backend":"eryth"}
//!   GET  /v1/voices?model=     {"voices":[...], "details":[{"name","gender","language","description"}]}
//!   GET  /v1/voices/loudness   {"target_lufs", "max_gain_db", "voices":[...]}
//!   POST /v1/audio/speech      JSON -> bounded WAV or streaming open-length WAV (X-Stream: 1, X-Sample-Rate: 24000)

use crate::args::Args;
use crate::loudness::{bounded_wav_header, pcm16_bytes, stream_wav_header, whole_line, GainTable, StreamLevel};
use crate::voices::{split_segments, VoiceLibrary};
use base64::Engine as _;
use bytes::Bytes;
use http_body_util::{combinators::BoxBody, BodyExt, Full};
use hyper::body::{Body, Frame, Incoming};
use hyper::{Method, Request, Response, StatusCode};
use serde_json::{json, Value};
use std::convert::Infallible;
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::{Duration, Instant};
use tokenizers::Tokenizer;
use tokio::sync::mpsc;

const MAX_BODY: usize = 4 << 20;
const BREEZE_WAIT_S: u64 = 20;

pub fn is_breeze_model(model_dir: &str) -> bool {
    let Ok(txt) = fs::read_to_string(Path::new(model_dir).join("config.json")) else { return false };
    let Ok(v) = serde_json::from_str::<Value>(&txt) else { return false };
    v.get("model_type").and_then(Value::as_str) == Some("breeze_tts")
}

struct TtsEngine {
    cmd: Vec<String>,
    model: String,
    ctx: String,
    extra_args: Vec<String>,
    child: Option<Child>,
    stdin: Option<ChildStdin>,
    stdout: Option<BufReader<ChildStdout>>,
    sample_rate: u32,
}

impl TtsEngine {
    fn new(cmd: Vec<String>, model: String, ctx: String, extra_args: Vec<String>) -> Self {
        Self { cmd, model, ctx, extra_args, child: None, stdin: None, stdout: None, sample_rate: 24000 }
    }

    fn start(&mut self) -> Result<(), String> {
        self.stop();
        let mut c = Command::new(&self.cmd[0]);
        c.args(&self.cmd[1..]);
        c.args(["serve", "--model", &self.model]);
        if self.ctx != "auto" {
            c.args(["--ctx", &self.ctx]);
        }
        c.args(&self.extra_args);
        c.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::inherit());
        let mut child = c.spawn().map_err(|e| format!("spawn engine: {e}"))?;
        let stdin = child.stdin.take().ok_or("missing engine stdin")?;
        let stdout = BufReader::new(child.stdout.take().ok_or("missing engine stdout")?);
        self.child = Some(child);
        self.stdin = Some(stdin);
        self.stdout = Some(stdout);
        let info = self.send_sync(&json!({"cmd": "info"}))?;
        if let Some(sr) = info.get("sample_rate").and_then(Value::as_u64) {
            self.sample_rate = sr as u32;
        }
        Ok(())
    }

    fn stop(&mut self) {
        self.stdin.take();
        self.stdout.take();
        if let Some(mut c) = self.child.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }

    fn ensure_alive(&mut self) -> Result<(), String> {
        if let Some(c) = &mut self.child {
            if c.try_wait().ok().flatten().is_none() {
                return Ok(());
            }
        }
        self.start()
    }

    fn send_line(&mut self, v: &Value) -> Result<(), String> {
        let sin = self.stdin.as_mut().ok_or("engine stdin closed")?;
        let s = serde_json::to_string(v).map_err(|e| e.to_string())?;
        sin.write_all(s.as_bytes()).and_then(|_| sin.write_all(b"\n")).and_then(|_| sin.flush())
            .map_err(|e| format!("engine write: {e}"))
    }

    fn read_json(&mut self) -> Result<Value, String> {
        let sout = self.stdout.as_mut().ok_or("engine stdout closed")?;
        let mut line = String::new();
        let n = sout.read_line(&mut line).map_err(|e| format!("engine read: {e}"))?;
        if n == 0 {
            return Err("engine exited unexpectedly".into());
        }
        serde_json::from_str(&line).map_err(|e| format!("bad engine JSON: {e}"))
    }

    fn send_sync(&mut self, v: &Value) -> Result<Value, String> {
        self.send_line(v)?;
        let r = self.read_json()?;
        if r.get("ok").and_then(Value::as_bool) != Some(true) {
            return Err(r.get("error").and_then(Value::as_str).unwrap_or("engine error").into());
        }
        Ok(r)
    }

    fn synthesize_segment<F>(
        &mut self,
        req: &Value,
        stream: bool,
        cancel: &AtomicBool,
        mut on_pcm: F,
    ) -> Result<(), String>
    where
        F: FnMut(&[f32]) -> Result<(), String>,
    {
        self.ensure_alive()?;
        self.send_line(req)?;
        let mut cancel_sent = false;
        loop {
            if stream && !cancel_sent && cancel.load(Ordering::Relaxed) {
                let _ = self.send_line(&json!({"cmd": "cancel"}));
                cancel_sent = true;
            }
            let msg = self.read_json()?;
            if msg.get("event").and_then(Value::as_str) == Some("audio") {
                if let Some(b64) = msg.get("f32_b64").and_then(Value::as_str) {
                    let pcm = decode_f32_b64(b64)?;
                    if !pcm.is_empty() && !cancel.load(Ordering::Relaxed) {
                        on_pcm(&pcm)?;
                    }
                }
                continue;
            }
            // Final reply line
            if cancel_sent {
                // Consume the reply to the cancel command so the pipe stays 1:1 synchronized.
                let _ = self.read_json();
            }
            if msg.get("ok").and_then(Value::as_bool) != Some(true) {
                return Err(msg.get("error").and_then(Value::as_str).unwrap_or("synthesize failed").into());
            }
            if let Some(why @ ("silence" | "length")) = msg.get("stop").and_then(Value::as_str) {
                eprintln!("[breeze-server] line ended early on {why} (the model stalled)");
            }
            if !stream {
                if let Some(b64) = msg.get("f32_b64").and_then(Value::as_str) {
                    let pcm = decode_f32_b64(b64)?;
                    if !pcm.is_empty() {
                        on_pcm(&pcm)?;
                    }
                }
            }
            return Ok(());
        }
    }
}

impl Drop for TtsEngine {
    fn drop(&mut self) {
        self.stop();
    }
}

fn decode_f32_b64(b64: &str) -> Result<Vec<f32>, String> {
    let raw = base64::engine::general_purpose::STANDARD.decode(b64).map_err(|e| format!("b64: {e}"))?;
    if raw.len() % 4 != 0 {
        return Err("odd f32 payload length".into());
    }
    let mut out = Vec::with_capacity(raw.len() / 4);
    for c in raw.chunks_exact(4) {
        out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
    }
    Ok(out)
}

/// Streaming HTTP body backed by an unbounded channel, with drop-guard cancellation on client disconnect.
struct StreamBody {
    rx: mpsc::UnboundedReceiver<Result<Bytes, String>>,
    cancel: Arc<AtomicBool>,
}

impl Body for StreamBody {
    type Data = Bytes;
    type Error = String;

    fn poll_frame(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Result<Frame<Bytes>, String>>> {
        match Pin::new(&mut self.rx).poll_recv(cx) {
            Poll::Ready(Some(Ok(b))) => Poll::Ready(Some(Ok(Frame::data(b)))),
            Poll::Ready(Some(Err(e))) => Poll::Ready(Some(Err(e))),
            Poll::Ready(None) => Poll::Ready(None),
            Poll::Pending => Poll::Pending,
        }
    }
}

impl Drop for StreamBody {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

struct SpeechState {
    engine: Mutex<TtsEngine>,
    ready: AtomicBool,
    busy: AtomicBool,
    tokenizer: Tokenizer,
    voices: Mutex<VoiceLibrary>,
    gains: Mutex<GainTable>,
    machine: String,
    first_chunk: usize,
    stream_chunk: usize,
}

fn hostname_short() -> String {
    let mut buf = [0u8; 128];
    let ok = unsafe { libc::gethostname(buf.as_mut_ptr() as *mut libc::c_char, buf.len()) } == 0;
    if !ok {
        return "mac".into();
    }
    let s = std::ffi::CStr::from_bytes_until_nul(&buf).ok().and_then(|c| c.to_str().ok()).unwrap_or("mac");
    s.split('.').next().unwrap_or("mac").to_string()
}

fn json_resp(code: StatusCode, body: Value) -> Response<BoxBody<Bytes, String>> {
    Response::builder()
        .status(code)
        .header("Content-Type", "application/json")
        .body(Full::new(Bytes::from(body.to_string())).map_err(|e: Infallible| match e {}).boxed())
        .unwrap()
}

fn encode_ids(tok: &Tokenizer, text: &str) -> Result<Vec<i64>, String> {
    let enc = tok.encode(text, true).map_err(|e| format!("tokenize: {e}"))?;
    Ok(enc.get_ids().iter().map(|&id| id as i64).collect())
}

fn speaker_tag(voice: Option<&str>) -> String {
    let v = match voice {
        None | Some("") | Some("af_heart") => "S0",
        Some(s) => s,
    };
    if v.starts_with('[') && v.ends_with(']') { v.to_string() } else { format!("[{v}]") }
}

fn try_lock_engine<'a>(state: &'a SpeechState) -> Result<std::sync::MutexGuard<'a, TtsEngine>, StatusCode> {
    let deadline = Instant::now() + Duration::from_secs(BREEZE_WAIT_S);
    loop {
        if let Ok(g) = state.engine.try_lock() {
            state.busy.store(true, Ordering::Relaxed);
            return Ok(g);
        }
        if Instant::now() >= deadline {
            return Err(StatusCode::SERVICE_UNAVAILABLE);
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}

struct BusyGuard<'a>(&'a SpeechState);
impl Drop for BusyGuard<'_> {
    fn drop(&mut self) {
        self.0.busy.store(false, Ordering::Relaxed);
    }
}

async fn handle_request(
    state: Arc<SpeechState>,
    req: Request<Incoming>,
) -> Response<BoxBody<Bytes, String>> {
    let method = req.method().clone();
    let path = req.uri().path().to_string();
    let query = req.uri().query().unwrap_or("").to_string();

    match (method, path.as_str()) {
        (Method::GET, "/health") => {
            let ready = state.ready.load(Ordering::Relaxed);
            let code = if ready { StatusCode::OK } else { StatusCode::SERVICE_UNAVAILABLE };
            let loaded: Vec<&str> = if ready { vec!["breeze"] } else { vec![] };
            json_resp(
                code,
                json!({
                    "ok": ready,
                    "machine": state.machine,
                    "busy": state.busy.load(Ordering::Relaxed),
                    "loaded": loaded,
                }),
            )
        }
        (Method::GET, "/v1/models") => {
            let ready = state.ready.load(Ordering::Relaxed);
            json_resp(
                StatusCode::OK,
                json!({
                    "object": "list",
                    "data": [{
                        "id": "breeze",
                        "object": "model",
                        "kind": "tts",
                        "loaded": ready,
                        "loadable": true,
                    }],
                    "backend": "eryth",
                }),
            )
        }
        (Method::GET, "/v1/voices") => {
            let is_kokoro = query
                .split('&')
                .find_map(|kv| kv.strip_prefix("model="))
                .is_some_and(|m| m.to_lowercase().starts_with("kokoro"));
            if is_kokoro {
                json_resp(StatusCode::OK, json!({"voices": [], "details": []}))
            } else {
                let v = state.voices.lock().unwrap().list_json();
                json_resp(StatusCode::OK, v)
            }
        }
        (Method::GET, "/v1/voices/loudness") => {
            let t = state.gains.lock().unwrap().table_json();
            json_resp(StatusCode::OK, t)
        }
        (Method::POST, "/v1/audio/speech") => {
            if !state.ready.load(Ordering::Relaxed) {
                return json_resp(StatusCode::SERVICE_UNAVAILABLE, json!({"detail": "engine loading"}));
            }
            let Ok(collected) = req.into_body().collect().await else {
                return json_resp(StatusCode::BAD_REQUEST, json!({"detail": "failed to read body"}));
            };
            let raw = collected.to_bytes();
            if raw.len() > MAX_BODY {
                return json_resp(StatusCode::PAYLOAD_TOO_LARGE, json!({"detail": "body too large"}));
            }
            let Ok(body) = serde_json::from_slice::<Value>(&raw) else {
                return json_resp(StatusCode::BAD_REQUEST, json!({"detail": "invalid JSON"}));
            };
            handle_speech(state, body).await
        }
        _ => json_resp(StatusCode::NOT_FOUND, json!({"detail": "not found"})),
    }
}

async fn handle_speech(state: Arc<SpeechState>, body: Value) -> Response<BoxBody<Bytes, String>> {
    let raw_input = body.get("input").and_then(Value::as_str).unwrap_or("").trim();
    let text: String = raw_input.chars().take(4000).collect();
    if text.is_empty() {
        return json_resp(StatusCode::BAD_REQUEST, json!({"detail": "empty input"}));
    }
    let model = body.get("model").and_then(Value::as_str).unwrap_or("").to_lowercase();
    if !model.is_empty() && !model.contains("breeze") {
        return json_resp(StatusCode::NOT_FOUND, json!({"detail": format!("no model {model:?} here (breeze only)")}));
    }

    let voice = body.get("voice").and_then(Value::as_str).filter(|s| !s.is_empty()).map(String::from);
    let raw_instruct = body.get("instruct").and_then(Value::as_str);
    let stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let normalize = body.get("normalize").and_then(Value::as_bool).unwrap_or(true);
    let seed = body.get("seed").and_then(Value::as_u64).unwrap_or(42);
    let temperature = body.get("temperature").and_then(Value::as_f64).unwrap_or(0.9);
    let top_p = body.get("top_p").and_then(Value::as_f64).unwrap_or(1.0);
    let top_k = body.get("top_k").and_then(Value::as_u64).unwrap_or(50);
    let rep_penalty = body.get("repetition_penalty").and_then(Value::as_f64).unwrap_or(1.0);

    // Resolve voice library & accent hint
    let (instruct, ref_path, ref_text, gain_key) = {
        let mut vlib = state.voices.lock().unwrap();
        let hinted = vlib.with_accent(voice.as_deref(), raw_instruct);
        let named = voice.as_deref().and_then(|v| vlib.get(v));
        if let Some(e) = named {
            let key = voice.clone().unwrap_or_else(|| "breeze-default".into());
            (hinted, Some(e.clip_path), Some(e.transcript), key)
        } else {
            let ra = body.get("ref_audio").and_then(Value::as_str).filter(|s| !s.is_empty());
            let rt = body.get("ref_text").and_then(Value::as_str).filter(|s| !s.is_empty());
            if ra.is_some() != rt.is_some() {
                return json_resp(StatusCode::BAD_REQUEST, json!({"detail": "ref_audio and ref_text go together"}));
            }
            if let (Some(a), Some(t)) = (ra, rt) {
                let Some(p) = vlib.resolve_ref_audio(a) else {
                    return json_resp(
                        StatusCode::BAD_REQUEST,
                        json!({"detail": "ref_audio must be a file in the server's voices folder"}),
                    );
                };
                (hinted, Some(p), Some(t.to_string()), format!("ref:{a}"))
            } else {
                (hinted, None, None, "breeze-default".into())
            }
        }
    };

    let req_cfg = body.get("cfg_scale").and_then(Value::as_f64).filter(|&v| v > 0.0);
    let cfg_scale = req_cfg.unwrap_or(if instruct.is_some() { 4.0 } else { 1.0 }).min(10.0);
    let use_cfg = instruct.is_some() && (cfg_scale - 1.0).abs() > 1e-6;

    let (gain_db, target_lufs) = if normalize {
        let mut gt = state.gains.lock().unwrap();
        let g = gt.voice_gain_db(&gain_key, ref_path.as_deref());
        let t = gt.target_lufs();
        (Some(g), t)
    } else {
        (None, crate::loudness::TARGET_LUFS)
    };

    // Speaker tag: when cloning a library voice, Breeze uses [S0] (as mlx-audio does when voice is None/library)
    let spk = if ref_path.is_some() { "[S0]".to_string() } else { speaker_tag(voice.as_deref()) };
    let ref_text_ids = match &ref_text {
        Some(rt) => match encode_ids(&state.tokenizer, &format!("{spk}{rt}")) {
            Ok(ids) => ids,
            Err(e) => return json_resp(StatusCode::INTERNAL_SERVER_ERROR, json!({"detail": e})),
        },
        None => Vec::new(),
    };

    let segments = split_segments(&text, 600);
    let mut seg_reqs = Vec::with_capacity(segments.len());
    for seg in &segments {
        let cond_str = match &instruct {
            Some(ins) => format!("{spk}<ins_bos>{ins}<ins_eos>{seg}"),
            None => format!("{spk}{seg}"),
        };
        let Ok(cond_ids) = encode_ids(&state.tokenizer, &cond_str) else {
            return json_resp(StatusCode::INTERNAL_SERVER_ERROR, json!({"detail": "tokenize failed"}));
        };
        let uncond_ids = if use_cfg {
            match encode_ids(&state.tokenizer, &format!("{spk}{seg}")) {
                Ok(ids) => ids,
                Err(e) => return json_resp(StatusCode::INTERNAL_SERVER_ERROR, json!({"detail": e})),
            }
        } else {
            Vec::new()
        };
        seg_reqs.push(json!({
            "cmd": "synthesize",
            "cond_ids": cond_ids,
            "uncond_ids": uncond_ids,
            "ref_text_ids": ref_text_ids,
            "ref_audio_path": ref_path.as_ref().map(|p| p.to_string_lossy().into_owned()),
            "voice_key": gain_key,
            "cfg_scale": cfg_scale,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "repetition_penalty": rep_penalty,
            "seed": seed,
            "stream": stream,
            "first_chunk_frames": state.first_chunk,
            "chunk_frames": state.stream_chunk,
            "max_audio_s": crate::voices::max_audio_s(seg),
        }));
    }

    if !stream {
        let state_bg = state.clone();
        let res = tokio::task::spawn_blocking(move || -> Result<(Vec<u8>, u32), (StatusCode, String)> {
            let mut eng = try_lock_engine(&state_bg).map_err(|c| (c, format!("busy for {BREEZE_WAIT_S} s")))?;
            let _busy = BusyGuard(&state_bg);
            let rate = eng.sample_rate;
            let cancel = AtomicBool::new(false);
            let mut all_pcm: Vec<f32> = Vec::new();
            for sr in &seg_reqs {
                eng.synthesize_segment(sr, false, &cancel, |chunk| {
                    all_pcm.extend_from_slice(chunk);
                    Ok(())
                })
                .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e))?;
            }
            let leveled = match gain_db {
                Some(g) => whole_line(&all_pcm, rate, g, target_lufs),
                None => all_pcm,
            };
            let mut wav = bounded_wav_header(rate, leveled.len());
            wav.extend_from_slice(&pcm16_bytes(&leveled));
            Ok((wav, rate))
        })
        .await;
        return match res {
            Ok(Ok((wav, rate))) => Response::builder()
                .status(StatusCode::OK)
                .header("Content-Type", "audio/wav")
                .header("X-Sample-Rate", rate.to_string())
                .body(Full::new(Bytes::from(wav)).map_err(|e: Infallible| match e {}).boxed())
                .unwrap(),
            Ok(Err((code, msg))) => json_resp(code, json!({"detail": msg})),
            Err(e) => json_resp(StatusCode::INTERNAL_SERVER_ERROR, json!({"detail": e.to_string()})),
        };
    }

    // Streaming: spawn worker that acquires the engine lock FIRST, then signals rate (or 503 busy)
    // before HTTP response headers are sent, so there is no gap between lock check and synthesis.
    let (tx, rx) = mpsc::unbounded_channel::<Result<Bytes, String>>();
    let cancel = Arc::new(AtomicBool::new(false));
    let cancel_bg = cancel.clone();
    let state_bg = state.clone();
    let (ready_tx, ready_rx) = tokio::sync::oneshot::channel::<Result<u32, StatusCode>>();

    std::thread::Builder::new()
        .name("breeze-stream".into())
        .spawn(move || {
            let mut eng = match try_lock_engine(&state_bg) {
                Ok(g) => g,
                Err(code) => {
                    let _ = ready_tx.send(Err(code));
                    return;
                }
            };
            let _busy = BusyGuard(&state_bg);
            let rate = eng.sample_rate;
            if ready_tx.send(Ok(rate)).is_err() {
                return;
            }
            // Send the 44-byte open-length WAV header immediately.
            if tx.send(Ok(Bytes::from(stream_wav_header(rate)))).is_err() {
                return;
            }
            let mut level = gain_db.map(|g| StreamLevel::new(g, rate, target_lufs));
            for sr in &seg_reqs {
                if cancel_bg.load(Ordering::Relaxed) {
                    break;
                }
                let r = eng.synthesize_segment(sr, true, &cancel_bg, |chunk| {
                    let bytes = match &mut level {
                        Some(lv) => pcm16_bytes(&lv.process(chunk)),
                        None => pcm16_bytes(chunk),
                    };
                    tx.send(Ok(Bytes::from(bytes))).map_err(|_| "client disconnected".to_string())
                });
                if let Err(e) = r {
                    if !cancel_bg.load(Ordering::Relaxed) {
                        eprintln!("[breeze-server] stream error: {e}");
                        let _ = tx.send(Err(e));
                    }
                    break;
                }
            }
        })
        .expect("spawn breeze-stream thread");

    let rate = match ready_rx.await {
        Ok(Ok(r)) => r,
        Ok(Err(c)) => return json_resp(c, json!({"detail": format!("busy for {BREEZE_WAIT_S} s")})),
        Err(_) => return json_resp(StatusCode::INTERNAL_SERVER_ERROR, json!({"detail": "worker exited"})),
    };

    let body = StreamBody { rx, cancel }.boxed();
    Response::builder()
        .status(StatusCode::OK)
        .header("Content-Type", "audio/wav")
        .header("X-Sample-Rate", rate.to_string())
        .header("X-Stream", "1")
        .header("Cache-Control", "no-store")
        .body(body)
        .unwrap()
}

pub fn run_server(a: &Args, self_is_engine: bool) -> i32 {
    let tok_path = Path::new(&a.model).join("tokenizer.json");
    let tokenizer = match Tokenizer::from_file(&tok_path) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("eryth server (breeze): cannot load {}: {e}", tok_path.display());
            return 1;
        }
    };
    let mut vdirs: Vec<PathBuf> = a.voices_dirs.iter().map(PathBuf::from).collect();
    if vdirs.is_empty() {
        let local = PathBuf::from("voices");
        if local.is_dir() {
            vdirs.push(local);
        }
    }
    let gains_path = a
        .gains
        .as_ref()
        .map(PathBuf::from)
        .or_else(|| vdirs.first().map(|d| d.join("gains.json")));

    let cmd = match &a.engine {
        Some(s) => match shlex::split(s) {
            Some(w) if !w.is_empty() => w,
            _ => {
                eprintln!("eryth server (breeze): invalid --engine {s:?}");
                return 2;
            }
        },
        None => {
            if self_is_engine {
                vec![std::env::current_exe().unwrap_or_else(|_| PathBuf::from("eryth")).to_string_lossy().into_owned()]
            } else {
                vec!["eryth".into()]
            }
        }
    };
    let extra = shlex::split(&a.engine_args).unwrap_or_default();
    let engine = TtsEngine::new(cmd, a.model.clone(), a.ctx.clone(), extra);

    if a.secure() {
        eprintln!("eryth server (breeze): speech models have no secure mode: --unix and --tls are for chat models");
        return 2;
    }
    let listener = match std::net::TcpListener::bind((a.host.as_str(), a.port)) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("eryth server (breeze): cannot listen on {}:{}: {e}", a.host, a.port);
            return 1;
        }
    };
    let state = Arc::new(SpeechState {
        engine: Mutex::new(engine),
        ready: AtomicBool::new(false),
        busy: AtomicBool::new(false),
        tokenizer,
        voices: Mutex::new(VoiceLibrary::new(vdirs)),
        gains: Mutex::new(GainTable::new(gains_path)),
        machine: hostname_short(),
        first_chunk: a.first_chunk.clamp(1, 8),
        stream_chunk: a.stream_chunk.clamp(1, 8),
    });

    crate::server::listen::warn_if_open(&listener);
    eprintln!("[breeze-server] listening on http://{}:{} (loading Breeze TTS 2...)", a.host, a.port);
    let state_init = state.clone();
    std::thread::Builder::new()
        .name("breeze-init".into())
        .spawn(move || {
            let r = state_init.engine.lock().unwrap().start();
            match r {
                Ok(()) => {
                    state_init.ready.store(true, Ordering::Relaxed);
                    eprintln!("[breeze-server] ready (sample_rate={})", state_init.engine.lock().unwrap().sample_rate);
                }
                Err(e) => {
                    eprintln!("[breeze-server] engine failed to start: {e}");
                    std::process::exit(1);
                }
            }
        })
        .expect("spawn breeze-init");

    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().expect("tokio runtime");
    rt.block_on(async move {
        listener.set_nonblocking(true).expect("nonblocking");
        let listener = tokio::net::TcpListener::from_std(listener).expect("tokio listener");
        let mut sigint = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::interrupt()).unwrap();
        let mut sigterm = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).unwrap();
        loop {
            tokio::select! {
                r = listener.accept() => {
                    let Ok((stream, _)) = r else { continue };
                    let st = state.clone();
                    tokio::spawn(async move {
                        let svc = hyper::service::service_fn(move |req| {
                            let st = st.clone();
                            async move { Ok::<_, Infallible>(handle_request(st, req).await) }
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
    0
}
