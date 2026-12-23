//! OpenAI-compatible streaming speech server for Breeze TTS 2 (`eryth server --model <breeze_dir>`).
//!
//! Endpoints (matching the fleet speech servers):
//!   GET  /health               503 until loaded, else {"ok", "machine", "busy", "loaded"}
//!   GET  /v1/models            {"object":"list", "data":[{"id":"breeze","kind":"tts",...}], "backend":"eryth"}
//!   GET  /v1/voices?model=     {"voices":[...], "details":[{"name","gender","language","description"}]}
//!   GET  /v1/voices/loudness   {"target_lufs", "max_gain_db", "voices":[...]}
//!   POST /v1/audio/speech      JSON -> bounded WAV or streaming open-length WAV (X-Stream: 1, X-Sample-Rate: 24000)

use crate::args::Args;
use crate::body::BodyReader;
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
/// bytes of all request bodies being read or worked on together: beyond this, HTTP 503
const BODY_BUDGET: usize = 64 << 20;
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
    /// replies the engine has yet to send for the commands it got (audio events are not replies). Not 0 when a
    /// request starts: an earlier one ended early and its output is still in the pipe.
    owed: usize,
}

impl TtsEngine {
    fn new(cmd: Vec<String>, model: String, ctx: String, extra_args: Vec<String>) -> Self {
        Self { cmd, model, ctx, extra_args, child: None, stdin: None, stdout: None, sample_rate: 24000, owed: 0 }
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
        crate::engine::no_sigpipe(&stdin);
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
        self.owed = 0;
        if let Some(mut c) = self.child.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }

    /// An engine that runs and owes nothing: started again when it exited, or when reading its replies failed midway
    /// (what is left in the pipe is another request's audio).
    fn ensure_ready(&mut self) -> Result<(), String> {
        if let Some(c) = &mut self.child {
            if self.owed == 0 && c.try_wait().ok().flatten().is_none() {
                return Ok(());
            }
        }
        self.start()
    }

    fn send_line(&mut self, v: &Value) -> Result<(), String> {
        let sin = self.stdin.as_mut().ok_or("engine stdin closed")?;
        let s = serde_json::to_string(v).map_err(|e| e.to_string())?;
        self.owed += 1;  // also when the write fails: part of the line may have gone out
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
        let msg: Value = serde_json::from_str(&line).map_err(|e| format!("bad engine JSON: {e}"))?;
        if msg.get("event").is_none() {
            self.owed = self.owed.saturating_sub(1);
        }
        Ok(msg)
    }

    fn send_sync(&mut self, v: &Value) -> Result<Value, String> {
        self.send_line(v)?;
        let r = self.read_json()?;
        if r.get("ok").and_then(Value::as_bool) != Some(true) {
            return Err(r.get("error").and_then(Value::as_str).unwrap_or("engine error").into());
        }
        Ok(r)
    }

    /// The requests for `segments`, each built and then checked by the engine before the next one is built, and all of
    /// them before any audio goes out. Err: 400 and the reason of the first one that the engine refuses, or 500 when
    /// it failed. Stops when the client is `gone`.
    fn plan(
        &mut self,
        segments: &[String],
        build: impl Fn(&str) -> Result<Value, String>,
        gone: impl Fn() -> bool,
    ) -> Result<Vec<Value>, (StatusCode, String)> {
        let failed = |e| (StatusCode::INTERNAL_SERVER_ERROR, e);
        self.ensure_ready().map_err(failed)?;
        let mut reqs = Vec::new();
        for seg in segments {
            if gone() {
                return Err(failed("client disconnected".into()));
            }
            let mut req = build(seg).map_err(failed)?;
            req["cmd"] = json!("check");
            self.send_line(&req).map_err(failed)?;
            let r = self.read_json().map_err(failed)?;
            if r.get("ok").and_then(Value::as_bool) != Some(true) {
                return Err((StatusCode::BAD_REQUEST, refusal(&req, &r)));
            }
            req["cmd"] = json!("synthesize");
            reqs.push(req);
        }
        Ok(reqs)
    }

    /// Speak one segment. When the listener goes away (`cancel`, or on_pcm fails) the engine is told to stop, and the
    /// rest of its output is read and dropped, so that the next request finds the pipe empty.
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
        self.ensure_ready()?;
        self.send_line(req)?;
        let mut cancel_sent = false;
        let mut left: Option<String> = None; // why on_pcm takes no more audio
        loop {
            if stream && !cancel_sent && (left.is_some() || cancel.load(Ordering::Relaxed)) {
                self.send_line(&json!({"cmd": "cancel"}))?;
                cancel_sent = true;
            }
            let msg = self.read_json()?;
            if msg.get("event").and_then(Value::as_str) == Some("audio") {
                if let Some(b64) = msg.get("f32_b64").and_then(Value::as_str) {
                    let pcm = decode_f32_b64(b64)?;
                    if !pcm.is_empty() && left.is_none() && !cancel.load(Ordering::Relaxed) {
                        left = on_pcm(&pcm).err();
                    }
                }
                continue;
            }
            // Final reply line
            if cancel_sent {
                self.read_json()?; // the reply to the cancel command
            }
            if let Some(e) = left {
                return Err(e);
            }
            if msg.get("ok").and_then(Value::as_bool) != Some(true) {
                return Err(refusal(req, &msg));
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

/// Why the engine refused `req`, without the folder of the reference clip: clients see this.
fn refusal(req: &Value, reply: &Value) -> String {
    let why = reply.get("error").and_then(Value::as_str).unwrap_or("the engine refused the request");
    match req.get("ref_audio_path").and_then(Value::as_str) {
        Some(p) => why.replace(p, &Path::new(p).file_name().unwrap_or_default().to_string_lossy()),
        None => why.to_string(),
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
    /// at most MAX_BODY bytes each and BODY_BUDGET together
    bodies: BodyReader,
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

fn try_lock_engine(state: &SpeechState) -> Result<std::sync::MutexGuard<'_, TtsEngine>, (StatusCode, String)> {
    let deadline = Instant::now() + Duration::from_secs(BREEZE_WAIT_S);
    loop {
        if let Ok(g) = state.engine.try_lock() {
            state.busy.store(true, Ordering::Relaxed);
            return Ok(g);
        }
        if Instant::now() >= deadline {
            return Err((StatusCode::SERVICE_UNAVAILABLE, format!("busy for {BREEZE_WAIT_S} s")));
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
            let held = match state.bodies.read(req.into_body(), None).await {
                Ok(h) => h,
                Err(e) => {
                    let code = StatusCode::from_u16(e.code).unwrap_or(StatusCode::BAD_REQUEST);
                    return json_resp(code, json!({"detail": e.message}));
                }
            };
            let Ok(body) = serde_json::from_slice::<Value>(&held.data) else {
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
    // Tokenizing runs in the worker, not here: this thread serves every connection
    let segments = split_segments(&text, 600);
    let state_ids = state.clone();
    let ref_text_ids = std::sync::OnceLock::new();
    let build = move |seg: &str| -> Result<Value, String> {
        let ids = |s: String| encode_ids(&state_ids.tokenizer, &s);
        if ref_text_ids.get().is_none() {
            let _ = ref_text_ids.set(ref_text.as_ref().map_or(Ok(vec![]), |rt| ids(format!("{spk}{rt}")))?);
        }
        Ok(json!({
            "cond_ids": match &instruct {
                Some(ins) => ids(format!("{spk}<ins_bos>{ins}<ins_eos>{seg}"))?,
                None => ids(format!("{spk}{seg}"))?,
            },
            "uncond_ids": if use_cfg { ids(format!("{spk}{seg}"))? } else { vec![] },
            "ref_text_ids": ref_text_ids.get(),
            "ref_audio_path": ref_path.as_ref().map(|p| p.to_string_lossy().into_owned()),
            "voice_key": gain_key,
            "cfg_scale": cfg_scale,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "repetition_penalty": rep_penalty,
            "seed": seed,
            "stream": stream,
            "first_chunk_frames": state_ids.first_chunk,
            "chunk_frames": state_ids.stream_chunk,
            "max_audio_s": crate::voices::max_audio_s(seg),
        }))
    };

    if !stream {
        let state_bg = state.clone();
        let res = tokio::task::spawn_blocking(move || -> Result<(Vec<u8>, u32), (StatusCode, String)> {
            let mut eng = try_lock_engine(&state_bg)?;
            let _busy = BusyGuard(&state_bg);
            let seg_reqs = eng.plan(&segments, build, || false)?;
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

    // Streaming: spawn worker that acquires the engine lock FIRST, asks the engine whether it takes the request, then
    // signals rate (or 503 busy, 400 refused) before HTTP response headers are sent, so there is no gap between lock
    // check and synthesis.
    let (tx, rx) = mpsc::unbounded_channel::<Result<Bytes, String>>();
    let cancel = Arc::new(AtomicBool::new(false));
    let cancel_bg = cancel.clone();
    let state_bg = state.clone();
    let (ready_tx, ready_rx) = tokio::sync::oneshot::channel::<Result<u32, (StatusCode, String)>>();

    std::thread::Builder::new()
        .name("breeze-stream".into())
        .spawn(move || {
            let mut eng = match try_lock_engine(&state_bg) {
                Ok(g) => g,
                Err(e) => {
                    let _ = ready_tx.send(Err(e));
                    return;
                }
            };
            let _busy = BusyGuard(&state_bg);
            let seg_reqs = match eng.plan(&segments, build, || ready_tx.is_closed()) {
                Ok(r) => r,
                Err(e) => {
                    let _ = ready_tx.send(Err(e));
                    return;
                }
            };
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
        Ok(Err((code, msg))) => return json_resp(code, json!({"detail": msg})),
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
        bodies: BodyReader::new(MAX_BODY, BODY_BUDGET, Duration::from_secs_f64(a.http_timeout)),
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

#[cfg(test)]
#[path = "speech_tests.rs"]
mod tests;
