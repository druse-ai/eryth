//! The eryth engine process (docs/protocol.md) and the server-side prompt cache. A port of server/engine.py.
//!
//! Engine: `<engine cmd> serve --model <dir> --ctx N` as a child process in its own process group, one JSON line
//! per command on stdin, one JSON line back on stdout; its stderr goes to ours (or a log file).
//!
//! Prompt cache: we keep the token ids of the engine's live state and of every snapshot. For a new prompt we pick
//! the longest of (a) the live state, if it is a prefix of the prompt, or (b) a snapshot whose ids are a prefix of
//! the prompt, and prefill only the rest. The engine keeps the next-token logits in the live state and in
//! snapshots, so a prompt that is fully cached (a retried request) needs no prefill at all. After the prompt is in,
//! we snapshot it (newest K kept). The delta-net state cannot be rewound, so a partial match of the live state is
//! useless; that is what the snapshots are for.

use serde_json::{json, Map, Value};
use std::io::{BufRead, BufReader, Write};
use std::os::unix::process::CommandExt;
use std::path::PathBuf;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::time::{Duration, Instant};

#[derive(Debug, Clone)]
pub enum EngineErr {
    /// the engine answered ok:false, or sent something that is not a reply
    Error(String),
    /// the process is gone or its pipes broke
    Died(String),
}

impl std::fmt::Display for EngineErr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            EngineErr::Error(s) => write!(f, "EngineError: {s}"),
            EngineErr::Died(s) => write!(f, "EngineDied: {s}"),
        }
    }
}

pub struct Engine {
    pub cmd: Vec<String>,
    log: Option<PathBuf>,
    child: Option<Child>,
    stdin: Option<ChildStdin>,
    stdout: Option<BufReader<ChildStdout>>,
}

pub type Reply = Map<String, Value>;

impl Engine {
    pub fn new(cmd: Vec<String>, model_dir: &str, ctx: &str, log: Option<PathBuf>, extra: Vec<String>) -> Engine {
        let mut full = cmd;
        full.extend(["serve", "--model", model_dir, "--ctx", ctx].map(String::from));
        full.extend(extra);
        Engine { cmd: full, log, child: None, stdin: None, stdout: None }
    }

    pub fn start(&mut self) -> Result<(), EngineErr> {
        let mut c = Command::new(&self.cmd[0]);
        c.args(&self.cmd[1..]).stdin(Stdio::piped()).stdout(Stdio::piped()).process_group(0);
        if let Some(p) = &self.log {
            let f = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(p)
                .map_err(|e| EngineErr::Died(format!("engine log {}: {e}", p.display())))?;
            c.stderr(f);
        }
        let mut child = c.spawn().map_err(|e| EngineErr::Died(format!("cannot start {}: {e}", self.cmd[0])))?;
        self.stdin = child.stdin.take();
        self.stdout = child.stdout.take().map(|s| BufReader::with_capacity(1 << 20, s));
        self.child = Some(child);
        Ok(())
    }

    pub fn pid(&self) -> Option<u32> {
        self.child.as_ref().map(|c| c.id())
    }

    fn exit_code(&mut self) -> Option<i32> {
        match self.child.as_mut().map(|c| c.try_wait()) {
            Some(Ok(Some(st))) => Some(st.code().unwrap_or(-1)),
            _ => None,
        }
    }

    pub fn alive(&mut self) -> bool {
        matches!(self.child.as_mut().map(|c| c.try_wait()), Some(Ok(None)))
    }

    fn wait_exit(&mut self, timeout: Duration) -> Option<i32> {
        let t0 = Instant::now();
        loop {
            if let Some(c) = self.exit_code() {
                return Some(c);
            }
            if t0.elapsed() >= timeout || self.child.is_none() {
                return None;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    /// Send one command, wait for its reply. Err(Error) on ok:false, Err(Died) if the pipe breaks.
    pub fn call(&mut self, cmd: &str, fields: Map<String, Value>) -> Result<Reply, EngineErr> {
        self.call_with(cmd, fields, None)
    }

    /// Like `call`; with `on_line`, every line before the final reply (the one with an "ok" field) goes to it:
    /// the hook for streamed `generate` output.
    pub fn call_with(
        &mut self,
        cmd: &str,
        fields: Map<String, Value>,
        mut on_line: Option<&mut dyn FnMut(&Reply)>,
    ) -> Result<Reply, EngineErr> {
        let mut m = Map::new();
        m.insert("cmd".into(), Value::String(cmd.into()));
        m.extend(fields);
        let mut line = serde_json::to_vec(&Value::Object(m)).unwrap();
        line.push(b'\n');
        if !self.alive() {
            return Err(EngineErr::Died(format!("engine is not running (exit {:?})", self.exit_code())));
        }
        let (Some(stdin), Some(_)) = (self.stdin.as_mut(), self.stdout.as_ref()) else {
            return Err(EngineErr::Died("engine pipes closed".into()));
        };
        if let Err(e) = stdin.write_all(&line).and_then(|_| stdin.flush()) {
            return Err(EngineErr::Died(format!("engine pipe: {e}")));
        }
        loop {
            let mut reply = String::new();
            let n = self
                .stdout
                .as_mut()
                .unwrap()
                .read_line(&mut reply)
                .map_err(|e| EngineErr::Died(format!("engine pipe: {e}")))?;
            if n == 0 {
                let code = self.wait_exit(Duration::from_secs(5));
                return Err(EngineErr::Died(format!("engine closed stdout (exit {code:?})")));
            }
            let r: Reply = match serde_json::from_str::<Value>(&reply) {
                Ok(Value::Object(r)) => r,
                _ => {
                    let head: String = reply.chars().take(200).collect();
                    return Err(EngineErr::Error(format!("engine sent a non-JSON line: {head:?}")));
                }
            };
            if !r.contains_key("ok") {
                if let Some(f) = on_line.as_mut() {
                    f(&r);
                    continue;
                }
            }
            if !r.get("ok").map(crate::py::truthy).unwrap_or(false) {
                let err = r.get("error").map(crate::py::str_of).unwrap_or_else(|| "ok false".into());
                return Err(EngineErr::Error(format!("{cmd}: {err}")));
            }
            return Ok(r);
        }
    }

    /// A command that streams (`generate` with stream=true): every line without "ok" is an event, passed to
    /// on_event; the line with "ok" is the reply, returned as call() does. on_event returning true sends
    /// {"cmd":"cancel"}: the engine stops at the next token boundary and replies as usual, then answers the cancel
    /// line itself, which is read here too so the pipe stays in step. The reply gets "cancelled". An engine
    /// without streaming just replies once (no events).
    pub fn call_stream(
        &mut self,
        cmd: &str,
        fields: Map<String, Value>,
        on_event: &mut dyn FnMut(&Reply) -> bool,
    ) -> Result<Reply, EngineErr> {
        let mut m = Map::new();
        m.insert("cmd".into(), Value::String(cmd.into()));
        m.extend(fields);
        let mut line = serde_json::to_vec(&Value::Object(m)).unwrap();
        line.push(b'\n');
        if !self.alive() {
            return Err(EngineErr::Died(format!("engine is not running (exit {:?})", self.exit_code())));
        }
        let pipe = |e: std::io::Error| EngineErr::Died(format!("engine pipe: {e}"));
        let (Some(stdin), Some(stdout)) = (self.stdin.as_mut(), self.stdout.as_mut()) else {
            return Err(EngineErr::Died("engine pipes closed".into()));
        };
        stdin.write_all(&line).and_then(|_| stdin.flush()).map_err(pipe)?;
        let mut cancelled = false;
        let mut reply: Option<Reply> = None;
        let mut buf = String::new();
        loop {
            buf.clear();
            if stdout.read_line(&mut buf).map_err(pipe)? == 0 {
                break;
            }
            let r: Reply = match serde_json::from_str::<Value>(&buf) {
                Ok(Value::Object(r)) => r,
                _ => {
                    let head: String = buf.chars().take(200).collect();
                    return Err(EngineErr::Died(format!("engine sent a non-JSON line: {head:?}")));
                    // pipe out of step
                }
            };
            if r.contains_key("ok") {
                reply = Some(r);
                break;
            }
            if cancelled {
                continue;
            }
            if on_event(&r) {
                stdin.write_all(b"{\"cmd\":\"cancel\"}\n").and_then(|_| stdin.flush()).map_err(pipe)?;
                cancelled = true;
            }
        }
        if reply.is_some() && cancelled {
            buf.clear();
            if stdout.read_line(&mut buf).map_err(pipe)? == 0 {
                reply = None;
            }
        }
        let Some(mut r) = reply else {
            let code = self.wait_exit(Duration::from_secs(5));
            return Err(EngineErr::Died(format!("engine closed stdout (exit {code:?})")));
        };
        if !r.get("ok").map(crate::py::truthy).unwrap_or(false) {
            let err = r.get("error").map(crate::py::str_of).unwrap_or_else(|| "ok false".into());
            return Err(EngineErr::Error(format!("{cmd}: {err}")));
        }
        r.insert("cancelled".into(), Value::Bool(cancelled)); // the engine replies as if max_tokens were reached
        Ok(r)
    }

    /// Close stdin and wait; SIGTERM then SIGKILL the process group if it does not exit.
    pub fn stop(&mut self) {
        self.stdin = None; // EOF: the engine exits after the command in flight
        if self.child.is_some() && self.exit_code().is_none() && self.wait_exit(Duration::from_secs(10)).is_none() {
            let pid = self.pid().unwrap() as i32;
            unsafe { libc::killpg(pid, libc::SIGTERM) };
            if self.wait_exit(Duration::from_secs(10)).is_none() {
                unsafe { libc::killpg(pid, libc::SIGKILL) };
            }
        }
        if let Some(mut c) = self.child.take() {
            let _ = c.wait();
        }
        self.stdout = None;
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        if let Some(pid) = self.pid() {
            if self.alive() {
                unsafe { libc::killpg(pid as i32, libc::SIGTERM) };
            }
        }
    }
}

fn lcp(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

pub struct Snap {
    pub ids: Vec<u32>,
    pub bytes: u64,
}

#[derive(Default, Clone, serde::Serialize)]
pub struct Totals {
    pub requests: u64,
    pub prompt_tokens: u64,
    pub cache_n: u64,
    pub prompt_n: u64,
    pub live_hits: u64,
    pub snap_hits: u64,
    pub misses: u64,
}

#[derive(Clone, serde::Serialize)]
pub struct Load {
    pub source: String,
    pub cache_n: usize,
    pub prompt_n: i64,
    pub prompt_ms: f64,
    pub cache_ms: f64,
    pub snapshot: String,
    pub snapshot_bytes: u64,
}

/// Drives the engine for one request's prompt. The server runs one request at a time.
pub struct PromptCache {
    pub keep: usize,
    pub max_bytes: u64,
    /// token ids of the engine's live state
    pub live: Vec<u32>,
    /// oldest first
    pub snaps: Vec<(String, Snap)>,
    seq: u64,
    pub totals: Totals,
}

fn num(r: &Reply, k: &str) -> Option<f64> {
    r.get(k).and_then(|v| v.as_f64())
}

impl PromptCache {
    pub fn new(keep: usize, max_bytes: u64) -> PromptCache {
        PromptCache { keep, max_bytes, live: vec![], snaps: vec![], seq: 0, totals: Totals::default() }
    }

    /// Forget the cache. drop=true also frees the engine's snapshots (after an engine error; a restarted engine
    /// has none).
    pub fn clear(&mut self, engine: Option<&mut Engine>) {
        if let Some(e) = engine {
            for (name, _) in &self.snaps {
                let _ = e.call("drop", obj(json!({"name": name})));
            }
        }
        self.live.clear();
        self.snaps.clear();
    }

    /// -> (source, n): source is "live", a snapshot name, or None (reset); n = cached tokens.
    pub fn plan(&self, prompt: &[u32]) -> (Option<String>, usize) {
        let (mut best, mut n_best) = (None, 0);
        let limit = prompt.len();
        if !self.live.is_empty() && self.live.len() <= limit && lcp(&self.live, prompt) == self.live.len() {
            best = Some("live".to_string());
            n_best = self.live.len();
        }
        for (name, s) in &self.snaps {
            let k = s.ids.len();
            if n_best < k && k <= limit && lcp(&s.ids, prompt) == k {
                best = Some(name.clone());
                n_best = k;
            }
        }
        (best, n_best)
    }

    fn move_to_end(&mut self, name: &str) {
        if let Some(i) = self.snaps.iter().position(|(n, _)| n == name) {
            let s = self.snaps.remove(i);
            self.snaps.push(s);
        }
    }

    /// Get `prompt` into the engine's live state. Returns stats for timings.
    pub fn load(&mut self, e: &mut Engine, prompt: &[u32]) -> Result<Load, EngineErr> {
        let (source, n) = self.plan(prompt);
        let t0 = Instant::now();
        match source.as_deref() {
            None => {
                e.call("reset", Map::new())?;
                self.live.clear();
            }
            Some("live") => {}
            Some(name) => {
                let r = e.call("restore", obj(json!({"name": name})))?;
                self.move_to_end(name);
                self.live = self.snaps.last().unwrap().1.ids.clone();
                if let Some(nt) = r.get("n_tokens").and_then(|v| v.as_u64()) {
                    if nt as usize != self.live.len() {
                        return Err(EngineErr::Error(format!(
                            "restore {name}: engine has {nt} tokens, expected {}",
                            self.live.len()
                        )));
                    }
                }
            }
        }
        let cache_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let r = if n < prompt.len() {
            e.call("prefill", obj(json!({"ids": &prompt[n..]})))?
        } else {
            // fully cached: the state already has the next-token logits
            obj(json!({"n_tokens": n, "prompt_n": 0, "prompt_ms": 0.0}))
        };
        self.live = prompt.to_vec();
        if let Some(nt) = r.get("n_tokens").and_then(|v| v.as_u64()) {
            if nt as usize != prompt.len() {
                return Err(EngineErr::Error(format!("prefill: engine has {nt} tokens, expected {}", prompt.len())));
            }
        }
        let (snapshot, snapshot_bytes) = self.snapshot(e, prompt)?;
        let prompt_n = r.get("prompt_n").and_then(|v| v.as_i64()).unwrap_or((prompt.len() - n) as i64);
        let t = &mut self.totals;
        t.requests += 1;
        t.prompt_tokens += prompt.len() as u64;
        t.cache_n += n as u64;
        t.prompt_n += prompt_n.max(0) as u64;
        match source.as_deref() {
            Some("live") => t.live_hits += 1,
            None => t.misses += 1,
            Some(_) => t.snap_hits += 1,
        }
        Ok(Load {
            source: source.unwrap_or_else(|| "none".into()),
            cache_n: n,
            prompt_n,
            prompt_ms: num(&r, "prompt_ms").unwrap_or(0.0),
            cache_ms,
            snapshot,
            snapshot_bytes,
        })
    }

    fn snapshot(&mut self, e: &mut Engine, prompt: &[u32]) -> Result<(String, u64), EngineErr> {
        if let Some((name, s)) = self.snaps.iter().find(|(_, s)| s.ids == prompt) {
            // e.g. a retried request: one snapshot is enough
            let out = (name.clone(), s.bytes);
            self.move_to_end(&out.0);
            return Ok(out);
        }
        self.seq += 1;
        let name = format!("p{}", self.seq);
        let r = e.call("snapshot", obj(json!({"name": name})))?;
        let bytes = r.get("bytes").and_then(|v| v.as_u64()).unwrap_or(0);
        self.snaps.push((name.clone(), Snap { ids: prompt.to_vec(), bytes }));
        while self.snaps.len() > self.keep
            || (self.max_bytes > 0 && self.snaps.len() > 1 && self.snapshot_bytes() > self.max_bytes)
        {
            let (old, _) = self.snaps.remove(0);
            e.call("drop", obj(json!({"name": old})))?;
        }
        Ok((name, bytes))
    }

    /// After generate: the live state is the prompt plus (some of) the generated ids.
    pub fn generated(&mut self, gen_ids: &[u32], n_tokens: Option<usize>) {
        self.live.extend_from_slice(gen_ids);
        if let Some(n) = n_tokens {
            self.live.truncate(n);
        }
    }

    pub fn snapshot_bytes(&self) -> u64 {
        self.snaps.iter().map(|(_, s)| s.bytes).sum()
    }
}

pub fn obj(v: Value) -> Map<String, Value> {
    match v {
        Value::Object(m) => m,
        _ => Map::new(),
    }
}
