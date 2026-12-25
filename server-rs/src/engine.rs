//! The eryth engine process (docs/protocol.md) and the server-side prompt cache.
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
//!
//! Exact caching (the default): a cached state gives the same logits as a fresh engine prefilling the same prompt.
//! Every prefill is sent with "path": "batched" (the engine's batched prefill is split-invariant: A then B == A+B;
//! its short-prompt chunk8 path is not), and a state holding generated tokens (decode arithmetic) is never reused:
//! after `generate` the live state is not a cache candidate, so the next turn restores the snapshot of the previous
//! prompt and prefills the reply with the rest. `cache_generated` (`--cache-generated`) reuses the live state with
//! its generated tokens: faster agent turns, but not exact.
//!
//! Snapshot memory: an engine that manages its snapshot budget replies to prefill, generate, restore, truncate,
//! snapshot, drop, reset and info with "snapshot_bytes" {name: current bytes} for every snapshot it still holds; a
//! name missing from it was evicted. We refresh our byte counts from it and forget what it no longer lists (an
//! engine without the field is taken at its `snapshot` reply's "bytes"). A `snapshot` that fails for memory leaves
//! the prompt uncached; the request goes on.

use crate::secure::wipe::private;
use crate::vision::Prompt;
use serde_json::{json, Map, Value};
use std::io::{BufRead, BufReader, Write};
use std::os::fd::AsRawFd;
use std::os::unix::process::CommandExt;
use std::path::PathBuf;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::time::{Duration, Instant};

#[derive(Debug, Clone)]
pub enum EngineErr {
    /// the engine answered ok:false
    Error(String),
    /// the process is gone, its pipes broke, or it sent something that is not a reply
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
    /// "snapshot_bytes" of the latest reply that had it (ok or not), for PromptCache::sync
    pub sizes: Option<Map<String, Value>>,
}

pub type Reply = Map<String, Value>;

/// The pipe is out of step. A private server does not quote the line: it may be a chat.
fn not_json(line: &str) -> EngineErr {
    let head: String = line.chars().take(200).collect();
    let head = if private() { String::new() } else { format!(": {head:?}") };
    EngineErr::Died(format!("engine sent a non-JSON line{head}"))
}

/// Writing to a child that closed this pipe or exited gives an error; without this, SIGPIPE ends a program that has not
/// turned the signal off (`eryth report`; the binary's main is C++, so Rust has not).
pub fn no_sigpipe(pipe: &ChildStdin) {
    unsafe { libc::fcntl(pipe.as_raw_fd(), libc::F_SETNOSIGPIPE, 1) };
}

impl Engine {
    pub fn new(cmd: Vec<String>, model_dir: &str, ctx: &str, log: Option<PathBuf>, extra: Vec<String>) -> Engine {
        let mut full = cmd;
        full.extend(["serve", "--model", model_dir, "--ctx", ctx].map(String::from));
        full.extend(extra);
        Engine { cmd: full, log, child: None, stdin: None, stdout: None, sizes: None }
    }

    pub fn start(&mut self) -> Result<(), EngineErr> {
        let mut c = Command::new(&self.cmd[0]);
        c.args(&self.cmd[1..]).stdin(Stdio::piped()).stdout(Stdio::piped()).process_group(0);
        // the server writes the status lines (one per request); the engine's own per-generate lines would repeat them
        c.env("ERYTH_LOG", "0");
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
        self.stdin.iter().for_each(no_sigpipe);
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
                _ => return Err(not_json(&reply)),
            };
            if !r.contains_key("ok") {
                if let Some(f) = on_line.as_mut() {
                    f(&r);
                    continue;
                }
            }
            if let Some(Value::Object(sb)) = r.get("snapshot_bytes") {
                self.sizes = Some(sb.clone());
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
                _ => return Err(not_json(&buf)),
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
        if let Some(Value::Object(sb)) = r.get("snapshot_bytes") {
            self.sizes = Some(sb.clone());
        }
        if !r.get("ok").map(crate::py::truthy).unwrap_or(false) {
            let err = r.get("error").map(crate::py::str_of).unwrap_or_else(|| "ok false".into());
            return Err(EngineErr::Error(format!("{cmd}: {err}")));
        }
        r.insert("cancelled".into(), Value::Bool(cancelled)); // the engine replies as if max_tokens were reached
        Ok(r)
    }

    /// Replace the buffer replies are read through: the old one, which holds the ids of earlier replies, is freed (and
    /// overwritten in a private process).
    pub fn fresh_buffer(&mut self) {
        if let Some(r) = self.stdout.take() {
            self.stdout = Some(if r.buffer().is_empty() { BufReader::with_capacity(1 << 20, r.into_inner()) } else { r });
        }
    }

    /// Kill the engine now, without asking it.
    pub fn kill(&mut self) {
        if let Some(mut c) = self.child.take() {
            unsafe { libc::killpg(c.id() as i32, libc::SIGKILL) };
            let _ = c.wait();
        }
        (self.stdin, self.stdout, self.sizes) = (None, None, None);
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

/// Tokens per `prefill` command: between two of them a request whose client went away is dropped. A multiple of the
/// engine's own chunk sizes, so the passes are the ones a single command would make.
const PREFILL_PIECE: usize = 8192;

/// The same in secure mode: one chunk of the engine's (4096 with tensor ops, else 2048), because a purge, a revoke and
/// the end of the server wait for the piece that is running.
fn private_piece(info: &Reply) -> usize {
    if info.get("nax") == Some(&Value::Bool(true)) { 4096 } else { 2048 }
}

/// A reply's "n_tokens", when it has one, must be `want`.
fn check_n(r: &Reply, want: usize, what: &str) -> Result<(), EngineErr> {
    match r.get("n_tokens").map(|v| v.as_u64()) {
        None => Ok(()),
        Some(Some(nt)) if nt as usize == want => Ok(()),
        Some(v) => Err(EngineErr::Error(format!("{what}: engine has {v:?} tokens, expected {want}"))),
    }
}

fn lcp(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

pub struct Snap {
    /// vision::Prompt::keys: token ids, and for image tokens bits of the image's hash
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
    /// snapshots the engine evicted (gone from its "snapshot_bytes")
    pub evicted: u64,
    /// snapshots the engine could not take (out of memory): those prompts stayed uncached
    pub snapshot_failed: u64,
    /// loads that rewound a cached state to the prefix it shares with the prompt
    pub rewinds: u64,
}

#[derive(Clone, serde::Serialize)]
pub struct Load {
    pub source: String,
    pub cache_n: usize,
    pub prompt_n: i64,
    pub prompt_ms: f64,
    /// images run through the vision tower for this request, and the time that took (part of prompt_ms)
    pub image_n: i64,
    pub image_ms: f64,
    pub cache_ms: f64,
    pub snapshot: Option<String>,
    pub snapshot_bytes: u64,
}

/// Drives the engine for one request's prompt. The server runs one request at a time.
pub struct PromptCache {
    pub keep: usize,
    pub max_bytes: u64,
    /// reuse a live state holding generated tokens (not exact, see the module doc)
    pub cache_generated: bool,
    /// token ids of the engine's live state (as Snap::ids)
    pub live: Vec<u32>,
    /// the live state may be reused (false: it holds generated tokens, exact mode)
    pub live_ok: bool,
    /// oldest first
    pub snaps: Vec<(String, Snap)>,
    /// how far back the engine's `truncate` goes from any state (its info "rewind"; 0: only to a snapshot's end), so a
    /// prompt that leaves a cached one a few tokens before its end still reuses the shared part
    pub rewind: usize,
    /// tokens per `prefill` command
    piece: usize,
    seq: u64,
    /// goes before the snapshots' names, so that several caches can share an engine
    tag: String,
    pub totals: Totals,
}

fn num(r: &Reply, k: &str) -> Option<f64> {
    r.get(k).and_then(|v| v.as_f64())
}

impl PromptCache {
    pub fn new(keep: usize, max_bytes: u64, cache_generated: bool) -> PromptCache {
        PromptCache {
            keep,
            max_bytes,
            cache_generated,
            live: vec![],
            live_ok: true,
            snaps: vec![],
            rewind: 0,
            piece: PREFILL_PIECE,
            seq: 0,
            tag: String::new(),
            totals: Totals::default(),
        }
    }

    /// An empty cache for another client of the same engine, with the same limits.
    pub fn sibling(&self, tag: String) -> PromptCache {
        let mut c = PromptCache::new(self.keep, self.max_bytes, self.cache_generated);
        (c.rewind, c.piece, c.tag) = (self.rewind, self.piece, tag);
        c
    }

    /// Apply the engine's latest "snapshot_bytes": refresh sizes, forget snapshots it no longer holds.
    pub fn sync(&mut self, e: &mut Engine) {
        if let Some(sb) = e.sizes.take() {
            self.apply_sizes(&sb);
        }
    }

    pub fn apply_sizes(&mut self, sb: &Map<String, Value>) {
        let before = self.snaps.len();
        self.snaps.retain(|(name, _)| sb.contains_key(name));
        self.totals.evicted += (before - self.snaps.len()) as u64;
        for (name, s) in self.snaps.iter_mut() {
            if let Some(b) = sb.get(name).and_then(|v| v.as_u64()) {
                s.bytes = b;
            }
        }
    }

    pub fn drop_snap(e: &mut Engine, name: &str) -> Result<(), EngineErr> {
        match e.call("drop", obj(json!({"name": name}))) {
            Err(EngineErr::Error(m)) if m.contains("no such snapshot") => Ok(()), // evicted by the engine: fine
            r => r.map(|_| ()),
        }
    }

    /// Keep the newest `keep` snapshots and, with max_bytes, stay under it (by the engine's current sizes).
    fn evict(&mut self, e: &mut Engine) -> Result<(), EngineErr> {
        while self.snaps.len() > self.keep
            || (self.max_bytes > 0 && self.snaps.len() > 1 && self.snapshot_bytes() > self.max_bytes)
        {
            self.drop_oldest(e)?;
        }
        Ok(())
    }

    pub fn drop_oldest(&mut self, e: &mut Engine) -> Result<(), EngineErr> {
        let (old, _) = self.snaps.remove(0);
        let r = Self::drop_snap(e, &old);
        self.sync(e);
        r
    }

    /// Forget the cache. drop=true also frees the engine's snapshots (after an engine error; a restarted engine
    /// has none).
    pub fn clear(&mut self, engine: Option<&mut Engine>) {
        if let Some(e) = engine {
            for (name, _) in &self.snaps {
                let _ = e.call("drop", obj(json!({"name": name})));
            }
            e.sizes = None;
        }
        self.live.clear();
        self.live_ok = true;
        self.snaps.clear();
    }

    /// The engine's live state is empty.
    pub fn forget_live(&mut self) {
        self.live = vec![];
        self.live_ok = true;
    }

    /// -> (source, n): source is "live", a snapshot name, or None (reset); n = cached tokens. n is less than the
    /// source's length when the engine can rewind (`rewind` > 0) and the prompt leaves the source at most that many
    /// tokens before its end; then at least one prompt token is left to prefill, which brings back the next-token
    /// logits a rewind drops.
    pub fn plan(&self, prompt: &[u32]) -> (Option<String>, usize) {
        let (mut best, mut n_best) = (None, 0);
        let limit = prompt.len();
        // whole: the source is a prefix of the prompt; else the prefix it shares, if rewinding to it is allowed
        let usable = |ids: &[u32]| -> usize {
            let k = ids.len();
            let m = lcp(ids, prompt);
            if m == k && k <= limit {
                return k;
            }
            let m = m.min(limit.saturating_sub(1));
            if self.rewind > 0 && m > 0 && k - m <= self.rewind {
                m
            } else {
                0
            }
        };
        if self.live_ok && !self.live.is_empty() {
            let n = usable(&self.live);
            if n > 0 {
                best = Some("live".to_string());
                n_best = n;
            }
        }
        for (name, s) in &self.snaps {
            let n = usable(&s.ids);
            if n > n_best {
                best = Some(name.clone());
                n_best = n;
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

    /// Get `prompt` into the engine's live state. Returns stats for timings, or None when `gone` said so before all of
    /// it was in (the live state is then the part that is, and a request that extends it can go on from there).
    pub fn load(
        &mut self,
        e: &mut Engine,
        input: &Prompt,
        gone: &dyn Fn() -> bool,
    ) -> Result<Option<Load>, EngineErr> {
        let prompt = &input.keys[..];
        let (mut source, mut n) = self.plan(prompt);
        let t0 = Instant::now();
        if let Some(name) = source.as_deref() {
            if name != "live" || n < self.live.len() {
                if let Err(err) = self.to_shared(e, name, n) {
                    match err {
                        // the engine would not rewind this state (e.g. draft rows written past it): start over
                        EngineErr::Error(m) if m.starts_with("truncate:") => {
                            let m = if private() { String::new() } else { format!(": {m}") };
                            note!("[eryth] prompt cache{m}; prefilling the whole prompt");
                            (source, n) = (None, 0);
                        }
                        err => return Err(err),
                    }
                }
            }
        }
        match source.as_deref() {
            None => {
                let r = e.call("reset", Map::new());
                self.sync(e);
                r?;
                self.live.clear();
                self.live_ok = true;
            }
            Some(_) => {} // to_shared put the shared prefix in the live state
        }
        let cache_ms = t0.elapsed().as_secs_f64() * 1000.0;
        // n == prompt.len(): fully cached, the state already has the next-token logits
        let (mut prompt_n, mut prompt_ms) = (0, 0.0);
        let (mut image_n, mut image_ms) = (0, 0.0);
        let mut at = n;
        while at < prompt.len() {
            if gone() {
                return Ok(None);
            }
            let end = input.piece_end(at, self.piece);
            let piece = &prompt[at..end];
            let r = e.call("prefill", input.prefill_fields(at, end));
            self.sync(e);
            let r = r?;
            self.live.extend_from_slice(piece);
            if let Some(nt) = r.get("n_tokens").and_then(|v| v.as_u64()) {
                if nt as usize != self.live.len() {
                    return Err(EngineErr::Error(format!("prefill: engine has {nt} tokens, expected {}", self.live.len())));
                }
            }
            prompt_n += r.get("prompt_n").and_then(|v| v.as_i64()).unwrap_or(piece.len() as i64);
            prompt_ms += num(&r, "prompt_ms").unwrap_or(0.0);
            image_n += r.get("image_n").and_then(|v| v.as_i64()).unwrap_or(0);
            image_ms += num(&r, "image_ms").unwrap_or(0.0);
            at = end;
        }
        let (snapshot, snapshot_bytes) = self.snapshot(e, prompt)?;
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
        Ok(Some(Load {
            source: source.unwrap_or_else(|| "none".into()),
            cache_n: n,
            prompt_n,
            prompt_ms,
            image_n,
            image_ms,
            cache_ms,
            snapshot,
            snapshot_bytes,
        }))
    }

    /// A fresh engine answered `info`: forget every cached state and read its "rewind" (absent: an engine that
    /// truncates only to a snapshot's end).
    pub fn restarted(&mut self, info: &Reply) -> Result<(), EngineErr> {
        self.clear(None);
        self.piece = if crate::secure::wipe::private() { private_piece(info) } else { PREFILL_PIECE };
        self.rewind = match info.get("rewind") {
            None => 0,
            Some(v) => {
                v.as_u64().ok_or_else(|| EngineErr::Error(format!("info: rewind must be a non-negative integer, got {v}")))?
                    as usize
            }
        };
        Ok(())
    }

    /// Make the live state the first `n` tokens of `source` ("live" or a snapshot): restore the snapshot, then
    /// truncate when n is short of its end.
    fn to_shared(&mut self, e: &mut Engine, source: &str, n: usize) -> Result<(), EngineErr> {
        if source != "live" {
            let r = e.call("restore", obj(json!({"name": source})));
            let ids = self.snaps.iter().find(|(s, _)| s == source).map(|(_, s)| s.ids.clone()).unwrap_or_default();
            self.sync(e);
            let r = r?;
            self.move_to_end(source);
            self.live = ids;
            self.live_ok = true;
            check_n(&r, self.live.len(), &format!("restore {source}"))?;
        }
        if n < self.live.len() {
            let r = e.call("truncate", obj(json!({"n": n})));
            self.sync(e);
            let r = r?;
            self.live.truncate(n);
            self.totals.rewinds += 1;
            check_n(&r, n, "truncate")?;
        }
        Ok(())
    }

    fn snapshot(&mut self, e: &mut Engine, prompt: &[u32]) -> Result<(Option<String>, u64), EngineErr> {
        if let Some((name, s)) = self.snaps.iter().find(|(_, s)| s.ids == prompt) {
            // e.g. a retried request: one snapshot is enough
            let out = (name.clone(), s.bytes);
            self.move_to_end(&out.0);
            return Ok((Some(out.0), out.1));
        }
        self.seq += 1;
        let name = format!("{}p{}", self.tag, self.seq);
        let r = e.call("snapshot", obj(json!({"name": name})));
        let sizes = e.sizes.clone();
        self.sync(e);
        let r = match r {
            Err(EngineErr::Error(m)) if m.contains("memory") => {
                // the engine cannot fit it even after evicting: this prompt stays uncached, the request goes on
                self.totals.snapshot_failed += 1;
                return Ok((None, 0));
            }
            r => r?,
        };
        let mut bytes = r.get("bytes").and_then(|v| v.as_u64()).unwrap_or(0);
        if let Some(sb) = sizes {
            match sb.get(&name).and_then(|v| v.as_u64()) {
                Some(b) => bytes = b,
                None => return Ok((None, 0)), // evicted at once
            }
        }
        self.snaps.push((name.clone(), Snap { ids: prompt.to_vec(), bytes }));
        self.evict(e)?;
        let kept = self.snaps.iter().any(|(n, _)| *n == name);
        Ok((kept.then_some(name), bytes))
    }

    /// After generate: the live state is the prompt plus (some of) the generated ids. Unless cache_generated, a
    /// live state holding generated tokens is not reused (decode arithmetic differs from prefill). Applies the
    /// engine's snapshot sizes (they may have grown: copy-on-write as the live state diverged) and evicts.
    pub fn generated(&mut self, e: &mut Engine, gen_ids: &[u32], n_tokens: Option<usize>) -> Result<(), EngineErr> {
        let n0 = self.live.len();
        self.live.extend_from_slice(gen_ids);
        if let Some(n) = n_tokens {
            self.live.truncate(n);
        }
        if self.live.len() > n0 && !self.cache_generated {
            self.live_ok = false;
        }
        self.sync(e);
        self.evict(e)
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

/// " · LOSSY (relaxed acceptance M)" for the server's ready line when the engine's `info` settings say greedy output
/// may differ from plain greedy decoding (fast-lossy, or another preset with --fast-accept / QW_FASTACC), else ""
pub fn ready_lossy(info: &Map<String, Value>) -> String {
    let st = info.get("settings");
    match st.and_then(|s| s.get("lossy")).and_then(|v| v.as_bool()) {
        Some(true) => format!(" · LOSSY (relaxed acceptance {})", st.and_then(|s| s.get("fast_accept")).unwrap_or(&Value::Null)),
        _ => String::new(),
    }
}
