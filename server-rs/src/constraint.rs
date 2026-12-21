//! Glimmer structured answers. Both HTTP and serve validate the format. Only the engine
//! constructs a token index and moves the grammar forward.
mod parser;
mod schema;

use crate::chat::Dialect;
use parser::Parser;
use schema::Grammar;
use serde_json::{Map, Value};
use std::collections::VecDeque;
use std::ffi::{c_char, CStr};
use std::path::Path;
use std::sync::OnceLock;
use tokenizers::{decoders::DecoderWrapper, Tokenizer};

pub fn request(
    body: &Map<String, Value>,
    kw: &mut Map<String, Value>,
    dialect: Dialect,
    stops: bool,
) -> Result<Option<Value>, String> {
    if dialect != Dialect::Glimmer {
        return Ok(None);
    }
    if let Some(f) = body.get("response_format").filter(|x| !x.is_null()) {
        kw.insert("response_format".into(), f.clone());
    }
    let Some(f) = kw.get("response_format").filter(|x| !x.is_null()) else { return Ok(None) };
    if f["type"] == "text" {
        return Ok(None);
    }
    Grammar::compile(f).map_err(|e| format!("response_format: {e}"))?;
    if stops {
        return Err("stop strings can truncate a JSON response".into());
    }
    // Some clients already put the entire schema in the system instructions. Repeating it
    // changes the reasoning prompt and can consume the answer budget before the user turn.
    let format = f.clone();
    if format["type"] == "json_schema" {
        let schema = format["json_schema"]["schema"].to_string();
        if body.get("messages").and_then(Value::as_array).is_some_and(|messages| {
            messages.iter().any(|m| m["role"] == "system" && m["content"].as_str().is_some_and(|s| s.contains(&schema)))
        }) {
            kw.remove("response_format");
        }
    }
    Ok(Some(format))
}

struct Vocab {
    tokenizer: Tokenizer,
    bytes: Vec<Vec<u8>>,
    single: [i32; 256],
    buckets: Vec<Vec<usize>>,
    // In a string these ids cannot end the string or change the parser state.
    safe: Vec<usize>,
    special: Vec<usize>,
    marker_prefix: Vec<usize>,
    header: [Vec<i32>; 2],
    restart: Vec<i32>,
    eom: i32,
    eot: i32,
    eos: i32,
}

impl Vocab {
    fn load(dir: &Path, size: usize) -> Result<Self, String> {
        let tokenizer = Tokenizer::from_file(dir.join("tokenizer.json")).map_err(|e| e.to_string())?;
        if !matches!(tokenizer.get_decoder(), Some(DecoderWrapper::ByteLevel(_)))
            || tokenizer.get_vocab_size(true) != size
        {
            return Err("expected Glimmer ByteLevel tokenizer matching model vocabulary".into());
        }
        // Inverse of ByteLevel's bytes_to_unicode. Per-id decode would replace partial UTF-8 with U+FFFD.
        let mut inverse = [None; 512];
        let mut extra = 256;
        for b in 0u8..=255 {
            let cp = match b {
                33..=126 | 161..=172 | 174..=255 => b as usize,
                _ => {
                    extra += 1;
                    extra - 1
                }
            };
            inverse[cp] = Some(b);
        }
        let mut bytes = vec![vec![]; size];
        let mut single = [-1; 256];
        let mut buckets = vec![vec![]; 256];
        let mut safe = vec![];
        for (piece, id) in tokenizer.get_vocab(false) {
            let i = id as usize;
            let raw = piece
                .chars()
                .map(|c| inverse.get(c as usize).copied().flatten())
                .collect::<Option<Vec<_>>>()
                .filter(|v| !v.is_empty() && i < size)
                .ok_or("invalid ByteLevel token")?;
            if raw.len() == 1 {
                single[raw[0] as usize] = id as i32;
            }
            if raw.iter().all(|b| *b >= 32 && !matches!(b, b'"' | b'\\' | b'<')) && std::str::from_utf8(&raw).is_ok() {
                safe.push(i);
            }
            buckets[raw[0] as usize].push(i);
            bytes[i] = raw;
        }
        if single.contains(&-1) {
            return Err("missing single-byte tokens".into());
        }
        let special = bytes.iter().enumerate().filter_map(|(i, b)| b.is_empty().then_some(i)).collect();
        let marker_prefix =
            bytes.iter().enumerate().filter_map(|(i, b)| b.windows(2).any(|pair| pair == b"<|").then_some(i)).collect();
        let marker = |name: &str| {
            tokenizer
                .token_to_id(name)
                .filter(|&i| (i as usize) < size && bytes[i as usize].is_empty())
                .map(|i| i as i32)
                .ok_or_else(|| format!("missing Glimmer marker {name}"))
        };
        let encode = |s: &str| -> Result<Vec<i32>, String> {
            let enc = tokenizer.encode(s, false).map_err(|e| e.to_string())?;
            if enc.get_ids().iter().any(|&i| i as usize >= size)
                || tokenizer.decode(enc.get_ids(), false).ok().as_deref() != Some(s)
            {
                return Err("Glimmer header does not round trip".into());
            }
            Ok(enc.get_ids().iter().map(|&i| i as i32).collect())
        };
        let header = [encode(" to=self<|message|>")?, encode(" to=user<|message|>")?];
        if header[0].starts_with(&header[1]) || header[1].starts_with(&header[0]) {
            return Err("ambiguous Glimmer headers".into());
        }
        let restart = encode("<|start|>assistant")?;
        let (eom, eot) = (marker("<|eom|>")?, marker("<|eot|>")?);
        let eos = marker("<|end_of_text|>")?;
        Ok(Self { tokenizer, bytes, single, buckets, safe, special, marker_prefix, header, restart, eom, eot, eos })
    }

    fn encode(&self, raw: &[u8]) -> Vec<i32> {
        if let Ok(text) = std::str::from_utf8(raw) {
            if let Ok(enc) = self.tokenizer.encode(text, false) {
                let ids = enc.get_ids();
                if ids.iter().all(|&i| self.bytes.get(i as usize).is_some_and(|x| !x.is_empty()))
                    && ids.iter().flat_map(|&i| &self.bytes[i as usize]).eq(raw.iter())
                {
                    return ids.iter().map(|&i| i as i32).collect();
                }
            }
        }
        // Common prefixes of enum alternatives can end within a scalar.
        raw.iter().map(|&b| self.single[b as usize]).collect()
    }
}

#[derive(Clone, Copy)]
enum Phase {
    Recipient,
    Reasoning,
    Answer,
    End,
}

struct Decoder {
    vocab: &'static Vocab,
    grammar: Grammar,
    parser: Parser,
    phase: Phase,
    split: usize,
    forced: VecDeque<i32>,
    scratch: Parser,
    allowed: Vec<bool>,
    after_lt: bool,
}

impl Decoder {
    fn new(vocab: &'static Vocab, grammar: Grammar) -> Self {
        let [a, b] = &vocab.header;
        let split = a.iter().zip(b).take_while(|(x, y)| x == y).count();
        let parser = Parser::new(&grammar);
        Self {
            vocab,
            grammar,
            scratch: parser.clone(),
            parser,
            phase: Phase::Recipient,
            split,
            forced: a[..split].iter().copied().collect(),
            after_lt: false,
            allowed: vec![false; vocab.bytes.len()],
        }
    }

    // Queue a deterministic run without consuming any speculative id. While the queue is nonempty
    // the parser represents its end. No choice is evaluated until every queued id has been emitted.
    fn prepare(&mut self) {
        if !self.forced.is_empty() || !matches!(self.phase, Phase::Answer) {
            return;
        }
        let mut bytes = vec![];
        while bytes.len() < 1024 {
            let Some(b) = self.parser.fixed(&self.grammar) else { break };
            assert!(self.parser.feed(&self.grammar, &[b]));
            bytes.push(b);
        }
        if !bytes.is_empty() {
            self.forced.extend(self.vocab.encode(&bytes));
        }
        if self.parser.done() {
            self.forced.push_back(self.vocab.eot);
            self.phase = Phase::End;
        }
    }

    fn mask(&mut self, row: &mut [f32]) {
        let v = self.vocab;
        self.allowed.fill(false);
        match self.phase {
            Phase::Recipient => {
                for h in &v.header {
                    self.allowed[h[self.split] as usize] = true;
                }
            }
            Phase::Reasoning => {
                // Ordinary text is unconstrained. Only the message delimiter can exit reasoning.
                // Keep ordinary byte tokens from forging a message end in the text parser.
                for &i in &v.marker_prefix {
                    row[i] = f32::NEG_INFINITY;
                }
                if self.after_lt {
                    for &i in &v.buckets[b'|' as usize] {
                        row[i] = f32::NEG_INFINITY;
                    }
                }
                for &i in &v.special {
                    if i != v.eom as usize {
                        row[i] = f32::NEG_INFINITY;
                    }
                }
                return;
            }
            Phase::Answer => {
                let string = self.parser.in_string();
                if string {
                    for &i in &v.safe {
                        self.allowed[i] = true;
                    }
                }
                for (b, ids) in v.buckets.iter().enumerate() {
                    self.scratch.reset_from(&self.parser);
                    if !self.scratch.feed(&self.grammar, &[b as u8]) {
                        continue;
                    }
                    for &i in ids {
                        if self.allowed[i] {
                            continue;
                        }
                        self.scratch.reset_from(&self.parser);
                        self.allowed[i] = self.scratch.feed(&self.grammar, &v.bytes[i]);
                    }
                }
            }
            Phase::End => unreachable!(),
        }
        for (x, &ok) in row.iter_mut().zip(&self.allowed) {
            if !ok {
                *x = f32::NEG_INFINITY;
            }
        }
    }

    fn commit(&mut self, id: i32) -> bool {
        if let Some(t) = self.forced.pop_front() {
            return t == id;
        }
        let v = self.vocab;
        match self.phase {
            Phase::Recipient => {
                let Some(to) = v.header.iter().position(|h| h[self.split] == id) else { return false };
                self.phase = if to == 0 { Phase::Reasoning } else { Phase::Answer };
                self.forced.extend(&v.header[to][self.split + 1..]);
            }
            Phase::Reasoning => {
                self.after_lt = v.bytes[id as usize].last() == Some(&b'<');
                if id == v.eom {
                    self.forced.extend(&v.restart);
                    self.forced.extend(&v.header[0][..self.split]);
                    self.phase = Phase::Recipient;
                } else if v.bytes[id as usize].is_empty() {
                    return false;
                }
            }
            Phase::Answer => {
                let raw = &v.bytes[id as usize];
                return !raw.is_empty() && self.parser.feed(&self.grammar, raw);
            }
            Phase::End => return false,
        }
        true
    }
}

// serve owns one model per process. The index is immutable and shared across generations.
static VOCAB: OnceLock<Result<Vocab, String>> = OnceLock::new();

fn open(model: &str, n: usize, line: &str) -> Result<Decoder, String> {
    let req: Value = serde_json::from_str(line).map_err(|e| e.to_string())?;
    let g = Grammar::compile(&req["response_format"])?;
    let v = VOCAB.get_or_init(|| Vocab::load(Path::new(model), n)).as_ref().map_err(Clone::clone)?;
    let stops: Vec<i32> = serde_json::from_value(req["stop_ids"].clone()).map_err(|e| e.to_string())?;
    if v.bytes.len() != n || !stops.contains(&v.eot) || stops.iter().any(|&id| id != v.eot && id != v.eos) {
        return Err("expected Glimmer stop_ids including <|eot|>".into());
    }
    Ok(Decoder::new(v, g))
}

// C ABI for glimmer_json.h. C++ owns the handle from create to free, uses it serially,
// and supplies a full vocabulary row and writable space for up to cap forced ids.
#[no_mangle]
unsafe extern "C" fn eryth_json_create(model: *const c_char, n: usize, line: *const c_char) -> *mut Decoder {
    let result = open(&CStr::from_ptr(model).to_string_lossy(), n, &CStr::from_ptr(line).to_string_lossy());
    match result {
        Ok(d) => Box::into_raw(Box::new(d)),
        Err(e) => {
            eprintln!("[eryth] response_format: {e}");
            std::ptr::null_mut()
        }
    }
}
#[no_mangle]
unsafe extern "C" fn eryth_json_free(d: *mut Decoder) {
    drop(Box::from_raw(d));
}
#[no_mangle]
unsafe extern "C" fn eryth_json_forced(d: *mut Decoder, out: *mut i32, cap: usize) -> usize {
    let d = &mut *d;
    d.prepare();
    let n = cap.min(d.forced.len());
    for (i, &id) in d.forced.iter().take(n).enumerate() {
        *out.add(i) = id;
    }
    n
}
#[no_mangle]
unsafe extern "C" fn eryth_json_mask(d: *mut Decoder, row: *mut f32) {
    let d = &mut *d;
    d.mask(std::slice::from_raw_parts_mut(row, d.vocab.bytes.len()));
}
#[no_mangle]
unsafe extern "C" fn eryth_json_commit(d: *mut Decoder, id: i32) -> bool {
    (&mut *d).commit(id)
}

#[cfg(test)]
mod tests;
