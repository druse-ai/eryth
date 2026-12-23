//! Chat formatting: prompt rendering, tokenization and output parsing, for Qwen4 and (glimmer.rs) Muse Glimmer.
//!
//! Rendering mirrors transformers' apply_chat_template: the model's own chat_template.jinja with
//! trim_blocks/lstrip_blocks, loop controls, a `{% generation %}` block that just renders its body,
//! transformers' tojson (ensure_ascii=False, no HTML escaping), raise_exception and strftime_now. Where
//! minijinja's defaults differ from Jinja2 on Python values (printing None/True, `|string`, `|trim`, dict.get)
//! the Python behaviour is installed here. The rendered string is tokenized with tokenizer.json and
//! add_special_tokens=False.
//!
//! The model's format (Dialect) comes from config.json's model_type, or from the template when there is no config.
//! Qwen4's output parsing follows the template's own format: `reasoning</think>content<tool_call>\n<function=NAME>\n
//! <parameter=K>\nV\n</parameter>\n</function>\n</tool_call>`. Parameter values are strings unless the tool's
//! schema says otherwise, as in llama.cpp's and vLLM's Qwen3-Coder XML parsers.

use crate::min_tokens::MinTokens;
use crate::{glimmer, py, vision};
use minijinja::value::{Kwargs, Rest, ValueKind};
use minijinja::{Environment, Error as MjError, ErrorKind, State, Value as MjValue};
use regex::Regex;
use serde_json::{json, Map, Value};
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};
use tokenizers::Tokenizer;

/// The template refused the request (raise_exception) or the messages are malformed: HTTP 400.
#[derive(Debug)]
pub struct TemplateError(pub String);

/// The chat format a model speaks: how the server parses its output and maps request fields to template kwargs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dialect {
    /// Qwen4: `<think>` reasoning, `<tool_call><function=..>` calls
    Qwen,
    /// Muse Glimmer: `to=RECIPIENT<|message|>` messages, `<atem:function_calls>` calls (glimmer.rs)
    Glimmer,
}

impl Dialect {
    /// config.json's model_type `muse_glimmer`; without a model_type, a template that writes `<atem:function_calls>`.
    pub fn detect(config: Option<&Map<String, Value>>, template: &str) -> Dialect {
        match config.and_then(|c| c.get("model_type")).and_then(|v| v.as_str()) {
            Some("muse_glimmer") => Dialect::Glimmer,
            Some(_) => Dialect::Qwen,
            None if template.contains("<atem:function_calls>") => Dialect::Glimmer,
            None => Dialect::Qwen,
        }
    }
}

pub struct ChatFormat {
    pub dialect: Dialect,
    env: Environment<'static>,
    raised: Arc<Mutex<Option<String>>>,
    tok: Tokenizer,
    /// made when the first long text comes
    min_tokens: OnceLock<MinTokens>,
    special: Map<String, Value>,
    pub gen_config: Map<String, Value>,
    pub stop_ids: Vec<u32>,
    pub im_end: Option<u32>,
}

/// Python `str()` of a template value: None/True/False, floats as repr, lists and dicts as repr.
fn mj_str(v: &MjValue) -> String {
    match v.kind() {
        ValueKind::Undefined => String::new(),
        ValueKind::String => v.as_str().unwrap_or_default().to_string(),
        ValueKind::None | ValueKind::Bool | ValueKind::Number | ValueKind::Seq | ValueKind::Map => {
            match serde_json::to_value(v) {
                Ok(j) => py::str_of(&j),
                Err(_) => v.to_string(),
            }
        }
        _ => v.to_string(),
    }
}

fn mj_to_json(v: &MjValue) -> Result<Value, MjError> {
    serde_json::to_value(v).map_err(|e| MjError::new(ErrorKind::InvalidOperation, format!("tojson: {e}")))
}

/// transformers' tojson: json.dumps(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False)
fn tojson(v: &MjValue, kw: Kwargs) -> Result<MjValue, MjError> {
    let mut o = py::Dump::default();
    if let Some(b) = kw.get::<Option<bool>>("ensure_ascii")? {
        o.ensure_ascii = b;
    }
    if let Some(n) = kw.get::<Option<usize>>("indent")? {
        o.indent = Some(n);
    }
    if let Some(b) = kw.get::<Option<bool>>("sort_keys")? {
        o.sort_keys = b;
    }
    if let Some(seps) = kw.get::<Option<Vec<String>>>("separators")? {
        if seps.len() == 2 {
            o.separators = Some((seps[0].clone(), seps[1].clone()));
        }
    }
    kw.assert_all_used()?;
    Ok(MjValue::from(py::dumps_with(&mj_to_json(v)?, &o)))
}

/// Jinja2's trim: str(value).strip(chars)
fn trim(v: &MjValue, chars: Option<String>) -> String {
    let s = mj_str(v);
    match chars {
        Some(c) => py::strip_chars(&s, &c).to_string(),
        None => py::strip(&s).to_string(),
    }
}

/// strftime_now(fmt): datetime.now().strftime(fmt), through the C library like CPython.
pub fn strftime_now(fmt: &str) -> String {
    let Ok(cfmt) = std::ffi::CString::new(fmt) else { return String::new() };
    unsafe {
        let t = libc::time(std::ptr::null_mut());
        let mut tm: libc::tm = std::mem::zeroed();
        libc::localtime_r(&t, &mut tm);
        let mut buf = vec![0u8; 256 + fmt.len() * 8];
        let n = libc::strftime(buf.as_mut_ptr() as *mut libc::c_char, buf.len(), cfmt.as_ptr(), &tm);
        String::from_utf8_lossy(&buf[..n]).into_owned()
    }
}

/// `{% generation %}...{% endgeneration %}` (transformers' AssistantTracker) renders its body unchanged:
/// rewrite the tags to `{% if true %}...{% endif %}`, keeping their whitespace-control markers.
fn rewrite_generation(src: &str) -> String {
    let open = Regex::new(r"\{%([-+]?)\s*generation\s*([-+]?)%\}").unwrap();
    let close = Regex::new(r"\{%([-+]?)\s*endgeneration\s*([-+]?)%\}").unwrap();
    let s = open.replace_all(src, "{%${1} if true ${2}%}");
    close.replace_all(&s, "{%${1} endif ${2}%}").into_owned()
}

pub fn build_env(source: &str, raised: Arc<Mutex<Option<String>>>) -> Result<Environment<'static>, String> {
    let mut env = Environment::new();
    env.set_syntax(
        minijinja::syntax::SyntaxConfig::builder()
            .trim_blocks(true)
            .lstrip_blocks(true)
            .build()
            .map_err(|e| e.to_string())?,
    );
    env.set_auto_escape_callback(|_| minijinja::AutoEscape::None);
    env.set_undefined_behavior(minijinja::UndefinedBehavior::Lenient);
    env.set_formatter(|out, _state, v| {
        out.write_str(&mj_str(v)).map_err(|_| MjError::new(ErrorKind::WriteFailure, "write failed"))
    });
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    env.add_filter("tojson", tojson);
    env.add_filter("trim", trim);
    env.add_filter("string", |v: &MjValue| mj_str(v));
    env.add_function("raise_exception", move |msg: String| -> Result<MjValue, MjError> {
        *raised.lock().unwrap() = Some(msg.clone());
        Err(MjError::new(ErrorKind::InvalidOperation, msg))
    });
    env.add_function("strftime_now", |fmt: String| strftime_now(&fmt));
    // Jinja2's default(value, default_value='', boolean=False), with Python truthiness for `boolean`
    env.add_filter("default", |_state: &State, v: &MjValue, args: Rest<MjValue>| -> Result<MjValue, MjError> {
        if args.len() > 2 {
            return Err(MjError::from(ErrorKind::TooManyArguments));
        }
        let other = args.first().cloned().unwrap_or_else(|| MjValue::from(""));
        let lax = args.get(1).map(|x| x.is_true()).unwrap_or(false);
        Ok(if v.is_undefined() || (lax && !v.is_true()) { other } else { v.clone() })
    });
    env.add_template_owned("chat_template.jinja", rewrite_generation(source)).map_err(|e| format!("{e:#}"))?;
    Ok(env)
}

extern "C" {
    /// Oniguruma's, for all matches of this process
    fn onig_set_retry_limit_in_match(limit: std::ffi::c_ulong) -> std::ffi::c_int;
}

impl ChatFormat {
    pub fn load(model_dir: &Path) -> Result<ChatFormat, String> {
        let read = |f: &str| {
            std::fs::read_to_string(model_dir.join(f)).map_err(|e| format!("{}: {e}", model_dir.join(f).display()))
        };
        let raised = Arc::new(Mutex::new(None));
        let source = read("chat_template.jinja")?;
        let env = build_env(&source, raised.clone())?;
        let config: Option<Map<String, Value>> = match std::fs::read_to_string(model_dir.join("config.json")) {
            Ok(s) => Some(serde_json::from_str(&s).map_err(|e| format!("config.json: {e}"))?),
            Err(_) => None,
        };
        let dialect = Dialect::detect(config.as_ref(), &source);
        let tok = Tokenizer::from_file(model_dir.join("tokenizer.json")).map_err(|e| format!("tokenizer.json: {e}"))?;
        // The tokenizer's regex library gives up a match after 10 million steps back, and the crate then panics, which ends
        // the server: 10 MB of spaces do that. The models' patterns need one step per byte of such a run: no limit (0).
        unsafe { onig_set_retry_limit_in_match(0) };
        let cfg: Map<String, Value> =
            serde_json::from_str(&read("tokenizer_config.json")?).map_err(|e| format!("tokenizer_config.json: {e}"))?;
        // apply_chat_template passes the tokenizer's special tokens to the template as variables
        let mut special = Map::new();
        for k in ["bos_token", "eos_token", "pad_token", "unk_token"] {
            if let Some(v) = cfg.get(k) {
                if py::truthy(v) {
                    special.insert(k.into(), v.clone());
                }
            }
        }
        let gen_config: Map<String, Value> = match std::fs::read_to_string(model_dir.join("generation_config.json")) {
            Ok(s) => serde_json::from_str(&s).map_err(|e| format!("generation_config.json: {e}"))?,
            Err(_) => Map::new(),
        };
        let mut stop: Vec<u32> = match gen_config.get("eos_token_id") {
            Some(Value::Array(a)) => a.iter().filter_map(|x| x.as_u64().map(|x| x as u32)).collect(),
            Some(v) => v.as_u64().map(|x| vec![x as u32]).unwrap_or_default(),
            None => vec![],
        };
        stop.extend(["<|im_end|>", "<|endoftext|>"].iter().filter_map(|t| tok.token_to_id(t)));
        stop.sort();
        stop.dedup();
        let im_end = tok.token_to_id("<|im_end|>");
        Ok(ChatFormat { dialect, env, raised, tok, min_tokens: OnceLock::new(), special, gen_config, stop_ids: stop, im_end })
    }

    /// The chat template with messages, tools, add_generation_prompt, the special tokens and the request's
    /// chat_template_kwargs as variables.
    pub fn render(
        &self,
        messages: &Value,
        tools: Option<&Value>,
        add_generation_prompt: bool,
        kwargs: &Map<String, Value>,
    ) -> Result<String, TemplateError> {
        let mut ctx = Map::new();
        ctx.insert("messages".into(), messages.clone());
        ctx.insert("tools".into(), tools.filter(|t| py::truthy(t)).cloned().unwrap_or(Value::Null));
        ctx.insert("add_generation_prompt".into(), Value::Bool(add_generation_prompt));
        for (k, v) in &self.special {
            ctx.insert(k.clone(), v.clone());
        }
        for (k, v) in kwargs {
            if ctx.contains_key(k) {
                // as in transformers, a keyword given twice (a kwarg named like a template variable) is an error
                return Err(TemplateError(format!("chat template: got multiple values for keyword argument {k:?}")));
            }
            ctx.insert(k.clone(), v.clone());
        }
        *self.raised.lock().unwrap() = None;
        let tmpl = self.env.get_template("chat_template.jinja").expect("template added at load");
        tmpl.render(MjValue::from(minijinja::value::Serde(&ctx))).map_err(|e| {
            let msg = self.raised.lock().unwrap().take().unwrap_or_else(|| {
                let mut s = e.to_string();
                let mut src = std::error::Error::source(&e);
                while let Some(x) = src {
                    s += &format!(": {x}");
                    src = x.source();
                }
                s
            });
            TemplateError(format!("chat template: {msg}"))
        })
    }

    /// A number of tokens that `text` has at least.
    pub fn min_tokens(&self, text: &str) -> usize {
        self.min_tokens.get_or_init(|| MinTokens::new(&self.tok)).of(text)
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>, String> {
        encode_ids(&self.tok, text).map(|e| e.get_ids().to_vec()).map_err(|e| format!("tokenizer: encode: {e}"))
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String, String> {
        self.tok.decode(ids, false).map_err(|e| format!("tokenizer: decode: {e}"))
    }
}

/// Tokenize without adding special tokens. The tokenizer keeps the words it has seen in a cache of the calling thread,
/// and its clear_cache leaves them in memory; so a private process tokenizes each text on a thread of its own.
pub fn encode_ids(tok: &Tokenizer, text: &str) -> tokenizers::Result<tokenizers::Encoding> {
    if !crate::secure::wipe::private() {
        return tok.encode(text, false);
    }
    std::thread::scope(|s| s.spawn(|| tok.encode(text, false)).join().expect("the tokenizer thread"))
}

/// chat_template_kwargs plus the OpenAI-style top-level reasoning_effort. Qwen4: OpenAI's "medium" has no template
/// equivalent and maps to "high" (the template default); "none"/"minimal" map to "off". Glimmer: glimmer.rs.
pub fn template_kwargs(body: &Map<String, Value>, dialect: Dialect) -> Result<Map<String, Value>, String> {
    let mut kw = match body.get("chat_template_kwargs") {
        Some(Value::Object(m)) => m.clone(),
        Some(v) if py::truthy(v) => {
            return Err(format!("TypeError: chat_template_kwargs must be an object, not {}", py::type_name(v)))
        }
        _ => Map::new(),
    };
    if dialect == Dialect::Glimmer {
        glimmer::template_kwargs(&mut kw, body.get("reasoning_effort"));
        return Ok(kw);
    }
    if let Some(eff) = body.get("reasoning_effort") {
        if !eff.is_null() && !kw.contains_key("reasoning_effort") {
            let mapped = match eff.as_str() {
                Some("medium") => json!("high"),
                Some("none") | Some("minimal") => json!("off"),
                _ => eff.clone(),
            };
            kw.insert("reasoning_effort".into(), mapped);
        }
    }
    Ok(kw)
}

/// Whether the reply has reasoning (`reasoning_content` is sent). Glimmer: always (its `self` messages).
pub fn thinking_on(kw: &Map<String, Value>, dialect: Dialect) -> bool {
    if dialect == Dialect::Glimmer {
        return true;
    }
    if kw.get("enable_thinking") == Some(&Value::Bool(false)) {
        return false;
    }
    match kw.get("reasoning_effort") {
        None => true,
        Some(v) => v.as_str() != Some("off"),
    }
}

/// OpenAI request messages -> what the template expects. Tool-call arguments become dicts (the template only
/// reads dicts). Images: with `images` (an engine with a vision tower) their data: URLs are moved there, in order, and
/// the template renders the bare parts as image tokens; without it, and for audio and video, a text note takes the
/// part's place. Text parts: type `text` (Glimmer also `input_text` and `output_text`).
pub fn normalize_messages(
    messages: &[Value],
    dialect: Dialect,
    mut images: Option<&mut Vec<String>>,
) -> Result<Vec<Value>, TemplateError> {
    let text_types: &[&str] =
        if dialect == Dialect::Glimmer { &["text", "input_text", "output_text"] } else { &["text"] };
    let mut out = Vec::with_capacity(messages.len());
    for m in messages {
        let Some(m) = m.as_object().filter(|m| m.contains_key("role")) else {
            return Err(TemplateError("every message needs a role".into()));
        };
        let mut m = m.clone();
        if m.get("tool_calls").map(py::truthy).unwrap_or(false) {
            let calls = match &m["tool_calls"] {
                Value::Array(a) => a.clone(),
                _ => return Err(TemplateError("tool_calls must be a list".into())),
            };
            let mut new_calls = Vec::with_capacity(calls.len());
            for c in calls {
                let Value::Object(mut c) = c else {
                    return Err(TemplateError("every tool call must be an object".into()));
                };
                let mut f = match c.get("function") {
                    Some(Value::Object(f)) => f.clone(),
                    Some(v) if py::truthy(v) => {
                        return Err(TemplateError("tool call function must be an object".into()))
                    }
                    _ => Map::new(),
                };
                if let Some(Value::String(args)) = f.get("arguments") {
                    let name = py::repr(f.get("name").unwrap_or(&Value::Null));
                    let parsed = if py::strip(args).is_empty() {
                        Value::Object(Map::new())
                    } else {
                        serde_json::from_str::<Value>(args).map_err(|e| {
                            TemplateError(format!("tool call {name}: arguments are not valid JSON ({e})"))
                        })?
                    };
                    if !parsed.is_object() {
                        return Err(TemplateError(format!("tool call {name}: arguments must be a JSON object")));
                    }
                    f.insert("arguments".into(), parsed);
                }
                c.insert("function".into(), Value::Object(f));
                new_calls.push(Value::Object(c));
            }
            m.insert("tool_calls".into(), Value::Array(new_calls));
        }
        if let Some(Value::Array(parts)) = m.get("content") {
            let mut new_parts = Vec::with_capacity(parts.len());
            for p in parts {
                new_parts.push(match p.as_object() {
                    Some(o) if !matches!(o.get("type"), None | Some(Value::Null))
                        && !o.get("type").and_then(|t| t.as_str()).is_some_and(|t| text_types.contains(&t)) => {
                        match (images.as_deref_mut(), vision::part_url(o)) {
                            (Some(images), Some(url)) => {
                                images.push(url.map_err(TemplateError)?.to_string());
                                json!({"type": "image"})
                            }
                            (with, _) => {
                                let what = if with.is_some() { "takes text and images only" } else { "has no vision" };
                                let t = py::str_of(&o["type"]);
                                json!({"type": "text", "text": format!("[{t} omitted: this server {what}]")})
                            }
                        }
                    }
                    _ => p.clone(),
                });
            }
            m.insert("content".into(), Value::Array(new_parts));
        }
        out.push(Value::Object(m));
    }
    Ok(out)
}

// ---- stop strings ----

/// The request's `stop` (a string, a list of strings, or null) -> the non-empty stop strings.
pub fn stop_list(stop: Option<&Value>) -> Vec<String> {
    let v: Vec<String> = match stop {
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(a)) => a.iter().filter_map(|x| x.as_str().map(String::from)).collect(),
        _ => vec![],
    };
    v.into_iter().filter(|s| !s.is_empty()).collect()
}

/// Where `text` is cut for the stop strings: the start (byte offset) of the match that is completed first (earliest
/// end), ties going to the earliest start; None if none. That is what token-by-token generation sees, so the
/// streaming parser (on the growing text) and the non-streaming path (on the whole text) cut at the same place for
/// any chunking. Only matches starting at or after byte `start` count. Output "abc", stops ["bc", "abc"]: both end
/// at 3, "abc" starts first -> "". Output "abcd", stops ["abcd", "bc"]: "bc" ends first -> "a".
pub fn find_stop(text: &str, stops: &[String], start: usize) -> Option<usize> {
    let start = floor_boundary(text, start);
    stops
        .iter()
        .filter_map(|s| text[start..].find(s.as_str()).map(|j| (j + start + s.len(), j + start)))
        .min()
        .map(|(_, j)| j)
}

// ---- output parsing ----

struct Patterns {
    call: Regex,
    func: Regex,
    param: Regex,
}

/// Python re semantics, with `$` (end, or before a final newline) written out as `\n?\z`, and `\s` widened to
/// str.isspace().
fn patterns() -> &'static Patterns {
    static P: OnceLock<Patterns> = OnceLock::new();
    P.get_or_init(|| Patterns {
        call: Regex::new(r"(?s)<tool_call>(.*?)(</tool_call>|\n?\z)").unwrap(),
        // a complete function block, nothing but whitespace around it
        func: Regex::new(r"(?s)\A[\s\x1c-\x1f]*<function=(.*?)>(.*?)</function>[\s\x1c-\x1f]*\z").unwrap(),
        param: Regex::new(r"(?s)<parameter=(.*?)>\r?\n?(.*?)\r?\n?</parameter>").unwrap(),
    })
}

pub(crate) type ParamTypes = std::collections::HashMap<String, Map<String, Value>>;

/// A function's parameters -> {name: schema type (null when it has none)}
pub(crate) fn prop_types(f: &Map<String, Value>) -> Map<String, Value> {
    let props =
        f.get("parameters").and_then(|p| p.as_object()).and_then(|p| p.get("properties")).and_then(|p| p.as_object());
    let mut m = Map::new();
    for (k, v) in props.into_iter().flatten() {
        m.insert(k.clone(), v.as_object().and_then(|v| v.get("type")).cloned().unwrap_or(Value::Null));
    }
    m
}

fn param_types(tools: Option<&Value>) -> ParamTypes {
    let mut types = ParamTypes::new();
    let Some(Value::Array(tools)) = tools else { return types };
    for t in tools {
        let Some(t) = t.as_object() else { continue };
        let f = match t.get("function") {
            Some(Value::Object(f)) => f,
            Some(_) => continue,
            None => t,
        };
        if let Some(Value::String(name)) = f.get("name") {
            types.insert(name.clone(), prop_types(f));
        }
    }
    types
}

/// String unless the schema says otherwise (llama.cpp / vLLM qwen3coder behaviour).
pub(crate) fn convert(value: &str, typ: &Value) -> Value {
    let is_string = match typ {
        Value::String(s) => s == "string",
        Value::Array(a) => a.iter().any(|x| x == "string"),
        _ => false,
    };
    if is_string {
        return Value::String(value.into());
    }
    if let Some(v) = py::json_loads(value) {
        return v;
    }
    match typ.as_str() {
        Some("integer") => py::int_of_str(value).map(Value::from),
        Some("number") => py::float_of_str(value).and_then(py::float_value),
        _ => None,
    }
    .unwrap_or_else(|| Value::String(value.into()))
}

/// One <tool_call> body -> (name, args) or None: left as content. A call must be complete (a closed
/// `<function=...>` holding only closed parameters, or the JSON form), name a tool the request declared (`types`),
/// and have object arguments. XML (the template's format), or the older JSON form.
fn parse_call(body: &str, types: &ParamTypes) -> Option<(Value, Value)> {
    let p = patterns();
    if let Some(m) = p.func.captures(body) {
        let name = py::strip(&m[1]).to_string();
        let ptypes = types.get(&name)?; // undeclared tool
        if !py::strip(&p.param.replace_all(&m[2], "")).is_empty() {
            return None; // text in the function block that is not a parameter
        }
        let mut args = Map::new();
        for pm in p.param.captures_iter(&m[2]) {
            let k = py::strip(&pm[1]).to_string();
            let v = convert(&pm[2], ptypes.get(&k).unwrap_or(&Value::Null));
            args.insert(k, v);
        }
        return Some((Value::String(name), Value::Object(args)));
    }
    let obj: Value = serde_json::from_str(py::strip(body)).ok()?;
    let o = obj.as_object()?;
    let name = o.get("name")?.as_str().filter(|n| types.contains_key(*n))?.to_string();
    let mut args = o.get("arguments").or_else(|| o.get("parameters")).cloned().unwrap_or_else(|| json!({}));
    if let Value::String(s) = &args {
        args = serde_json::from_str(s).ok()?;
    }
    args.is_object().then_some((Value::String(name), args))
}

/// The answer without a leading `</think>`. With thinking off the prompt ends in `<think></think>`, and the model
/// sometimes starts its answer by closing that block once more.
fn after_second_close(text: &str) -> &str {
    text.trim_start_matches(py::is_space).strip_prefix("</think>").unwrap_or(text)
}

pub struct Parsed {
    pub reasoning: Option<String>,
    pub content: String,
    pub calls: Vec<Value>,
}

/// 24 random hex digits, like secrets.token_hex(12) / uuid4().hex[:24]
pub fn random_hex(n_bytes: usize) -> String {
    let mut b = vec![0u8; n_bytes];
    unsafe { libc::arc4random_buf(b.as_mut_ptr() as *mut libc::c_void, n_bytes) };
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// Generated text (stop token removed) -> (reasoning or None, content, tool_calls), in the model's dialect. Glimmer:
/// glimmer::parse_output (`thinking` is not used: its reasoning is its `self` messages). Qwen4: `thinking`: the prompt ended
/// in an open `<think>`, so everything before `</think>` is reasoning (all of it if the model never closed the
/// block). Without it the prompt ended in a closed, empty block; after_second_close() applies. `tools`: the request's tools; without them (none sent, or tool_choice "none") no output is a tool call.
/// `finished`: the reply ended on a stop token or stop string; only then may the last call lack its `</tool_call>`
/// (its function block must still be complete). If any call is malformed, undeclared or cut off, every call stays in
/// content as text; otherwise the text around the calls (before, between, after) is content.
pub fn parse_output(dialect: Dialect, text: &str, thinking: bool, tools: Option<&Value>, finished: bool) -> Parsed {
    if dialect == Dialect::Glimmer {
        return glimmer::parse_output(text, tools, finished);
    }
    let mut reasoning = None;
    let mut text = text.to_string();
    if thinking {
        let (r, rest) = match text.split_once("</think>") {
            Some((r, rest)) => (r.to_string(), rest.to_string()),
            None => (text.clone(), String::new()),
        };
        let r =
            if r.trim_start_matches(py::is_space).starts_with("<think>") { r.replacen("<think>", "", 1) } else { r };
        reasoning = Some(py::strip(&r).to_string());
        text = rest;
    } else {
        text = after_second_close(&text).to_string();
    }
    let mut calls = Vec::new();
    let tools_on = tools.map(py::truthy).unwrap_or(false);
    if let Some(i) = text.find("<tool_call>").filter(|_| tools_on) {
        let types = param_types(tools);
        let (head, rest) = text.split_at(i);
        let mut ok = true;
        let mut around = head.to_string();
        let mut pos = 0;
        for m in patterns().call.captures_iter(rest) {
            let closed = &m[2] == "</tool_call>";
            let parsed = if closed || finished { parse_call(&m[1], &types) } else { None };
            let Some((name, args)) = parsed else {
                ok = false;
                break;
            };
            calls.push(json!({"id": format!("call_{}", random_hex(12)), "type": "function",
                              "function": {"name": name, "arguments": py::dumps(&args)}}));
            let whole = m.get(0).unwrap();
            around.push_str(&rest[pos..whole.start()]);
            pos = whole.end();
        }
        if ok && !calls.is_empty() {
            around.push_str(&rest[pos..]);
            text = around;
        } else {
            calls.clear();
        }
    }
    Parsed { reasoning, content: py::strip(&text).to_string(), calls }
}

// ---- streaming ----

/// Token ids -> text pieces as they arrive, never splitting a UTF-8 character: a byte-level token can end in the
/// middle of one (emoji, CJK), which decodes to U+FFFD until the rest arrives, so such text is held back. Decodes
/// a small window (from the last emitted boundary), not the whole output, per token. The pieces concatenate to
/// decode(all ids) (checked by the server at the end).
#[derive(Default)]
pub struct IncrementalDecoder {
    ids: Vec<u32>,
    prefix: usize, // window start: a character boundary
    read: usize,   // ids[..read] are emitted
}

/// new[len(prev):] in characters (Python slicing)
fn tail_after(new: &str, prev: &str) -> String {
    if let Some(rest) = new.strip_prefix(prev) {
        return rest.to_string();
    }
    new.chars().skip(prev.chars().count()).collect()
}

impl IncrementalDecoder {
    pub fn add(&mut self, fmt: &ChatFormat, ids: &[u32]) -> Result<String, String> {
        self.ids.extend_from_slice(ids);
        if self.read == self.ids.len() {
            return Ok(String::new());
        }
        let prev = fmt.decode(&self.ids[self.prefix..self.read])?;
        let new = fmt.decode(&self.ids[self.prefix..])?;
        if new.chars().count() > prev.chars().count() && !new.ends_with('\u{FFFD}') {
            self.prefix = self.read;
            self.read = self.ids.len();
            return Ok(tail_after(&new, &prev));
        }
        Ok(String::new())
    }

    /// End of output: whatever is held back (an incomplete character stays U+FFFD, as in a full decode).
    pub fn flush(&mut self, fmt: &ChatFormat) -> Result<String, String> {
        let prev = fmt.decode(&self.ids[self.prefix..self.read])?;
        let new = fmt.decode(&self.ids[self.prefix..])?;
        self.prefix = self.ids.len();
        self.read = self.ids.len();
        Ok(tail_after(&new, &prev))
    }
}

/// Byte length of the longest suffix of text that is a proper prefix of tag (text that may still become tag).
pub(crate) fn partial(text: &str, tag: &str) -> usize {
    let ends: Vec<usize> = tag.char_indices().map(|(i, _)| i).skip(1).collect(); // proper prefixes, by end
    for &n in ends.iter().rev() {
        if text.ends_with(&tag[..n]) {
            return n;
        }
    }
    0
}

fn floor_boundary(s: &str, mut i: usize) -> usize {
    i = i.min(s.len());
    while !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

/// parse_output() for text that arrives in pieces: feed() returns OpenAI delta objects (reasoning_content,
/// content, tool_calls) that never need taking back, and the deltas of a whole stream add up to what
/// parse_output() returns for the whole text. Text that might still turn into a tag (`</think>`, `<tool_call>`, a
/// stop string) or be stripped (trailing whitespace) is held back; tool-call markup is never sent as content, each
/// call is sent once its `</tool_call>` arrives (or at the end, as parse_output does for a call cut off by the stop
/// token).
///
/// Stop strings: the text is cut where find_stop() says (the same matcher the non-streaming path uses) and
/// `stopped` turns true; the caller then stops generation and calls finish(true).
///
/// Tool calls follow parse_output's rules (declared tools only, complete markup, object arguments); text before,
/// between and after the sent calls is content. One deliberate difference: if a later tool call is malformed after
/// earlier ones were already sent, parse_output would turn every call into content; here the sent calls stay and
/// only the malformed block (and what follows it) becomes content.
///
/// Cost: every feed() re-derives the targets from the whole text so far (strip, tag search, prefix compare), so a
/// stream is quadratic in its length in memory traffic (a few copies of the output per token); fine at agent
/// reply lengths, not optimized.
pub struct StreamParser {
    pub dialect: Dialect,
    pub thinking: bool,
    pub(crate) types: ParamTypes,
    pub(crate) tools_on: bool, // as parse_output: without tools no text is a tool call
    stops: Vec<String>,
    pub raw: String, // decoded text, cut at a stop string once one is seen
    pub stopped: bool,
    searched: usize, // raw[..searched] holds no stop string
    think_end: Option<usize>,
    think_searched: usize,
    pub reasoning: String, // sent so far
    pub content: String,
    pub calls: Vec<Value>,
    call_end: usize,       // in the tool-call tail: end of the last sent call
    between: String,       // in the tool-call tail: the text between the sent calls (content)
    broken: Option<usize>, // in the tool-call tail: start of a malformed call (content from there on)
    done: bool,
}

pub type Deltas = Vec<Value>;

impl StreamParser {
    pub fn new(dialect: Dialect, thinking: bool, tools: Option<&Value>, stop: Option<&Value>) -> StreamParser {
        let glimmer = dialect == Dialect::Glimmer;
        StreamParser {
            dialect,
            thinking: thinking || glimmer,
            types: if glimmer { glimmer::tool_types(tools) } else { param_types(tools) },
            tools_on: tools.map(py::truthy).unwrap_or(false),
            stops: stop_list(stop),
            raw: String::new(),
            stopped: false,
            searched: 0,
            think_end: None,
            think_searched: 0,
            reasoning: String::new(),
            content: String::new(),
            calls: vec![],
            call_end: 0,
            between: String::new(),
            broken: None,
            done: false,
        }
    }

    pub fn feed(&mut self, piece: &str) -> Result<Deltas, String> {
        if self.stopped || self.done || piece.is_empty() {
            return Ok(vec![]);
        }
        self.raw.push_str(piece);
        if !self.stops.is_empty() {
            let maxlen = self.stops.iter().map(|s| s.len()).max().unwrap_or(0);
            if let Some(j) = find_stop(&self.raw, &self.stops, (self.searched + 1).saturating_sub(maxlen)) {
                self.raw.truncate(j);
                self.stopped = true;
            }
            self.searched = self.raw.len();
        }
        self.emit(false, false)
    }

    /// End of output. finished: it ended on a stop token or stop string (not max_tokens / a cut-off).
    pub fn finish(&mut self, finished: bool) -> Result<Deltas, String> {
        if self.done {
            return Ok(vec![]);
        }
        let d = self.emit(true, finished || self.stopped);
        self.done = true;
        d
    }

    fn emit(&mut self, fin: bool, finished: bool) -> Result<Deltas, String> {
        // Targets are strip()ped like parse_output's; strip(prefix) is always a prefix of strip(longer text), so
        // trailing whitespace is held back until something follows it, and each delta is target minus what was sent.
        let raw = std::mem::take(&mut self.raw);
        let r = self.emit_on(&raw, fin, finished);
        self.raw = raw;
        r
    }

    fn emit_on(&mut self, raw: &str, fin: bool, finished: bool) -> Result<Deltas, String> {
        let mut text: &str = raw;
        if !fin && !self.stopped && !self.stops.is_empty() {
            let hold = self.stops.iter().map(|s| partial(text, s)).max().unwrap_or(0);
            text = &text[..text.len() - hold];
        }
        if self.dialect == Dialect::Glimmer {
            return glimmer::emit(self, text, fin, finished);
        }
        let mut out = vec![];
        let rest: Option<&str>;
        if self.thinking {
            if self.think_end.is_none() {
                let start = floor_boundary(text, self.think_searched.saturating_sub(7));
                self.think_end = text[start..].find("</think>").map(|j| j + start);
                self.think_searched = text.len();
            }
            let (r, closed);
            if let Some(te) = self.think_end {
                r = &text[..te];
                rest = Some(&text[te + 8..]);
                closed = true;
            } else if fin {
                r = text;
                rest = Some("");
                closed = true;
            } else {
                r = &text[..text.len() - partial(text, "</think>")];
                rest = None;
                closed = false;
            }
            let mut r = r.trim_start_matches(py::is_space);
            if !closed && "<think>".starts_with(r) {
                r = ""; // may still become the <think> parse_output drops
            } else if let Some(x) = r.strip_prefix("<think>") {
                r = x;
            }
            let target = py::strip(r).to_string();
            out.extend(delta("reasoning_content", &mut self.reasoning, target)?);
        } else {
            let start = text.trim_start_matches(py::is_space);
            if !fin && start.len() < 8 && "</think>".starts_with(start) {
                return Ok(out); // may still become the tag parse_output drops
            }
            rest = Some(after_second_close(text));
        }
        let Some(rest) = rest else { return Ok(out) };
        let Some(i) = rest.find("<tool_call>").filter(|_| self.tools_on) else {
            let src = if fin || !self.tools_on { rest } else { &rest[..rest.len() - partial(rest, "<tool_call>")] };
            out.extend(delta("content", &mut self.content, py::strip(src).to_string())?);
            return Ok(out);
        };
        let (head, tail) = rest.split_at(i);
        let mut new_calls = vec![];
        let call_end = floor_boundary(tail, self.call_end);
        if self.broken.is_none() && (fin || tail[call_end..].contains("</tool_call>")) {
            let mut pos = self.call_end;
            while pos <= tail.len() {
                let Some(m) = patterns().call.captures_at(tail, pos) else { break };
                let whole = m.get(0).unwrap();
                let closed = &m[2] == "</tool_call>";
                if !closed && !fin {
                    break; // still arriving
                }
                let parsed = if closed || finished { parse_call(&m[1], &self.types) } else { None };
                let Some((name, args)) = parsed else {
                    self.broken = Some(whole.start());
                    break;
                };
                let call = json!({"id": format!("call_{}", random_hex(12)), "type": "function",
                                  "function": {"name": name, "arguments": py::dumps(&args)}});
                let mut indexed = Map::new();
                indexed.insert("index".into(), json!(self.calls.len()));
                indexed.extend(call.as_object().unwrap().clone());
                new_calls.push(Value::Object(indexed));
                self.calls.push(call);
                self.between.push_str(&tail[self.call_end..whole.start()]);
                self.call_end = whole.end();
                pos = whole.end();
            }
        }
        // after the last sent call (all of it once one is broken); held back from a next call on (or what may
        // become one) while the output is still arriving
        let mut after = &tail[self.call_end.min(tail.len())..];
        if self.broken.is_none() && !fin {
            after = match after.find("<tool_call>") {
                Some(j) => &after[..j],
                None => &after[..after.len() - partial(after, "<tool_call>")],
            };
        }
        let src = format!("{head}{}{after}", self.between);
        out.extend(delta("content", &mut self.content, py::strip(&src).to_string())?);
        if !new_calls.is_empty() {
            out.push(json!({"tool_calls": new_calls}));
        }
        Ok(out)
    }
}

pub(crate) fn delta(key: &str, sent: &mut String, target: String) -> Result<Option<Value>, String> {
    if target.starts_with(sent.as_str()) {
        if target.len() <= sent.len() {
            return Ok(None);
        }
        let d = target[sent.len()..].to_string();
        *sent = target;
        return Ok(Some(json!({key: d})));
    }
    if target.chars().count() <= sent.chars().count() {
        return Ok(None);
    }
    // cannot happen for monotone targets; never resend, never drop silently
    Err(format!("AssertionError: stream {key} diverged"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stops(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn find_stop_earliest_completed_match() {
        assert_eq!(find_stop("abc", &stops(&["bc", "abc"]), 0), Some(0));
        assert_eq!(find_stop("abcd", &stops(&["abcd", "bc"]), 0), Some(1));
        assert_eq!(find_stop("abc", &stops(&["zz"]), 0), None);
    }

    #[test]
    fn tool_calls_need_declared_tools_and_complete_markup() {
        let tools = json!([{"type": "function", "function": {"name": "ls", "parameters": {"properties": {}}}}]);
        let call = "<tool_call>\n<function=ls>\n</function>\n</tool_call>";
        assert_eq!(parse_output(Dialect::Qwen, call, false, Some(&tools), true).calls.len(), 1);
        assert!(parse_output(Dialect::Qwen, call, false, None, true).calls.is_empty()); // no tools / tool_choice none
        let other = call.replace("=ls", "=rm");
        assert!(parse_output(Dialect::Qwen, &other, false, Some(&tools), true).calls.is_empty()); // undeclared
        let cut = "<tool_call>\n<function=ls>\n<parameter=a>\nx";
        assert!(parse_output(Dialect::Qwen, cut, false, Some(&tools), true).calls.is_empty()); // incomplete at the stop token
        let p = parse_output(Dialect::Qwen, &format!("{call} after"), false, Some(&tools), true);
        assert_eq!(p.content, "after"); // text after a call is kept
    }
}
