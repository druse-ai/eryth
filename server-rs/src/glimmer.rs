//! Muse Glimmer's chat output: messages addressed to recipients, parsed into OpenAI fields.
//!
//! The generation prompt ends with `<|start|>assistant`. The model then writes one or more messages, each
//! ` to=RECIPIENT<|message|>BODY` ended by `<|eom|>` (more follow, each starting `<|start|>assistant`) or by the end
//! of the turn (`<|eot|>`, a stop token, so not in the text). The recipient says what the body is:
//! - `self`: private reasoning -> `reasoning_content`;
//! - `commentary` (an update before or between tool calls) and `user` (the answer) -> `content`;
//! - a tool the request declared (`NAME`, or `NAMESPACE.NAME` for a namespace's function) -> a tool call, the body
//!   `<atem:function_calls>\n<atem:invoke name="NAME">\n<atem:parameter name="K">V</atem:parameter>\n...
//!   </atem:invoke>\n</atem:function_calls>`, one call per message;
//! - anything else -> `content`.
//!
//! The model sometimes ends a user or commentary message with the call instead of addressing the tool, and sometimes
//! writes a function's name as its own namespace (`read.read`). Both are tool calls too: one or more complete blocks
//! that end a message (each starting a line, outside a code fence, nothing but white space after them), and `NAME.NAME`
//! when `NAME` is declared and `NAME.NAME` is not. A block with text after it or an undeclared tool stays content.
//!
//! Several reasoning messages are joined with a blank line, and so are several content messages. Parameter values
//! are strings unless the tool's schema says otherwise (chat::convert, as for Qwen4). The template escapes `<|` in
//! values as `< |` (and `<image>`/`<video>` as `< image>`/`< video>`) and HTML-escapes attribute values; both are
//! undone. A tool message that does not parse, names another tool than its recipient, or was cut off by max_tokens,
//! is content (its body as text). Text that is not inside a message (no `<|message|>`) is content when the output
//! ends, unless it is only the start of a header (` to=us`, cut off).

use crate::chat::{self, convert, Deltas, ParamTypes, Parsed, StreamParser};
use crate::py;
use regex::Regex;
use serde_json::{json, Map, Value};
use std::sync::OnceLock;

const START: &str = "<|start|>";
const MESSAGE: &str = "<|message|>";
const EOM: &str = "<|eom|>";
const EOT: &str = "<|eot|>";
const OPEN: &str = "<atem:function_calls>";
const CLOSE: &str = "</atem:function_calls>";

/// One message of the output, as far as it is known.
#[derive(Debug, PartialEq)]
pub enum Item {
    Reasoning(String),
    Content(String),
    Call(String, Value),
    /// a tool message still arriving (or a header): nothing to send yet
    Pending,
}

/// The tools a request declares, by the name the model addresses: plain functions by name, a namespace's functions
/// as `NAMESPACE.NAME` (the template's recipients), each with its parameters' schema types.
pub fn tool_types(tools: Option<&Value>) -> ParamTypes {
    let mut types = ParamTypes::new();
    let Some(Value::Array(tools)) = tools else { return types };
    let func = |t: &Value| -> Option<Map<String, Value>> {
        let t = t.as_object()?;
        match t.get("function") {
            Some(Value::Object(f)) => Some(f.clone()),
            Some(_) => None,
            None => Some(t.clone()),
        }
    };
    for t in tools {
        if t.get("type") == Some(&json!("namespace")) {
            let Some(Value::String(ns)) = t.get("name") else { continue };
            for m in t.get("tools").and_then(|m| m.as_array()).into_iter().flatten() {
                if let Some(f) = func(m) {
                    if let Some(Value::String(name)) = f.get("name") {
                        types.insert(format!("{ns}.{name}"), chat::prop_types(&f));
                    }
                }
            }
        } else if let Some(f) = func(t) {
            if let Some(Value::String(name)) = f.get("name") {
                types.insert(name.clone(), chat::prop_types(&f));
            }
        }
    }
    types
}

struct Patterns {
    block: Regex,
    first: Regex,
    name: Regex,
    param: Regex,
}

fn patterns() -> &'static Patterns {
    static P: OnceLock<Patterns> = OnceLock::new();
    P.get_or_init(|| Patterns {
        block: Regex::new(
            r#"(?s)\A[\s\x1c-\x1f]*<atem:function_calls>[\s\x1c-\x1f]*<atem:invoke name="([^"]*)">(.*?)</atem:invoke>[\s\x1c-\x1f]*(?:</atem:function_calls>[\s\x1c-\x1f]*)?\z"#,
        )
        .unwrap(),
        first: Regex::new(
            r#"(?s)\A[\s\x1c-\x1f]*<atem:function_calls>[\s\x1c-\x1f]*<atem:invoke name="([^"]*)">(.*?)</atem:invoke>[\s\x1c-\x1f]*</atem:function_calls>"#,
        )
        .unwrap(),
        name: Regex::new(r#"\A<atem:function_calls>[\s\x1c-\x1f]*<atem:invoke name="([^"]*)""#).unwrap(),
        param: Regex::new(r#"(?s)<atem:parameter name="([^"]*)">(.*?)</atem:parameter>"#).unwrap(),
    })
}

/// The template's esc_attr undone (`&amp;` last, as it was escaped first).
fn unescape_attr(s: &str) -> String {
    s.replace("&quot;", "\"").replace("&#39;", "'").replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")
}

/// The template's esc undone for a parameter value.
fn unescape_value(s: &str) -> String {
    s.replace("< |", "<|").replace("< image>", "<image>").replace("< video>", "<video>")
}

/// The declared tool a name means: itself, or `NAME` for an undeclared `NAME.NAME`.
fn declared<'a>(name: &'a str, types: &ParamTypes) -> Option<&'a str> {
    if types.contains_key(name) {
        return Some(name);
    }
    let half = &name[..name.find('.')?];
    (types.contains_key(half) && name[half.len() + 1..] == *half).then_some(half)
}

/// A tool message's body -> (name, arguments), or None (then the body is content). The invoke must name the
/// message's recipient (a declared tool), and hold nothing but parameters.
fn parse_call(body: &str, recipient: &str, types: &ParamTypes) -> Option<(String, Value)> {
    let m = patterns().block.captures(body)?;
    invoke(&m[1], &m[2], types).filter(|(name, _)| name == recipient)
}

/// The name attribute and the body of an invoke -> (declared tool, arguments)
fn invoke(name: &str, params: &str, types: &ParamTypes) -> Option<(String, Value)> {
    let p = patterns();
    let name = declared(&unescape_attr(name), types)?.to_string();
    let ptypes = types.get(&name)?;
    if !py::strip(&p.param.replace_all(params, "")).is_empty() {
        return None; // text in the invoke that is not a parameter
    }
    let mut args = Map::new();
    for pm in p.param.captures_iter(params) {
        let k = unescape_attr(&pm[1]);
        let v = convert(&unescape_value(&pm[2]), ptypes.get(&k).unwrap_or(&Value::Null));
        args.insert(k, v);
    }
    Some((name, Value::Object(args)))
}

/// Offsets in a message's body where a call block may start: `<atem:function_calls>` first on its line and outside a
/// code fence.
fn block_starts(body: &str) -> Vec<usize> {
    let (mut out, mut at, mut fenced) = (vec![], 0, false);
    for line in body.split_inclusive('\n') {
        let l = line.trim_start_matches(py::is_space);
        if l.starts_with("```") {
            fenced = !fenced;
        } else if !fenced && l.starts_with(OPEN) {
            out.push(at + line.len() - l.len());
        }
        at += line.len();
    }
    out
}

/// The complete blocks at the start of `s` that are calls of declared tools, and what follows them.
fn blocks<'a>(mut s: &'a str, types: &ParamTypes) -> (Vec<(String, Value)>, &'a str) {
    let mut calls = vec![];
    while let Some(m) = patterns().first.captures(s) {
        let Some(c) = invoke(&m[1], &m[2], types) else { break };
        calls.push(c);
        s = &s[m[0].len()..];
    }
    (calls, s.trim_start_matches(py::is_space))
}

fn trimmed(s: &str) -> usize {
    s.trim_end_matches(py::is_space).len()
}

/// A complete message to the user: the text before the calls that end it, and those calls.
fn trailing_calls(body: &str, types: &ParamTypes) -> Option<(usize, Vec<(String, Value)>)> {
    block_starts(body).into_iter().find_map(|i| {
        let (calls, rest) = blocks(&body[i..], types);
        (rest.is_empty() && !calls.is_empty()).then(|| (trimmed(&body[..i]), calls))
    })
}

/// Bytes of an unfinished message to the user that are text whatever follows: up to a block that may still turn out to
/// be a trailing call, or the white space and the part of a tag that may begin one.
fn settled(body: &str, types: &ParamTypes) -> usize {
    for i in block_starts(body) {
        let (_, rest) = blocks(&body[i..], types);
        let open = rest.starts_with(OPEN)
            && !rest.contains(CLOSE)
            && patterns().name.captures(rest).is_none_or(|m| declared(&unescape_attr(&m[1]), types).is_some());
        if open || OPEN.starts_with(rest) {
            return trimmed(&body[..i]);
        }
    }
    trimmed(&body[..body.len() - chat::partial(body, OPEN).max(held(body))])
}

/// The first of `tags` in `s`: (offset, tag).
fn first_of<'a>(s: &str, tags: &[&'a str]) -> Option<(usize, &'a str)> {
    tags.iter().filter_map(|t| s.find(t).map(|i| (i, *t))).min_by_key(|&(i, _)| i)
}

/// The recipient in a header (`[assistant] to=NAME ...`), or "" when it names none.
fn recipient(header: &str) -> &str {
    let h = header.trim_start_matches(py::is_space);
    let h = h.strip_prefix("assistant").unwrap_or(h);
    h.split(py::is_space).find_map(|w| w.strip_prefix("to=")).unwrap_or("")
}

/// Text that may still become a header: `assistant` and/or `to=NAME`, cut off.
fn header_start(s: &str) -> bool {
    let s = s.trim_start_matches(py::is_space);
    if s.is_empty() || "assistant".starts_with(s) {
        return true;
    }
    let s = s.strip_prefix("assistant").unwrap_or(s).trim_start_matches(py::is_space);
    "to=".starts_with(s) || s.strip_prefix("to=").is_some_and(|r| !r.contains(py::is_space))
}

/// Byte length of the longest suffix of `s` that may still become a message end.
fn held(s: &str) -> usize {
    [EOM, EOT, START, "<|end_of_text|>"].iter().map(|t| chat::partial(s, t)).max().unwrap_or(0)
}

/// The output so far -> its messages. `fin`: the output is complete; `finished`: it ended on a stop token or stop
/// string (so its last message is complete too). Before the end, text that may still become a tag is held back and
/// a tool message is Pending until it ends, so the items of a longer text extend those of a shorter one.
pub fn items(text: &str, types: &ParamTypes, tools_on: bool, fin: bool, finished: bool) -> Vec<Item> {
    let mut out = vec![];
    let mut pos = 0;
    while pos < text.len() {
        if text[pos..].starts_with(START) {
            pos += START.len();
        }
        let rest = &text[pos..];
        if rest.is_empty() {
            break;
        }
        match first_of(rest, &[MESSAGE, EOM, EOT, START]) {
            Some((i, MESSAGE)) => {
                let header = &rest[..i];
                let b0 = i + MESSAGE.len();
                let (body, ended) = match first_of(&rest[b0..], &[EOM, EOT, START]) {
                    Some((j, tag)) => {
                        pos += b0 + j + if tag == START { 0 } else { tag.len() };
                        (&rest[b0..b0 + j], true)
                    }
                    None => {
                        pos = text.len();
                        let b = &rest[b0..];
                        (b, false)
                    }
                };
                let complete = ended || (fin && finished);
                let sure = if ended || fin { body } else { &body[..body.len() - held(body)] };
                let to = recipient(header);
                let tool = if tools_on { declared(to, types) } else { None };
                out.push(match (to, tool) {
                    ("self", _) => Item::Reasoning(sure.into()),
                    (_, Some(to)) => {
                        if complete {
                            match parse_call(body, to, types) {
                                Some((name, args)) => Item::Call(name, args),
                                None => Item::Content(body.into()),
                            }
                        } else if fin {
                            Item::Content(body.into()) // cut off by max_tokens
                        } else {
                            Item::Pending
                        }
                    }
                    _ if !tools_on || (fin && !complete) => Item::Content(sure.into()),
                    _ if !complete => Item::Content(body[..settled(body, types)].into()),
                    _ => match trailing_calls(body, types) {
                        Some((n, calls)) => {
                            out.push(Item::Content(body[..n].into()));
                            out.extend(calls.into_iter().map(|(name, args)| Item::Call(name, args)));
                            continue;
                        }
                        None => Item::Content(body.into()),
                    },
                });
            }
            Some((i, tag)) => {
                // a message end before any header: text outside a message
                if !py::strip(&rest[..i]).is_empty() {
                    out.push(Item::Content(rest[..i].into()));
                }
                pos += i + if tag == START { 0 } else { tag.len() };
            }
            None => {
                // no header end (yet)
                out.push(if !fin {
                    Item::Pending
                } else if header_start(rest) {
                    break;
                } else {
                    Item::Content(rest.into())
                });
                break;
            }
        }
    }
    out
}

/// (reasoning, content, calls) of the items: the texts joined with a blank line, empty ones left out.
fn collect(items: Vec<Item>) -> (String, String, Vec<(String, Value)>) {
    let (mut r, mut c, mut calls) = (vec![], vec![], vec![]);
    for it in items {
        match it {
            Item::Reasoning(s) if !s.is_empty() => r.push(s),
            Item::Content(s) if !s.is_empty() => c.push(s),
            Item::Call(n, a) => calls.push((n, a)),
            _ => {}
        }
    }
    (r.join("\n\n"), c.join("\n\n"), calls)
}

fn openai_call(name: String, args: &Value) -> Value {
    json!({"id": format!("call_{}", chat::random_hex(12)), "type": "function",
           "function": {"name": name, "arguments": py::dumps(args)}})
}

/// Generated text (stop token removed) -> reasoning, content and tool calls. `tools`: the request's tools (none,
/// or tool_choice "none": no message is a tool call). `finished`: the reply ended on a stop token or stop string.
pub fn parse_output(text: &str, tools: Option<&Value>, finished: bool) -> Parsed {
    let tools_on = tools.map(py::truthy).unwrap_or(false);
    let (reasoning, content, calls) = collect(items(text, &tool_types(tools), tools_on, true, finished));
    Parsed { reasoning: Some(reasoning), content, calls: calls.into_iter().map(|(n, a)| openai_call(n, &a)).collect() }
}

/// StreamParser's step for Glimmer: the deltas from what was sent to what `text` (stop strings held back already)
/// gives. Each tool call goes out once its message has ended.
pub fn emit(p: &mut StreamParser, text: &str, fin: bool, finished: bool) -> Result<Deltas, String> {
    let (reasoning, content, calls) = collect(items(text, &p.types, p.tools_on, fin, finished));
    let mut out = vec![];
    out.extend(chat::delta("reasoning_content", &mut p.reasoning, reasoning)?);
    out.extend(chat::delta("content", &mut p.content, content)?);
    if calls.len() < p.calls.len() {
        return Err("AssertionError: stream tool_calls diverged".into());
    }
    let mut new_calls = vec![];
    for (name, args) in calls.into_iter().skip(p.calls.len()) {
        let call = openai_call(name, &args);
        let mut indexed = Map::new();
        indexed.insert("index".into(), json!(p.calls.len()));
        indexed.extend(call.as_object().unwrap().clone());
        new_calls.push(Value::Object(indexed));
        p.calls.push(call);
    }
    if !new_calls.is_empty() {
        out.push(json!({"tool_calls": new_calls}));
    }
    Ok(out)
}

/// chat_template_kwargs plus the OpenAI-style top-level reasoning_effort. The template knows low, medium, high and
/// xhigh; OpenAI's "none" and "minimal" map to "low" (Glimmer always reasons).
pub fn template_kwargs(kw: &mut Map<String, Value>, effort: Option<&Value>) {
    if let Some(eff) = effort.filter(|e| !e.is_null()) {
        if !kw.contains_key("reasoning_effort") {
            let mapped = match eff.as_str() {
                Some("none") | Some("minimal") => json!("low"),
                _ => eff.clone(),
            };
            kw.insert("reasoning_effort".into(), mapped);
        }
    }
}

#[cfg(test)]
#[path = "glimmer_tests.rs"]
mod tests;
