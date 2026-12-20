//! `eryth server --harness [--model DIR]`: the chat formatting over JSON lines on stdin/stdout, so server/tests
//! (test_template.py, test_parse.py, test_stream.py) run their Python case data against the Rust code.
//! One request per line: {"op": ..., ...}; one reply per line: the result, or {"error": msg, "kind": "TemplateError"
//! | "Error"}. The model files are loaded on the first op that needs them.

use crate::chat::{self, ChatFormat};
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::io::{BufRead, Write};
use std::path::Path;

fn template_err(e: chat::TemplateError) -> Value {
    json!({"error": e.0, "kind": "TemplateError"})
}

#[derive(Default)]
struct State {
    fmt: Option<ChatFormat>,
    decoders: HashMap<u64, chat::IncrementalDecoder>,
    parsers: HashMap<u64, chat::StreamParser>,
    next: u64,
}

fn deltas(p: &chat::StreamParser, d: Result<chat::Deltas, String>) -> Result<Value, String> {
    Ok(json!({"deltas": d?, "stopped": p.stopped}))
}

fn op(st: &mut State, model: &str, r: &Map<String, Value>) -> Result<Value, String> {
    let fmt = &mut st.fmt;
    let get = |k: &str| r.get(k).cloned().unwrap_or(Value::Null);
    // the ops that depend on the format take it from "dialect" ("qwen" or "glimmer"), else from the model if it is
    // loaded, else Qwen4
    let opn = r.get("op").and_then(|v| v.as_str()).unwrap_or("");
    let needs_model = matches!(opn, "render" | "encode" | "decode" | "info" | "dec_add" | "dec_flush");
    if needs_model && fmt.is_none() {
        *fmt = Some(ChatFormat::load(Path::new(model))?);
    }
    let dialect = match r.get("dialect").and_then(|v| v.as_str()) {
        Some("glimmer") => chat::Dialect::Glimmer,
        Some("qwen") => chat::Dialect::Qwen,
        Some(d) => return Err(format!("unknown dialect {d:?}")),
        None => fmt.as_ref().map(|f| f.dialect).unwrap_or(chat::Dialect::Qwen),
    };
    Ok(match opn {
        "render" => {
            let kw = get("kwargs").as_object().cloned().unwrap_or_default();
            let tools = get("tools");
            let agp = r.get("add_generation_prompt").and_then(|v| v.as_bool()).unwrap_or(true);
            match fmt.as_ref().unwrap().render(&get("messages"), Some(&tools), agp, &kw) {
                Ok(text) => json!({"text": text}),
                Err(e) => template_err(e),
            }
        }
        "encode" => json!({"ids": fmt.as_ref().unwrap().encode(get("text").as_str().unwrap_or(""))?}),
        "decode" => {
            let ids: Vec<u32> = serde_json::from_value(get("ids")).map_err(|e| e.to_string())?;
            json!({"text": fmt.as_ref().unwrap().decode(&ids)?})
        }
        "info" => {
            let f = fmt.as_ref().unwrap();
            let d = if f.dialect == chat::Dialect::Glimmer { "glimmer" } else { "qwen" };
            json!({"stop_ids": f.stop_ids, "im_end": f.im_end, "dialect": d})
        }
        "normalize" => match get("messages") {
            Value::Array(m) => {
                let mut images = vec![];
                let vision = r.get("vision") == Some(&Value::Bool(true));
                match chat::normalize_messages(&m, dialect, vision.then_some(&mut images)) {
                    Ok(m) => json!({"messages": m, "images": images}),
                    Err(e) => template_err(e),
                }
            }
            _ => return Err("messages must be a list".into()),
        },
        "template_kwargs" => {
            let body = get("body").as_object().cloned().unwrap_or_default();
            json!({"kwargs": chat::template_kwargs(&body, dialect)?})
        }
        "thinking_on" => {
            json!({"on": chat::thinking_on(&get("kwargs").as_object().cloned().unwrap_or_default(), dialect)})
        }
        "parse" => {
            let tools = get("tools");
            let p = chat::parse_output(
                dialect,
                get("text").as_str().unwrap_or(""),
                get("thinking").as_bool().unwrap_or(false),
                Some(&tools),
                r.get("finished").and_then(|v| v.as_bool()).unwrap_or(true),
            );
            json!({"reasoning": p.reasoning, "content": p.content, "calls": p.calls})
        }
        "dec_new" | "parser_new" => {
            st.next += 1;
            let h = st.next;
            if opn == "dec_new" {
                st.decoders.insert(h, Default::default());
            } else {
                let tools = get("tools");
                let stop = get("stop");
                st.parsers.insert(
                    h,
                    chat::StreamParser::new(
                        dialect,
                        get("thinking").as_bool().unwrap_or(false),
                        Some(&tools),
                        Some(&stop),
                    ),
                );
            }
            json!({"h": h})
        }
        "dec_add" | "dec_flush" => {
            let h = get("h").as_u64().unwrap_or(0);
            let d = st.decoders.get_mut(&h).ok_or("no such decoder")?;
            let f = fmt.as_ref().unwrap();
            let piece = if opn == "dec_add" {
                let ids: Vec<u32> = serde_json::from_value(get("ids")).map_err(|e| e.to_string())?;
                d.add(f, &ids)?
            } else {
                d.flush(f)?
            };
            json!({"piece": piece})
        }
        "parser_feed" | "parser_finish" => {
            let h = get("h").as_u64().unwrap_or(0);
            let p = st.parsers.get_mut(&h).ok_or("no such parser")?;
            let d = if opn == "parser_feed" {
                p.feed(get("piece").as_str().unwrap_or(""))
            } else {
                p.finish(get("finished").as_bool().unwrap_or(false))
            };
            deltas(p, d)?
        }
        "find_stop" => {
            // Python's str index semantics: start and the result in characters
            let text = get("text").as_str().unwrap_or("").to_string();
            let stops = chat::stop_list(Some(&get("stops")));
            let start = get("start").as_u64().unwrap_or(0) as usize;
            let bstart = text.char_indices().nth(start).map(|(i, _)| i).unwrap_or(text.len());
            let index = chat::find_stop(&text, &stops, bstart).map(|j| text[..j].chars().count() as i64).unwrap_or(-1);
            json!({"index": index})
        }
        other => return Err(format!("unknown op {other:?}")),
    })
}

pub fn run(model: &str) -> i32 {
    let mut st = State::default();
    let stdin = std::io::stdin();
    let mut out = std::io::stdout().lock();
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        if line.trim().is_empty() {
            continue;
        }
        let reply = match serde_json::from_str::<Value>(&line) {
            Ok(Value::Object(r)) => op(&mut st, model, &r).unwrap_or_else(|e| json!({"error": e, "kind": "Error"})),
            _ => json!({"error": "not a JSON object", "kind": "Error"}),
        };
        let _ = writeln!(out, "{reply}");
        let _ = out.flush();
    }
    0
}
