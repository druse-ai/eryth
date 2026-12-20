use super::*;
use crate::chat::{build_env, Dialect};
use std::sync::{Arc, Mutex};

fn tools() -> Value {
    json!([
        {"type": "function", "function": {"name": "read_file", "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}, "start_line": {"type": "integer"}, "ratio": {"type": "number"},
            "all": {"type": "boolean"}, "ops": {"type": "array"}, "opts": {"type": "object"}}}}},
        {"type": "function", "function": {"name": "rollback", "parameters": {"type": "object", "properties": {}}}},
        {"type": "namespace", "name": "git", "tools": [
            {"type": "function", "function": {"name": "log", "parameters": {"type": "object",
                "properties": {"n": {"type": "integer"}}}}},
            {"name": "status"}]},
    ])
}

fn call_msg(name: &str, params: &[(&str, &str)]) -> String {
    let mut s = format!("<atem:function_calls>\n<atem:invoke name=\"{name}\">\n");
    for (k, v) in params {
        s += &format!("<atem:parameter name=\"{k}\">{v}</atem:parameter>\n");
    }
    s + "</atem:invoke>\n</atem:function_calls>"
}

fn args(c: &Value) -> Value {
    serde_json::from_str(c["function"]["arguments"].as_str().unwrap()).unwrap()
}

fn names(p: &Parsed) -> Vec<String> {
    p.calls.iter().map(|c| c["function"]["name"].as_str().unwrap().to_string()).collect()
}

/// Feeds `text` in pieces of `step` characters and adds up the deltas: (reasoning, content, calls without ids).
fn stream(text: &str, step: usize, tools: Option<&Value>, finished: bool) -> (String, String, Vec<Value>) {
    let mut p = StreamParser::new(Dialect::Glimmer, false, tools, None);
    let (mut r, mut c, mut calls) = (String::new(), String::new(), vec![]);
    let chars: Vec<char> = text.chars().collect();
    let mut add = |ds: Deltas| {
        for d in ds {
            if let Some(s) = d.get("reasoning_content") {
                r += s.as_str().unwrap();
            }
            if let Some(s) = d.get("content") {
                c += s.as_str().unwrap();
            }
            for tc in d.get("tool_calls").and_then(|v| v.as_array()).into_iter().flatten() {
                assert_eq!(tc["index"], json!(calls.len()));
                calls.push(tc["function"].clone());
            }
        }
    };
    for piece in chars.chunks(step) {
        add(p.feed(&piece.iter().collect::<String>()).unwrap());
    }
    add(p.finish(finished).unwrap());
    (r, c, calls)
}

/// The stream adds up to parse_output for every piece size.
fn check_stream(text: &str, tools: Option<&Value>, finished: bool) -> Parsed {
    let p = parse_output(text, tools, finished);
    for step in [1, 2, 3, 5, 7, 11, 64] {
        let (r, c, calls) = stream(text, step, tools, finished);
        assert_eq!(Some(r), p.reasoning, "step {step}");
        assert_eq!(c, p.content, "step {step}");
        let want: Vec<Value> = p.calls.iter().map(|x| x["function"].clone()).collect();
        assert_eq!(calls, want, "step {step}");
    }
    p
}

#[test]
fn reasoning_then_answer() {
    let t = " to=self<|message|>Short thought.<|eom|><|start|>assistant to=user<|message|>The answer is 4.";
    let p = check_stream(t, None, true);
    assert_eq!(p.reasoning.as_deref(), Some("Short thought."));
    assert_eq!(p.content, "The answer is 4.");
    assert!(p.calls.is_empty());
}

#[test]
fn commentary_then_parallel_typed_calls() {
    let tl = tools();
    let c1 = call_msg(
        "read_file",
        &[("path", "123"), ("start_line", "10"), ("ratio", "0.5"), ("all", "true"), ("ops", r#"[{"a": 1}]"#)],
    );
    let c2 = call_msg("git.log", &[("n", "3")]);
    let t = format!(
        " to=self<|message|>Plan.<|eom|><|start|>assistant to=commentary<|message|>Let me look.<|eom|>\
         <|start|>assistant to=read_file<|message|>{c1}<|eom|><|start|>assistant to=git.log<|message|>{c2}"
    );
    let p = check_stream(&t, Some(&tl), true);
    assert_eq!(p.reasoning.as_deref(), Some("Plan."));
    assert_eq!(p.content, "Let me look.");
    assert_eq!(names(&p), ["read_file", "git.log"]);
    assert_eq!(
        args(&p.calls[0]),
        json!({"path": "123", "start_line": 10, "ratio": 0.5, "all": true, "ops": [{"a": 1}]})
    );
    assert_eq!(args(&p.calls[1]), json!({"n": 3}));
    assert!(p.calls.iter().all(|c| c["id"].as_str().unwrap().starts_with("call_") && c["type"] == "function"));
    assert_ne!(p.calls[0]["id"], p.calls[1]["id"]);
}

#[test]
fn values_and_names_are_unescaped() {
    let tl = json!([{"type": "function", "function": {"name": "w", "parameters": {"properties": {
        "a&b": {"type": "string"}, "text": {"type": "string"}}}}}]);
    let body = call_msg("w", &[("a&amp;b", "x"), ("text", "  f < |> g\n< image> 'q' \"r\" &amp;  ")]);
    let p = check_stream(&format!(" to=w<|message|>{body}"), Some(&tl), true);
    // values keep their spaces; only the template's esc is undone (not HTML escapes)
    assert_eq!(args(&p.calls[0]), json!({"a&b": "x", "text": "  f <|> g\n<image> 'q' \"r\" &amp;  "}));
}

#[test]
fn no_params_and_untyped_params() {
    let tl = tools();
    let p = check_stream(&format!(" to=rollback<|message|>{}", call_msg("rollback", &[])), Some(&tl), true);
    assert_eq!(p.calls[0]["function"], json!({"name": "rollback", "arguments": "{}"}));
    // a parameter the schema does not list: JSON if it parses, else a string
    let body = call_msg("git.status", &[("v", "2"), ("w", "two")]);
    let p = check_stream(&format!(" to=git.status<|message|>{body}"), Some(&tl), true);
    assert_eq!(args(&p.calls[0]), json!({"v": 2, "w": "two"}));
}

#[test]
fn calls_need_declared_tools_and_complete_markup() {
    let tl = tools();
    let ok = format!(" to=rollback<|message|>{}", call_msg("rollback", &[]));
    assert_eq!(check_stream(&ok, Some(&tl), true).calls.len(), 1);
    // no tools (or tool_choice none): the body is content
    let p = check_stream(&ok, None, true);
    assert!(p.calls.is_empty());
    assert_eq!(p.content, call_msg("rollback", &[]));
    // undeclared tool
    let other = format!(" to=rm<|message|>{}", call_msg("rm", &[]));
    assert!(check_stream(&other, Some(&tl), true).calls.is_empty());
    // the invoke names another tool than the recipient
    let wrong = format!(" to=rollback<|message|>{}", call_msg("read_file", &[]));
    assert!(check_stream(&wrong, Some(&tl), true).calls.is_empty());
    // text in the invoke that is not a parameter
    let junk = " to=rollback<|message|><atem:function_calls>\n<atem:invoke name=\"rollback\">\nhi\n</atem:invoke>";
    let p = check_stream(junk, Some(&tl), true);
    assert!(p.calls.is_empty());
    assert!(p.content.contains("hi"));
    // the closing </atem:function_calls> may be missing
    let open = " to=rollback<|message|><atem:function_calls>\n<atem:invoke name=\"rollback\">\n</atem:invoke>";
    assert_eq!(check_stream(open, Some(&tl), true).calls.len(), 1);
}

#[test]
fn calls_that_end_a_message_to_the_user() {
    let tl = tools();
    let c = call_msg("read_file", &[("path", "a.txt")]);
    for to in ["user", "commentary", "tool"] {
        let p = check_stream(&format!(" to={to}<|message|>Reading a.txt.\n\n{c}"), Some(&tl), true);
        assert_eq!((p.content.as_str(), names(&p)), ("Reading a.txt.", vec!["read_file".to_string()]), "{to}");
        assert_eq!(args(&p.calls[0]), json!({"path": "a.txt"}));
    }
    // reasoning first, white space after the block, and a second call after it
    let two = format!(
        " to=self<|message|>Plan.<|eom|><|start|>assistant to=user<|message|>Both.\n{c}\n\n{}\n",
        call_msg("git.log", &[("n", "3")])
    );
    let p = check_stream(&two, Some(&tl), true);
    assert_eq!((p.reasoning.as_deref(), p.content.as_str()), (Some("Plan."), "Both."));
    assert_eq!(names(&p), ["read_file", "git.log"]);
    // nothing but the call
    let p = check_stream(&format!(" to=user<|message|>{c}"), Some(&tl), true);
    assert_eq!((p.content.as_str(), p.calls.len()), ("", 1));
}

#[test]
fn blocks_that_stay_text() {
    let tl = tools();
    let c = call_msg("read_file", &[("path", "a.txt")]);
    let stays = [
        format!("Write this:\n{c}\nand the file is read."),          // text after it
        format!("Write this:\n```\n{c}\n```"),                       // in a code fence
        format!("Write this:\n```\n{c}"),                            // in a fence left open
        format!("Write {c}"),                                         // not at the start of a line
        format!("Trying.\n{}", call_msg("rm", &[("path", "a.txt")])), // undeclared tool
        format!("Trying.\n{}", call_msg("rm.rm", &[])),
        format!("Trying.\n{}", &c[..c.len() - 5]),                    // not complete
        format!("Trying.\n{}", c.replace("<atem:parameter", "hi <atem:parameter")),
        "Trailing space stays. \n\n".to_string(),
    ];
    for body in &stays {
        let p = check_stream(&format!(" to=user<|message|>{body}"), Some(&tl), true);
        assert!(p.calls.is_empty(), "{body}");
        assert_eq!(&p.content, body);
    }
    let body = format!("Reading.\n{c}");
    for (tools, finished) in [(None, true), (Some(&tl), false)] {
        // no tools in the request; cut off by max_tokens
        let p = check_stream(&format!(" to=user<|message|>{body}"), tools, finished);
        assert_eq!((p.calls.len(), &p.content), (0, &body));
    }
    // in the reasoning
    let p = check_stream(&format!(" to=self<|message|>{body}<|eom|>"), Some(&tl), true);
    assert_eq!((p.calls.len(), p.reasoning.as_ref()), (0, Some(&body)));
}

#[test]
fn doubled_names() {
    let tl = tools();
    let c = call_msg("read_file.read_file", &[("path", "a.txt")]);
    for t in [format!(" to=read_file.read_file<|message|>{c}"), format!(" to=user<|message|>Reading.\n\n{c}")] {
        assert_eq!(names(&check_stream(&t, Some(&tl), true)), ["read_file"], "{t}");
    }
    // only a doubled name, and only of a plain function
    for n in ["read_file.rollback", "x.read_file", "git.git", "read_file.read_file.read_file"] {
        let p = check_stream(&format!(" to={n}<|message|>{}", call_msg(n, &[])), Some(&tl), true);
        assert!(p.calls.is_empty(), "{n}");
    }
    // a declared NAME.NAME is itself
    let ns = json!([{"type": "function", "function": {"name": "read"}},
                    {"type": "namespace", "name": "read", "tools": [{"name": "read"}]}]);
    let t = format!(" to=read.read<|message|>{}", call_msg("read.read", &[]));
    assert_eq!(names(&check_stream(&t, Some(&ns), true)), ["read.read"]);
}

#[test]
fn stream_never_sends_the_tags_of_a_trailing_call() {
    let tl = tools();
    let mut p = StreamParser::new(Dialect::Glimmer, false, Some(&tl), None);
    let d = p.feed(" to=user<|message|>Reading a.txt.\n\n<atem:func").unwrap();
    assert_eq!(d, vec![json!({"content": "Reading a.txt."})]);
    let d = p.feed("tion_calls>\n<atem:invoke name=\"read_file.read_file\">\n</atem:invoke>\n</atem:function_calls>").unwrap();
    assert!(d.is_empty(), "{d:?}");
    let d = p.finish(true).unwrap();
    assert_eq!(d.len(), 1);
    assert_eq!(d[0]["tool_calls"][0]["function"]["name"], "read_file");
}

#[test]
fn truncated_output_degrades() {
    let tl = tools();
    let c = call_msg("read_file", &[("path", "a.txt")]);
    // a call cut off by max_tokens is content, earlier messages stay
    let cut = format!(" to=self<|message|>Plan.<|eom|><|start|>assistant to=read_file<|message|>{}", &c[..50]);
    let p = check_stream(&cut, Some(&tl), false);
    assert_eq!((p.reasoning.as_deref(), p.content.as_str()), (Some("Plan."), &c[..50]));
    assert!(p.calls.is_empty());
    // a complete call body that the stop token did not end is still cut off
    let p = check_stream(&format!(" to=read_file<|message|>{c}"), Some(&tl), false);
    assert!(p.calls.is_empty());
    // reasoning cut off mid-message
    let p = check_stream(" to=self<|message|>Still thinking", Some(&tl), false);
    assert_eq!((p.reasoning.as_deref(), p.content.as_str()), (Some("Still thinking"), ""));
    // cut off inside a header: nothing
    for t in [" to=us", " to", "", " to=self<|message|>A<|eom|><|start|>assis"] {
        let p = check_stream(t, Some(&tl), false);
        assert_eq!(p.content, "", "{t:?}");
        assert!(p.calls.is_empty());
    }
    // a partial tag at the end of a cut-off message is text
    let p = check_stream(" to=user<|message|>a <|eo", None, false);
    assert_eq!(p.content, "a <|eo");
}

#[test]
fn text_outside_messages_is_content() {
    // no header at all: the text is the answer
    let p = check_stream("Hello there.", None, true);
    assert_eq!(p.content, "Hello there.");
    // a header with no recipient, an unknown recipient, and stray whitespace between messages
    let t = "<|message|>One.<|eom|>\n<|start|>assistant to=all<|message|>Two.<|eom|><|start|>assistant to=user<|message|>Three.";
    let p = check_stream(t, None, true);
    assert_eq!(p.content, "One.\n\nTwo.\n\nThree.");
    // a message ended by the next <|start|> without <|eom|>
    let t = " to=self<|message|>R<|start|>assistant to=user<|message|>A";
    let p = check_stream(t, None, true);
    assert_eq!((p.reasoning.as_deref(), p.content.as_str()), (Some("R"), "A"));
}

#[test]
fn reasoning_messages_join() {
    let t =
        " to=self<|message|>A<|eom|><|start|>assistant to=self<|message|><|eom|><|start|>assistant to=self<|message|>B";
    let p = check_stream(t, None, true);
    assert_eq!(p.reasoning.as_deref(), Some("A\n\nB"));
}

#[test]
fn stream_holds_tool_calls_and_tags_back() {
    let tl = tools();
    let mut p = StreamParser::new(Dialect::Glimmer, false, Some(&tl), None);
    let d = p.feed(" to=commentary<|message|>Look<|e").unwrap();
    assert_eq!(d, vec![json!({"content": "Look"})]);
    let d = p.feed("om|><|start|>assistant to=rollback<|message|><atem:function_calls>\n").unwrap();
    assert!(d.is_empty(), "{d:?}");
    let d = p.feed("<atem:invoke name=\"rollback\">\n</atem:invoke>\n</atem:function_calls><|eom|>").unwrap();
    assert_eq!(d.len(), 1);
    assert_eq!(d[0]["tool_calls"][0]["function"]["name"], "rollback");
    assert!(p.finish(true).unwrap().is_empty());
}

#[test]
fn stop_strings_cut_glimmer_output() {
    let mut p = StreamParser::new(Dialect::Glimmer, false, None, Some(&json!(["END"])));
    let mut c = String::new();
    for piece in [" to=user<|message|>ab", "cE", "ND tail"] {
        for d in p.feed(piece).unwrap() {
            c += d["content"].as_str().unwrap_or("");
        }
    }
    assert!(p.stopped);
    for d in p.finish(true).unwrap() {
        c += d["content"].as_str().unwrap_or("");
    }
    assert_eq!(c, "abc");
}

#[test]
fn kwargs_and_dialect() {
    let mut kw = Map::new();
    template_kwargs(&mut kw, Some(&json!("minimal")));
    assert_eq!(kw["reasoning_effort"], "low");
    let mut kw = Map::new();
    template_kwargs(&mut kw, Some(&json!("medium")));
    assert_eq!(kw["reasoning_effort"], "medium");
    let mut kw = json!({"reasoning_effort": "xhigh"}).as_object().unwrap().clone();
    template_kwargs(&mut kw, Some(&json!("low")));
    assert_eq!(kw["reasoning_effort"], "xhigh");
    let cfg = |t: &str| json!({"model_type": t}).as_object().unwrap().clone();
    assert_eq!(Dialect::detect(Some(&cfg("muse_glimmer")), ""), Dialect::Glimmer);
    assert_eq!(Dialect::detect(Some(&cfg("qwen4_moe")), "<atem:function_calls>"), Dialect::Qwen);
    assert_eq!(Dialect::detect(None, "x <atem:function_calls> y"), Dialect::Glimmer);
    assert_eq!(Dialect::detect(None, "<tool_call>"), Dialect::Qwen);
}

fn render(src: &str, ctx: Value) -> Result<String, String> {
    let raised = Arc::new(Mutex::new(None));
    let env = build_env(src, raised.clone()).unwrap();
    let t = env.get_template("chat_template.jinja").unwrap();
    t.render(minijinja::Value::from(minijinja::value::Serde(&ctx)))
        .map_err(|e| raised.lock().unwrap().take().unwrap_or(e.to_string()))
}

/// The constructs Glimmer's template uses, with what Jinja2 renders for them (the full template is checked against
/// transformers by server/tests/test_glimmer.py).
#[test]
fn template_constructs() {
    let src = r#"{%- set eff = eff | default('xhigh', true) -%}
{%- set m = {'low': 8, 'xhigh': 512} -%}
{%- if not (eff is string and eff in m) -%}{{- raise_exception('bad effort: ' ~ eff) -}}{%- endif -%}
{{- m[eff] }}|
{%- set ns = namespace(names=[], t=false, f=false) -%}
{%- for x in ['b', 'B', 'a', 'b'] -%}{%- set ns.names = ns.names + [x] -%}{%- endfor -%}
{{- ns.names | unique(case_sensitive=true) | sort(case_sensitive=true) | join(',') }}|
{%- for d in items -%}{%- set ns.t = ns.t or d.flag is not sameas false -%}{%- set ns.f = ns.f or d.flag is sameas false -%}{%- endfor -%}
{{- ns.t }},{{ ns.f }}|
{%- for k, v in args.items() -%}
{%- if v is boolean -%}{%- if v -%}true{%- else -%}false{%- endif -%}
{%- elif v is none -%}null
{%- elif v is mapping or (v is iterable and v is not string) -%}{{- v | tojson -}}
{%- else -%}{{- v | string -}}{%- endif -%};
{%- endfor -%}|
{{- args.get('missing', 'dflt') }}|{{- (args | tojson)[:-1] ~ ', "x": 1}' }}|
{%- generation %}
{%- set g = 'gen' -%}
{{- g -}}
{%- endgeneration %}|
{{- 'yes' if args is mapping and strftime_now('%Y') | length == 4 else 'no' }}"#;
    let ctx = json!({"items": [{"flag": true}, {"flag": false}, {}],
                     "args": {"s": "x y", "i": 3, "f": 1.0, "b": false, "n": null, "l": [1, "é"], "d": {"k": "v"}}});
    let want = r#"512|B,a,b|True,True|x y;3;1.0;false;null;[1, "é"];{"k": "v"};|dflt|{"s": "x y", "i": 3, "f": 1.0, "b": false, "n": null, "l": [1, "é"], "d": {"k": "v"}, "x": 1}|gen|yes"#;
    assert_eq!(render(src, ctx.clone()).unwrap(), want);
    let mut c = ctx.clone();
    c["eff"] = json!("low");
    assert_eq!(render(src, c).unwrap(), format!("8{}", &want[3..]));
    let mut c = ctx;
    c["eff"] = json!("max");
    assert_eq!(render(src, c).unwrap_err(), "bad effort: max");
}
