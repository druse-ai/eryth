use super::*;
use serde_json::json;

fn schema(props: Value) -> Value {
    json!({"type":"json_schema","json_schema":{"name":"review","strict":true,"schema":{
        "type":"object","required":props.as_object().unwrap().keys().collect::<Vec<_>>(),
        "properties":props, "additionalProperties":false}}})
}

fn accepts(g: &Grammar, data: &[u8]) -> bool {
    let mut parser = Parser::new(g);
    for &b in data {
        if parser.fixed(g).is_some_and(|forced| forced != b) || !parser.feed(g, &[b]) {
            return false;
        }
    }
    parser.done()
}

#[test]
fn review_answer_cannot_echo_the_schema() {
    let verdict = json!({"type":"string","enum":["pass","concerns","block"]});
    let fmt = schema(json!({"verdict":verdict,"findings":{"type":"array","items":{
        "type":"object", "additionalProperties":false,"required":["path","severity","kind","message"],
        "properties":{"path":{"anyOf":[{"type":"string"},{"type":"null"}]},"severity":verdict,
                      "kind":{"type":"string"},"message":{"type":"string"}}}}}));
    let g = Grammar::compile(&fmt).unwrap();
    assert!(!accepts(&g, fmt["json_schema"]["schema"].to_string().as_bytes()));
    assert!(!accepts(&g, br#"{"verdict":"pass","findings":[],"type":"object"}"#));
    assert!(!accepts(&g, br#"{"verdict":"maybe","findings":[]}"#));
    assert!(!accepts(&g, br#"{"verdict":"pass","findings":[{}]}"#));
    assert!(accepts(&g, br#"{"verdict":"pass","findings":[]}"#));
    for path in [json!("src/code.rs"), Value::Null] {
        let reply =
            json!({"verdict":"block","findings":[{"path":path,"severity":"concerns","kind":"test","message":"☃"}]});
        assert!(accepts(&g, reply.to_string().as_bytes()));
    }
}

#[test]
fn object_syntax_and_split_utf8() {
    let g = Grammar::compile(&json!({"type":"json_object"})).unwrap();
    for s in ["{}", r#"{"comparison":"a<b && c<<d"}"#, r#"{"a":[true,null,false,-0.25e+3,{},{"b":"你好\"\\\u003c"}]}"#]
    {
        assert!(accepts(&g, s.as_bytes()), "{s}");
    }
    for s in [
        "[]",
        "{}{}",
        "{\"a\":",
        "{\"\":1e}",
        "{\"a\":01}",
        "{\"a\":true,}",
        "{\"a\":[null,]}",
        r#"{"a":"\uD834"}"#,
        r#"{"a":"<|eot|>"}"#,
        "{\"a\":\"\n\"}",
    ] {
        assert!(!accepts(&g, s.as_bytes()), "{s}");
    }
    for bytes in [b"\xf0\x80\x80\x80".as_slice(), b"\xed\xa0\x80", b"\xc0\x80", b"\xf4\x90\x80\x80", b"\xf0"] {
        assert!(!accepts(&g, &[b"{\"a\":\"".as_slice(), bytes, b"\"}"].concat()));
    }
}

#[test]
fn failed_draft_does_not_consume_the_legal_continuation() {
    let g = Grammar::compile(&schema(json!({"tag":{"enum":["ok","okay","ok!"]},
        "items":{"type":"array","minItems":1,"maxItems":2,"items":{"type":["integer","null"]}}})))
    .unwrap();
    let mut p = Parser::new(&g);
    assert!(p.feed(&g, br#"{"tag":"ok"#));
    for suffix in [
        r#"ay","items":[1,"#,
        r#"","items":[2,3,4]}"#,
        r#"","items":[]}"#,
        r#"!","items":[1.0]}"#,
        r#"ay","items":[true]}"#,
        r#"x","items":[1]}"#,
    ] {
        let mut trial = p.clone();
        assert!(!trial.feed(&g, suffix.as_bytes()) || !trial.done());
    }
    assert!(p.feed(&g, br#"ay","items":[-1,null]}"#));
    assert!(p.done());
}

#[test]
fn schema_errors_and_unsupported_constraints_fail_closed() {
    for bad in [
        json!({"type":"integer","minimum":1}),
        json!({"type":"object","required":["k"]}),
        json!({"type":"array","maxItems":false}),
        json!({"type":"object","additionalProperties":1}),
        json!({"enum":[]}),
        json!({"type":"string","const":1}),
        json!({"type":"any"}),
        json!({"anyOf":[{"type":"null"},{"type":"string","pattern":"."}]}),
    ] {
        assert!(Grammar::compile(&schema(json!({"k":bad}))).is_err(), "{bad}");
    }
    let mut f = schema(json!({}));
    f["json_schema"]["strict"] = json!("true");
    assert!(Grammar::compile(&f).is_err());
    let mut kw = Map::new();
    for format in [Value::Null, json!({"type":"text"})] {
        let body = json!({"response_format":format});
        assert!(request(body.as_object().unwrap(), &mut kw, Dialect::Glimmer, false).unwrap().is_none());
    }
    let body = json!({"response_format":{"type":"json_object"}});
    assert!(request(body.as_object().unwrap(), &mut kw, Dialect::Glimmer, true).is_err());
}
