//! Python semantics the server has to reproduce byte for byte: `json.dumps` (tool-call arguments and the chat
//! template's `tojson`), `str()`/`repr()` of values, `str.strip()`, truthiness, and `int()`/`float()` of strings.

use serde_json::Value;
use std::fmt::Write;

/// Options of Python's `json.dumps` that the server and the chat template use.
#[derive(Default)]
pub struct Dump {
    pub ensure_ascii: bool,
    pub indent: Option<usize>,
    pub sort_keys: bool,
    /// (item separator, key separator); None = Python's default for the indent setting
    pub separators: Option<(String, String)>,
}

/// `json.dumps(v, ensure_ascii=False)`: ", " and ": " separators, floats as Python's repr.
pub fn dumps(v: &Value) -> String {
    dumps_with(v, &Dump::default())
}

pub fn dumps_with(v: &Value, o: &Dump) -> String {
    let (item, key) = match &o.separators {
        Some((a, b)) => (a.as_str(), b.as_str()),
        None if o.indent.is_some() => (",", ": "),
        None => (", ", ": "),
    };
    let mut out = String::new();
    write_json(&mut out, v, o, item, key, 0);
    out
}

fn newline_indent(out: &mut String, o: &Dump, level: usize) {
    if let Some(n) = o.indent {
        out.push('\n');
        for _ in 0..n * level {
            out.push(' ');
        }
    }
}

fn write_json(out: &mut String, v: &Value, o: &Dump, item: &str, key: &str, level: usize) {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => out.push_str(&number_repr(n)),
        Value::String(s) => quote_json(out, s, o.ensure_ascii),
        Value::Array(a) => {
            if a.is_empty() {
                out.push_str("[]");
                return;
            }
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push_str(item);
                }
                newline_indent(out, o, level + 1);
                write_json(out, x, o, item, key, level + 1);
            }
            newline_indent(out, o, level);
            out.push(']');
        }
        Value::Object(m) => {
            if m.is_empty() {
                out.push_str("{}");
                return;
            }
            let mut keys: Vec<&String> = m.keys().collect();
            if o.sort_keys {
                keys.sort();
            }
            out.push('{');
            for (i, k) in keys.into_iter().enumerate() {
                if i > 0 {
                    out.push_str(item);
                }
                newline_indent(out, o, level + 1);
                quote_json(out, k, o.ensure_ascii);
                out.push_str(key);
                write_json(out, &m[k], o, item, key, level + 1);
            }
            newline_indent(out, o, level);
            out.push('}');
        }
    }
}

/// Python's JSON string encoder (c_encode_basestring / _ascii).
pub fn quote_json(out: &mut String, s: &str, ensure_ascii: bool) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c if ensure_ascii && (c as u32) > 0x7e => {
                let mut buf = [0u16; 2];
                for u in c.encode_utf16(&mut buf) {
                    let _ = write!(out, "\\u{:04x}", u);
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn number_repr(n: &serde_json::Number) -> String {
    if let Some(i) = n.as_i64() {
        i.to_string()
    } else if let Some(u) = n.as_u64() {
        u.to_string()
    } else {
        float_repr(n.as_f64().unwrap_or(f64::NAN))
    }
}

/// Python's `repr(float)`: shortest round-trip digits, exponent form when the decimal point position is
/// <= -4 or > 16, ".0" on integral values.
pub fn float_repr(f: f64) -> String {
    if f.is_nan() {
        return "NaN".into();
    }
    if f.is_infinite() {
        return if f > 0.0 { "Infinity".into() } else { "-Infinity".into() };
    }
    if f == 0.0 {
        return if f.is_sign_negative() { "-0.0".into() } else { "0.0".into() };
    }
    let s = format!("{:e}", f); // shortest digits, e.g. "-1.5e-5"
    let (mant, exp) = s.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap();
    let neg = mant.starts_with('-');
    let digits: String = mant.chars().filter(|c| c.is_ascii_digit()).collect();
    let decpt = exp + 1;
    let mut out = String::new();
    if neg {
        out.push('-');
    }
    if decpt <= -4 || decpt > 16 {
        out.push_str(&digits[..1]);
        if digits.len() > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        let e = decpt - 1;
        let _ = write!(out, "e{}{:02}", if e < 0 { '-' } else { '+' }, e.abs());
    } else if decpt <= 0 {
        out.push_str("0.");
        for _ in 0..-decpt {
            out.push('0');
        }
        out.push_str(&digits);
    } else if decpt as usize >= digits.len() {
        out.push_str(&digits);
        for _ in 0..decpt as usize - digits.len() {
            out.push('0');
        }
        out.push_str(".0");
    } else {
        out.push_str(&digits[..decpt as usize]);
        out.push('.');
        out.push_str(&digits[decpt as usize..]);
    }
    out
}

/// Python's `str(x)` for a JSON value.
pub fn str_of(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        _ => repr(v),
    }
}

/// Python's `repr(x)` for a JSON value (None/True/False, 'quoted' strings, {'k': v}).
pub fn repr(v: &Value) -> String {
    let mut out = String::new();
    write_repr(&mut out, v);
    out
}

fn write_repr(out: &mut String, v: &Value) {
    match v {
        Value::Null => out.push_str("None"),
        Value::Bool(b) => out.push_str(if *b { "True" } else { "False" }),
        Value::Number(n) => {
            let s = number_repr(n);
            out.push_str(match s.as_str() {
                "NaN" => "nan",
                "Infinity" => "inf",
                "-Infinity" => "-inf",
                s => s,
            })
        }
        Value::String(s) => repr_str(out, s),
        Value::Array(a) => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_repr(out, x);
            }
            out.push(']');
        }
        Value::Object(m) => {
            out.push('{');
            for (i, (k, x)) in m.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                repr_str(out, k);
                out.push_str(": ");
                write_repr(out, x);
            }
            out.push('}');
        }
    }
}

pub fn repr_str(out: &mut String, s: &str) {
    let q = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
    out.push(q);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == q => {
                out.push('\\');
                out.push(c);
            }
            c if (c as u32) < 0x20 || (0x7f..0xa1).contains(&(c as u32)) => {
                let _ = write!(out, "\\x{:02x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push(q);
}

/// `str.isspace()` for one char: Unicode White_Space plus the ASCII separators 0x1c-0x1f.
pub fn is_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// `str.strip()`
pub fn strip(s: &str) -> &str {
    s.trim_matches(is_space)
}

/// `str.strip(chars)`
pub fn strip_chars<'a>(s: &'a str, chars: &str) -> &'a str {
    s.trim_matches(|c| chars.contains(c))
}

/// Python truthiness of a JSON value.
pub fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().map(|f| f != 0.0).unwrap_or(true),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(m) => !m.is_empty(),
    }
}

/// Underscores in Python numeric literals must sit between two digits.
fn strip_underscores(s: &str) -> Option<String> {
    let b = s.as_bytes();
    for (i, &c) in b.iter().enumerate() {
        if c == b'_' {
            let ok = i > 0 && i + 1 < b.len() && b[i - 1].is_ascii_digit() && b[i + 1].is_ascii_digit();
            if !ok {
                return None;
            }
        }
    }
    Some(s.replace('_', ""))
}

/// Python's `int(s)` for a string (ASCII digits; None where Python raises ValueError or the value overflows i64).
pub fn int_of_str(s: &str) -> Option<i64> {
    let t = strip_underscores(strip(s))?;
    let body = t.strip_prefix(['+', '-']).unwrap_or(&t);
    if body.is_empty() || !body.bytes().all(|c| c.is_ascii_digit()) {
        return None;
    }
    t.parse().ok()
}

/// Python's `float(s)` for a string (None where Python raises ValueError).
pub fn float_of_str(s: &str) -> Option<f64> {
    let t = strip_underscores(strip(s))?;
    let lower = t.to_ascii_lowercase();
    let body = lower.strip_prefix(['+', '-']).unwrap_or(&lower);
    if !matches!(body, "inf" | "infinity" | "nan")
        && !body.bytes().all(|c| c.is_ascii_digit() || matches!(c, b'.' | b'e' | b'+' | b'-'))
    {
        return None;
    }
    t.parse().ok()
}

/// `float(x)` for a request field: numbers, bools and numeric strings.
pub fn to_float(v: &Value) -> Result<f64, String> {
    match v {
        Value::Number(n) => Ok(n.as_f64().unwrap_or(0.0)),
        Value::Bool(b) => Ok(if *b { 1.0 } else { 0.0 }),
        Value::String(s) => {
            float_of_str(s).ok_or_else(|| format!("ValueError: could not convert string to float: {}", repr(v)))
        }
        _ => Err(format!("TypeError: float() argument must be a string or a real number, not {}", type_name(v))),
    }
}

/// `int(x)` for a request field: ints, floats (truncated), bools and integer strings.
pub fn to_int(v: &Value) -> Result<i64, String> {
    match v {
        Value::Number(n) => Ok(n.as_i64().unwrap_or_else(|| n.as_f64().unwrap_or(0.0).trunc() as i64)),
        Value::Bool(b) => Ok(*b as i64),
        Value::String(s) => {
            int_of_str(s).ok_or_else(|| format!("ValueError: invalid literal for int() with base 10: {}", repr(v)))
        }
        _ => Err(format!(
            "TypeError: int() argument must be a string, a bytes-like object or a real number, not {}",
            type_name(v)
        )),
    }
}

pub fn type_name(v: &Value) -> &'static str {
    match v {
        Value::Null => "'NoneType'",
        Value::Bool(_) => "'bool'",
        Value::Number(n) if n.is_f64() => "'float'",
        Value::Number(_) => "'int'",
        Value::String(_) => "'str'",
        Value::Array(_) => "'list'",
        Value::Object(_) => "'dict'",
    }
}

/// `json.loads(s)` for a tool-call parameter value. serde_json is stricter than Python only on NaN/Infinity
/// literals and integers beyond 64 bits; those stay strings here.
pub fn json_loads(s: &str) -> Option<Value> {
    serde_json::from_str(s).ok()
}

/// A float as a JSON value (Python keeps NaN/inf; JSON values here cannot, so those give None).
pub fn float_value(f: f64) -> Option<Value> {
    serde_json::Number::from_f64(f).map(Value::Number)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn floats_like_python() {
        let cases = [
            (1.0, "1.0"),
            (0.1, "0.1"),
            (1e16, "1e+16"),
            (1e15, "1000000000000000.0"),
            (1e-4, "0.0001"),
            (1e-5, "1e-05"),
            (123.456, "123.456"),
            (-2.5e-7, "-2.5e-07"),
            (1.2345678901234568e17, "1.2345678901234568e+17"),
            (0.5, "0.5"),
            (100000.0, "100000.0"),
            (-0.0, "-0.0"),
            (1.7976931348623157e308, "1.7976931348623157e+308"),
            (5e-324, "5e-324"),
            (12345678901234567.0, "1.2345678901234568e+16"),
            (0.001, "0.001"),
        ];
        for (f, want) in cases {
            assert_eq!(float_repr(f), want, "{f}");
        }
    }

    #[test]
    fn dumps_like_python() {
        let v = json!({"a": [1, 2.0, true, null], "b": "ü\"\n\u{1}<&>", "c": {}});
        assert_eq!(dumps(&v), r#"{"a": [1, 2.0, true, null], "b": "ü\"\n\u0001<&>", "c": {}}"#);
        let o = Dump { ensure_ascii: true, ..Default::default() };
        assert_eq!(dumps_with(&json!("\u{fc}\u{1f600}"), &o), r#""\u00fc\ud83d\ude00""#);
        let o = Dump { indent: Some(2), ..Default::default() };
        assert_eq!(dumps_with(&json!({"a": [1]}), &o), "{\n  \"a\": [\n    1\n  ]\n}");
    }

    #[test]
    fn numbers_from_strings() {
        assert_eq!(int_of_str(" 007 "), Some(7));
        assert_eq!(int_of_str("1_000"), Some(1000));
        assert_eq!(int_of_str("1__0"), None);
        assert_eq!(int_of_str("+5"), Some(5));
        assert_eq!(int_of_str("5.0"), None);
        assert_eq!(float_of_str("5."), Some(5.0));
        assert_eq!(float_of_str(".5"), Some(0.5));
        assert_eq!(float_of_str("abc"), None);
        assert_eq!(strip("\u{1c} x \u{a0}"), "x");
    }
}
