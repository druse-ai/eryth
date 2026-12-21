//! Incremental parser. One transition consumes one byte, even across token boundaries.
//! No epsilon loops: only a completed number may hand its delimiter back to its parent.
use super::schema::{Grammar, Rule, ANY, ARRAY, BOOL, MAP, NULL, NUMBER};

#[derive(Clone, Copy, Debug)]
enum Frame {
    Value(usize),
    Byte(u8),
    Field(usize, usize, usize),          // object, property, key byte
    Options(usize, usize, usize, usize), // rule, surviving sorted range, offset
    MapKey(bool),                        // may close
    MapTail,
    Array(usize, u64), // rule, items so far
    Text,
    AfterLt,
    Escape,
    Hex(u8, bool),
    Utf8(u8, u8, u8), // remaining bytes, bounds for the next one
    Number(bool, Digit),
}

#[derive(Clone, Copy, Debug)]
enum Digit {
    Start,
    Zero,
    Whole,
    Point,
    Fraction,
    Exp,
    Sign,
    Exponent,
    Digits,
}

#[derive(Clone, Debug)]
pub struct Parser(Vec<Frame>);

impl Parser {
    pub fn new(g: &Grammar) -> Self {
        Self(vec![Frame::Value(g.root)])
    }
    pub fn reset_from(&mut self, source: &Self) {
        self.0.clone_from(&source.0);
    }
    pub fn done(&self) -> bool {
        self.0.is_empty()
    }
    pub fn in_string(&self) -> bool {
        matches!(self.0.last(), Some(Frame::Text))
    }

    // This subset uses compact JSON. Every state either has several possible next bytes,
    // one forced byte, or an empty stack (complete). Detect long fixed stretches directly.
    pub fn fixed(&self, g: &Grammar) -> Option<u8> {
        use Frame::*;
        match *self.0.last()? {
            Value(i) => match &g.rules[i] {
                Rule::Map | Rule::Object(_) => Some(b'{'),
                Rule::Array { .. } => Some(b'['),
                Rule::String => Some(b'"'),
                Rule::Literals(v) => (v.first()?[0] == v.last()?[0]).then_some(v[0][0]),
                _ => None,
            },
            Field(i, j, k) => match &g.rules[i] {
                Rule::Object(props) => Some(props[j].0[k]),
                _ => unreachable!(),
            },
            Options(i, lo, hi, k) => match &g.rules[i] {
                Rule::Literals(v) => (v[lo][k] == v[hi - 1][k]).then_some(v[lo][k]),
                _ => unreachable!(),
            },
            Byte(b) => Some(b),
            MapKey(false) => Some(b'"'),
            Array(i, n) => match g.rules[i] {
                Rule::Array { max, .. } if n == max => Some(b']'),
                Rule::Array { min, .. } if n > 0 && n < min => Some(b','),
                _ => None,
            },
            _ => None,
        }
    }

    pub fn feed(&mut self, g: &Grammar, bytes: &[u8]) -> bool {
        bytes.iter().all(|&b| self.byte(g, b))
    }

    fn byte(&mut self, g: &Grammar, b: u8) -> bool {
        use Digit::*;
        use Frame::*;
        let s = &mut self.0;
        loop {
            let Some(frame) = s.pop() else { return false };
            match frame {
                Value(i) => match &g.rules[i] {
                    Rule::Any => {
                        // Keep generated nesting within the JSON reader's depth budget.
                        let child = match b {
                            b'{' if s.len() < 96 => MAP,
                            b'[' if s.len() < 96 => ARRAY,
                            b'"' => {
                                s.push(Text);
                                return true;
                            }
                            b't' | b'f' => BOOL,
                            b'n' => NULL,
                            b'-' | b'0'..=b'9' => NUMBER,
                            _ => return false,
                        };
                        s.push(Value(child));
                        continue;
                    }
                    Rule::Nullable(child) => {
                        s.push(Value(if b == b'n' { NULL } else { *child }));
                        continue;
                    }
                    Rule::Object(props) if b == b'{' => {
                        s.push(Byte(b'}'));
                        if !props.is_empty() {
                            s.push(Field(i, 0, 0));
                        }
                    }
                    Rule::Map if b == b'{' => s.push(MapKey(true)),
                    Rule::Array { item, min, .. } if b == b'[' => {
                        if *min > 0 {
                            s.push(Array(i, 1));
                            s.push(Value(*item));
                        } else {
                            s.push(Array(i, 0));
                        }
                    }
                    Rule::String if b == b'"' => s.push(Text),
                    Rule::Literals(v) => {
                        s.push(Options(i, 0, v.len(), 0));
                        continue;
                    }
                    Rule::Number { integer } => {
                        s.push(Number(*integer, Start));
                        continue;
                    }
                    _ => return false,
                },
                Byte(want) => return b == want,
                Field(i, j, k) => {
                    let Rule::Object(props) = &g.rules[i] else { unreachable!() };
                    let (key, child) = &props[j];
                    if key[k] != b {
                        return false;
                    }
                    if k + 1 < key.len() {
                        s.push(Field(i, j, k + 1));
                    } else {
                        if j + 1 < props.len() {
                            s.push(Field(i, j + 1, 0));
                            s.push(Byte(b','));
                        }
                        s.push(Value(*child));
                    }
                }
                Options(i, lo, hi, k) => {
                    let Rule::Literals(v) = &g.rules[i] else { unreachable!() };
                    let start = lo + v[lo..hi].partition_point(|x| x[k] < b);
                    let end = start + v[start..hi].partition_point(|x| x[k] == b);
                    if start == end {
                        return false;
                    }
                    if k + 1 < v[start].len() {
                        s.push(Options(i, start, end, k + 1));
                    }
                }
                MapKey(close) => match b {
                    b'}' if close => (),
                    b'"' => s.extend([MapTail, Value(ANY), Byte(b':'), Text]),
                    _ => return false,
                },
                MapTail => match b {
                    b'}' => (),
                    b',' => s.push(MapKey(false)),
                    _ => return false,
                },
                Array(i, n) => {
                    let Rule::Array { item, min, max } = g.rules[i] else { unreachable!() };
                    if b == b']' && n >= min {
                        return true;
                    }
                    if n == max || (n != 0 && b != b',') {
                        return false;
                    }
                    s.extend([Array(i, n + 1), Value(item)]);
                    if n == 0 {
                        continue;
                    }
                }
                AfterLt => {
                    if b == b'|' {
                        return false;
                    }
                    // Retry the byte as string content. A raw "<|" could impersonate a
                    // message boundary. Ordinary comparisons such as "a < b" are fine.
                    s.push(Text);
                    continue;
                }
                Text => {
                    if b == b'"' {
                        return true;
                    }
                    if b == b'<' {
                        s.push(AfterLt);
                        return true;
                    }
                    s.push(Text);
                    match b {
                        b'\\' => s.push(Escape),
                        0x20..=0x7f => (),
                        0xc2..=0xdf => s.push(Utf8(1, 0x80, 0xbf)),
                        0xe0..=0xef => {
                            s.push(Utf8(2, if b == 0xe0 { 0xa0 } else { 0x80 }, if b == 0xed { 0x9f } else { 0xbf }))
                        }
                        0xf0..=0xf4 => {
                            s.push(Utf8(3, if b == 0xf0 { 0x90 } else { 0x80 }, if b == 0xf4 { 0x8f } else { 0xbf }))
                        }
                        _ => return false,
                    }
                }
                Utf8(n, lo, hi) => {
                    if !(lo..=hi).contains(&b) {
                        return false;
                    }
                    if n > 1 {
                        s.push(Utf8(n - 1, 0x80, 0xbf));
                    }
                }
                Escape => match b {
                    b'u' => s.push(Hex(4, false)),
                    b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => (),
                    _ => return false,
                },
                Hex(n, d) => {
                    // No isolated surrogate. Non-BMP scalars use raw UTF-8.
                    if !b.is_ascii_hexdigit() || (d && b >= b'8') {
                        return false;
                    }
                    if n > 1 {
                        s.push(Hex(n - 1, n == 4 && b.eq_ignore_ascii_case(&b'd')));
                    }
                }
                Number(integer, step) => {
                    let next = match (step, b) {
                        (Start, b'-') => Sign,
                        (Start | Sign, b'0') => Zero,
                        (Start | Sign, b'1'..=b'9') | (Whole, b'0'..=b'9') => Whole,
                        (Whole | Zero, b'.') if !integer => Point,
                        (Point | Fraction, b'0'..=b'9') => Fraction,
                        (Whole | Zero | Fraction, b'e' | b'E') if !integer => Exp,
                        (Exp, b'+' | b'-') => Exponent,
                        (Exp | Exponent, b'0'..=b'9') => Digits,
                        (Digits, b'0'..=b'9') => Digits,
                        (Whole | Zero | Fraction | Digits, _) => continue,
                        _ => return false,
                    };
                    s.push(Number(integer, next));
                }
            }
            return true;
        }
    }
}
