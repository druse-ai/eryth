//! A compact JSON dialect. Compile once, keep indices in the parser stack so trying a token
//! never clones the schema. Fixed objects emit all declared fields in schema order.
use serde_json::{json, Value};

pub enum Rule {
    Any,
    Map,
    Object(Vec<(Vec<u8>, usize)>),
    Array { item: usize, min: u64, max: u64 },
    String,
    Number { integer: bool },
    Literals(Vec<Vec<u8>>),
    Nullable(usize),
}

pub struct Grammar {
    pub rules: Vec<Rule>,
    pub root: usize,
}

pub const ANY: usize = 0;
pub const MAP: usize = 1;
pub const ARRAY: usize = 2;
pub const BOOL: usize = 3;
pub const NULL: usize = 4;
pub const NUMBER: usize = 5;

fn literal(v: &Value) -> Vec<u8> {
    // A literal must never look like a Glimmer message boundary to the stream parser.
    v.to_string().replace('<', "\\u003c").into_bytes()
}

fn keys(v: &Value, allowed: &[&str]) -> Result<(), String> {
    for k in v.as_object().ok_or("expected an object")?.keys() {
        if !allowed.contains(&k.as_str()) {
            return Err(format!("unsupported field {k}"));
        }
    }
    Ok(())
}

fn string(v: &Value, key: &str) -> Result<(), String> {
    if v.get(key).is_some_and(|x| !x.is_string()) {
        return Err(format!("{key} must be a string"));
    }
    Ok(())
}

impl Grammar {
    pub fn compile(format: &Value) -> Result<Self, String> {
        let rules = vec![
            Rule::Any,
            Rule::Map,
            Rule::Array { item: ANY, min: 0, max: u64::MAX },
            Rule::Literals(vec![b"false".to_vec(), b"true".to_vec()]),
            Rule::Literals(vec![b"null".to_vec()]),
            Rule::Number { integer: false },
        ];
        let mut g = Self { rules, root: MAP };
        match format["type"].as_str() {
            Some("json_object") => keys(format, &["type"])?,
            Some("json_schema") => {
                keys(format, &["type", "json_schema"])?;
                let f = &format["json_schema"];
                keys(f, &["name", "description", "strict", "schema"])?;
                string(f, "name")?;
                string(f, "description")?;
                if f.get("strict").is_some_and(|x| !x.is_boolean()) {
                    return Err("strict must be boolean".into());
                }
                let schema = &f["schema"];
                if schema["type"] != "object" {
                    return Err("root schema must have type object".into());
                }
                g.root = g.rule(schema, 0)?;
            }
            _ => return Err("expected json_object or json_schema".into()),
        }
        Ok(g)
    }

    fn add(&mut self, rule: Rule) -> usize {
        self.rules.push(rule);
        self.rules.len() - 1
    }

    fn rule(&mut self, v: &Value, depth: usize) -> Result<usize, String> {
        if depth > 24 {
            return Err("schema nesting exceeds 24".into());
        }
        string(v, "description")?;
        string(v, "title")?;
        if let Some(union) = v.get("anyOf") {
            keys(v, &["anyOf", "title", "description", "default"])?;
            let arms = union.as_array().filter(|a| a.len() == 2).ok_or("expected nullable anyOf")?;
            let null = arms.iter().position(|x| x["type"] == "null").ok_or("expected nullable anyOf")?;
            self.rule(&arms[null], depth + 1)?;
            let child = self.rule(&arms[1 - null], depth + 1)?;
            return Ok(self.add(Rule::Nullable(child)));
        }
        let mut fields = vec!["type", "title", "description", "default"];
        let (ty, nullable) = match v.get("type") {
            Some(Value::String(s)) => (s.as_str(), false),
            Some(Value::Array(a)) if a.len() == 2 && a.contains(&json!("null")) => {
                (a.iter().find(|x| **x != "null").and_then(Value::as_str).ok_or("invalid nullable type")?, true)
            }
            None => ("any", false),
            _ => return Err("invalid schema type".into()),
        };
        let rule = if v.get("enum").is_some() || v.get("const").is_some() {
            let values = if let Some(x) = v.get("const") {
                fields.push("const");
                std::slice::from_ref(x)
            } else {
                fields.push("enum");
                v["enum"].as_array().filter(|a| !a.is_empty()).ok_or("expected nonempty enum")?.as_slice()
            };
            let mut options = vec![];
            for x in values {
                let matches = match ty {
                    "any" => v.get("type").is_none(),
                    "integer" => x.is_i64() || x.is_u64(),
                    "number" => x.is_number(),
                    "string" => x.is_string(),
                    "boolean" => x.is_boolean(),
                    "null" => x.is_null(),
                    _ => false,
                };
                if !(matches || nullable && x.is_null()) || x.is_object() || x.is_array() {
                    return Err("expected scalar literals matching type".into());
                }
                let mut bytes = literal(x);
                // Keep numeric alternatives prefix-free (1 and 10, for example).
                if x.is_number() {
                    bytes.push(b' ');
                }
                options.push(bytes);
            }
            options.sort();
            options.dedup();
            Rule::Literals(options)
        } else {
            let r = match ty {
                "any" if v.get("type").is_none() => Rule::Any,
                "object" => {
                    fields.extend(["properties", "required", "additionalProperties"]);
                    if v.get("additionalProperties").is_some_and(|x| !x.is_boolean()) {
                        return Err("additionalProperties must be boolean".into());
                    }
                    let mut props = vec![];
                    if let Some(p) = v.get("properties") {
                        for (k, child) in p.as_object().ok_or("properties must be an object")? {
                            let mut key = literal(&json!(k));
                            key.push(b':');
                            props.push((key, self.rule(child, depth + 1)?));
                        }
                    }
                    if let Some(req) = v.get("required") {
                        let mut seen = std::collections::HashSet::new();
                        for k in req.as_array().ok_or("required must be an array")? {
                            let name = k.as_str().ok_or("expected required property name")?;
                            if v["properties"].get(name).is_none() || !seen.insert(name) {
                                return Err("unknown or duplicate required property".into());
                            }
                        }
                    }
                    if props.is_empty() && v["additionalProperties"] != false {
                        Rule::Map
                    } else {
                        Rule::Object(props)
                    }
                }
                "array" => {
                    fields.extend(["items", "minItems", "maxItems"]);
                    let bound = |k: &str, d| v.get(k).map_or(Ok(d), |x| x.as_u64().ok_or("invalid array bound"));
                    let (min, max) = (bound("minItems", 0)?, bound("maxItems", u64::MAX)?);
                    if min > max {
                        return Err("minItems exceeds maxItems".into());
                    }
                    let item = match v.get("items") {
                        Some(x) => self.rule(x, depth + 1)?,
                        None => ANY,
                    };
                    Rule::Array { item, min, max }
                }
                "string" => Rule::String,
                "integer" | "number" => Rule::Number { integer: ty == "integer" },
                "boolean" => Rule::Literals(vec![b"false".to_vec(), b"true".to_vec()]),
                "null" => Rule::Literals(vec![b"null".to_vec()]),
                _ => return Err(format!("unsupported schema type {ty}")),
            };
            if nullable {
                if matches!(r, Rule::Any) {
                    return Err("invalid nullable type".into());
                }
                Rule::Nullable(self.add(r))
            } else {
                r
            }
        };
        keys(v, &fields)?;
        Ok(self.add(rule))
    }
}
