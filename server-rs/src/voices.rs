//! Voice library lookup, metadata details, accent-retention hint, and text segmentation for Breeze TTS 2.
//! Matches the fleet speech server's `voices.json` format while strictly sandboxing clip paths inside their
//! configured `--voices-dir` directories.

use regex::Regex;
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::SystemTime;

#[derive(Clone, Debug)]
pub struct VoiceEntry {
    pub clip_path: PathBuf,
    pub transcript: String,
    pub voice_id: String,
    pub accent: String,
}

#[derive(Default)]
pub struct VoiceLibrary {
    dirs: Vec<PathBuf>,
    mtimes: Vec<Option<SystemTime>>,
    entries: HashMap<String, VoiceEntry>,
}

impl VoiceLibrary {
    pub fn new(dirs: Vec<PathBuf>) -> Self {
        let mut lib = Self { dirs, mtimes: Vec::new(), entries: HashMap::new() };
        lib.reload();
        lib
    }

    fn current_mtimes(&self) -> Vec<Option<SystemTime>> {
        self.dirs
            .iter()
            .map(|d| fs::metadata(d.join("voices.json")).and_then(|m| m.modified()).ok())
            .collect()
    }

    pub fn reload_if_changed(&mut self) {
        let now = self.current_mtimes();
        if now != self.mtimes {
            self.reload();
        }
    }

    pub fn reload(&mut self) {
        self.mtimes = self.current_mtimes();
        self.entries.clear();
        for dir in &self.dirs {
            let Ok(txt) = fs::read_to_string(dir.join("voices.json")) else { continue };
            let Ok(Value::Object(map)) = serde_json::from_str::<Value>(&txt) else { continue };
            for (name, val) in map {
                if self.entries.contains_key(&name) {
                    continue;
                }
                let Some(obj) = val.as_object() else { continue };
                let Some(transcript) = obj.get("transcript").and_then(Value::as_str).filter(|s| !s.is_empty()) else {
                    continue;
                };
                let Some(ref_rel) = obj.get("reference").and_then(Value::as_str) else { continue };
                let Some(clip_path) = inside_dir(dir, ref_rel) else { continue };
                let voice_id = obj.get("voice_id").and_then(Value::as_str).unwrap_or("").to_string();
                let accent = obj.get("accent").and_then(Value::as_str).unwrap_or("").trim().to_string();
                self.entries.insert(
                    name,
                    VoiceEntry { clip_path, transcript: transcript.to_string(), voice_id, accent },
                );
            }
        }
    }

    pub fn get(&mut self, name: &str) -> Option<VoiceEntry> {
        self.reload_if_changed();
        self.entries.get(name).cloned()
    }

    pub fn resolve_ref_audio(&self, raw: &str) -> Option<PathBuf> {
        // Accept a relative filename (or basename from another host's path) strictly inside the primary voice dir.
        let base = raw.replace('\\', "/");
        let name = base.rsplit('/').next().unwrap_or("");
        for d in &self.dirs {
            if let Some(p) = inside_dir(d, name) {
                return Some(p);
            }
        }
        None
    }

    pub fn list_json(&mut self) -> Value {
        self.reload_if_changed();
        let mut names: Vec<String> = self.entries.keys().cloned().collect();
        names.sort();
        let details: Vec<Value> = names
            .iter()
            .map(|n| {
                let vid = self.entries.get(n).map(|e| e.voice_id.as_str()).unwrap_or("");
                voice_detail(n, vid)
            })
            .collect();
        json!({ "voices": names, "details": details })
    }

    pub fn with_accent(&mut self, voice: Option<&str>, instruct: Option<&str>) -> Option<String> {
        self.reload_if_changed();
        let entry = voice.and_then(|v| self.entries.get(v));
        with_accent_entry(voice, entry, instruct)
    }
}

/// Returns the canonical path of `rel` inside `dir`, refusing absolute paths, `..`, UNC shares, and NUL bytes.
pub fn inside_dir(dir: &Path, rel: &str) -> Option<PathBuf> {
    if rel.is_empty() || rel.contains('\0') || rel.starts_with("\\\\") || rel.starts_with("//") {
        return None;
    }
    if Path::new(rel).is_absolute() {
        return None;
    }
    let root = fs::canonicalize(dir).ok()?;
    let cand = fs::canonicalize(root.join(rel)).ok()?;
    if cand.starts_with(&root) && cand.is_file() {
        Some(cand)
    } else {
        None
    }
}

const LANG_CODES: &[(&str, &str)] = &[
    ("ar", "Arabic"), ("zh", "Chinese"), ("nl", "Dutch"), ("fr", "French"), ("de", "German"),
    ("hi", "Hindi"), ("id", "Indonesian"), ("it", "Italian"), ("ja", "Japanese"), ("ko", "Korean"),
    ("pl", "Polish"), ("pt", "Portuguese"), ("ru", "Russian"), ("es", "Spanish"), ("tr", "Turkish"),
];

const FEMALE_WORDS: &[&str] = &[
    "female", "woman", "girl", "lady", "grandma", "grandmother", "grandmere", "babushka", "babcia",
    "abuela", "nonna", "dadi", "mother", "heroine",
];
const MALE_WORDS: &[&str] = &[
    "male", "man", "boy", "grandpa", "grandfather", "father", "salaryman", "tenor",
];
const FEMALE_VOICES: &[&str] = &[
    "BoredTeenager", "Chinese", "ChineseLivestreamSeller", "DutchWeatherPresenter", "FrenchTeacher",
    "GermanProfessor", "GermanTrainAnnouncement", "Hindi", "HindiCollegeFriends", "IndonesianNewsAnchor",
    "IndonesianTourGuide", "ItalianFootballFan", "KoreanNewsAnchor", "PolishPoetryStudent",
    "PortugueseBeach", "RussianHockeyCheer", "SpanishBreakupSad", "SpanishNews", "TurkishNewsAnchor",
    "WeatherPresenterCheerful",
];
const MALE_VOICES: &[&str] = &[
    "Arabic", "ArabicFalconer", "ArabicNews", "FairytaleNarratorWhimsical", "FrenchDocumentary", "German",
    "GermanKneipe", "GriefEulogy", "HindiBollywoodDrama", "HindiYogaTeacher", "Italian",
    "KoreanKdramaConfession", "NervousFirstDate", "PilotCabinAnnouncement", "PolishMountainGuide",
    "PolishNewsAnchor", "PortugueseFado", "PortugueseNewsAnchor", "Russian", "SarcasticCoworker",
    "Spanish", "SpanishTango", "TurkishFisherman",
];

fn lang_for_code(code: &str) -> Option<&'static str> {
    LANG_CODES.iter().find(|(k, _)| *k == code).map(|(_, v)| *v)
}

fn voice_words(voice_id: &str) -> Vec<String> {
    let mut w: Vec<String> = voice_id
        .to_lowercase()
        .split('_')
        .filter(|x| !x.is_empty() && !x.chars().all(|c| c.is_ascii_digit()))
        .map(String::from)
        .collect();
    if w.len() >= 2 && w[0] == "kitten" && w[1] == "v08" {
        w = w[2..].iter().filter(|x| x.as_str() != "voice").cloned().collect();
    }
    if w.len() > 1 {
        if let Some(lang) = lang_for_code(&w[0]) {
            if lang.eq_ignore_ascii_case(&w[1]) {
                w = w[2..].to_vec();
            }
        } else if lang_for_code(w.last().unwrap()).is_some() {
            w.pop();
        }
    }
    w
}

pub fn voice_detail(name: &str, voice_id: &str) -> Value {
    let ids: Vec<String> = if voice_id.is_empty() {
        Vec::new()
    } else {
        voice_id.to_lowercase().split('_').map(String::from).collect()
    };
    let mut words: HashSet<String> = ids.iter().cloned().collect();
    static CAMEL_RE: OnceLock<Regex> = OnceLock::new();
    let re = CAMEL_RE.get_or_init(|| Regex::new(r"[A-Z][a-z]*|[a-z]+").unwrap());
    for m in re.find_iter(name) {
        words.insert(m.as_str().to_lowercase());
    }
    let gender = if FEMALE_WORDS.iter().any(|w| words.contains(*w)) {
        "female"
    } else if MALE_WORDS.iter().any(|w| words.contains(*w)) {
        "male"
    } else if FEMALE_VOICES.contains(&name) {
        "female"
    } else if MALE_VOICES.contains(&name) {
        "male"
    } else {
        "unknown"
    };
    let mut language = "English";
    for &(code, lang) in LANG_CODES {
        if name.starts_with(lang)
            || (!ids.is_empty() && (ids[0] == code || ids.last().map(String::as_str) == Some(code)))
        {
            language = lang;
            break;
        }
    }
    let desc = if voice_id.is_empty() {
        String::new()
    } else {
        voice_words(voice_id)
            .into_iter()
            .filter(|x| x != "male" && x != "female")
            .collect::<Vec<_>>()
            .join(" ")
    };
    json!({ "name": name, "gender": gender, "language": language, "description": desc })
}

// Accent-retention hint (matches fleet speech servers).
const ACCENT_NOUN: &[&str] = &[
    "a", "an", "the", "with", "strong", "thick", "heavy", "slight", "mild", "light", "faint", "subtle", "soft",
    "broad", "clear", "distinct", "noticeable", "pronounced", "natural", "authentic", "gentle", "warm", "deep",
    "rich", "crisp", "posh", "classic", "modern", "regional", "local", "native", "foreign", "same", "consistent",
    "steady", "full", "pure", "true", "hint", "touch", "bit",
];
const ACCENT_NAMES: &[&str] = &[
    "arabic", "chinese", "mandarin", "cantonese", "dutch", "french", "german", "hindi", "indonesian", "italian",
    "japanese", "korean", "polish", "portuguese", "russian", "spanish", "turkish",
    "american", "british", "english", "irish", "scottish", "welsh", "australian", "canadian", "southern", "texan",
    "cockney", "indian", "mexican", "brazilian", "ukrainian", "greek", "swedish", "norwegian", "danish", "finnish",
    "jamaican", "nigerian", "south", "african", "eastern", "european", "new", "york", "boston", "midwestern",
    "persian", "israeli", "hebrew", "vietnamese", "thai", "filipino", "czech", "hungarian", "romanian", "cajun",
];
const ACCENT_SKIP: &[&str] = &[
    "speak", "say", "talk", "use", "keep", "read", "voice", "tone", "and", "the", "in", "of", "on", "very",
    "really", "real", "accent",
];

fn extract_accent_names(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut prev = String::new();
    for w in s.split(|c| c == ' ' || c == '-').filter(|w| !w.is_empty()) {
        let lw = w.to_lowercase();
        let is_cap_alpha = w.chars().next().is_some_and(|c| c.is_uppercase()) && w.chars().all(|c| c.is_alphabetic());
        if !ACCENT_SKIP.contains(&lw.as_str())
            && !ACCENT_NOUN.contains(&lw.as_str())
            && (ACCENT_NAMES.contains(&lw.as_str())
                || (is_cap_alpha && (ACCENT_NOUN.contains(&prev.as_str()) || !out.is_empty())))
        {
            out.push(w.to_string());
        } else if !out.is_empty() {
            out.clear();
        }
        prev = lw;
    }
    out
}

pub fn with_accent_entry(voice: Option<&str>, entry: Option<&VoiceEntry>, instruct: Option<&str>) -> Option<String> {
    static ACCENT_NONE: OnceLock<Regex> = OnceLock::new();
    static ACCENT_RE: OnceLock<Regex> = OnceLock::new();
    static ACCENT_KEPT: OnceLock<Regex> = OnceLock::new();
    static ACCENT_SOFT: OnceLock<Regex> = OnceLock::new();

    let none_re = ACCENT_NONE.get_or_init(|| {
        Regex::new(
            r"(?i)\b(?:no|without|lose|drop|neutral)\s+(?:(?:a|an|any|the|your|her|his|their)\s+)?accent|\b(?:don'?t|do\s+not|never|not)\s+(?:(?:use|do|fake|add|put\s+on|with|have)\s+)?(?:(?:a|an|any)\s+)?accent|\baccent\s*[:=]\s*(?:none|no|neutral|off|plain|standard)\b",
        ).unwrap()
    });
    let acc_re = ACCENT_RE.get_or_init(|| {
        Regex::new(r"(?i)\b((?:[A-Za-z']+[ -]){0,3})accents?\b(\s*[:=]\s*[A-Za-z]+(?:[ -][A-Za-z]+)?)?").unwrap()
    });
    let kept_re = ACCENT_KEPT.get_or_init(|| {
        Regex::new(r"(?i)\b(consistent|steady)\s+(?:[A-Za-z-]+\s+){0,2}accent|accent\s+(?:throughout|(?:[A-Za-z]+\s+){0,2}(?:in|on|for|across|through)\s+(?:every|each|all)\s+(?:sentences?|lines?|chunks?|phrases?|words?))").unwrap()
    });
    let soft_re = ACCENT_SOFT.get_or_init(|| {
        Regex::new(r"(?i)\b(slight|mild|light|faint|subtle|soft)\b[^.!?]*accent").unwrap()
    });

    let ins = instruct.unwrap_or("").trim();
    let accent = if none_re.is_match(ins) {
        String::new()
    } else {
        let mut found = String::new();
        for cap in acc_re.captures_iter(ins) {
            let g1 = cap.get(1).map(|m| m.as_str()).unwrap_or("");
            let mut names = extract_accent_names(g1);
            if names.is_empty() {
                if let Some(g2) = cap.get(2) {
                    let s2 = g2.as_str().trim_start_matches(|c: char| c.is_whitespace() || c == ':' || c == '=');
                    names = extract_accent_names(s2);
                }
            }
            if !names.is_empty() {
                found = names
                    .into_iter()
                    .map(|w| {
                        let mut ch = w.chars();
                        match ch.next() {
                            Some(c) => c.to_uppercase().collect::<String>() + ch.as_str(),
                            None => String::new(),
                        }
                    })
                    .collect::<Vec<_>>()
                    .join(" ");
                break;
            }
            if g1.split(|c| c == ' ' || c == '-').any(|w| ACCENT_NOUN.contains(&w.to_lowercase().as_str())) {
                found = "the same".into();
                break;
            }
        }
        if found.is_empty() {
            if let (Some(vname), Some(e)) = (voice, entry) {
                if !e.accent.is_empty() {
                    found = e.accent.clone();
                } else {
                    let det = voice_detail(vname, &e.voice_id);
                    let lang = det["language"].as_str().unwrap_or("English");
                    if lang != "English" {
                        found = lang.to_string();
                    }
                }
            }
        }
        found
    };

    if accent.is_empty() || kept_re.is_match(ins) {
        return (!ins.is_empty()).then(|| ins.to_string());
    }
    let mut hint = if accent == "the same" {
        "Keep the same accent in every sentence.".to_string()
    } else {
        format!("Keep a strong, consistent {accent} accent in every sentence.")
    };
    if soft_re.is_match(ins) {
        hint = hint.replace("a strong, consistent", "a consistent");
    }
    if ins.is_empty() {
        Some(hint)
    } else if ins.ends_with('.') || ins.ends_with('!') || ins.ends_with('?') {
        Some(format!("{ins} {hint}"))
    } else {
        Some(format!("{ins}. {hint}"))
    }
}

/// How long a segment may run before the engine ends it (`max_audio_s`): 2.5 times a generous estimate of its
/// spoken length, at least 5 s. A stalled line (a long murmur, then zeros) otherwise runs to max_tokens. The estimate
/// reads 14 letters a second, 4 CJK characters a second, and a digit as 3 letters, plus 0.5 s.
pub fn max_audio_s(text: &str) -> f64 {
    let mut s: f64 = 0.5;
    for ch in text.chars() {
        s += if is_cjk(ch) {
            1.0 / 4.0
        } else if ch.is_ascii_digit() {
            3.0 / 14.0
        } else {
            1.0 / 14.0
        };
    }
    (2.5 * s).max(5.0)
}

fn is_cjk(ch: char) -> bool {
    matches!(ch as u32, 0x3040..=0x30FF | 0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xAC00..=0xD7AF | 0xF900..=0xFAFF)
}

/// Split input text by newlines and cap each segment at `max_chars` (600, matching `breeze_tts.py`).
pub fn split_segments(text: &str, max_chars: usize) -> Vec<String> {
    let mut out = Vec::new();
    for line in text.split('\n').map(str::trim).filter(|s| !s.is_empty()) {
        out.extend(split_long_segment(line, max_chars));
    }
    if out.is_empty() && !text.is_empty() {
        out.push(text.to_string());
    }
    out
}

fn split_long_segment(text: &str, max_chars: usize) -> Vec<String> {
    if text.chars().count() <= max_chars {
        return vec![text.to_string()];
    }
    // Split keeping sentence terminators attached
    let mut sentences = Vec::new();
    let mut start = 0;
    for (idx, ch) in text.char_indices() {
        if matches!(ch, '.' | '!' | '?' | '。' | '！' | '？') {
            let end = idx + ch.len_utf8();
            sentences.push(&text[start..end]);
            start = end;
        }
    }
    if start < text.len() {
        sentences.push(&text[start..]);
    }
    let mut chunks = Vec::new();
    let mut cur = String::new();
    for mut sent in sentences {
        while !sent.is_empty() {
            let cur_len = cur.chars().count();
            let sent_len = sent.chars().count();
            if !cur.is_empty() && cur_len + sent_len > max_chars {
                chunks.push(cur.trim().to_string());
                cur.clear();
                sent = sent.trim_start();
                continue;
            }
            let avail = max_chars.saturating_sub(cur_len);
            if sent_len <= avail {
                cur.push_str(sent);
                break;
            }
            // Prefer whitespace boundary in second half of available span
            let byte_limit = sent.char_indices().nth(avail).map(|(i, _)| i).unwrap_or(sent.len());
            let slice = &sent[..byte_limit];
            let split_byte = slice
                .rmatch_indices(char::is_whitespace)
                .next()
                .filter(|(bi, _)| sent[..*bi].chars().count() >= avail / 2)
                .map(|(bi, _)| bi)
                .unwrap_or(byte_limit);
            let combined = format!("{cur}{}", &sent[..split_byte]);
            if !combined.trim().is_empty() {
                chunks.push(combined.trim().to_string());
            }
            cur.clear();
            sent = sent[split_byte..].trim_start();
        }
    }
    if !cur.trim().is_empty() {
        chunks.push(cur.trim().to_string());
    }
    chunks
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn max_audio_s_scales_with_the_text() {
        // the stalled line: about 7 s spoken, so the cap sits well past it and well short of the 28 s it ran
        let line = "About 20 dollars today: 15.28 for code and roughly 5 for the multi-turn run so far.";
        let cap = max_audio_s(line);
        assert!((18.0..22.0).contains(&cap), "{cap}");
        assert_eq!(max_audio_s("Hi."), 5.0);
        // CJK text is read slower per character than Latin text
        assert!(max_audio_s("今天大約花了二十美元") > max_audio_s("abcdefghij"));
        // longer text, longer cap
        assert!(max_audio_s(&line.repeat(3)) > 2.9 * cap - 5.0);
    }

    #[test]
    fn voice_detail_parses_gender_and_language() {
        let d = voice_detail("Diana", "11_stern_military_officer_female");
        assert_eq!(d["gender"], "female");
        assert_eq!(d["language"], "English");
        assert_eq!(d["description"], "stern military officer");

        let d2 = voice_detail("FrenchTeacher", "167_teacher_fr");
        assert_eq!(d2["gender"], "female");
        assert_eq!(d2["language"], "French");
    }

    #[test]
    fn accent_hint_behavior() {
        let fr = VoiceEntry {
            clip_path: PathBuf::from("x.wav"),
            transcript: "hi".into(),
            voice_id: "167_teacher_fr".into(),
            accent: String::new(),
        };
        assert_eq!(
            with_accent_entry(Some("FrenchTeacher"), Some(&fr), None).as_deref(),
            Some("Keep a strong, consistent French accent in every sentence.")
        );
        assert_eq!(
            with_accent_entry(Some("FrenchTeacher"), Some(&fr), Some("no accent")).as_deref(),
            Some("no accent")
        );
        assert_eq!(
            with_accent_entry(Some("Diana"), None, Some("Speak with a slight Irish accent")).as_deref(),
            Some("Speak with a slight Irish accent. Keep a consistent Irish accent in every sentence.")
        );
    }

    #[test]
    fn inside_dir_blocks_traversal() {
        let tmp = std::env::temp_dir().join(format!("eryth_voice_test_{}", std::process::id()));
        let _ = fs::create_dir_all(&tmp);
        let ok_file = tmp.join("ok.wav");
        fs::write(&ok_file, b"RIFF").unwrap();
        assert!(inside_dir(&tmp, "ok.wav").is_some());
        assert!(inside_dir(&tmp, "../etc/passwd").is_none());
        assert!(inside_dir(&tmp, "/etc/passwd").is_none());
        assert!(inside_dir(&tmp, "\\\\server\\share\\a.wav").is_none());
        assert!(inside_dir(&tmp, "ok.wav\0").is_none());
        let _ = fs::remove_dir_all(&tmp);
    }
}
