//! The report's privacy rule (docs/report.md#privacy), failing closed. In every string of the report, each known
//! path (the model dir, the drafters, the drafter cache, the temp dir, the home dir) is marked for its placeholder;
//! the user's and the machine's names go, as whole words; then every token (the text between two spaces) that could
//! name a path (it holds `/`, `\` or a look-alike, plain or encoded (opens_path), or `~` before a name) becomes
//! `<path>` up to its end, unless it matches the small allow-list in allowed(); an https URL on an allowed host keeps
//! at least the host. Quotes do not end a path, since a file name can hold them; the brackets, quotes and labels
//! around it stay (lead, path_end). A user@host or host=NAME becomes `<name>`. When a name cannot be looked up, every
//! free-text field is withheld.

use crate::report::{run, Drafters, PROBE_TIMEOUT};
use serde_json::Value;
use std::ffi::{c_char, CStr};
use std::path::PathBuf;

pub struct Scrub {
    pairs: Vec<(String, String)>,
    /// (name, placeholder), longest first
    names: Vec<(String, &'static str)>,
    /// the name lookups that failed (finding no name is not a failure): free text could hold that name
    unknown: Vec<&'static str>,
}

/// A name of this many characters or fewer (a host "m5" or "max") is also a word of the report ("Apple M4 Max",
/// "min and max"): it is replaced only in free-text fields and only with the same case.
const SHORT_NAME: usize = 3;

/// The fields eryth writes itself from probes and constants, by JSON path (`*`: any array item). Every other field
/// is free text (errors, probe_errors, why, engine and tool text): a short name is replaced only there.
const STRUCTURED: [&str; 22] = [
    "report",
    "eryth/version",
    "eryth/commit",
    "eryth/install",
    "machine/model_id",
    "machine/chip",
    "machine/macos",
    "machine/power",
    "machine/thermal_start",
    "machine/thermal_end",
    "model/hf_repo",
    "model/revision",
    "model/config_sha256",
    "model/mtp/sha256",
    "model/dflash/config_sha256",
    "model/dflash/sha256",
    "sweep/prompt",
    "sweep/prompt_sha256",
    "sweep/rule",
    "sweep/rows/*/mode",
    "sweep/rows/*/args/*",
    "sweep/rows/*/tokens_sha256",
];

impl Scrub {
    pub fn new(model: Option<&std::path::Path>, drafters: &Drafters) -> Scrub {
        let env = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from);
        let mut known: Vec<(PathBuf, &str)> = Vec::new();
        known.extend(model.map(|m| (m.to_path_buf(), "<model>")));
        known.extend(drafters.1.clone().map(|d| (d, "<dflash>")));
        known.extend(drafters.0.clone().map(|m| (m, "<mtp>")));
        known.extend(env("ERYTH_CACHE").map(|c| (c, "<cache>")));
        known.extend(env("TMPDIR").map(|t| (t, "<tmp>")));
        known.push((std::env::temp_dir(), "<tmp>"));
        known.extend(env("HOME").map(|h| (h, "~")));
        let mut unknown = Vec::new();
        let mut entry: libc::passwd = unsafe { std::mem::zeroed() };
        let (mut strs, mut pw) = ([0 as c_char; 16 << 10], std::ptr::null_mut());
        // no entry for this user: pw stays null, and USER or LOGNAME names them
        if unsafe { libc::getpwuid_r(libc::getuid(), &mut entry, strs.as_mut_ptr(), strs.len(), &mut pw) } != 0 {
            unknown.push("getpwuid");
        }
        let pw_str =
            |p: *const c_char| (!p.is_null()).then(|| unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned());
        let (pw_dir, pw_name) =
            if pw.is_null() { (None, None) } else { unsafe { (pw_str((*pw).pw_dir), pw_str((*pw).pw_name)) } };
        known.extend(pw_dir.map(|h| (PathBuf::from(h), "~")));
        let mut names: Vec<(String, &'static str)> = Vec::new();
        let mut buf = [0 as c_char; 256];
        if unsafe { libc::gethostname(buf.as_mut_ptr(), buf.len() - 1) } == 0 {
            let host = unsafe { CStr::from_ptr(buf.as_ptr()) }.to_string_lossy().into_owned();
            names.push((host.split('.').next().unwrap_or("").to_string(), "<host>"));
            names.push((host, "<host>"));
        } else {
            unknown.push("gethostname");
        }
        // the names System Settings shows ("Mac (2)") and Bonjour uses
        for k in ["ComputerName", "LocalHostName"] {
            match run(&["scutil", "--get", k].map(String::from), None, PROBE_TIMEOUT) {
                Ok((0, out, _)) => names.push((out.trim().to_string(), "<host>")),
                // an unset one is an error too, with nothing to hide
                Ok((_, out, err)) if [&out, &err].iter().any(|s| s.trim() == format!("{k}: not set")) => {}
                _ => unknown.push(k),
            }
        }
        for u in [std::env::var("USER").ok(), std::env::var("LOGNAME").ok(), pw_name].into_iter().flatten() {
            names.push((u, "<user>"));
        }
        Scrub { unknown, ..Scrub::with(&known, names) }
    }

    /// each path as given and canonical, longest first (the model dir inside the home dir); "/" and "." never
    pub(crate) fn with(known: &[(PathBuf, &str)], mut names: Vec<(String, &'static str)>) -> Scrub {
        let mut pairs = Vec::new();
        for (p, to) in known {
            for s in [p.clone(), std::fs::canonicalize(p).unwrap_or_else(|_| p.clone())] {
                let s = s.to_string_lossy().trim_end_matches('/').to_string();
                if s.len() > 1 && s.starts_with('/') {
                    pairs.push((s, to.to_string()));
                }
            }
        }
        pairs.sort_by_key(|p| std::cmp::Reverse(p.0.len()));
        names.retain(|(n, _)| !n.trim().is_empty());
        names.sort_by_key(|(n, _)| std::cmp::Reverse(n.chars().count()));
        names.dedup();
        Scrub { pairs, names, unknown: Vec::new() }
    }

    /// Known paths to marks (MARK + index + MARK_END, which no input keeps), then the names when `names` is given
    /// (a short one only when it is true, see SHORT_NAME), then the token rule. The names go before the
    /// placeholders are written, so a name ("model") never changes one.
    fn scrubbed(&self, s: &str, names: Option<bool>) -> String {
        let mut s = s.replace([MARK, MARK_END], "\u{FFFD}");
        for (i, (from, _)) in self.pairs.iter().enumerate() {
            s = replace_path(&s, from, &format!("{MARK}{i}{MARK_END}"));
        }
        for (n, to) in self.names.iter().filter(|_| names.is_some()) {
            let short = n.chars().count() <= SHORT_NAME;
            if !short || names == Some(true) {
                s = replace_word(&s, n, to, short);
            }
        }
        redact(&s, &self.pairs)
    }

    /// One string; `free`: a free-text field (STRUCTURED), withheld whole when a name could not be looked up.
    pub fn text(&self, s: &str, free: bool) -> String {
        if free && !self.unknown.is_empty() {
            return "<withheld>".to_string();
        }
        self.scrubbed(s, Some(free))
    }

    /// Every string value; keys pass the path rule only, so a name ("model", "sweep") never renames a key.
    pub fn value(&self, v: &mut Value) {
        self.walk(v, &mut Vec::new());
        // why free text is withheld, in words of our own
        if let Some(Value::Array(errs)) = v.pointer_mut("/machine/probe_errors") {
            let said = |k: &&str| Value::from(format!("names: {k} failed, so free text is withheld"));
            errs.extend(self.unknown.iter().map(said));
        }
    }

    fn walk(&self, v: &mut Value, at: &mut Vec<String>) {
        match v {
            Value::String(s) => *s = self.text(s, !structured(at)),
            Value::Array(a) => {
                for x in a {
                    at.push("*".into());
                    self.walk(x, at);
                    at.pop();
                }
            }
            Value::Object(o) => {
                *o = std::mem::take(o)
                    .into_iter()
                    .map(|(k, mut x)| {
                        at.push(k.clone());
                        self.walk(&mut x, at);
                        at.pop();
                        (self.scrubbed(&k, None), x)
                    })
                    .collect()
            }
            _ => {}
        }
    }
}

fn structured(at: &[String]) -> bool {
    STRUCTURED.iter().any(|p| {
        let p: Vec<&str> = p.split('/').collect();
        p.len() == at.len() && p.iter().zip(at).all(|(p, a)| *p == "*" || p == a)
    })
}

/// a character that continues a file name: a known path is replaced only where the name ends
fn name_char(c: char) -> bool {
    c.is_alphanumeric() || "._-+@%~".contains(c)
}

/// a known path's mark in Scrub::scrubbed: private-use characters, taken out of the input first
const MARK: char = '\u{E000}';
const MARK_END: char = '\u{E001}';

/// `from` (an absolute path) replaced by `to` wherever it is not the start of a longer name ("/a/b" in "/a/bc")
fn replace_path(s: &str, from: &str, to: &str) -> String {
    let (mut out, mut i) = (String::with_capacity(s.len()), 0);
    while let Some(j) = s[i..].find(from).map(|j| j + i) {
        let k = j + from.len();
        out.push_str(&s[i..j]);
        out.push_str(if s[k..].chars().next().is_some_and(name_char) { from } else { to });
        i = k;
    }
    out.push_str(&s[i..]);
    out
}

/// a quote (ASCII or Unicode, as in macOS's “/a/b”)
fn quote(c: char) -> bool {
    "\"'`«»‹›「」『』".contains(c) || ('\u{2018}'..='\u{201F}').contains(&c)
}

/// punctuation that starts a token and is kept before its `<path>`, as quotes are
const OPEN: &[char] = &['(', '[', '{', '|', '*'];
/// punctuation that ends a token and is kept after its `<path>`, as quotes are
const TRAIL: &[char] = &[',', ';', ':', '.', ')', ']', '}', '!', '?'];

/// Each token of `s` (with marks for the known paths) as the report shows it; the whitespace between tokens stays.
fn redact(s: &str, pairs: &[(String, String)]) -> String {
    let mut out = String::with_capacity(s.len());
    for w in s.split_inclusive(char::is_whitespace) {
        let t = w.trim_end_matches(char::is_whitespace);
        out.push_str(&token(t, pairs));
        out.push_str(&w[t.len()..]);
    }
    out
}

/// '/', '\' and the Unicode characters that look like them
const SLASHES: [char; 16] = [
    '/', '\\', '\u{2041}', '\u{2044}', '\u{2215}', '\u{2216}', '\u{2571}', '\u{2572}', '\u{27CB}', '\u{27CD}',
    '\u{29F5}', '\u{29F8}', '\u{29F9}', '\u{FE68}', '\u{FF0F}', '\u{FF3C}',
];
/// the named HTML entities of SLASHES
const ENTITIES: [&str; 8] =
    ["sol;", "bsol;", "frasl;", "setminus;", "setmn;", "smallsetminus;", "ssetmn;", "Backslash;"];

/// The character that `s` starts with in an encoded form: percent-encoded (`%2F`, `%E2%88%95`, `%u002F`; the `%` may
/// be encoded again, `%252F`), quoted-printable (`=2F`, in capitals: `rev=2f8a` is a hash) or an HTML entity
/// (`&#47;`, `&#x002F;`, `&amp;#47;`; of the named ones only those of ENTITIES, as '/').
fn decoded(s: &str) -> Option<char> {
    let hex = |s: &str| -> Option<u32> {
        s.bytes().all(|b| b.is_ascii_hexdigit()).then(|| u32::from_str_radix(s, 16).ok()).flatten()
    };
    let sep = s.chars().next()?;
    if sep == '&' {
        let mut x = &s[1..];
        while let Some(r) = x.strip_prefix("amp;") {
            x = r;
        }
        let Some(n) = x.strip_prefix('#') else {
            return ENTITIES.iter().any(|e| x.get(..e.len()).is_some_and(|x| x.eq_ignore_ascii_case(e))).then_some('/');
        };
        let (n, radix) = n.strip_prefix(['x', 'X']).map_or((n, 10), |n| (n, 16));
        let end = n.find(|c: char| !c.is_digit(radix)).unwrap_or(n.len());
        return u32::from_str_radix(&n[..end], radix).ok().and_then(char::from_u32);
    }
    if sep != '%' && sep != '=' {
        return None;
    }
    // the bytes of one UTF-8 character
    let (mut x, mut bytes) = (s, Vec::new());
    while bytes.len() < 4 {
        x = x.strip_prefix(sep)?;
        while let Some(r) = x.strip_prefix("25").filter(|_| sep == '%') {
            x = r;
        }
        if let Some(u) = x.strip_prefix(['u', 'U']).filter(|_| sep == '%' && bytes.is_empty()) {
            return char::from_u32(hex(u.get(..4)?)?);
        }
        let two = x.get(..2).filter(|h| sep == '%' || !h.contains(|c: char| c.is_ascii_lowercase()))?;
        bytes.push(hex(two)? as u8);
        if let Ok(c) = std::str::from_utf8(&bytes) {
            return c.chars().next();
        }
        x = &x[2..];
    }
    None
}

/// whether a path could start at `s`: a known path's mark; one of SLASHES, plain or encoded (decoded()); an encoded
/// `~`, or `~` before a name (`~bob`, `~_bob`, `~.ssh`) or a name's placeholder
fn opens_path(s: &str) -> bool {
    let mut c = s.chars();
    match c.next() {
        Some(x) if x == MARK || SLASHES.contains(&x) => true,
        // not "~10 s"; "~<user>" once named
        Some('~') => match c.next() {
            Some('.') => c.next().is_some_and(char::is_alphabetic),
            x => x.is_some_and(|x| x.is_alphabetic() || x == '_' || x == '<'),
        },
        _ => decoded(s).is_some_and(|x| x == '~' || SLASHES.contains(&x)),
    }
}

/// where the first path of `t` could start
fn opener(t: &str) -> Option<usize> {
    t.char_indices().map(|(i, _)| i).find(|&i| opens_path(&t[i..]))
}

/// How much of a token stays before its path, URL or name: the brackets and quotes it starts with, then labels
/// (`NSFilePath=`, `file:`, `"path":`, `open(`), if right after the last label comes an absolute path, an allowed
/// URL or ratio, or, after a `=`, a user@host. Before anything else a label could be the start of the path's first
/// name ("Client(AcmeCorp)/x", "AcmeCorp:Inc/x"), so it goes with the path.
fn lead(t: &str) -> usize {
    let opening = |mut i: usize| {
        while let Some(c) = t[i..].chars().next() {
            // "<https://...>" and "<‹/a›>", but not "<user>/x"
            let angle = c == '<' && (t[i + 1..].starts_with(quote) || url(&t[i + 1..]).is_some());
            if !(angle || quote(c) || OPEN.contains(&c)) {
                break;
            }
            i += c.len_utf8();
        }
        i
    };
    let start = opening(0);
    let (mut i, mut last, mut colon) = (start, ' ', false);
    while url(&t[i..]).is_none() {
        let n = t[i..].find(|c: char| !c.is_ascii_alphanumeric() && c != '-' && c != '_').unwrap_or(0);
        let after = t[i + n..].strip_prefix(quote).unwrap_or(&t[i + n..]);
        let quoted = after.len() < t.len() - i - n;
        let Some(sep) = after.chars().next().filter(|c| "=:(".contains(*c) && n > 0 && !opens_path(after)) else {
            break;
        };
        // one bare "NAME:" only: "a:b:/x" reads like a classic Mac path
        if sep == ':' && !quoted && std::mem::replace(&mut colon, true) {
            break;
        }
        let key = &t[i..i + n];
        (i, last) = (opening(t.len() - after.len() + 1), sep);
        if sep != '(' && names_someone(key) {
            break;
        }
    }
    let rest = &t[i..];
    let at = || last == '=' && rest[..opener(rest).unwrap_or(rest.len())].contains('@');
    let stays = opens_path(rest) || url(rest).is_some() || at() || allowed(&rest[..path_end(&t[..i], rest)]);
    if stays {
        i
    } else {
        start
    }
}

/// where the path of `rest` ends: before the punctuation and quotes that end a token (and the `>` of a `<` in its
/// lead), but "<model>/.." is a path, not its end
fn path_end(lead: &str, rest: &str) -> usize {
    let ends = |c: char| TRAIL.contains(&c) || quote(c) || (c == '>' && lead.contains('<'));
    let end = rest.trim_end_matches(ends).len();
    if rest[end..].contains("..") {
        rest.trim_end_matches(|c| c != '.' && ends(c)).len()
    } else {
        end
    }
}

/// a token's lead, its path (or name) and the punctuation after it
fn parts(t: &str) -> (&str, &str, &str) {
    let (lead, rest) = t.split_at(lead(t));
    let (core, trail) = rest.split_at(path_end(lead, rest));
    (lead, core, trail)
}

/// `t` cut at the quotes that open or close a string in it (`{"unit":"tok/s","n":1}`), not at one inside a name
/// ("O'Brien")
fn strings(t: &str) -> Vec<&str> {
    let (mut out, mut from, mut prev) = (Vec::new(), 0, None);
    for (i, c) in t.char_indices() {
        let after = &t[i + c.len_utf8()..];
        let opens = prev.is_none_or(|p| quote(p) || OPEN.contains(&p) || "=:,;<".contains(p));
        let closes = after.trim_start_matches('.').is_empty()
            || after.starts_with(|c| quote(c) || c == '>' || (c != '.' && TRAIL.contains(&c)));
        if quote(c) && (opens || closes) {
            out.push(&t[from..i]);
            from = i + c.len_utf8();
        }
        prev = Some(c);
    }
    out.push(&t[from..]);
    out
}

fn token(t: &str, pairs: &[(String, String)]) -> String {
    // every string in it that could hold a path is on the allow-list
    if strings(t).into_iter().all(|p| opener(p).is_none() || allowed(parts(p).1)) {
        return hide_names(t);
    }
    let (lead, core, trail) = parts(t);
    match url(core) {
        // an allowed host with another path: the host stays, and all that follows it is one path
        Some((_, head, _)) => format!("{lead}{head}/<path>{trail}"),
        None => format!("{lead}{}{trail}", shown(core, pairs)),
    }
}

/// whether `key` (of `key=value`) labels a user or a machine: host, remote_host, HOSTNAME, user, ...
fn names_someone(key: &str) -> bool {
    let last = key.rsplit(|c: char| !c.is_ascii_alphanumeric()).next().unwrap_or("");
    ["host", "hostname", "user", "username"].iter().any(|k| last.eq_ignore_ascii_case(k))
}

/// whether `t` holds a user@host; a count, a size or a version after the '@' is no host (decode@2K, qwen4@0.4.1)
fn holds_user_at_host(t: &str) -> bool {
    t.match_indices('@').any(|(i, _)| {
        let user = t[..i].trim_end_matches(quote).chars().next_back();
        let host = t[i + 1..].trim_start_matches(quote);
        let host = &host[..host.find(|c: char| quote(c) || ",;:)]}>".contains(c)).unwrap_or(host.len())];
        let n = host.trim_end_matches(TRAIL);
        let n: Vec<&str> = n.strip_suffix(['k', 'K', 'm', 'M', 'g', 'G']).unwrap_or(n).split('.').collect();
        let number = n.len() <= 3 && n.iter().all(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()));
        user.is_some_and(|c| !OPEN.contains(&c) && !"=:,;<".contains(c))
            && host.starts_with(|c: char| c.is_alphanumeric() || c == '[' || c == '<')
            && !number
    })
}

/// A token that holds no path, with a name of another user or machine as `<name>` where its form says it is one:
/// user@host, or what follows `host=`, `hostname=`, `user=` or `username=` (or `:`), unless that is this machine's
/// loopback name, a number, a constant or a placeholder.
fn hide_names(t: &str) -> String {
    const PLAIN: [&str; 9] = ["localhost", "127.0.0.1", "0.0.0.0", "true", "false", "none", "null", "<host>", "<user>"];
    let named = |lead: &str, rest: &str| format!("{lead}<name>{}", &rest[path_end(lead, rest)..]);
    if holds_user_at_host(t) {
        let (lead, rest) = t.split_at(lead(t));
        return named(lead, rest);
    }
    for (i, _) in t.match_indices(['=', ':']).filter(|(i, _)| names_someone(t[..*i].trim_end_matches(quote))) {
        let rest = t[i + 1..].trim_start_matches(quote);
        let value = rest.split(|c| quote(c) || ",;:&)]}".contains(c)).next().unwrap_or("");
        if !value.bytes().all(|b| b.is_ascii_digit()) && !PLAIN.iter().any(|p| value.eq_ignore_ascii_case(p)) {
            return named(&t[..t.len() - rest.len()], rest);
        }
    }
    t.to_string()
}

/// A token's path part: a known path's placeholder keeps one file name after it (`<model>/config.json`; nothing
/// after `~`), an allowed() token stays, anything else is `<path>`.
fn shown(core: &str, pairs: &[(String, String)]) -> String {
    let Some(r) = core.strip_prefix(MARK) else {
        return if allowed(core) { core.to_string() } else { "<path>".to_string() };
    };
    let close = r.find(MARK_END).expect("a mark is closed");
    let to = &pairs[r[..close].parse::<usize>().expect("a mark holds its index")].1;
    let tail = &r[close + MARK_END.len_utf8()..];
    let one_name = tail.strip_prefix('/').is_some_and(|n| {
        n.is_empty() || (n != "." && n != ".." && n.chars().all(|c| c.is_ascii_alphanumeric() || "._-+@".contains(c)))
    });
    match tail {
        "" => to.clone(),
        "/" => format!("{to}/"),
        _ if one_name && to != "~" => format!("{to}{tail}"),
        _ if tail.starts_with('/') => format!("{to}/<path>"),
        _ => "<path>".to_string(),
    }
}

/// ratios of these units: tok/s, GB/s, ~10/s, J/tok
const UNIT_TOP: [&str; 14] = ["tok", "tokens", "B", "KB", "MB", "GB", "KiB", "MiB", "GiB", "J", "W", "ms", "s", "req"];
const UNIT_PER: [&str; 8] = ["s", "ms", "tok", "token", "J", "W", "run", "step"];
/// words with a slash in eryth's and the engine's own text
const WORDS: [&str; 9] = [
    "draft/verify",
    "accepted/drafted",
    "prefill/decode",
    "application/json",
    "text/event-stream",
    "and/or",
    "n/a",
    "N/A",
    "I/O",
];
/// the only URLs kept: https on these hosts, and of their paths only eryth's pages and REPO_ORGS's (allowed())
const URL_HOSTS: [&str; 2] = ["huggingface.co", "github.com"];
const ERYTH_PAGES: [&str; 2] = ["/druse-ai/eryth", "/druse-ai/eryth/issues"];
/// Hugging Face orgs whose repo ids (ORG/NAME) stay: those of the models eryth runs (Qwen4's MLX snapshots, Muse
/// Glimmer's INT4 checkpoint and its drafter)
const REPO_ORGS: [&str; 2] = ["mlx-community", "meta-models"];

/// `t` as an https URL on URL_HOSTS: (the host, "https://HOST" as written, what follows: nothing or from a '/')
fn url(t: &str) -> Option<(&'static str, &str, &str)> {
    URL_HOSTS.iter().find_map(|&h| {
        let n = "https://".len() + h.len();
        let (head, path) = (t.get(..n)?, &t[n..]);
        let is = head.eq_ignore_ascii_case(&format!("https://{h}")) && (path.is_empty() || path.starts_with('/'));
        is.then_some((h, head, path))
    })
}

/// The allow-list: a token holding a `/` that names no path. Slashes alone ("accepted / drafted"), WORDS, a
/// fraction (1/2, ~2/3), a unit ratio (tok/s, ~10/s, 5GB/s), eryth or a version over a version (eryth/0.4.1,
/// v0.1/0.2), a repo id ORG/NAME of REPO_ORGS, and an https URL on URL_HOSTS that is the host alone, one of
/// ERYTH_PAGES on github.com, or an org or repo id of REPO_ORGS on huggingface.co.
fn allowed(t: &str) -> bool {
    let num = |s: &str| {
        !s.is_empty()
            && s.split('.').count() <= 2
            && s.split('.').all(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()))
    };
    let version = |s: &str| {
        let s = s.strip_prefix('v').unwrap_or(s);
        s.split('.').count() >= 2 && s.split('.').all(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()))
    };
    let ident = |s: &str| {
        s.chars().next().is_some_and(|c| c.is_ascii_alphabetic())
            && s.chars().all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c))
    };
    let rate = |s: &str| {
        let (n, u) = s.split_at(s.find(|c: char| !c.is_ascii_digit() && c != '.').unwrap_or(s.len()));
        (n.is_empty() || num(n)) && (u.is_empty() || UNIT_TOP.contains(&u)) && !s.is_empty()
    };
    let repo =
        |s: &str| REPO_ORGS.iter().any(|o| s.strip_prefix(o).and_then(|n| n.strip_prefix('/')).is_some_and(ident));
    if t.contains([MARK, MARK_END]) {
        return false;
    }
    if let Some((host, _, path)) = url(t) {
        // any other path, or a query, can hold a private path
        let p = path.strip_suffix('/').unwrap_or(path);
        return p.is_empty()
            || match host {
                "github.com" => ERYTH_PAGES.contains(&p),
                _ => p.strip_prefix('/').is_some_and(|r| REPO_ORGS.contains(&r) || repo(r)),
            };
    }
    if t.chars().all(|c| c == '/') || WORDS.contains(&t) || repo(t) {
        return true;
    }
    let Some((a, b)) = t.split_once('/') else { return false };
    if b.contains(['/', '\\', '~', '%']) || a.contains(['\\', '%']) {
        return false;
    }
    let n = a.strip_prefix('~').unwrap_or(a);
    (num(n) && num(b)) || (rate(n) && UNIT_PER.contains(&b)) || ((version(a) || a == "eryth") && version(b))
}

/// `word` replaced where it is not part of a longer name (letters, digits, '-', '_' around it); `case`: only with
/// the same case, else case ignored. Compared character by character in `s` itself: lowercasing can change a text's
/// byte length (the Kelvin sign).
pub(crate) fn replace_word(s: &str, word: &str, to: &str, case: bool) -> String {
    if word.is_empty() {
        return s.to_string();
    }
    let part =
        |c: Option<char>| c.is_some_and(|c| c.is_alphanumeric() || "-_".contains(c) || c == MARK || c == MARK_END);
    let same = |a: char, b: char| a == b || (!case && a.to_lowercase().eq(b.to_lowercase()));
    let (mut out, mut i, mut j) = (String::with_capacity(s.len()), 0, 0);
    while let Some(c) = s[j..].chars().next() {
        let mut m = s[j..].chars();
        if word.chars().all(|w| m.next().is_some_and(|c| same(c, w))) {
            let k = s.len() - m.as_str().len();
            if !part(s[..j].chars().next_back()) && !part(s[k..].chars().next()) {
                out.push_str(&s[i..j]);
                out.push_str(to);
                (i, j) = (k, k);
                continue;
            }
        }
        j += c.len_utf8();
    }
    out.push_str(&s[i..]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::report::sh;
    use serde_json::json;

    fn scrub(names: &[(&str, &'static str)]) -> Scrub {
        let p = PathBuf::from;
        let known = [
            (p("/Volumes/D/m"), "<model>"),
            (p("/Volumes/D/c/df"), "<dflash>"),
            (p("/Volumes/D/c"), "<cache>"),
            (p("/h/me"), "~"),
            (p("/t/T"), "<tmp>"),
            (p("/"), "x"),
        ];
        Scrub::with(&known, names.iter().map(|(n, t)| (n.to_string(), *t)).collect())
    }

    #[test]
    fn known_paths_then_every_other_path() {
        let s = scrub(&[]);
        let t = |x: &str| s.text(x, true);
        assert_eq!(
            t("/Volumes/D/m/x and /Volumes/D/c/df/config.json, /Volumes/D/c/h.st"),
            "<model>/x and <dflash>/config.json, <cache>/h.st"
        );
        assert_eq!(t("open /h/me: no; /h/med/a"), "open ~: no; <path>");
        assert_eq!(
            t("/Users/b/z '/var/folders/x/T/eryth-report-1/ids.txt' (/Users/Shared/q)"),
            "<path> '<path>' (<path>)"
        );
        assert_eq!(
            t("dflash: malformed /Volumes/Secret Disk/eryth-cache/config.json: bad"),
            "dflash: malformed <path> <path>: bad"
        );
        assert_eq!(t("cfg=/etc/x:/opt/y"), "cfg=<path>");
        assert_eq!(
            t("The file \u{201c}/Volumes/S/x\u{201d} couldn\u{2019}t be opened"),
            "The file \u{201c}<path>\u{201d} couldn\u{2019}t be opened"
        );
        assert_eq!(t("url file:///Volumes/S/m/ and FILE://localhost/a"), "url file:<path> and FILE:<path>");
        assert_eq!(
            t("UserInfo={NSFilePath=/q/r, NSURL=file:///q/}"),
            "UserInfo={NSFilePath=<path>, NSURL=file:<path>}"
        );
        assert_eq!(
            t("\u{ab}/q\u{bb} <\u{2039}/q\u{203a}> |/q a *//q"),
            "\u{ab}<path>\u{bb} <\u{2039}<path>\u{203a}> |<path> a *<path>"
        );
        assert_eq!(t("~/S/x, ~bob/x and \u{2018}~/y\u{2019}"), "<path>, <path> and \u{2018}<path>\u{2019}");
        // a mark in the input is not taken for one of the scrubber's; text that only looks like a placeholder is
        // not one
        assert_eq!(t("\u{e000}0\u{e001}/x"), "<path>");
        assert_eq!(t("~/a, <model>/b"), "<path>, <path>");
        assert_eq!(t("/h/me/a.json, /Volumes/D/m"), "~/<path>, <model>");
    }

    #[test]
    fn a_placeholder_keeps_one_file_name_and_nothing_after_home() {
        let s = scrub(&[]);
        let t = |x: &str| s.text(x, true);
        assert_eq!(t("/t/T/x/Users/bob"), "<tmp>/<path>");
        assert_eq!(t("/Volumes/D/m/../../../../Users/bob/x"), "<model>/<path>");
        assert_eq!(t("/Volumes/D/m/.."), "<model>/<path>");
        assert_eq!(t("/h/me/work/AcmeCorp/secret.txt; /h/me/AcmeCorp, /h/me/"), "~/<path>; ~/<path>, ~/");
        assert_eq!(t("/t/T/eryth-x.txt /Volumes/D/m/config.json: bad"), "<tmp>/eryth-x.txt <model>/config.json: bad");
        assert_eq!(t("/Volumes/D/m:/Volumes/D/c"), "<path>");
        assert_eq!(t("/t/T/a%2Fb /t/T/~bob"), "<tmp>/<path> <tmp>/<path>");
    }

    #[test]
    fn a_path_glued_to_a_word_is_a_path() {
        let s = scrub(&[]);
        for x in ["x/tmp/alice/y", "2/tmp/alice", "dir/opt/alice/x", "a/Users/bob/x", "c/private/t", "ab/Volumes/D/m"] {
            assert_eq!(s.text(x, true), "<path>", "{x}");
        }
    }

    #[test]
    fn encoded_relative_and_tilde_paths_and_the_user_name() {
        let s = scrub(&[("alice", "<user>"), ("bo", "<user>")]);
        for x in [
            "%2FUsers%2Fbob",
            "%2fUsers",
            "\\u002fUsers\\u002fbob",
            "Users/alice/x",
            "../../bob/models/x",
            "./alice/x",
            "~bob",
            "x%5Cy",
            "%7Ebob",
        ] {
            assert_eq!(s.text(x, true), "<path>", "{x}");
        }
        assert_eq!(s.text("C:\\Users\\bob ~alice.", true), "C:<path> <path>.");
        assert_eq!(
            s.text("alice ran it as Alice; alice2 and my-alice stay; bo, Bo", true),
            "<user> ran it as <user>; alice2 and my-alice stay; <user>, Bo"
        );
    }

    #[test]
    fn short_host_names_go_in_free_text_only_and_with_their_case() {
        let s = scrub(&[("m5", "<host>"), ("max", "<host>"), ("ws", "<host>"), ("mac (2)", "<host>")]);
        assert_eq!(
            s.text("eryth: on m5: ids; max, ws. on mac (2) and MAX-1", true),
            "eryth: on <host>: ids; <host>, <host>. on <host> and MAX-1"
        );
        assert_eq!(s.text("Apple M4 Max, M5 Max 2K, max-context", true), "Apple M4 Max, M5 Max 2K, max-context");
        let mut v = json!({"machine": {"chip": "Apple M4 Max", "probe_errors": ["m5 max"], "model_id": "m5"},
                           "sweep": {"rule": "median, min and max", "rows": [{"mode": "max", "errors": ["on max"]}]}});
        s.value(&mut v);
        assert_eq!(
            v,
            json!({"machine": {"chip": "Apple M4 Max", "probe_errors": ["<host> <host>"], "model_id": "m5"},
                   "sweep": {"rule": "median, min and max", "rows": [{"mode": "max", "errors": ["on <host>"]}]}})
        );
    }

    #[test]
    fn the_machine_names_are_all_looked_up() {
        let s = Scrub::new(None, &(None, None));
        let mut want = Vec::new();
        for k in ["ComputerName", "LocalHostName"] {
            match sh(&["scutil", "--get", k], None) {
                Ok(n) if !n.trim().is_empty() => want.push(n.trim().to_string()),
                _ => eprintln!("SKIP: {k} is not set on this Mac: its lookup is not tested"),
            }
        }
        let user = std::env::var("USER").unwrap_or_default();
        for n in want.iter().chain([&user]).filter(|n| !n.is_empty()) {
            assert!(s.names.iter().any(|(x, _)| x == n), "{n:?} is not among the names removed");
        }
    }

    #[test]
    fn no_more_than_a_path_is_taken() {
        let s = scrub(&[]);
        let keep = "tok/s, 1/2 ~2/3 ~1/2 ~10/s (~3/4) 5GB/s draft/verify accepted/drafted accepted / drafted v0.1/0.2 \
                    eryth/0.4.1 application/json mlx-community/Qwen4 mlx-community/Qwen4-35B-A3B-4bit \
                    meta-models/Muse-Glimmer-1.5-30B-INT4-assistant \
                    https://huggingface.co/mlx-community (https://github.com/druse-ai/eryth/issues). // note";
        assert_eq!(s.text(keep, true), keep);
        // other orgs, and a repo id with more after it, are paths
        assert_eq!(s.text("alice/Muse-Glimmer meta-models/x/y meta-models/ meta-modelsx/y", true), "<path> <path> <path> <path>");
        assert_eq!(
            s.text("smb://nas/x afp://nas/y then vnc://nas end", true),
            "smb:<path> afp:<path> then vnc:<path> end"
        );
        assert_eq!(s.text("/a/b c d/e f", true), "<path> c <path> f");
    }

    #[test]
    fn only_https_urls_on_the_allowed_hosts_stay() {
        let s = scrub(&[]);
        for (x, want) in [
            ("http://alices-nas.local:8080/models", "http:<path>"),
            ("https://alices-nas.local/x", "https:<path>"),
            ("https://github.com.evil.example/x", "https:<path>"),
            ("https://github.com@nas/x", "https:<path>"),
            ("HTTP://a.b/c", "HTTP:<path>"),
            ("https://github.com,/Volumes/Secret", "https:<path>"),
        ] {
            assert_eq!(s.text(x, true), want, "{x}");
        }
    }

    #[test]
    fn an_allowed_url_keeps_its_host_and_only_an_allow_listed_path() {
        let s = scrub(&[]);
        // kept whole: the host alone, eryth's own pages, the orgs and repo ids that stay outside a URL too
        let keep = "https://github.com https://huggingface.co/ HTTPS://GitHub.com/druse-ai/eryth/ \
                    (https://github.com/druse-ai/eryth/issues). https://huggingface.co/mlx-community \
                    https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4";
        assert_eq!(s.text(keep, true), keep);
        for (x, want) in [
            ("https://github.com/x/Users/me/y", "https://github.com/<path>"),
            ("https://github.com/x,/Volumes/Secret/AcmeCorp", "https://github.com/<path>"),
            ("(https://github.com/x)/Volumes/Secret", "(https://github.com/<path>"),
            ("https://huggingface.co/A/p?dir=/Volumes/Secret", "https://huggingface.co/<path>"),
            ("https://github.com/druse-ai/eryth,/Volumes/Secret", "https://github.com/<path>"),
            ("https://github.com/druse-ai/eryth/Users/me", "https://github.com/<path>"),
            ("https://huggingface.co/mlx-community/Qwen4?dir=/Volumes/Secret", "https://huggingface.co/<path>"),
            ("see https://github.com/x).", "see https://github.com/<path>)."),
            // a known path inside an allowed URL goes with the rest of it
            ("https://github.com/x/h/me/y", "https://github.com/<path>"),
        ] {
            assert_eq!(s.text(x, true), want, "{x}");
        }
    }

    #[test]
    fn a_lead_that_names_a_user_or_a_machine_goes_with_its_path() {
        let s = scrub(&[]);
        for (x, want) in [
            ("bob@nas.local:/v/m", "<path>"),
            ("nas.local:8080/m", "<path>"),
            ("(bob@nas:/v/m).", "(<path>)."),
            ("rsync=bob@10.0.0.7:/v/m", "rsync=<path>"),
            ("192.168.1.5:/share", "<path>"),
        ] {
            assert_eq!(s.text(x, true), want, "{x}");
        }
    }

    #[test]
    fn a_name_over_a_version_stays_only_for_eryth() {
        let s = scrub(&[]);
        let keep = "eryth/0.4.1 v0.1/0.2 1.0/2.1";
        assert_eq!(s.text(keep, true), keep);
        for x in ["bob/2.0", "AcmeCorp/1.2", "secret.project/1.0", "nas.local/2.0"] {
            assert_eq!(s.text(x, true), "<path>", "{x}");
        }
    }

    #[test]
    fn other_ways_to_write_a_separator_and_tilde_names_are_paths() {
        let s = scrub(&[]);
        for (x, want) in [
            ("%252FUsers%252Fbob", "<path>"),
            ("%25252Fx", "<path>"),
            ("x%255Cy", "<path>"),
            ("&#47;Users&#47;bob", "<path>"),
            ("&#x2F;Users", "<path>"),
            ("&sol;Users&sol;bob", "<path>"),
            ("\u{2215}Users\u{2215}bob", "<path>"),
            ("\u{ff0f}Users", "<path>"),
            ("C:\u{ff3c}Users", "C:<path>"),
            ("~.ssh", "<path>"),
            ("~_bob", "<path>"),
        ] {
            assert_eq!(s.text(x, true), want, "{x}");
        }
        let keep = "about ~10 s, ~.5x, 100%25 done, AT&T";
        assert_eq!(s.text(keep, true), keep);
    }

    #[test]
    fn a_quote_inside_a_path_does_not_end_it() {
        let s = scrub(&[]);
        for (x, want) in [
            ("/Volumes/Backup/O'Brien-contract.pdf", "<path>"),
            ("/Volumes/Backup/O\u{2019}Brien-contract.pdf", "<path>"),
            ("/h/me/Kim's-taxes.pdf", "~/<path>"),
            ("/h/me's/x", "<path>"),
            ("/Volumes/D/m/Kim's.txt", "<model>/<path>"),
            ("/Volumes/X/client\u{ab}Acme\u{bb}", "<path>\u{bb}"),
            ("/Volumes/X/\u{ab}Acme\u{bb}.secret.pdf", "<path>"),
            ("/Volumes/X/a`Acme`.pdf", "<path>"),
            ("/Volumes/X/\"Acme\"/x.pdf:", "<path>:"),
            ("/Volumes/X/a''Acme.pdf", "<path>"),
            ("'/Volumes/X/Kim',Acme.pdf'", "'<path>'"),
            ("I/O'Brien-contract.pdf", "<path>"),
            // the quotes around a path stay
            ("open '/Volumes/X/O'Brien.pdf': no", "open '<path>': no"),
            ("'cp /a/b' `/a/b`, (\u{201c}/a/b\u{201d}).", "'cp <path>' `<path>`, (\u{201c}<path>\u{201d})."),
            ("{\"path\":\"/a/O'Brien\"}", "{\"path\":\"<path>\"}"),
            ("'/Volumes/D/m/..'", "'<model>/<path>'"),
        ] {
            assert_eq!(s.text(x, true), want, "{x}");
        }
        let keep = "{\"unit\":\"tok/s\",\"x\":1} 'and/or', \"https://github.com/druse-ai/eryth\" couldn't";
        assert_eq!(s.text(keep, true), keep);
    }

    #[test]
    fn every_encoded_slash_is_a_separator() {
        let s = scrub(&[]);
        for x in [
            "&#047;Users&#047;bob",
            "&#x002F;Users",
            "&#X5c;Users",
            "&#47Users",
            "&amp;#47;Users",
            "&amp;sol;Users",
            "&frasl;Users",
            "&setminus;Users",
            "&#8260;Users",
            "&#126;bob",
            "%u002FUsers%u002Fbob",
            "%25u002FUsers",
            "%u2215Users",
            "%E2%88%95Users",
            "%25E2%2581%2584Users",
            "%EF%BC%8FUsers",
            "=2FUsers=2Fbob",
            "bob=2Fsecret",
            "bob=5Csecret",
            "=E2=81=84Users",
            "bob\u{29f5}x",
            "bob\u{2216}x",
            "bob\u{fe68}x",
            "bob\u{29f9}x",
            "bob\u{2571}x",
            "bob\u{2572}x",
            "bob\u{27cb}x",
            "bob\u{27cd}x",
        ] {
            assert_eq!(s.text(x, true), "<path>", "{x}");
        }
        let keep = "R&D &amp; &#39;x&#39; 100%25 %u0041 rev=2f8a11 rev=5c01 ctx=2K n=20 %E2%82%AC =E2=82=AC &# %u =";
        assert_eq!(s.text(keep, true), keep);
    }

    #[test]
    fn a_path_starts_at_the_start_of_its_first_name() {
        let s = scrub(&[]);
        for (x, want) in [
            ("AcmeCorp,Inc/contracts/x.pdf", "<path>"),
            ("Client(AcmeCorp)/x", "<path>"),
            ("(Client(AcmeCorp)/x)", "(<path>)"),
            ("AcmeCorp,/x", "<path>"),
            ("AcmeCorp;Inc/x", "<path>"),
            ("AcmeCorp|Inc/x", "<path>"),
            ("AcmeCorp*Inc/x", "<path>"),
            ("AcmeCorp[1]/x", "<path>"),
            ("AcmeCorp{1}/x", "<path>"),
            ("AcmeCorp:Inc/x", "<path>"),
            ("AcmeCorp=Inc/x", "<path>"),
            ("Macintosh:Users:/x", "<path>"),
            // a label before an absolute path, and the brackets around a path, stay
            ("open(/a/b): dlopen(/a/b, 1)", "open(<path>): dlopen(<path>, 1)"),
            ("UserInfo={NSFilePath=/q/r}", "UserInfo={NSFilePath=<path>}"),
            ("--out=/a/b [file:///a/b] (a/b)", "--out=<path> [file:<path>] (<path>)"),
            ("n=1/2 (rate:5tok/s)", "n=1/2 (rate:5tok/s)"),
        ] {
            assert_eq!(s.text(x, true), want, "{x}");
        }
    }

    #[test]
    fn an_allowed_url_stays_after_a_label() {
        let s = scrub(&[]);
        let keep = "url=https://github.com/druse-ai/eryth, see:https://github.com/druse-ai/eryth/issues \
                    {\"url\":\"https://huggingface.co/mlx-community/Qwen4\"} <https://github.com/druse-ai/eryth> \
                    eryth(https://github.com/druse-ai/eryth).";
        assert_eq!(s.text(keep, true), keep);
        for (x, want) in [
            ("url=https://github.com/x/Volumes/Secret", "url=https://github.com/<path>"),
            ("url=https://nas.local/x", "url=https:<path>"),
            ("AcmeCorp,https://github.com/druse-ai/eryth", "<path>"),
            ("url=https://github.com/druse-ai/eryth'Acme", "url=https://github.com/<path>"),
        ] {
            assert_eq!(s.text(x, true), want, "{x}");
        }
    }

    #[test]
    fn another_users_or_machines_name_goes_where_its_form_says_so() {
        let s = scrub(&[("alice", "<user>")]);
        for (x, want) in [
            ("ssh bob@nas.local failed", "ssh <name> failed"),
            ("ssh (bob@nas), 'bob@10.0.0.7':", "ssh (<name>), '<name>':"),
            ("alice@bobs-nas to=bob@nas.local:22", "<name> to=<name>"),
            ("bob@[fe80::1] jose\u{301}@nas b@2nas", "<name>] <name> <name>"),
            ("host=bobs-nas.local", "host=<name>"),
            (
                "--host=nas, HOSTNAME=nas; user=bob username:bob",
                "--host=<name>, HOSTNAME=<name>; user=<name> username:<name>",
            ),
            ("{\"host\":\"nas\"} host='nas'", "{\"host\":\"<name>\"} host='<name>'"),
            ("port=1,host=nas,x=2", "port=1,host=<name>"),
            ("host=127.0.0.1,user=bob", "host=127.0.0.1,user=<name>"),
            ("host=nas:/x", "<path>"),
            ("host=/x", "host=<path>"),
        ] {
            assert_eq!(s.text(x, true), want, "{x}");
        }
        let keep = "decode@2K 128@2 qwen4@0.4.1 @ @x x@ host=127.0.0.1:8080 host=localhost user=501 host= host: \
                    per-user:3 user=null";
        assert_eq!(s.text(keep, true), keep);
        assert_eq!(s.text("user=alice", true), "user=<user>");
    }

    #[test]
    fn the_documented_limits_are_the_scrubbers() {
        let doc = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../docs/report.md")).unwrap();
        let s = scrub(&[("jos\u{e9}", "<user>")]);
        for (text, shown) in [
            ("/Volumes/Disk/My File.txt", "<path> File.txt"),
            ("/Volumes/Client AcmeCorp Data/x", "<path> AcmeCorp <path>"),
            ("nas:/x", "nas:<path>"),
        ] {
            assert_eq!(s.text(text, true), shown);
            let said = doc.contains(&format!("`{text}`")) && doc.contains(&format!("`{shown}`"));
            assert!(said, "docs/report.md#privacy does not say that {text} gives {shown}");
        }
        for text in [
            "Macintosh HD:Users:bob:secret",
            "AcmeCorp.pdf",
            "no route to bobs-nas.local",
            "host: nas",
            "10.0.0.7",
            "bob%40nas.local",
            "=2f",
        ] {
            assert_eq!(s.text(text, true), text);
            let said = doc.contains(&format!("`{text}`"));
            assert!(said, "docs/report.md#privacy does not say that {text} stays");
        }
        // the user's name in NFC and in NFD
        assert_eq!(s.text("jos\u{e9} jose\u{301}", true), "<user> jose\u{301}");
        assert!(doc.contains("NFD"));
    }

    #[test]
    fn every_preset_reason_stays() {
        // every string literal of every why_ assignment in src/presets.mm, on a Mac whose short names are words a
        // reason could use
        let src = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../src/presets.mm")).unwrap();
        let mut reasons = Vec::new();
        for (i, _) in src.match_indices(".why_") {
            let rhs = src[i + 1..].trim_start_matches(|c: char| c == '_' || c.is_alphanumeric()).trim_start();
            let Some(rhs) = rhs.strip_prefix("+=").or_else(|| rhs.strip_prefix('=').filter(|r| !r.starts_with('=')))
            else {
                continue;
            };
            // the string literals up to the statement's ';'
            let (mut lit, mut chars) = (None::<String>, rhs.chars());
            while let Some(c) = chars.next() {
                match (&mut lit, c) {
                    (None, ';') => break,
                    (None, '"') => lit = Some(String::new()),
                    (Some(l), '\\') => l.extend(chars.next()),
                    (Some(_), '"') => reasons.push(lit.take().unwrap()),
                    (Some(l), c) => l.push(c),
                    (None, _) => {}
                }
            }
        }
        reasons.push("capped by memory: working set 40.0 GB - weights 18.5 GB - reserve 4.0 GB, 16-bit KV".into());
        assert!(reasons.len() >= 14, "{reasons:?}");
        let s =
            scrub(&[("m5", "<host>"), ("max", "<host>"), ("ws", "<host>"), ("mac (2)", "<host>"), ("kim", "<user>")]);
        for r in &reasons {
            assert_eq!(&s.text(r, true), r);
        }
    }

    #[test]
    fn every_glimmer_reason_stays() {
        // the string literals of Muse Glimmer's info settings (src/glimmer_serve.mm: why, overrides), which the
        // server's report shows, on a Mac whose short names are words a reason could use
        let src = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../src/glimmer_serve.mm")).unwrap();
        let from = src.find("in.settings = ").expect("glimmer_serve.mm sets info.settings");
        let to = from + src[from..].find("in.snaps").unwrap();
        let mut lits: Vec<String> = Vec::new();
        let mut cur: Option<String> = None;
        let mut chars = src[from..to].chars();
        while let Some(c) = chars.next() {
            match (&mut cur, c) {
                (None, '"') => cur = Some(String::new()),
                (Some(l), '\\') => l.extend(chars.next()),
                (Some(_), '"') => lits.push(cur.take().unwrap()),
                (Some(l), c) => l.push(c),
                (None, _) => {}
            }
        }
        assert!(lits.iter().any(|l| l.contains("tensor-op tiles")), "{lits:?}");
        let s =
            scrub(&[("m5", "<host>"), ("max", "<host>"), ("ws", "<host>"), ("mac (2)", "<host>"), ("kim", "<user>")]);
        for l in &lits {
            assert_eq!(&s.text(l, true), l);
        }
    }

    #[test]
    fn host_names_are_matched_without_byte_offsets() {
        // lowercasing changes these characters' lengths: the Kelvin sign (3 bytes -> 1), dotted I (2 -> 3)
        let s = "\u{212A} studio \u{130}\u{23A}";
        assert_eq!(replace_word(s, "studio", "<host>", false), "\u{212A} <host> \u{130}\u{23A}");
        assert_eq!(replace_word("\u{130}STUDIO.local x", "studio", "<host>", false), "\u{130}STUDIO.local x");
        assert_eq!(replace_word("a Studio, studio2", "studio", "<host>", false), "a <host>, studio2");
        // a byte-length change before the name once sent this case to a case-sensitive fallback
        assert_eq!(replace_word("\u{212A} on ALICES-STUDIO", "alices-studio", "<host>", false), "\u{212A} on <host>");
    }

    #[test]
    fn a_name_never_renames_a_key() {
        let s = scrub(&[("model", "<host>"), ("sweep", "<host>"), ("eryth", "<host>")]);
        let mut v = json!({"model": {"hf_repo": "x"}, "sweep": {"errors": ["sweep on model"]}, "eryth": "eryth",
                           "/Volumes/D/m/k": ["/Volumes/D/m/y", {"z": "/q/r"}], "n": 3});
        s.value(&mut v);
        assert_eq!(
            v,
            json!({"model": {"hf_repo": "x"}, "sweep": {"errors": ["<host> on <host>"]}, "eryth": "<host>",
                             "<model>/k": ["<model>/y", {"z": "<path>"}], "n": 3})
        );
    }
}
