//! The sweep of `eryth report`: each drafting mode on the eryth-prompts-v1 2K prompt, greedy, 128 tokens, one
//! engine process per run. Untimed warm-up runs come first, one per set of weights the modes read (WARMUPS), so
//! they are in the page cache before the first timed run. Round k runs the modes in their order starting at mode k
//! (rotated, interleaved), so no mode always runs first or after the same neighbour. Per mode: median, min and max
//! of prefill and decode tok/s over the runs that worked, acceptance (accepted / drafted drafts, all runs), and the
//! tokens compared with `--exact-plain`'s of the same round. Only the fields below are read from a run's result row
//! (it also names the host): a row without them, or with another type, is a failed run.

use crate::report::{sha256_hex, PROMPT_IDS, PROMPT_SHA256};
use serde::Deserialize;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

pub const GEN: usize = 128;
const RUN_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(900);
const RULE: &str = "one untimed warm-up run per set of weights first (--exact-plain, --mtp 1, --dflash: the ones \
                    found); per mode: median, min and max over the runs that \
                    worked; round k runs the modes starting at mode k; tokens compared with --exact-plain of the same \
                    round (null for --exact-plain itself)";

/// the result row's fields the report uses (src/main.mm writes the row)
#[derive(Deserialize)]
struct RunRow {
    prefill_tps: f64,
    decode_tps: f64,
    drafted: i64,
    accepted: i64,
    preset: String,
    settings: RunSettings,
}
#[derive(Deserialize)]
struct RunSettings {
    draft: String,
    exact: bool,
}

/// the modes that read each set of weights first: the model, the MTP head, the DFlash drafter
const WARMUPS: [&str; 3] = ["--exact-plain", "--mtp 1", "--dflash"];

struct Mode {
    name: String,
    /// engine flags; the DFlash dir is shown as <dflash>
    args: Vec<String>,
    shown: Vec<String>,
}

struct Run {
    row: RunRow,
    tokens: Vec<i64>,
    text: String,
}

fn modes(mtp: bool, dflash: Option<&Path>) -> Vec<Mode> {
    let m = |name: &str, args: &[&str]| Mode {
        name: name.into(),
        args: args.iter().map(|s| s.to_string()).collect(),
        shown: args.iter().map(|s| s.to_string()).collect(),
    };
    let mut v = vec![m("--exact-plain", &["--exact-plain"]), m("default", &[])];
    if mtp {
        v.extend([m("--mtp 1", &["--mtp", "1"]), m("--mtp 2", &["--mtp", "2"]), m("--mtp 3", &["--mtp", "3"])]);
    }
    if let Some(d) = dflash {
        let d = d.to_string_lossy().into_owned();
        v.push(Mode { name: "--dflash".into(), args: vec!["--dflash".into(), d.clone()], shown: vec!["--dflash".into(), "<dflash>".into()] });
        if mtp {
            v.push(Mode {
                name: "--draft auto".into(),
                args: vec!["--dflash".into(), d, "--draft".into(), "auto".into()],
                shown: vec!["--dflash".into(), "<dflash>".into(), "--draft".into(), "auto".into()],
            });
        }
    }
    v
}

/// A temp dir removed when dropped.
struct TempDir(PathBuf);
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn one_run(engine: &[String], model: &Path, ids: &Path, mode: &Mode, out: &Path) -> Result<Run, String> {
    let mut argv = engine.to_vec();
    argv.extend(["--model".into(), model.to_string_lossy().into_owned(), "--ids".into()]);
    argv.extend([ids.to_string_lossy().into_owned(), "--gen".into(), GEN.to_string()]);
    argv.extend(mode.args.iter().cloned());
    argv.extend(["--out".into(), out.to_string_lossy().into_owned()]);
    let (code, stdout, stderr) = crate::report::run(&argv, None, RUN_TIMEOUT)?;
    if code != 0 {
        let last: Vec<&str> = stderr.lines().filter(|l| !l.trim().is_empty()).collect();
        return Err(format!("exit {code}: {}", last[last.len().saturating_sub(2)..].join(" / ")));
    }
    let line = stdout.lines().rev().find(|l| l.starts_with('{')).ok_or("no result row on stdout")?;
    let row: RunRow = serde_json::from_str(line).map_err(|e| format!("result row: {e}"))?;
    let text = std::fs::read_to_string(out).map_err(|e| format!("--out: {e}"))?;
    let tokens = text
        .lines()
        .map(|l| l.trim().parse::<i64>().map_err(|_| format!("--out: {l:?} is not a token id")))
        .collect::<Result<Vec<_>, _>>()?;
    if tokens.is_empty() {
        return Err("--out: no tokens".into());
    }
    Ok(Run { row, tokens, text })
}

fn stat(mut v: Vec<f64>) -> Value {
    if v.is_empty() {
        return Value::Null;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    let med = if n % 2 == 1 { v[n / 2] } else { (v[n / 2 - 1] + v[n / 2]) / 2.0 };
    let r = |x: f64| (x * 100.0).round() / 100.0;
    json!({"median": r(med), "min": r(v[0]), "max": r(v[n - 1])})
}

fn first_diff(a: &[i64], b: &[i64]) -> Option<usize> {
    (0..a.len().max(b.len())).find(|&i| a.get(i) != b.get(i))
}

/// one mode's row; runs[r] is round r's run, plain[r] --exact-plain's in that round (None for --exact-plain's own
/// row: it is not compared with itself)
fn summarize(mode: &Mode, runs: &[Result<Run, String>], plain: Option<&[Option<Vec<i64>>]>) -> Value {
    let ok: Vec<&Run> = runs.iter().filter_map(|r| r.as_ref().ok()).collect();
    let mut errors: Vec<String> = runs.iter().filter_map(|r| r.as_ref().err().cloned()).collect();
    errors.dedup();
    let (drafted, accepted) = ok.iter().fold((0, 0), |(d, a), r| (d + r.row.drafted, a + r.row.accepted));
    let mut diff: Option<usize> = None;
    let mut compared = 0;
    for (r, p) in runs.iter().zip(plain.unwrap_or_default()) {
        if let (Ok(r), Some(p)) = (r, p) {
            compared += 1;
            if let Some(i) = first_diff(&r.tokens, p) {
                diff = Some(diff.map_or(i, |d| d.min(i)));
            }
        }
    }
    let first = ok.first();
    json!({
        "mode": mode.name, "args": mode.shown, "runs": runs.len(), "failed": runs.len() - ok.len(),
        "prefill_tps": stat(ok.iter().map(|r| r.row.prefill_tps).collect()),
        "decode_tps": stat(ok.iter().map(|r| r.row.decode_tps).collect()),
        "acceptance": (drafted > 0).then(|| (accepted as f64 / drafted as f64 * 1000.0).round() / 1000.0),
        "tokens": first.map(|r| r.tokens.len()),
        "tokens_sha256": first.map(|r| sha256_hex(r.text.as_bytes()).unwrap_or_default()),
        "same_tokens_every_run": first.map(|f| ok.iter().all(|r| r.tokens == f.tokens)),
        "matches_exact_plain": (compared > 0).then_some(diff.is_none()),
        "first_diff": diff,
        "claims_exact": first.map(|r| r.row.settings.exact),
        "preset": first.map(|r| r.row.preset.clone()),
        "draft": first.map(|r| r.row.settings.draft.clone()),
        "errors": errors,
    })
}

pub fn skipped(why: &str) -> Value {
    json!({"skipped": why, "prompt": "eryth-prompts-v1 2K", "prompt_sha256": PROMPT_SHA256,
           "prompt_tokens": PROMPT_IDS.split_whitespace().count(), "gen": GEN, "repeats": 0, "rule": RULE, "rows": []})
}

/// `repeats` rounds of every mode found for this model
pub fn run_sweep(engine: &[String], model: &Path, mtp: bool, dflash: Option<&Path>, repeats: usize) -> Value {
    let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    let tmp = TempDir(std::env::temp_dir().join(format!("eryth-report-{}-{stamp}", std::process::id())));
    if let Err(e) = std::fs::create_dir_all(&tmp.0).and_then(|_| std::fs::write(tmp.0.join("ids.txt"), PROMPT_IDS)) {
        return skipped(&format!("cannot write the prompt to a temp dir: {e}"));
    }
    let ids = tmp.0.join("ids.txt");
    let ms = modes(mtp, dflash);
    let n = ms.len();
    let mut runs: Vec<Vec<Result<Run, String>>> = (0..n).map(|_| Vec::new()).collect();
    // a failed warm-up is in its mode's errors, not in its runs
    let mut warm_errs: Vec<Option<String>> = vec![None; n];
    for (k, m) in ms.iter().enumerate().filter(|(_, m)| WARMUPS.contains(&m.name.as_str())) {
        eprintln!("[eryth report] warm-up run (untimed): {}", m.name);
        let out = tmp.0.join(format!("tok-warmup-{k}.txt"));
        warm_errs[k] = one_run(engine, model, &ids, m, &out).err().map(|e| format!("warm-up: {e}"));
    }
    for round in 0..repeats {
        for i in 0..n {
            let k = (i + round) % n;
            eprintln!("[eryth report] run {}/{}: {}", round * n + i + 1, repeats * n, ms[k].name);
            let out = tmp.0.join(format!("tok-{k}-{round}.txt"));
            runs[k].push(one_run(engine, model, &ids, &ms[k], &out));
        }
    }
    let plain: Vec<Option<Vec<i64>>> = runs[0].iter().map(|r| r.as_ref().ok().map(|r| r.tokens.clone())).collect();
    let rows: Vec<Value> = ms
        .iter()
        .zip(&runs)
        .enumerate()
        .map(|(i, (m, r))| {
            let mut row = summarize(m, r, (i > 0).then_some(&plain[..]));
            if let (Some(e), Some(errs)) = (&warm_errs[i], row["errors"].as_array_mut()) {
                errs.insert(0, json!(e));
            }
            row
        })
        .collect();
    let mut v = skipped("");
    v["skipped"] = Value::Null;
    v["repeats"] = json!(repeats);
    v["rows"] = json!(rows);
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn median_and_spread() {
        assert_eq!(stat(vec![3.0, 1.0, 2.0]), json!({"median": 2.0, "min": 1.0, "max": 3.0}));
        assert_eq!(stat(vec![4.0, 1.0]), json!({"median": 2.5, "min": 1.0, "max": 4.0}));
        assert_eq!(stat(vec![]), Value::Null);
    }

    #[test]
    fn token_differences() {
        assert_eq!(first_diff(&[1, 2, 3], &[1, 2, 3]), None);
        assert_eq!(first_diff(&[1, 2, 3], &[1, 9, 3]), Some(1));
        assert_eq!(first_diff(&[1, 2], &[1, 2, 3]), Some(2));
    }

    #[test]
    fn rows_need_their_fields_and_types() {
        let ok = r#"{"prefill_tps": 1, "decode_tps": 2.5, "drafted": 3, "accepted": 2, "preset": "balanced",
                     "settings": {"draft": "mtp", "exact": true}, "machine": "h"}"#;
        assert!(serde_json::from_str::<RunRow>(ok).is_ok());
        assert!(serde_json::from_str::<RunRow>(&ok.replace("2.5", "\"2.5\"")).is_err());
        assert!(serde_json::from_str::<RunRow>(&ok.replace("\"drafted\": 3,", "")).is_err());
        assert!(serde_json::from_str::<RunRow>(&ok.replace("true", "1")).is_err());
    }

    #[test]
    fn modes_follow_the_drafters_found() {
        let names = |m: Vec<Mode>| m.into_iter().map(|m| m.name).collect::<Vec<_>>();
        assert_eq!(names(modes(false, None)), ["--exact-plain", "default"]);
        assert_eq!(names(modes(true, None)).len(), 5);
        let all = modes(true, Some(Path::new("/d")));
        assert_eq!(names(all), ["--exact-plain", "default", "--mtp 1", "--mtp 2", "--mtp 3", "--dflash", "--draft auto"]);
        assert_eq!(modes(false, Some(Path::new("/d")))[2].shown, ["--dflash", "<dflash>"]);
        let warmed = |m: Vec<Mode>| m.into_iter().map(|m| m.name).filter(|n| WARMUPS.contains(&n.as_str())).count();
        assert_eq!((warmed(modes(false, None)), warmed(modes(true, None)), warmed(modes(true, Some(Path::new("/d"))))),
                   (1, 2, 3), "every warm-up names a mode");
    }

    #[test]
    fn exact_plain_is_not_compared_with_itself() {
        let run = |t: Vec<i64>| {
            let row = RunRow { prefill_tps: 1.0, decode_tps: 2.0, drafted: 0, accepted: 0, preset: "exact".into(),
                               settings: RunSettings { draft: "none".into(), exact: true } };
            Ok(Run { row, text: String::new(), tokens: t })
        };
        let ms = modes(false, None);
        let plain = [Some(vec![1, 2, 3])];
        let p = summarize(&ms[0], &[run(vec![1, 2, 3])], None);
        assert_eq!((&p["matches_exact_plain"], &p["first_diff"]), (&Value::Null, &Value::Null));
        let d = summarize(&ms[1], &[run(vec![1, 9, 3])], Some(&plain));
        assert_eq!((&d["matches_exact_plain"], &d["first_diff"]), (&json!(false), &json!(1)));
    }
}
